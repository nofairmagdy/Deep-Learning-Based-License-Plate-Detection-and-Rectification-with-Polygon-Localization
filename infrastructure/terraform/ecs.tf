locals {
  ocr_enabled = var.ocr_mode != "none"
  ollama_url  = var.ocr_mode == "gpu" ? "http://ollama:11434" : var.ollama_url
  image       = "${aws_ecr_repository.api.repository_url}:${var.image_tag}"

  api_environment = concat([
    { name = "ALPR_ENVIRONMENT", value = "aws" },
    { name = "ALPR_MODEL_SOURCE", value = "s3://${aws_s3_bucket.data.bucket}/models" },
    { name = "ALPR_WPOD_ONNX_PATH", value = "/app/models/wpod_fpn_s8.onnx" },
    { name = "ALPR_YOLO_ONNX_PATH", value = "/app/models/yolov8n.onnx" },
    { name = "ALPR_STORAGE_BACKEND", value = "s3" },
    { name = "ALPR_S3_BUCKET", value = aws_s3_bucket.data.bucket },
    { name = "ALPR_S3_PREFIX", value = "review/" },
    { name = "ALPR_OCR_BACKEND", value = local.ocr_enabled ? "ollama" : "disabled" },
    { name = "ALPR_OLLAMA_URL", value = local.ollama_url },
    { name = "ALPR_OLLAMA_MODEL", value = var.ollama_model },
    { name = "ALPR_ACCEPT_THRESHOLD", value = tostring(var.accept_threshold) },
    { name = "ALPR_REVIEW_THRESHOLD", value = tostring(var.review_threshold) },
    { name = "ALPR_IMAGE_RETENTION_DAYS", value = tostring(var.image_retention_days) },
    { name = "ALPR_DATABASE_URL", value = "sqlite:////app/data/alpr.db" },
    ], var.enable_rds ? [
    { name = "ALPR_DB_HOST", value = aws_db_instance.main[0].address },
    { name = "ALPR_DB_NAME", value = "alpr" },
    { name = "ALPR_DB_USER", value = "alpr" },
  ] : [])

  api_secrets = concat([
    { name = "ALPR_REVIEW_PASSWORD", valueFrom = aws_secretsmanager_secret.review_password.arn },
    ], var.enable_rds ? [
    { name = "ALPR_DB_PASSWORD", valueFrom = "${aws_db_instance.main[0].master_user_secret[0].secret_arn}:password::" },
  ] : [])
}

resource "aws_ecs_cluster" "main" {
  name = var.name
  setting {
    name  = "containerInsights"
    value = var.container_insights ? "enabled" : "disabled"
  }
}

resource "aws_service_discovery_http_namespace" "main" {
  name = "${var.name}.internal"
}

resource "aws_ecs_task_definition" "api" {
  family                   = "${var.name}-api"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = var.api_cpu
  memory                   = var.api_memory
  execution_role_arn       = aws_iam_role.execution.arn
  task_role_arn            = aws_iam_role.api_task.arn

  runtime_platform {
    operating_system_family = "LINUX"
    cpu_architecture        = "X86_64"
  }

  container_definitions = jsonencode([{
    name         = "api"
    image        = local.image
    essential    = true
    portMappings = [{ name = "http", containerPort = 8000, protocol = "tcp" }]
    environment  = local.api_environment
    secrets      = local.api_secrets
    healthCheck = {
      command     = ["CMD-SHELL", "python -c \"import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health/live', timeout=3).status == 200 else 1)\""]
      interval    = 30
      timeout     = 5
      retries     = 3
      startPeriod = 60
    }
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.api.name
        awslogs-region        = var.region
        awslogs-stream-prefix = "api"
      }
    }
  }])
}

resource "aws_ecs_service" "api" {
  name                              = "${var.name}-api"
  cluster                           = aws_ecs_cluster.main.id
  task_definition                   = aws_ecs_task_definition.api.arn
  desired_count                     = var.api_desired_count
  launch_type                       = "FARGATE"
  health_check_grace_period_seconds = 120

  # Rolling update that never drops below the desired count; a deployment whose tasks
  # fail their health checks is rolled back automatically.
  deployment_minimum_healthy_percent = 100
  deployment_maximum_percent         = 200
  deployment_circuit_breaker {
    enable   = true
    rollback = true
  }

  network_configuration {
    subnets          = aws_subnet.public[*].id
    security_groups  = [aws_security_group.api.id]
    assign_public_ip = true
  }

  load_balancer {
    target_group_arn = aws_lb_target_group.api.arn
    container_name   = "api"
    container_port   = 8000
  }

  dynamic "service_connect_configuration" {
    for_each = var.ocr_mode == "gpu" ? [1] : []
    content {
      enabled   = true
      namespace = aws_service_discovery_http_namespace.main.arn
    }
  }

  depends_on = [aws_lb_listener.http]
}
