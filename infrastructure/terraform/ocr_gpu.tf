# OCR backend for ocr_mode = "gpu": Ollama on one GPU EC2 instance, managed by ECS.
# Fargate cannot attach GPUs, so this part of the stack uses EC2 capacity. With
# gpu_desired_capacity = 0 nothing here costs compute money.
locals {
  gpu = var.ocr_mode == "gpu"
}

data "aws_ssm_parameter" "gpu_ami" {
  count = local.gpu ? 1 : 0
  name  = var.gpu_ami_ssm_parameter
}

data "aws_iam_policy_document" "ec2_assume" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["ec2.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "gpu_instance" {
  count              = local.gpu ? 1 : 0
  name_prefix        = "${var.name}-gpu-"
  assume_role_policy = data.aws_iam_policy_document.ec2_assume.json
}

resource "aws_iam_role_policy_attachment" "gpu_ecs" {
  count      = local.gpu ? 1 : 0
  role       = aws_iam_role.gpu_instance[0].name
  policy_arn = "arn:aws:iam::aws:policy/service-role/AmazonEC2ContainerServiceforEC2Role"
}

resource "aws_iam_role_policy_attachment" "gpu_ssm" {
  count      = local.gpu ? 1 : 0
  role       = aws_iam_role.gpu_instance[0].name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore" # shell access without SSH keys or open ports
}

resource "aws_iam_instance_profile" "gpu" {
  count       = local.gpu ? 1 : 0
  name_prefix = "${var.name}-gpu-"
  role        = aws_iam_role.gpu_instance[0].name
}

resource "aws_security_group" "gpu" {
  count       = local.gpu ? 1 : 0
  name_prefix = "${var.name}-gpu-"
  description = "Ollama host: inbound from API tasks only"
  vpc_id      = aws_vpc.main.id
  ingress {
    description     = "Ollama and Service Connect proxy ports"
    from_port       = 0
    to_port         = 65535
    protocol        = "tcp"
    security_groups = [aws_security_group.api.id]
  }
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
  lifecycle { create_before_destroy = true }
}

resource "aws_launch_template" "gpu" {
  count         = local.gpu ? 1 : 0
  name_prefix   = "${var.name}-gpu-"
  image_id      = data.aws_ssm_parameter.gpu_ami[0].value
  instance_type = var.gpu_instance_type

  iam_instance_profile {
    arn = aws_iam_instance_profile.gpu[0].arn
  }
  network_interfaces {
    associate_public_ip_address = true
    security_groups             = [aws_security_group.gpu[0].id]
  }
  block_device_mappings {
    device_name = "/dev/xvda"
    ebs {
      volume_size = 60
      volume_type = "gp3"
      encrypted   = true
    }
  }
  metadata_options {
    http_tokens = "required" # IMDSv2 only
  }
  dynamic "instance_market_options" {
    for_each = var.gpu_use_spot ? [1] : []
    content {
      market_type = "spot"
    }
  }
  user_data = base64encode(<<-EOT
    #!/bin/bash
    echo "ECS_CLUSTER=${aws_ecs_cluster.main.name}" >> /etc/ecs/ecs.config
    echo "ECS_ENABLE_GPU_SUPPORT=true" >> /etc/ecs/ecs.config
    mkdir -p /opt/ollama
  EOT
  )
}

resource "aws_autoscaling_group" "gpu" {
  count               = local.gpu ? 1 : 0
  name_prefix         = "${var.name}-gpu-"
  min_size            = 0
  max_size            = 1
  desired_capacity    = var.gpu_desired_capacity
  vpc_zone_identifier = aws_subnet.public[*].id

  launch_template {
    id      = aws_launch_template.gpu[0].id
    version = "$Latest"
  }
  tag {
    key                 = "AmazonECSManaged"
    value               = "true"
    propagate_at_launch = true
  }
}

resource "aws_ecs_task_definition" "ollama" {
  count                    = local.gpu ? 1 : 0
  family                   = "${var.name}-ollama"
  requires_compatibilities = ["EC2"]
  network_mode             = "bridge"
  execution_role_arn       = aws_iam_role.execution.arn

  volume {
    name      = "ollama-models"
    host_path = "/opt/ollama" # the model survives container restarts on the same instance
  }

  container_definitions = jsonencode([{
    name              = "ollama"
    image             = var.ollama_image
    essential         = true
    memoryReservation = 8192
    portMappings      = [{ name = "ollama", containerPort = 11434, hostPort = 11434, protocol = "tcp" }]
    resourceRequirements = [{ type = "GPU", value = "1" }]
    mountPoints       = [{ sourceVolume = "ollama-models", containerPath = "/root/.ollama" }]
    environment       = [{ name = "OLLAMA_KEEP_ALIVE", value = "30m" }]
    # Start the server, then make sure the model is present (first start downloads about 3.2 GB).
    entryPoint = ["/bin/sh", "-c"]
    command    = ["ollama serve & sleep 5 && ollama pull ${var.ollama_model} && wait"]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        awslogs-group         = aws_cloudwatch_log_group.ollama.name
        awslogs-region        = var.region
        awslogs-stream-prefix = "ollama"
      }
    }
  }])
}

resource "aws_ecs_service" "ollama" {
  count           = local.gpu ? 1 : 0
  name            = "${var.name}-ollama"
  cluster         = aws_ecs_cluster.main.id
  task_definition = aws_ecs_task_definition.ollama[0].arn
  desired_count   = var.gpu_desired_capacity > 0 ? 1 : 0
  launch_type     = "EC2"

  deployment_minimum_healthy_percent = 0 # one GPU: stop the old task before starting the new one
  deployment_maximum_percent         = 100

  service_connect_configuration {
    enabled   = true
    namespace = aws_service_discovery_http_namespace.main.arn
    service {
      port_name      = "ollama"
      discovery_name = "ollama"
      client_alias {
        port     = 11434
        dns_name = "ollama"
      }
    }
  }

  depends_on = [aws_autoscaling_group.gpu]
}
