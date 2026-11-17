output "api_url" {
  description = "Base URL of the API (Swagger UI at /docs)."
  value       = "${var.certificate_arn == "" ? "http" : "https"}://${aws_lb.main.dns_name}"
}

output "ecr_repository_url" {
  value = aws_ecr_repository.api.repository_url
}

output "data_bucket" {
  description = "Upload model files to s3://<bucket>/models/."
  value       = aws_s3_bucket.data.bucket
}

output "ecs_cluster" {
  value = aws_ecs_cluster.main.name
}

output "api_service" {
  value = aws_ecs_service.api.name
}

output "api_log_group" {
  value = aws_cloudwatch_log_group.api.name
}

output "review_password_secret_arn" {
  description = "aws secretsmanager get-secret-value --secret-id <arn> --query SecretString --output text"
  value       = aws_secretsmanager_secret.review_password.arn
}
