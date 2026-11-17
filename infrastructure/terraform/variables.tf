variable "name" {
  description = "Prefix for all resource names."
  type        = string
  default     = "alpr"
}

variable "region" {
  description = "AWS region. eu-central-1 keeps plate images in Germany."
  type        = string
  default     = "eu-central-1"
}

variable "allowed_ingress_cidrs" {
  description = "CIDR blocks allowed to reach the load balancer. No default on purpose: start with your own IP (x.x.x.x/32)."
  type        = list(string)
}

variable "image_tag" {
  description = "Tag of the API image in ECR to deploy (use the git commit SHA; never 'latest')."
  type        = string
}

variable "certificate_arn" {
  description = "ACM certificate ARN. Empty = HTTP only (acceptable for a short-lived dev stack, not for real plate images)."
  type        = string
  default     = ""
}

variable "api_cpu" {
  description = "Fargate CPU units for the API task (1024 = 1 vCPU)."
  type        = number
  default     = 1024
}

variable "api_memory" {
  description = "Fargate memory for the API task in MiB."
  type        = number
  default     = 2048
}

variable "api_desired_count" {
  description = "Number of API tasks. Keep 1 unless enable_rds = true (SQLite is per task)."
  type        = number
  default     = 1
}

variable "ocr_mode" {
  description = "none = OCR disabled (detection only); gpu = Ollama on a GPU EC2 instance managed by ECS; external = use ollama_url."
  type        = string
  default     = "none"
  validation {
    condition     = contains(["none", "gpu", "external"], var.ocr_mode)
    error_message = "ocr_mode must be none, gpu or external."
  }
}

variable "ollama_url" {
  description = "Base URL of an existing Ollama server (ocr_mode = external)."
  type        = string
  default     = ""
}

variable "ollama_model" {
  type    = string
  default = "qwen2.5vl:3b"
}

variable "ollama_image" {
  description = "Ollama container image. Pin a version tag."
  type        = string
  default     = "ollama/ollama:latest"
}

variable "gpu_instance_type" {
  description = "GPU instance for Ollama. g4dn.xlarge has one 16 GB T4, enough for the 3.2 GB model."
  type        = string
  default     = "g4dn.xlarge"
}

variable "gpu_desired_capacity" {
  description = "GPU instances to run. 0 keeps everything defined but nothing billed for compute; set 1 to turn OCR on."
  type        = number
  default     = 0
}

variable "gpu_use_spot" {
  description = "Run the GPU instance on Spot (much cheaper, can be interrupted)."
  type        = bool
  default     = false
}

variable "gpu_ami_ssm_parameter" {
  description = "SSM parameter holding the ECS GPU-optimised AMI id. Verify it exists in your region: aws ssm get-parameter --name <value>."
  type        = string
  default     = "/aws/service/ecs/optimized-ami/amazon-linux-2023/gpu/recommended/image_id"
}

variable "enable_rds" {
  description = "Create a small PostgreSQL instance for review records. false = SQLite on task storage (lost when the task is replaced; dev only)."
  type        = bool
  default     = false
}

variable "rds_instance_class" {
  type    = string
  default = "db.t4g.micro"
}

variable "accept_threshold" {
  type    = number
  default = 0.90
}

variable "review_threshold" {
  type    = number
  default = 0.50
}

variable "image_retention_days" {
  description = "Days after which stored review images are deleted (S3 lifecycle)."
  type        = number
  default     = 30
}

variable "log_retention_days" {
  type    = number
  default = 14
}

variable "container_insights" {
  description = "ECS Container Insights (extra CloudWatch cost)."
  type        = bool
  default     = false
}
