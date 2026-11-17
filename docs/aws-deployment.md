# AWS deployment

**Status: written, not applied and not validated against the AWS provider.** No AWS
resources were created while building this project. `terraform validate` could not
run in the development environment (provider downloads were blocked). What was
checked: all nine files parse as HCL, and every variable, local, resource and data
source they reference is defined (`python infrastructure/scripts/static_check.py
infrastructure/terraform`). Argument names against the provider schema were not
checked. Treat the first `terraform validate` and `terraform plan` as part of the
review: read them before applying.

## Architecture

| Service | Use |
|---|---|
| ECS on Fargate | Runs the API container (1 vCPU, 2 GB, CPU only) |
| ECR | Stores the API image; tags are immutable commit SHAs |
| Application Load Balancer | Public entry point, health-checks `/health`, blocks `/metrics` |
| S3 | `models/` (versioned model files, downloaded at task start) and `review/` (plate crops, expire automatically) |
| CloudWatch Logs | JSON logs of the API and Ollama |
| Secrets Manager | Review dashboard password; database password when RDS is enabled |
| IAM | Execution role (pull image, write logs, read those secrets) and task role (read `models/*`, read/write `review/*`, nothing else) |
| ECS on EC2 with a GPU (optional) | Runs Ollama with Qwen2.5-VL |
| RDS PostgreSQL (optional) | Review records |

Network: one VPC with two public subnets and no NAT gateway. Tasks have public IPs for
pulling images but their security group admits traffic only from the load balancer.
The load balancer admits only the CIDR blocks in `allowed_ingress_cidrs`.

### Why the OCR model is not on Fargate

Fargate tasks cannot use GPUs. Both detectors are small enough for CPU (measurements
in `docs/benchmarking.md`), so the API fits Fargate. Qwen2.5-VL is a 3-billion-parameter
vision-language model; on CPU each read is expected to take far longer than the rest
of the pipeline combined, though this was not measured here. Options, in the order I
would try them:

1. **`ocr_mode = "gpu"`**: Ollama on one `g4dn.xlarge` (16 GB T4) in an ECS-managed
   Auto Scaling group, reached from the API through ECS Service Connect. Can be scaled
   to zero when not needed. This is what the Terraform implements.
2. **`ocr_mode = "external"`**: point `ollama_url` at an Ollama server you run elsewhere.
3. **`ocr_mode = "none"`**: detection, polygon and rectification only; every plate is
   returned as `rejected` with reason `ocr_unavailable`. Useful for a first deployment
   and for cost-free demos of the detection part.

Before paying for a GPU, measure CPU OCR latency locally with
`python benchmarks/benchmark_pipeline.py --ocr ollama`. If it is acceptable for your
use, a larger Fargate task running Ollama on CPU would be a simpler design; that
variant is not implemented.

ECS Managed Instances is a newer alternative to the Auto Scaling group for GPU
capacity; the Terraform uses the classic EC2 capacity because it is more widely
documented.

## Prerequisites

- An AWS account, AWS CLI v2 configured (`aws sts get-caller-identity` works)
- Terraform ≥ 1.6 (or OpenTofu) and Docker
- The two ONNX files in `./models` (see `models/README.md`)
- For `ocr_mode = "gpu"`: a service quota for G instances in the region (new accounts
  often start at 0 vCPUs; request "Running On-Demand G and VT instances" ≥ 4)

## Configuration

```bash
cd infrastructure/terraform
cp terraform.tfvars.example terraform.tfvars
```

| Variable | Default | Notes |
|---|---|---|
| `region` | `eu-central-1` | Frankfurt keeps plate images in Germany |
| `allowed_ingress_cidrs` | none, required | Who may reach the API; start with your own IP |
| `image_tag` | none, required | Commit SHA of the image to run |
| `certificate_arn` | empty | ACM certificate for HTTPS. Without it traffic, including the review password, is unencrypted: acceptable only for a brief test from your own IP |
| `ocr_mode` | `none` | `none`, `gpu`, `external` |
| `gpu_desired_capacity` | `0` | `1` starts the GPU instance and the Ollama task |
| `gpu_use_spot` | `false` | Spot is much cheaper and can be interrupted |
| `enable_rds` | `false` | `false`: review records live in SQLite on task storage and are lost when the task is replaced |
| `api_desired_count` | `1` | More than 1 requires `enable_rds = true` |

Application settings (thresholds, retention) are Terraform variables that become
`ALPR_*` environment variables of the task.

## Deployment procedure

Each script prints what it will do and the target account, and waits for `yes`.

```bash
# 1. Review the plan. Nothing is created yet.
cd infrastructure/terraform
terraform init
terraform validate
terraform plan -var image_tag=bootstrap

# 2. Create the registry and bucket first, so there is somewhere to push to.
terraform apply -var image_tag=bootstrap \
  -target=aws_ecr_repository.api -target=aws_s3_bucket.data \
  -target=aws_s3_bucket_public_access_block.data \
  -target=aws_s3_bucket_server_side_encryption_configuration.data \
  -target=aws_s3_bucket_versioning.data
cd ../..

# 3. Push the image and the models.
infrastructure/scripts/build_and_push.sh      # prints the image tag (commit SHA)
infrastructure/scripts/upload_models.sh

# 4. Deploy everything.
infrastructure/scripts/deploy.sh <sha>

# 5. Verify.
URL=$(terraform -chdir=infrastructure/terraform output -raw api_url)
curl -s $URL/health | jq
curl -s -X POST $URL/recognize -F "file=@car.jpg" | jq
```

Review dashboard password:
`aws secretsmanager get-secret-value --secret-id $(terraform -chdir=infrastructure/terraform output -raw review_password_secret_arn) --query SecretString --output text`

Turning OCR on later: set `ocr_mode = "gpu"` and `gpu_desired_capacity = 1` in
`terraform.tfvars`, then `deploy.sh <same sha>`. The first start downloads the OCR
model (about 3.2 GB) onto the instance; watch `aws logs tail /ecs/alpr/ollama --follow`.

## Updating and rolling back

See `docs/runbook.md`. In short: `build_and_push.sh`, `deploy.sh <sha>`; roll back with
`rollback.sh <older-sha>`. Failed deployments roll back by themselves through the ECS
deployment circuit breaker. Model files are rolled back through S3 object versions.

## Monitoring

- Logs: CloudWatch log groups `/ecs/alpr/api` and `/ecs/alpr/ollama`, retention 14 days.
- Health: the load balancer checks `/health`; ECS checks `/health/live` in the container.
- Metrics: `/metrics` is Prometheus format and blocked at the load balancer. To get the
  application metrics into CloudWatch, add the CloudWatch agent or an ADOT collector
  sidecar that scrapes `localhost:8000/metrics`. Not included.
- Not included: alarms. Sensible first ones are the target group's `UnHealthyHostCount`
  and `HTTPCode_Target_5XX_Count`, and ECS service CPU.

## Cost considerations

Prices below are from third-party price listings seen on 2026-11-16 and are for
orientation only. Use the AWS Pricing Calculator for your region before deploying.

| Item | Driver | Indication |
|---|---|---|
| Fargate API task | 1 vCPU + 2 GB, billed per second while running | about $0.049 per hour at us-east-1 list rates ($0.04048 per vCPU-hour, $0.004445 per GB-hour), roughly $36 per month if it runs all the time; Frankfurt is somewhat higher |
| Application Load Balancer | Fixed hourly charge plus usage | The largest fixed cost of the minimal stack; runs as long as the stack exists |
| GPU instance | `g4dn.xlarge` on demand in eu-central-1 | about $0.66 per hour: roughly $480 per month continuously, about $116 for 8 hours on 22 working days; Spot was listed at less than half |
| Public IPv4 addresses | Per address-hour | Load balancer and each task |
| RDS `db.t4g.micro` | Per hour plus 20 GB storage | Only with `enable_rds` |
| S3, ECR, CloudWatch Logs, Secrets Manager | Storage and requests | Small at this scale: two model files, short-lived crops, a few images, 14 days of logs, one or two secrets |

Ways to keep a demo cheap:

- Keep `ocr_mode = "none"` or `gpu_desired_capacity = 0` except while demonstrating OCR.
- Set the API's desired count to 0 when idle.
- Destroy the stack between demos (`infrastructure/scripts/destroy.sh`); the load
  balancer is billed even when no task runs.
- No NAT gateway, Container Insights off and short log retention are already the defaults.

## What has not been verified

- The Terraform has not been validated against the provider, planned or applied (only parsed and reference-checked).
- The GPU AMI parameter name (`gpu_ami_ssm_parameter`) should be checked in your region:
  `aws ssm get-parameter --name /aws/service/ecs/optimized-ami/amazon-linux-2023/gpu/recommended/image_id`.
- Service Connect between a Fargate service and a bridge-mode EC2 service is configured
  as documented by AWS but has not been exercised.
- The S3 and PostgreSQL code paths are unit-tested with stubs only.
