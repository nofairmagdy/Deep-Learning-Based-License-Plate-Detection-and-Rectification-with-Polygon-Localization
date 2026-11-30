#!/usr/bin/env bash
# Deploy (or roll back to) a specific image tag. Usage: deploy.sh <image-tag> [extra terraform args]
# Shows the Terraform plan first; nothing changes until you confirm.
source "$(dirname "$0")/common.sh"
TAG="${1:?usage: deploy.sh <image-tag>}"; shift || true
"$TF" -chdir="$TF_DIR" init -input=false
"$TF" -chdir="$TF_DIR" plan -input=false -var "image_tag=$TAG" -out=tfplan "$@"
confirm "Apply the plan above (this creates or changes billable AWS resources)"
"$TF" -chdir="$TF_DIR" apply -input=false tfplan
rm -f "$TF_DIR/tfplan"
CLUSTER="$(tf_output ecs_cluster)"; SERVICE="$(tf_output api_service)"
echo "waiting for the service to become stable (the deployment circuit breaker rolls back on failure)..."
aws ecs wait services-stable --cluster "$CLUSTER" --services "$SERVICE"
echo "deployed $TAG  ->  $(tf_output api_url)/health"
