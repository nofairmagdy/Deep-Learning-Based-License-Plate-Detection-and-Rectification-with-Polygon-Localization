#!/usr/bin/env bash
# Build the API image and push it to ECR, tagged with the current git commit.
# Requires the ECR repository to exist (terraform apply -target=aws_ecr_repository.api, see docs/aws-deployment.md).
source "$(dirname "$0")/common.sh"
cd "$ROOT"
[ -z "$(git status --porcelain)" ] || { echo "commit your changes first: the image tag is the commit SHA"; exit 1; }
TAG="$(git rev-parse --short=12 HEAD)"
REPO="$(tf_output ecr_repository_url)"
confirm "Build and push $REPO:$TAG"
aws ecr get-login-password | docker login --username AWS --password-stdin "${REPO%%/*}"
docker build --platform linux/amd64 -t "$REPO:$TAG" .
docker push "$REPO:$TAG"
echo "pushed. deploy with: infrastructure/scripts/deploy.sh $TAG"
