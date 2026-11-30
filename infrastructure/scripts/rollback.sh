#!/usr/bin/env bash
# Roll back the API to a previously deployed image tag.
# Without an argument, lists the task definition revisions and the image each one used.
source "$(dirname "$0")/common.sh"
if [ $# -eq 0 ]; then
  FAMILY="$("$TF" -chdir="$TF_DIR" output -raw api_service)"
  echo "recent revisions of $FAMILY (newest first):"
  for arn in $(aws ecs list-task-definitions --family-prefix "$FAMILY" --sort DESC --max-items 8 --query 'taskDefinitionArns[]' --output text); do
    printf '%s  %s\n' "${arn##*/}" "$(aws ecs describe-task-definition --task-definition "$arn" --query 'taskDefinition.containerDefinitions[0].image' --output text)"
  done
  echo "usage: rollback.sh <image-tag>"
  exit 0
fi
# ECR tags are immutable, so redeploying an old tag restores exactly that build.
exec "$(dirname "$0")/deploy.sh" "$1"
