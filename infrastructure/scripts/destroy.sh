#!/usr/bin/env bash
# Remove the whole stack. The S3 bucket must be emptied first and RDS has deletion protection.
source "$(dirname "$0")/common.sh"
confirm "DESTROY all resources of this stack"
"$TF" -chdir="$TF_DIR" destroy -var "image_tag=unused" "$@"
