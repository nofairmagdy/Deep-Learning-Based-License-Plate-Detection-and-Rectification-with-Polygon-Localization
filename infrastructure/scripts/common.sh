#!/usr/bin/env bash
# Shared helpers. Every script that creates or changes AWS resources asks for confirmation.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TF_DIR="$ROOT/infrastructure/terraform"
TF="${TF_BIN:-terraform}"

confirm() {
  echo
  echo ">>> $1"
  echo ">>> AWS account: $(aws sts get-caller-identity --query Account --output text)   region: ${AWS_REGION:-$(aws configure get region)}"
  read -r -p ">>> Type 'yes' to continue: " answer
  [ "$answer" = "yes" ] || { echo "aborted"; exit 1; }
}

tf_output() { "$TF" -chdir="$TF_DIR" output -raw "$1"; }
