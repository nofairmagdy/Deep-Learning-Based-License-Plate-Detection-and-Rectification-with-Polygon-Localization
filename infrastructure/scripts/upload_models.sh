#!/usr/bin/env bash
# Upload the ONNX model files from ./models to s3://<data bucket>/models/.
source "$(dirname "$0")/common.sh"
BUCKET="$(tf_output data_bucket)"
for f in wpod_fpn_s8.onnx yolov8n.onnx; do
  [ -f "$ROOT/models/$f" ] || { echo "missing models/$f (see models/README.md)"; exit 1; }
done
confirm "Upload model files to s3://$BUCKET/models/"
for f in wpod_fpn_s8.onnx yolov8n.onnx; do
  aws s3 cp "$ROOT/models/$f" "s3://$BUCKET/models/$f" --sse AES256
  echo "$f sha256: $(sha256sum "$ROOT/models/$f" | cut -d' ' -f1)"
done
echo "The bucket is versioned: a bad model upload can be reverted with 's3api list-object-versions' + 'copy-object'."
