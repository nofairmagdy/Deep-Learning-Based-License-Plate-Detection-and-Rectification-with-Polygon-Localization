# Model files

Weights are not stored in git. Place these files here (or set `ALPR_MODEL_SOURCE`
so the service downloads them at startup):

| File | What | How to get it |
|---|---|---|
| `wpod_fpn_s8.onnx` | WPOD-Net (FPN, stride 8) plate detector, about 7 MB | `python scripts/export_wpod_onnx.py --weights <checkpoint.pth> --out models/wpod_fpn_s8.onnx` |
| `yolov8n.onnx` | YOLOv8n vehicle detector, about 13 MB | `python scripts/export_yolo_onnx.py --model yolov8n.pt --out models/yolov8n.onnx` |
| `wpod_fpn_s8.pth` | optional, only for `ALPR_INFERENCE_BACKEND=torch` and parity tests | the thesis checkpoint |

The Qwen2.5-VL OCR model is managed by Ollama (`ollama pull qwen2.5vl:3b`, about 3.2 GB)
and never lives in this folder or in the API image.

YOLOv8 weights are published by Ultralytics under AGPL-3.0.
