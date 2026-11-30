# Benchmarks and measurements

Everything on this page was measured with the scripts named next to it; the raw output
is in `benchmarks/results/`. Nothing here describes OCR accuracy or real OCR latency:
no Ollama server was reachable from the development environment, so the Qwen2.5-VL
stage was never executed. Those numbers still have to be measured (last section).

The thesis evaluation (polygon IoU, JCC, precision/recall/F1, mAP) lives in
`research/eval_test_top_k.py`; section 4 runs it unchanged with both decoders. The
other detection figures on this page (sections 5 and 6) use a bounding-box proxy and
must not be compared with the thesis tables.

## Setup

| | |
|---|---|
| Hardware | Cloud VM, Intel Xeon @ 2.10 GHz, 2 logical CPUs, 7.8 GB RAM, no GPU |
| Software | Python 3.13.18, ONNX Runtime 1.29.0, PyTorch 2.15.0 (CPU execution), NumPy 2.5.3, OpenCV 5.0.0 |
| Plate detector | WPOD-Net FPN stride 8, checkpoint `wpodnet_thi_tunned_by_ccpdbase_fpn_st8_lr_0.001_dim208_plateau.pth`, exported to ONNX opset 17 (7.26 MB), input 208×208 |
| Vehicle detector | YOLOv8n (Ultralytics 8.4.215), exported to ONNX opset 17, input 640×640 |
| Dataset | THI Day01/Day02 test set: 3,159 vehicle crops with annotated plate boxes (`Day01.txt`, `Day02.txt`). Not part of this repository |
| Date | 2026-11-16 and 2026-11-17 |

A 2-vCPU shared VM is a weak and noisy machine. Treat absolute latencies as indicative
and the comparisons as the useful part.

## 1. ONNX export parity

`python scripts/export_wpod_onnx.py --weights … --images … --num-images 500`

| Check on 500 test images | Result |
|---|---|
| Max absolute difference, logits | 6.1e-05 |
| Max absolute difference, affine outputs | 3.1e-05 |
| Max absolute difference, plate probability | 2.2e-06 |
| Same highest-scoring cell | 500 / 500 |
| Max difference of decoded corners (208 px canvas) | 1.5e-05 px |

The differences are float32 rounding. The ONNX model is a drop-in replacement for the
PyTorch model.

## 2. WPOD-Net forward latency, PyTorch vs ONNX Runtime

`python benchmarks/benchmark_wpod.py --images … --n 500 [--threads 1]`
Network only, batch 1, CPU, 500 images after 30 warm-up runs, backends interleaved.

| Threads | Backend | Mean | P50 | P95 | P99 |
|---|---|---|---|---|---|
| default (2) | PyTorch | 25.4 ms | 23.7 ms | 35.0 ms | 41.2 ms |
| default (2) | ONNX Runtime | 21.0 ms | 20.7 ms | 28.9 ms | 31.6 ms |
| 1 | PyTorch | 35.5 ms | 36.7 ms | 41.7 ms | 51.9 ms |
| 1 | ONNX Runtime | 19.3 ms | 20.5 ms | 22.1 ms | 28.1 ms |

On this machine ONNX Runtime was about 13 % faster at the median with default
threading and about 44 % faster single-threaded. The model is tiny, so the practical
gain of ONNX is the serving image without PyTorch rather than the milliseconds.
These ratios should be re-measured on the deployment hardware.

## 3. Vehicle detector: YOLOv8n vs YOLOv8m

`python scripts/export_yolo_onnx.py --skip-export --model … --images … --num-images 150`
(run on 2026-11-16; output not stored as a file)

| | YOLOv8n | YOLOv8m |
|---|---|---|
| Median latency, service wrapper (ONNX Runtime, 640×640) | 93 ms | 637 ms |
| Median latency, Ultralytics (PyTorch, rectangular input) | 77 ms | 483 ms |
| Images with a vehicle found, of 150 (wrapper / Ultralytics) | 142 / 141 | 149 / 148 |
| Agreement of the largest box, wrapper vs Ultralytics (mean IoU) | 0.964 | 0.980 |

YOLOv8m found a vehicle in a few more crops and costs about seven times the CPU time.
The service defaults to YOLOv8n because a missed vehicle is not fatal (the plate
detector then searches the whole image) and the API targets CPU. `ALPR_YOLO_ONNX_PATH`
switches the model. Two caveats: the test images are already vehicle crops, which is
not what a vehicle detector is meant for, and the fixed 640×640 input makes the wrapper
slower than Ultralytics' rectangular inference.

## 4. Decoder clamp study

Background in `docs/architecture.md`.

### Thesis metrics (polygon ground truth)

`python scripts/thesis_eval_decoder_variants.py --ckpt … --images … --ann_dir … [--iou-thresh 0.7]`

The wrapper runs `research/eval_test_top_k.py` unmodified (same data loader,
preprocessing, top-k candidate selection, detection threshold 0.5 and metrics) and
replaces only the decoder function: `thesis` is `decoding_top_k.py` as committed
(clamps `ax`, `ay`), `loss` clamps `ax`, `by` like `losses.py` and `decoding.py`.
3,135 THI Day01/02 test images with polygon annotations.

| Checkpoint | Decoder | Mean IoU (all) | Mean JCC (all) | Precision@0.5 | Recall@0.5 | F1@0.5 | AP@0.5 | Mean IoU (matched) |
|---|---|---|---|---|---|---|---|---|
| THI fine-tuned from CCPD (service default) | thesis | 0.7221 | 0.7141 | 0.9334 | 0.8498 | 0.8896 | 0.8551 | 0.8192 |
| | loss | 0.7465 | 0.7383 | 0.9341 | 0.8504 | 0.8903 | 0.8563 | 0.8471 |
| THI from scratch | thesis | 0.7272 | 0.7196 | 0.9344 | 0.8587 | 0.8949 | 0.8560 | 0.8212 |
| | loss | 0.7521 | 0.7443 | 0.9347 | 0.8590 | 0.8953 | 0.8568 | 0.8496 |

At the stricter IoU 0.7 match threshold (fine-tuned checkpoint):

| Decoder | Precision@0.7 | Recall@0.7 | F1@0.7 | AP@0.7 | Mean IoU (matched) |
|---|---|---|---|---|---|
| thesis | 0.8430 | 0.7675 | 0.8035 | 0.7187 | 0.8386 |
| loss | 0.8732 | 0.7949 | 0.8322 | 0.7682 | 0.8621 |

(The thesis script labels the AP value `map50` whatever the threshold; at
`--iou-thresh 0.7` it is AP@0.7.)

Reading: the loss-consistent clamp does not change *whether* plates are found at IoU
0.5 (F1 +0.0007 and +0.0004), but the polygons fit better: mean IoU +0.024 to +0.025
on both checkpoints, and at IoU 0.7 F1 rises from 0.804 to 0.832 and AP from 0.719 to
0.769. Tight polygons are what rectification and OCR depend on.

Checkpoints: on these metrics the from-scratch checkpoint is marginally better than
the fine-tuned one (F1@0.5 0.895 vs 0.890, mean IoU 0.752 vs 0.747 with the loss
clamp). The service default was chosen earlier from the bounding-box proxy, where the
order was reversed; the difference is small either way.

### Bounding-box proxy and clamp activity

`python scripts/decoder_clamp_study.py --weights … --images … --boxes Day01.txt Day02.txt`

Before the polygon annotations were available, the comparison used the axis-aligned
plate boxes in `Day01.txt` / `Day02.txt`. That proxy exaggerated the effect at IoU 0.5
(89.1 % → 93.3 % box matches for the fine-tuned checkpoint); use the table above
instead. What the study still shows:

- The tilt term `ay` is negative for 56 % of detections (both checkpoints), so the
  thesis decoder flattens more than half of all plates.
- The two decodings differ by more than 1 px (mean over the four corners, in crop
  pixels) for 37 % of detections; the 95th percentile of the difference is 9.3 to 9.5 px.
- `by` was never negative, so on this data the loss-consistent clamp equals no clamp.

A synthetic check with exact polygon ground truth is also part of the test suite
(`tests/test_model_integration.py`): at a 15° tilt the thesis clamp yields a degenerate
polygon (IoU below 0.5) where the loss-consistent clamp reaches above 0.75.

## 5. Detection through the service pipeline

`python scripts/eval_bbox_proxy.py --images … --boxes … [--no-vehicle]`
All 3,159 images; an image without a detection counts as IoU 0.

| Configuration | Plate found | Mean box IoU | IoU ≥ 0.5 | IoU ≥ 0.7 | P50 latency | P95 latency |
|---|---|---|---|---|---|---|
| Plate detector on the whole image | 2,861 (90.6 %) | 0.654 | 84.5 % | 63.0 % | 22 ms | 29 ms |
| YOLOv8n crop, then plate detector | 2,886 (91.4 %) | 0.640 | 82.3 % | 60.4 % | 121 ms | 176 ms |

On this dataset vehicle detection costs about 100 ms and slightly lowers the proxy,
because the images are already vehicle crops and cropping them again removes context
(YOLOv8n found a vehicle in 2,263 images; the rest used the whole-image fallback). For
inputs like these, set `ALPR_VEHICLE_DETECTION_ENABLED=false`. Whether vehicle detection
helps on full scene images, which is its purpose, could not be measured: no such
labelled images were available.

Quality gates on the whole-image run: 73 detections were rejected before OCR (67 mostly
outside the image, 6 too small); soft flags were raised for blur (542), low resolution
(240), truncation by the image border (134) and unusual aspect ratio (10). The sharpness
threshold was set by looking at sample crops and is not calibrated against OCR accuracy.

Corner order: 7 of 2,861 detections came out of the network rotated by one corner and
were reordered.

## 6. BatchNorm statistics

`python scripts/bn_recalibration_study.py --weights … --images … --boxes …`

The model's BatchNorm layers use `momentum=0.99`, which in PyTorch means the stored
running statistics follow the most recent training batches. To see whether that hurts,
the statistics were re-estimated on half of the test set (1,580 images) and both
variants evaluated on the other half (1,579 images).

| Statistics | Detected | Mean box IoU | IoU ≥ 0.5 | IoU ≥ 0.7 |
|---|---|---|---|---|
| Stored in the checkpoint | 1,431 | 0.650 | 83.9 % | 62.4 % |
| Re-estimated | 1,425 | 0.639 | 83.8 % | 59.3 % |

The stored statistics are close to the re-estimated ones (median shift of the means
0.01 standard deviations) and work slightly better. The concern raised in the initial
assessment does not apply to this checkpoint; nothing was changed.

## 7. Pipeline latency per stage

`python benchmarks/benchmark_pipeline.py --images … --n 300 --ocr stub [--no-vehicle]`
In-process, sequential, 300 images after 10 warm-up runs. OCR is a stub that returns
immediately, so the `ocr` stage is omitted and `total` excludes real OCR time.

With YOLOv8n:

| Stage | Mean | P50 | P95 | P99 |
|---|---|---|---|---|
| Vehicle detection | 96.7 ms | 95.9 ms | 116.1 ms | 130.9 ms |
| Plate detection (incl. preprocessing, decoding, NMS) | 34.4 ms | 22.8 ms | 65.2 ms | 72.2 ms |
| Rectification (incl. quality checks) | 0.70 ms | 0.69 ms | 1.06 ms | 1.30 ms |
| Validation and decision | 0.09 ms | 0.09 ms | 0.13 ms | 0.16 ms |
| Total without OCR | 132.4 ms | 123.9 ms | 167.4 ms | 181.5 ms |

Sequential throughput 7.6 requests per second. Plate detection has a long tail here
because it runs a second time when the vehicle crop contains no plate.

Without vehicle detection:

| Stage | Mean | P50 | P95 | P99 |
|---|---|---|---|---|
| Plate detection | 22.5 ms | 21.8 ms | 29.8 ms | 31.8 ms |
| Rectification | 0.66 ms | 0.64 ms | 0.95 ms | 1.26 ms |
| Validation and decision | 0.08 ms | 0.08 ms | 0.11 ms | 0.15 ms |
| Total without OCR | 23.6 ms | 23.0 ms | 31.3 ms | 33.2 ms |

Sequential throughput 42.3 requests per second.

The "outcomes" in the result files come from the stub's fixed answer and say nothing
about recognition accuracy.

## 8. HTTP load test

`ALPR_BENCH_IMAGES=… benchmarks/run_load_test.sh <users> 45s 0`
Locust, `POST /recognize` with real JPEG uploads, users sending back-to-back, YOLOv8n
enabled, OCR replaced by a local stub with no delay. Locust, the stub and the API all
shared the same 2 vCPUs, so the API had less than the whole machine.

| Users | Requests | Failures | Throughput | Mean | P50 | P95 | P99 |
|---|---|---|---|---|---|---|---|
| 1 | 301 | 0 | 6.9 req/s | 146 ms | 140 ms | 180 ms | 200 ms |
| 4 | 583 | 0 | 13.2 req/s | 302 ms | 300 ms | 360 ms | 390 ms |

This measures the API layer and the detectors: upload handling, decoding, both
networks, validation, serialisation. With a real OCR model, latency and throughput
will be dominated by OCR.

## Not measured yet

| What | Why not | How |
|---|---|---|
| OCR latency (GPU and CPU) | No Ollama server reachable | `python benchmarks/benchmark_pipeline.py --images DIR --ocr ollama` |
| End-to-end plate reading accuracy | No OCR, and no ground-truth plate text for the test set | `python scripts/calibrate_confidence.py --images DIR --labels labels.csv` |
| Confidence calibration, threshold choice | Same | Same script: accuracy per confidence band and per accept threshold |
| Whether Ollama returns usable log-probabilities for `qwen2.5vl:3b` | Same | One request with `"logprobs": true`; the client handles both cases |
| Aspect-aware vs 220×70 rectification for OCR | Same | Calibration script with `ALPR_RECTIFY_MODE=aspect` and `fixed` |
| Load test with real OCR, and on the AWS target | No deployment | `benchmarks/run_load_test.sh` against the deployed URL (adapt host) |
