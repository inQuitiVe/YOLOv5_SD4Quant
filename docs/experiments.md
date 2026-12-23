# Experiments in detail

Accuracy is written as mAP@.5 / mAP@.5:.95 on the COCO 2017 validation set. "Report" marks values of the 2022 course report ([PDF, Chinese](https://inquitive.github.io/assets/docs/floatsd4-yolo-report.pdf)). They were measured on the official Ultralytics weights and were not recomputed, except for the model sizes. "Recomputed" marks values measured again in 2026 with the code in this repository.

- [Model size](#model-size)
- [Multiplications per image](#multiplications-per-image)
- [Recomputed accuracy](#recomputed-accuracy)
- [Which layers to keep in full precision](#which-layers-to-keep-in-full-precision)
- [All YOLOv5 sizes](#all-yolov5-sizes)
- [INT8 activations](#int8-activations)
- [Training records](#training-records)
- [What was wrong in the 2022 code](#what-was-wrong-in-the-2022-code)

## Model size

Bits of all weights. A FloatSD4 weight counts 4 bits and every other weight 16. The first and the last layer (0 and 24) stay in FP16. Biases are not counted. All ten recomputed values are equal to the report.

| Model | FP16 | FloatSD4 | Smaller by |
|---|---|---|---|
| YOLOv5n | 29,866,240 | 8,915,200 | 3.35× |
| YOLOv5s | 115,601,920 | 31,797,760 | 3.64× |
| YOLOv5m | 338,742,528 | 89,081,088 | 3.80× |
| YOLOv5l | 744,526,848 | 192,058,368 | 3.88× |
| YOLOv5x | 1,387,267,840 | 354,307,840 | 3.92× |

## Multiplications per image

Products of a weight and an activation in all convolutions, for a 640 × 640 image. Batch normalization and the activation function are not counted. With FloatSD4, only layers 0 and 24 still multiply, and the other products are exponent additions. [`plot_multiplications.py`](plot_multiplications.py) counts them and draws the figure in the README.

| Model | All products (billion) | Multiplications with FloatSD4 (billion) | Fewer by |
|---|---|---|---|
| YOLOv5n | 2.23 | 0.36 | 83.9% |
| YOLOv5s | 8.22 | 0.72 | 91.2% |
| YOLOv5m | 24.44 | 1.08 | 95.6% |
| YOLOv5l | 54.50 | 1.44 | 97.4% |
| YOLOv5x | 102.72 | 1.80 | 98.2% |

## Recomputed accuracy

All rows use the retrained YOLOv5s in `weights/`, all 5,000 validation images at 640 px, batch size 8 and an Apple GPU. The mAP is computed by YOLOv5's own code, not by pycocotools. The options of each row are in [`results/recomputed.csv`](../results/recomputed.csv). The kept layers were computed in FP32, but their weights come from an FP16 file and need only 16 bits.

| Weights | Activations | Layers kept | Steps | mAP |
|---|---|---|---|---|
| FP32 | FP32 | all | – | 0.545 / 0.344 |
| FloatSD4 | FP8 | none | rounding only | 0.012 / 0.006 |
| FloatSD4 | FP8 | none | + calibration | 0.015 / 0.008 |
| FloatSD4 | FP8 | none | + BN retune | 0.431 / 0.225 |
| **FloatSD4** | **FP8** | **0 and 24** | **calibration and BN retune** | **0.485 / 0.278** |
| FloatSD4 | FP8 | none | quantization-aware training | 0.309 / 0.147 |

As in 2022, calibration and BN retune use the validation images, without their labels.

## Which layers to keep in full precision

Report, AutoSD 1.0, with calibration and BN retune. Quantizing every layer gives 0.405 / 0.201 for YOLOv5s.

One layer kept in full precision, YOLOv5s:

| Layer kept | mAP |
|---|---|
| 0 (input) | 0.414 / 0.209 |
| 1 | 0.412 / 0.206 |
| 2 | 0.414 / 0.207 |
| 4 | 0.419 / 0.210 |
| 9 | 0.407 / 0.203 |
| 11, 12 | no change |
| 13 | 0.411 / 0.207 |
| **24 (output)** | **0.437 / 0.241** |

Several layers kept. The report does not define its labels "w/o CSP" and "all".

| Layers kept | YOLOv5s | YOLOv5x |
|---|---|---|
| None | 0.405 / 0.201 | 0.630 / 0.390 |
| **0 and 24** (chosen) | **0.449 / 0.250** | **0.649 / 0.445** |
| 0, 1 and 24 | 0.453 / 0.253 | 0.650 / 0.446 |
| "w/o CSP" | 0.462 / 0.259 | 0.651 / 0.447 |
| "all" | 0.532 / 0.331 | 0.671 / 0.479 |

## All YOLOv5 sizes

Report, post-training quantization with layers 0 and 24 kept.

| Model | Original | AutoSD 1.0 |
|---|---|---|
| YOLOv5n | 0.451 / 0.268 | 0.276 / 0.131 |
| YOLOv5s | 0.561 / 0.361 | 0.449 / 0.250 |
| YOLOv5m | 0.635 / 0.441 | 0.568 / 0.362 |
| YOLOv5l | 0.668 / 0.479 | 0.626 / 0.421 |
| YOLOv5x | 0.683 / 0.496 | 0.649 / 0.445 |

## INT8 activations

FloatSD4 weights with INT8 activations, through AutoSD 2.0. The activation ranges come from the first 32 batches, and there is no BN retune. Recomputed:

| Weights | Layers kept | mAP |
|---|---|---|
| FP32 | all | 0.537 / 0.312 |
| FloatSD4 | 0 and 24 | 0.393 / 0.200 |
| FloatSD4 | none | 0.266 / 0.126 |

On a Mac, set `PYTORCH_ENABLE_MPS_FALLBACK=1` for `Int8QPT.py`, since one operation runs on the CPU.

The report gives 0.532 / 0.330 for YOLOv5s after post-training quantization with AutoSD 2.0. That value is not used here. The first two versions of `Int8QPT.py` in this repository (May 2022) rounded only the activations, and the third stops with an error, so the value may not describe 4-bit weights. It is close to the first row above. Which version produced it is not recorded.

## Training records

`results/training/` holds the settings and the accuracy per epoch of five runs. The accuracy is the one logged during training.

| Folder | Run | Epochs logged | Last epoch |
|---|---|---|---|
| `yolov337` | FP32 on COCO, last part of the run | 314–337 | 0.545 / 0.344 |
| `coco1` | FloatSD4 training on COCO, from random weights | 0–10 | 0.266 / 0.141 |
| `yoloQ30` | The same training after three restarts | 23–30 | 0.368 / 0.206 |
| `exp247` | FloatSD4 training on COCO128 (128 images) | 0–313 | 0.216 / 0.084 |
| `exp246` | FloatSD4 training on COCO128 | 0–64 | 0.006 / 0.001 |

The report gives 0.551 / 0.350 for the retrained FP32 model. The included weights are the last epoch of `yolov337`, and this log does not contain 0.551.

`weights/yolov5s-fp32.pt` comes from `yolov337` and `weights/yolov5s-qat-floatsd4.pt` from `yoloQ30`.

The FloatSD4 values above were measured on the *EMA*, the FP32 average of the weights that YOLOv5 keeps during training. Measured again, the EMA of `yoloQ30` gives 0.367 / 0.206, equal to the log. The 4-bit weights of the same checkpoint give 0.309 / 0.147.

## What was wrong in the 2022 code

| Script | Problem | Now |
|---|---|---|
| `trainQAT.py`, June 2022 version | The optimizer updated one copy of the model and the training ran on another, so the weights never changed. The included weights are older and not affected. | One model |
| `trainQAT.py`, `trainQRT.py`, `int8Q.py`, `int8Qsd.py` | Validation scored the EMA, which has FP32 weights | Scores the quantized model |
| `trainQAT.py`, `trainQRT.py` | The end of the training replaced the 4-bit weights by the EMA | Keeps the 4-bit weights |
| `trainQAT.py`, `trainQRT.py` | Starting from post-training weights clipped them to ±0.25 and ignored the layers kept in full precision | Uses their exponent ranges and kept layers |
| `int8Q.py`, `int8Qsd.py` | Saving a checkpoint left the model in FP16 | Saves a copy |
| `trainQPT.py` | The exponent ranges found by calibration were not saved | Saved and loaded |
| `valQ.py`, `detectQ.py` | A checkpoint with other names loaded nothing, without an error | An error |
| `Int8QPT.py` | The first two versions rounded only the activations, and the third stopped with an error | Rounds weights and activations |
| `autoSD/` | Rounding needed a CUDA GPU | [`floatsd4.py`](../floatsd4.py) runs on any device |

`trainQAT.py` from random weights still uses one fixed exponent range, with 0.25 as the largest weight, for every channel. In the included weights, the range differs from layer to layer.
