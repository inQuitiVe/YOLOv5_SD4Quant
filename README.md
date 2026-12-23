# FloatSD4-YOLO: YOLOv5 with 4-bit Weights

[![CI](https://github.com/inQuitiVe/floatsd4-yolo/actions/workflows/ci.yml/badge.svg)](https://github.com/inQuitiVe/floatsd4-yolo/actions/workflows/ci.yml)

**Why it is needed.** For each 640 × 640 image, the object detector YOLOv5s performs 8.2 billion multiplications with 28.9 MB of 32-bit floating-point (FP32) weights. A hardware accelerator pays for both, in multipliers and in memory. FloatSD4 reduces both with one format. It stores a weight in 4 bits as zero or a signed power of two, so a multiplication becomes an addition of exponents. The lab that developed the tools had used them on image classification, and whether the format holds for a larger and more complex model was open.

**What I contributed.** I brought the lab's FloatSD4 tools to YOLOv5 and found the steps that recover its accuracy without training. YOLOv5s keeps 89% of its mAP@.5, the main measure of detection accuracy in this project:

| YOLOv5s on COCO | FP32 | FloatSD4 | Change |
|---|---|---|---|
| Memory for all weights | 28.9 MB (14.5 MB in FP16) | 4.0 MB | **7.3× smaller** (3.6×) |
| Convolution multiplications per image | 8.2 billion | 0.7 billion | **91% fewer** |
| mAP@.5 | 0.545 | 0.485 | 0.060 lower |
| mAP@.5:.95 (stricter) | 0.344 | 0.278 | 0.066 lower |

Rounding the weights to FloatSD4 and the activations to 8-bit floating point leaves a detector that finds almost nothing (mAP@.5 0.012). Three steps bring it back to 0.485. They set the activation ranges from data (*calibration*), recompute the batch-norm statistics (*BN retune*), and keep two small layers in full precision. The first two use the validation images, without their labels.

**A larger FloatSD4 model can replace a smaller FP16 one.** YOLOv5m in FloatSD4 matches YOLOv5s in FP16 (mAP@.5 0.568 against 0.561) with 7.6× fewer multiplications and 23% less weight memory. In exchange, it performs 23.4 billion exponent additions and 3× as many accumulations.

![Accuracy against convolution multiplications per image for the five YOLOv5 sizes, in FP16 and in FloatSD4](assets/multiplications_vs_accuracy.png)

*The letters are the YOLOv5 sizes. Products with a FloatSD4 weight are exponent additions and are not counted, nor are batch normalization and the activation function. The accuracy is from the 2022 report, on the official YOLOv5 weights, where YOLOv5s falls from 0.561 to 0.449. The table above uses the weights retrained in this project.*

## At a glance

| Property | Value |
|---|---|
| Model and data | YOLOv5s, 640 px, COCO 2017 validation set (5,000 images) |
| Weights | 7.2 million, in FloatSD4 (4 bits): 0 or ±2<sup>e</sup>, seven exponents |
| Activations | FP8 (8-bit floating point): 1 sign, 4 exponent and 3 mantissa bits |
| Exception | The first and the last layer stay in full precision (3.2% of the weights, counted as FP16) |
| Training | None. Quantization-aware training was tried as well and gave less |
| Check it yourself | Weights are included, and no GPU is needed |

FP16 is 16-bit floating point. From here on, accuracy is written as mAP@.5 / mAP@.5:.95, the mean average precision. The first number accepts a box that overlaps the true box by 50%, the second averages over overlaps from 50% to 95%. "Layer" means one of the 25 numbered blocks of YOLOv5, from 0 (first) to 24 (last).

```mermaid
flowchart TB
    fp32["YOLOv5s with FP32 weights"]
    subgraph ptq [Post-training quantization]
        direction LR
        round["Round weights<br/>to FloatSD4"] --> cal["Calibration<br/>set the exponent range<br/>of each activation"]
        cal --> bn["BN retune<br/>recompute batch-norm<br/>statistics"]
    end
    subgraph qat [Quantization-aware training]
        direction LR
        fwd["Run with FloatSD4 weights<br/>and FP8 activations"] --> upd["Update an FP32 copy<br/>of the weights"]
        upd --> rnd["Round the copy<br/>to FloatSD4"]
        rnd --> fwd
    end
    rand["Random weights"] --> qat
    fp32 --> ptq
    ptq -->|optional| qat
    ptq --> out["Accuracy on COCO, bits of all weights"]
    qat --> out
```

## What I did

Individual project at National Taiwan University in 2022, advised by Prof. Tzi-Dar Chiueh. YOLOv5 is by Ultralytics. The two quantization packages, AutoSD 1.0 (`autoSD/`) and 2.0 (`int_quantization/`), come from his lab.

| Stage | Work | Where |
|---|---|---|
| Baseline | Retrained YOLOv5s in FP32 for 338 epochs | `results/training/yolov337/` |
| Integration | Put the quantizers into YOLOv5's training, validation and detection | `trainQAT.py`, `trainQPT.py`, `valQ.py`, `detectQ.py` |
| Optimizer | Extended the AutoSD optimizer to several parameter groups, which YOLOv5 needs | `autoSD/optim/` |
| Accuracy | Applied calibration and BN retune (see [Method](#method)), and searched for the layers to keep in full precision | [Design exploration](#design-exploration) |
| Second format | FloatSD4 weights with INT8 activations through AutoSD 2.0 | `Int8QPT.py`, `int8Q.py`, `int8Qsd.py` |
| Update in 2026 | FloatSD4 without CUDA, bug fixes, tests, and the accuracy measured again | `floatsd4.py`, `quant_model.py`, `tests/` |

## Design exploration

The numbers are from the 2022 course report ([PDF, Chinese](https://inquitive.github.io/assets/docs/floatsd4-yolo-report.pdf)), for the official YOLOv5s weights (0.561 / 0.361 before quantization). [Results](#results) uses other weights, so compare these numbers only within this table.

| Question | Options and accuracy | Choice and reason |
|---|---|---|
| How to recover accuracy without training? | Rounding only 0.118 / 0.052; with calibration and BN retune 0.405 / 0.201 | Both steps. Rounding alone breaks the model |
| Which layers stay in full precision? | None 0.405 / 0.201; first and last 0.449 / 0.250; also layer 1 0.453 / 0.253 | First and last (0 and 24). Adding layer 1 gains little more |
| Post-training or training? | Retraining for 10 epochs added at most 0.003, with a script that [clipped the weights](docs/experiments.md#what-was-wrong-in-the-2022-code) | Post-training for the comparison of all model sizes |

## Method

**Why powers of two.** A FloatSD4 weight is ±2<sup>e − offset</sup> with e = 0…6, or zero. The product with an activation only changes the sign and the exponent of the activation, so a hardware unit needs no multiplier. In post-training quantization, every layer has its own offset, which moves the seven exponents to where its weights are.

**Post-training quantization.** Rounding the weights changes the size of the activations. *Calibration* therefore records a histogram of each layer's input and sets its exponent range from the largest values. *BN retune* then runs images through the quantized model and recomputes the mean and variance of batch normalization.

**Quantization-aware training.** The network runs with FloatSD4 weights and FP8 activations, and the gradients are FP8 as well (5 exponent and 2 mantissa bits). The optimizer applies them to an FP32 copy of the weights and rounds the copy after each step, so small updates are not lost.

**FloatSD4 without CUDA.** The lab's rounding functions existed only as CUDA kernels. [`floatsd4.py`](floatsd4.py) repeats them with integer operations on the bits of each number, so the project also runs on a CPU or an Apple GPU.

## Experiments

| What is tested | How | Result | Command |
|---|---|---|---|
| FloatSD4 and FP8 rounding | Compared bit by bit with the lab's CUDA code, compiled as C++ | Equal (also in CI) | `pytest tests/test_floatsd4.py` |
| Quantization and training scripts | Short runs on two images, on a CPU | Run (also in CI) | `pytest tests/test_scripts.py` |
| FP32 accuracy | 5,000 validation images | Equal to the training log | see [Run it](#run-it) |
| 4-bit accuracy | Same images | See [Results](#results) | see [Run it](#run-it) |
| Memory for all weights | Bits counted for the five YOLOv5 sizes | Equal to the 2022 report | printed by `trainQPT.py` |
| Convolution multiplications per image | Counted in every convolution of the five sizes | See [All YOLOv5 sizes](#all-yolov5-sizes) | `python docs/plot_multiplications.py` |

**Not covered:**
- Calibration and BN retune use the validation images, without their labels, as in 2022. Images outside the test set would be a stricter test.
- The full trainings were not repeated. Parts of their logs are in `results/training/`.
- The CUDA kernels were not run again, only the same code compiled for a CPU.
- The report's results with INT8 activations are not used. Measured again, FloatSD4 weights with INT8 activations and layers 0 and 24 kept give 0.393 / 0.200, without BN retune ([details](docs/experiments.md#int8-activations)).
- INT8 weights were not measured. They would take 7.2 MB for YOLOv5s, against 4.0 MB in FloatSD4.
- No hardware was built. The multiplications are counted from the model, and energy and speed were not measured.

## Results

Unless marked as from the 2022 report, the values were measured in 2026 on the included YOLOv5s weights, which were retrained in this project.

### Insights

1. **Quantize a larger model instead of choosing a smaller one.** In the 2022 report, YOLOv5x with FloatSD4 is more accurate than YOLOv5m in FP16 (0.649 against 0.635). It takes about the same weight memory (44.3 against 42.3 MB) and 13.6× fewer multiplications. The price is 101 billion exponent additions per image.
2. **BN retune recovers most of the accuracy.** Rounding shifts the statistics that batch normalization relies on. With rounding alone almost nothing is detected, and calibration adds little. Recomputing the statistics brings mAP@.5 from 0.015 to 0.431.
3. **Two small layers are worth keeping.** The first and the last layer hold 3.2% of the weights. Keeping them in full precision adds 0.054 to mAP@.5.
4. **Larger models lose less.** In the 2022 report, mAP@.5 falls by 0.175 for the smallest model, YOLOv5n, and by 0.034 for the largest, YOLOv5x.
5. **Measure the weights that will be deployed.** The training log gives 0.368 / 0.206 for quantization-aware training, but it scored an FP32 average of the weights. The 4-bit weights reach 0.309 / 0.147.

### YOLOv5s

| Method | Layers in full precision | Accuracy |
|---|---|---|
| FP32 | all | 0.545 / 0.344 |
| Rounding only | none | 0.012 / 0.006 |
| + calibration | none | 0.015 / 0.008 |
| + BN retune | none | 0.431 / 0.225 |
| **+ first and last layer kept** | **0 and 24** | **0.485 / 0.278** |
| Quantization-aware training\* | none | 0.309 / 0.147 |

\*Trained for 31 epochs from random weights. The FP32 model was trained for 338.

![Detections with FP32 weights and with FloatSD4 weights](assets/fp32_vs_floatsd4.jpg)

*Post-training quantized YOLOv5s. On this image it finds the same five objects as the FP32 model.*

### All YOLOv5 sizes

From the 2022 report, on the official weights, with layers 0 and 24 in full precision. The memory and the multiplications were computed again in 2026.

| Model | Original accuracy | FloatSD4 accuracy | Weight memory, FP16 → FloatSD4 (MB) | Convolution multiplications per image (billions) |
|---|---|---|---|---|
| YOLOv5n | 0.451 / 0.268 | 0.276 / 0.131 | 3.7 → 1.1 | 2.2 → 0.4 |
| YOLOv5s | 0.561 / 0.361 | 0.449 / 0.250 | 14.5 → 4.0 | 8.2 → 0.7 |
| YOLOv5m | 0.635 / 0.441 | 0.568 / 0.362 | 42.3 → 11.1 | 24.4 → 1.1 |
| YOLOv5l | 0.668 / 0.479 | 0.626 / 0.421 | 93.1 → 24.0 | 54.5 → 1.4 |
| YOLOv5x | 0.683 / 0.496 | 0.649 / 0.445 | 173.4 → 44.3 | 102.7 → 1.8 |

[docs/experiments.md](docs/experiments.md) has the layer search, the results with INT8 activations, the training logs and the errors found in the 2022 code.

## Run it

Python 3.10 or later. The tests and the detection need no GPU:

```bash
git clone https://github.com/inQuitiVe/floatsd4-yolo.git
cd floatsd4-yolo
pip install -r requirements.txt pytest
pytest tests
python detectQ.py   # quantization-aware weights on two sample images, writes to runs/detect
```

The accuracy needs the COCO validation set (1 GB), in `datasets/` next to this repository. If it is missing, YOLOv5 downloads all of COCO (27 GB) instead.

```bash
mkdir -p ../datasets
curl -L https://github.com/ultralytics/yolov5/releases/download/v1.0/coco2017labels.zip -o labels.zip
curl -L http://images.cocodataset.org/zips/val2017.zip -o val2017.zip
unzip -q labels.zip -d ../datasets
unzip -q val2017.zip -d ../datasets/coco/images

# FP32, 0.545 / 0.344
python val.py --data data/coco.yaml --weights weights/yolov5s-fp32.pt --batch-size 8
# Post-training quantization, 0.485 / 0.278
python trainQPT.py --data data/coco.yaml --weights weights/yolov5s-fp32.pt --batch-size 8 \
    --calibration --bn_retune --black_list 0 24
# Quantization-aware training, 0.309 / 0.147
python valQ.py --data data/coco.yaml --batch-size 8
```

The accuracy is in the line `all`. YOLOv5 may also install `pycocotools` and print a second value from it. Add `--device mps` on a Mac or `--device 0` for a CUDA GPU. `trainQPT.py` took about 30 minutes on an Apple GPU. The CUDA kernels also need `ninja`.

```
floatsd4.py, quant_model.py   FloatSD4 on any device, shared steps
trainQPT.py                   post-training quantization
trainQAT.py, trainQRT.py      training and retraining with FloatSD4
Int8QPT.py, int8Q*.py         FloatSD4 weights with INT8 activations
valQ.py, detectQ.py           accuracy and detection of a quantized model
autoSD/, int_quantization/    the lab's quantization packages
mnist_ex.py, param_test.py    small MNIST example for AutoSD 2.0
weights/, results/            FP32 and 4-bit weights, training logs
tests/, docs/                 tests and detailed experiments
```

The other files are from YOLOv5.

## Credits

- YOLOv5 by [Ultralytics](https://github.com/ultralytics/yolov5), GPL-3.0, which is also the license of this repository.
- FloatSD4 follows P.-C. Lin et al., "FloatSD: A new weight representation and associated update method for efficient convolutional neural network training", IEEE JETCAS 9(2), 2019.
- `autoSD/` and `int_quantization/` are from the lab of Prof. Tzi-Dar Chiueh at National Taiwan University. AutoSD 2.0 adapts the quantization package of [PyTorch](https://github.com/pytorch/pytorch) (BSD-3-Clause).
- BN retune and calibration follow X. Sun et al., "Hybrid 8-bit floating point (HFP8) training and inference for deep neural networks", NeurIPS 2019.
- Data: [COCO 2017](https://cocodataset.org).
