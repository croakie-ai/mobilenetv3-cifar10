# MobileNetV3 on CIFAR-10

A small MobileNetV3 (4 bneck blocks + the efficient head) implemented in PyTorch and trained on CIFAR-10 with three optimizers at two learning rates, based on Howard et al., [*Searching for MobileNetV3*](https://arxiv.org/abs/1905.02244), ICCV 2019.

Deep Learning Lab project, UPES Dehradun (Group 3: Punya Jain, Yugal Mahajan, Anudhairya).

## Model

Four bneck blocks taken from rows 1, 2, 4 and 5 of the MobileNetV3-Small table, a 16-filter stem and the efficient last stage. **343,186 parameters.**

| Part | Operation | Output (C×H×W) |
|---|---|---|
| Input | CIFAR-10 image | 3×32×32 |
| Stem | 3×3 conv, 16 filters, BN, h-swish | 16×32×32 |
| Block 1 | 3×3 depthwise, exp 16, SE, ReLU, stride 1, residual | 16×32×32 |
| Block 2 | 3×3 depthwise, exp 72, ReLU, stride 2 | 24×16×16 |
| Block 3 | 5×5 depthwise, exp 96, SE, h-swish, stride 2 | 40×8×8 |
| Block 4 | 5×5 depthwise, exp 240, SE, h-swish, stride 1, residual | 40×8×8 |
| Head | 1×1 conv 40→240 → global avg pool → FC 1024 → dropout 0.2 → FC 10 | 10 |

Each bneck block: 1×1 expansion → depthwise k×k → squeeze-and-excite (¼ size, hard-sigmoid) → linear 1×1 projection → residual when stride is 1 and shapes match.

Changes from the paper: 32×32 inputs and 10 classes instead of 224×224 and 1000, 4 blocks instead of 11, and the image is downsampled only twice so it is not reduced to 1×1 too early.

## Results (150 epochs each)

| Optimizer | LR | Final test acc | Best test acc (epoch) | Final train acc |
|---|---|---|---|---|
| Adam | 1e-3 | **81.35%** | **82.19%** (148) | 95.80% |
| SGD + momentum (0.9) | 1e-3 | 77.53% | 77.80% (149) | 79.87% |
| SGD | 1e-3 | 46.99% | 46.99% (150) | 47.41% |
| Adam | 1e-5 | 59.08% | 59.17% (148) | 59.07% |
| SGD + momentum (0.9) | 1e-5 | 21.53% | 21.67% (149) | 21.35% |
| SGD | 1e-5 | 12.37% | 12.37% (150) | 11.78% |

![Test accuracy vs epoch](figures/test_acc_all.png)

- **Adam** learns fastest at both learning rates (72% by epoch 10, 80% by epoch 33) and is the least affected by a small learning rate.
- **Momentum** makes SGD much faster than plain SGD; SGD + momentum is still improving at epoch 150.
- **LR 1e-5** is too small for all three optimizers within 150 epochs; plain SGD at 1e-5 barely learns (loss ≈ ln 10).
- **Adam at 1e-3 overfits** (train 95.8% vs test ~81%, test loss rising after epoch 33); the other runs are still underfitting.

More graphs are in [`figures/`](figures/), and per-epoch numbers for every run are in [`logs/`](logs/).

## Training setup

Batch size 128 · cross-entropy loss · constant learning rate · no weight decay · random crop (pad 4) + horizontal flip · per-channel normalisation from the training set · seed 42 · trained on an NVIDIA RTX 3050 Laptop GPU (~11 s per epoch).

## Files

| File | What it does |
|---|---|
| `dataset.py` | CIFAR-10 loading, augmentation, normalisation (with a fast GPU loader) |
| `model.py` | h-swish, squeeze-and-excite, bneck block, MobileNetV3Mini |
| `loss.py` | cross-entropy loss |
| `main.py` | trains and evaluates one run, logs a CSV per epoch, saves resumable checkpoints |
| `plot.py` | draws the graphs and writes `figures/results.csv` |
| `run_all.bat` | runs all 6 experiments, then `plot.py` |

## How to run

CIFAR-10 goes in `data/cifar10/training/<class>/*.png` and `data/cifar10/test/<class>/*.png`.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt        # install the CUDA build of torch for GPU training
python dataset.py                      # data self-test
python model.py                        # model self-test: shapes + parameter count
python main.py --opt adam --lr 1e-3    # one run (150 epochs)
run_all.bat                            # all 6 runs + graphs
```