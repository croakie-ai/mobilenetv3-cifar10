# MobileNetV3 on CIFAR-10: Code Spec for Phase 0 and Phase 1

**Group:** Yugal · Punya · Anudhairya
**Goal of Phase 0 + 1:** every file written and tested on its own, so that in Phase 2 they plug together without changes.

> **How to use this with your AI:** copy **Section 0 (shared rules)** + **your own file's section** into ChatGPT/Claude and say:
> *"Write this Python file exactly to this spec. Do not rename anything. Include the self-test under `if __name__ == "__main__":`. Explain each part briefly."*
> Then **read and understand** the code. Sir can ask anyone about their file.

---

## Who writes what

| File | Owner | Depends on | Test it alone with |
|---|---|---|---|
| `dataset.py` | **Anudhairya** | nothing | `python dataset.py` |
| `model.py` | **Yugal** | nothing | `python model.py` |
| `loss.py` | **Punya** | nothing | `python loss.py` |
| `main.py` | **Punya** | imports `dataset.py`, `model.py`, `loss.py` (only in Phase 2) | `python main.py --dummy --opt adam --lr 1e-3 --epochs 2` |
| `plot.py` | **Anudhairya** | only reads CSV files | `python plot.py --make_fake` |

`dataset.py`, `model.py`, `loss.py` and `plot.py` are **independent**. `main.py` is the only **dependent** file, but it can be tested with dummy data and a dummy model before the others are ready.

---

## Section 0: Shared rules (everyone reads this)

### 0.1 Environment
- Google Colab with a **GPU** (Runtime → Change runtime type → T4 GPU).
- Python 3.10+, PyTorch 2.x, torchvision. Allowed libraries: `torch`, `torchvision`, `numpy`, `pandas`, `matplotlib`. **No other packages.**
- Device: `torch.device("cuda" if torch.cuda.is_available() else "cpu")`.

### 0.2 GitHub repo structure (everyone uses exactly this)
Repo name: `mobilenetv3_cifar10`
```
mobilenetv3_cifar10/
├── README.md         ← this spec
├── requirements.txt
├── .gitignore
├── dataset.py        ← Anudhairya
├── model.py          ← Yugal
├── loss.py           ← Punya
├── main.py           ← Punya
├── plot.py           ← Anudhairya
├── logs/             ← CSV files from main.py (COMMITTED, small)
├── figures/          ← graphs from plot.py (COMMITTED)
├── data/             ← dataset, NOT committed (too big)
│   └── cifar10/
│       ├── training/   (10 class folders, 50,000 PNGs)
│       └── test/       (10 class folders, 10,000 PNGs)
└── checkpoints/      ← NOT committed
```

**`requirements.txt`**
```
torch
torchvision
numpy
pandas
matplotlib
```

**`.gitignore`**
```
data/
checkpoints/
logs_fake/
__pycache__/
*.pyc
.ipynb_checkpoints/
logs/*_dummy.csv
```

### 0.3 Git workflow (keep it simple)
- Everyone works **only on their own files**, so there are no merge conflicts. Push straight to `main`.
- Before you start: `git pull`. After you finish: `git add <your files>` → `git commit -m "dataset.py: loaders + self-test"` → `git push`.
- **Never commit** the dataset or checkpoints (the `.gitignore` handles this).
- Use clear commit messages. Sir may look at the commit history as progress.

### 0.4 Running in Colab
The dataset zip stays on Google Drive (or upload it), and the code comes from GitHub:
```
# 1. get the code
!git clone https://github.com/<owner>/mobilenetv3_cifar10.git
%cd /content/mobilenetv3_cifar10

# 2. get the data onto Colab's local disk (fast; never train from Drive directly)
from google.colab import drive; drive.mount('/content/drive')
!cp /content/drive/MyDrive/<your-folder>/cifar10.zip /content/
!mkdir -p data && unzip -q /content/cifar10.zip -d data/

# 3. run
!python dataset.py --data_dir data/cifar10
```
The zip contains `cifar10/training/...` and `cifar10/test/...`, so `data_dir` is `data/cifar10`.
To get new code after a teammate pushes: `!git pull`.

**Getting results back into the repo:** after a training run, download `logs/<run>.csv` from the Colab file panel and either push it from your laptop or upload it on GitHub's web page (Add file → Upload files → `logs/`). Pushing from Colab works too, but it needs a GitHub personal access token, so don't paste tokens into shared notebooks.

### 0.3 The contracts (do NOT change these names or signatures)
```python
# dataset.py
def get_loaders(data_dir: str, batch_size: int = 128, num_workers: int = 2) -> tuple[DataLoader, DataLoader]:
    """returns (train_loader, test_loader)"""

# model.py
class MobileNetV3Mini(nn.Module):
    def __init__(self, num_classes: int = 10, dropout: float = 0.2): ...
    def forward(self, x):   # x: [B, 3, 32, 32]  ->  returns [B, num_classes] raw logits (NO softmax)

# loss.py
def get_loss() -> nn.Module:
    """returns nn.CrossEntropyLoss()"""
```

**CSV log format** (written by `main.py`, read by `plot.py`):
- File name: `logs/{opt}_lr{lr}.csv`, where `opt` is `sgd`, `sgdm` or `adam` and `lr` is formatted with `:g` (e.g. `sgd_lr0.001.csv`, `adam_lr1e-05.csv`)
- Columns, in this exact order:
```
epoch,train_loss,train_acc,test_loss,test_acc,epoch_time_sec
```
- `epoch` starts at 1. Accuracies are **percentages (0–100)**. Losses are the average per image.

### 0.4 Fixed experiment settings (same for all 6 runs)
| Setting | Value |
|---|---|
| Batch size | 128 |
| Epochs | 150 |
| Seed | 42 |
| Learning rates | `1e-3` and `1e-5` |
| Optimizers | `sgd` = SGD, momentum 0 · `sgdm` = SGD, momentum 0.9 · `adam` = Adam (default betas) |
| Weight decay | 0 (all runs) |
| LR scheduler | **none** (constant LR, so only optimizer + LR change) |

| Run | Command | Who runs it |
|---|---|---|
| 1 | `--opt sgd --lr 1e-3` | Anudhairya |
| 2 | `--opt sgdm --lr 1e-3` | Punya |
| 3 | `--opt adam --lr 1e-3` | Yugal |
| 4 | `--opt sgd --lr 1e-5` | Anudhairya |
| 5 | `--opt sgdm --lr 1e-5` | Punya |
| 6 | `--opt adam --lr 1e-5` | Yugal |

---

## Section 1: `dataset.py` (Anudhairya)

**Job:** load the CIFAR-10 images from the folders and give them out in batches.

### Requirements
- Use `torchvision.datasets.ImageFolder` for `os.path.join(data_dir, "training")` and `os.path.join(data_dir, "test")`.
- **CIFAR-10 normalisation values:**
  - `MEAN = (0.4914, 0.4822, 0.4465)`
  - `STD = (0.2470, 0.2435, 0.2616)`
- **Train transforms**, in this order:
  1. `RandomCrop(32, padding=4)`
  2. `RandomHorizontalFlip()`
  3. `ToTensor()`
  4. `Normalize(MEAN, STD)`
- **Test transforms:** `ToTensor()`, then `Normalize(MEAN, STD)`. No augmentation.
- `get_loaders(data_dir, batch_size=128, num_workers=2)` returns `(train_loader, test_loader)`:
  - **train loader:** `shuffle=True`
  - **test loader:** `shuffle=False`
  - **both:** `pin_memory=torch.cuda.is_available()` and `persistent_workers=(num_workers > 0)`
- Also provide `get_class_names(data_dir) -> list[str]`, which returns the 10 class names in ImageFolder order (alphabetical).
- **Speed check:** if one training epoch later takes more than ~90 s on a T4, add an optional in-memory mode (`cache=True`). It loads all images once into a `uint8` tensor and applies the same transforms. It's optional, so do it only if needed.

### Self-test (`python dataset.py`)
Must print:
```
train images: 50000   test images: 10000
classes: ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
batch images: torch.Size([128, 3, 32, 32])   batch labels: torch.Size([128])
pixel range after normalise: about -2.0 to 2.1
```
(The self-test may take a `--data_dir` argument with default `./data/cifar10`.)

---

## Section 2: `model.py` (Yugal)

**Job:** the MobileNetV3 network: 4 bneck blocks from MobileNetV3-Small, adapted for 32×32 images.

### Building pieces
1. **`HSigmoid`:** `relu6(x + 3) / 6`
2. **`HSwish`:** `x * relu6(x + 3) / 6`
3. **`SqueezeExcite(channels)`:**
   - squeeze size = `make_divisible(channels // 4, 8)`, where `make_divisible(v, 8)` rounds to the nearest multiple of 8 and never goes more than 10% below `v`
   - `AdaptiveAvgPool2d(1)` → `Conv2d(channels, squeeze, 1, bias=True)` → `ReLU` → `Conv2d(squeeze, channels, 1, bias=True)` → `HSigmoid`
   - multiply the input by the result
4. **`Bneck(in_c, exp_c, out_c, kernel, use_se, activation, stride)`:**
   - **expand:** if `exp_c != in_c`, `Conv2d(in_c, exp_c, 1, bias=False)` → `BatchNorm2d` → activation (skipped when equal)
   - **depthwise:** `Conv2d(exp_c, exp_c, kernel, stride, padding=kernel//2, groups=exp_c, bias=False)` → `BatchNorm2d` → activation
   - **SE:** `SqueezeExcite(exp_c)` if `use_se`
   - **project:** `Conv2d(exp_c, out_c, 1, bias=False)` → `BatchNorm2d`, with **no activation**
   - **residual:** add the input to the output if `stride == 1 and in_c == out_c`
   - `activation` is either `nn.ReLU` or `HSwish`
5. All `BatchNorm2d` use `momentum=0.01, eps=0.001`, as in the paper.

### Exact architecture
| Layer | Kernel | in → exp → out | SE | Activation | Stride | Output shape |
|---|---|---|---|---|---|---|
| Stem | 3×3 conv (padding 1, bias=False) + BN | 3 → 16 | – | HSwish | **1** | 16×32×32 |
| Block 1 | 3×3 | 16 → 16 → 16 | ✓ | ReLU | **1** | 16×32×32 (+ residual) |
| Block 2 | 3×3 | 16 → 72 → 24 | – | ReLU | 2 | 24×16×16 |
| Block 3 | 5×5 | 24 → 96 → 40 | ✓ | HSwish | 2 | 40×8×8 |
| Block 4 | 5×5 | 40 → 240 → 40 | ✓ | HSwish | 1 | 40×8×8 (+ residual) |
| Head conv | 1×1 conv + BN | 40 → 240 | – | HSwish | 1 | 240×8×8 |
| Pool | AdaptiveAvgPool2d(1) + flatten | – | – | – | – | 240 |
| Classifier | Linear(240, 1024) → HSwish → Dropout(0.2) → Linear(1024, 10) | – | – | – | – | 10 |

### Weight initialisation
- **Conv:** `kaiming_normal_(mode="fan_out")`, biases set to 0
- **BatchNorm:** weight 1, bias 0
- **Linear:** `normal_(0, 0.01)`, bias 0

### Self-test (`python model.py`)
- Feed `torch.randn(2, 3, 32, 32)` and print the shape after each layer. The output must be `torch.Size([2, 10])`.
- Print the trainable parameter count. It should be **343,186** with this exact spec, or very close.

---

## Section 3: `loss.py` (Punya)

```python
import torch.nn as nn
def get_loss():
    return nn.CrossEntropyLoss()
```
- The model outputs **raw logits**. Do **not** apply softmax before this loss (CrossEntropyLoss already includes it).

**Self-test (`python loss.py`):** random logits `[4, 10]` and random labels `[4]` give a single number of about 2.3.

---

## Section 4: `main.py` (Punya)

**Job:** the training loop. It trains one run (one optimizer + one LR), logs every epoch and saves checkpoints.

### Command-line arguments (argparse)
| Argument | Default | Notes |
|---|---|---|
| `--data_dir` | `./data/cifar10` | |
| `--opt` | **required** | `sgd`, `sgdm`, `adam` |
| `--lr` | **required** | float |
| `--epochs` | 150 | |
| `--batch_size` | 128 | |
| `--num_workers` | 2 | |
| `--seed` | 42 | |
| `--log_dir` | `./logs` | |
| `--ckpt_dir` | `./checkpoints` | |
| `--resume` | flag | continue from the last checkpoint of this run |
| `--dummy` | flag | test mode: fake data + tiny fake model, so it works before the other files exist |

### Behaviour
1. **Seed:**
   - set `random.seed`, `numpy.random.seed` and `torch.manual_seed`
   - set `torch.backends.cudnn.benchmark = True`
2. **Data and model:**
   - **without `--dummy`:** `from dataset import get_loaders` and `from model import MobileNetV3Mini` (import *inside* the function, so `--dummy` works even if those files don't exist yet)
   - **with `--dummy`:**
     - data: `torchvision.datasets.FakeData(size=512, image_size=(3,32,32), num_classes=10, transform=ToTensor())` for both train and test
     - model: `nn.Sequential(nn.Flatten(), nn.Linear(3*32*32, 10))`
3. **Loss:** `from loss import get_loss`.
4. **Optimizer:**
   - `sgd`: `SGD(params, lr, momentum=0)`
   - `sgdm`: `SGD(params, lr, momentum=0.9)`
   - `adam`: `Adam(params, lr)`
   - weight decay 0 for all; **no scheduler**
5. **Each epoch:**
   - **Train:** `model.train()`; for every batch: move to the device, `zero_grad`, forward, loss, `backward`, `step`. Accumulate the total loss (weighted by batch size) and the number of correct predictions.
   - **Evaluate:** `model.eval()` under `torch.no_grad()` on the test loader. Accumulate the same totals.
   - **Log:** append one row to `logs/{opt}_lr{lr:g}.csv` (add `_dummy` to the name in dummy mode) with the 6 columns from Section 0.3, and flush.
   - **Print** one line per epoch:
     ```
     [adam lr=0.001] epoch 12/150  train_loss 0.812  train_acc 71.4%  test_loss 0.905  test_acc 68.9%  (23.1s)
     ```
6. **Checkpoints:**
   - Every 10 epochs and at the end, save `checkpoints/{run}_last.pt` with `{"epoch", "model_state", "optimizer_state"}`.
   - With `--resume`, load it and continue from `epoch + 1`. Append to the existing CSV **without duplicating rows** (drop any rows with `epoch > saved epoch` first).
7. At the end, print the best test accuracy and the epoch it happened.

### Self-test (`python main.py --dummy --opt adam --lr 1e-3 --epochs 2`)
- Runs 2 epochs without errors.
- Creates `logs/adam_lr0.001_dummy.csv` with a header row + 2 data rows.
- Creates `checkpoints/adam_lr0.001_dummy_last.pt`.
- Then test `--resume` with `--epochs 3`. It should continue at epoch 3, and the CSV should end up with 3 rows.

---

## Section 5: `plot.py` (Anudhairya)

**Job:** turn the 6 CSV logs into graphs and a results table for the report.

### Arguments
- `--log_dir` (default `./logs`), `--fig_dir` (default `./figures`)
- `--make_fake`: generate 6 **fake** CSVs into `./logs_fake/` with smooth made-up curves, then plot from there. This is for testing only, never for the report.

### Reading the files
- Read every `*.csv` in `log_dir`, ignoring files containing `_dummy`.
- Get the optimizer and LR from the file name (`sgd_lr0.001.csv` gives `sgd`, `0.001`).
- **Labels:**
  - `sgd` → "SGD"
  - `sgdm` → "SGD + momentum"
  - `adam` → "Adam"
  - LR shown as `1e-3` / `1e-5`
- **Styling:** each optimizer gets its own **colour**. Line style shows the LR: **solid** for 1e-3, **dashed** for 1e-5.

### Outputs (PNG, 150 dpi, in `fig_dir`)
1. `test_acc_all.png`: test accuracy vs epoch, all 6 runs.
2. `train_loss_all.png`: training loss vs epoch, all 6 runs, with a log-scale y-axis.
3. `test_acc_by_lr.png`: 2 side-by-side panels (LR 1e-3 | LR 1e-5), 3 optimizers each.
4. `train_vs_test_best.png`: for the run with the highest test accuracy, train accuracy vs test accuracy (shows overfitting).
5. `results.csv`, also printed as a table, with these columns:
   ```
   run, optimizer, lr, best_test_acc, best_epoch, final_train_acc, final_test_acc, avg_epoch_time_sec
   ```

All graphs need axis labels (`Epoch`, `Accuracy (%)`, `Loss`), a title and a legend.

### Self-test (`python plot.py --make_fake`)
Creates the 4 PNGs and `results.csv` from fake data without errors.

---

## Phase 0 checklist (do this first, all together)
- [ ] Create one shared folder (GitHub repo or Google Drive) with the structure in 0.2.
- [ ] Everyone confirms the names in **0.3**. This document *is* the agreement.
- [ ] Everyone opens Colab with a GPU and copies + unzips the dataset as in 0.2.

## Phase 1 "done" checklist
- [ ] `python dataset.py` prints the shapes and 10 classes (Anudhairya)
- [ ] `python model.py` prints output `[2, 10]` and about 343K parameters (Yugal)
- [ ] `python loss.py` prints about 2.3 (Punya)
- [ ] `python main.py --dummy --opt adam --lr 1e-3 --epochs 2` works, and so does the `--resume` test (Punya)
- [ ] `python plot.py --make_fake` makes 4 graphs + a table (Anudhairya)
- [ ] All files uploaded to the shared folder

**Next, Phase 2 (Yugal):** run `python main.py --opt adam --lr 1e-3 --epochs 2` with the real data and model, check the loss goes down, and note the time per epoch. Then everyone starts their 2 runs.
