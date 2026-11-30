"""
model.py - MobileNetV3 (4 bneck blocks) for CIFAR-10.

Built bottom-up, like Lego:
    make_divisible           helper: rounds the SE size to a multiple of 8
    HSigmoid, HSwish         V3's cheap activations
    SqueezeExcite            channel attention (gives each channel a 0-1 weight)
    Bneck                    ONE MobileNetV3 block: expand -> depthwise -> SE -> project -> skip
    MobileNetV3Mini          stem -> 4 Bneck blocks -> head -> 10 class scores

Shapes for one CIFAR-10 image (PyTorch order = channels, height, width):
    input   3 x 32 x 32
    stem   16 x 32 x 32
    block1 16 x 32 x 32   (3x3, exp 16,  SE, ReLU,    stride 1, skip)
    block2 24 x 16 x 16   (3x3, exp 72,  -,  ReLU,    stride 2)
    block3 40 x  8 x  8   (5x5, exp 96,  SE, h-swish, stride 2)
    block4 40 x  8 x  8   (5x5, exp 240, SE, h-swish, stride 1, skip)
    head  240 x 8 x 8 -> pool -> 240 -> 1024 -> 10

Used by main.py as:
    from model import MobileNetV3Mini
    model = MobileNetV3Mini(num_classes=10)

Run on its own:
    python model.py        # prints the shape after every part + total parameters
"""

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Step 1. Helper: round channel counts to a multiple of 8
# ---------------------------------------------------------------------------
def make_divisible(v, divisor=8, min_value=None):
    """Round v to the nearest multiple of `divisor` (default 8).

    GPUs and phone chips process channels in groups of 8, so the official
    MobileNetV3 code keeps channel counts divisible by 8.
    Used for the SE middle layer: 16/4=4 -> 8, 96/4=24 -> 24, 240/4=60 -> 64.
    """
    if min_value is None:
        min_value = divisor                                        # never below 8
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)  # round to nearest multiple
    if new_v < 0.9 * v:                                            # never shrink by more than 10%
        new_v += divisor
    return new_v


# ---------------------------------------------------------------------------
# Step 2. Activations introduced in MobileNetV3
# ---------------------------------------------------------------------------
class HSigmoid(nn.Module):
    """h-sigmoid(x) = ReLU6(x + 3) / 6   -> output always between 0 and 1.

    A cheap, piece-wise linear stand-in for sigmoid (no exponential).
    Used inside squeeze-and-excite to produce the channel weights.
    """
    def __init__(self):
        super().__init__()
        self.relu6 = nn.ReLU6(inplace=True)   # min(max(x, 0), 6)

    def forward(self, x):
        return self.relu6(x + 3) / 6


class HSwish(nn.Module):
    """h-swish(x) = x * ReLU6(x + 3) / 6.

    A cheap stand-in for swish(x) = x * sigmoid(x). Lets small negative values
    through (h-swish(-1) = -0.33) unlike ReLU. Used in the stem, blocks 3-4
    and the head.
    """
    def __init__(self):
        super().__init__()
        self.hsig = HSigmoid()

    def forward(self, x):
        return x * self.hsig(x)


# ---------------------------------------------------------------------------
# Step 3. Squeeze-and-excite (channel attention)
# ---------------------------------------------------------------------------
class SqueezeExcite(nn.Module):
    """Give every channel a learned weight between 0 and 1, then scale by it.

        squeeze : average each channel's H x W grid to one number  -> C values
        excite  : FC (C -> C/4) + ReLU, FC (C/4 -> C) + h-sigmoid  -> C weights in [0, 1]
        scale   : multiply each channel by its weight              -> same shape as input

    The two "FC" layers are 1x1 convolutions on a 1x1 map, which is the same
    maths as nn.Linear but keeps the tensor 4-D (no reshaping needed).
    """
    def __init__(self, channels):
        super().__init__()
        squeeze_channels = make_divisible(channels // 4)   # 1/4 of the channels, rounded to x8
        self.pool = nn.AdaptiveAvgPool2d(1)                # [B, C, H, W] -> [B, C, 1, 1]
        self.fc1 = nn.Conv2d(channels, squeeze_channels, kernel_size=1)   # C -> C/4
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(squeeze_channels, channels, kernel_size=1)   # C/4 -> C
        self.hsig = HSigmoid()                             # weights in [0, 1]

    def forward(self, x):
        w = self.pool(x)            # squeeze:  [B, C, 1, 1]
        w = self.relu(self.fc1(w))  # excite 1: [B, C/4, 1, 1]
        w = self.hsig(self.fc2(w))  # excite 2: [B, C, 1, 1], each value 0..1
        return x * w                # scale: broadcast over H x W -> [B, C, H, W]


# ---------------------------------------------------------------------------
# Step 4. The bneck block (one MobileNetV3 building block)
# ---------------------------------------------------------------------------
def _bn(channels):
    # BatchNorm settings from the paper / official code (momentum 0.01, eps 0.001)
    return nn.BatchNorm2d(channels, eps=0.001, momentum=0.01)


class Bneck(nn.Module):
    """expand (1x1) -> depthwise (kxk) -> SE (optional) -> project (1x1, linear) -> skip.

    in_ch   : input channels
    exp_ch  : expanded channels (the wide middle)
    out_ch  : output channels
    kernel  : depthwise kernel size (3 or 5)
    stride  : 1 keeps H x W, 2 halves it
    use_se  : add squeeze-and-excite
    act     : "RE" for ReLU, "HS" for h-swish
    """
    def __init__(self, in_ch, exp_ch, out_ch, kernel, stride, use_se, act):
        super().__init__()
        Act = HSwish if act == "HS" else nn.ReLU

        # Skip connection only when the output has the same shape as the input
        self.use_residual = stride == 1 and in_ch == out_ch

        layers = []

        # 1. Expand: 1x1 conv raises channels in_ch -> exp_ch.
        #    Skipped when exp_ch == in_ch (block 1), because it would not widen anything.
        if exp_ch != in_ch:
            layers += [
                nn.Conv2d(in_ch, exp_ch, kernel_size=1, bias=False),
                _bn(exp_ch),
                Act(),
            ]

        # 2. Depthwise: k x k conv with groups=exp_ch -> one filter per channel
        #    (looks at neighbouring pixels, never mixes channels).
        #    padding = k // 2 keeps the size; stride 2 halves it.
        layers += [
            nn.Conv2d(exp_ch, exp_ch, kernel_size=kernel, stride=stride,
                      padding=kernel // 2, groups=exp_ch, bias=False),
            _bn(exp_ch),
            Act(),
        ]

        # 3. Squeeze-and-excite on the expanded channels (where there are the most channels)
        if use_se:
            layers.append(SqueezeExcite(exp_ch))

        # 4. Project: 1x1 conv lowers channels exp_ch -> out_ch.
        #    NO activation (linear bottleneck) so negative values are not destroyed.
        layers += [
            nn.Conv2d(exp_ch, out_ch, kernel_size=1, bias=False),
            _bn(out_ch),
        ]

        self.block = nn.Sequential(*layers)

    def forward(self, x):
        out = self.block(x)
        if self.use_residual:
            out = out + x           # 5. skip: add the input back
        return out


# ---------------------------------------------------------------------------
# Step 5. The full network
# ---------------------------------------------------------------------------
# Rows 1, 2, 4, 5 of the MobileNetV3-Small table (Howard et al., 2019, Table 2),
# with strides adapted for 32 x 32 CIFAR-10 images.
#            kernel, exp, out, SE,    act,  stride
BLOCK_CONFIG = [
    (3,  16, 16, True,  "RE", 1),   # block 1: 32x32 -> 32x32, skip
    (3,  72, 24, False, "RE", 2),   # block 2: 32x32 -> 16x16
    (5,  96, 40, True,  "HS", 2),   # block 3: 16x16 -> 8x8
    (5, 240, 40, True,  "HS", 1),   # block 4: 8x8 -> 8x8, skip
]


class MobileNetV3Mini(nn.Module):
    """stem -> 4 bneck blocks -> head. Input [B, 3, 32, 32] -> output [B, num_classes] raw logits."""

    def __init__(self, num_classes=10, dropout=0.2):
        super().__init__()

        # Stem: 3x3 conv, 16 filters (V3 cut this from 32 to 16), stride 1 for small CIFAR images
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False),
            _bn(16),
            HSwish(),
        )

        # Body: the 4 bneck blocks
        blocks = []
        in_ch = 16
        for kernel, exp_ch, out_ch, use_se, act, stride in BLOCK_CONFIG:
            blocks.append(Bneck(in_ch, exp_ch, out_ch, kernel, stride, use_se, act))
            in_ch = out_ch
        self.blocks = nn.Sequential(*blocks)

        # Head ("efficient last stage"): 1x1 conv to 240, then pool BEFORE the wide layers
        self.head_conv = nn.Sequential(
            nn.Conv2d(in_ch, 240, kernel_size=1, bias=False),
            _bn(240),
            HSwish(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)          # 8x8 -> 1x1 (global average pooling)
        self.classifier = nn.Sequential(
            nn.Flatten(),                            # [B, 240, 1, 1] -> [B, 240]
            nn.Linear(240, 1024),
            HSwish(),
            nn.Dropout(dropout),                     # randomly zero 20% during training
            nn.Linear(1024, num_classes),            # 10 raw scores (logits), no softmax:
        )                                            # CrossEntropyLoss applies it itself

        self._init_weights()

    # -----------------------------------------------------------------------
    # Step 6. Weight initialisation (sensible starting values before training)
    # -----------------------------------------------------------------------
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # Kaiming (He) init: keeps signal size stable through ReLU-like layers
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)     # start as "no scaling"
                nn.init.zeros_(m.bias)      # and "no shift"
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)   # small random values
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.stem(x)          # [B, 16, 32, 32]
        x = self.blocks(x)        # [B, 40, 8, 8]
        x = self.head_conv(x)     # [B, 240, 8, 8]
        x = self.pool(x)          # [B, 240, 1, 1]
        return self.classifier(x) # [B, 10]


# ---------------------------------------------------------------------------
# Step 7. Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    model = MobileNetV3Mini(num_classes=10)
    model.eval()
    x = torch.randn(2, 3, 32, 32)       # a fake batch of 2 images

    print(f"{'input':<10} {list(x.shape)}")
    with torch.no_grad():
        h = model.stem(x)
        print(f"{'stem':<10} {list(h.shape)}")
        for i, block in enumerate(model.blocks, start=1):
            h = block(h)
            skip = "  (skip)" if block.use_residual else ""
            print(f"{'block ' + str(i):<10} {list(h.shape)}{skip}")
        h = model.head_conv(h)
        print(f"{'head conv':<10} {list(h.shape)}")
        h = model.pool(h)
        print(f"{'pool':<10} {list(h.shape)}")
        out = model.classifier(h)
        print(f"{'output':<10} {list(out.shape)}")

        assert out.shape == (2, 10), "output must be [batch, 10]"
        assert torch.allclose(out, model(x)), "forward() must match the step-by-step pass"

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"trainable parameters: {n_params:,}")
