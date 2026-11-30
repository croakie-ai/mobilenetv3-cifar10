"""
loss.py - loss function for training.

Cross-entropy loss for 10-class classification:
    p_c  = exp(z_c) / sum_j exp(z_j)        (softmax of the 10 logits)
    loss = -log(p_correct_class)            (averaged over the batch)

nn.CrossEntropyLoss takes the model's RAW logits and does softmax + log
internally in a numerically stable way, which is why the model has no
softmax layer at the end.

Sanity check: an untrained model guesses each class with p = 0.1,
so the first loss should be about -log(0.1) = 2.30.

Used by main.py as:
    from loss import get_loss
    criterion = get_loss()
"""

import torch
import torch.nn as nn


def get_loss():
    return nn.CrossEntropyLoss()


if __name__ == "__main__":
    criterion = get_loss()
    # 4 images, all-zero logits = "no idea" -> every class gets p = 0.1
    logits = torch.zeros(4, 10)
    labels = torch.tensor([0, 3, 5, 9])
    print(f"loss for uniform guesses: {criterion(logits, labels).item():.4f}  (expected 2.3026)")
    # Confident and correct -> loss near 0
    logits = torch.full((4, 10), -10.0)
    logits[torch.arange(4), labels] = 10.0
    print(f"loss for confident correct guesses: {criterion(logits, labels).item():.6f}  (expected ~0)")
