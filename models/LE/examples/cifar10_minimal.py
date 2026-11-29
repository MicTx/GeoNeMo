# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal CIFAR-10 classifier exercising parameter metadata + MuonAdam.

Prints resolved parameter metadata as a table, then trains on one GPU.

Architecture:
  stride-2 Conv2d over pixels -> InstanceNorm -> flatten to one 768-d token
  -> ReLU^2 MLP (4x expansion, zero-init down-proj skip) -> RMSNorm
  -> linear classification head (weight role=logit -> AdamW).

Run from the repo root::

    python examples/cifar10_minimal.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from little_engine_core.optim import MuonAdam
from little_engine_core.params import Logit


class ReLUSquaredMLP(nn.Module):
    """MLP with ReLU^2 activation and a zero-init residual down projection."""

    def __init__(self, dim: int, expansion: int = 4) -> None:
        super().__init__()
        hidden = dim * expansion
        self.up = nn.Linear(dim, hidden)
        self.down = nn.Linear(hidden, dim)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.down(F.relu(self.up(x)).square())


class CIFAR10TokenClassifier(nn.Module):
    """One-token CIFAR-10 model for optimizer routing smoke tests."""

    token_dim = 16 * 16 * 3  # 768

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, 3, kernel_size=2, stride=2, bias=True)
        self.stem_norm = nn.InstanceNorm2d(3, affine=True)
        self.block = ReLUSquaredMLP(self.token_dim, expansion=4)
        self.block_norm = nn.RMSNorm(self.token_dim)
        self.head = nn.Linear(self.token_dim, num_classes)
        self.head.weight = Logit(self.head.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem_norm(self.stem(x))
        x = x.reshape(x.size(0), -1)
        x = self.block_norm(self.block(x))
        return self.head(x)


def accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    return (logits.argmax(dim=-1) == targets).float().mean().item()


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    correct = 0
    total = 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        correct += (logits.argmax(dim=-1) == targets).sum().item()
        total += targets.numel()
    return correct / total


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
        ]
    )
    train_set = datasets.CIFAR10(
        root="./data", train=True, download=True, transform=transform
    )
    test_set = datasets.CIFAR10(
        root="./data", train=False, download=True, transform=transform
    )
    train_loader = DataLoader(
        train_set, batch_size=256, shuffle=True, num_workers=2, pin_memory=True
    )
    test_loader = DataLoader(
        test_set, batch_size=512, shuffle=False, num_workers=2, pin_memory=True
    )

    model = CIFAR10TokenClassifier().to(device)
    optimizer = MuonAdam(
        model,
        lr_adam=2e-3,
        weight_decay_muon=0.01,
        weight_decay_adam=0.01,
    )
    print(optimizer.format_overview())

    epochs = 5
    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        steps = 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, targets)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_acc += accuracy(logits.detach(), targets)
            steps += 1

        val_acc = evaluate(model, test_loader, device)
        print(
            f"epoch {epoch:02d} | "
            f"train loss {running_loss / steps:.4f} | "
            f"train acc {running_acc / steps:.4f} | "
            f"test acc {val_acc:.4f}"
        )


if __name__ == "__main__":
    main()
