from __future__ import annotations

import argparse
import os
import time
import yaml

import torch
import torch.nn as nn
import torch.optim as optim

from utils import set_seed, get_device
from data.cifar import get_cifar10_loaders
from models.resnet34 import build_resnet34_cifar10


def load_cfg(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def save_checkpoint(path: str, model: nn.Module, cfg: dict, seed: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "cfg": cfg,
            "seed": seed,
        },
        path,
    )


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item()) * x.size(0)
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total += x.size(0)

    return total_loss / total, total_correct / total


@torch.no_grad()
def eval_one_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        loss = criterion(logits, y)

        total_loss += float(loss.item()) * x.size(0)
        total_correct += int((logits.argmax(dim=1) == y).sum().item())
        total += x.size(0)

    return total_loss / total, total_correct / total


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/base.yaml")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None, help="Override cfg train.epochs")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_cfg(args.config)

    # CLI seed overrides YAML (research-grade reproducibility)
    seed = int(args.seed)
    set_seed(seed)

    device = get_device()

    # Output dir
    out_dir = cfg["project"]["out_dir"]
    exp_dir = os.path.join(out_dir, f"seed_{seed}")
    os.makedirs(exp_dir, exist_ok=True)

    # Data
    loaders = get_cifar10_loaders(
        data_dir=cfg["data"]["data_dir"],
        batch_size=int(cfg["data"]["batch_size"]),
        num_workers=int(cfg["data"]["num_workers"]),
        random_crop=bool(cfg["train"]["random_crop"]),
        random_flip=bool(cfg["train"]["random_flip"]),
        seed=seed,
    )

    # Model
    model = build_resnet34_cifar10(num_classes=int(cfg["model"]["num_classes"])).to(device)

    # Loss (label smoothing optional)
    label_smoothing = float(cfg["train"].get("label_smoothing", 0.0))
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    # Optimizer
    optimizer = optim.SGD(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        momentum=float(cfg["train"]["momentum"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )

    # Scheduler
    milestones = cfg["train"].get("milestones", [25, 40])
    gamma = float(cfg["train"].get("gamma", 0.1))
    scheduler = optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)

    best_val_acc = -1.0
    start = time.time()

    epochs = int(cfg["train"]["epochs"]) if args.epochs is None else int(args.epochs)

    for epoch in range(1, epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, loaders.train, optimizer, criterion, device)
        va_loss, va_acc = eval_one_epoch(model, loaders.val, criterion, device)

        scheduler.step()

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            save_checkpoint(os.path.join(exp_dir, "model_best.pt"), model, cfg, seed)

        if epoch % 5 == 0 or epoch == 1:
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"epoch {epoch:03d}/{epochs} | "
                f"lr {lr:.5f} | "
                f"train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
                f"val loss {va_loss:.4f} acc {va_acc:.4f} | "
                f"best {best_val_acc:.4f}"
            )

    save_checkpoint(os.path.join(exp_dir, "model_last.pt"), model, cfg, seed)
    print(f"done. saved to {exp_dir}. total time: {(time.time()-start)/60:.1f} min")


if __name__ == "__main__":
    main()
