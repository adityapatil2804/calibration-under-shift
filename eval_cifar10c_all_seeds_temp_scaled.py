import os
import csv
import json
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torchvision
import torchvision.transforms as T


# -----------------------------
# Config
# -----------------------------
@dataclass
class Config:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    data_root: str = "./data"
    ckpt_root: str = "./checkpoints"      # expects ./checkpoints/seed_{k}/model_best.pt
    temp_dir: str = "./calibration"       # expects ./calibration/temperature_seed_{k}.json
    out_csv: str = "./results/cifar10c_all_seeds_temp_scaled.csv"

    seeds = [0, 1, 2, 3, 4]
    batch_size: int = 256
    num_workers: int = 2

    # CIFAR-10-C
    c10c_dir: str = "./data/CIFAR-10-C"
    corruptions = [
        "brightness", "contrast", "defocus_blur", "elastic_transform", "fog",
        "frost", "gaussian_blur", "gaussian_noise", "glass_blur", "impulse_noise",
        "jpeg_compression", "motion_blur", "pixelate", "saturate", "shot_noise",
        "snow", "spatter", "speckle_noise", "zoom_blur"
    ]
    severities = [1, 2, 3, 4, 5]


# -----------------------------
# Utils
# -----------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_cifar_resnet34(num_classes=10):
    # CIFAR-style ResNet: conv1 is 3x3, stride 1, no maxpool
    model = torchvision.models.resnet34(num_classes=num_classes)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def load_checkpoint_any_format(model: nn.Module, ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)

    # common formats:
    # 1) {"state_dict": ...}
    # 2) {"model_state": ...}
    # 3) raw state_dict
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model_state" in ckpt:
        state = ckpt["model_state"]
    else:
        state = ckpt

    # strip "module."
    new_state = {}
    for k, v in state.items():
        nk = k.replace("module.", "")
        new_state[nk] = v

    model.load_state_dict(new_state, strict=True)
    return model


@torch.no_grad()
def eval_loader(model, loader, device, temperature: float):
    model.eval()
    correct = 0
    total = 0

    # ECE bins
    n_bins = 15
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)

    all_confs = []
    all_preds = []
    all_labels = []

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits = model(x)
        logits = logits / float(temperature)  # TEMP SCALING

        probs = torch.softmax(logits, dim=1)
        confs, preds = torch.max(probs, dim=1)

        correct += (preds == y).sum().item()
        total += y.size(0)

        all_confs.append(confs.detach().cpu())
        all_preds.append(preds.detach().cpu())
        all_labels.append(y.detach().cpu())

    acc = correct / total

    confs = torch.cat(all_confs)
    preds = torch.cat(all_preds)
    labels = torch.cat(all_labels)

    # confident-wrong: fraction where pred != label AND conf >= 0.9
    cw = ((preds != labels) & (confs >= 0.9)).float().mean().item()

    # ECE
    ece = torch.zeros(1)
    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (confs > bin_lower) & (confs <= bin_upper)
        prop_in_bin = in_bin.float().mean()
        if prop_in_bin.item() > 0:
            acc_in_bin = (preds[in_bin] == labels[in_bin]).float().mean()
            avg_conf_in_bin = confs[in_bin].mean()
            ece += torch.abs(avg_conf_in_bin - acc_in_bin) * prop_in_bin

    return acc, float(ece.item()), cw


def load_cifar10c_corruption(cfg: Config, corruption: str):
    # CIFAR-10-C stores 50k images per corruption (10k per severity)
    x_path = os.path.join(cfg.c10c_dir, f"{corruption}.npy")
    y_path = os.path.join(cfg.c10c_dir, "labels.npy")

    if not os.path.exists(x_path):
        raise FileNotFoundError(f"Missing: {x_path}")
    if not os.path.exists(y_path):
        raise FileNotFoundError(f"Missing: {y_path}")

    x = np.load(x_path)          # uint8, shape (50000, 32, 32, 3)
    y = np.load(y_path)          # int64, shape (10000,) repeated per severity logically

    return x, y


def make_loader_from_numpy(x_all, y, sev, cfg):
    """
    CIFAR-10-C: x_all has shape (50000, 32, 32, 3)
    labels.npy: y has shape (10000,)
    We must slice the correct 10k block for the given severity.
    """
    assert 1 <= sev <= 5, "severity must be 1..5"

    start = (sev - 1) * 10000
    end = sev * 10000

    x = x_all[start:end]          # (10000, 32, 32, 3)
    y_block = y[:10000]           # (10000,)

    x = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0  # NCHW
    # normalize (same as your training/eval)
    mean = torch.tensor([0.4914, 0.4822, 0.4465]).view(1,3,1,1)
    std  = torch.tensor([0.2470, 0.2435, 0.2616]).view(1,3,1,1)
    x = (x - mean) / std

    y_t = torch.from_numpy(y_block).long()

    ds = torch.utils.data.TensorDataset(x, y_t)
    return torch.utils.data.DataLoader(
        ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

def load_temperature(cfg: Config, seed: int) -> float:
    t_path = os.path.join(cfg.temp_dir, f"temperature_seed_{seed}.json")
    if not os.path.exists(t_path):
        raise FileNotFoundError(f"Temperature file missing: {t_path}")
    with open(t_path, "r") as f:
        d = json.load(f)
    return float(d["temperature"])


# -----------------------------
# Main
# -----------------------------
def main():
    cfg = Config()
    os.makedirs(os.path.dirname(cfg.out_csv), exist_ok=True)

    rows = []

    for seed in cfg.seeds:
        print(f"\n=== Temp-Scaled Eval: Seed {seed} ===")
        set_seed(seed)

        ckpt_path = os.path.join(cfg.ckpt_root, f"seed_{seed}", "model_best.pt")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        T_seed = load_temperature(cfg, seed)
        print(f"Loaded temperature: seed {seed} -> T = {T_seed:.4f}")

        model = build_cifar_resnet34().to(cfg.device)
        model = load_checkpoint_any_format(model, ckpt_path, cfg.device)

        for corruption in cfg.corruptions:
            x_all, y = load_cifar10c_corruption(cfg, corruption)

            for sev in cfg.severities:
                loader = make_loader_from_numpy(x_all, y, sev, cfg)
                acc, ece, cw = eval_loader(model, loader, cfg.device, temperature=T_seed)

                print(f"{corruption} | sev {sev} | acc {acc:.4f} | ece {ece:.4f} | cw {cw:.4f}")
                rows.append([seed, corruption, sev, acc, ece, cw, T_seed])

    with open(cfg.out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "corruption", "severity", "acc", "ece", "cw", "temperature"])
        writer.writerows(rows)

    print(f"\nSaved: {cfg.out_csv}")


if __name__ == "__main__":
    main()
