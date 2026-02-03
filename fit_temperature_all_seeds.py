import os
import json
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import torchvision
import torchvision.transforms as T


@dataclass
class Config:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    data_root: str = "./data"

    # FIX: your checkpoints are in ./results/seed_{k}/model_best.pt
    ckpt_root: str = "./results"

    out_dir: str = "./calibration"     # saves temperatures here
    seeds = [0, 1, 2, 3, 4]

    # validation split settings
    val_size: int = 5000
    batch_size: int = 256
    num_workers: int = 2

    # temperature optimization
    lr: float = 0.01
    max_iter: int = 300


def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model():
    model = torchvision.models.resnet34(num_classes=10)

    # CIFAR-style stem (matches conv1 = 3x3 in your checkpoint)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()

    return model


def load_checkpoint(model: nn.Module, ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)

    # YOUR checkpoint format: {"model_state": ..., "cfg": ..., "seed": ...}
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        state = ckpt["model_state"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt

    new_state = {}
    for k, v in state.items():
        new_state[k.replace("module.", "")] = v

    model.load_state_dict(new_state, strict=True)
    return model



@torch.no_grad()
def collect_logits_labels(model: nn.Module, loader: DataLoader, device: str):
    model.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        all_logits.append(logits.detach().cpu())
        all_labels.append(y.detach().cpu())
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)


class TemperatureScaler(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_T = nn.Parameter(torch.zeros(()))  # T = exp(log_T)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        Tval = torch.exp(self.log_T).clamp(min=1e-6, max=100.0)
        return logits / Tval

    def temperature(self) -> float:
        return float(torch.exp(self.log_T).detach().cpu().item())


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor, cfg: Config) -> float:
    scaler = TemperatureScaler().to(cfg.device)
    criterion = nn.CrossEntropyLoss()

    logits = logits.to(cfg.device)
    labels = labels.to(cfg.device)

    optimizer = optim.LBFGS(scaler.parameters(), lr=cfg.lr, max_iter=cfg.max_iter)

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(scaler(logits), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return scaler.temperature()


def main():
    cfg = Config()
    os.makedirs(cfg.out_dir, exist_ok=True)

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    train_set = torchvision.datasets.CIFAR10(
        root=cfg.data_root, train=True, download=True, transform=transform
    )

    results = {}

    for seed in cfg.seeds:
        print(f"\n=== Fit Temperature: seed {seed} ===")
        set_seed(seed)

        idx = list(range(len(train_set)))
        random.Random(seed).shuffle(idx)
        val_idx = idx[:cfg.val_size]

        val_loader = DataLoader(
            Subset(train_set, val_idx),
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=True,
        )

        ckpt_path = os.path.join(cfg.ckpt_root, f"seed_{seed}", "model_best.pt")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        model = build_model().to(cfg.device)
        model = load_checkpoint(model, ckpt_path, cfg.device)

        logits, labels = collect_logits_labels(model, val_loader, cfg.device)
        T_opt = fit_temperature(logits, labels, cfg)

        results[seed] = T_opt
        out_path = os.path.join(cfg.out_dir, f"temperature_seed_{seed}.json")
        with open(out_path, "w") as f:
            json.dump({"seed": seed, "temperature": T_opt}, f, indent=2)

        print(f"Saved: {out_path} | T = {T_opt:.4f}")

    combined_path = os.path.join(cfg.out_dir, "temperatures_all_seeds.json")
    with open(combined_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved: {combined_path}")


if __name__ == "__main__":
    main()
