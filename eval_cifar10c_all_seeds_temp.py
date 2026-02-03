import os
import json
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision
import torchvision.transforms as T


@dataclass
class Config:
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    data_root: str = "./data"
    cifar10c_root: str = "./data/CIFAR-10-C"  # folder with corruption .npy files + labels.npy
    ckpt_root: str = "./checkpoints"         # ./checkpoints/seed_{k}/model_best.pt
    temp_dir: str = "./calibration"          # where temperatures were saved
    out_dir: str = "./results"
    seeds = [0, 1, 2, 3, 4]

    batch_size: int = 256
    num_workers: int = 2

    n_bins: int = 15
    cw_threshold: float = 0.90

    corruptions = [
        "brightness", "contrast", "defocus_blur", "elastic_transform", "fog", "frost",
        "gaussian_blur", "gaussian_noise", "glass_blur", "impulse_noise",
        "jpeg_compression", "motion_blur", "pixelate", "saturate",
        "shot_noise", "snow", "spatter", "speckle_noise", "zoom_blur"
    ]


def build_model():
    model = torchvision.models.resnet34(num_classes=10)
    return model


def load_checkpoint(model: nn.Module, ckpt_path: str, device: str):
    ckpt = torch.load(ckpt_path, map_location=device)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    new_state = {}
    for k, v in state.items():
        nk = k.replace("module.", "")
        new_state[nk] = v
    model.load_state_dict(new_state, strict=True)
    return model


class CIFAR10CDataset(Dataset):
    def __init__(self, images_np: np.ndarray, labels_np: np.ndarray, transform):
        self.images = images_np  # uint8 [N, 32, 32, 3]
        self.labels = labels_np.astype(np.int64)
        self.transform = transform

    def __len__(self):
        return int(self.images.shape[0])

    def __getitem__(self, idx):
        img = self.images[idx]
        # convert to PIL then transform
        img = torchvision.transforms.functional.to_pil_image(img)
        x = self.transform(img)
        y = int(self.labels[idx])
        return x, y


def ece_score(confs: np.ndarray, correct: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confs > lo) & (confs <= hi) if i > 0 else (confs >= lo) & (confs <= hi)
        if not np.any(mask):
            continue
        bin_acc = correct[mask].mean()
        bin_conf = confs[mask].mean()
        ece += (mask.mean()) * abs(bin_acc - bin_conf)
    return float(ece)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, temperature: float, cfg: Config):
    model.eval()
    total = 0
    correct_cnt = 0

    all_confs = []
    all_correct = []
    cw_cnt = 0

    for x, y in loader:
        x = x.to(cfg.device, non_blocking=True)
        y = y.to(cfg.device, non_blocking=True)

        logits = model(x)
        logits = logits / max(temperature, 1e-6)

        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)

        is_correct = (pred == y)
        correct_cnt += int(is_correct.sum().item())
        total += int(y.size(0))

        conf_np = conf.detach().cpu().numpy()
        corr_np = is_correct.detach().cpu().numpy().astype(np.float32)

        all_confs.append(conf_np)
        all_correct.append(corr_np)

        # confidently wrong
        cw = (~is_correct) & (conf >= cfg.cw_threshold)
        cw_cnt += int(cw.sum().item())

    all_confs = np.concatenate(all_confs, axis=0)
    all_correct = np.concatenate(all_correct, axis=0)

    acc = correct_cnt / max(total, 1)
    ece = ece_score(all_confs, all_correct, n_bins=cfg.n_bins)
    cw_rate = cw_cnt / max(total, 1)

    return acc, ece, cw_rate


def load_temperature(seed: int, cfg: Config) -> float:
    path = os.path.join(cfg.temp_dir, f"temperature_seed_{seed}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Temperature file not found: {path}")
    with open(path, "r") as f:
        obj = json.load(f)
    return float(obj["temperature"])


def main():
    cfg = Config()
    os.makedirs(cfg.out_dir, exist_ok=True)

    transform = T.Compose([
        T.ToTensor(),
        T.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    ])

    labels_path = os.path.join(cfg.cifar10c_root, "labels.npy")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Missing labels.npy at: {labels_path}")
    labels = np.load(labels_path)

    out_csv = os.path.join(cfg.out_dir, "cifar10c_temp_scaled_all_seeds.csv")
    with open(out_csv, "w") as f:
        f.write("seed,corruption,severity,acc,ece,cw\n")

    for seed in cfg.seeds:
        print(f"\n=== Seed {seed} (temp-scaled) ===")
        ckpt_path = os.path.join(cfg.ckpt_root, f"seed_{seed}", "model_best.pt")
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        T_seed = load_temperature(seed, cfg)
        print(f"Temperature T = {T_seed:.4f}")

        model = build_model().to(cfg.device)
        model = load_checkpoint(model, ckpt_path, cfg.device)

        for corruption in cfg.corruptions:
            corr_path = os.path.join(cfg.cifar10c_root, f"{corruption}.npy")
            if not os.path.exists(corr_path):
                raise FileNotFoundError(f"Missing corruption file: {corr_path}")

            images = np.load(corr_path)  # shape [50000, 32, 32, 3]
            # CIFAR-10-C is 5 severities, each block is 10000 images
            for severity in range(1, 6):
                start = (severity - 1) * 10000
                end = severity * 10000

                ds = CIFAR10CDataset(images[start:end], labels[start:end], transform)
                loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False,
                                    num_workers=cfg.num_workers, pin_memory=True)

                acc, ece, cw = evaluate(model, loader, T_seed, cfg)

                print(f"{corruption} | sev {severity} | acc {acc:.4f} | ece {ece:.4f} | cw {cw:.4f}")

                with open(out_csv, "a") as f:
                    f.write(f"{seed},{corruption},{severity},{acc:.6f},{ece:.6f},{cw:.6f}\n")

    print(f"\nSaved: {out_csv}")


if __name__ == "__main__":
    main()
