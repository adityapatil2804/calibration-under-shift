# eval_cifar10c_all_seeds.py

import csv
import torch
import torch.nn.functional as F

from data.cifar_c import get_cifar10c_loader
from models.resnet34 import build_resnet34_cifar10

# -------- config --------
cifar10c_dir = "data/cifar10c"
seeds = [0, 1, 2, 3, 4]
batch_size = 256
device = "cuda" if torch.cuda.is_available() else "cpu"
out_csv = "results/cifar10c_all_seeds.csv"
n_bins = 15
# ------------------------

CORRUPTIONS = [
    "brightness", "contrast", "defocus_blur", "elastic_transform", "fog", "frost",
    "gaussian_blur", "gaussian_noise", "glass_blur", "impulse_noise",
    "jpeg_compression", "motion_blur", "pixelate", "saturate", "shot_noise",
    "snow", "spatter", "speckle_noise", "zoom_blur"
]

def eval_metrics(model, loader, device, n_bins):
    correct, total = 0, 0
    confidences, correct_flags = [], []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            probs = F.softmax(model(x), dim=1)
            conf, preds = probs.max(dim=1)

            correct += (preds == y).sum().item()
            total += y.size(0)

            confidences.append(conf.cpu())
            correct_flags.append((preds == y).float().cpu())

    acc = correct / total
    confidences = torch.cat(confidences)
    correct_flags = torch.cat(correct_flags)

    # ECE
    bins = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if mask.any():
            ece += mask.float().mean().item() * abs(
                correct_flags[mask].mean().item() - confidences[mask].mean().item()
            )

    # Confident-wrong (p > 0.9)
    cw = ((confidences > 0.9) & (correct_flags == 0)).float().mean().item()

    return acc, ece, cw

def main():
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "corruption", "severity", "acc", "ece", "cw"])

        for seed in seeds:
            print(f"\n=== Seed {seed} ===")
            ckpt_path = f"results/seed_{seed}/model_best.pt"

            model = build_resnet34_cifar10(num_classes=10)
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
            model.load_state_dict(ckpt["model_state"])
            model.to(device)
            model.eval()

            for corruption in CORRUPTIONS:
                for severity in [1, 2, 3, 4, 5]:
                    loader = get_cifar10c_loader(
                        cifar10c_dir,
                        corruption,
                        severity,
                        batch_size=batch_size,
                        num_workers=0,
                        pin_memory=False
                    )
                    acc, ece, cw = eval_metrics(model, loader, device, n_bins)
                    writer.writerow([seed, corruption, severity, acc, ece, cw])
                    print(f"{corruption} | sev {severity} | acc {acc:.4f} | ece {ece:.4f} | cw {cw:.4f}")

    print(f"\nSaved: {out_csv}")

if __name__ == "__main__":
    main()
