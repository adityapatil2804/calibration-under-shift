import os
import torch
import yaml
import numpy as np

from data.cifar import get_cifar10_loaders
from models.resnet34 import build_resnet34_cifar10
from metrics import accuracy, expected_calibration_error, confident_wrong
from utils import get_device, set_seed


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    logits_all, labels_all = [], []

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        logits_all.append(logits)
        labels_all.append(y)

    logits = torch.cat(logits_all)
    labels = torch.cat(labels_all)

    acc = accuracy(logits, labels)
    ece = expected_calibration_error(logits, labels, n_bins=15)
    cw = confident_wrong(logits, labels, threshold=0.9)

    return acc, ece, cw


def main():
    _ = yaml.safe_load(open("configs/base.yaml"))  # keep for provenance, not used yet
    device = get_device()

    dl = get_cifar10_loaders(
        data_dir="data",
        batch_size=256,
        num_workers=2,
        seed=0
    )

    accs, eces, cws = [], [], []
    evaluated = 0

    for seed in range(5):
        ckpt_path = f"results/seed_{seed}/model_best.pt"

        if not os.path.exists(ckpt_path):
            print(f"Seed {seed} | missing checkpoint -> skip ({ckpt_path})")
            continue

        set_seed(seed)

        model = build_resnet34_cifar10(10).to(device)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])

        acc, ece, cw = evaluate(model, dl.test, device)

        accs.append(acc)
        eces.append(ece)
        cws.append(cw)
        evaluated += 1

        print(f"Seed {seed} | acc {acc:.4f} | ece {ece:.4f} | cw {cw:.4f}")

    if evaluated == 0:
        raise RuntimeError("No checkpoints found. Train at least one seed first.")

    print(f"\nEvaluated {evaluated}/5 seeds.")
    print("==== Final (mean ± std) ====")
    print(f"Accuracy: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    print(f"ECE:      {np.mean(eces):.4f} ± {np.std(eces):.4f}")
    print(f"CW:       {np.mean(cws):.4f} ± {np.std(cws):.4f}")


if __name__ == "__main__":
    main()
