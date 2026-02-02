import torch


@torch.no_grad()
def accuracy(logits, targets):
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


@torch.no_grad()
def confident_wrong(logits, targets, threshold=0.9):
    probs = torch.softmax(logits, dim=1)
    conf, preds = probs.max(dim=1)
    wrong = preds != targets
    mask = conf >= threshold
    if mask.sum() == 0:
        return 0.0
    return (wrong & mask).float().mean().item()


@torch.no_grad()
def expected_calibration_error(logits, targets, n_bins=15):
    probs = torch.softmax(logits, dim=1)
    conf, preds = probs.max(dim=1)
    correct = preds.eq(targets)

    ece = torch.zeros(1, device=logits.device)
    bin_boundaries = torch.linspace(0, 1, n_bins + 1)

    for i in range(n_bins):
        mask = (conf > bin_boundaries[i]) & (conf <= bin_boundaries[i + 1])
        if mask.sum() > 0:
            acc = correct[mask].float().mean()
            avg_conf = conf[mask].mean()
            ece += (mask.float().mean()) * torch.abs(avg_conf - acc)

    return ece.item()
