"""S1 objectives. The unit of reduction is one original question."""

import math

import torch
import torch.nn.functional as F


def option_projection(head, option_ids):
    """Keep only A–P, including their optional biases. Never upcast the full head."""
    index = torch.tensor(option_ids, device=head.weight.device)
    rows = head.weight.detach().index_select(0, index).float()
    bias = None if head.bias is None else head.bias.detach().index_select(0, index).float()
    return rows, bias


def s1_loss(hidden, projection, order, target, valid, paired, arm, cfg):
    """Return the sum over groups. order[g,v,j] maps display slot j to original i."""
    with torch.autocast(device_type="cuda", enabled=False):
        scores = F.linear(hidden.float(), *projection).reshape_as(order)
        # Padded slots map to themselves. Scatter *before* computing CE, Brier and JS.
        aligned = torch.zeros_like(scores).scatter(-1, order, scores)
        mask = valid[:, None, :]
        logp = aligned.masked_fill(~mask, -torch.inf).log_softmax(-1).masked_fill(~mask, 0.0)
        q = target[:, None, :]
        ce = -(q * logp).sum(-1).mean(1)
        if arm in ("A1", "A2"):
            return ce.sum()
        if arm != "A3":
            raise ValueError(f"Unknown arm {arm}")
        p = logp.exp().masked_fill(~mask, 0.0)
        brier = 0.5 * (p - q).square().sum(-1).mean(1)
        log_mid = torch.logaddexp(logp[:, 0], logp[:, 1]) - math.log(2)
        js = (p * (logp - log_mid[:, None, :])).sum(-1).mean(1)
        return (ce + cfg["lambda_brier"] * brier
                + cfg["lambda_sym"] * js.masked_fill(~paired, 0.0)).sum()


def fit_temperature(calibration):
    """Minimize original-view hard NLL in inverse temperature, T in [0.1, 10]."""
    rows = []
    for pred in calibration:
        p = pred["views"]["original"]["probs"]
        logs = [math.log(max(x, 1e-45)) for x in p]
        rows.append([x - logs[pred["label"]] for x in logs])
    if not rows:
        raise ValueError("Empty Calibration partition")
    if all(min(r) == max(r) for r in rows):
        return 1.0
    lo, hi = 0.1, 10.0
    for _ in range(42):
        beta = (lo + hi) / 2
        slope = 0.0
        for row in rows:
            peak = max(row)
            weights = [math.exp(beta * (x - peak)) for x in row]
            slope += sum(x * w for x, w in zip(row, weights, strict=True)) / sum(weights)
        if slope > 0:
            hi = beta
        else:
            lo = beta
    return 2.0 / (lo + hi)


def calibrated(prediction, temperature):
    """Power-transform conditional probabilities, leaving raw vocabulary mass alone."""
    views = {}
    for name, view in prediction["views"].items():
        weights = [max(x, 1e-45) ** (1.0 / temperature) for x in view["probs"]]
        total = math.fsum(weights)
        views[name] = {**view, "probs": [w / total for w in weights]}
    return {**prediction, "views": views}
