"""Training and evaluation primitives shared by local, federated and centralized runs."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from torch.utils.data import DataLoader

from . import config as C
from .model import MultimodalRiskModel, get_weights, predict_batch, set_weights


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_model(seed: int = 0) -> MultimodalRiskModel:
    torch.manual_seed(seed)
    model = MultimodalRiskModel()
    return model.to(_device())


def _to_device(batch: dict) -> dict:
    dev = _device()
    return {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in batch.items()}


def train_model(model: nn.Module, train_loader: DataLoader, val_loader: DataLoader | None,
                epochs: int, lr: float = C.LEARNING_RATE, pos_weight: float | None = None,
                log_every: int = 0) -> list[dict]:
    """BCE-with-logits training; returns per-epoch history."""
    dev = _device()
    if pos_weight is None:
        ys = np.concatenate([b["y"].numpy() for b in train_loader])
        n_pos, n_neg = max(1, int(ys.sum())), max(1, int(len(ys) - ys.sum()))
        pos_weight = n_neg / n_pos
    crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=dev))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history: list[dict] = []
    for ep in range(1, epochs + 1):
        model.train()
        total, n = 0.0, 0
        for batch in train_loader:
            batch = _to_device(batch)
            opt.zero_grad()
            loss = crit(model(batch), batch["y"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * len(batch["y"])
            n += len(batch["y"])
        rec = {"epoch": ep, "train_loss": total / max(1, n)}
        if val_loader is not None and (log_every == 0 or ep % log_every == 0 or ep == epochs):
            rec.update({f"val_{k}": v for k, v in evaluate_model(model, val_loader).items()})
        history.append(rec)
    return history


def evaluate_model(model: nn.Module, loader: DataLoader) -> dict:
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in loader:
            batch = _to_device(batch)
            ys.append(batch["y"].cpu().numpy())
            ps.append(torch.sigmoid(model(batch)).cpu().numpy())
    y = np.concatenate(ys).astype(int)
    p = np.concatenate(ps)
    out = {"n": int(len(y)), "positive_rate": float(y.mean()) if len(y) else 0.0}
    if len(np.unique(y)) > 1:
        out["auroc"] = float(roc_auc_score(y, p))
        out["auprc"] = float(average_precision_score(y, p))
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    out["brier"] = float(brier_score_loss(y, p)) if len(y) else float("nan")
    return out


def choose_threshold(model: nn.Module, val_loader: DataLoader,
                     target_specificity: float = C.TARGET_SPECIFICITY) -> float:
    """Lowest risk threshold whose false-positive rate on val stays within target."""
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in val_loader:
            batch = _to_device(batch)
            ys.append(batch["y"].cpu().numpy())
            ps.append(torch.sigmoid(model(batch)).cpu().numpy())
    y = np.concatenate(ys).astype(int)
    p = np.concatenate(ps)
    neg = p[y == 0]
    if len(neg) == 0:
        return 0.5
    return float(np.quantile(neg, target_specificity))


def save_checkpoint(model: nn.Module, path, extra: dict | None = None) -> None:
    from pathlib import Path
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": get_weights(model), "extra": extra or {}}, path)
    if extra:
        path.with_suffix(".json").write_text(json.dumps(extra, indent=1), encoding="utf-8")


def load_checkpoint(path) -> tuple[MultimodalRiskModel, dict]:
    import torch as _torch
    ckpt = _torch.load(path, map_location=_device(), weights_only=False)
    model = make_model()
    set_weights(model, ckpt["weights"])
    model.eval()
    return model, ckpt.get("extra", {})
