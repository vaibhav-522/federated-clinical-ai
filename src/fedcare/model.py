"""Multimodal deterioration-risk model.

Fuses five modalities into one representation:
  * vitals + labs time series  -> 2-layer LSTM (labs carry a missingness mask)
  * 10 s ECG strips            -> small 1-D CNN
  * medical history / static   -> MLP
  * clinical text (phrase counts over fixed public vocabulary) -> linear
  * fusion head                -> single risk logit

Uncertainty is estimated with MC-dropout at inference time.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from . import config as C


class MultimodalRiskModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        seq_in = len(C.VITAL_CHANNELS) + 2 * len(C.LAB_CHANNELS)   # vitals + lab values + masks
        self.lstm = nn.LSTM(seq_in, C.HIDDEN, num_layers=2, batch_first=True, dropout=0.20)
        self.ecg_cnn = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=9, stride=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=7, stride=2), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 32, kernel_size=5, stride=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.ecg_head = nn.Linear(32, C.ECG_EMBED)
        self.static_head = nn.Sequential(
            nn.Linear(len(C.STATIC_FEATURES), 16), nn.ReLU(), nn.Linear(16, C.STATIC_EMBED))
        self.text_head = nn.Sequential(
            nn.Linear(C.N_TEXT, 16), nn.ReLU(), nn.Linear(16, C.TEXT_EMBED))
        fuse_in = C.HIDDEN + C.ECG_EMBED + C.STATIC_EMBED + C.TEXT_EMBED
        self.fuse = nn.Sequential(
            nn.Linear(fuse_in, 64), nn.ReLU(), nn.Dropout(C.DROPOUT), nn.Linear(64, 1))

    # ------------------------------------------------------------------ encode / forward
    def encode(self, batch: dict) -> torch.Tensor:
        x = torch.cat([batch["vitals"], batch["labs"], batch["lab_mask"]], dim=-1)  # [B, T, 17]
        _, (h_n, _) = self.lstm(x)
        seq_emb = h_n[-1]                                                          # [B, H]
        ecg = self.ecg_cnn(batch["ecg"].unsqueeze(1)).squeeze(-1)                  # [B, 32]
        ecg_emb = self.ecg_head(ecg)
        static_emb = self.static_head(batch["static"])
        text_emb = self.text_head(batch["text"])
        return torch.cat([seq_emb, ecg_emb, static_emb, text_emb], dim=-1)

    def forward(self, batch: dict) -> torch.Tensor:
        return self.fuse(self.encode(batch)).squeeze(-1)                           # [B] logits


# --------------------------------------------------------------------------- weights (Federated)
def get_weights(model: nn.Module) -> list[np.ndarray]:
    return [p.detach().cpu().numpy().copy() for p in model.parameters()]


def set_weights(model: nn.Module, weights: list[np.ndarray]) -> None:
    for p, w in zip(model.parameters(), weights):
        p.data.copy_(torch.from_numpy(np.asarray(w, dtype=np.float32)))


def weights_nbytes(weights: list[np.ndarray]) -> int:
    return int(sum(w.nbytes for w in weights))


def enable_mc_dropout(model: nn.Module) -> None:
    """Keep dropout active while the rest of the network is in eval mode."""
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


@torch.no_grad()
def predict_risk(model: nn.Module, batch: dict, mc_passes: int = C.MC_PASSES) -> tuple[float, float]:
    """Return (mean_risk, uncertainty) for a single-sample batch using MC-dropout."""
    model.eval()
    enable_mc_dropout(model)
    probs = []
    for _ in range(max(1, mc_passes)):
        probs.append(torch.sigmoid(model(batch)).item())
    model.eval()
    arr = np.asarray(probs, dtype=np.float64)
    return float(arr.mean()), float(arr.std(ddof=0))


@torch.no_grad()
def predict_batch(model: nn.Module, batch: dict) -> np.ndarray:
    """Deterministic probabilities (dropout off) for a batch."""
    model.eval()
    return torch.sigmoid(model(batch)).cpu().numpy()
