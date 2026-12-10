"""Dataset layer: a-priori normalization, torch datasets and dataloader helpers.

Normalization constants live in config and are fixed clinical values, so no
cross-hospital statistics are ever pooled or shared.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from . import config as C

SPLIT_NAMES = {0: "train", 1: "val", 2: "test"}


def normalize_vitals(raw: np.ndarray) -> np.ndarray:
    """raw: [..., 7] in clinical units -> normalized with fixed constants."""
    out = raw.copy()
    for i, ch in enumerate(C.VITAL_CHANNELS):
        m, s = C.VITAL_NORM[ch]
        out[..., i] = (out[..., i] - m) / s
    return out


def normalize_labs(raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.zeros_like(raw, dtype=np.float32)
    for i, ch in enumerate(C.LAB_CHANNELS):
        m, s = C.LAB_NORM[ch]
        out[..., i] = np.where(mask[..., i] > 0, (raw[..., i] - m) / s, 0.0)
    return out.astype(np.float32)


class HospitalData:
    """In-memory view of one hospital's window dataset (stays on that hospital's disk)."""

    def __init__(self, hospital_dir: Path):
        self.hospital_id = hospital_dir.name
        z = np.load(hospital_dir / "windows.npz")
        self.meta = json.loads((hospital_dir / "meta.json").read_text(encoding="utf-8"))
        self.vitals = normalize_vitals(z["vitals"])          # [N, 24, 7]
        self.labs = normalize_labs(z["labs"], z["lab_mask"])  # [N, 24, 5]
        self.lab_mask = z["lab_mask"].astype(np.float32)
        self.ecg = (z["ecg"] / 1.5).astype(np.float32)        # mV -> ~[-1, 1]
        self.static = z["static"].astype(np.float32)
        self.text = z["text"].astype(np.float32)
        self.y = z["y"].astype(np.float64)
        self.patient = z["patient"]
        self.t_end = z["t_end"]
        self.mews = z["mews"]
        self.split = z["split"]
        self.n = len(self.y)

    def subset(self, split: int) -> "WindowDataset":
        idx = np.where(self.split == split)[0]
        return WindowDataset(self, idx)

    def all_windows(self) -> "WindowDataset":
        return WindowDataset(self, np.arange(self.n))


class WindowDataset(Dataset):
    def __init__(self, data: HospitalData, indices: np.ndarray):
        self.data = data
        self.indices = np.asarray(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int) -> dict:
        j = int(self.indices[i])
        d = self.data
        return {
            "vitals": torch.from_numpy(d.vitals[j]),
            "labs": torch.from_numpy(d.labs[j]),
            "lab_mask": torch.from_numpy(d.lab_mask[j]),
            "ecg": torch.from_numpy(d.ecg[j]),
            "static": torch.from_numpy(d.static[j]),
            "text": torch.from_numpy(d.text[j]),
            "y": torch.tensor(d.y[j], dtype=torch.float32),
            "idx": torch.tensor(j, dtype=torch.int64),
        }


def make_loader(ds: WindowDataset, shuffle: bool, batch_size: int = C.BATCH_SIZE,
                seed: int = 0) -> DataLoader:
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=gen if shuffle else None, drop_last=False)


def load_all_hospitals(data_dir: Path | None = None) -> dict[str, HospitalData]:
    data_dir = data_dir or C.DATA_DIR
    return {hid: HospitalData(data_dir / hid) for hid in C.HOSPITAL_IDS}


def pooled_loader(datasets: dict[str, WindowDataset], shuffle: bool, batch_size: int = C.BATCH_SIZE,
                  seed: int = 0) -> DataLoader:
    """Concatenate several hospitals' windows into one loader (centralized oracle only)."""
    combined = torch.utils.data.ConcatDataset(list(datasets.values()))
    gen = torch.Generator()
    gen.manual_seed(seed)
    return DataLoader(combined, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=gen if shuffle else None)
