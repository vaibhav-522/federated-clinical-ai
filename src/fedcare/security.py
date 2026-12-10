"""Privacy and security primitives.

1. HMAC-SHA256 integrity signing of model updates (demo of authenticated model
   exchange between hospital and aggregation server).
2. Client-side differentially-private FedAvg: L2 clipping of each hospital's
   model delta + Gaussian noise, with a zCDP -> (eps, delta) accountant.
3. Role-based API access control (clinician / researcher / admin) + audit log.

These are prototype-grade controls; see README for the production hardening
path (mTLS, secure aggregation, KMS-managed secrets).
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import time
from pathlib import Path

import numpy as np

from . import config as C

# --------------------------------------------------------------------------- integrity
def sign_update(weights: list[np.ndarray], secret: str = C.HMAC_SECRET) -> str:
    h = hmac.new(secret.encode(), digestmod=hashlib.sha256)
    for w in weights:
        h.update(np.ascontiguousarray(w).tobytes())
    return h.hexdigest()


def verify_update(weights: list[np.ndarray], signature: str | None,
                  secret: str = C.HMAC_SECRET) -> bool:
    if not signature:
        return False
    return hmac.compare_digest(sign_update(weights, secret), str(signature))


def tamper(weights: list[np.ndarray], rng: np.random.Generator | None = None) -> list[np.ndarray]:
    """Flip one byte in one parameter — used by the tamper demo to show rejection."""
    rng = rng or np.random.default_rng(0)
    out = [w.copy() for w in weights]
    i = int(rng.integers(0, len(out)))
    flat = out[i].reshape(-1)
    j = int(rng.integers(0, flat.size))
    flat[j] = np.nextafter(flat[j], flat[j] + 1.0) if flat.dtype == np.float32 else flat[j] + 1e-6
    return out


# --------------------------------------------------------------------------- differential privacy
def clip_delta(delta: list[np.ndarray], clip: float = C.DP_CLIP) -> tuple[list[np.ndarray], float]:
    norms = [float(np.linalg.norm(d)) for d in delta]
    total = math.sqrt(sum(n * n for n in norms))
    scale = min(1.0, clip / total) if total > 0 else 1.0
    return [d * scale for d in delta], total


def privatize_delta(delta: list[np.ndarray], sigma: float, clip: float = C.DP_CLIP,
                    rng: np.random.Generator | None = None) -> tuple[list[np.ndarray], float]:
    """Clip to `clip`-norm then add N(0, (sigma*clip)^2) to every element (DP-FedAvg)."""
    delta, pre_norm = clip_delta(delta, clip)
    if sigma <= 0:
        return delta, pre_norm
    rng = rng or np.random.default_rng()
    noise_std = sigma * clip
    noisy = [d + rng.normal(0.0, noise_std, size=d.shape).astype(d.dtype) for d in delta]
    return noisy, pre_norm


def zcdp_epsilon(sigma: float, rounds: int, delta: float = C.DP_DELTA) -> float:
    """Conservative (eps, delta) for `rounds` Gaussian mechanisms of noise multiplier sigma.

    Each round is treated as a full-sensitivity Gaussian mechanism (no subsampling
    amplification), composed with zCDP: rho = R / (2 sigma^2), then
    eps = rho + 2 * sqrt(rho * ln(1/delta)). Returns 0.0 when sigma == 0.
    """
    if sigma <= 0:
        return 0.0
    rho = rounds / (2.0 * sigma * sigma)
    return float(rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta)))


# --------------------------------------------------------------------------- access control
ROLE_RANK = {"clinician": 1, "researcher": 2, "admin": 3}


def authenticate(api_key: str | None) -> str | None:
    if not api_key:
        return None
    return C.API_KEYS.get(api_key)


def role_allows(role: str | None, required: str) -> bool:
    if role is None:
        return False
    return ROLE_RANK.get(role, 0) >= ROLE_RANK[required]


def audit(event: str, detail: dict | None = None, log_path: Path | None = None) -> None:
    log_path = log_path or C.AUDIT_LOG
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "event": event, **(detail or {})}
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def read_audit(log_path: Path | None = None, limit: int = 200) -> list[dict]:
    log_path = log_path or C.AUDIT_LOG
    if not log_path.exists():
        return []
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    out = []
    for line in lines[-limit:]:
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return list(reversed(out))
