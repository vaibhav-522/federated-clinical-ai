"""FastAPI backend: serves the doctor dashboard + JSON APIs.

Security model (prototype):
  * every /api/* call requires an X-API-Key header (role: clinician | researcher | admin);
  * every call is written to artifacts/audit.log;
  * only model inferences leave the process — raw hospital data stays in data/<hospital>/.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np
import torch
from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse

from . import config as C, security
from .dataset import HospitalData, WindowDataset, load_all_hospitals
from .explain import explain_window
from .train import load_checkpoint

REGIMES = ("federated", "centralized", "local")


class State:
    """Lazily-loaded application state (models + data + metrics)."""

    def __init__(self) -> None:
        self.data: dict[str, HospitalData] = {}
        self.models: dict[str, torch.nn.Module] = {}
        self.thresholds: dict[str, float] = {}
        self.comparison: dict = {}
        self.fl_history: dict = {}
        self.ready = False
        self._lock = threading.Lock()
        self._risk_cache: dict = {}

    def load(self) -> None:
        if self.ready:
            return
        with self._lock:
            if self.ready:
                return
            self._load_unlocked()

    def _load_unlocked(self) -> None:
        self.data = load_all_hospitals()
        self.models["federated"], _ = load_checkpoint(C.ARTIFACT_DIR / "global_model.pt")
        self.models["centralized"], _ = load_checkpoint(C.ARTIFACT_DIR / "centralized_model.pt")
        self.comparison = json.loads(
            (C.ARTIFACT_DIR / "comparison.json").read_text(encoding="utf-8"))
        # thresholds are owned by comparison.json (re-selected at 97% specificity)
        for hid in C.HOSPITAL_IDS:
            m, _ = load_checkpoint(C.ARTIFACT_DIR / f"local_model_{hid}.pt")
            self.models[f"local:{hid}"] = m
            self.thresholds[f"local:{hid}"] = float(
                self.comparison["thresholds"][f"local:{hid}"])
        self.thresholds["federated"] = float(self.comparison["thresholds"]["federated"])
        self.thresholds["centralized"] = float(self.comparison["thresholds"]["centralized"])
        fl_path = C.ARTIFACT_DIR / "fl_history.json"
        self.fl_history = json.loads(fl_path.read_text(encoding="utf-8")) if fl_path.exists() else {}
        self.ready = True

    def model_for(self, regime: str, hospital: str | None = None) -> tuple:
        if regime not in REGIMES:
            raise HTTPException(400, f"regime must be one of {REGIMES}")
        key = f"local:{hospital}" if regime == "local" else regime
        if key not in self.models:
            raise HTTPException(400, "local regime requires a valid hospital id")
        return self.models[key], self.thresholds[key]


STATE = State()
app = FastAPI(title="FedCare Early Warning API", version="0.1.0",
              description=C.DISCLAIMER)


def require(role: str):
    def dep(x_api_key: str | None = Header(default=None)) -> str:
        got = security.authenticate(x_api_key)
        if not security.role_allows(got, role):
            raise HTTPException(status_code=401, detail=f"missing or insufficient API key (needs {role})")
        return got or ""
    return Depends(dep)


@app.middleware("http")
async def audit_middleware(request, call_next):
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        role = security.authenticate(request.headers.get("x-api-key"))
        security.audit("api_access", {"path": str(request.url.path), "status": response.status_code,
                                      "role": role or "anonymous"})
    return response


# --------------------------------------------------------------------------- helpers
def _window_risks(model, d: HospitalData, idx: np.ndarray, mc: int = 6) -> list[dict]:
    """Risk + uncertainty for an ordered array of window indices (batched MC-dropout)."""
    from torch.utils.data import default_collate

    from .model import enable_mc_dropout

    ds = WindowDataset(d, idx)
    batch = default_collate([ds[i] for i in range(len(ds))])
    model.eval()
    enable_mc_dropout(model)
    acc = np.zeros(len(ds))
    acc2 = np.zeros(len(ds))
    with torch.no_grad():
        for _ in range(max(1, mc)):
            p = torch.sigmoid(model(batch)).cpu().numpy().astype(np.float64)
            acc += p
            acc2 += p * p
    model.eval()
    mean = acc / max(1, mc)
    var = np.maximum(acc2 / max(1, mc) - mean * mean, 0.0)
    return [{"risk": round(float(mean[i]), 4), "uncertainty": round(float(np.sqrt(var[i])), 4),
             "t_end": int(d.t_end[idx[i]]), "mews": int(d.mews[idx[i]]),
             "y": int(d.y[idx[i]])} for i in range(len(ds))]


def _patient_indices(d: HospitalData, pid: int) -> np.ndarray:
    idx = np.where(d.patient == pid)[0]
    if len(idx) == 0:
        raise HTTPException(404, "patient not found")
    return idx[np.argsort(d.t_end[idx])]


def _first_alert(rows: list[dict], threshold: float) -> int | None:
    for r in rows:
        if r["risk"] >= threshold:
            return r["t_end"]
    return None


def _cached_rows(regime: str, hospital: str, pid: int) -> list[dict]:
    """Risk trajectory for a patient, cached per (regime, hospital, patient)."""
    key = (regime, hospital, int(pid))
    rows = STATE._risk_cache.get(key)
    if rows is None:
        d = STATE.data[hospital]
        model, _ = STATE.model_for(regime, hospital)
        idx = _patient_indices(d, int(pid))
        rows = _window_risks(model, d, idx, mc=6)
        STATE._risk_cache[key] = rows
    return rows


# --------------------------------------------------------------------------- routes
@app.get("/")
def dashboard():
    page = C.DASHBOARD_DIR / "index.html"
    if not page.exists():
        return JSONResponse({"detail": "dashboard not built yet", "hint": "see dashboard/index.html"},
                            status_code=404)
    return FileResponse(page, media_type="text/html")


@app.get("/api/overview")
def overview(role: str = require("clinician")):
    STATE.load()
    comp = STATE.comparison
    hospitals = []
    for row in comp["by_hospital"]:
        hospitals.append({
            "id": row["hospital"], "label": row["label"], "n_windows": row["n_windows"],
            "positive_rate": row["positive_rate"],
            "local_auroc": row["local"]["auroc"], "fed_auroc": row["federated"]["auroc"],
            "central_auroc": row["centralized"]["auroc"],
        })
    fl = STATE.fl_history
    rounds = []
    for rec in fl.get("per_round", []):
        rounds.append({"round": rec["round"], "bytes": rec["bytes"],
                       "train_loss": rec["metrics"].get("train_loss"),
                       "clients": rec.get("n_clients")})
    auroc_series = fl.get("flower_history", {}).get("auroc", [])
    return {
        "hospitals": hospitals,
        "fl": {"rounds": fl.get("rounds", 0), "per_round": rounds,
               "auroc_series": auroc_series,
               "total_bytes": fl.get("total_bytes", 0),
               "dp_sigma": fl.get("dp_sigma", 0)},
        "pooled": comp["pooled"],
        "privacy": comp["privacy"],
        "comm_cost": comp["comm_cost"],
        "disclaimer": comp["disclaimer"],
    }


@app.get("/api/comparison")
def comparison(role: str = require("researcher")):
    STATE.load()
    return STATE.comparison


@app.get("/api/patients")
def patients(hospital: str = Query(...), role: str = require("clinician")):
    STATE.load()
    if hospital not in STATE.data:
        raise HTTPException(404, "unknown hospital")
    d = STATE.data[hospital]
    model, thr = STATE.model_for("federated")
    out = []
    for pid in np.unique(d.patient):
        if int(d.split[d.patient == pid][0]) != 2:      # test patients only
            continue
        meta = d.meta["patients"][str(int(pid))]
        rows = _cached_rows("federated", hospital, int(pid))
        out.append({
            "patient_id": int(pid), "age": meta["age"], "female": meta["female"],
            "event_time": meta["event_time"], "event_type": meta["event_type"],
            "first_mews_time": meta["first_mews_cross"] if meta["first_mews_cross"] >= 0 else None,
            "stay_len": meta["stay_len"], "positive": meta["event_time"] is not None,
            "last_risk": rows[-1]["risk"], "threshold": round(thr, 4),
            "first_alert_time": _first_alert(rows, thr),
        })
    out.sort(key=lambda r: (-r["positive"], -(r["last_risk"] or 0)))
    return {"hospital": hospital, "label": C.HOSPITAL_LABELS[hospital], "threshold": round(thr, 4),
            "patients": out}


@app.get("/api/patient/{hospital}/{pid}")
def patient_detail(hospital: str, pid: int, regime: str = "federated",
                   role: str = require("clinician")):
    STATE.load()
    if hospital not in STATE.data:
        raise HTTPException(404, "unknown hospital")
    d = STATE.data[hospital]
    model, thr = STATE.model_for(regime, hospital)
    idx = _patient_indices(d, pid)
    rows = _cached_rows(regime, hospital, pid)
    meta = d.meta["patients"][str(pid)]
    notes = d.meta["notes"].get(str(pid), [])
    return {
        "hospital": hospital, "label": C.HOSPITAL_LABELS[hospital], "patient_id": pid,
        "regime": regime, "threshold": round(thr, 4),
        "event_time": meta["event_time"], "event_type": meta["event_type"],
        "first_mews_time": meta["first_mews_cross"] if meta["first_mews_cross"] >= 0 else None,
        "stay_len": meta["stay_len"], "age": meta["age"], "female": meta["female"],
        "comorb": meta["comorb"],
        "windows": rows,
        "first_alert_time": _first_alert(rows, thr),
        "notes": [{"hour": h, "phrases": [C.TEXT_PHRASES[i] for i in idxs]}
                  for h, idxs in notes],
        "disclaimer": C.DISCLAIMER,
    }


@app.get("/api/explain/{hospital}/{pid}")
def explain(hospital: str, pid: int, window: int = Query(0, ge=0),
            regime: str = "federated", method: str = Query("occlusion"),
            role: str = require("clinician")):
    STATE.load()
    if hospital not in STATE.data:
        raise HTTPException(404, "unknown hospital")
    d = STATE.data[hospital]
    model, thr = STATE.model_for(regime, hospital)
    idx = _patient_indices(d, pid)
    if window >= len(idx):
        raise HTTPException(404, "window index out of range")
    ds = WindowDataset(d, idx)
    result = explain_window(model, ds[window], threshold=thr,
                            method="shap" if method == "shap" else "occlusion")
    result.update({"hospital": hospital, "patient_id": pid, "window": window,
                   "t_end": int(d.t_end[idx[window]]), "regime": regime,
                   "disclaimer": C.DISCLAIMER})
    return result


@app.get("/api/audit")
def audit_log(role: str = require("admin")):
    return {"entries": security.read_audit(limit=200)}


@app.get("/health")
def health():
    return {"status": "ok", "service": "fedcare"}


@app.get("/api/whoami")
def whoami(x_api_key: str | None = Header(default=None)):
    """Return the role of the key the caller already presents.

    Safe to expose: it discloses nothing about any key the caller does not
    already hold. Used by the dashboard to resolve a manually entered key,
    since `/api/keys` deliberately no longer hands out admin/researcher
    credentials.
    """
    role = security.authenticate(x_api_key)
    if not role:
        raise HTTPException(status_code=401, detail="unknown API key")
    return {"key": x_api_key, "role": role}


@app.get("/api/keys")
def keys():
    """Bootstrap keys for the dashboard.

    Default — least privilege: clinician keys only, so an unauthenticated
    caller can never obtain an admin or researcher credential. This endpoint
    previously returned every key, including `fk-admin-000`, to anyone who
    could reach the port; higher-privilege keys were meant to be typed by hand
    in the dashboard's key selector.

    With `FEDCARE_OPEN_DEMO` set: every configured key is served instead, so a
    public demo link opens with the whole dashboard usable and no key prompt.
    That is an explicit, documented trade-off (README → Configuration) and is
    off by default.
    """
    if C.OPEN_DEMO:
        visible = dict(C.API_KEYS)
        note = ("OPEN DEMO MODE (FEDCARE_OPEN_DEMO): every configured key is "
                "served - anyone holding this URL can act as any role. "
                "Demo only; do not enable where it matters.")
    else:
        visible = {k: v for k, v in C.API_KEYS.items() if v == "clinician"}
        note = "clinician keys only; admin/researcher keys must be supplied locally"
    return {
        "keys": [{"key": k, "role": v} for k, v in visible.items()],
        "note": note,
    }


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn
    STATE.load()
    uvicorn.run(app, host=host, port=port, log_level="info")
