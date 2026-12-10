"""Comparison harness: local-only vs federated vs centralized training.

Produces artifacts/comparison.json with:
  * per-hospital and pooled discrimination (AUROC / AUPRC / Brier);
  * cross-hospital generalization (why federation helps);
  * early-warning lead time: hours the model alerts *before* a conventional
    MEWS-style fixed threshold crosses and before the deterioration event;
  * communication cost of federated training;
  * privacy posture (DP epsilon, HMAC verification, raw records transferred).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config as C
from .dataset import HospitalData, load_all_hospitals, make_loader, pooled_loader
from .model import get_weights, weights_nbytes
from .train import (choose_threshold, evaluate_model, load_checkpoint, make_model,
                    save_checkpoint, train_model)


# --------------------------------------------------------------------------- training regimes
def train_local_models(data: dict[str, HospitalData], epochs: int = C.FINAL_EPOCHS,
                       out_dir: Path | None = None, log=None) -> dict:
    """One model per hospital, trained only on that hospital's data."""
    out_dir = out_dir or C.ARTIFACT_DIR
    results = {}
    for i, (hid, d) in enumerate(data.items()):
        if log:
            log(f"[local] training {hid} ({epochs} epochs)...")
        model = make_model(seed=200 + i)
        hist = train_model(model, make_loader(d.subset(0), shuffle=True, seed=i),
                           make_loader(d.subset(1), shuffle=False), epochs=epochs,
                           log_every=max(1, epochs // 3))
        thr = choose_threshold(model, make_loader(d.subset(1), shuffle=False))
        metrics = evaluate_model(model, make_loader(d.subset(2), shuffle=False))
        save_checkpoint(model, out_dir / f"local_model_{hid}.pt",
                        {"regime": "local", "hospital": hid, "threshold": thr,
                         "test_metrics": metrics, "history": hist})
        results[hid] = {"threshold": thr, "test_metrics": metrics}
    return results


def train_centralized(data: dict[str, HospitalData], epochs: int = C.FINAL_EPOCHS,
                      out_dir: Path | None = None, log=None) -> dict:
    """Oracle: pooled data from all three hospitals in one place (upper bound)."""
    out_dir = out_dir or C.ARTIFACT_DIR
    if log:
        log(f"[centralized] training on pooled data ({epochs} epochs)...")
    train = pooled_loader({h: d.subset(0) for h, d in data.items()}, shuffle=True, seed=0)
    val = pooled_loader({h: d.subset(1) for h, d in data.items()}, shuffle=False)
    test = pooled_loader({h: d.subset(2) for h, d in data.items()}, shuffle=False)
    model = make_model(seed=300)
    hist = train_model(model, train, val, epochs=epochs, log_every=max(1, epochs // 3))
    thr = choose_threshold(model, val)
    metrics = evaluate_model(model, test)
    save_checkpoint(model, out_dir / "centralized_model.pt",
                    {"regime": "centralized", "threshold": thr,
                     "test_metrics": metrics, "history": hist})
    return {"threshold": thr, "test_metrics": metrics}


# --------------------------------------------------------------------------- helpers
def _risks(model, ds) -> np.ndarray:
    loader = make_loader(ds, shuffle=False)
    import torch
    preds = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            batch = {k: (v.to(next(model.parameters()).device) if torch.is_tensor(v) else v)
                     for k, v in batch.items()}
            preds.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(preds)


def _lead_time_for_hospital(model, d: HospitalData, threshold: float) -> dict:
    """Alert timing on this hospital's test patients vs MEWS and vs the event."""
    idx = np.where(d.split == 2)[0]
    if len(idx) == 0:
        return {}
    risks = _risks(model, d.subset(2))
    patients = d.patient[idx]
    t_ends = d.t_end[idx]

    rows = []
    for pid in np.unique(patients):
        m = patients == pid
        order = np.argsort(t_ends[m])
        tt, rr = t_ends[m][order], risks[m][order]
        meta = d.meta["patients"][str(int(pid))]
        event_time = meta["event_time"]
        first_alert = tt[rr >= threshold]
        first_alert = int(first_alert[0]) if len(first_alert) else None
        first_mews = meta["first_mews_cross"]
        first_mews = int(first_mews) if first_mews >= 0 else None
        rows.append(dict(event_time=event_time, first_alert=first_alert,
                         first_mews=first_mews,
                         positive=event_time is not None))
    pos = [r for r in rows if r["positive"] and r["first_alert"] is not None]
    pos_noalert = sum(1 for r in rows if r["positive"] and r["first_alert"] is None)
    neg = [r for r in rows if not r["positive"]]
    lead_event = [r["event_time"] - r["first_alert"] for r in pos if r["first_alert"] is not None]
    # compare against MEWS only where MEWS ever crossed
    comparable = [r for r in pos if r["first_alert"] is not None and r["first_mews"] is not None]
    lead_mews = [r["first_mews"] - r["first_alert"] for r in comparable]

    def _med(xs):
        return round(float(np.median(xs)), 2) if xs else None

    return {
        "n_patients": int(len(rows)),
        "n_positive": int(sum(1 for r in rows if r["positive"])),
        "caught_before_event": round(
            sum(1 for r in pos if r["first_alert"] is not None) / max(1, len(pos) + pos_noalert), 3),
        "median_hours_before_event": _med(lead_event),
        "median_hours_before_mews_cross": _med(lead_mews),
        "pct_alerting_before_mews": round(
            sum(1 for x in lead_mews if x > 0) / len(lead_mews), 3) if lead_mews else None,
        "pct_alerting_2h_before_mews": round(
            sum(1 for x in lead_mews if x >= 2) / len(lead_mews), 3) if lead_mews else None,
        "n_compared_with_mews": len(lead_mews),
        "false_alarm_rate": round(
            sum(1 for r in neg if r["first_alert"] is not None) / max(1, len(neg)), 3),
    }


# --------------------------------------------------------------------------- main
def _json_safe(obj):
    """NaN/inf are not valid JSON — convert to None so browsers can parse it."""
    import math
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.floating,)):
        return float(obj) if np.isfinite(obj) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def run_evaluation(data: dict[str, HospitalData] | None = None, out_dir: Path | None = None,
                   log=print) -> dict:
    out_dir = out_dir or C.ARTIFACT_DIR
    data = data or load_all_hospitals()

    models, thresholds = {}, {}
    # thresholds are re-chosen here for every regime so they all honour
    # C.TARGET_SPECIFICITY on validation data (never on test data)
    for hid, d in data.items():
        m, _extra = load_checkpoint(out_dir / f"local_model_{hid}.pt")
        models[f"local:{hid}"] = m
        thresholds[f"local:{hid}"] = choose_threshold(m, make_loader(d.subset(1), shuffle=False))
    cent, _ = load_checkpoint(out_dir / "centralized_model.pt")
    fed, _ = load_checkpoint(out_dir / "global_model.pt")

    # federated & centralized thresholds: pooled validation predictions
    val_sets = [d.subset(1) for d in data.values()]
    pooled_val = pooled_loader({h: s for h, s in zip(C.HOSPITAL_IDS, val_sets)}, shuffle=False)
    thr_cent = choose_threshold(cent, pooled_val)
    fed_thr = choose_threshold(fed, pooled_val)
    thresholds["federated"] = fed_thr
    thresholds["centralized"] = thr_cent

    # ------------------------------------------------------------------ discrimination
    def _eval(model, ds):
        return evaluate_model(model, make_loader(ds, shuffle=False))

    by_hospital = []
    for hid, d in data.items():
        row = {"hospital": hid, "label": C.HOSPITAL_LABELS[hid],
               "n_windows": int(d.n), "positive_rate": round(float(d.y.mean()), 4),
               "local": _eval(models[f"local:{hid}"], d.subset(2)),
               "federated": _eval(fed, d.subset(2)),
               "centralized": _eval(cent, d.subset(2))}
        by_hospital.append(row)

    pooled = {}
    for regime, model in [("federated", fed), ("centralized", cent)]:
        vals = [_eval(model, d.subset(2)) for d in data.values()]
        pooled[regime] = {
            "auroc": round(float(np.mean([v["auroc"] for v in vals])), 4),
            "auprc": round(float(np.mean([v["auprc"] for v in vals])), 4),
            "brier": round(float(np.mean([v["brier"] for v in vals])), 4),
            "n": int(sum(v["n"] for v in vals))}
    local_pooled = [ _eval(models[f"local:{hid}"], d.subset(2)) for hid, d in data.items()]
    pooled["local"] = {
        "auroc": round(float(np.mean([v["auroc"] for v in local_pooled])), 4),
        "auprc": round(float(np.mean([v["auprc"] for v in local_pooled])), 4),
        "brier": round(float(np.mean([v["brier"] for v in local_pooled])), 4),
        "n": int(sum(v["n"] for v in local_pooled))}

    # ------------------------------------------------------------------ cross-hospital
    cross = []
    for src in C.HOSPITAL_IDS:
        for dst in C.HOSPITAL_IDS:
            if src == dst:
                continue
            v = _eval(models[f"local:{src}"], data[dst].subset(2))
            cross.append({"train": src, "test": dst, "auroc": round(v["auroc"], 4),
                          "auprc": round(v["auprc"], 4)})

    # ------------------------------------------------------------------ lead time
    lead = []
    for hid, d in data.items():
        lead.append({"regime": "local", "hospital": hid,
                     **_lead_time_for_hospital(models[f"local:{hid}"], d, thresholds[f"local:{hid}"])})
    for regime, model in [("federated", fed), ("centralized", cent)]:
        for hid, d in data.items():
            lead.append({"regime": regime, "hospital": hid,
                         **_lead_time_for_hospital(model, d, thresholds[regime])})

    def _pooled_lead(regime: str) -> dict:
        rows = [r for r in lead if r["regime"] == regime]
        n_pos = sum(r.get("n_positive", 0) for r in rows)
        caught = sum(round(r.get("caught_before_event", 0) * r.get("n_positive", 0))
                     for r in rows if r.get("median_hours_before_event") is not None)
        mews = [r for r in rows if r.get("pct_alerting_before_mews") is not None]
        return {
            "n_positive": n_pos,
            "caught_before_event": round(caught / max(1, n_pos), 3),
            "median_hours_before_mews_cross": (
                round(float(np.mean([r["median_hours_before_mews_cross"] for r in mews
                                     if r["median_hours_before_mews_cross"] is not None])), 2)
                if mews else None),
            "pct_alerting_before_mews": (
                round(float(np.mean([r["pct_alerting_before_mews"] for r in mews])), 3)
                if mews else None),
            "pct_alerting_2h_before_mews": (
                round(float(np.mean([r["pct_alerting_2h_before_mews"] for r in mews])), 3)
                if mews else None),
            "false_alarm_rate": round(float(np.mean([r["false_alarm_rate"] for r in rows])), 3),
        }

    lead_pooled = [{"regime": r, **_pooled_lead(r)}
                   for r in ["local", "federated", "centralized"]]

    # ------------------------------------------------------------------ comm + privacy
    fl_hist = {}
    fl_path = out_dir / "fl_history.json"
    if fl_path.exists():
        fl_hist = json.loads(fl_path.read_text(encoding="utf-8"))
    params_bytes = weights_nbytes(get_weights(fed))
    rounds = int(fl_hist.get("rounds", C.FL_ROUNDS))
    comm = {"rounds": rounds, "clients": len(C.HOSPITAL_IDS),
            "model_param_bytes": params_bytes,
            "bytes_per_round_upload": int(sum(fl_hist.get("bytes_per_round", []))),
            "bytes_total_bidirectional": int(2 * sum(fl_hist.get("bytes_per_round", []))),
            "raw_patient_records_transferred": 0}
    privacy = {
        "raw_data_leaves_hospital": False,
        "transport": "model weights only, HMAC-SHA256 signed per update",
        "hmac_updates_verified": int(sum(1 for v in fl_hist.get("verifications", []) if v["verified"])),
        "hmac_updates_rejected": int(sum(1 for v in fl_hist.get("verifications", []) if not v["verified"])),
        "dp_enabled": bool(fl_hist.get("dp_sigma", 0) > 0),
        "dp_sigma": float(fl_hist.get("dp_sigma", 0)),
        "dp_clip": float(fl_hist.get("dp_clip", C.DP_CLIP)),
        "epsilon_delta": [round(float(fl_hist.get("epsilon", 0.0)), 3), C.DP_DELTA]
        if fl_hist.get("dp_sigma", 0) > 0 else None,
        "access_control": "role-based API keys (clinician/researcher/admin) + audit log",
    }

    comparison = _json_safe({
        "disclaimer": C.DISCLAIMER,
        "thresholds": {k: round(float(v), 4) for k, v in thresholds.items()},
        "by_hospital": by_hospital,
        "pooled": pooled,
        "cross_hospital": cross,
        "lead_time_by_hospital": lead,
        "lead_time_pooled": lead_pooled,
        "comm_cost": comm,
        "privacy": privacy,
    })
    (out_dir / "comparison.json").write_text(json.dumps(comparison, indent=1), encoding="utf-8")
    if log:
        log(f"[eval] pooled AUROC  local={pooled['local']['auroc']}  "
            f"federated={pooled['federated']['auroc']}  centralized={pooled['centralized']['auroc']}")
        log(f"[eval] wrote {out_dir / 'comparison.json'}")
    return comparison
