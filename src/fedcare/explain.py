"""Explainability engine: what influenced a prediction, when, and how sure we are.

Method: grouped occlusion on the *real* model (no surrogate).
  * feature attribution  -> replace one channel/phrase with its normal value,
                            measure the drop in predicted risk;
  * temporal attribution -> blank out 6-hour segments of the physiologic stream;
  * hourly heatmap       -> blank one feature in one hour at a time;
  * uncertainty          -> standard deviation of MC-dropout risk estimates.

This is fast (<1 s per explanation on CPU), faithful to the model, and gives
clinicians both a "what" and a "when".
"""
from __future__ import annotations

import numpy as np
import torch

from . import config as C
from .model import enable_mc_dropout, predict_risk

CHUNKS = [(0, 6, "-24 to -18 h"), (6, 12, "-18 to -12 h"),
          (12, 18, "-12 to -6 h"), (18, 24, "-6 to now")]
UNITS = {"hr": "bpm", "sbp": "mmHg", "dbp": "mmHg", "map": "mmHg", "rr": "/min",
         "spo2": "%", "temp": "\u00b0C", "lactate": "mmol/L", "creatinine": "mg/dL",
         "wbc": "K/\u00b5L", "platelets": "K/\u00b5L", "bilirubin": "mg/dL"}


def _clone(sample: dict) -> dict:
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in sample.items()}


def _as_batch(sample: dict) -> dict:
    """Add a batch dimension of 1 to every tensor in a single-window sample.

    Tensors are cloned so that occlusion mutations never touch the source sample.
    """
    return {k: (v.clone().unsqueeze(0) if torch.is_tensor(v) else v)
            for k, v in sample.items()}


def _risk(model: torch.nn.Module, batch: dict) -> float:
    model.eval()
    with torch.no_grad():
        return float(torch.sigmoid(model(batch)).item())


def _logit(model: torch.nn.Module, batch: dict) -> float:
    """Raw log-odds. Attribution uses this scale because probabilities saturate
    near 0/1: at risk=99.7% removing one feature barely moves the probability,
    but the log-odds drop is still large and discriminative."""
    model.eval()
    with torch.no_grad():
        return float(model(batch).item())


def _shap_deltas(model: torch.nn.Module, sample: dict,
                 groups: list[tuple[str, callable]]) -> dict[str, float]:
    """Optional SHAP (KernelExplainer) over grouped inputs.

    Background = every group at its normal/absent value; instance = the patient's
    actual values. Returns {group name: SHAP value} (contribution vs. all-normal).
    Falls back to the caller if shap is unavailable.
    """
    import shap  # optional dependency

    def f(mask: np.ndarray) -> np.ndarray:
        out = np.empty(mask.shape[0], dtype=np.float64)
        for i, row in enumerate(mask):
            b = _as_batch(sample)
            for gi, (_, mutate) in enumerate(groups):
                if row[gi] < 0.5:
                    mutate(b)
            out[i] = _logit(model, b)
        return out

    n = len(groups)
    background = np.zeros((1, n))
    explainer = shap.KernelExplainer(f, background)
    sv = np.asarray(explainer.shap_values(np.ones((1, n)), nsamples=min(256, 4 * n + 64),
                                          silent=True), dtype=np.float64)
    if sv.ndim == 2:
        sv = sv[0]
    return {name: float(v) for (name, _), v in zip(groups, sv)}


def _unnorm_vitals(sample: dict) -> np.ndarray:
    v = sample["vitals"].cpu().numpy()                      # [24, 7] normalized
    out = v.copy()
    for i, ch in enumerate(C.VITAL_CHANNELS):
        m, s = C.VITAL_NORM[ch]
        out[:, i] = out[:, i] * s + m
    return out


def _unnorm_labs(sample: dict) -> np.ndarray:
    v = sample["labs"].cpu().numpy()
    mask = sample["lab_mask"].cpu().numpy()
    out = v.copy()
    for i, ch in enumerate(C.LAB_CHANNELS):
        m, s = C.LAB_NORM[ch]
        out[:, i] = out[:, i] * s + m
    out[mask == 0] = np.nan
    return out


def _trend(name: str, raw: np.ndarray) -> str | None:
    """Direction of change over the window in clinical units."""
    last = raw[18:24]
    prev = raw[12:18]
    if np.isnan(last).all() or np.isnan(prev).all():
        return None
    delta = float(np.nanmean(last) - np.nanmean(prev))
    if abs(delta) < 1e-6:
        return "unchanged"
    direction = "rising" if delta > 0 else "falling"
    return f"{direction} ({delta:+.1f} {UNITS.get(name, '')})".strip()


def explain_window(model: torch.nn.Module, sample: dict, threshold: float,
                   n_mc: int = C.MC_PASSES, top_k: int = 6,
                   method: str = "occlusion") -> dict:
    """Explain one window sample (single example, no batch dim).

    method='occlusion' (default, fast) or method='shap' (KernelExplainer over
    grouped inputs; falls back to occlusion if shap is not installed).
    """
    batch = _as_batch(sample)
    risk, unc = predict_risk(model, batch, mc_passes=n_mc)
    base = _logit(model, batch)   # attribution baseline in log-odds (see _logit)

    feats: list[dict] = []
    mutators: dict[str, callable] = {}                        # group name -> occlusion function

    def occl(mutate) -> float:
        b = _as_batch(sample)
        mutate(b)
        return _logit(model, b)

    # ---- occlusion mutators for every group
    for i, ch in enumerate(C.VITAL_CHANNELS):
        mutators[ch] = lambda b, i=i: b["vitals"].__setitem__((slice(None), i), 0.0)
    for i, ch in enumerate(C.LAB_CHANNELS):
        mutators[ch] = lambda b, i=i: b["labs"].__setitem__((slice(None), i), 0.0)
    mutators["ecg"] = lambda b: b["ecg"].zero_()
    for i, name in enumerate(C.STATIC_FEATURES):
        mutators[name] = lambda b, i=i: b["static"].__setitem__((Ellipsis, i), 0.0)

    # ---- vital channels
    raw_v = _unnorm_vitals(sample)
    for i, ch in enumerate(C.VITAL_CHANNELS):
        d = base - occl(mutators[ch])
        tr = _trend(ch, raw_v[:, i])
        feats.append({"name": ch, "label": C.VITAL_LABELS[ch], "delta": round(d, 4),
                      "unit": UNITS.get(ch, ""), "trend": tr})

    # ---- lab channels (occlude = "lab at normal value")
    raw_l = _unnorm_labs(sample)
    for i, ch in enumerate(C.LAB_CHANNELS):
        d = base - occl(mutators[ch])
        tr = _trend(ch, raw_l[:, i])
        feats.append({"name": ch, "label": C.LAB_LABELS[ch], "delta": round(d, 4),
                      "unit": UNITS.get(ch, ""), "trend": tr})

    # ---- ECG strip
    feats.append({"name": "ecg", "label": "ECG strip", "delta": round(
        base - occl(mutators["ecg"]), 4), "unit": "", "trend": None})

    # ---- static history
    static = sample["static"].cpu().numpy()
    for i, name in enumerate(C.STATIC_FEATURES):
        d = base - occl(mutators[name])
        if abs(d) < 1e-4:
            continue
        feats.append({"name": name, "label": C.STATIC_LABELS[name],
                      "delta": round(d, 4), "unit": "",
                      "trend": ("present" if static[i] > 0.5 else "absent")
                      if name != "age_z" else f"age ~{60 + 15 * static[i]:.0f}"})

    # ---- clinical text (only phrases actually present in the window)
    text = sample["text"].cpu().numpy()
    text_feats = []
    for i, phrase in enumerate(C.TEXT_PHRASES):
        if text[i] <= 0:
            continue
        mutators[f"text:{i}"] = lambda b, i=i: b["text"].__setitem__((Ellipsis, i), 0.0)
        d = base - occl(mutators[f"text:{i}"])
        text_feats.append({"phrase": phrase, "delta": round(d, 4)})
    text_feats.sort(key=lambda r: -r["delta"])

    # ---- optional SHAP attribution over the same groups
    used_method = "occlusion (log-odds) + MC-dropout"
    if method == "shap":
        try:
            groups = [(f["name"], mutators[f["name"]]) for f in feats]
            groups += [(f"text:{i}", mutators[f"text:{i}"])
                       for i in range(C.N_TEXT) if f"text:{i}" in mutators]
            sv = _shap_deltas(model, sample, groups)
            for f in feats:
                if f["name"] in sv:
                    f["delta"] = round(sv[f["name"]], 4)
            for t in text_feats:
                key = next((k for k, v in mutators.items()
                            if k.startswith("text:") and
                            C.TEXT_PHRASES[int(k.split(":")[1])] == t["phrase"]), None)
                if key and key in sv:
                    t["delta"] = round(sv[key], 4)
            used_method = "SHAP (KernelExplainer, log-odds) + MC-dropout"
        except Exception:
            used_method = "occlusion (log-odds) + MC-dropout (shap unavailable)"

    # ---- temporal attribution (6 h chunks of the physiologic stream)
    temporal = []
    for a, b_, label in CHUNKS:
        def mut(bb, a=a, b_=b_):
            bb["vitals"][:, a:b_, :] = 0.0
            bb["labs"][:, a:b_, :] = 0.0
        temporal.append({"label": label, "delta": round(base - occl(mut), 4)})

    # ---- hourly heatmap for the top 3 raw features
    top3 = sorted([f for f in feats if f["name"] in C.VITAL_CHANNELS + C.LAB_CHANNELS],
                  key=lambda r: -abs(r["delta"]))[:3]
    heat_values, heat_names, heat_labels = [], [], []
    for f in top3:
        i = C.VITAL_CHANNELS + C.LAB_CHANNELS
        idx = i.index(f["name"])
        is_vital = f["name"] in C.VITAL_CHANNELS
        row = []
        for h in range(C.SEQ_LEN):
            def mut(bb, idx=idx, h=h, is_vital=is_vital):
                if is_vital:
                    bb["vitals"][:, h, idx] = 0.0
                else:
                    bb["labs"][:, h, idx] = 0.0
            row.append(round(base - occl(mut), 4))
        heat_values.append(row)
        heat_names.append(f["label"])
        heat_labels.append(f["name"])
    hour_labels = [f"-{C.SEQ_LEN - h} h" if h < C.SEQ_LEN - 1 else "now" for h in range(C.SEQ_LEN)]

    feats.sort(key=lambda r: -r["delta"])
    top = [f for f in feats if f["delta"] > 0.02][:top_k]

    # ---- rationale sentence
    parts = [f"{f['label']}" + (f" ({f['trend']})" if f.get("trend") else "") for f in top[:3]]
    redflag = {p for p, k in zip(C.TEXT_PHRASES, C.TEXT_KINDS) if k == "redflag"}
    txt = [t["phrase"] for t in text_feats
           if t["delta"] > 0.02 and t["phrase"] in redflag][:2]
    if parts:
        rationale = (f"Risk {risk:.0%} (threshold {threshold:.0%}) is driven most by "
                     + ", ".join(parts) + ".")
    else:
        top_chunk = max(temporal, key=lambda t: t["delta"])
        if top_chunk["delta"] > 0.05:
            rationale = (f"Risk {risk:.0%} (threshold {threshold:.0%}); the deterioration signal "
                         f"is concentrated in the {top_chunk['label']} window.")
        else:
            rationale = f"Risk {risk:.0%} (threshold {threshold:.0%}) with no single dominant factor."
    if txt:
        rationale += " Supporting chart language: " + "; ".join(f'\u201c{t}\u201d' for t in txt) + "."
    if unc >= 0.08:
        rationale += " Model is uncertain on this window — recommend clinician review."
    elif risk >= threshold:
        rationale += " Alert: review this patient now."

    return {
        "risk": round(risk, 4),
        "uncertainty": round(unc, 4),
        "threshold": round(threshold, 4),
        "alert": bool(risk >= threshold),
        "method": used_method,
        "features": top,
        "all_features": feats[:12],
        "text": text_feats[:4],
        "temporal": {"labels": [t["label"] for t in temporal],
                     "deltas": [t["delta"] for t in temporal]},
        "heat": {"features": heat_names, "names": heat_labels,
                 "hours": hour_labels, "values": heat_values},
        "rationale": rationale,
    }
