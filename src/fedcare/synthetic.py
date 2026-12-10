"""Synthetic, de-identified multi-hospital ICU-style data generator.

Three simulated hospitals have deliberately different populations, monitoring
frequencies, note styles and deterioration rates (non-IID data), which is what
makes federated learning worthwhile versus training at a single site.

Latent process per patient
--------------------------
* an acuity score s(t) drifts upward and ramps sharply before a deterioration
  event (rapid response / intubation / vasopressors / ICU transfer);
* vitals, labs, ECG morphology and nursing-note language are all emissions
  from s(t), so early warning must come from *trends*, not fixed thresholds.

Labels
------
y(window ending at t) = 1 iff an event occurs within (t, t + 6h].
A conventional MEWS-style score is also computed per hour so we can measure
how much earlier the model warns compared with the fixed threshold.

Everything here is synthetic. No real patient data is used.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config as C

# --------------------------------------------------------------------------- hospital params (non-IID)
HOSPITAL_PARAMS: dict[str, dict] = {
    "hospital_a": dict(
        seed=11, n_patients=300, age_mean=62.0, age_std=13.0,
        comorb={"chf": 0.12, "ckd": 0.14, "copd": 0.15, "dm": 0.26, "htn": 0.46,
                "sepsis_hist": 0.07, "cancer": 0.11, "prior_icu": 0.18},
        base_hr=76.0, base_spo2=96.5, base_sbp=124.0, base_rr=18.0,
        lab_interval=8.0, vital_noise=1.0, event_prob=0.34, stay_range=(36, 96),
    ),
    "hospital_b": dict(
        seed=22, n_patients=240, age_mean=71.0, age_std=11.0,
        comorb={"chf": 0.26, "ckd": 0.27, "copd": 0.22, "dm": 0.34, "htn": 0.62,
                "sepsis_hist": 0.11, "cancer": 0.13, "prior_icu": 0.26},
        base_hr=71.0, base_spo2=95.0, base_sbp=117.0, base_rr=17.0,
        lab_interval=12.0, vital_noise=0.9, event_prob=0.38, stay_range=(40, 108),
    ),
    "hospital_c": dict(
        seed=33, n_patients=200, age_mean=54.0, age_std=15.0,
        comorb={"chf": 0.07, "ckd": 0.09, "copd": 0.09, "dm": 0.18, "htn": 0.30,
                "sepsis_hist": 0.16, "cancer": 0.09, "prior_icu": 0.22},
        base_hr=83.0, base_spo2=97.0, base_sbp=128.0, base_rr=19.0,
        lab_interval=6.0, vital_noise=1.3, event_prob=0.30, stay_range=(30, 84),
    ),
}

EVENT_TYPES = ["rapid response", "intubation", "vasopressor initiation", "ICU transfer"]


# --------------------------------------------------------------------------- helpers
def mews_score(hr: float, sbp: float, rr: float, temp: float) -> int:
    """Conventional MEWS-style early warning score (fixed thresholds)."""
    s = 0
    s += 3 if hr < 40 else 1 if hr <= 50 else 0 if hr <= 100 else 1 if hr <= 110 else 2 if hr <= 120 else 3
    s += 3 if sbp < 70 else 2 if sbp < 80 else 1 if sbp < 100 else 0 if sbp <= 200 else 3
    s += 2 if rr < 8 else 0 if rr <= 20 else 1 if rr <= 25 else 2 if rr <= 30 else 3
    s += 1 if temp < 35.0 else 0 if temp <= 38.5 else 1
    return int(s)


def _acuity(stay_len: int, event_time: int | None, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(stay_len, dtype=np.float64)
    s = np.clip(rng.normal(0.35, 0.15), 0.05, 0.95) + 0.004 * t
    s = s + 0.15 * np.sin(t / rng.uniform(9.0, 16.0) + rng.uniform(0, 6.28))
    if event_time is not None:
        ramp_start = max(0.0, event_time - 12.0)
        prog = np.clip((t - ramp_start) / max(1.0, event_time - ramp_start), 0.0, None)
        s = s + (prog ** 1.6) * rng.uniform(1.0, 1.7)
        s[t >= event_time] += rng.uniform(0.3, 0.7)
    return np.clip(s, 0.0, 3.2)


def _ecg_strip(hr: float, st_shift: float, rng: np.random.Generator) -> np.ndarray:
    """Synthetic 10 s lead-II-like strip: summed gaussians + noise + baseline wander."""
    sr, dur = C.ECG_SAMPLE_RATE, C.ECG_DURATION
    n = sr * dur
    t = np.arange(n) / sr
    sig = np.zeros(n)
    rr = 60.0 / max(30.0, min(190.0, hr))
    t_amp = 0.28 * (1.0 - 1.7 * st_shift)          # T wave flattens then inverts
    r_amp = 1.0 - 0.25 * st_shift
    for b0 in np.arange(0.0, dur, rr):
        def add(center: float, amp: float, width: float) -> None:
            nonlocal sig
            tc = b0 + center * rr
            if 0 <= tc < dur:
                sig += amp * np.exp(-0.5 * ((t - tc) / width) ** 2)

        add(0.16, 0.12, 0.022)                      # P
        add(0.30, -0.10, 0.008)                     # Q
        add(0.32, r_amp, 0.010)                     # R
        add(0.345, -0.22, 0.010)                    # S
        add(0.46, t_amp, 0.026)                     # T
    sig += rng.normal(0.0, 0.03, n)
    sig += 0.02 * np.sin(2 * np.pi * 0.28 * t + rng.uniform(0, 6.28))
    return sig.astype(np.float32)


def _vitals_hourly(stay_len, s, params, rng):
    noise = params["vital_noise"]
    hr = params["base_hr"] + 19.0 * s + rng.normal(0, 3.0 * noise, stay_len)
    rr = params["base_rr"] + 4.6 * s + rng.normal(0, 1.4 * noise, stay_len)
    spo2 = params["base_spo2"] - 2.4 * s + rng.normal(0, 0.7 * noise, stay_len)
    spo2 = np.where(s > 1.8, spo2 - 3.0, spo2)       # oxygen support step-down
    sbp = params["base_sbp"] - 13.0 * s + rng.normal(0, 4.0 * noise, stay_len)
    dbp = sbp * 0.62 + rng.normal(0, 2.0 * noise, stay_len)
    map_ = dbp + (sbp - dbp) / 3.0
    temp = 36.7 + 0.35 * s + rng.normal(0, 0.35, stay_len)
    hr = np.clip(hr, 35, 185); rr = np.clip(rr, 6, 44)
    spo2 = np.clip(spo2, 78, 100); sbp = np.clip(sbp, 55, 205); dbp = np.clip(dbp, 30, 130)
    temp = np.clip(temp, 33.5, 41.0)
    map_ = np.clip(map_, 40, 150)
    return np.stack([hr, sbp, dbp, map_, rr, spo2, temp], axis=1)  # [stay, 7]


def _labs(stay_len, s, params, rng):
    times = {ch: [] for ch in C.LAB_CHANNELS}
    vals = {ch: [] for ch in C.LAB_CHANNELS}
    coef = {"lactate": 0.85, "creatinine": 0.16, "wbc": 1.6, "platelets": -16.0, "bilirubin": 0.22}
    base = {"lactate": 1.3, "creatinine": 1.0, "wbc": 9.0, "platelets": 235.0, "bilirubin": 0.9}
    sd = {"lactate": 0.25, "creatinine": 0.10, "wbc": 1.2, "platelets": 18.0, "bilirubin": 0.18}
    draws = np.arange(params["lab_interval"] * 0.6, stay_len, params["lab_interval"])
    for dt in draws:
        j = int(min(stay_len - 1, max(0, round(dt + rng.normal(0, 1.0)))))
        for ch in C.LAB_CHANNELS:
            if rng.random() < (0.92 if ch == "lactate" else 0.85):   # occasional skipped draw
                times[ch].append(float(j))
                vals[ch].append(base[ch] + coef[ch] * s[j] + rng.normal(0, sd[ch]))
    for ch, lo, hi in [("lactate", 0.3, 15), ("creatinine", 0.2, 8), ("wbc", 0.5, 35),
                       ("platelets", 15, 650), ("bilirubin", 0.1, 12)]:
        times[ch] = np.asarray(times[ch], dtype=np.float64)
        vals[ch] = np.clip(np.asarray(vals[ch], dtype=np.float64), lo, hi)
    return times, vals


def _notes(stay_len, s, event_time, params, rng) -> list[tuple[int, list[int]]]:
    """Notes every 6 h; red-flag phrase count rises with acuity."""
    red_idx = [i for i, k in enumerate(C.TEXT_KINDS) if k == "redflag"]
    ben_idx = [i for i, k in enumerate(C.TEXT_KINDS) if k == "benign"]
    evt_idx = [i for i, k in enumerate(C.TEXT_KINDS) if k == "event"]
    notes: list[tuple[int, list[int]]] = []
    for h in range(6, stay_len + 1, 6):
        sv = s[min(stay_len - 1, h - 1)]
        k_red = int(np.clip(rng.poisson(0.25 + 1.5 * max(0.0, sv - 0.55)), 0, 5))
        k_ben = int(np.clip(rng.poisson(max(0.3, 2.2 - 0.9 * sv)), 0, 6))
        idx = list(rng.choice(red_idx, size=min(k_red, len(red_idx)), replace=False))
        idx += list(rng.choice(ben_idx, size=min(k_ben, len(ben_idx)), replace=False))
        if event_time is not None and abs(h - event_time) <= 3 and rng.random() < 0.8:
            idx.append(int(rng.choice(evt_idx)))
        if idx:
            notes.append((h, [int(i) for i in idx]))
    return notes


# --------------------------------------------------------------------------- main generator
def generate_hospital(hospital_id: str, out_dir: Path) -> dict:
    p = HOSPITAL_PARAMS[hospital_id]
    rng = np.random.default_rng(p["seed"])

    vitals_all, labs_all, masks_all, ecg_all, static_all, text_all = [], [], [], [], [], []
    y_all, patient_all, t_end_all, mews_all = [], [], [], []
    patients_meta: dict[str, dict] = {}
    notes_meta: dict[str, list] = {}

    for pid in range(p["n_patients"]):
        stay_len = int(rng.integers(*p["stay_range"]))
        event_time = None
        if rng.random() < p["event_prob"]:
            event_time = int(rng.integers(C.SEQ_LEN, stay_len - 2))
        event_type = None
        if event_time is not None:
            event_type = EVENT_TYPES[int(rng.integers(0, len(EVENT_TYPES)))]

        s = _acuity(stay_len, event_time, rng)
        vitals = _vitals_hourly(stay_len, s, p, rng)
        lab_times, lab_vals = _labs(stay_len, s, p, rng)
        notes = _notes(stay_len, s, event_time, p, rng)

        # ---- static features
        age = float(np.clip(rng.normal(p["age_mean"], p["age_std"]), 18, 96))
        female = int(rng.random() < 0.48)
        comorb = {k: int(rng.random() < v) for k, v in p["comorb"].items()}
        static = np.array(
            [(age - 60.0) / 15.0, female, comorb["chf"], comorb["ckd"], comorb["copd"],
             comorb["dm"], comorb["htn"], comorb["sepsis_hist"], comorb["cancer"],
             comorb["prior_icu"]], dtype=np.float32)

        # ---- hourly MEWS (conventional fixed-threshold baseline)
        mews_series = np.array(
            [mews_score(*vitals[i, [0, 1, 4, 6]]) for i in range(stay_len)], dtype=np.int32)
        cross = np.where(mews_series >= 3)[0]
        first_cross = int(cross[0]) if len(cross) else -1

        # ---- windows
        # windows end at or before the event (no post-event windows are emitted)
        limit = event_time if event_time is not None else stay_len
        for t_end in range(C.SEQ_LEN, limit + 1):
            if (t_end - C.SEQ_LEN) % C.WINDOW_STRIDE != 0:
                continue
            sl = slice(t_end - C.SEQ_LEN, t_end)
            v = vitals[sl]                                        # [24, 7]

            lab_block = np.zeros((C.SEQ_LEN, len(C.LAB_CHANNELS)), dtype=np.float32)
            mask_block = np.zeros_like(lab_block)
            for ci, ch in enumerate(C.LAB_CHANNELS):
                lt, lv = lab_times[ch], lab_vals[ch]
                if len(lt) == 0:
                    continue
                for h in range(C.SEQ_LEN):
                    k = int(np.searchsorted(lt, t_end - C.SEQ_LEN + h, side="right")) - 1
                    if k >= 0:
                        lab_block[h, ci] = lv[k]
                        mask_block[h, ci] = 1.0

            st = vitals[min(stay_len - 1, t_end - 1)]
            hr_now = float(np.clip(st[0] + rng.normal(0, 2.0), 35, 185))
            st_shift = float(np.clip((s[min(stay_len - 1, t_end - 1)] - 1.2) / 1.2, 0.0, 1.0))
            ecg = _ecg_strip(hr_now, st_shift, rng)

            counts = np.zeros(C.N_TEXT, dtype=np.float32)
            for h, idxs in notes:
                if t_end - C.SEQ_LEN <= h < t_end:
                    for i in idxs:
                        counts[i] += 1.0
            text = np.log1p(counts)

            y = int(event_time is not None and t_end <= event_time < t_end + C.PREDICTION_HORIZON)
            patient_all.append(pid); t_end_all.append(t_end)
            vitals_all.append(v); labs_all.append(lab_block); masks_all.append(mask_block)
            ecg_all.append(ecg); static_all.append(static); text_all.append(text)
            y_all.append(y); mews_all.append(int(mews_series[min(stay_len - 1, t_end - 1)]))

        patients_meta[str(pid)] = dict(
            stay_len=stay_len, event_time=event_time, event_type=event_type,
            first_mews_cross=first_cross, age=round(age, 1), female=female, comorb=comorb,
        )
        notes_meta[str(pid)] = [[int(h), [int(i) for i in idxs]] for h, idxs in notes]

    # ---- patient-level split (no window leakage across splits)
    pids = np.arange(p["n_patients"])
    rng.shuffle(pids)
    n = len(pids)
    n_train, n_val = int(0.70 * n), int(0.15 * n)
    split_of = {int(pid): (0 if i < n_train else 1 if i < n_train + n_val else 2)
                for i, pid in enumerate(pids)}
    split = np.array([split_of[int(p_)] for p_ in patient_all], dtype=np.int8)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "windows.npz",
        vitals=np.asarray(vitals_all, dtype=np.float32),
        labs=np.asarray(labs_all, dtype=np.float32),
        lab_mask=np.asarray(masks_all, dtype=np.float32),
        ecg=np.asarray(ecg_all, dtype=np.float32),
        static=np.asarray(static_all, dtype=np.float32),
        text=np.asarray(text_all, dtype=np.float32),
        y=np.asarray(y_all, dtype=np.int64),
        patient=np.asarray(patient_all, dtype=np.int32),
        t_end=np.asarray(t_end_all, dtype=np.int32),
        mews=np.asarray(mews_all, dtype=np.int32),
        split=split,
    )
    meta = dict(hospital_id=hospital_id, params={k: v for k, v in p.items()},
                patients=patients_meta, notes=notes_meta,
                n_windows=len(y_all), positive_rate=float(np.mean(y_all)))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return meta


def generate_all(out_dir: Path | None = None) -> dict[str, dict]:
    out_dir = out_dir or C.DATA_DIR
    metas = {}
    for hid in C.HOSPITAL_IDS:
        metas[hid] = generate_hospital(hid, out_dir / hid)
    return metas
