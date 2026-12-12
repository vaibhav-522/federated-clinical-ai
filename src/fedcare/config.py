"""Central configuration: paths, modalities, normalizers, training and privacy knobs.

Normalizers are fixed a-priori clinical constants (never computed from pooled
patient data), so building them shares no information between hospitals.
"""
from __future__ import annotations

import os
from pathlib import Path

# --------------------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
DASHBOARD_DIR = Path(__file__).resolve().parent / "dashboard"
AUDIT_LOG = ARTIFACT_DIR / "audit.log"

# --------------------------------------------------------------------------- hospitals
HOSPITAL_IDS = ["hospital_a", "hospital_b", "hospital_c"]
HOSPITAL_LABELS = {"hospital_a": "Hospital A", "hospital_b": "Hospital B", "hospital_c": "Hospital C"}

# --------------------------------------------------------------------------- windowing
SEQ_LEN = 24                 # hours of history per model input
PREDICTION_HORIZON = 6       # predict deterioration within the next 6 hours
WINDOW_STRIDE = 4            # hours between sampled windows
ECG_SAMPLE_RATE = 125        # Hz
ECG_DURATION = 10            # seconds per strip
ECG_LEN = ECG_SAMPLE_RATE * ECG_DURATION

# --------------------------------------------------------------------------- modalities
VITAL_CHANNELS = ["hr", "sbp", "dbp", "map", "rr", "spo2", "temp"]
VITAL_LABELS = {
    "hr": "Heart rate", "sbp": "Systolic BP", "dbp": "Diastolic BP", "map": "Mean BP",
    "rr": "Respiratory rate", "spo2": "SpO2", "temp": "Temperature",
}
LAB_CHANNELS = ["lactate", "creatinine", "wbc", "platelets", "bilirubin"]
LAB_LABELS = {
    "lactate": "Lactate", "creatinine": "Creatinine", "wbc": "White blood cells",
    "platelets": "Platelets", "bilirubin": "Bilirubin",
}
STATIC_FEATURES = [
    "age_z", "female", "chf", "ckd", "copd", "dm", "htn", "sepsis_hist", "cancer", "prior_icu",
]
STATIC_LABELS = {
    "age_z": "Age", "female": "Sex (female)", "chf": "Heart failure", "ckd": "Kidney disease",
    "copd": "Lung disease", "dm": "Diabetes", "htn": "Hypertension",
    "sepsis_hist": "Prior sepsis", "cancer": "Cancer", "prior_icu": "Prior ICU stay",
}

# Fixed phrase vocabulary (public, defined a-priori -> no cross-hospital text sharing).
# kind: benign | redflag | event
TEXT_VOCAB: list[tuple[str, str]] = [
    ("sleeping comfortably", "benign"),
    ("ambulating in room", "benign"),
    ("eating well", "benign"),
    ("denies pain", "benign"),
    ("in good spirits", "benign"),
    ("stable vitals overnight", "benign"),
    ("family at bedside", "benign"),
    ("no acute distress", "benign"),
    ("good urine output", "benign"),
    ("cooperative with care", "benign"),
    ("breathing unlabored at rest", "benign"),
    ("cough improving", "benign"),
    ("follows commands", "benign"),
    ("reports feeling same as yesterday", "benign"),
    ("ambulatory at baseline", "benign"),
    ("oriented to person and place", "benign"),
    ("patient appears more unwell", "redflag"),
    ("increased oxygen requirement", "redflag"),
    ("new confusion noted", "redflag"),
    ("decreased urine output", "redflag"),
    ("lactate trending up", "redflag"),
    ("family concerned about decline", "redflag"),
    ("report of feeling worse overnight", "redflag"),
    ("requires more frequent monitoring", "redflag"),
    ("subtle change in mentation", "redflag"),
    ("weakness and fatigue worsening", "redflag"),
    ("breathless when lying flat", "redflag"),
    ("skin mottled and cool", "redflag"),
    ("blood pressure lower than baseline", "redflag"),
    ("heart rate climbing", "redflag"),
    ("less responsive than previous shift", "redflag"),
    ("rapid shallow breathing observed", "redflag"),
    ("rapid response team called", "event"),
    ("intubation performed", "event"),
    ("vasopressors started", "event"),
    ("transferred to intensive care", "event"),
    ("escalation of care discussed", "event"),
    ("code team notified", "event"),
]
TEXT_PHRASES = [p for p, _ in TEXT_VOCAB]
TEXT_KINDS = [k for _, k in TEXT_VOCAB]
N_TEXT = len(TEXT_PHRASES)

# --------------------------------------------------------------------------- normalizers (a-priori)
VITAL_NORM: dict[str, tuple[float, float]] = {
    "hr": (78.0, 14.0), "sbp": (122.0, 18.0), "dbp": (72.0, 11.0), "map": (88.0, 14.0),
    "rr": (18.0, 5.0), "spo2": (96.0, 2.5), "temp": (36.8, 0.6),
}
LAB_NORM: dict[str, tuple[float, float]] = {
    "lactate": (1.6, 1.0), "creatinine": (1.1, 0.55), "wbc": (9.5, 3.5),
    "platelets": (225.0, 70.0), "bilirubin": (1.0, 0.55),
}

# --------------------------------------------------------------------------- model / training
HIDDEN = 48
ECG_EMBED = 16
STATIC_EMBED = 16
TEXT_EMBED = 16
DROPOUT = 0.30
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
FINAL_EPOCHS = 18            # epochs for standalone (local / centralized) training
FL_LOCAL_EPOCHS = 3          # local epochs per federated round
FL_ROUNDS = 10
TARGET_SPECIFICITY = 0.96    # alert threshold chosen to hold ~97% per-window specificity
MC_PASSES = 15               # MC-dropout passes for uncertainty

# --------------------------------------------------------------------------- privacy / security
DP_SIGMA = 0.0               # noise multiplier; >0 enables client-side DP-FedAvg noise
DP_CLIP = 1.0                # L2 clip bound for client model deltas
DP_DELTA = 1e-5

# The values below are PUBLIC DEMO PLACEHOLDERS committed on purpose so the
# hackathon demo runs out of the box. They are not secrets. Override both in
# any shared or production deployment:
#   FEDCARE_HMAC_SECRET=<random 32+ bytes>
#   FEDCARE_API_KEYS=fk-prod-1:clinician,fk-prod-2:admin
HMAC_SECRET = os.environ.get("FEDCARE_HMAC_SECRET", "fedcare-demo-hmac-secret")

_API_KEY_ROLES = ("clinician", "researcher", "admin")
_DEMO_API_KEYS: dict[str, str] = {
    "fk-clinician-000": "clinician",
    "fk-researcher-000": "researcher",
    "fk-admin-000": "admin",
}


def _load_api_keys() -> dict[str, str]:
    """Read `FEDCARE_API_KEYS` as `key:role,key:role`; fall back to demo keys."""
    raw = os.environ.get("FEDCARE_API_KEYS", "").strip()
    if not raw:
        return dict(_DEMO_API_KEYS)
    keys: dict[str, str] = {}
    for pair in raw.split(","):
        pair = pair.strip()
        if not pair or ":" not in pair:
            continue
        key, role = (part.strip() for part in pair.split(":", 1))
        if key and role.lower() in _API_KEY_ROLES:
            keys[key] = role.lower()
    return keys or dict(_DEMO_API_KEYS)


API_KEYS: dict[str, str] = _load_api_keys()

# Public demo mode. When on, GET /api/keys serves EVERY configured key, so an
# unauthenticated visitor can use the whole dashboard (Comparison, Privacy,
# Audit) from a shared link without pasting anything. Default is off, which is
# the least-privilege behaviour — and the reason that endpoint used to be a
# vulnerability. Never enable this on a deployment holding anything that
# matters: anyone with the URL can act as any role.
OPEN_DEMO: bool = os.environ.get("FEDCARE_OPEN_DEMO", "").strip().lower() in {
    "1", "true", "yes", "on",
}

FL_SERVER_PORT = 8093

DISCLAIMER = (
    "Synthetic de-identified data. Predictions are research and clinical "
    "decision-support outputs, not autonomous diagnoses or treatment decisions."
)
