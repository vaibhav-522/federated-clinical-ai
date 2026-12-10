"""Smoke tests: data generation, model shapes, explanations, privacy primitives.

Run with:  pytest -q
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from fedcare import config as C, security
from fedcare.explain import explain_window
from fedcare.model import MultimodalRiskModel, get_weights, predict_risk, set_weights
from fedcare.synthetic import HOSPITAL_PARAMS, generate_hospital


# --------------------------------------------------------------------------- privacy
def test_hmac_sign_verify_and_tamper():
    rng = np.random.default_rng(0)
    w = [rng.normal(0, 0.05, (32, 16)).astype(np.float32), rng.normal(0, 0.05, (16,)).astype(np.float32)]
    sig = security.sign_update(w)
    assert security.verify_update(w, sig)
    assert not security.verify_update(security.tamper(w, rng), sig)
    assert not security.verify_update(w, None)


def test_dp_noise_changes_update_and_epsilon_accounting():
    rng = np.random.default_rng(1)
    delta = [rng.normal(0, 1.0, (64, 64)).astype(np.float32)]
    noisy, pre_norm = security.privatize_delta(delta, sigma=2.0, clip=1.0, rng=rng)
    assert pre_norm > 1.0                       # was clipped down to 1.0
    assert not np.allclose(noisy[0], security.clip_delta(delta, 1.0)[0][0])
    assert security.zcdp_epsilon(0.0, 10) == 0.0
    assert security.zcdp_epsilon(2.0, 10) > 0


# --------------------------------------------------------------------------- data
@pytest.fixture(scope="module")
def tiny_hospital(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("data")
    orig = HOSPITAL_PARAMS["hospital_a"]
    HOSPITAL_PARAMS["hospital_a"] = {**orig, "n_patients": 10, "stay_range": (34, 60),
                                     "event_prob": 0.6}
    try:
        generate_hospital("hospital_a", tmp / "hospital_a")
    finally:
        HOSPITAL_PARAMS["hospital_a"] = orig
    return tmp / "hospital_a"


def test_synthetic_shapes_and_labels(tiny_hospital):
    from fedcare.dataset import HospitalData
    d = HospitalData(tiny_hospital)
    assert d.vitals.shape[1:] == (C.SEQ_LEN, len(C.VITAL_CHANNELS))
    assert d.labs.shape[1:] == (C.SEQ_LEN, len(C.LAB_CHANNELS))
    assert d.lab_mask.shape == d.labs.shape
    assert d.ecg.shape[1] == C.ECG_LEN
    assert d.static.shape[1] == len(C.STATIC_FEATURES)
    assert d.text.shape[1] == C.N_TEXT
    assert set(np.unique(d.split).tolist()) <= {0, 1, 2}
    assert d.y.sum() > 0, "fixture should contain positive windows"
    # windows never appear after the deterioration event
    for j in range(d.n):
        ev = d.meta["patients"][str(int(d.patient[j]))]["event_time"]
        if ev is not None:
            assert d.t_end[j] <= ev
    # splits are patient-level
    for pid in np.unique(d.patient):
        assert len(np.unique(d.split[d.patient == pid])) == 1


# --------------------------------------------------------------------------- model
def _batch(n=4, seed=0):
    rng = np.random.default_rng(seed)
    return {
        "vitals": torch.randn(n, C.SEQ_LEN, len(C.VITAL_CHANNELS)),
        "labs": torch.randn(n, C.SEQ_LEN, len(C.LAB_CHANNELS)),
        "lab_mask": torch.from_numpy(
            (rng.random((n, C.SEQ_LEN, len(C.LAB_CHANNELS))) > 0.5).astype(np.float32)),
        "ecg": torch.randn(n, C.ECG_LEN) * 0.1,
        "static": torch.randn(n, len(C.STATIC_FEATURES)),
        "text": torch.rand(n, C.N_TEXT),
        "y": torch.zeros(n),
        "idx": torch.arange(n),
    }


def test_model_forward_and_roundtrip():
    model = MultimodalRiskModel().eval()
    batch = _batch()
    out = model(batch)
    assert out.shape == (4,)
    w = get_weights(model)
    clone = MultimodalRiskModel().eval()
    set_weights(clone, w)
    with torch.no_grad():
        assert torch.allclose(model(batch), clone(batch), atol=1e-5)


def test_mc_dropout_uncertainty_changes():
    model = MultimodalRiskModel()
    r, u = predict_risk(model, _batch(1), mc_passes=12)
    assert 0.0 <= r <= 1.0 and u >= 0.0


# --------------------------------------------------------------------------- explanations
def test_explain_window_contract(tiny_hospital):
    from fedcare.dataset import HospitalData, WindowDataset
    d = HospitalData(tiny_hospital)
    model = MultimodalRiskModel()
    ds = WindowDataset(d, np.arange(min(5, d.n)))
    out = explain_window(model, ds[0], threshold=0.4, n_mc=4, top_k=5)
    assert set(out) >= {"risk", "uncertainty", "threshold", "alert", "features",
                        "text", "temporal", "heat", "rationale"}
    assert len(out["temporal"]["deltas"]) == 4
    assert len(out["heat"]["values"]) <= 3
    for row in out["heat"]["values"]:
        assert len(row) == C.SEQ_LEN
    assert isinstance(out["rationale"], str) and len(out["rationale"]) > 10
    for f in out["all_features"]:
        assert isinstance(f["delta"], float)
