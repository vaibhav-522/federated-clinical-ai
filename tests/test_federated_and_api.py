"""Tests for the parts of the system that were previously untested:

  * the differential-privacy noise source (regression: it used to be seeded
    from the hospital id, which is published in the update metrics, so the same
    noise was re-added every round and could be subtracted by any observer);
  * HMAC context binding (round / sender / sample count) and replay rejection;
  * per-hospital MAC keys;
  * SecureFedAvg's accept/reject path;
  * API role guards, and the fact that /api/keys no longer hands out admin keys.

Run with:  pytest -q
"""
from __future__ import annotations

import numpy as np
import pytest

from fedcare import config as C, security

# --------------------------------------------------------------------------- DP noise source
def test_dp_noise_is_fresh_every_round():
    """Regression for the critical bug: DP noise must never repeat.

    The original implementation did
        seed = sum(ord(c) for c in self.hospital_id) % (2**31)
        rng  = np.random.default_rng(seed)
    which is re-created identically on every round. Because `hospital` is
    published in the update metrics, an observer could rebuild the exact noise
    array and subtract it, leaving the "noised" update indistinguishable from
    the un-noised one — i.e. no privacy at all.
    """
    delta = [np.full((8, 8), 0.5, dtype=np.float32)]
    clipped = security.clip_delta(delta, 1.0)[0][0]

    def noise_from_one_round() -> np.ndarray:
        # exactly what HospitalClient.fit() does per round
        noisy, _ = security.privatize_delta(delta, sigma=1.0, clip=1.0,
                                            rng=security.secure_rng())
        return noisy[0] - clipped

    n1, n2, n3 = (noise_from_one_round() for _ in range(3))

    # 1. independent across rounds — never the same array twice
    assert not np.allclose(n1, n2)
    assert not np.allclose(n2, n3)
    assert not np.allclose(n1, n3)

    # 2. not reproducible from the hospital id (the old, public seed)
    legacy_seed = sum(ord(c) for c in "hospital_b") % (2**31)
    legacy_noise = np.random.default_rng(legacy_seed).normal(0.0, 1.0, size=n1.shape)
    assert not np.allclose(n1, legacy_noise)

    # 3. not reproducible from the OS default generator either
    assert not np.allclose(n1, np.random.default_rng().normal(0.0, 1.0, size=n1.shape))


def test_secure_rng_returns_independent_streams():
    a = security.secure_rng().normal(size=32)
    b = security.secure_rng().normal(size=32)
    assert not np.allclose(a, b)


def test_privatize_delta_defaults_to_fresh_noise():
    """The no-argument path must also be unpredictable, not just the explicit one."""
    delta = [np.zeros((4, 4), dtype=np.float32)]
    first, _ = security.privatize_delta(delta, sigma=1.0, clip=1.0)
    second, _ = security.privatize_delta(delta, sigma=1.0, clip=1.0)
    assert not np.allclose(first[0], second[0])
    assert not np.allclose(first[0], 0.0)          # noise actually landed
    # sigma=0 still means "no noise at all", not "noise that happens to be 0"
    quiet, _ = security.privatize_delta(delta, sigma=0.0, clip=1.0)
    assert np.allclose(quiet[0], 0.0)


# --------------------------------------------------------------------------- MAC context binding
def test_signature_binds_round_sender_and_count():
    rng = np.random.default_rng(0)
    w = [rng.normal(0, 0.05, (16, 8)).astype(np.float32)]
    key = security.hospital_secret("hospital_a")
    good = security.sign_update(w, key, round_idx=3, sender="hospital_a",
                                num_examples=512)

    # the honest case verifies
    assert security.verify_update(w, good, key, round_idx=3,
                                  sender="hospital_a", num_examples=512)

    # replay: same payload, later round
    assert not security.verify_update(w, good, key, round_idx=4,
                                      sender="hospital_a", num_examples=512)
    # replay: same payload, earlier round
    assert not security.verify_update(w, good, key, round_idx=2,
                                      sender="hospital_a", num_examples=512)
    # re-attribution: A's payload submitted as B's (B's key + B's context)
    assert not security.verify_update(w, good, security.hospital_secret("hospital_b"),
                                      round_idx=3, sender="hospital_b",
                                      num_examples=512)
    # false reporting: inflated sample count changes the FedAvg weight
    assert not security.verify_update(w, good, key, round_idx=3,
                                      sender="hospital_a", num_examples=5120)
    # ordinary tampering still caught
    assert not security.verify_update(security.tamper(w, rng), good, key,
                                      round_idx=3, sender="hospital_a",
                                      num_examples=512)
    # missing signature
    assert not security.verify_update(w, None, key, round_idx=3,
                                      sender="hospital_a", num_examples=512)


def test_signed_context_is_canonical():
    """Ordering/whitespace must not change the MAC, or verification becomes flaky."""
    assert security.signed_context(3, "a", 10) == security.signed_context(3, "a", 10)
    assert security.signed_context(3, "a", 10) != security.signed_context(3, "a", 11)
    assert security.signed_context(3, "a", 10) != security.signed_context(4, "a", 10)
    assert security.signed_context(3, "a", 10) != security.signed_context(3, "b", 10)


def test_hospital_secrets_are_distinct_and_server_reproducible():
    keys = [security.hospital_secret(h) for h in C.HOSPITAL_IDS]
    assert len(set(keys)) == len(C.HOSPITAL_IDS), "hospitals must not share a MAC key"
    # never the master itself
    assert all(k != C.HMAC_SECRET for k in keys)
    # the server must be able to re-derive the same key to verify
    assert security.hospital_secret("hospital_a") == security.hospital_secret("hospital_a")
    # and a different master yields a different key
    assert security.hospital_secret("hospital_a", "other") != security.hospital_secret("hospital_a")


# --------------------------------------------------------------------------- SecureFedAvg
def _fit_res(weights, *, sender: str, num_examples: int, round_idx: int,
             master: str, tamper_payload: bool = False):
    """Build a FitRes the way a hospital client would.

    The signature always covers the *clean* payload; `tamper_payload` then
    modifies what is actually transmitted, which is what an on-path attacker
    would do.
    """
    clean = [w.copy() for w in weights]
    sig = security.sign_update(clean, security.hospital_secret(sender, master),
                               round_idx=round_idx, sender=sender,
                               num_examples=num_examples)
    payload = [w.copy() for w in clean]
    if tamper_payload:
        payload = security.tamper(payload, np.random.default_rng(0))
    from flwr.common import Code, FitRes, Status, ndarrays_to_parameters
    return FitRes(status=Status(code=Code.OK, message=""),
                  parameters=ndarrays_to_parameters(payload),
                  num_examples=num_examples,
                  metrics={"hmac": sig, "hospital": sender, "bytes": 128,
                           "update_norm": 1.0, "train_loss": 0.1,
                           "server_round": round_idx})


def _strategy(tmp_path, master: str):
    from fedcare.federated import SecureFedAvg
    return SecureFedAvg(master_secret=master, out_dir=tmp_path,
                        fraction_fit=1.0, fraction_evaluate=1.0,
                        min_fit_clients=1, min_evaluate_clients=1,
                        min_available_clients=1)


@pytest.fixture()
def audit_log(tmp_path, monkeypatch):
    """Keep strategy/API audit writes out of the repo's artifacts/audit.log."""
    monkeypatch.setattr(C, "AUDIT_LOG", tmp_path / "audit.log")
    return tmp_path / "audit.log"


def _weights(seed=0):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, 0.05, (8, 8)).astype(np.float32),
            rng.normal(0, 0.05, (8,)).astype(np.float32)]


def test_secure_fedavg_accepts_a_valid_update(tmp_path, audit_log):
    master = "unit-test-master"
    w = _weights()
    strat = _strategy(tmp_path, master)
    res = _fit_res(w, sender="hospital_a", num_examples=100, round_idx=3, master=master)

    agg, _ = strat.aggregate_fit(3, [(None, res)], [])
    assert agg is not None, "an honestly signed update must be aggregated"
    assert strat.verifications[-1]["verified"] is True
    assert strat.verifications[-1]["round"] == 3
    assert (tmp_path / "fl_round_3.npz").exists()


def test_secure_fedavg_rejects_replay_from_an_earlier_round(tmp_path, audit_log):
    master = "unit-test-master"
    w = _weights()
    # signed honestly for round 3 ...
    res = _fit_res(w, sender="hospital_a", num_examples=100, round_idx=3, master=master)

    # ... then replayed into round 4 by an observer who captured it
    strat = _strategy(tmp_path, master)
    agg, _ = strat.aggregate_fit(4, [(None, res)], [])
    assert agg is None, "a round-3 signature must not validate in round 4"
    assert strat.verifications[-1]["verified"] is False
    assert not (tmp_path / "fl_round_4.npz").exists()


def test_secure_fedavg_rejects_re_attribution_to_another_hospital(tmp_path, audit_log):
    master = "unit-test-master"
    w = _weights()
    # hospital_a signs, but the metrics claim the update came from hospital_b
    res = _fit_res(w, sender="hospital_a", num_examples=100, round_idx=3, master=master)
    res.metrics["hospital"] = "hospital_b"

    strat = _strategy(tmp_path, master)
    agg, _ = strat.aggregate_fit(3, [(None, res)], [])
    assert agg is None, "A's update must not verify as B's"
    assert strat.verifications[-1]["verified"] is False


def test_secure_fedavg_rejects_tampered_and_unidentified_updates(tmp_path, audit_log):
    master = "unit-test-master"
    w = _weights()

    tampered = _fit_res(w, sender="hospital_a", num_examples=100, round_idx=3,
                        master=master, tamper_payload=True)
    strat = _strategy(tmp_path, master)
    agg, _ = strat.aggregate_fit(3, [(None, tampered)], [])
    assert agg is None and strat.verifications[-1]["verified"] is False

    # a payload signed without a sender cannot be attributed to anyone
    anon = _fit_res(w, sender="hospital_a", num_examples=100, round_idx=3, master=master)
    anon.metrics["hospital"] = ""
    strat2 = _strategy(tmp_path, master)
    agg2, _ = strat2.aggregate_fit(3, [(None, anon)], [])
    assert agg2 is None and strat2.verifications[-1]["verified"] is False


def test_secure_fedavg_mixes_valid_and_invalid_without_letting_bad_in(tmp_path, audit_log):
    """One poisoned update must not take down the round — nor slip through it."""
    master = "unit-test-master"
    good = _fit_res(_weights(1), sender="hospital_a", num_examples=100,
                    round_idx=3, master=master)
    bad = _fit_res(_weights(2), sender="hospital_b", num_examples=100,
                   round_idx=3, master=master, tamper_payload=True)

    strat = _strategy(tmp_path, master)
    agg, _ = strat.aggregate_fit(3, [(None, good), (None, bad)], [])
    assert agg is not None
    assert [v["verified"] for v in strat.verifications] == [True, False]

    # and the aggregated result is hospital_a's, not a blend with the poisoned one
    from flwr.common import parameters_to_ndarrays
    got = parameters_to_ndarrays(agg)
    want = [w.copy() for w in _weights(1)]
    for g, x in zip(got, want):
        assert np.allclose(g, x, atol=1e-6)


# --------------------------------------------------------------------------- API
@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from fedcare.api import app
    monkeypatch.setattr(C, "AUDIT_LOG", tmp_path / "audit.log")
    with TestClient(app) as c:
        yield c


def test_api_keys_endpoint_never_leaks_admin_or_researcher(client):
    r = client.get("/api/keys")
    assert r.status_code == 200
    served = r.json()["keys"]
    assert served, "the dashboard needs at least one bootstrap key"
    assert all(k["role"] == "clinician" for k in served)
    # the admin and researcher credentials must not appear anywhere in the body
    assert "fk-admin-000" not in r.text
    assert "fk-researcher-000" not in r.text
    admin_keys = [k for k, role in C.API_KEYS.items() if role != "clinician"]
    for k in admin_keys:
        assert k not in r.text


def test_api_keys_open_demo_mode_serves_every_role(client, monkeypatch):
    """`FEDCARE_OPEN_DEMO` is the only way this endpoint serves a non-clinician key.

    It exists so a shared judge link can open the whole dashboard with no key
    prompt, but it hands admin credentials to anyone who asks — so it must be
    an explicit opt-in, it must announce itself in the response, and turning it
    back off must restore least-privilege (which the test above checks in the
    default state).
    """
    monkeypatch.setattr(C, "OPEN_DEMO", True)
    r = client.get("/api/keys")
    served = {k["key"]: k["role"] for k in r.json()["keys"]}
    assert set(served) == set(C.API_KEYS), "open mode must serve every configured key"
    assert set(served.values()) == {"clinician", "researcher", "admin"}
    assert "OPEN DEMO MODE" in r.json()["note"], "the response must say what it is doing"

    # a served key must actually authenticate without loading any model state
    admin = {"X-API-Key": "fk-admin-000"}
    assert client.get("/api/whoami", headers=admin).status_code == 200
    assert client.get("/api/audit", headers=admin).status_code == 200

    # switching it back off must not leave the endpoint open
    monkeypatch.setattr(C, "OPEN_DEMO", False)
    r = client.get("/api/keys")
    assert all(k["role"] == "clinician" for k in r.json()["keys"])
    assert "fk-admin-000" not in r.text


def test_api_role_guards_reject_missing_and_wrong_keys(client):
    # no key at all
    assert client.get("/api/overview").status_code == 401
    assert client.get("/api/comparison").status_code == 401
    assert client.get("/api/audit").status_code == 401
    # clinician key is not enough for researcher or admin routes
    h = {"X-API-Key": "fk-clinician-000"}
    assert client.get("/api/comparison", headers=h).status_code == 401
    assert client.get("/api/audit", headers=h).status_code == 401
    # nonsense key
    assert client.get("/api/overview", headers={"X-API-Key": "nope"}).status_code == 401


def test_api_grants_the_role_each_route_claims_to_require(client):
    assert client.get("/api/overview", headers={"X-API-Key": "fk-clinician-000"}).status_code == 200
    assert client.get("/api/comparison", headers={"X-API-Key": "fk-researcher-000"}).status_code == 200
    assert client.get("/api/audit", headers={"X-API-Key": "fk-admin-000"}).status_code == 200


def test_whoami_only_describes_the_key_you_already_hold(client):
    r = client.get("/api/whoami", headers={"X-API-Key": "fk-clinician-000"})
    assert r.status_code == 200 and r.json()["role"] == "clinician"
    assert client.get("/api/whoami", headers={"X-API-Key": "fk-admin-000"}).json()["role"] == "admin"
    # unknown key learns nothing
    assert client.get("/api/whoami", headers={"X-API-Key": "made-up"}).status_code == 401
    assert client.get("/api/whoami").status_code == 401
    # and the endpoint never enumerates other keys
    assert "fk-admin-000" not in client.get(
        "/api/whoami", headers={"X-API-Key": "fk-clinician-000"}).text


def test_health_is_unauthenticated(client):
    assert client.get("/health").status_code == 200
    assert client.get("/health").json()["status"] == "ok"
