"""Federated learning across the three simulated hospitals using Flower (FedAvg).

Flow (matches the proposed architecture):
  1. each hospital keeps its own windows.npz on disk (never transferred);
  2. every hospital trains its local copy of the multimodal model;
  3. only model weights are sent to the central aggregation server;
  4. every update is HMAC-signed under that hospital's own derived key, bound
     to (round, sender, sample count) — the strategy verifies against its own
     view of the round before aggregating, so replay and re-attribution fail;
  5. optional client-side DP: clip + Gaussian noise drawn from a fresh CSPRNG
     each round, so the noise is unpredictable and never repeats;
  6. the server Federated-Averages verified updates and redistributes them.

Runs as one process with a real gRPC server thread + one client thread per
hospital, so the demo exercises the genuine Flower communication path.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import flwr as fl
import numpy as np

from . import config as C, security
from .dataset import HospitalData, load_all_hospitals, make_loader
from .model import get_weights, set_weights, weights_nbytes
from .train import evaluate_model, make_model, train_model

try:  # Flower >= 0.19 / 1.x
    from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
except ImportError:  # pragma: no cover
    from flwr.common.conversion import parameters_to_ndarrays  # type: ignore
    from flwr.common.parameter import ndarrays_to_parameters  # type: ignore


# --------------------------------------------------------------------------- client
class HospitalClient(fl.client.NumPyClient):
    """One simulated hospital: data never leaves this object."""

    def __init__(self, hospital_id: str, data: HospitalData, dp_sigma: float, clip: float,
                 secret: str, local_epochs: int, seed: int = 0) -> None:
        self.hospital_id = hospital_id
        self.dp_sigma = dp_sigma
        self.clip = clip
        self.secret = secret
        self.local_epochs = local_epochs
        self.model = make_model(seed=seed)
        self.train_loader = make_loader(data.subset(0), shuffle=True, seed=seed + 1)
        self.val_loader = make_loader(data.subset(1), shuffle=False)
        self.test_loader = make_loader(data.subset(2), shuffle=False)
        self.n_train = len(data.subset(0))

    # ---- Flower API
    def get_parameters(self, config: dict) -> list[np.ndarray]:
        return get_weights(self.model)

    def fit(self, parameters: list[np.ndarray], config: dict) -> tuple:
        set_weights(self.model, [np.asarray(p, dtype=np.float32) for p in parameters])
        history = train_model(self.model, self.train_loader, self.val_loader,
                              epochs=self.local_epochs, log_every=0)
        new_weights = get_weights(self.model)
        delta = [n - np.asarray(o, dtype=np.float32) for n, o in zip(new_weights, parameters)]
        pre_norm = float(np.sqrt(sum(float(np.linalg.norm(d)) ** 2 for d in delta)))
        server_round = int(config.get("server_round", 0))
        if self.dp_sigma > 0:
            # Fresh CSPRNG every round. The previous implementation seeded from
            # hospital_id — which is published in the update metrics — so the
            # same noise array was re-added each round and anyone holding the
            # id could regenerate and subtract it exactly, leaving no privacy.
            delta, _ = security.privatize_delta(delta, self.dp_sigma, self.clip,
                                                rng=security.secure_rng())
        sent = [np.asarray(o, dtype=np.float32) + d for o, d in zip(parameters, delta)]
        sent = [s.astype(np.float32) for s in sent]
        # Sign exactly what is transmitted, bound to round + sender + count so
        # the server can reject replayed or re-attributed updates.
        sig = security.sign_update(sent, self.secret, round_idx=server_round,
                                   sender=self.hospital_id,
                                   num_examples=self.n_train)
        metrics = {
            "hmac": sig,
            "bytes": weights_nbytes(sent),
            "train_loss": float(history[-1]["train_loss"]),
            "update_norm": float(pre_norm),
            "hospital": self.hospital_id,
            "server_round": server_round,
        }
        return sent, self.n_train, metrics

    def evaluate(self, parameters: list[np.ndarray], config: dict) -> tuple:
        set_weights(self.model, [np.asarray(p, dtype=np.float32) for p in parameters])
        metrics = evaluate_model(self.model, self.test_loader)
        metrics["hospital"] = self.hospital_id
        return float(metrics.get("brier", 1.0)), int(metrics["n"]), metrics


# --------------------------------------------------------------------------- strategy
def _weighted_avg(results, skip: set[str] | None = None) -> dict:
    """Weighted average for Flower metrics callbacks: results = [(num_examples, metrics), ...]."""
    skip = skip or set()
    out: dict[str, float] = {}
    if not results:
        return out
    total = sum(n for n, _ in results) or 1
    keys = set()
    for _, m in results:
        keys.update(m.keys())
    for k in sorted(keys):
        if k in skip or k == "hospital":
            continue
        vals = [(m[k], n) for n, m in results if isinstance(m.get(k), (int, float))]
        if vals:
            out[k] = float(sum(v * n for v, n in vals) / total)
    return out


class SecureFedAvg(fl.server.strategy.FedAvg):
    """FedAvg + HMAC verification of every client update + comm accounting.

    `master_secret` is held only by the server; each hospital is issued its own
    derived key (`security.hospital_secret`), so one hospital cannot forge an
    update that verifies as another's.
    """

    def __init__(self, master_secret: str, out_dir: Path, **kwargs) -> None:
        super().__init__(**kwargs)
        self.master_secret = master_secret
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.round_idx = 0
        self.bytes_per_round: list[int] = []
        self.verifications: list[dict] = []
        self.last_parameters: list[np.ndarray] | None = None
        self.round_records: list[dict] = []

    def aggregate_fit(self, server_round: int, results, failures):
        verified = []
        for proxy, res in results:
            arrays = parameters_to_ndarrays(res.parameters)
            sender = str(res.metrics.get("hospital", ""))
            # Verify against the SERVER's view of round/sender/count, never the
            # client's claims: a payload captured in round 3 fails in round 5,
            # and an update captured from A fails when resubmitted as B's.
            ok = security.verify_update(
                arrays, res.metrics.get("hmac"),
                security.hospital_secret(sender, self.master_secret),
                round_idx=server_round, sender=sender,
                num_examples=int(res.num_examples))
            rec = {"round": server_round,
                   "hospital": sender or "?", "verified": bool(ok),
                   "bytes": int(res.metrics.get("bytes", 0)),
                   "update_norm": float(res.metrics.get("update_norm", 0.0))}
            self.verifications.append(rec)
            if ok:
                verified.append((proxy, res))
            else:
                security.audit("federated_update_rejected", rec)
        if not verified:
            return None, {}
        self.round_idx = server_round
        self.bytes_per_round.append(sum(int(r.metrics.get("bytes", 0)) for _, r in verified))
        agg_params, agg_metrics = super().aggregate_fit(server_round, verified, failures)
        if agg_params is not None:
            self.last_parameters = parameters_to_ndarrays(agg_params)
            record = {"round": server_round, "bytes": self.bytes_per_round[-1],
                      "n_clients": len(verified),
                      "metrics": {k: v for k, v in (agg_metrics or {}).items()}}
            self.round_records.append(record)
            np.savez(self.out_dir / f"fl_round_{server_round}.npz",
                     **{f"p{i}": p for i, p in enumerate(self.last_parameters)})
        return agg_params, agg_metrics

    def aggregate_evaluate(self, server_round: int, results, failures):
        if not results:
            return None, {}
        return super().aggregate_evaluate(server_round, results, failures)


# --------------------------------------------------------------------------- orchestration
def run_federated(rounds: int = C.FL_ROUNDS, local_epochs: int = C.FL_LOCAL_EPOCHS,
                  dp_sigma: float = C.DP_SIGMA, clip: float = C.DP_CLIP,
                  port: int = C.FL_SERVER_PORT, data_dir: Path | None = None,
                  out_dir: Path | None = None) -> dict:
    data_dir = data_dir or C.DATA_DIR
    out_dir = out_dir or C.ARTIFACT_DIR
    hospitals = load_all_hospitals(data_dir)

    # find a free port (a previous crashed run may still hold the default one)
    import socket
    for candidate in range(port, port + 50):
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", candidate))
                port = candidate
                break
            except OSError:
                continue
    else:
        raise RuntimeError(f"no free port in {port}..{port + 50}")

    fit_agg = lambda fit_metrics: _weighted_avg(          # [(n_examples, metrics), ...]
        fit_metrics, skip={"bytes", "update_norm", "hmac", "server_round"})
    eval_agg = lambda eval_metrics: _weighted_avg(eval_metrics)

    strategy = SecureFedAvg(
        master_secret=C.HMAC_SECRET, out_dir=out_dir,
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=len(hospitals), min_evaluate_clients=len(hospitals),
        min_available_clients=len(hospitals),
        fit_metrics_aggregation_fn=fit_agg, evaluate_metrics_aggregation_fn=eval_agg,
        # Tell each client which round it is signing for — this is what the
        # server later uses to reject a replayed update from an earlier round.
        on_fit_config_fn=lambda server_round: {"server_round": int(server_round)},
        initial_parameters=ndarrays_to_parameters(get_weights(make_model(seed=7))),
    )

    server_cfg = fl.server.ServerConfig(num_rounds=rounds)
    errors: list[str] = []

    def _run_client(hospital_id: str, data: HospitalData, i: int) -> None:
        """Wait for the server socket, then train this hospital's client."""
        import socket
        for _ in range(600):                       # up to 60 s for the server to bind
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=1):
                    break
            except OSError:
                time.sleep(0.1)
        try:
            # Each hospital receives ONLY its own derived key.
            client = HospitalClient(hospital_id, data, dp_sigma, clip,
                                    security.hospital_secret(hospital_id),
                                    local_epochs, seed=100 + i)
            fl.client.start_numpy_client(server_address=f"127.0.0.1:{port}", client=client)
        except Exception as exc:                   # pragma: no cover
            errors.append(f"{hospital_id}: {exc!r}")

    # start the three hospital client threads first; they block until the socket opens
    clients: list[threading.Thread] = []
    for i, (hid, data) in enumerate(hospitals.items()):
        t = threading.Thread(target=_run_client, args=(hid, data, i), daemon=True)
        t.start()
        clients.append(t)

    # The Flower server MUST run in the main thread: it registers signal handlers,
    # which Python only allows there. It blocks until all rounds complete.
    import logging
    logging.getLogger("flwr").setLevel(logging.ERROR)   # silence legacy-API deprecation noise
    history = fl.server.start_server(
        server_address=f"127.0.0.1:{port}", config=server_cfg, strategy=strategy)

    for t in clients:
        t.join(timeout=30)
    if errors:
        raise RuntimeError("federated client failure: " + "; ".join(errors))

    # ------------------------------------------------------------------ persist artifacts
    fl_history = {"rounds": rounds, "dp_sigma": dp_sigma, "dp_clip": clip,
                  "local_epochs": local_epochs,
                  "bytes_per_round": strategy.bytes_per_round,
                  "total_bytes": int(sum(strategy.bytes_per_round)),
                  "verifications": strategy.verifications,
                  "per_round": strategy.round_records,
                  "epsilon": security.zcdp_epsilon(dp_sigma, rounds),
                  "flower_history": {}}
    if history is not None:
        fit_hist = getattr(history, "metrics_distributed_fit", {}) or {}
        ev_hist = getattr(history, "metrics_distributed", {}) or {}
        fl_history["flower_history"] = {
            "loss": [[int(r), float(v)] for r, v in fit_hist.get("train_loss", [])],
            "auroc": [[int(r), float(v)] for r, v in ev_hist.get("auroc", [])],
            "auprc": [[int(r), float(v)] for r, v in ev_hist.get("auprc", [])],
        }
    if strategy.last_parameters is not None:
        import torch
        torch.save({"weights": strategy.last_parameters,
                    "extra": {"regime": "federated", "rounds": rounds, "dp_sigma": dp_sigma}},
                   out_dir / "global_model.pt")
    (out_dir / "fl_history.json").write_text(json.dumps(fl_history, indent=1), encoding="utf-8")
    security.audit("federated_run_complete",
                   {"rounds": rounds, "total_bytes": fl_history["total_bytes"],
                    "epsilon": fl_history["epsilon"],
                    "verified": sum(1 for v in strategy.verifications if v["verified"]),
                    "rejected": sum(1 for v in strategy.verifications if not v["verified"])})
    return fl_history
