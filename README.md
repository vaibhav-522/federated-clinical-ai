# FedCare — Privacy-Preserving Multimodal Early Warning Across Hospitals

A working hackathon prototype of a **federated, multimodal clinical AI system** that
learns from three simulated hospitals, fuses ECG strips + vitals + labs + medical
history + clinical text, predicts deterioration **hours before conventional
MEWS thresholds cross**, explains every alert, and keeps raw patient data inside
each hospital.

> **Disclaimer:** all data is **synthetic and de-identified**. Predictions are
> research / clinical decision-support outputs — never autonomous diagnosis or
> treatment decisions.

## The five challenges, and how this prototype solves them

| # | Challenge | Implementation |
|---|-----------|----------------|
| 1 | **Multimodal fusion** | `model.py` — LSTM over vitals+lab time series (with missingness masks), 1-D CNN over 10 s ECG strips, MLP over static history, linear head over a fixed clinical-phrase vocabulary, concatenated into one risk head |
| 2 | **Federated learning** | `federated.py` — Flower (FedAvg), 3 real gRPC client threads, one per hospital; only signed model weights are transmitted |
| 3 | **Early deterioration prediction** | `synthetic.py` — latent acuity trajectory generates trends *before* events; model is time-series based, compared against fixed-threshold MEWS in `evaluate.py` |
| 4 | **Explainable AI** | `explain.py` — grouped occlusion (which feature), 6 h temporal chunks + hourly heatmap (when), MC-dropout uncertainty (how sure), generated rationale sentence |
| 5 | **Privacy & security** | `security.py` — HMAC-SHA256-signed updates verified server-side before aggregation, optional client-side differential privacy with (ε, δ) accounting, role-based API keys, full audit log |

## Architecture

```
 Hospital A        Hospital B        Hospital C
 (data/A/…)        (data/B/…)        (data/C/)      ← raw data NEVER leaves
   │ local train      │ local train      │ local train
   ▼                  ▼                  ▼
 signed model delta + HMAC  (Flower / gRPC, localhost)
   └──────────────►  FedAvg aggregation server  ◄──────────────┘
                     (verifies signature → clips → optional DP noise → averages)
   ◄──────────────  updated global parameters  ──────────────┘
                         │
        ┌────────────────┴─────────────────┐
        ▼                                  ▼
  predictive engine                 FastAPI + dashboard
  (risk + uncertainty +              (doctor view, explanations,
   occlusion explanations)            comparison, audit log)
```

## Quickstart

Requires Python ≥ 3.10 (created here with `uv`, but pip works too).

```powershell
# 1. environment (uv path)
cd C:\Users\LOQ\federated-clinical-ai
uv venv --python 3.12 .venv
uv pip install -p .venv\Scripts\python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -p .venv\Scripts\python.exe flwr fastapi "uvicorn[standard]" numpy pandas scikit-learn shap pytest
uv pip install -p .venv\Scripts\python.exe -e .

# 2. one-command demo (data → local models → federated → comparison → dashboard)
.venv\Scripts\python.exe scripts\run_demo.py
#    open http://127.0.0.1:8000/   keys: fk-clinician-000 / fk-researcher-000 / fk-admin-000
```

Pipeline stages can also be run individually (each skips if its artifact exists):

```powershell
python scripts\generate_data.py     # 3 synthetic hospital datasets
python scripts\train_local.py       # local-only models (the non-federated baseline)
python scripts\run_federated.py     # Flower FedAvg across the 3 hospitals
python scripts\evaluate.py          # comparison.json (local vs fed vs centralized)
python scripts\tamper_demo.py       # show HMAC rejecting a tampered update
python scripts\serve.py             # dashboard on :8000
```

Useful flags for `run_demo.py`:

```powershell
python scripts\run_demo.py --dp-sigma 1.0        # enable differential privacy noise
python scripts\run_demo.py --rounds 8 --epochs 12
python scripts\run_demo.py --force               # rebuild everything
python scripts\run_demo.py --skip-serve          # pipeline only
```

## What to show the judges

1. **Three hospitals training collaboratively** → Overview tab: rounds chart,
   bytes exchanged, per-round clients.
2. **Raw data never leaves the hospitals** → Privacy tab + `data/<hospital>/`
   directories stay on disk; only `bytes_per_round` of weights are transmitted
   (shown in `comm_cost`).
3. **Local vs federated performance** → Comparison tab: pooled AUROC of
   `local` vs `federated` vs `centralized` (oracle) + the cross-hospital matrix
   (a model trained at A tested at B degrades — federation fixes this).
4. **Deterioration detected before the fixed threshold** → Patients tab: pick a
   positive patient — teal dashed line (model alert) sits left of the amber line
   (MEWS ≥ 3) and the red line (event). Lead-time table quantifies it.
5. **Explanation of the prediction** → click any timeline point: rationale,
   feature bars, temporal chunks, hourly heatmap, chart-language phrases,
   MC-dropout uncertainty.
6. **Performance / communication / privacy comparison** → Comparison + Privacy
   tabs; run `--dp-sigma 1.0` to show a real (ε, δ) for the run.

## Project layout

```
federated-clinical-ai/
├── scripts/            generate_data · train_local · run_federated · evaluate · tamper_demo · run_demo · serve
├── src/fedcare/
│   ├── config.py       paths, modalities, fixed normalizers, privacy knobs, API keys
│   ├── synthetic.py    non-IID 3-hospital generator (latent acuity → vitals/labs/ECG/text)
│   ├── dataset.py      a-priori normalization, torch datasets
│   ├── model.py        multimodal fusion model + MC-dropout uncertainty
│   ├── train.py        training / metrics / thresholds / checkpoints
│   ├── federated.py    Flower clients, SecureFedAvg strategy, artifacts
│   ├── explain.py      occlusion explanations, temporal heatmap, rationale
│   ├── security.py     HMAC signing, DP-FedAvg noise, zCDP accountant, RBAC, audit log
│   ├── evaluate.py     local vs federated vs centralized + lead-time + comm/privacy
│   ├── api.py          FastAPI endpoints (role-guarded, audited)
│   └── dashboard/      single-file doctor dashboard (offline, inline SVG charts)
├── tests/              smoke tests (pytest -q)
├── data/               generated per-hospital windows (never transmitted)
└── artifacts/          models, fl_history.json, comparison.json, audit.log
```

## Design decisions worth defending

- **Fixed a-priori normalizers** (clinical constants) — no pooled statistics are
  ever shared between hospitals, not even means/stds.
- **Fixed public phrase vocabulary** for clinical text — each hospital only ever
  sends counts through the model, never note text.
- **Patient-level train/val/test splits** — no window leakage across splits.
- **Non-IID hospitals** (age, comorbidity, lab frequency, base rates, note style)
  — this is why federation beats single-site training.
- **HMAC verification lives in the aggregation strategy** — a tampered or
  unsigned update is rejected before it can influence the global model
  (`scripts/tamper_demo.py`).
- **DP is client-side clip + Gaussian noise** with a conservative zCDP
  accountant (no subsampling amplification) — honest upper bound on ε.
- **Thresholds are chosen to hold ~96 % per-window specificity on validation**
  (never on test), so lead-time comparisons against MEWS are fair. This is the
  operating point that balances early alerts against false alarms — tune
  `TARGET_SPECIFICITY` in `config.py` to move along that curve.

## Known prototype limits → expansion path

| Prototype today | Full system (roadmap) |
|---|---|
| Synthetic phrase counts for text | BioClinicalBERT embeddings (federated fine-tuning) |
| 10 s synthetic ECG strips + small CNN | Real waveform ingestion + EfficientNet/HRNet encoder |
| LSTM encoder | Transformer / TCN with irregular-time attention |
| In-process Flower threads | Separate containers per hospital + Flower simulation on k8s |
| HMAC signing | mTLS + secure aggregation (SecretShare) + KMS |
| SQLite-free JSON artifacts | PostgreSQL + model registry |
| Single-file dashboard | React app with role-scoped worklists |

## Results from the reference run (synthetic data)

```
POOLED TEST PERFORMANCE          local    federated  centralized
  AUROC                          0.995      0.998       0.999
  AUPRC                          0.931      0.974       0.980
  Brier                          0.017      0.015       0.010

EARLY WARNING vs MEWS (pooled, 31 positive test patients)
  caught before the event        100%       100%        100%
  median lead over MEWS        -0.33h     +4.17h      +4.17h
  false-alarm rate (stable)      38%        33%         34%

PRIVACY & COST
  raw patient records transferred : 0
  model bytes (both directions)   : 11,700,720  (~195 KB params x 3 clients x 10 rounds x 2)
  updates HMAC-signed/verified    : 30 / 0 rejected
```

Read it as: **single-site models barely beat the fixed MEWS threshold; the
federated model matches the data-pooling oracle — without pooling the data.**
Cross-hospital testing (train at C, test at B: AUPRC 0.58 vs federated 0.98)
shows why federation is needed in the first place.

## Troubleshooting notes (Flower 1.45)

- The legacy `fl.server.start_server()` API works but **must run in the main
  thread** (it registers signal handlers); clients run in threads that wait for
  the server socket first.
- If a previous run crashed, its process may still hold port 8093 — the code
  now probes for a free port automatically (8093..8143).
- Flower 1.45 callback contracts: `aggregate_fit(server_round, results,
  failures)` and metrics callbacks receive `[(num_examples, metrics), ...]`.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

Covers HMAC/tamper detection, DP noise + ε accounting, synthetic data
invariants (labels, splits, no post-event windows), model forward/round-trip,
and the explanation contract.
