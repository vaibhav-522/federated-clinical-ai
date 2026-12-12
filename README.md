# FedCare — Privacy-Preserving Multimodal Early Warning Across Hospitals

A working hackathon prototype of a **federated, multimodal clinical AI system** that
learns from three simulated hospitals, fuses ECG strips + vitals + labs + medical
history + clinical text, predicts deterioration **hours before conventional
MEWS thresholds cross**, explains every alert, and keeps raw patient data inside
each hospital.

> **Disclaimer:** all data is **synthetic and de-identified**. Predictions are
> research / clinical decision-support outputs — never autonomous diagnosis or
> treatment decisions.
>
> **Before quoting any result from this repo, read
> [Limitations](#limitations--what-this-prototype-does-not-do)** — including
> that the reference run had differential privacy **disabled**.
>
> **This is a research prototype, not a clinical product.** The seven-phase path
> from here to clinical use — and what is already done against it — is in
> [ROADMAP.md](ROADMAP.md).

## The five challenges, and how this prototype solves them

| # | Challenge | Implementation |
|---|-----------|----------------|
| 1 | **Multimodal fusion** | `model.py` — LSTM over vitals+lab time series (with missingness masks), 1-D CNN over 10 s ECG strips, MLP over static history, linear head over a fixed clinical-phrase vocabulary, concatenated into one risk head |
| 2 | **Federated learning** | `federated.py` — Flower (FedAvg), 3 real gRPC client threads, one per hospital; only signed model weights are transmitted |
| 3 | **Early deterioration prediction** | `synthetic.py` — latent acuity trajectory generates trends *before* events; model is time-series based, compared against fixed-threshold MEWS in `evaluate.py` |
| 4 | **Explainable AI** | `explain.py` — grouped occlusion (which feature), 6 h temporal chunks + hourly heatmap (when), MC-dropout uncertainty (how sure), generated rationale sentence |
| 5 | **Privacy & security** | `security.py` — HMAC-SHA256 updates signed under each hospital's own derived key and bound to (round, sender, sample count), verified server-side before aggregation; optional client-side differential privacy with (ε, δ) accounting and a fresh CSPRNG per round; role-based API keys, full audit log |

## Architecture

```
 Hospital A        Hospital B        Hospital C
 (data/A/…)        (data/B/…)        (data/C/)      ← raw data NEVER leaves
   │ local train      │ local train      │ local train
   ▼                  ▼                  ▼
 client side: clip Δ → DP noise (fresh CSPRNG each round) → HMAC over (round, sender, count)
   └──────────────►  FedAvg aggregation server  ◄──────────────┘
                     (derives the sender's own key → verifies MAC → averages)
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
├── ROADMAP.md          7-phase path to clinical use, with current status per item
├── Dockerfile          API + dashboard image (Python 3.12-slim, CPU torch)
├── .dockerignore       keeps .venv, data/ and artifacts/ out of the build context
├── docker-compose.yml  one service, two named volumes, refuses to start without secrets
├── scripts/            generate_data · train_local · run_federated · evaluate · tamper_demo · run_demo · serve · docker_entrypoint
├── src/fedcare/
│   ├── config.py       paths, modalities, fixed normalizers, privacy knobs, API keys
│   ├── synthetic.py    non-IID 3-hospital generator (latent acuity → vitals/labs/ECG/text)
│   ├── dataset.py      a-priori normalization, torch datasets
│   ├── model.py        multimodal fusion model + MC-dropout uncertainty
│   ├── train.py        training / metrics / thresholds / checkpoints
│   ├── federated.py    Flower clients, SecureFedAvg strategy, artifacts
│   ├── explain.py      occlusion explanations, temporal heatmap, rationale
│   ├── security.py     MAC signing (round/sender/count-bound, per-hospital keys), secure DP noise, zCDP accountant, RBAC, audit log
│   ├── evaluate.py     local vs federated vs centralized + lead-time + comm/privacy
│   ├── api.py          FastAPI endpoints (role-guarded, audited)
│   └── dashboard/      single-file doctor dashboard (offline, inline SVG charts)
├── tests/              29 tests: DP noise source, MAC binding, SecureFedAvg, API guards, container entrypoint (pytest -q)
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
- **HMAC verification lives in the aggregation strategy** — a tampered,
  unsigned, replayed or re-attributed update is rejected before it can
  influence the global model. The MAC covers **(round, sender, sample count)**
  as well as the weights, and each hospital has its **own derived key**
  (`security.hospital_secret`), so one hospital cannot forge another's update
  (`scripts/tamper_demo.py`). This protects the *transport*; it does not stop a
  client that holds its own valid key from sending a poisoned-but-validly-signed
  update — see Limitations.
- **DP is client-side clip + Gaussian noise** with a conservative zCDP
  accountant (no subsampling amplification) — honest upper bound on ε. Noise is
  drawn from a **fresh CSPRNG every round** (`security.secure_rng()`): it must
  never be seeded from anything public such as the hospital id, or an observer
  can regenerate and subtract it and the guarantee collapses to nothing. A
  regression test enforces this.
- **Thresholds are chosen to hold ~96 % per-window specificity on validation**
  (never on test), so lead-time comparisons against MEWS are fair. This is the
  operating point that balances early alerts against false alarms — tune
  `TARGET_SPECIFICITY` in `config.py` to move along that curve.

## Limitations — what this prototype does not do

Read this before quoting any number from this repo.

**Data and results**

| Limitation | Detail |
|---|---|
| **All data is synthetic** | Generated by `synthetic.py` from a latent-acuity model. Nothing here is evidence the approach works on real patients — the generator encodes assumptions the model then recovers. |
| **The task is too easy** | Pooled AUROC is 0.995–0.999, and **1.000** at Hospital C for both federated and centralized. Saturated metrics cannot discriminate between good and great models. |
| **~26 % false-alarm rate** | Federated pooled: 26.3 % of stable patients alerted (38 % for the single-site local models). Roughly one in four alerts on a stable patient is wrong. |
| **Only 31 positive test patients** | All early-warning statistics (lead time, % caught, false-alarm rate) rest on 31 events. A couple of patients moving would shift the medians materially. No confidence intervals are reported. |
| **No calibration step** | Brier score is reported but there is no reliability curve or ECE. Probabilities are not guaranteed to be well-calibrated — which matters, because alerts are driven by a probability threshold. |
| **No fairness / subgroup check** | Performance is never sliced by sex, age or comorbidity, even though `female`, `age_z` and the comorbidity flags are in the feature set. Equal performance across groups is *assumed*, not measured. |

**Privacy and security**

| Limitation | Detail |
|---|---|
| **DP was OFF in the reference run** | `comparison.json` → `dp_enabled: false`, `epsilon_delta: null`. Every number in *Results* below is **non-private**. Run with `--dp-sigma` to enable it. |
| **No secure aggregation** | The server receives each hospital's **individual** model delta, not just the average. With DP off, it sees raw per-hospital updates. DP is the only thing standing between the server and those deltas. |
| **HMAC protects the transport, not intent** | Signing binds (round, sender, sample count), so replay, re-attribution and in-flight tampering are rejected. It does **not** stop a hospital that holds its own valid key from submitting a deliberately poisoned update — that signature verifies. There is no robust aggregation (Krum/trimmed mean) and no update-anomaly detection. |
| **No TLS** | Loopback gRPC and HTTP only. Nothing is encrypted in transit. |
| **Demo credentials are public** | `HMAC_SECRET` and the clinician API key ship as committed placeholders so the demo runs out of the box. They are **not secrets** — override with `FEDCARE_HMAC_SECRET` and `FEDCARE_API_KEYS`. `/api/keys` serves clinician keys only; researcher/admin keys must be entered locally. |

**Federated learning and model**

| Limitation | Detail |
|---|---|
| **3 hospitals, one machine, one process** | Flower threads over loopback. No real network partition, no stragglers, no partial participation, no client drop-out. |
| **Basic FedAvg** | Uniform weighting by sample count. No FedProx/SCAFFOLD, no non-IID robustness beyond what FedAvg gives you. |
| **Clinical text is a fixed 37-phrase vocabulary** | `TEXT_VOCAB` in `config.py`. Not NLP — the model sees phrase counts, never note text. |

**Testing**

The suite (`29 tests`) covers HMAC context binding, replay/re-attribution
rejection, per-hospital keys, the DP noise source, `SecureFedAvg`'s
accept/reject path, API role guards, and the container entrypoint's
readiness/training decisions. It does **not** cover: the full
Flower gRPC round trip, training convergence, or the dashboard front end.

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

> **DP was OFF for this run** (`dp_enabled: false`, `epsilon_delta: null`).
> These are non-private numbers. `python scripts\run_demo.py --dp-sigma 1.0`
> produces a private run — expect the metrics to move, because the noise is
> real. See [Limitations](#limitations--what-this-prototype-does-not-do).

```
POOLED TEST PERFORMANCE          local    federated  centralized
  AUROC                          0.995      0.999       0.999
  AUPRC                          0.931      0.982       0.980
  Brier                          0.017      0.012       0.010

EARLY WARNING vs MEWS (pooled, 31 positive test patients)
  caught before the event        100%       100%        100%
  median lead over MEWS        -0.33h     +4.17h      +4.17h
  false-alarm rate (stable)      38%        26%         34%

PRIVACY & COST
  raw patient records transferred : 0
  model bytes (both directions)   : 11,700,720  (~195 KB params x 3 clients x 10 rounds x 2)
  updates HMAC-signed/verified    : 30 / 0 rejected
  differential privacy            : OFF for this run
```

> **A second run does not reproduce these digits exactly.** Re-running the
> pipeline from an empty directory — which is what the container does on
> first boot — reproduced the AUROCs (0.995 / 0.999 / 0.999) and both lead
> times, but not the federated row's other figures: false alarms came out at
> **37% instead of 26%**, and Brier at 0.017 instead of 0.012. Seeds are
> fixed throughout, yet CPU training and the per-run re-selection of the
> alert threshold at 97% specificity are not bit-reproducible. Treat the
> table as **one run's numbers**, not constants; the direction of every
> comparison below held in both runs.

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

**29 tests**, covering:

- **DP noise source** — regression test proving noise is independent every round
  and *not* reproducible from the hospital id (the original bug: the seed was
  `sum(ord(c) for c in hospital_id)`, published in the update metrics, so the
  same noise was re-added each round and any observer could subtract it);
- **HMAC context binding** — replay into another round, re-attribution to a
  different hospital, inflated sample count, byte tampering, missing signature;
- **per-hospital keys** — distinct, server-reproducible, never the master;
- **`SecureFedAvg`** — accepts honest updates, rejects replayed / re-attributed /
  tampered / unattributed ones, and a poisoned update neither blocks the round
  nor blends into the aggregate;
- **API** — role guards on every route, `/api/keys` never serving
  researcher/admin credentials, `/api/whoami` describing only the key presented;
- **`FEDCARE_OPEN_DEMO`** — the opt-in that serves every key so a shared demo
  link opens with no prompt: it applies only when asked for, says so in the
  response, and restores least-privilege the moment it is switched off;
- **container entrypoint** — its readiness list matches what `State` loads,
  `--check` exits 0/1 correctly, `--no-train` refuses instead of starting a
  training run, and the demo-credential warning fires only when it should;
- plus the original smoke tests: synthetic data invariants (labels, patient-level
  splits, no post-event windows), model forward/round-trip, MC-dropout
  uncertainty, and the explanation contract.

Not covered: the full Flower gRPC round trip, training convergence, and the
dashboard front end.

## Configuration via environment variables

| Variable | Default | Purpose |
|---|---|---|
| `FEDCARE_HMAC_SECRET` | `fedcare-demo-hmac-secret` | Master secret from which each hospital's MAC key is derived. **Public demo value — override it.** |
| `FEDCARE_API_KEYS` | demo keys | `key:role,key:role` pairs, e.g. `fk-prod-1:clinician,fk-prod-2:admin`. Roles: `clinician`, `researcher`, `admin`. The **first** key in the list is what the dashboard auto-selects on a fresh visit. |
| `FEDCARE_OPEN_DEMO` | off | Set to `1`/`true` and `GET /api/keys` serves **every** configured key, so a shared link opens the whole dashboard (Comparison, Privacy, Audit) with no key prompt. **Demo only** — anyone holding the URL can act as any role. Off by default, and the default is what the test suite pins. |

## Deployment

Three files take this off a laptop:

| File | Role |
|---|---|
| `Dockerfile` | API + dashboard image (Python 3.12-slim, CPU-only torch) |
| `docker-compose.yml` | one service, two named volumes, **refuses to start without secrets** |
| `scripts/docker_entrypoint.py` | the image `CMD`: warn on demo credentials → train if needed → serve |

**Scope:** the container runs the *web tier* — FastAPI + dashboard on `:8000`.
Federated training is not a service; it runs inside the container only on first
boot, when the model artifacts are missing.

### Quick start

```bash
export FEDCARE_HMAC_SECRET=$(python -c 'import secrets;print(secrets.token_hex(32))')
export FEDCARE_API_KEYS=fk-clinician-1:clinician,fk-admin-1:admin
docker compose up --build
# open http://localhost:8000/ and paste fk-clinician-1 into the key selector
```

`docker compose` aborts with a clear error if either variable is unset — it
will **not** silently fall back to the demo credentials, which are public in
this repository. Without compose:

```bash
docker build -t fedcare:0.1.0 .
docker run --rm -p 8000:8000 \
  -e FEDCARE_HMAC_SECRET="$(python -c 'import secrets;print(secrets.token_hex(32))')" \
  -e FEDCARE_API_KEYS="fk-clinician-1:clinician,fk-admin-1:admin" \
  -v fedcare-artifacts:/app/artifacts -v fedcare-data:/app/data \
  fedcare:0.1.0
```

Named volumes rather than bind mounts on purpose: they avoid the uid-`10001`
permission problems bind mounts cause under Docker Desktop on Windows and
macOS, and a fresh volume takes its ownership from the image's mountpoint —
which is why the `Dockerfile` creates `/app/data` and `/app/artifacts`
explicitly, even though `.dockerignore` keeps their contents out. (Without
those two `mkdir`s, Docker would create the mountpoints as `root:root` and
the first boot would fail writing `artifacts/audit.log`.) The trained model
and the audit log survive `--rm` and container replacement.

### What happens on first boot

`.dockerignore` excludes `data/` and `artifacts/` — both are gitignored and
both are regenerable — so that the same commit always builds the same image.
A fresh image therefore starts empty, and `docker_entrypoint.py` runs
`scripts/run_demo.py --skip-serve`: three synthetic datasets → three local
models → the federated round → `comparison.json`. Measured from an empty
directory on the laptop this was developed on: **549 s (~9 minutes)** end to
end, of which the 10 federated rounds take roughly 20 s each. Only the first
boot pays that cost; the named volumes keep the result and later boots go
straight to `serve()`.

To skip training and serve an existing model instead, mount a checkout's
results in:

```bash
docker run --rm -p 8000:8000 -e FEDCARE_HMAC_SECRET=... -e FEDCARE_API_KEYS=... \
  -v "$PWD/artifacts:/app/artifacts" -v "$PWD/data:/app/data" fedcare:0.1.0
```

The entrypoint can be run directly on any machine, with or without Docker —
this is how the container path was verified:

```powershell
python scripts\docker_entrypoint.py --check          # exit 0 = ready, 1 = would train
python scripts\docker_entrypoint.py --no-train       # fail instead of training
python scripts\docker_entrypoint.py --host 0.0.0.0   # what the image CMD runs
```

### Ports

| Port | Published | What |
|---|---|---|
| `8000` | yes | FastAPI + dashboard (plain HTTP) |
| `8093` | **no** | Flower gRPC, bound to `127.0.0.1` inside the container |

### TLS — the application does not terminate it

`Dockerfile` exposes plain HTTP, exactly like `scripts/serve.py` does. **There
is no TLS anywhere in this application**; terminate it at a reverse proxy:

```nginx
server {
    listen 443 ssl;
    server_name demo.example.org;
    ssl_certificate     /etc/letsencrypt/live/demo.example.org/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/demo.example.org/privkey.pem;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto https;
    }
}
```

Publish the app on loopback only — `-p 127.0.0.1:8000:8000`, or
`ports: ["127.0.0.1:8000:8000"]` in compose — so the proxy is the only way
in. To bring it up on boot:

```ini
# /etc/systemd/system/fedcare.service
[Unit]
Description=FedCare dashboard (docker compose)
Requires=docker.service
After=docker.service

[Service]
WorkingDirectory=/opt/federated-clinical-ai
ExecStart=/usr/bin/docker compose up
ExecStop=/usr/bin/docker compose down
Restart=on-failure

[Install]
WantedBy=multi-user.target
```

### Before you expose the port

- [ ] `FEDCARE_HMAC_SECRET` is a fresh random value, not the demo default — otherwise anyone who has read this repository can forge signed hospital updates.
- [ ] `FEDCARE_API_KEYS` holds at least one `clinician` key (the dashboard fetches it from `GET /api/keys`) and contains no `fk-*-000` demo key.
- [ ] `FEDCARE_OPEN_DEMO` is **unset**, unless this is a throwaway demo: setting it publishes every configured key — admin included — to whoever asks the endpoint. It exists so a judge link opens with no key prompt, and it is off by default for the same reason `/api/keys` used to be a vulnerability.
- [ ] TLS terminates at a proxy; the application serves HTTP only.
- [ ] Only `8000` is published, and bound to `127.0.0.1` where possible.
- [ ] You have read [Limitations](#limitations--what-this-prototype-does-not-do): this is a research prototype on **synthetic** data. Do not put real patients behind it.

### What was verified, and what was not

No Docker (or podman) exists on the machine this project was developed on, so
**the image has never been built.** Verified there instead:

| Verified | How |
|---|---|
| `--check` reports ready on a full checkout (exit 0) | run directly |
| bare clone: all 9 missing paths reported, exit 1 | source-only copy of the repo |
| `--no-train` fails with a hint instead of training | source-only copy |
| demo-credential warning fires when the env vars are unset | source-only copy |
| first boot trains from nothing and then serves the dashboard | source-only copy, full pipeline |
| `docker-compose.yml` parses, with the intended service/volume/port shape | `yaml.safe_load` |
| the serve path (`fedcare.api.serve`) and role-guarded API | existing tests, **29 passed** after these additions |

Not verified, because it needs a container runtime: that `Dockerfile` builds,
that the `HEALTHCHECK` behaves as intended, that a fresh named volume really
inherits the image's mountpoint ownership (the `mkdir`/`chown` above is
reasoned from Docker's documented behaviour, not observed), and anything about
image size or build time. Run `docker compose up --build` on a machine with
Docker before relying on any of it.
