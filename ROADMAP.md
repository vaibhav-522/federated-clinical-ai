# FedCare — roadmap from prototype to clinical use

This is the seven-phase plan for taking this repository from a hackathon
prototype to a regulated clinical product, with the **current implementation
status of each item assessed against commit `da7374d`**.

Status marks:

| Mark | Meaning |
|---|---|
| ✅ | Implemented and covered by tests |
| 🟡 | Partial — exists but does not yet satisfy the item |
| ⭕ | Not started |
| ⚠️ | Claimed somewhere in the project but **not** implemented |

> **This repository is a research prototype on synthetic data.** Nothing here is
> validated for clinical use, and no phase below has been completed. See
> [Limitations](README.md#limitations--what-this-prototype-does-not-do).

---

## Phase 1: Define the product

> **Fix the patient group, ward, users, warning window and what staff should do
> after an alert.**
>
> **Appoint a clinical lead and a hospital partner, and confirm the CDSCO risk
> class with a regulatory specialist.**
>
> **Write down success targets and possible harms, including missed events and
> alarm fatigue.**

| Item | Status | Where |
|---|---|---|
| Warning window | 🟡 | `config.py` — `SEQ_LEN = 24`, `PREDICTION_HORIZON = 6`, `WINDOW_STRIDE = 4`. Constants exist, but the clinical rationale for 6 h is not written down anywhere. |
| Patient group | ⭕ | No intended-use population is defined. The synthetic generator draws its own cohort (`synthetic.py`); no inclusion/exclusion criteria exist. |
| Ward | ⭕ | No ward or care-area concept anywhere in the code or docs. |
| Users | 🟡 | Three *roles* only — `clinician` / `researcher` / `admin` (`config.py`, enforced in `api.py:80`). No individual user accounts, no attribution of an alert to a person. |
| What staff do after an alert | ⭕ | No escalation protocol, no acknowledgement flow, no response-time expectation. The dashboard renders an alert and stops. |
| Clinical lead + hospital partner | ⭕ | People and contracts — not in this repo. |
| CDSCO risk class | ⭕ | Not determined. This matters: software that predicts deterioration and drives escalation is likely to be assessed as a SaMD device, but **a regulatory specialist must confirm the class**, not this codebase. |
| Success targets | 🟡 | README records measured values (median lead +4.17 h, false-alarm 26 %, 100 % caught) but states no *targets* — nothing says what would count as good enough to proceed. |
| Possible harms (missed events, alarm fatigue) | 🟡 | README *Limitations* documents the 26 % false-alarm rate and the 31-patient basis. There is no harm log, no severity/likelihood ranking, and missed events are reported as "100 % caught" without a confidence interval. |

---

## Phase 2: Get real data

> **Obtain ethics committee approval and data agreements, and meet your DPDP
> Act duties.**
>
> **Collect data from several hospitals, with clinicians agreeing what counts
> as deterioration.**
>
> **Check missing values, timing errors and leakage of future information into
> inputs.**

| Item | Status | Where |
|---|---|---|
| Ethics approval, data agreements, DPDP Act | ⭕ | All data is synthetic (`synthetic.py`). No ethics approval, no data-sharing agreement, no DPDP Act documentation — and none can be started until there is a real hospital partner (Phase 1). |
| Multi-hospital collection | ⭕ | Three *simulated* hospitals on one machine (`config.py:HOSPITAL_IDS`). |
| Clinician-agreed definition of deterioration | ⭕ | Deterioration is defined latently by the generator's acuity trajectory (`synthetic.py`). No clinician has signed off on what the label means. |
| Missing values | ✅ | Missingness is modelled explicitly — `lab_mask` through `dataset.py`, and the LSTM consumes the mask alongside the values. |
| Timing errors | ⭕ | No timestamp validation, no clock-skew handling, no check that observations precede the prediction cutoff beyond the window construction. |
| Future-information leakage | ✅ | Guarded and tested: windows never extend past the event (`test_smoke.py::test_synthetic_shapes_and_labels` asserts `d.t_end[j] <= event_time`), and splits are patient-level so no patient appears in two splits. |

---

## Phase 3: Strengthen the model

> **Compare it with MEWS, NEWS2 and a simple baseline such as logistic
> regression.**
>
> **Test on an unseen hospital and a later time period.**
>
> **Calibrate it, report confidence intervals and check subgroups.**
>
> **Replace phrase matching with validated text processing, or remove notes.**
>
> **Check that clinicians understand the explanations and uncertainty.**

| Item | Status | Where |
|---|---|---|
| MEWS comparison | ✅ | `synthetic.py:60 mews_score()` computes an hourly MEWS; `evaluate.py:81` compares alert timing against it. Lead time, % alerting before MEWS, and % ≥2 h before are all reported. |
| NEWS2 comparison | ⭕ | Not implemented. Only MEWS exists. |
| Simple baseline (logistic regression) | ⭕ | Not implemented. The weakest comparator is a single-site neural model — there is no linear baseline to show the deep model earns its complexity. |
| Unseen hospital | ✅ | `comparison.json` → `cross_hospital`: all six train/test hospital pairs. Train at C, test at B: AUPRC 0.585 vs federated 0.982. |
| Later time period | ⭕ | No temporal split. All splits are patient-level within the same generated period, so there is no evidence of stability over time. |
| Calibration | ⭕ | Brier score only (`train.py:77`). No reliability curve, no ECE. Alerts are threshold-driven, so an uncalibrated probability directly mis-sets the alert rate. |
| Confidence intervals | ⭕ | None reported. Every headline number rests on **31 positive test patients**; medians and percentages are quoted as point estimates. |
| Subgroup checks | ⭕ | Never sliced by sex, age or comorbidity, although `female`, `age_z` and the comorbidity flags are all in `STATIC_FEATURES`. Equal performance across groups is assumed, not measured. |
| Validated text processing (or drop notes) | ⭕ | Clinical text is a fixed **37-phrase vocabulary** (`config.py:51 TEXT_VOCAB`) — phrase counts, not NLP. Either validate a real text pipeline or remove the modality. |
| Clinician understanding of explanations | ⭕ | `explain.py` produces grouped occlusion, temporal chunks, heatmap, MC-dropout uncertainty and a rationale sentence — but **no clinician has been asked whether any of it is intelligible or trustworthy.** No usability study exists. |

---

## Phase 4: Secure it

> **Add TLS, individually managed keys, user logins and run IDs in signatures.**
>
> **Remove demo secrets and the public key endpoint.**
>
> **Add secure aggregation, differential privacy and defences against poisoned
> updates.**
>
> **Get an independent penetration test.**

| Item | Status | Where |
|---|---|---|
| TLS | ⭕ **and ⚠️** | No TLS anywhere. Flower gRPC and FastAPI both run plaintext. **The pitch deck claims otherwise — see [Claims ahead of the implementation](#claims-ahead-of-the-implementation).** |
| Individually managed keys | 🟡 | Each hospital now has its own key derived from a server-held master (`security.hospital_secret`), so one site cannot forge another's update. But the master's *default value* is still committed, and key rotation does not exist. |
| User logins | ⭕ | Static API keys in an `X-API-Key` header (`api.py:80`). No accounts, no sessions, no passwords, no MFA, no revocation. |
| Run IDs in signatures | 🟡 | The MAC binds **(round, sender, sample count)** — `security.signed_context`. There is no cross-run identifier, so an update from a *different training run* at the same round number is not distinguishable. |
| Remove demo secrets | 🟡 | `FEDCARE_HMAC_SECRET` and `FEDCARE_API_KEYS` are now env-overridable, and the README documents the committed values as public placeholders. They are still shipped as defaults. |
| Remove the public key endpoint | 🟡 | `GET /api/keys` previously returned **every** key including `fk-admin-000` with no authentication; it now serves clinician keys only. It remains unauthenticated by design (the dashboard bootstraps from it). `GET /api/whoami` describes only the key you present. |
| Secure aggregation | ⭕ | The server receives each hospital's **individual** model delta, not just the average. With DP off (as in the reference run) it sees raw per-site updates. |
| Differential privacy | 🟡 | Implemented and tested, but **off by default** (`config.py DP_SIGMA = 0.0`), and off in every reported result. The critical seed bug that made the noise subtractable was fixed in `da7374d`. |
| Defences against poisoned updates | ⭕ | HMAC proves *key possession*, nothing more. A hospital holding its own valid key can submit a deliberately poisoned update that verifies cleanly. No Krum, no trimmed mean, no update-norm anomaly detection. |
| Independent penetration test | ⭕ | Not commissioned. |

---

## Phase 5: Engineer it properly

> **Connect to hospital records and monitors using standards such as HL7 FHIR.**
>
> **Handle delayed, missing or wrong data, and server outages.**
>
> **Add full tests, version control for models and data, audit trails and
> rollback.**
>
> **Set up a quality system. Ask your specialist about ISO 13485, IEC 62304 and
> ISO 14971.**

| Item | Status | Where |
|---|---|---|
| HL7 FHIR integration | ⭕ | Not implemented. Appears only as a roadmap bullet in `make_ppt.py`. Data arrives as `.npz` files written by the synthetic generator. |
| Delayed / missing data | 🟡 | Missingness handled (`lab_mask`). Delays not modelled — there is no concept of a late-arriving lab result. |
| Wrong data | ⭕ | No range validation, no unit checking, no rejection of implausible vitals. |
| Server outages | 🟡 | Port probing handles a *crashed previous run* (`federated.py`, probes 8093..8143). Nothing handles the API or Flower server being unavailable at inference time — no caching, no queueing, no fail-safe default. |
| Full tests | 🟡 | **22 tests** covering MAC context binding, replay/re-attribution, per-hospital keys, the DP noise source, `SecureFedAvg` accept/reject, and API role guards. **Not covered:** the full Flower gRPC round trip, training convergence, and the dashboard front end. |
| Version control for models and data | 🟡 | Code is in git. `artifacts/` and `data/` are gitignored, so trained models and datasets have no version history and no provenance link to the code that produced them. |
| Audit trails | ✅ | `security.audit()` appends structured JSON to `artifacts/audit.log` — API access, rejected federated updates, run completion, tamper demo. |
| Rollback | ⭕ | No model registry, no promotion gate, no way to revert to a previous model version. `global_model.pt` is simply overwritten each run. |
| Quality system (ISO 13485 / IEC 62304 / ISO 14971) | ⭕ | None. No design history file, no hazard analysis, no software lifecycle process. **Ask the specialist** — these standards govern process as much as product, and starting late is expensive. |

---

## Phase 6: Prove it on patients

> **Run silently first, with alerts hidden from staff.**
>
> **Then run an approved prospective study measuring patient outcomes, response
> times and alert burden.**

| Item | Status | Where |
|---|---|---|
| Silent (shadow) run | ⭕ | Not started. Requires Phases 1–2 (partner, ethics, real data) first. |
| Approved prospective study | ⭕ | Not started. Requires ethics approval and a defined protocol. Note the metrics already identified as necessary — patient outcomes, response times, alert burden — are **not** currently instrumented: the code has no response-time or acknowledgement tracking. |

---

## Phase 7: Approve and monitor

> **Submit to CDSCO and obtain the required licence before clinical use.**
>
> **Train staff and keep clinicians responsible for decisions.**
>
> **Monitor errors, drift and bias, report incidents and control every model
> update.**

| Item | Status | Where |
|---|---|---|
| CDSCO submission and licence | ⭕ | Not started, and blocked on Phases 1–3. |
| Staff training | ⭕ | None. |
| Clinicians remain responsible for decisions | 🟡 | `config.py:DISCLAIMER` states predictions are decision-support, not autonomous diagnosis, and the API serves it. That is a start, not a governance framework. |
| Monitor errors | ⭕ | Metrics are computed once, at evaluation time. No live monitoring, no alerting on degradation. |
| Monitor drift | ⭕ | Not implemented. Appears only as a `make_ppt.py` roadmap bullet ("Retrain-on-drift scheduler per site"). |
| Monitor bias | ⭕ | No subgroup metrics exist to drift *from* (see Phase 3). |
| Incident reporting | ⭕ | The audit log records what happened but nothing reports it to anyone. |
| Control every model update | ⭕ | No model registry, no approval gate, no signed provenance linking a deployed model to its training code and data. |

---

## Claims ahead of the implementation

These are statements the project has made that the code does not back. The two
deck ones were corrected when ROADMAP.md was added; the underlying gaps remain
open.

1. **✅ Fixed — the pitch deck claimed TLS.** Slide 3 previously rendered
   *"TLS in transit — In-transit encryption between hospital, Flower server and
   FastAPI."* **There is no TLS in this codebase** — Flower gRPC runs plaintext
   on loopback and FastAPI serves plain HTTP. The bullet was replaced with a
   claim that is true (*per-site derived signing keys*). **The gap itself is
   still open:** implementing TLS remains a Phase 4 item.

2. **✅ Fixed — the deck's "DP hook available" was thin.** Reworded to
   *"Client-side clip + Gaussian noise with (ε,δ) accounting, configurable per
   run"*, which is exactly what the code does. Note that DP was **off** in every
   reported result, and until `da7374d` its noise was subtractable — quote an
   actual run's ε before presenting this as a privacy guarantee.

3. **🟡 "100 % caught before the event" is a point estimate on 31 patients.**
   It is presented in the README results table and on the deck without a
   confidence interval. With n = 31 the interval is wide enough that the
   headline is not yet a defensible claim.

4. **🟡 README's cross-hospital headline** ("AUPRC 0.58 vs federated 0.98") is
   accurate, but the federated figure is measured on the *same* synthetic
   generator that produced the training data — it does not demonstrate
   generalisation to a real external site.

---

## Summary

| Phase | Items | ✅ | 🟡 | ⭕ |
|---|---|---|---|---|
| 1 — Define the product | 8 | 0 | 4 | 4 |
| 2 — Get real data | 5 | 2 | 0 | 3 |
| 3 — Strengthen the model | 9 | 2 | 0 | 7 |
| 4 — Secure it | 9 | 0 | 5 | 4 |
| 5 — Engineer it properly | 8 | 1 | 4 | 3 |
| 6 — Prove it on patients | 2 | 0 | 0 | 2 |
| 7 — Approve and monitor | 7 | 0 | 2 | 5 |
| **Total** | **48** | **5** | **15** | **28** |

**Nothing in Phase 1, 6 or 7 can be advanced from this repository** — those are
people, contracts, ethics and regulatory work. The engineering work that *is*
available now sits in **Phase 4** (TLS, secure aggregation, poisoning defences,
removing the committed demo secrets) and **Phase 3** (calibration, confidence
intervals, subgroup checks, a logistic-regression baseline).

The single highest-value near-term step is Phase 3's **calibration + confidence
intervals + subgroups**: it is pure code, it needs no hospital partner, and it
converts the current point estimates into numbers you can defend.
