# FedCare — roadmap from prototype to clinical use

This is the seven-phase plan for taking this repository from a hackathon
prototype to a regulated clinical product, with the **current implementation
status of each item assessed against commit `da7374d`** (no application source
has changed since, so the marks still hold).

> **Short on time? Jump to the
> [competition track](#competition-track--what-code-can-do-now)** — six code
> items you can do alone, the table of what needs other people, and the order
> to do them in.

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
| Full tests | 🟡 | **29 tests** covering MAC context binding, replay/re-attribution, per-hospital keys, the DP noise source, `SecureFedAvg` accept/reject, API role guards (including the `FEDCARE_OPEN_DEMO` opt-in that deliberately serves every key), and the container entrypoint's readiness/training decisions. **Not covered:** the full Flower gRPC round trip, training convergence, and the dashboard front end. |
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
| **Clinician override + easy switch-off** | ⭕ | **No override path and no kill switch exist.** The dashboard can only *display* alerts — a clinician cannot suppress, acknowledge or override one, and there is no way to disable alerting short of stopping the server. This is a safety obligation, not a feature: **staff must always be able to override the model, and the system must be easy to switch off.** No model is perfect, so the human has to remain the decision-maker and the off-switch has to be one action away. |

---

## Competition track — what code can do now

The seven phases above are the full path to a clinical product. **This section is
the subset that needs only a keyboard** — the work that moves a competition
score from ~9 toward the ceiling without waiting on anyone else. Every item
maps onto an existing phase.

Effort scale: **S** = under a day · **M** = 1–2 days · **L** = three days or more.

| # | Code item | Status | Effort | Phase |
|---|---|---|---|---|
| 1 | **Logistic-regression baseline + NEWS2 alongside MEWS** | ⭕ MEWS ✅ only | **S** | 3 |
| 2 | **Calibration curves, confidence intervals, results by sex and age** | ⭕ Brier only | **M** | 3 |
| 3 | **TLS, secure aggregation, poisoning defences, run IDs in signatures** | 🟡 run IDs partial; rest ⭕ | **L** | 4 |
| 4 | **Remove committed secrets, add real logins** | 🟡 env-overridable, defaults shipped; logins ⭕ | **M** | 4 |
| 5 | **Run DP on and report the accuracy it costs** | 🟡 implemented, never run at σ>0 | **S** | 4 |
| 6 | **Data checks, model versioning + rollback, full federated-round test** | 🟡 missingness only; rest ⭕ | **L** | 5 |

Notes on the ones most likely to be misjudged:

- **Item 1 is cheap because `scikit-learn` is already a dependency** — the
  logistic baseline is a `Pipeline` over the existing window features, and NEWS2
  is a fixed-threshold score of the same shape as `mews_score()`
  (`synthetic.py:60`). Without a linear baseline you cannot show the neural
  model earns its complexity.
- **Item 5 is the quickest win on this list.** `run_demo.py --dp-sigma N`
  already works; what is missing is *running it at several σ and tabulating
  AUROC against ε*. That converts "DP exists but was off" into a measured
  trade-off you can put on a slide — which is a far stronger answer than a
  capability claim.
- **Item 3 is the largest and the least visible to a judge.** Secure aggregation
  means the server stops seeing individual hospital deltas (a genuine protocol,
  not a config flag); poisoning defences mean robust aggregation such as Krum or
  trimmed mean, because HMAC only proves *key possession*.
- **Item 6's "full federated round" test** is the specific gap already recorded
  under Phase 5: the current 29 tests drive `SecureFedAvg.aggregate_fit` with
  constructed objects, but never a real gRPC round trip end to end.

## The half code cannot do

Item 1 above is roughly half of what separates a 9 from a 10. The other half is
entirely other people:

| Need | Who provides it |
|---|---|
| Defined use, success targets and harm list | Clinical lead and hospital partner |
| Ethics approval, data agreements and DPDP compliance | Hospital ethics committee and legal team |
| Real multi-hospital data with agreed labels | Hospitals |
| Validation on an unseen hospital and later time period | You, once data exists |
| Silent run, then prospective study | Hospital and study team |
| Quality system and CDSCO approval | Regulatory specialist |
| Staff training, monitoring and incident reporting | Hospital operations |

No amount of engineering substitutes for any row in that table — which is why
Phases 1, 6 and 7 stay ⭕ no matter how good the code gets.

## Order of work

1. Find a clinician partner and write the intended-use statement.
2. Finish the code items above.
3. Get ethics approval and real data.
4. Validate on an unseen hospital.
5. Run silently, then run the prospective study.
6. Seek approval and monitor after launch.

Real clinical products usually take **years**. Even then, no model is perfect —
so staff must always be able to override it, and the system must be easy to
switch off. Those two requirements are recorded as a Phase 7 item above and are
**not yet implemented**.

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
| 7 — Approve and monitor | 8 | 0 | 2 | 6 |
| **Total** | **49** | **5** | **15** | **29** |

**Nothing in Phase 1, 6 or 7 can be advanced from this repository** — those are
people, contracts, ethics and regulatory work (with one code exception: the
Phase 7 **override + kill-switch**, which is implementable now and is listed in
[the competition track](#competition-track--what-code-can-do-now)).

The engineering work that *is* available now is collected in the **competition
track** above — six items, roughly half a person-week for the two S items and
both L items deferred. Start with item 5 (run DP and report what it costs) and
item 1 (logistic baseline + NEWS2): cheapest, and they directly strengthen the
numbers you would present.
