"""One-command end-to-end demo.

    python scripts/run_demo.py            # data -> local -> federated -> eval -> serve
    python scripts/run_demo.py --dp-sigma 1.0 --rounds 8
    python scripts/run_demo.py --force    # rebuild everything from scratch

Each stage is skipped when its artifact already exists (use --force to redo).
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fedcare import config as C  # noqa: E402


def _exists(name: str) -> bool:
    return (C.ARTIFACT_DIR / name).exists()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="rebuild every stage")
    ap.add_argument("--rounds", type=int, default=C.FL_ROUNDS)
    ap.add_argument("--dp-sigma", type=float, default=C.DP_SIGMA)
    ap.add_argument("--epochs", type=int, default=C.FINAL_EPOCHS)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--skip-serve", action="store_true", help="run pipeline only")
    args = ap.parse_args()
    t0 = time.time()

    # ---------------------------------------------------------------- 1. data
    if args.force or not (C.DATA_DIR / "hospital_a" / "windows.npz").exists():
        print("=== Stage 1/4: generating three synthetic hospital datasets ===")
        from fedcare.synthetic import generate_all
        for hid, m in generate_all().items():
            print(f"  {hid}: {len(m['patients'])} patients, {m['n_windows']} windows, "
                  f"{m['positive_rate']:.1%} positive")
    else:
        print("=== Stage 1/4: datasets present, skipping ===")

    from fedcare.dataset import load_all_hospitals
    data = load_all_hospitals()

    # ---------------------------------------------------------------- 2. local models
    if args.force or not _exists("local_model_hospital_a.pt"):
        print("\n=== Stage 2/4: training one local model per hospital ===")
        from fedcare.evaluate import train_local_models
        train_local_models(data, epochs=args.epochs, log=print)
    else:
        print("\n=== Stage 2/4: local models present, skipping ===")

    # ---------------------------------------------------------------- 3. federated
    if args.force or not _exists("global_model.pt"):
        print("\n=== Stage 3/4: federated training (Flower FedAvg, 3 clients) ===")
        from fedcare.federated import run_federated
        hist = run_federated(rounds=args.rounds, dp_sigma=args.dp_sigma)
        print(f"  rounds={len(hist['bytes_per_round'])}  "
              f"uploaded={sum(hist['bytes_per_round']):,} bytes  "
              f"hmac_verified={sum(1 for v in hist['verifications'] if v['verified'])}  "
              f"hmac_rejected={sum(1 for v in hist['verifications'] if not v['verified'])}")
    else:
        print("\n=== Stage 3/4: global model present, skipping ===")

    # ---------------------------------------------------------------- 4. evaluation
    if args.force or not _exists("comparison.json"):
        print("\n=== Stage 4/4: centralized oracle + full comparison ===")
        from fedcare.evaluate import run_evaluation, train_centralized
        if args.force or not _exists("centralized_model.pt"):
            train_centralized(data, epochs=args.epochs, log=print)
        run_evaluation(data, log=print)
    else:
        print("\n=== Stage 4/4: comparison present, skipping ===")

    # ---------------------------------------------------------------- summary
    comp = json.loads((C.ARTIFACT_DIR / "comparison.json").read_text(encoding="utf-8"))
    print("\n" + "=" * 74)
    print("POOLED TEST PERFORMANCE")
    for regime in ("local", "federated", "centralized"):
        m = comp["pooled"][regime]
        print(f"  {regime:14s}  AUROC {m['auroc']:.3f}   AUPRC {m['auprc']:.3f}   "
              f"Brier {m['brier']:.3f}")
    print("\nEARLY WARNING vs CONVENTIONAL MEWS THRESHOLD (pooled)")
    for row in comp["lead_time_pooled"]:
        print(f"  {row['regime']:14s}  caught {row['caught_before_event']:.0%} before event   "
              f"median lead vs MEWS {row['median_hours_before_mews_cross']}h   "
              f"false alarms {row['false_alarm_rate']:.0%}")
    cc, pv = comp["comm_cost"], comp["privacy"]
    print("\nPRIVACY & COST")
    print(f"  raw patient records transferred : {cc['raw_patient_records_transferred']}")
    print(f"  model bytes (both directions)   : {cc['bytes_total_bidirectional']:,}")
    print(f"  updates HMAC-signed/verified    : {pv['hmac_updates_verified']} "
          f"(rejected {pv['hmac_updates_rejected']})")
    print(f"  differential privacy            : "
          f"{'enabled, ' + str(pv['epsilon_delta']) if pv['dp_enabled'] else 'disabled (run with --dp-sigma)'}")
    print("=" * 74)
    print(f"\nPipeline finished in {time.time() - t0:.0f}s.")

    if not args.skip_serve:
        from fedcare.api import serve
        bootstrap = ", ".join(k for k, r in C.API_KEYS.items() if r == "clinician")
        print(f"\nServing dashboard at http://127.0.0.1:{args.port}/  "
              f"(bootstrap key: {bootstrap}; admin/researcher keys are not served "
              f"over HTTP — enter them locally)")
        serve(port=args.port)


if __name__ == "__main__":
    main()
