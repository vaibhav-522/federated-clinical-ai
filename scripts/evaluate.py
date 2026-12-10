"""Build comparison.json: local vs federated vs centralized + lead-time + comm + privacy.

Trains the centralized oracle first if its checkpoint is missing.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fedcare import config as C  # noqa: E402
from fedcare.dataset import load_all_hospitals  # noqa: E402
from fedcare.evaluate import run_evaluation, train_centralized  # noqa: E402


def main() -> None:
    data = load_all_hospitals()
    if not (C.ARTIFACT_DIR / "centralized_model.pt").exists():
        train_centralized(data, epochs=C.FINAL_EPOCHS, log=print)
    comp = run_evaluation(data, log=print)

    print("\n=== Pooled test performance ===")
    for regime in ("local", "federated", "centralized"):
        m = comp["pooled"][regime]
        print(f"  {regime:14s} AUROC={m['auroc']:.3f}  AUPRC={m['auprc']:.3f}  "
              f"Brier={m['brier']:.3f}")
    print("\n=== Early-warning lead time (pooled) ===")
    for row in comp["lead_time_pooled"]:
        print(f"  {row['regime']:14s} caught_before_event={row['caught_before_event']:.0%}  "
              f"median_lead_vs_MEWS={row['median_hours_before_mews_cross']}h  "
              f"alert_before_MEWS={row['pct_alerting_before_mews']}  "
              f"false_alarm_rate={row['false_alarm_rate']}")
    print(f"\nCommunication: {comp['comm_cost']['bytes_total_bidirectional']:,} bytes "
          f"bidirectional, raw records transferred: "
          f"{comp['comm_cost']['raw_patient_records_transferred']}")


if __name__ == "__main__":
    main()
