"""Train one local model per hospital (baseline: no federation)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fedcare import config as C  # noqa: E402
from fedcare.dataset import load_all_hospitals  # noqa: E402
from fedcare.evaluate import train_local_models  # noqa: E402


def main() -> None:
    data = load_all_hospitals()
    results = train_local_models(data, epochs=C.FINAL_EPOCHS, log=print)
    print("\nLocal-only test performance (each model sees only its own hospital):")
    for hid, r in results.items():
        m = r["test_metrics"]
        print(f"  {C.HOSPITAL_LABELS[hid]:12s} AUROC={m['auroc']:.3f}  "
              f"AUPRC={m['auprc']:.3f}  threshold={r['threshold']:.3f}")


if __name__ == "__main__":
    main()
