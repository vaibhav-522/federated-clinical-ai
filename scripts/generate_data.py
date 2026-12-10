"""Generate the three simulated hospital datasets (synthetic, de-identified)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fedcare import config as C  # noqa: E402
from fedcare.synthetic import generate_all  # noqa: E402


def main() -> None:
    metas = generate_all()
    print(f"Generated synthetic data under {C.DATA_DIR}\n")
    for hid, m in metas.items():
        n_pos = int(round(m["positive_rate"] * m["n_windows"]))
        print(f"  {C.HOSPITAL_LABELS[hid]:12s} patients={len(m['patients']):4d}  "
              f"windows={m['n_windows']:5d}  positive={n_pos:4d} ({m['positive_rate']:.1%})  "
              f"lab interval={m['params']['lab_interval']:.0f}h  "
              f"event rate={m['params']['event_prob']:.0%}")
    print("\nNo raw data ever leaves these per-hospital directories.")


if __name__ == "__main__":
    main()
