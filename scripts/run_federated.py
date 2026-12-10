"""Run federated training across the three hospitals with Flower (FedAvg)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fedcare import config as C  # noqa: E402
from fedcare.federated import run_federated  # noqa: E402
from fedcare.security import zcdp_epsilon  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rounds", type=int, default=C.FL_ROUNDS)
    ap.add_argument("--local-epochs", type=int, default=C.FL_LOCAL_EPOCHS)
    ap.add_argument("--dp-sigma", type=float, default=C.DP_SIGMA,
                    help="Gaussian noise multiplier; 0 disables differential privacy")
    ap.add_argument("--port", type=int, default=C.FL_SERVER_PORT)
    args = ap.parse_args()

    print(f"Federated training: {len(C.HOSPITAL_IDS)} hospitals, {args.rounds} rounds, "
          f"dp_sigma={args.dp_sigma} (raw patient data never leaves a hospital)\n")
    hist = run_federated(rounds=args.rounds, local_epochs=args.local_epochs,
                         dp_sigma=args.dp_sigma, port=args.port)

    print(f"\nRounds completed : {len(hist['bytes_per_round'])}")
    print(f"Bytes uploaded   : {sum(hist['bytes_per_round']):,}")
    print(f"HMAC verified    : {sum(1 for v in hist['verifications'] if v['verified'])}"
          f" / rejected {sum(1 for v in hist['verifications'] if not v['verified'])}")
    if args.dp_sigma > 0:
        print(f"DP (eps, delta)  : ({zcdp_epsilon(args.dp_sigma, args.rounds):.3f}, {C.DP_DELTA})")
    print(f"Artifacts        : {C.ARTIFACT_DIR / 'global_model.pt'}")


if __name__ == "__main__":
    main()
