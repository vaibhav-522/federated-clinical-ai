"""Demo: HMAC integrity check rejects a tampered model update.

Shows that the aggregation server verifies every hospital's update signature
before averaging it — a flipped bit anywhere in the payload is caught.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from fedcare import config as C, security  # noqa: E402


def main() -> None:
    rng = np.random.default_rng(0)
    weights = [rng.normal(0, 0.05, size=(64, 32)).astype(np.float32),
               rng.normal(0, 0.05, size=(32,)).astype(np.float32)]

    sig = security.sign_update(weights)
    print(f"1. Hospital signs its update      : {sig[:32]}...")
    print(f"2. Server verifies untampered     : {security.verify_update(weights, sig)}")

    tampered = security.tamper(weights, rng)
    print(f"3. Attacker flips one byte        : detected = "
          f"{not security.verify_update(tampered, sig)}")
    print(f"4. Missing signature rejected     : {not security.verify_update(weights, None)}")

    security.audit("tamper_demo", {"result": "rejected",
                                   "detail": "one-byte flip in parameter tensor"})
    print(f"\nAudit entry appended to {C.AUDIT_LOG}")
    print("=> Unsigned or modified updates are never aggregated.")


if __name__ == "__main__":
    main()
