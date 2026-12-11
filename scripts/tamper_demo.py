"""Demo: HMAC integrity check rejects tampered, replayed and re-attributed updates.

Shows that the aggregation server verifies every hospital's update signature
before averaging it:
  * a flipped bit anywhere in the payload is caught;
  * a signature captured in an earlier round is rejected (round binding);
  * an update captured from one hospital is rejected when resubmitted as
    another hospital's (sender binding + per-hospital keys).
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

    hospital = "hospital_a"
    round_idx, n_train = 4, 512
    key = security.hospital_secret(hospital)

    sig = security.sign_update(weights, key, round_idx=round_idx,
                               sender=hospital, num_examples=n_train)
    print(f"1. Hospital signs its update      : {sig[:32]}...")
    print(f"2. Server verifies untampered     : "
          f"{security.verify_update(weights, sig, key, round_idx=round_idx, sender=hospital, num_examples=n_train)}")

    tampered = security.tamper(weights, rng)
    print(f"3. Attacker flips one byte        : detected = "
          f"{not security.verify_update(tampered, sig, key, round_idx=round_idx, sender=hospital, num_examples=n_train)}")
    print(f"4. Missing signature rejected     : "
          f"{not security.verify_update(weights, None, key, round_idx=round_idx, sender=hospital, num_examples=n_train)}")
    print(f"5. Replay into a later round     : rejected = "
          f"{not security.verify_update(weights, sig, key, round_idx=round_idx + 1, sender=hospital, num_examples=n_train)}")
    print(f"6. Re-attributed to hospital B   : rejected = "
          f"{not security.verify_update(weights, sig, security.hospital_secret('hospital_b'), round_idx=round_idx, sender='hospital_b', num_examples=n_train)}")
    print(f"7. Inflated sample count         : rejected = "
          f"{not security.verify_update(weights, sig, key, round_idx=round_idx, sender=hospital, num_examples=n_train * 10)}")

    security.audit("tamper_demo", {"result": "rejected",
                                   "detail": "one-byte flip, replay, re-attribution and count inflation"})
    print(f"\nAudit entry appended to {C.AUDIT_LOG}")
    print("=> Unsigned, modified, replayed or re-attributed updates are never aggregated.")
    print("=> NOTE: this protects the transport, not a malicious client that holds")
    print("         its own valid key — see README 'Limitations'.")


if __name__ == "__main__":
    main()
