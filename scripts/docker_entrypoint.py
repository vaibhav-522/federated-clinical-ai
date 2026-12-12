"""Container entrypoint: make sure the artifacts exist, then serve.

Plain Python with no container-specific imports, so the exact code path an
image runs can be exercised on any machine — which is how it was verified,
since no container runtime exists on the machine this project was developed
on:

    python scripts/docker_entrypoint.py --check        # report state, exit
    python scripts/docker_entrypoint.py --no-train     # fail if untrained
    python scripts/docker_entrypoint.py --host 0.0.0.0 # what the image CMD runs

In order, it:

 1. warns on stderr if the shipped demo HMAC secret or demo API keys are in
    use (they are public in the source, so "demo credentials" on an exposed
    port means "no credentials");
  2. runs `scripts/run_demo.py --skip-serve` when data/ or artifacts/ are
    missing — a bare `git clone` has neither, because both are gitignored;
  3. hands over to `fedcare.api.serve`.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fedcare import config as C  # noqa: E402  (lightweight: os + pathlib only)

DEMO_HMAC_SECRET = "fedcare-demo-hmac-secret"
DEMO_API_KEYS = ("fk-clinician-000", "fk-researcher-000", "fk-admin-000")


def required_paths() -> list[tuple[str, Path]]:
    """Everything the dashboard's first API request needs on disk.

    Mirrors `State._load_unlocked` in api.py: three datasets, three local
    checkpoints, the federated and centralized checkpoints, and
    comparison.json (which owns the alert thresholds).
    """
    paths: list[tuple[str, Path]] = [
        (f"data/{h}/windows.npz", C.DATA_DIR / h / "windows.npz") for h in C.HOSPITAL_IDS
    ]
    paths += [
        ("artifacts/global_model.pt", C.ARTIFACT_DIR / "global_model.pt"),
        ("artifacts/centralized_model.pt", C.ARTIFACT_DIR / "centralized_model.pt"),
        ("artifacts/comparison.json", C.ARTIFACT_DIR / "comparison.json"),
    ]
    paths += [
        (f"artifacts/local_model_{h}.pt", C.ARTIFACT_DIR / f"local_model_{h}.pt")
        for h in C.HOSPITAL_IDS
    ]
    return paths


def missing() -> list[str]:
    return [label for label, p in required_paths() if not p.exists()]


def check_secrets() -> None:
    """Refuse to start *quietly* on the shipped demo credentials."""
    problems: list[str] = []
    if os.environ.get("FEDCARE_HMAC_SECRET", DEMO_HMAC_SECRET) == DEMO_HMAC_SECRET:
        problems.append(
            "FEDCARE_HMAC_SECRET is unset or still the shipped demo value "
            f"({DEMO_HMAC_SECRET!r}) - anyone who has read the source can forge "
            "signed hospital updates"
        )
    if not os.environ.get("FEDCARE_API_KEYS", "").strip():
        problems.append(
            "FEDCARE_API_KEYS is unset - the demo keys "
            f"({', '.join(DEMO_API_KEYS)}) are in the public source"
        )
    if not problems:
        return
    # ASCII only below: this text goes to stderr, and a non-UTF-8 Windows
    # console would raise (or mangle) on anything outside its codepage.
    bar = "!" * 72
    print(bar, file=sys.stderr)
    print("WARNING: starting with public demo credentials.", file=sys.stderr)
    for p in problems:
        print(f"  - {p}", file=sys.stderr)
    print("", file=sys.stderr)
    print("Set both before this port is reachable by anyone else:", file=sys.stderr)
    print("  FEDCARE_HMAC_SECRET="
          "$(python -c 'import secrets;print(secrets.token_hex(32))')", file=sys.stderr)
    print("  FEDCARE_API_KEYS=fk-clinician-1:clinician,fk-admin-1:admin", file=sys.stderr)
    print("  (at least one 'clinician' key is required - the dashboard loads it", file=sys.stderr)
    print("   from GET /api/keys on startup)", file=sys.stderr)
    print(bar, file=sys.stderr)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--check", action="store_true",
                    help="report readiness and exit; never trains, never serves")
    ap.add_argument("--no-train", action="store_true",
                    help="fail when artifacts are missing instead of training")
    ap.add_argument("--force", action="store_true",
                    help="rebuild data and models even if present (slow)")
    args = ap.parse_args()

    absent = missing()

    if args.check:
        for label, path in required_paths():
            print(f"  {'OK  ' if path.exists() else 'MISS'}  {label}")
        print("ready" if not absent else f"not ready: {len(absent)} path(s) missing")
        sys.exit(0 if not absent else 1)

    check_secrets()

    if absent or args.force:
        if args.no_train:
            print(f"error: missing {absent or '--force given'} and --no-train was set",
                  file=sys.stderr)
            print("hint: run `python scripts/run_demo.py --skip-serve` first, "
                  "or drop the flag to train now", file=sys.stderr)
            sys.exit(1)
        why = "artifacts/data missing (fresh clone?)" if absent else "--force"
        print(f"=== first boot: {why}", flush=True)
        print(f"=== running scripts/run_demo.py --skip-serve "
              f"({absent[0] if absent else 'all stages'}) ...", flush=True)
        cmd = [sys.executable, str(ROOT / "scripts" / "run_demo.py"), "--skip-serve"]
        if args.force:
            cmd.append("--force")
        code = subprocess.call(cmd, cwd=ROOT)
        if code != 0:
            print(f"error: pipeline exited with {code}; not starting the server",
                  file=sys.stderr)
            sys.exit(code)
        still = missing()
        if still:
            print(f"error: pipeline finished but {still} still missing", file=sys.stderr)
            sys.exit(1)

    from fedcare.api import serve

    print(f"FedCare dashboard: http://{args.host}:{args.port}/", flush=True)
    print("  bootstrap key: fk-clinician-000 (or the first clinician key in "
          "FEDCARE_API_KEYS) — admin/researcher keys are never served over HTTP",
          flush=True)
    serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
