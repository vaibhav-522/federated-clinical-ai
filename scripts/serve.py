"""Serve the FedCare API + doctor dashboard (http://127.0.0.1:8000)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    from fedcare.api import serve
    print(f"Dashboard: http://{args.host}:{args.port}/  "
          f"(API keys: fk-clinician-000 / fk-researcher-000 / fk-admin-000)")
    serve(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
