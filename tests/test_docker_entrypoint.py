"""Tests for scripts/docker_entrypoint.py — the container CMD.

The entrypoint decides whether a freshly deployed container has a model to
serve or has to train first, so its two failure modes matter:

  * it must not claim "ready" when a path `State._load_unlocked` needs is
    absent;
  * it must not silently start a training run when the operator asked it not
    to (`--no-train`), which inside a container would look like a hung boot.

Both are checked against a temp directory, so these tests never touch the real
`data/` or `artifacts/` and never load a model.

Run with:  pytest -q
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "docker_entrypoint.py"
_spec = importlib.util.spec_from_file_location("docker_entrypoint", _SCRIPT)
entrypoint = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(entrypoint)

# Exactly what State._load_unlocked in api.py reads: three datasets, three
# local checkpoints, the federated and centralized checkpoints, and
# comparison.json (which owns the alert thresholds).
EXPECTED = {
    "data/hospital_a/windows.npz",
    "data/hospital_b/windows.npz",
    "data/hospital_c/windows.npz",
    "artifacts/global_model.pt",
    "artifacts/centralized_model.pt",
    "artifacts/comparison.json",
    "artifacts/local_model_hospital_a.pt",
    "artifacts/local_model_hospital_b.pt",
    "artifacts/local_model_hospital_c.pt",
}


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """Point the entrypoint's data/artifact roots at an empty temp dir."""
    monkeypatch.setattr(entrypoint.C, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(entrypoint.C, "ARTIFACT_DIR", tmp_path / "artifacts")
    return tmp_path


def _fill(root: Path) -> None:
    for _label, path in entrypoint.required_paths():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()


def _run_main(args: list[str]) -> int:
    """Call main() the way the image CMD does; return its exit code."""
    argv, sys.argv = sys.argv, ["docker_entrypoint.py", *args]
    try:
        entrypoint.main()
    except SystemExit as exc:            # main() exits explicitly
        return int(exc.code or 0)
    finally:
        sys.argv = argv
    return 0


def test_required_paths_match_what_the_api_loads(sandbox):
    """The readiness list must cover every file State._load_unlocked reads."""
    assert {label for label, _ in entrypoint.required_paths()} == EXPECTED


def test_check_exits_zero_when_everything_is_present(sandbox, capsys):
    _fill(sandbox)
    assert entrypoint.missing() == []
    assert _run_main(["--check"]) == 0
    assert "ready" in capsys.readouterr().out


def test_check_exits_one_when_paths_are_missing(sandbox, capsys):
    """A bare clone has no data/ and no artifacts/ — --check must say so."""
    assert set(entrypoint.missing()) == EXPECTED
    assert _run_main(["--check"]) == 1
    assert "not ready" in capsys.readouterr().out


def test_no_train_refuses_instead_of_starting_the_pipeline(sandbox, monkeypatch, capsys):
    """--no-train must fail fast: training here would look like a hung boot."""

    def _would_train(*_a, **_k):
        raise AssertionError("the pipeline must not be started with --no-train")

    monkeypatch.setattr(entrypoint.subprocess, "call", _would_train)

    assert _run_main(["--no-train"]) == 1
    err = capsys.readouterr().err
    assert "--no-train" in err
    assert "run_demo.py" in err          # tells the operator what to run instead


def test_secret_warning_names_both_demo_credential_bugs(sandbox, monkeypatch, capsys):
    """Running on the shipped demo credentials must not be silent."""
    monkeypatch.delenv("FEDCARE_HMAC_SECRET", raising=False)
    monkeypatch.delenv("FEDCARE_API_KEYS", raising=False)

    entrypoint.check_secrets()

    err = capsys.readouterr().err
    assert "WARNING" in err
    assert "FEDCARE_HMAC_SECRET" in err
    assert "FEDCARE_API_KEYS" in err
    assert entrypoint.DEMO_HMAC_SECRET in err


def test_check_secrets_is_quiet_when_both_are_set(sandbox, monkeypatch, capsys):
    monkeypatch.setenv("FEDCARE_HMAC_SECRET", "a" * 32)
    monkeypatch.setenv("FEDCARE_API_KEYS", "fk-clinician-1:clinician")

    entrypoint.check_secrets()

    assert capsys.readouterr().err == ""
