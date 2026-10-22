"""Diagnostic CLI limits and selection; no SQL execution."""
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "diagnose_bird_failures", Path(__file__).resolve().parents[1]
    / "scripts/diagnose_bird_failures.py")
diagnose = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnose)


def test_default_timeout_and_explicit_extended_timeout():
    assert diagnose.parse_args(["--run", "unused"]).timeout == 30
    args = diagnose.parse_args(["--run", "unused", "--timeout", "1000",
                                "--sample-id", "mini_dev_701"])
    assert args.timeout == 1000
    assert args.sample_id == ["mini_dev_701"]


@pytest.mark.parametrize("timeout", ["0", "-1", "1001", "nan", "inf"])
def test_invalid_timeout_is_rejected(timeout):
    with pytest.raises(SystemExit):
        diagnose.parse_args(["--run", "unused", "--timeout", timeout])


def test_select_one_failure_retains_original_record():
    rows = [{"sample_id": "mini_dev_701"}, {"sample_id": "mini_dev_518"}]
    assert diagnose.select_failures(rows, None) is rows
    selected = diagnose.select_failures(rows, ["mini_dev_701"])
    assert len(selected) == 1
    assert selected[0] is rows[0]
    with pytest.raises(ValueError, match="not failures"):
        diagnose.select_failures(rows, ["unknown"])
    with pytest.raises(ValueError, match="Duplicate"):
        diagnose.select_failures(rows, ["mini_dev_701", "mini_dev_701"])
