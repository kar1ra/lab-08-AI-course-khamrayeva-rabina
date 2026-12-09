import json
import subprocess
import sys


def run(*args):
    return subprocess.run(
        [sys.executable, "-m", "shoplearn", *map(str, args)],
        text=True, capture_output=True,
    )


def test_train_and_evaluate_cli(tmp_path):
    checkpoint = tmp_path / "model.json"
    trained = run("train", "--fee", 200, "--days", 25, "--seed", 4, "--out", checkpoint)
    assert trained.returncode == 0, trained.stderr
    evaluated = run("evaluate", checkpoint)
    assert evaluated.returncode == 0, evaluated.stderr
    result = json.loads(evaluated.stdout)
    assert result["days_trained"] == 25
    assert len(result["policy"]) == 11
    assert len(result["q_sha256"]) == 64


def test_bad_checkpoint_has_no_traceback(tmp_path):
    result = run("evaluate", tmp_path / "missing.json")
    assert result.returncode != 0
    assert "Traceback" not in result.stderr


def test_truncated_checkpoint_is_reported_without_traceback(tmp_path):
    broken = tmp_path / "broken.json"
    broken.write_text('{"format_version":', encoding="utf-8")
    result = run("evaluate", broken)
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
    assert "error:" in result.stderr
