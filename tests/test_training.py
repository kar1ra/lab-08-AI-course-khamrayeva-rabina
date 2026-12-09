import json
import numpy as np

from shoplearn.training import train
from shoplearn.checkpoint import read_checkpoint


def test_split_training_matches_one_session(tmp_path):
    one = tmp_path / "one.json"
    first = tmp_path / "first.json"
    split = tmp_path / "split.json"

    train(200, 500, 17, one)
    train(200, 173, 17, first)
    train(200, 327, 17, split, resume=first)

    a = read_checkpoint(one)
    b = read_checkpoint(split)
    assert a["q"] == b["q"]
    assert a["visits"] == b["visits"]
    assert a["environment"] == b["environment"]
    assert a["agent_rng"] == b["agent_rng"]
    assert a["days_trained"] == b["days_trained"] == 500


def test_resume_rejects_changed_fee(tmp_path):
    checkpoint = tmp_path / "saved.json"
    train(100, 10, 3, checkpoint)
    try:
        train(101, 10, 3, tmp_path / "other.json", resume=checkpoint)
    except ValueError as exc:
        assert "fee or seed" in str(exc)
    else:
        raise AssertionError("expected mismatch error")
    assert not (tmp_path / "other.json").exists()
