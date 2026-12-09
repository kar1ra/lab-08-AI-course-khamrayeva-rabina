"""Versioned JSON checkpoint reading and atomic writing."""

import json
import os
import tempfile
from pathlib import Path

FORMAT_VERSION = 1


class CheckpointError(ValueError):
    """Raised when a checkpoint is missing, damaged, or unsupported."""


def write_checkpoint(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(data)
    payload["format_version"] = FORMAT_VERSION
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, separators=(",", ":"), allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def read_checkpoint(path):
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            data = json.load(stream)
    except FileNotFoundError as exc:
        raise CheckpointError(f"checkpoint not found: {path}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise CheckpointError(f"cannot read checkpoint: {exc}") from exc
    if not isinstance(data, dict):
        raise CheckpointError("checkpoint must contain a JSON object")
    if data.get("format_version") != FORMAT_VERSION:
        raise CheckpointError("unsupported checkpoint format version")
    return data
