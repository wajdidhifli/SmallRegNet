"""Content provenance and fail-closed artifact writing."""
import hashlib
import json
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_once(path, text):
    """Allow deterministic replay; refuse silent replacement of changed artifacts."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != text:
            raise FileExistsError(f'Changed artifact requires a new version: {path}')
        return
    with path.open('x') as handle:
        handle.write(text)


def json_once(path, value):
    write_once(path, json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
