"""Make a single long document reusable without changing prefill chunk boundaries."""

import hashlib
import os
import sys
import time
from array import array
from pathlib import Path

CHUNK = 4096
INTERVAL = 262144


def checkpoint_key(binary):
    # Reuse only with the same worker, model file and execution settings.
    # File metadata is for invalidation. Run scripts/verify-model for integrity.
    with Path(binary).open("rb") as f:
        key = hashlib.file_digest(f, "sha256")
    model = Path(os.environ["INKLING_SNAPSHOT"]) / "model-00001-of-00001.safetensors"
    record = model.stat()
    key.update(f"{model.resolve()}\0{record.st_size}\0{record.st_mtime_ns}\0".encode())
    watch = {"GB10_START_C", "GB10_WARM_C", "GB10_INTERVAL", "GB10_MONITOR", "GB10_INTERACTIVE"}
    for name, value in sorted(os.environ.items()):
        if name.startswith("GB10_") and name not in watch:
            key.update(f"{name}={value}\0".encode())
    return key


def checkpoints(root, ids, key, interval):
    # Each image also stores the next token as the pending anchor.
    if interval < CHUNK or interval % CHUNK:
        raise ValueError("checkpoint interval must be a positive multiple of 4096")
    paths = {}
    digest = key.copy()
    for rows in range(interval, len(ids), interval):
        digest.update(array("i", ids[rows - interval : rows]))
        name = digest.copy()
        name.update(array("i", [ids[rows]]))
        paths[rows] = root / f"prefix-{rows}-{name.hexdigest()[:32]}.img"
    return paths


def prepare(session, ids, *, directory=None, interval=INTERVAL, quiet=False):
    """On a new session, fill all but one row and mark the complete prompt."""
    if not 1 < len(ids) < session.capacity:
        raise ValueError(f"document needs {len(ids):,} tokens, leave room below {session.capacity:,}")

    def note(text):
        if not quiet:
            print(f"[{text}]", file=sys.stderr, flush=True)

    end = len(ids) - 1
    paths = {}
    if directory is not None:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        paths = checkpoints(directory, ids, checkpoint_key(session.binary), interval)
    row = max((r for r, path in paths.items() if path.exists()), default=0)
    if row:
        note(f"loading {paths[row]}")
        session.load(paths[row])
        if session.history != ids[: row + 1]:
            raise ValueError("checkpoint tokens disagree with the document")
    else:
        session.clear()
    start = last = time.monotonic()
    initial = row
    if end > CHUNK:
        note(f"document {len(ids):,} tokens, reusing {row:,} rows")
    while row < end:
        row = min(end, row + CHUNK)
        pending = ids[len(session.history) : row + 1]
        session.append(pending)
        session.history.extend(pending)
        session.command("flush")
        now = time.monotonic()
        if end > CHUNK and (now - last >= 5 or row == end or row in paths):
            rate = (row - initial) / max(now - start, 1e-6)
            note(f"read {row:,} / {end:,} rows, {rate:,.0f} tok/s including saves, {now - start:.1f} s")
            last = now
        if row in paths:
            note(f"saving {paths[row]}")
            session.store(paths[row])
    session.mark()
