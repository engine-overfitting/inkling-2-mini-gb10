"""Send Ctrl-C through the actual launcher. This test acquires its own GPU hold."""

import os
import signal
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
args = [
    "scripts/inkling",
    "chat",
    "-i",
    "-t",
    "0",
    "--effort",
    "none",
    "--show-reasoning",
    "Please write a long explanation of how to learn a language. Include 200 specific examples.",
]
p = subprocess.Popen(
    args,
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    cwd=root,
    env={**os.environ, "GB10_CAP": "16384"},
)
try:
    # The first display byte comes from the actual reply. Startup messages
    # use stderr, so the stop cannot race model loading.
    first = p.stdout.read(1)
    if not first:
        raise RuntimeError(p.stderr.read().decode())
    p.send_signal(signal.SIGINT)
    out, err = p.communicate(b"/stats\nSay hello in two words.\n/quit\n", timeout=60)
    print((first + out).decode())
    print(err.decode())
    if p.returncode or b"[stopped]" not in err or b"/ 16384 tokens" not in err or out.count(b"> ") < 3:
        raise RuntimeError(f"worker interrupted or out of sync, status={p.returncode}")
finally:
    if p.poll() is None:
        p.terminate()
        p.wait(timeout=10)
