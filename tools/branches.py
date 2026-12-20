"""Ablate automatic checkpoint selection with identical wire token lists."""

import hashlib
import json
import struct
import sys
import threading
import time
import urllib.request
from http.server import HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chat"))
from inkling import Session
from server import Handler
from speedbench.longdoc import document


class Comparison(Session):
    """Retain the verified IDs, including any that produce no text event."""

    mode = "message"

    def stream(self, *args, **kwargs):
        self.observed = []
        for token in super().stream(*args, **kwargs):
            self.observed.append(token)
            yield token

    def sync(self, ids, *, auto_mark=True, boundary=0):
        if self.mode == "tail":
            boundary = 0
        return super().sync(ids, auto_mark=auto_mark, boundary=boundary)


def workload():
    doc = document(100000, seed=246329, salt="gb10-separate")
    for j, subject in enumerate(["names", "places", "dates", "quantities"]):
        choices = "\n".join(
            f"{i + 1}. Find a passage concerning {topic} and copy a sentence."
            for i, topic in enumerate(
                [
                    "work",
                    "arts",
                    "the history of the area",
                    "transportation",
                    "health",
                    "a project",
                    "education",
                    "technology",
                    "wildlife",
                ]
                * 7
            )
        )
        query = (
            f"Look for {subject} in the document. Choose the best matching task from this list.\n{choices}"
        )
        yield dict(
            messages=[dict(role="user", content=doc), dict(role="user", content=query)],
            max_tokens=8,
            temperature=0,
            reasoning_effort="none",
            seed=4400 + j,
            stream=True,
            stream_options=dict(include_usage=True),
        )


def run(service):
    url = f"http://127.0.0.1:{service.server_port}/v1/chat/completions"
    s = service.session
    local = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    prompts = []
    for mode in ("tail", "message"):
        s.clear()
        s.mode = mode
        for i, payload in enumerate(workload()):
            q = urllib.request.Request(
                url, json.dumps(payload).encode(), {"Content-Type": "application/json"}
            )
            t = time.perf_counter()
            first = usage = None
            with local.open(q, timeout=120) as reply:
                for line in reply:
                    if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                        continue
                    r = json.loads(line[6:])
                    if r.get("usage"):
                        usage = r["usage"]
                    if first is None and r.get("choices"):
                        part = r["choices"][0].get("delta", {})
                        if part.get("reasoning_content") or part.get("content"):
                            first = time.perf_counter() - t
            elapsed = time.perf_counter() - t
            ids, boundary = s.codec.render_split(payload)
            if mode == "tail":
                prompts.append(ids)
            elif prompts[i] != ids:
                raise ValueError("the two arms received different token sequences")
            cached = usage["prompt_tokens_details"]["cached_tokens"]
            assert cached == boundary - 1 if mode == "message" and i > 0 else cached == 0
            assert usage["prompt_tokens"] == len(ids) and len(ids) - boundary > 512
            assert first and 0 < usage["completion_tokens"] <= 8
            assert len(s.observed) == usage["completion_tokens"]
            print(
                json.dumps(
                    dict(
                        mode=mode,
                        index=i,
                        boundary=boundary,
                        prompt=len(ids),
                        cached=cached,
                        output=hashlib.sha256(struct.pack(f"<{len(s.observed)}i", *s.observed)).hexdigest(),
                        sha=hashlib.sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest(),
                        first_s=first,
                        total_s=elapsed,
                        returned=usage["completion_tokens"],
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    with HTTPServer(("127.0.0.1", 0), Handler) as service:
        service.session = Comparison()
        worker = threading.Thread(target=service.serve_forever, daemon=True)
        worker.start()
        try:
            run(service)
        finally:
            service.shutdown()
            worker.join()
            service.session.close()
