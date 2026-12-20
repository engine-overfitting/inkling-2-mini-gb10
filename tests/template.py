"""Optionally compare the text codec with the checkpoint's Jinja template.

Run in a separate environment with Jinja2 and tokenizers. The model's
generation tags identify spans for training. Keep their contents verbatim.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chat"))
from inkling import Codec

TEMPLATE = "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"


def compile_template(directory):
    source = (directory / "chat_template.jinja").read_bytes()
    if hashlib.sha256(source).hexdigest() != TEMPLATE:
        raise ValueError("use the chat_template.jinja at the measured checkpoint revision")
    raw = (
        source.decode()
        .replace("{%- generation -%}", "{%- if true -%}")
        .replace("{%- endgeneration -%}", "{%- endif -%}")
    )
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

    def reject(message):
        raise ValueError(message)

    def tojson(item, **kwargs):
        return json.dumps(item, ensure_ascii=False, **kwargs)

    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = reject
    return env.from_string(raw)


def samples():
    msg = dict(role="user", content="春天 🌱\nA note with tabs\t and a blank line.\n\n42")
    system = dict(role="system", content="Use plain text.")
    yield "empty", dict(messages=[])
    yield "system", dict(messages=[system])
    yield "user", dict(messages=[msg])
    yield (
        "parts",
        dict(
            messages=[
                dict(
                    role="user",
                    content=[
                        "a",
                        dict(type="input_text", text="世界"),
                        dict(text="🇹🇼"),
                        dict(type="text", text="  "),
                    ],
                )
            ]
        ),
    )
    for i in (0, 1, 2):
        yield (
            f"dialog-{i}",
            dict(
                messages=[
                    system,
                    msg,
                    dict(
                        role="assistant",
                        name="A" if i == 1 else "",
                        content="Two." if i else "",
                        reasoning_content="1+1" if i < 2 else "",
                    ),
                    msg,
                ]
            ),
        )
    tool = dict(
        type="function",
        function=dict(
            name="find",
            description="Find <a> & b",
            parameters=dict(type="object", properties=dict(z=dict(type="string"), a=dict(type="integer"))),
        ),
    )
    yield "tools", dict(messages=[system, msg], tools=[tool])
    for i, args in enumerate(
        [
            {},
            dict(z="ä", a=3),
            dict(query={"z": [1, "a"], "a": False}, A=None),
            {"a": [dict(z=1, x=2)], "escape": '\\\n\n"'},
            {"emoji": "😅", "数字": 42},
        ]
    ):
        call = dict(id="one", type="function", function=dict(name="find", arguments=args))
        reply = dict(role="assistant", content=None, reasoning_content="Read", tool_calls=[call])
        yield (
            f"invoke-{i}",
            dict(
                messages=[msg, reply, dict(role="tool", tool_call_id="one", content="13°"), msg],
                tools=[tool],
            ),
        )
    # Exercise long text and the exact-prefix fast path in Codec.encode.
    text = "藍色\n" + ("One café, #4.\nÉté\nA cat\r\n" * 900)
    for i in range(4):
        yield f"long-{i}", dict(messages=[system, dict(role="user", content=text + f"Q{i}: 🦆")])


def main():
    path = Path(os.environ["INKLING_SNAPSHOT"])
    template = compile_template(path)
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    codec = Codec(path)
    count = total = 0
    mismatches = []
    for name, body in samples():
        for effort in (None, "none", "minimal", "low", "medium", "high", "xhigh", "max", 0.45):
            args = dict(body, reasoning_effort=effort)
            text = template.render(**args)
            expected = tokenizer.encode(text, add_special_tokens=False).ids
            actual = codec.render(args)
            count += 1
            total += len(expected)
            if actual != expected:
                start = next(
                    (i for i, (x, y) in enumerate(zip(actual, expected, strict=False)) if x != y),
                    min(len(actual), len(expected)),
                )
                mismatches.append(
                    (name, effort, start, actual[start : start + 6], expected[start : start + 6])
                )
    print(f"Checked {count} complete prompts ({total:,} token IDs), {len(mismatches)} mismatches")
    if mismatches:
        for row in mismatches[:12]:
            print(row)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
