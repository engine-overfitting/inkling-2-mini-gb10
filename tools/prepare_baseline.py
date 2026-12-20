"""Export the pinned RTX 5090 engine as a separate GB10 timing control.

The application never uses these sources. This command writes into a
new directory, with no modification to the checkout it reads.
"""

import argparse
import hashlib
import subprocess
from pathlib import Path

REVISION = "7fffb6443262de443f756115adb6642108edf708"

# The example accepts an image at startup but lacks the save verb.
# Reuse its existing Session::save_image for the large run.
SAVE = r"""            "save" => {
                let [path] = rest else {return Err("save PATH".into());};
                s.save_image(&mut eng, std::path::Path::new(path))?;
                say(format!("OK save len={} ms={:.2}",s.tokens.len(),t.elapsed().as_secs_f64()*1000.));
                Ok(())
            },
"""


def export(repo, output):
    source = subprocess.check_output(["git", "-C", repo, "archive", "--format=tar", REVISION])
    output.mkdir()
    subprocess.run(["tar", "-xf", "-"], input=source, cwd=output, check=True)
    root = output / "runtime"

    def replace(path, old, new):
        text = path.read_text()
        if old not in text:
            raise ValueError(f"missing source pattern in {path}")
        path.write_text(text.replace(old, new))

    build = root / "build.rs"
    replace(build, "x86_64-linux-gnu", "aarch64-linux-gnu")
    ptx = root / "ptx/local_attention_tiles"
    for target in (build, ptx / "merge.ptx", ptx / "split.ptx"):
        replace(target, "sm_120a", "sm_121a")
    loader = root / "src/loader.rs"
    replace(loader, "0o40000; // x86_64 Linux", "0o200000; // aarch64 Linux")
    example = root / "examples/chat_server.rs"
    large = root / "examples/gb10_reference.rs"
    text = example.read_text()
    before = "cfg, modes, fast_kv, image.is_some(), head,"
    anchor = '            "stop" => Ok(()),\n'
    if text.count(before) != 2 or text.count(anchor) != 1:
        raise ValueError("unexpected example source")
    text = text.replace(before, "cfg, modes, fast_kv, true, head,")
    large.write_text(text.replace(anchor, anchor + SAVE))
    for path in (build, loader, ptx / "merge.ptx", ptx / "split.ptx", example, large):
        print(hashlib.sha256(path.read_bytes()).hexdigest(), path.relative_to(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "repo", type=Path, help="local Git checkout of engine-overfitting/inkling-2-mini-rtx5090"
    )
    p.add_argument("output", type=Path, help="new directory for the control")
    args = p.parse_args()
    export(args.repo, args.output)
