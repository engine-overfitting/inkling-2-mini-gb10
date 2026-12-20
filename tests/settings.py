"""Check that the Rust worker and the CUDA code do not read one setting for different things."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Names that both sides read on purpose, with the reason. Every other name
# read in runtime/src must not be read in runtime/cuda, and the reverse.
SHARED = {
    # The CUDA code builds and reads the far view of distant tiles; the
    # worker applies the sixth-row cutoff only when that view is in use.
    "GB10_FAR": "far view on: CUDA reads distant tiles through it, Rust gates the sixth-row cutoff on it",
}

NAME = r"GB10_[A-Z0-9_]+"
LITERAL = re.compile(r'"(' + NAME + r')"')


def literals(paths):
    names = {}
    for path in paths:
        for number, line in enumerate(path.read_text().splitlines(), 1):
            for name in LITERAL.findall(line):
                names.setdefault(name, []).append(f"{path.relative_to(ROOT)}:{number}")
    return names


def rust():
    return literals(sorted((ROOT / "runtime/src").rglob("*.rs")))


def cuda():
    folder = ROOT / "runtime/cuda"
    return literals(sorted(p for p in folder.iterdir() if p.suffix in {".cu", ".cuh", ".h"}))


def launcher():
    """Names that the scripts, tools and chat client read or set, for the listing."""
    expansion = re.compile(r"\$\{?(" + NAME + r")|os\.environ(?:\.get)?[\[(]\s*['\"](" + NAME + r")|getenv\(\s*['\"](" + NAME + r")")
    names = set()
    for folder in ("scripts", "tools", "chat"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.is_file() and path.suffix in {"", ".sh", ".py"}:
                try:
                    text = path.read_text()
                except UnicodeDecodeError:
                    continue
                for match in expansion.findall(text):
                    names.update(n for n in match if n)
    return names


class Settings(unittest.TestCase):
    def test_no_name_is_read_by_both_sides_by_accident(self):
        a, b = rust(), cuda()
        both = sorted(set(a) & set(b) - set(SHARED))
        report = "\n".join(f"{n}: Rust {', '.join(a[n])}; CUDA {', '.join(b[n])}" for n in both)
        self.assertFalse(both, "settings read by both the Rust worker and the CUDA code:\n" + report)

    def test_shared_names_are_still_shared(self):
        a, b = rust(), cuda()
        for name in SHARED:
            self.assertIn(name, a, f"{name} is no longer read by the Rust worker")
            self.assertIn(name, b, f"{name} is no longer read by the CUDA code")

    def test_scanners_find_known_readers(self):
        self.assertIn("GB10_THRESHOLD", rust())
        self.assertIn("GB10_EARLY", cuda())
        self.assertIn("GB10_PROFILE", launcher())


if __name__ == "__main__":
    unittest.main()
