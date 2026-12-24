"""Check the public launcher without a device, network or model files."""

import fcntl
import os
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class Profiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)

    def test_waiting_for_single_session(self):
        # The waiting launcher must not probe the device or start its
        # payload. Interrupting it must leave the running owner alone.
        with (self.home / ".inkling-gb10.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with subprocess.Popen(
                [ROOT / "scripts/gpu-run", "false"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env={"HOME": str(self.home), "PATH": os.environ["PATH"]},
                # A background job of a non-interactive shell inherits an
                # ignored SIGINT. Interrupt the launcher as a terminal would.
                preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),
            ) as child:
                try:
                    self.assertTrue(select.select([child.stderr], [], [], 5)[0])
                    self.assertIn("GPU lock", child.stderr.readline())
                    self.assertIsNone(child.poll())
                    child.send_signal(signal.SIGINT)
                    stdout, _ = child.communicate(timeout=5)
                    self.assertEqual(child.returncode, 130)
                    self.assertFalse(stdout)
                finally:
                    if child.poll() is None:
                        child.kill()
            with (self.home / ".inkling-gb10.lock").open("a") as second:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(second, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def run_launcher(self, **options):
        env = {
            "HOME": str(self.home),
            "PATH": os.environ["PATH"],
            "INKLING_SNAPSHOT": str(self.home),
            **options,
        }
        return subprocess.run(
            [ROOT / "scripts/inkling", "settings"], capture_output=True, text=True, env=env, check=True
        )

    def settings(self, **options):
        return dict(line.split("=", 1) for line in self.run_launcher(**options).stdout.splitlines())

    def test_fallback(self):
        self.assertEqual(self.settings()["GB10_WIDTH"], "0")
        (self.home / "mtp.safetensors").touch()
        self.assertEqual(self.settings()["GB10_WIDTH"], "7")
        self.assertEqual(self.settings(GB10_DRAFTER="none")["GB10_WIDTH"], "0")

    def test_invalid_build_options(self):
        for args in [["--no-such-mode"], ["--analysis", "extra"]]:
            run = subprocess.run([ROOT / "scripts/build", *args], capture_output=True)
            self.assertEqual(run.returncode, 2)
            self.assertIn(b"--client-only", run.stderr)

    def test_distribution_launch_plan(self):
        # Record the probe settings without a GPU or a numerical backend.
        for folder in ("scripts", "tools", ".venv/bin"):
            (self.home / folder).mkdir(parents=True)
        for script in ("env.sh", "profile.sh", "compare-replies"):
            shutil.copy2(ROOT / "scripts" / script, self.home / "scripts" / script)
        (self.home / ".venv/bin/python").symlink_to(sys.executable)
        (self.home / "tools/replies.py").write_text("import sys;print(*sys.argv[3:])")
        (self.home / "tools/quality.py").write_text("import sys;print(*sys.argv[2:])")
        worker = self.home / "probe"
        worker.write_text('#!/bin/sh\ntest "$1" = --probe || exit 2\ncat\n')
        worker.chmod(0o700)
        for src in ("image", "records"):
            (self.home / src).touch()
        env = dict(HOME=str(self.home), PATH=os.environ["PATH"], INKLING_BIN=str(worker))
        for mode, expected in (
            ([], ["wide", "noise", "compact", "four"]),
            (["--core"], ["wide", "noise", "overfitting"]),
            (["--sweep"], ["wide", "overfitting", "candidate"]),
        ):
            dest = self.home / expected[-1]
            subprocess.run(
                ["scripts/compare-replies", "image", "records", dest, *mode, "--replay"],
                cwd=self.home,
                env=env,
                capture_output=True,
                check=True,
            )
            self.assertEqual((dest / "arms.txt").read_text().split(), expected)
            self.assertEqual((dest / "quality.jsonl").read_text().split(), expected)
            for arm in expected:
                self.assertEqual((dest / arm / "log").read_text().strip(), "--replay")
                cfg = dict(s.split("=", 1) for s in (dest / arm / "settings.env").read_text().splitlines())
                self.assertEqual(cfg["GB10_GREEDY_SCREEN"], "0")
                self.assertEqual(cfg["GB10_GUARD"], "0")
                self.assertEqual(cfg["GB10_PERTURB"], str(int(arm == "noise")))
                if arm in ("overfitting", "candidate"):
                    bits, cache = ("6", "43") if arm == "overfitting" else ("5", "3")
                    self.assertEqual(
                        (cfg["GB10_DENSE"], cfg["GB10_MX"], cfg["GB10_COLD_BITS"]), (bits, bits, cache)
                    )
            if mode == ["--sweep"]:
                self.assertEqual((dest / "delta.jsonl").read_text().split(), ["overfitting", "candidate"])
            self.assertEqual((dest / "cache.jsonl").exists(), not mode)

    def test_precision(self):
        overfitting = self.settings(DFLASH2="draft")
        self.assertEqual(overfitting["GB10_KV4"], "1")
        self.assertEqual(overfitting["GB10_WIDTH"], "7")
        self.assertEqual(overfitting["GB10_COLD_BITS"], "43")
        self.assertEqual(overfitting["GB10_HEAD_REFINE"], "8")
        self.assertEqual(overfitting["GB10_DRAFT_ATTN"], "6")
        self.assertEqual(overfitting["GB10_PAIR"], "1")
        self.assertEqual(overfitting["GB10_PARTS"], "128")
        # A question reads canonical rows. The packed view is for replies.
        self.assertEqual(overfitting["GB10_BRIDGE"], "1")
        self.assertEqual(self.settings(GB10_PROFILE="q5")["GB10_BRIDGE"], "1")
        self.assertEqual(self.settings(GB10_BRIDGE="2")["GB10_BRIDGE"], "2")
        # Distant tiles far below every row's maximum skip their values.
        self.assertEqual(overfitting["GB10_SCREEN_SKIP"], "12")
        self.assertNotIn("GB10_SCREEN_SKIP", self.settings(GB10_PROFILE="q5"))
        self.assertNotIn("GB10_SCREEN_SKIP", self.settings(GB10_PROFILE="fp8"))
        self.assertEqual(self.settings(GB10_SCREEN_SKIP="0")["GB10_SCREEN_SKIP"], "0")
        # Distant tiles go through the far view; GB10_FAR=0 restores the screen.
        self.assertEqual(overfitting["GB10_FAR"], "1")
        self.assertNotIn("GB10_FAR", self.settings(GB10_PROFILE="q5"))
        self.assertNotIn("GB10_FAR", self.settings(GB10_PROFILE="fp8"))
        self.assertNotIn("GB10_FAR", self.settings(GB10_PROFILE="raw"))
        self.assertEqual(self.settings(GB10_FAR="0")["GB10_FAR"], "0")
        # Beside the prefetch grid the smaller blocks of 3 take its gain away.
        self.assertEqual(overfitting["GB10_FAR_SHARE"], "2")
        self.assertEqual(overfitting["GB10_FAR_ORDER"], "1")
        self.assertNotIn("GB10_FAR_SHARE", self.settings(GB10_PROFILE="q5"))
        self.assertNotIn("GB10_FAR_ORDER", self.settings(GB10_PROFILE="q5"))
        for value in ("0", "3"):
            self.assertEqual(self.settings(GB10_FAR_SHARE=value)["GB10_FAR_SHARE"], value)
        self.assertEqual(overfitting["GB10_HERALD"], "7")
        self.assertNotIn("GB10_HERALD", self.settings(GB10_PROFILE="q5"))
        self.assertEqual(self.settings(GB10_HERALD="0")["GB10_HERALD"], "0")
        # Beside the grid the newer bits of GB10_FUSE gain nothing and bit 64 loses.
        self.assertEqual(overfitting["GB10_FUSE"], "47")
        for name in ("q5", "fp8", "bf16"):
            self.assertEqual(self.settings(GB10_PROFILE=name)["GB10_FUSE"], "1007")
        self.assertEqual(self.settings(GB10_FUSE="1007")["GB10_FUSE"], "1007")
        # One read of the drafter's key and value weights per proposal.
        self.assertEqual(overfitting["GB10_DRAFT_SHARE"], "1")
        self.assertNotIn("GB10_DRAFT_SHARE", self.settings(GB10_PROFILE="q5"))
        self.assertEqual(self.settings(GB10_DRAFT_SHARE="0")["GB10_DRAFT_SHARE"], "0")
        # Long-context proposal cutoffs come with the far view.
        self.assertEqual(overfitting["GB10_FLOOR"], "0.26")
        self.assertEqual(overfitting["GB10_SIXTH"], "0.50")
        # The calibrated rule ends where those cutoffs begin.
        self.assertEqual(overfitting["GB10_CALIBRATED"], "1")
        self.assertEqual(overfitting["GB10_CALIBRATED_BELOW"], "280000")
        # GB10_STRIPE belongs to the scan kernels; the profile leaves it alone.
        self.assertNotIn("GB10_STRIPE", overfitting)
        for name in ("q5", "fp8", "raw"):
            self.assertNotIn("GB10_FLOOR", self.settings(GB10_PROFILE=name))
            self.assertNotIn("GB10_SIXTH", self.settings(GB10_PROFILE=name))
            self.assertNotIn("GB10_CALIBRATED", self.settings(GB10_PROFILE=name))
            self.assertNotIn("GB10_CALIBRATED_BELOW", self.settings(GB10_PROFILE=name))
        self.assertEqual(self.settings(GB10_SIXTH="0")["GB10_SIXTH"], "0")
        # Prompt kernels: the ring for distant pages runs hotter and stays off.
        self.assertEqual(overfitting["GB10_FILL_WINDOW"], "1")
        self.assertEqual(overfitting["GB10_PROMPT_PIECES"], "32")
        self.assertNotIn("GB10_FILL_RING", overfitting)
        for name in ("q5", "fp8", "raw"):
            self.assertNotIn("GB10_FILL_WINDOW", self.settings(GB10_PROFILE=name))
            self.assertNotIn("GB10_PROMPT_PIECES", self.settings(GB10_PROFILE=name))
        bf16 = self.settings(GB10_PROFILE="bf16")
        self.assertEqual(bf16["GB10_BF16_KV"], "1")
        self.assertNotIn("GB10_GREEDY_SCREEN", bf16)
        self.assertNotIn("GB10_FAST_FILL", bf16)
        fp8 = self.settings(GB10_PROFILE="fp8")
        self.assertNotIn("GB10_BF16_KV", fp8)
        self.assertNotIn("GB10_KV4", fp8)
        self.assertEqual(fp8["GB10_DENSE"], bf16["GB10_DENSE"])

    def test_earlier_profile_name(self):
        # fast is the earlier name of overfitting and resolves identically.
        default = self.settings(DFLASH2="draft")
        self.assertEqual(default["GB10_PROFILE"], "overfitting")
        for name in ("overfitting", "fast"):
            with self.subTest(profile=name):
                self.assertEqual(self.settings(DFLASH2="draft", GB10_PROFILE=name), default)

    def test_experimental_profile_matches_three_measured_overrides(self):
        def resolved(**settings):
            env = self.settings(DFLASH2="draft", **settings)
            env.pop("GB10_PROFILE")
            # The distant-tile screen is an overfitting-only default (test_precision).
            env.pop("GB10_SCREEN_SKIP", None)
            env.pop("GB10_FAR", None)
            env.pop("GB10_FAR_SHARE", None)
            env.pop("GB10_HERALD", None)
            env.pop("GB10_FUSE", None)
            env.pop("GB10_FAR_ORDER", None)
            env.pop("GB10_DRAFT_SHARE", None)
            env.pop("GB10_FLOOR", None)
            env.pop("GB10_SIXTH", None)
            env.pop("GB10_CALIBRATED", None)
            env.pop("GB10_CALIBRATED_BELOW", None)
            # So are the prompt kernels measured with that profile only.
            env.pop("GB10_FILL_WINDOW", None)
            env.pop("GB10_PROMPT_PIECES", None)
            return env

        self.assertEqual(
            resolved(GB10_PROFILE="q5"),
            resolved(GB10_PROFILE="overfitting", GB10_MX="5", GB10_DENSE="5", GB10_COLD_BITS="3"),
        )
        self.assertEqual(
            resolved(GB10_PROFILE="q5", GB10_MX="6", GB10_DENSE="6", GB10_COLD_BITS="43"),
            resolved(GB10_PROFILE="overfitting"),
        )

    def test_overrides(self):
        full = self.settings(GB10_HEAD="16")
        self.assertEqual(full["GB10_HEAD"], "16")
        self.assertNotIn("GB10_HEAD_REFINE", full)
        self.assertEqual(self.settings(GB10_COLD_BITS="4")["GB10_COLD_BITS"], "4")
        self.assertNotIn("GB10_WIDTH", self.settings(GB10_PROFILE="raw"))
        with self.assertRaises(subprocess.CalledProcessError):
            self.settings(GB10_PROFILE="typo")


if __name__ == "__main__":
    unittest.main()
