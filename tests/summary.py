"""Protect paired comparisons against interrupted and incompatible runs."""

import copy
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import kinds
import layers
import turn_summary
from ledger import demanded, far_shares
from ledger import read as traffic
from ledger import summarize as costs
from long_holds import inspect as document_holds
from long_holds import serial
from mixed_summary import channels, summarize
from paired_summary import cadence, requests, stats, timing
from pause_audit import assess
from policy import price, replay
from results import (
    LENGTHS,
    TASKS,
    aligned,
    compare_profiles,
    extended_chat,
    last_events,
    launches,
    long_context,
    lookup,
    profile_cost,
    profile_launches,
    raw_records,
    read,
    response_matches,
    restores,
    same_lengths,
    seed_interval,
    stream_rate,
    visible_arrivals,
)
from telemetry import summarize as monitor


class Records(unittest.TestCase):
    def test_resume_checks_the_original_prompt(self):
        stages = [dict(launch="gb10", prefix=n, ids_sha256=str(n)) for n in LENGTHS]
        data = [
            dict(prefix=n, prompt_sha256=str(n), image_bytes=n * 1024, worker_ready_s=5, mount_s=2)
            for n in LENGTHS
        ]
        self.assertEqual(len(list(restores(data, stages))), 5)
        for bad in (
            dict(image_bytes=1),
            dict(prompt_sha256="wrong"),
            dict(mount_s=0),
            dict(worker_ready_s="inf"),
        ):
            with self.assertRaises(ValueError):
                list(restores([*data[:-1], dict(data[-1], **bad)], stages))

    def test_channel_hashes_between_two_launches(self):
        one = dict(prompt="alpha", reference_sha256="a" * 64, gb10_sha256="b" * 64)
        two = dict(one, prompt="beta")
        self.assertEqual(response_matches([one, two], [dict(two, gb10_sha256="0" * 64), one]), (2, 1))
        for bad in ([one], [one, one], [one, dict(two, reference_sha256="")]):
            with self.assertRaises(ValueError):
                response_matches([one, two], bad)

    def test_input_and_output_digests_on_branches_are_distinct_tests(self):
        rows = [
            dict(
                mode=mode,
                index=i,
                sha=str(i) * 64,
                output="a" * 64,
                boundary=34458,
                prompt=35338,
                cached=34457 if mode == "message" and i else 0,
                returned=8,
                first_s=1,
                total_s=2,
            )
            for mode in ("tail", "message")
            for i in range(4)
        ]
        self.assertEqual(turn_summary.branches(rows)["equal_outputs"], 4)
        rows[-1]["output"] = "b" * 64
        self.assertEqual(turn_summary.branches(rows)["equal_outputs"], 3)
        for change in [
            dict(sha="a" * 64),
            dict(returned=7),
            dict(output=""),
            dict(cached=0),
            dict(first_s="inf"),
        ]:
            with self.assertRaises(ValueError):
                turn_summary.branches([*rows[:-1], dict(rows[-1], **change)])

    def test_seed_resampling_keeps_pairs_together(self):
        trials = {(4096, task, s): (s, 2 * s) for task in TASKS for s in (17, 29, 43)}
        self.assertEqual(seed_interval(trials, 4096), (1.0, 1.0))

    def test_kernel_groups_cover_target_visits(self):
        a = dict(unit="round", groups=2, kernel="start_block", calls=2, total_us=10)
        b = dict(a, kernel="multiply", calls=192, total_us=1990)
        self.assertEqual(list(turn_summary.kernels([a, b]))[0], ("multiply", 96, 0.995, 0.995))
        for bad in (
            [a],
            [b],
            [a, b, b],
            [a, dict(b, calls=191)],
            [a, dict(b, groups=3)],
            [a, dict(b, total_us="nan")],
        ):
            with self.assertRaises(ValueError):
                list(turn_summary.kernels(bad))

    def test_document_costs_exclude_the_prefill_hints(self):
        row = dict(
            context=32768,
            temperature=0,
            worker_initial=3,
            gb10_completion_tokens=256,
            worker_rounds=101,
            worker_sub=308,
            worker_accepted=155,
            worker_copy_rounds=2,
            worker_draft_ms=300,
            worker_verify_ms=3000,
            worker_rest_ms=3300.2,
        )
        self.assertEqual(
            list(turn_summary.document_costs([row])), [(32768, 0, 100, 2.53, 0.5, 3.0, 30.0, 2)]
        )
        for change in (dict(worker_initial=1), dict(worker_accepted=156), dict(worker_rest_ms=3299)):
            with self.assertRaises(ValueError):
                list(turn_summary.document_costs([dict(row, **change)]))

    def test_repeated_launches(self):
        a = dict(
            launch="solo",
            capacity="65536",
            cublas="13.1.1.3",
            prompt="prose",
            prompt_tokens="80",
            cached="42",
            worker_s="0.12",
            steps="3",
            sha256="a" * 64,
        )
        b = dict(a, launch="second", worker_s="0.15", sha256="b" * 64)
        self.assertEqual(list(launches([a, b])), [("solo", 1, 1, 3, 0.12), ("second", 1, 0, 3, 0.15)])
        for bad in (
            [a, a],
            [b],
            [a, dict(b, cached="0")],
            [a, dict(b, prompt="code")],
            [a, dict(b, worker_s="nan")],
            [a, dict(b, sha256="")],
        ):
            with self.assertRaises(ValueError):
                list(launches(bad))

    def test_opening_positions(self):
        rows = []
        for a, b in (
            ("port1", "wide1"),
            ("wide1", "noise1"),
            ("port8", "wide8"),
            ("wide8", "noise8"),
            ("port1", "port8"),
            ("wide1", "wide8"),
            ("wide8", "fast8"),
        ):
            rows.extend(
                dict(reference=a, candidate=b, position=i, kl=i * 0.0001, tv=0.1, top1=int(i > 0))
                for i in range(273)
                if i != 8
            )
        table = list(layers.opening(rows))
        self.assertEqual(len(table), 28)
        # opening.csv stores the overfitting arm as fast8.
        self.assertEqual(table[-1]["candidate"], "overfitting8")
        self.assertEqual([r["same_top1"] for r in table[:4]], [15, 256, 166, 90])
        self.assertEqual(table[2]["region"], "assistant")
        self.assertAlmostEqual(table[2]["max_kl"], 0.0247)
        self.assertAlmostEqual(256 * table[1]["kl"], 166 * table[2]["kl"] + 90 * table[3]["kl"])
        self.assertTrue({17, 28, 81, 150, 164, 247} <= layers.ANSWER_ROWS)
        self.assertTrue(layers.ANSWER_ROWS.isdisjoint({16, 29, 80, 151, 163, 248, 272}))
        for bad in (rows[1:], rows + rows[:1], [dict(rows[0], tv="nan"), *rows[1:]]):
            with self.assertRaises(ValueError):
                list(layers.opening(bad))

    def test_expert_set_and_order(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            for mode in ("reference", "local"):
                location = folder / mode / "first"
                location.mkdir(parents=True)
                for visit in range(48):
                    ids = list(range(8))
                    if mode == "local":
                        ids[0], ids[1] = 1, 0
                        if visit == 42:
                            ids[-1] = 90
                    (location / f"{visit}-experts-I32").write_bytes(struct.pack("<8i", *ids) * 8)
            r = layers.routing(folder, "local", "first")
            self.assertEqual((r["common_ids"], r["same_set"], r["first_changed_set"]), (3064, 376, 42))
            self.assertEqual((r["equal"], r["same_first"]), (2296, 0))

    def test_layer_visits(self):
        records = [
            dict(name=f"{j}-{name}-Bf16", n=1024, equal=0.5, maxabs=0.001, rel=0.002)
            for name in [*layers.OPERATIONS, "messages", *layers.SINGLE]
            for j in layers.visits(name)
        ]
        records.append(
            dict(
                name="logits",
                n=8 * 200058,
                equal=0,
                maxabs=1,
                rel=0.02,
                rows=8,
                top1=0.875,
                tv=0.25,
                kl=0.015,
                max_kl=0.021,
            )
        )
        table = list(layers.summarize(records))
        self.assertEqual(sum(r.get("tensors", 0) for r in table), 794)
        self.assertEqual(next(r for r in table if r["operation"] == "v")["equal"], 48 * 512)
        for bad in (
            records[1:],
            records[:-1],
            records + records[:1],
            [dict(records[0], rel=float("nan")), *records[1:]],
        ):
            with self.assertRaises(ValueError):
                list(layers.summarize(bad))

    def test_document_clocks(self):
        order = [f"doc-{i}" for i in range(6)] + [
            "chat",
            "prose",
            "code",
            "reasoning",
            "summarize",
            "extract",
            "quote",
            "edit",
        ]
        rows = [
            dict(
                question=q,
                context=32768,
                name="docs",
                rep=0,
                prompt_tokens=32800,
                reference_ttft_s=2,
                reference_decode_s=1,
                reference_total_s=3,
                reference_cached_tokens=0,
                gb10_ttft_s=3 if i == 0 else 0.1,
                gb10_decode_s=1,
                gb10_total_s=4 if i == 0 else 1.2,
                gb10_cached_tokens=0 if i == 0 else 32700,
            )
            for i, q in enumerate(order)
        ]
        first, second, *_ = turn_summary.cumulative(rows)
        self.assertEqual((first["earlier"], second["earlier"], second["gb10_s"]), (0, 1, 5.2))
        rows[-1]["gb10_total_s"] = 0.5
        with self.assertRaises(ValueError):
            list(turn_summary.cumulative(rows))

    def test_thermal_sensitivity(self):
        configs = [dict(name=name, temperature=1, context=131072) for name in ("d1", "d2")]
        rows = [configs[0], configs[1], configs[1]]
        checks = [
            dict(
                c,
                allowance_ms=ms,
                pairs=i + 1,
                retained=i + 1,
                reference_exposed=0,
                gb10_exposed=0,
                reference_tok_s=8 if i == 0 else 1,
                gb10_tok_s=5,
            )
            for i, c in enumerate(configs)
            for ms in (50, 200)
        ]
        pooled = list(turn_summary.sensitivity(rows, checks))
        self.assertAlmostEqual(pooled[0][-2], 2)
        checks[-1]["retained"] = 0
        with self.assertRaises(ValueError):
            list(turn_summary.sensitivity(rows, checks))

    def test_continuous_turns(self):
        rows = [
            dict(
                prefix=0,
                turn=i + 1,
                prompt_tokens=30 + 150 * i,
                seed=47 + i,
                reused=150 * i,
                output=121,
                reason="eos",
                first_s=0.11,
                text_s=1.0,
                visible=50,
                thought=62,
                wall_s=2.6,
                stream_s=2.4,
                tok_s=50,
                recall="False" if i == 3 else "",
            )
            for i in range(4)
        ]
        rows[1].update(visible=0, text_s="")
        self.assertEqual(list(turn_summary.conversation(rows, [0])), [(0, 50, 3, 1.0, 10.4, "False")])
        for change in (
            dict(reused=301),
            dict(reason="max"),
            dict(seed=48),
            dict(text_s="nan"),
            dict(tok_s=100),
        ):
            bad = copy.deepcopy(rows)
            bad[2].update(change)
            with self.assertRaises(ValueError):
                list(turn_summary.conversation(bad, [0]))

    def test_proposal_accounting(self):
        rows = []
        for t in (0, 1):
            for name in ("none", "dspark", "dflash2"):
                count = 0 if name == "none" else 90
                rows.append(
                    dict(
                        temperature=t,
                        prefix=4096,
                        seed=67,
                        task="code",
                        drafter=name,
                        completion=121,
                        rounds=120 - count,
                        accepted=count,
                        proposed=count,
                        copy_rounds=0,
                        extended=0,
                        ttft_ms=22,
                        decode_s=2,
                        tok_s=60,
                        draft_ms=10,
                        verify_ms=1900,
                    )
                )
        summaries = list(turn_summary.proposals(rows, ["code"]))
        self.assertEqual([s[3] for s in summaries], [1, 4, 4, 1, 4, 4])
        for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], accepted=1), *rows[1:]]):
            with self.assertRaises(ValueError):
                list(turn_summary.proposals(bad, ["code"]))

    def test_cost_of_verified_tokens(self):
        row = dict(
            prefix=4096,
            width=8,
            rounds=159,
            FP4=1,
            MX=2,
            dense=3,
            controls=4,
            head=5,
            KV=6,
            floor=21,
            draft=3,
            verify=34,
            commit=4,
            excess=13,
        )
        self.assertEqual(list(turn_summary.traffic([row], [4096])), [(4096, 159, 8, 4, 21, 34, 3)])
        for change in (dict(width=3), dict(rounds=160), dict(excess=0), dict(KV=5.1)):
            with self.assertRaises(ValueError):
                list(turn_summary.traffic([dict(row, **change)], [4096]))

    def test_extended_text_latency_and_stopping(self):
        samples = [
            dict(
                engine="gb10",
                prefix=n,
                seed=seed,
                output=101,
                prompt=n + 30,
                first_s=0.1,
                stream_s=2,
                last_s=2.1,
                tok_s=50,
                overlap=65,
                stopped="True",
                text_tokens=20,
                thought_tokens=75,
                first_text=80,
                text_s=1.6,
            )
            for n in LENGTHS
            for seed in (17, 29, 43)
        ]
        result = list(extended_chat(samples))
        self.assertEqual(len(result), len(LENGTHS))
        self.assertAlmostEqual(result[0][-1], 20 / 2.1)
        for patch in (
            dict(stopped="False"),
            dict(text_s=2.2),
            dict(first_text=90),
            dict(output=102),
            dict(seed=29),
            dict(overlap=200),
        ):
            with self.subTest(change=patch), self.assertRaises(ValueError):
                list(extended_chat([{**samples[0], **patch}, *samples[1:]]))

    def test_content_requires_more_than_a_channel_marker(self):
        thought = [200001, 200008, 45, 29, 200010, 200001, 200004]
        self.assertIsNone(channels(thought)["first_text"])
        self.assertEqual(
            channels(thought + [15, 200010, 200006]),
            dict(text_tokens=1, thought_tokens=2, first_text=7, stopped=True),
        )
        self.assertEqual(channels([200001, 15, 200049, 88, 92, 200010])["text_tokens"], 0)
        self.assertTrue(channels([199999])["stopped"])

    def test_visible_codes_and_depth(self):
        cases = [
            dict(
                size=n,
                prompt_tokens=n + 40,
                offset=n * (2 * i + 1) // 16,
                tokens=17,
                ttft_ms=23.5,
                correct="True",
                exact="True",
                visible="True",
                ended_at_limit="False",
            )
            for n in LENGTHS[1:]
            for i in range(8)
        ]
        self.assertEqual(len(lookup(cases)), 32)
        for change in ({"offset": 4608}, {"visible": "False"}, {"ended_at_limit": "True"}, {"tokens": 0}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                lookup([dict(cases[0], **change), *cases[1:]])

    def test_profiles_must_use_the_same_images(self):
        root = Path(__file__).resolve().parents[1] / "measurements"
        images, inputs = read(root, "restores"), read(root, "input-stages")
        rows = [
            dict(
                r,
                profile=p,
                pool_gib=50,
                min_available_gib=60,
                peak_c=65,
                pauses=0,
                median_common=20,
                same_64=1,
                same_256=0,
            )
            for p in ("fp8", "q5")
            for r in images
        ]
        self.assertEqual(len(list(profile_launches(rows, images, inputs))), 10)
        for change in (
            dict(image_bytes=12),
            dict(pool_gib="nan"),
            dict(profile="overfitting"),
            dict(same_256=3),
            dict(pauses=-1),
            dict(prompt_sha256=""),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                list(profile_launches([dict(rows[0], **change), *rows[1:]], images, inputs))

    def test_fixed_length_profile_cost(self):
        root = Path(__file__).resolve().parents[1] / "measurements"
        for filename in ("first-replies", "replies-frontier", "replies-extension"):
            rows = read(root, filename)
            n = int(rows[0]["prefix"])
            report = profile_cost(rows, n)
            self.assertAlmostEqual(report["commits"] * report["rounds"], 24 * 255)
            for change in (
                dict(rounds="0"),
                dict(verify_ms="nan"),
                dict(accepted="-1"),
                dict(completion="2"),
            ):
                with self.subTest(file=filename, change=change), self.assertRaises(ValueError):
                    profile_cost([dict(rows[0], **change), *rows[1:]], n)
            with self.assertRaises(ValueError):
                profile_cost(rows[1:], n)
            with self.assertRaises(ValueError):
                profile_cost(rows + [rows[0]], n)

    def test_first_reply_kinds(self):
        def reply(base, task, tokens, s, rounds, verify, draft, ttft):
            # copy_rounds comes first: the round count must not be read from it.
            info = f"DONE reason=max ttft_ms={ttft} copy_rounds=9 rounds={rounds} draft_ms={draft} verify_ms={verify}"
            return dict(event="reply", base=base, task=task, tokens=tokens, s=s, info=info, text_s=None)

        with tempfile.TemporaryDirectory() as tmp:
            runs = []
            for base, scale in ((32768, 2), (4096, 1)):
                run = Path(tmp) / f"run{base}"
                run.mkdir()
                rows = [
                    dict(event="base", ctx=base),
                    reply(base, "chat", 101, 1.0 * scale, 40, 900, 60, 30),
                    reply(base, "chat", 51, 1.5 * scale, 20, 450, 30, 50),
                    reply(base, "code", 201, 1.0 * scale, 50, 1000, 100, 40),
                ]
                (run / "replies.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
                runs.append(run)
            size, col = kinds.column(runs[1])
            self.assertEqual(size, 4096)
            # Tokens after the first, pooled over seeds: chat 150 in 2.5 s, code 200 in 1 s.
            self.assertAlmostEqual(col["rate"]["chat"], 60)
            self.assertAlmostEqual(col["rate"]["code"], 200)
            self.assertAlmostEqual(col["balanced"], 2 / (1 / 60 + 1 / 200))
            self.assertAlmostEqual(col["pooled"], 350 / 3.5)
            self.assertAlmostEqual(col["committed"], 350 / 110)
            self.assertAlmostEqual(col["verify"], 2350 / 110)
            self.assertAlmostEqual(col["draft"], 190 / 110)
            self.assertEqual((col["ttft"], col["first_ttft"], col["replies"]), (40, 30, 3))
            lines = list(kinds.table(runs))
        self.assertEqual(lines[0], "| kind of text | 4,096 | 32,768 |")
        self.assertEqual(lines[2:4], ["| chat | 60.0 | 30.0 |", "| code | 200.0 | 100.0 |"])
        self.assertEqual(lines[4], "| **balanced** (equal tokens per kind) | **92.3** | **46.2** |")
        self.assertEqual(lines[6], "| committed tokens per round | 3.182 | 3.182 |")

    def test_profile_key_and_clock(self):
        first = read(Path(__file__).resolve().parents[1] / "measurements", "first-replies")
        echo = [
            {
                **{k: r[k] for k in ("prefix", "task", "seed", "input", "completion")},
                **{k: r["gb10_" + k] for k in ("decode_s", "ttft_ms", "tps")},
            }
            for r in first
        ]
        self.assertTrue(all(a == b for a, b in compare_profiles(echo, first, LENGTHS).values()))
        for change in ({"input": "9999"}, {"seed": 99}, {"tps": 0}, {"completion": 255}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare_profiles([dict(echo[0], **change), *echo[1:]], first, LENGTHS)

    def test_raw_record_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "runs").mkdir()
            (folder / "runs/a.jsonl").write_bytes(b"{}\n")
            (folder / "b.csv").write_bytes(b"x\n")
            empty = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
            digest = "ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356"
            manifest = folder / "raw.sha256"
            manifest.write_text(f"# comment\n{digest}  runs/a.jsonl\n{empty}  b.csv\n{empty}  gone.log\n")
            self.assertEqual(raw_records(manifest, folder), (["runs/a.jsonl"], ["gone.log"], ["b.csv"]))
            for bad in ("abc  x", f"{empty}  /etc/passwd", f"{empty}  ../x"):
                manifest.write_text(bad + "\n")
                with self.subTest(line=bad), self.assertRaises(ValueError):
                    raw_records(manifest, folder)


class Numerical(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(
                mode="mount",
                prefix="131072",
                reference="wide",
                candidate="fast",
                positions="64",
                task=task,
                same_top1=64 - i,
                kl=0.001 * (i + 1),
                tv="0.02",
                max_kl="0.2",
            )
            for i, task in enumerate(TASKS)
        ]

    def test_task_reduction(self):
        (r,) = aligned(self.rows)
        # aligned.csv stores the overfitting arm as fast.
        self.assertEqual(r["candidate"], "overfitting")
        self.assertEqual(r["positions"], 512)
        self.assertAlmostEqual(r["top1"], 1 - 28 / 512)
        self.assertAlmostEqual(r["kl"], 0.0045)
        self.assertEqual(r["max_kl"], 0.2)

    def test_complete_finite_comparison(self):
        for change in [
            {"task": TASKS[1]},
            {"mode": "replay"},
            {"positions": 32},
            {"tv": 0.5},
            {"max_kl": 0.00001},
            {"kl": "nan"},
            {"same_top1": -1},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                list(aligned([dict(self.rows[0], **change), *self.rows[1:]]))


class Paired(unittest.TestCase):
    def test_failed_request_does_not_contribute_a_rate(self):
        a = {"valid": True, "completion": 8, "tps": 5, "ttft_ms": 3}
        b = dict(a, tps=10)
        failed = timing({"ok": False})
        report = stats([{"a": a, "b": b}, {"a": b, "b": failed}])
        self.assertEqual(report["jobs"], 2)
        self.assertEqual(report["paired"], 1)
        self.assertAlmostEqual(report["ratio"], 2)

    def test_sentinel_not_a_trial(self):
        a = {"kind": "measure", "key": "q", "repeat": 0}
        doc = dict(settings={"expected_jobs": 2}, requests=[a, dict(a, repeat=1), dict(a, kind="sentinel")])
        self.assertEqual(len(requests(doc)), 2)
        doc["requests"].append(a)
        with self.assertRaises(ValueError):
            requests(doc)


class Stream(unittest.TestCase):
    def test_independent_launches(self):
        a = dict(
            prompt="x",
            prompt_tokens=17,
            completion_tokens=256,
            decode_tokens=255,
            ttft_s="0.1",
            decode_s="3",
            tok_s=85,
            valid_decode="True",
            boundary="assumed",
        )
        b = dict(a, boundary="exact", first_chunk_tokens=1, last_chunk_tokens=256)
        keep = list(same_lengths([a], [a]))
        self.assertEqual(len(keep), 2)
        self.assertAlmostEqual(keep[0][-1][0], 85)
        self.assertIsNone(list(same_lengths([a], [b]))[0][-1])
        self.assertEqual(list(same_lengths([a], [dict(b, prompt_tokens=16)])), [])
        with self.assertRaises(ValueError):
            list(same_lengths([a, a], [a]))

    def test_first_content_and_tools_across_independent_launches(self):
        a = dict(
            prompt="ok",
            prompt_tokens=3,
            ttft_s=0.01,
            decode_s=2.1,
            first_content_ms="1001",
            content_chars=12,
            first_tool_ms="500",
            tool_calls=1,
        )
        b = dict(a, prompt="only a tool", first_content_ms="", content_chars=0)
        c = dict(a, prompt="different length", first_content_ms="120")
        arms = {"a": [a, b, c], "b": [dict(c, prompt_tokens=7), a, b]}
        content = visible_arrivals(arms, "content")["a"]
        self.assertEqual(content, dict(total=3, observed=2, within_1s=1, common=1, median_ms=1001))
        self.assertEqual(visible_arrivals(arms, "either")["a"]["common"], 2)
        self.assertEqual(visible_arrivals(arms, "either")["a"]["median_ms"], 500)
        self.assertIsNone(visible_arrivals({"x": [b]}, "content")["x"]["median_ms"])
        for bad in [dict(a, first_content_ms="3000"), dict(a, tool_calls=0), dict(a, first_tool_ms="nan")]:
            with self.assertRaises(ValueError):
                visible_arrivals({"a": [bad]}, "content")
        for invalid in ({"a": [a, a]}, {"a": [a], "b": [b]}):
            with self.assertRaises(ValueError):
                visible_arrivals(invalid, "either")

    def test_last_event_with_both_streams_at_limit(self):
        row = dict(
            reference_completion=256,
            gb10_completion=256,
            reference_ttft_ms=250,
            gb10_ttft_ms="50",
            reference_decode_s=1,
            gb10_decode_s=1.1,
        )
        dropped = dict(row, gb10_completion=255)
        self.assertIsNone(last_events([dropped]))
        pair = last_events([row, dropped])
        self.assertEqual((pair["count"], pair["earlier"]), (1, 1))
        self.assertAlmostEqual(pair["reference_s"], 1.25)
        self.assertAlmostEqual(pair["gb10_s"], 1.15)
        for bad in (-1, 0, float("inf")):
            with self.assertRaises(ValueError):
                last_events([dict(row, gb10_decode_s=bad)])

    def test_arrivals_and_channel(self):
        row = dict(
            ttft_s=0.03,
            decode_s=0.06,
            content_chars=4,
            tool_calls=0,
            chunks=[[30, 1, -1, "r"], [70, 1, -1, "r"], [70, 1, -1, "c"], [90, 3, -1, "c"]],
        )
        times = cadence(row)
        self.assertEqual(times["first_output_ms"], 70)
        self.assertEqual(times["max_gap_ms"], 40)
        self.assertAlmostEqual(times["residual_ms"], (40 * 40 + 20 * 20) / 120)
        row["chunks"][-2:] = [[70, 0, -1, "t"], [90, 3, -1, "t"]]
        row.update(tool_calls=1, content_chars=0)
        self.assertEqual(cadence(row)["output_channel"], "t")
        row["chunks"][-2:] = [[70, 2, -1, "r"], [90, 3, -1, "r"]]
        with self.assertRaises(ValueError):
            cadence(row)
        row.update(tool_calls=0)
        self.assertIsNone(cadence(row)["first_output_ms"])
        for bad in (dict(ttft_s=0.03001), dict(n_chunks=6), dict(decode_s=0.05999)):
            with self.assertRaises(ValueError):
                cadence({**row, **bad})
        row["chunks"][1][0] = 72
        with self.assertRaises(ValueError):
            cadence(row)

    def test_clock_boundary(self):
        req = dict(
            completion_tokens=16,
            first_chunk_tokens=3,
            last_chunk_tokens=14,
            decode_tokens=11,
            valid_decode="True",
            ttft_s=0.025,
            tok_s=88,
            decode_s=0.125,
        )
        self.assertEqual(stream_rate(dict(req, boundary="exact")), 88)
        with self.assertRaises(ValueError):
            stream_rate(dict(req, boundary="assumed"))
        with self.assertRaises(ValueError):
            stream_rate(dict(req, boundary="exact", last_chunk_tokens=17))
        legacy = dict(req, boundary="assumed", decode_tokens=15, tok_s=120)
        self.assertEqual(stream_rate(legacy), 120)
        with self.assertRaises(ValueError):
            stream_rate(dict(legacy, decode_s=float("nan")))


class ProposalReplay(unittest.TestCase):
    def test_cost_includes_bonus_and_skips_rejected_suffix(self):
        cost = [0, 10, 12, 14]
        case = ([0, 1, 2, 3], 0)
        good = (0, [1, 2], [1, 1])
        self.assertEqual(replay([], {}, case, [good], cost, 1, 8, 0.4, True), 5)
        wrong = (0, [1, 4], [1, 1])
        # Two committed on the first check, then one bonus without drafting.
        self.assertAlmostEqual(replay([], {}, case, [wrong], cost, 1, 8, 0.4, True), 25 / 3)

    def test_point_mass_has_no_learned_draft_charge(self):
        prefix = list(range(13))
        case = (list(range(12)) + [99], 7)
        bank = {tuple(prefix[:8]): 8}
        cost = [0] + [10] * 5
        self.assertEqual(replay(prefix, bank, case, [], cost, 9, 8, 0.4, True), 2)

    def test_price_requires_endpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "prices.txt"
            path.write_text("rows verify\n1 9.0\n16 24.0\n")
            self.assertAlmostEqual(price(path, 1.5)[6], 15.5)
            path.write_text("rows verify\n1 9\n8 14\n")
            with self.assertRaises(ValueError):
                price(path, 0)


class DocumentLengths(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(
                engine=name,
                context=str(n),
                rep=str(rep),
                kind=kind,
                ok="True",
                prompt_tokens=str(n + 6 * rep),
                salt_nonce="31a7",
                boundary="assumed",
                completion_tokens="101",
                decode_tokens="100",
                ttft_s="1.2",
                decode_s="2",
                total_s="3.21",
                valid_decode="True" if n != 8192 else "False",
                tok_s="50",
                cached_tokens="0" if kind == "cold" else str(n - 40),
            )
            for name in ("frank-fp8", "gb10-matched")
            for n in (8192, 32768, 131072)
            for rep in range(2)
            for kind in ("cold", "cached")
        ]

    def test_reconstructed_lengths(self):
        short, middle, end = long_context(self.rows)["gb10-matched"]
        self.assertIsNone(short["decode_tok_s"])
        self.assertEqual(middle["prompt_tokens"], 32771)
        self.assertEqual(end["n_rates"], 4)
        self.assertAlmostEqual(end["decode_tok_s"], 50)
        self.assertEqual(end["cached_tokens"], 131032)
        self.assertAlmostEqual(end["two_requests_s"], 6.42)
        with self.assertRaises(ValueError):
            long_context([dict(self.rows[0], total_s="2.8"), *self.rows[1:]])

    def test_missing_or_duplicate(self):
        for rows in (self.rows[:-1], self.rows + [self.rows[-1]], self.rows[:-4]):
            with self.assertRaises(ValueError):
                long_context(rows)

    def test_mismatched_replay(self):
        for field in ("prompt_tokens", "salt_nonce", "boundary"):
            bad = self.rows[:-1] + [dict(self.rows[-1], **{field: "512"})]
            with self.assertRaises(ValueError):
                long_context(bad)


class Telemetry(unittest.TestCase):
    def test_serial_bounds_and_pair_exclusion(self):
        row = dict(total=3, first=1, decode=1.5, pair=0)
        timing = [dict(row, side="a", early=0, late=0.2), dict(row, side="b", early=1, late=6)]
        serial(timing)
        self.assertEqual(timing[1]["early"], 3)
        data = [dict(context=10, temperature=1, a=dict(tok_s=2), b=dict(tok_s=3))]
        (clear,) = document_holds(data, timing, [(0.3, 0.5)], 0.05)
        self.assertAlmostEqual(clear["ratio"], 1.5)
        (hit,) = document_holds(data, timing, [(3.94, 3.98)], 0.05)
        self.assertEqual((hit["clear"], hit["a_exposed"], hit["b_exposed"]), (0, 0, 1))
        with self.assertRaises(ValueError):
            serial([timing[1], timing[0]])

    def test_hysteresis(self):
        rows = [[i, 10, t, 2400, 20, 100] for i, t in enumerate((74, 80, 78, 74, 73, 72))]
        report = monitor(rows, 80)
        self.assertEqual(report["host_pause_s"], 3)
        self.assertEqual(report["pauses"], 1)
        self.assertEqual(report["sensor_joules"], 100)
        with self.assertRaises(ValueError):
            monitor(rows + rows, 80)

    def test_full_job_bracket_and_wall_clock_precision(self):
        rows = [[i, 10, 79 if i == 5 else 70, 2400, 20, 100] for i in range(24)]
        doc = dict(
            label="A",
            session_id="run",
            settings=dict(conc=1),
            started="1970-01-01T00:00:00+00:00",
            elapsed_s=23,
            arms_in_session=["A"],
            requests=[dict(key=str(i), kind="measure", t_wall=i, repeat=0) for i in (1, 4, 8, 12)],
        )
        # The first job could have ended just after t=5. Keep it out of
        # the secondary sample along with the job starting at t=4.
        report = assess([doc], rows, 78)
        self.assertEqual(report["affected"], {"A": ["1", "4"]})
        self.assertEqual(report["observed_hold_s"], 1)
        self.assertEqual(assess([doc], rows, 80)["common_exclusions"], 0)
        with self.assertRaises(ValueError):
            assess([dict(doc, arms_in_session=["A", "B"])], rows, 78)
        with self.assertRaises(ValueError):
            assess([doc], rows[:10], 78)


class Traffic(unittest.TestCase):
    def test_width_statistics_require_matched_steps(self):
        config = SimpleNamespace(
            temp=1.0,
            dense=6,
            head=4,
            kv=8,
            keep=8,
            mx=6,
            hot=16384,
            scale6=True,
            cold_bits=43,
            refine=8,
            gb_s=231.0,
        )
        lines = [
            "TRAFFIC 0 34 3000 240",
            "TRAFFIC 34 2 523 48",
            "TRACE 34 2 1 1 2 24 []",
            "TRAFFIC 35 2 521 56",
            "TRACE 35 2 2 1 3 25 []",
        ]
        (row,) = costs(traffic(lines, config))
        self.assertEqual((row["rounds"], row["width"], row["commit"]), (2, 2, 1.5))
        self.assertEqual(row["verify"], 24.5)
        self.assertAlmostEqual(row["floor"] + row["excess"], row["verify"])
        for bad in (
            lines[2:],
            lines[:1] + lines[2:],
            lines[:-1] + ["TRACE 35 2 3 1 3 25 []"],
            lines[:-1] + ["TRACE 35 2 1 1 nan 25 []"],
        ):
            with self.assertRaises(ValueError):
                traffic(bad, config)

    def test_global_rows(self):
        # Adding a 1024-row page beyond the hot span leaves the
        # local windows and protected FP8 row count unchanged.
        for bits, kib in [(3, 7), (43, 8), (34, 8), (4, 9)]:
            cap = 131072
            a, b = (demanded(pos, 4, 352, 32, hot=16384, cold_bits=bits) for pos in [cap, cap + 1024])
            self.assertEqual(b["KV"] - a["KV"], kib * 1024 * 1024)

    def test_far_rows(self):
        # A further distant page through the far view costs its screen
        # bytes, the tier shares and the block means of 8 visits x 8 heads.
        cap = 131072
        a, b = (demanded(pos, 4, 352, 32, hot=16384, cold_bits=43, far=(0.25, 0.05)) for pos in [cap, cap + 1024])
        tile = 544 + 0.25 * 1056 + 0.05 * 1024
        self.assertEqual(b["KV"] - a["KV"], round(1024 * 4 * tile) + 64 * 768)
        self.assertEqual(far_shares(4096), (0.466, 0.080))
        self.assertEqual(far_shares(2_000_000), (0.266, 0.035))
        self.assertTrue(0.266 < far_shares(500_000)[0] < 0.466)

    def test_readout(self):
        # Greedy screening replaces the full-head path. Its candidates
        # must not count again toward the positive-temperature rescore.
        def head(**opts):
            return demanded(4096, 4, 352, 32, head=4, **opts)["head"]

        self.assertEqual(head(keep=8), head(keep=8, refine=8))
        self.assertEqual(head(refine=8) - head(), 4 * 8 * 256 * 2304 * 2)


class Comparison(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.rows = [
            dict(
                event="config",
                tasks=["test"],
                seeds=[1],
                sizes=[128],
                temp=1.0,
                tokens=8,
                questions={"test": [1, 2]},
            ),
            dict(event="base", ctx=128, digest="abc"),
            dict(
                event="reply",
                base=128,
                ctx=130,
                task="test",
                seed=1,
                ids=[1, 2, 3],
                tokens=3,
                ttft=0.1,
                s=0.25,
                tps=8,
                info="DONE initial=1 rounds=1",
            ),
        ]
        self.control = self.save(self.rows, "control")

    def save(self, rows, label="trial"):
        path = self.dir / label
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return [path]

    def test_valid(self):
        report = summarize(self.control, self.control)["table"]["128"]
        self.assertEqual(report["ratio"], 1)
        self.assertEqual(report["committed_per_round"], 2)
        self.assertTrue(report["compared_question_ids"])

    def test_incompatible(self):
        for index, field, change in [
            (0, "temp", 0.0),
            (0, "seeds", [1, 2]),
            (0, "questions", {"test": [2, 1]}),
            (1, "digest", "different"),
            (2, "tps", 16),
            (2, "ids", []),
        ]:
            with self.subTest(field=field):
                trial = copy.deepcopy(self.rows)
                trial[index][field] = change
                with self.assertRaises(ValueError):
                    summarize(self.save(trial), self.control)

    def test_incomplete_or_duplicate(self):
        for trial in [self.rows[:-1], self.rows + self.rows[-1:]]:
            with self.assertRaises(ValueError):
                summarize(self.save(trial), self.control)


if __name__ == "__main__":
    unittest.main()
