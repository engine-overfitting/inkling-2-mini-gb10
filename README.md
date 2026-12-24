# Inkling 2 Mini on one GB10

A serving engine written for exactly one model on exactly one machine: **Inkling 2 Mini** (a looped MoE: 24 physical
layers visited 48 times, 128 experts with top-8 routing) on a single **NVIDIA GB10** (128 GB of memory shared by CPU and
GPU, about 231 GB/s of read bandwidth), for a single local user, from a short chat to the end of a **1,048,576-token**
session.

This is the second project of [Engine Overfitting](https://github.com/engine-overfitting), after the [RTX 5090
engine](https://github.com/engine-overfitting/inkling-2-mini-rtx5090): the same model on the opposite machine. On the
5090 the hard part was fitting a million tokens beside the weights in 32 GB. Here everything fits and the scarce
resource is the bus: one generation round reads 5.6 GB at 4k tokens of context and 9.8 GB at a million, and no kernel
finishes before its bytes arrive. The engine was derived again from the model's structure and this machine's byte
budget: a new worker, new kernels, weight layouts, session format and clients. The 5090 engine retargeted to this
machine is one of the baselines below.

- One process, one CUDA context, one resident model, one active token log. The worker is Rust without Cargo
  dependencies; the device code is CUDA C++ compiled ahead of time for `sm_121a` and linked against the CUDA runtime and
  cuBLAS.
- The unit of state is a **session** that stays resident. A document is read once and marked as a checkpoint, every
  later question starts from it, and a request pays only for its new tokens. A session can be saved as an image (16 GiB
  at a million tokens) and reopened in about 4 s.
- Every round is priced in bytes. What a round reads is stored in the smallest form whose cost in quality we could
  measure: the checkpoint's own NVFP4 experts, six-bit codes for its MXFP8 layers and small dense projections, a
  four-bit screen of the output layer rescored at BF16, and, beside the canonical FP8 keys and values, a derived
  bit-plane view of the distant history from which a round reads two key bits of every tile and the rest only where some
  row can use it.
- Speculative decoding with **exact** verification against that target: DFlash 2 proposes a chain of up to 7 tokens and
  stops where another token is unlikely to pay for its row, a copy proposal reuses text already in the session (up to 15
  tokens), and one multi-row step of the target accepts or rejects them with the exact sampling rule.
- **The default profile, `overfitting`, is lossy.** Its compressed weights and its view of the distant history move the
  target's distribution a little; how much is measured below. `GB10_PROFILE=fp8` keeps the original weight values.

## Where it stands (measured on this machine)

Single sequence, T = 1, the default `overfitting` profile with DFlash 2 as the drafter and copy proposals, every
proposed token verified. Each number is the first reply from a freshly restored session, so nothing can be copied from
an earlier answer to the same prompt; three seeds × eight kinds of English text, 256 generated tokens per reply
(thinking included). The numbers are those of [the build of 2026-12-24](docs/BENCHMARKS.md#the-build-of-2026-12-24) with
its default settings, from two runs per length with identical replies ([each run](measurements/dec24-kinds.csv)); the
earlier builds have their own sections in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#the-build-of-2026-12-20).

| kind of text | ~4k | ~240k | ~966k | ~1.046M |
|---|---:|---:|---:|---:|
| chat | 80.2 | 68.8 | 56.7 | 55.7 |
| prose | 90.0 | 73.6 | 56.6 | 56.6 |
| code | 91.8 | 71.2 | 59.0 | 54.0 |
| summarize | 94.9 | 70.5 | 55.8 | 49.1 |
| reasoning | 100.7 | 80.1 | 64.0 | 66.7 |
| quote | 105.0 | 84.6 | 64.2 | 65.8 |
| extract | 107.7 | 73.4 | 60.1 | 59.4 |
| edit | 119.0 | 98.7 | 68.9 | 62.0 |
| **balanced** (equal tokens per kind) | **97.4** | **76.6** | **60.4** | **58.1** |
| time to first token | 94 ms | 118 ms | 181 ms | 188 ms |

tok/s per kind is all tokens after the first divided by all decode time over the three seeds of both runs. The balanced
row is the speed of a workload with the same number of tokens from each kind. Replies stop at 256 tokens, most of them
still in the thinking channel, so the kinds differ less here than in the 5090 table, whose replies run to their end and
copy more. With a 2,048-token limit, so that replies can run to their end (one seed, eight kinds), the balanced rate is
106.8 tok/s at 4k. At 1.046M that test was not run on this build; the build of 2026-12-23 gave 56.6, with 19 cooling
pauses. Run-to-run spread of a 24-reply rate is several percent, because sampled replies commit a different number of
tokens per round; time per round is the stable quantity.

**Against the ceiling and against other engines**, same machine, same eight kinds, same lengths (balanced tok/s):

| tok/s, balanced | ~4k | ~240k | ~966k | ~1.046M |
|---|---:|---:|---:|---:|
| **this engine** (`overfitting`, lossy) | **97.4** | **76.6** | **60.4** | **58.1** |
| byte roof of this engine's format | 123.6 | 87.5 | 68.6 (build of 2026-12-23) | 67.5 |
| estimated ceiling before the project (FP8 design) | 71 – 85 | 53 – 62 | 32 – 36 | 28 – 32 |
| best community engine: Frankengine FP8, run here (lossy) | 76.0 | 45.9 | 20.5 | 19.4 |
| best published by the community (other GB10s, their own harness) | 73 – 87 | 49 – 59 at ~128k | 18 at ~950k | 14 – 23 |
| vLLM + DFlash 2, run here (lossless) | 42.5 | 27.7 | 14.7 | 12.8 |
| SGLang + DSpark, run here (lossless) | 44.2 | 25.9 | 11.8 | 11.1 |
| the 5090 engine retargeted to this machine (FP8, exact) | 59.9 | 42.7 | not run | 22.4 |

- The *estimated ceiling* is what we expected before the project from porting the 5090 design to this machine with FP8
  keys and values. The engine passes it at every length because it reads fewer bytes than that design, not because it
  reads them faster.
- The *byte roof* is the engine's own limit: the bytes one round of this format demands, divided by 231 GB/s, at the
  measured number of tokens per round, with drafting and everything else free. It belongs to its own traced sample of
  about 200 rounds, not to the replies in the row above it. In those samples this build ran at 100.6 of 123.6 tok/s at
  ~4k, 70.6 of 87.5 at ~240k and 55.3 of 67.5 at ~1.046M, 81 – 82% of the roof. It was not traced at ~966k, where the
  build of 2026-12-23 ran at 54.7 of 68.6. The rest is the drafter (2.2 – 2.3 ms a round) and verification time above
  the byte floor (3.4 ms a round at 4k, 7.0 ms at a million).
- vLLM and SGLang are the stock images with their own speculative decoding (DFlash 2 and DSpark), the best configuration
  we could run locally; expert tuning may do better. Frankengine is the fastest community engine for this model on this
  machine that we know of. Its single-machine profile defaults to a context of 262,144 tokens; started with `--max-ctx
  1048576` it served both long lengths. Its long cells are one pass of eight replies; every other cell is three passes,
  24 replies, which for this engine were run twice. This engine is 1.3 times as fast as Frankengine at ~4k, 1.7 times at
  ~240k, 2.9 times at ~966k and 3.0 times at ~1.046M, 2.3 to 4.5 times as fast as vLLM and 2.2 to 5.2 times as fast as
  SGLang. To make vLLM and SGLang reuse a document that is already read, the document was sent alone first, cut where
  their caches can resume (a multiple of 64 tokens for vLLM, of 128 for SGLang), and SGLang was started with
  `--hybrid-cache-checkpoints-level 3` at the three longer lengths; without that, a second question read the document
  again from the start. Read from the start, the ~1.046M document took Frankengine 9.8 min, faster than the 14 min of
  this engine's build of 2026-12-20, vLLM about 27 min and SGLang 36 min (wall time, cooling pauses included).

- The maximum context is 1,048,576 tokens with the drafter loaded; the device pool is 68.8 GiB at that capacity and 29.1
  GiB with `GB10_CAP=65536`.
- Reading a new document: this build read 245,760 tokens in 98.3 s, with 32 cooling pauses on a machine warm from the
  jobs before; it has not read 1,046,000 in one pass. Its fastest chunk of 4,096 tokens takes about 7% less time than
  without its changes to the prompt path, but no shorter whole read was shown. The build of 2026-12-20 read 245,760
  tokens in 84 s without a pause. It read 1,046,000 in 14 min 1 s in one pass, with 305 cooling pauses totalling 167.2
  s, and in 15 min 11 s through the shipped client, with 512 pauses totalling 264.5 s; the client wrote the same image
  byte for byte. These reads did not alternate, so they do not compare the builds: the time depends on how warm the
  machine is. At 245,760 both builds write the same image. A read that flushes elsewhere can write a different image of
  the same document ([docs/SESSION.md](docs/SESSION.md#working-through-a-document)). From the second question on, the
  first token arrives in 94 ms at 4k tokens and 188 ms at a million.
- Process start to ready: about 5 s with a warm page cache. Reopening the million-token image: about 4 s
  from disk since the build of 2026-12-24, about 7 s before.
- Quality, short prompts: below 18,432 tokens of context no distant tile exists and the compressed weights are the
  approximation. For the same rows the verifier's results are bit for bit those of the build of 2026-12-20, but default
  replies are not token-identical to that build's: the captured drafter proposes slightly differently, and at
  temperature 1 below 280,000 tokens the stopping rule changes the length of a chain. Of the 73 greedy speedbench texts,
  48 equal that build's. InkQC scores 288 of 295 with seed 1 and 288 with seed 2 on this build; seed 3 was not run. The
  build of 2026-12-20 scored 285, 286 and 286 over three seeds ([docs/QUALITY.md](docs/QUALITY.md)). Codes inserted at
  eight depths of documents up to 1,046,000 tokens are returned exactly in 32 of 32 cases by this build.
- Quality, long documents: on 400 lookup questions over a resident document this build scores 215 at 1,046,000 tokens
  and 286 at 245,760, with the same verdict on every question as the build of 2026-12-20. Those are the benchmark
  images, written by the audit's read in checkpointed steps. This engine's other figures here were not repeated: they
  are from the build of 2026-12-20 unless another is named. The distant view moves the attended output by 2.45% at
  1,046,000 tokens and 2.40% at 245,760 (relative L2 against reading all history at FP8, eight global visits pooled; the
  packed view it replaces: 6.12% and 6.45%). The build of 2026-12-19, with the packed view, scored 214 and 286 on the
  same images (paired, p = 1.0) and matched the `fp8` profile in the same test. On the image the shipped client writes,
  the same questions score 205 at 1,046,000 and 268 at 245,760; stock vLLM with the original weights scores 224 and 276,
  stock SGLang 213 and 277. At 1,046,000 the client's image is 19 below vLLM (paired, p = 0.027) and all three of this
  engine's images tested there (215, 205 and 208) are 9 to 19 below vLLM and level with SGLang, so a cost of a few
  points from the lossy profile at that length is neither shown nor excluded. Pooled over three lengths neither image
  differs from vLLM (p = 0.86 and 0.81). Seven reads of the 245,760-token document score 255 to 290, and the test does
  not resolve differences of less than about 20 questions; no way of reading scored best at every length, so nothing
  here supports changing how the client reads. The lookups themselves are hard for the model: read
  [docs/QUALITY.md](docs/QUALITY.md#missing-numbers-in-long-logs) before relying on one.

How these numbers were taken, what each optimization contributed and what was tried and rejected:
[docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## How a round is spent

```mermaid
flowchart TD
    S([Round starts at the pending token]) --> M{"Last 8 tokens of the session repeat an earlier place<br/>and more than 3 tokens follow it there?"}
    M -- yes --> C["Copy up to 7 tokens<br/>(15 right after a fully accepted copy from the same place)"]
    M -- no --> D["DFlash 2 drafts a chain of up to 7,<br/>cut where the chance that it survives falls below the cutoff<br/>(a higher cutoff for the proposal that would make a sixth row at long context)"]
    D --> X{"Draft ends in a place the session has seen?"}
    X -- yes --> E["Append the continuation found there<br/>(up to 15 proposals in all)"]
    X -- no --> V
    C --> V["One multi-row step of the target (a captured CUDA graph)"]
    E --> V
    V --> W["48 layer visits: weights are read once for all rows"]
    W --> G["8 global visits: first 1,024 and last 16,384 positions exact in FP8;<br/>every distant tile scored from 2 key bits, more bits and values only near a row's maximum,<br/>skipped tiles counted through their block mean"]
    G --> A["Exact accept / reject per row, one bonus token from the target"]
    A --> S
```

- At temperature 1 and below 280,000 tokens a chain stops where a calibrated estimate of its survival no longer pays for
  the next row ([the rule](docs/OPTIMIZATIONS.md#the-stopping-rule-with-the-captured-drafter), `GB10_CALIBRATED`). In
  all other cases the cutoffs of the next point apply.
- The cutoff is 0.40 at an empty session and falls with context length to a floor of 0.26, because a longer history
  makes the round more expensive while an extra row costs about the same 4 ms of expert bytes. Where the floor binds
  (from about 280K tokens), the proposal that would make a sixth row needs 0.50: the distant reader holds five rows in
  one stripe and a sixth costs a second one (`GB10_FLOOR`, `GB10_SIXTH`).
- Whichever branch proposes, the target verifies every position with the same rule (accept with probability `min(1,
  p/q)`, otherwise sample the residual), so proposals change the speed and not the distribution the target computes. A
  wrong copy only wastes that round's rows.
- The distant view is derived from the canonical FP8 rows when a checkpoint is saved or an image is mounted (0.34 s for
  a million tokens). Images hold only the canonical rows, so they do not depend on it.
- Code: `Session::generate` in `runtime/src/session.rs`, the visit schedule in `runtime/cuda/model.cu`, the distant
  reader in `runtime/cuda/far.cuh`.

## Run it

Requirements: a GB10 running Linux on ARM64, the CUDA 13.0 toolkit with `nvcc` and cuBLAS, Rust 1.95, a C++17 host
compiler, Python >= 3.12, and the [Inkling 2 Mini checkpoint](https://huggingface.co/thinkingmachines/Inkling-2-Mini) on
disk (revision `5703cc202c340ac1bfcaa761345d5fd4cfc1d21c`: `model-00001-of-00001.safetensors`, `tokenizer.json` and
optionally `mtp.safetensors`).

```bash
export INKLING_SNAPSHOT="$HOME/models/Inkling-2-Mini"                         # the checkpoint
export DFLASH2="$HOME/models/Inkling-2-Mini-DFlash2/model.safetensors"        # the drafter, see below
scripts/build                                                                 # worker, kernels, Python venv
scripts/verify-model                                                          # optional: hash the large files once
scripts/inkling chat 'Why does a spoon look bent under water?'
```

```bash
scripts/inkling chat                                                          # terminal chat
scripts/inkling chat --document book.txt --checkpoint-dir .run/book --save book.img
scripts/inkling chat --load book.img --interactive 'Which dates should I double-check?'
```

```bash
scripts/inkling ui                                                            # chat window on http://127.0.0.1:8842/
scripts/inkling serve --port 8841                                             # local Chat Completions API (SSE)
```

- The engine reserves its whole pool at start (68.8 GiB for the full context), so stop other GPU jobs first and leave
  memory free: restoring a million-token image needs about 16 GiB more while it is checked. `GB10_CAP=65536` is enough
  for ordinary chats.
- The default drafter is DFlash 2, a third-party model
  ([incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2), revision
  `4f9088ea66c21f2b99ed657d1941c306b03e84d2`) that nothing here downloads. Without it the worker drafts with DSpark from
  the checkpoint's own `mtp.safetensors`, and without either it generates directly.
  `GB10_DRAFTER=auto|dflash2|dspark|none` chooses explicitly.
- `GB10_PROFILE=overfitting` (default) is the measured configuration. `fp8` keeps the original weight values with FP8
  keys and values, `bf16` also stores keys and values at BF16, `q5` is a smaller experimental packing, `raw` applies no
  preset. `scripts/inkling settings` prints what a profile resolves to; any `GB10_*` variable overrides its preset, and
  [docs/SETTINGS.md](docs/SETTINGS.md) lists them all. `GB10_FAR=0` reads the distant history through the previous
  packed view.
- A document image contains the text as token IDs and the live cache: handle it like the document, mount only images you
  wrote, and restore with the same model and profile.
- The window and the API bind to loopback, have no login and serve one request at a time. The API is a subset of Chat
  Completions: streaming, separate reasoning content, tool declarations and tool-call parsing; no strict grammars,
  images, logprobs or `top_p < 1`.
- Benchmarks: `scripts/first-replies NAME --sizes 4096 245760 ...` (the table above, summarised by `tools/kinds.py`),
  `scripts/speedbench` and `scripts/interleave` (the community client, alone or against another server). Start GPU jobs
  through `scripts/gpu-run`, see below.
- More: [docs/SESSION.md](docs/SESSION.md) for the clients, checkpoints, images and the worker protocol.

### A warning about load

Near a million tokens this engine keeps the bus and the GPU busy for minutes at a time, and CPU and GPU share one
memory. `scripts/gpu-run` is the lock and guard every job here was started through, and the chat scripts use it: it
serializes jobs, pauses a job whenever the GPU reaches 80 °C until it is back at 73 °C (about a second) and watches
available memory. It samples once a second through the driver's management library, because starting `nvidia-smi` for
each sample took about 60 ms and slowed the running job. The one-pass read of 1,046,000 tokens above paused 305 times.
Do not nest launchers or start a second server while one holds the lock, and never change clocks, power or thermal
limits to improve a number. An out-of-memory condition on this machine can hang it: check `MemAvailable` before opening
a large image.

## What is in the repository

| path | what |
|---|---|
| `runtime/` | The engine. `src/` the Rust worker: line protocol, session, speculative loop, images. `cuda/` the device code: the visit schedule (`model.cu`), experts (`moe.cu`), projections (`dense.cu`, `compact.cuh`), attention and the history views (`attention.cu`, `cold.cuh`, `far.cuh`), drafters (`draft.cu`, `mtp.cuh`), sampling (`sample.cu`). |
| `chat/` | Terminal chat, chat window and the local API server: tokenizer, chat template, document handling. They drive the worker over a pipe; no Python package is on the numerical path. |
| `scripts/` | `build`, `inkling` (chat, ui, serve, settings), `profile.sh` (what each profile sets), `gpu-run`, `check`, and the benchmark drivers. |
| `tools/` | Measurement programs: first replies, ledgers of bytes per round, draft replay, lookup and quality comparisons. |
| `tests/` | Independent mathematical checks of kernels and sampling, client tests, and live device checks. |
| `measurements/` | The published run records behind every number in the docs, with digests. |
| `docs/` | [ARCHITECTURE.md](docs/ARCHITECTURE.md) (the byte budget and the design that follows from it), [DRAFT.md](docs/DRAFT.md), [SESSION.md](docs/SESSION.md), [SETTINGS.md](docs/SETTINGS.md), [OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md), [QUALITY.md](docs/QUALITY.md), [BENCHMARKS.md](docs/BENCHMARKS.md). |
| `AGENTS.md` | How this was developed: the working rules and the checks a change has to pass. For humans and coding agents alike. |

## Status

Working for daily use on the one machine it was built on. The build of 2026-12-24 passed the CPU and device test suites,
the live tests under all four profiles and the sanitizer passes, whose tests contain neither the prefetch grid nor the
expert products. With the stopping rule off, its first replies are token-identical to those of the build of 2026-12-23
at all four lengths. The 800 lookup replies on the two long benchmark images, the 73 speedbench texts and InkQC on seeds
1 and 2 are also identical to that build's, the reads of 245,760 tokens reproduce the earlier images byte for byte, and
all 32 inserted codes are found ([docs/BENCHMARKS.md](docs/BENCHMARKS.md#the-build-of-2026-12-24)). Not run on this
build: the speed of `bf16`, a one-pass read of 1,046,000 tokens and the lookup test on the one-pass images, replies run
to their end after 1,046,000 tokens, InkQC seed 3, and a traced run at 966,000. Not done: vision and audio inputs, more
than one conversation at a time, strict grammars and sampling filters in the API, and a lossless default: the
`overfitting` profile trades a measured amount of fidelity for speed, and the `fp8` profile, which keeps the original
weight values, is slower. The code assumes this exact checkpoint and `sm_121a`; it will not run on another machine or
model without work, which is the point.

## Provenance of borrowed parts

- The [5090
  repository](https://github.com/engine-overfitting/inkling-2-mini-rtx5090/tree/7fffb6443262de443f756115adb6642108edf708)
  set the single-session scope and the first-reply workload and served as a reference for the model's equations. No code
  is shared: the forward pass, draft paths, verification and session state here are independent implementations.
- The target and DSpark load from the released checkpoint; the DSpark path follows the equations published in
  [vLLM](https://github.com/vllm-project/vllm). DFlash 2 is a model by incoai (Apache-2.0); its forward here was written
  from the published weights and configuration, and the weights are not included.
- [speedbench](https://github.com/knapcio/speedbench) supplies the streaming client and the document generator of the
  benchmarks, and [Inkling 2 Mini Spark Bench](https://github.com/knapcio/inkling-2-mini-spark-bench) the reference
  configurations and quality items. Neither is distributed here.

## License

Apache-2.0, see [LICENSE](LICENSE). Model files, other inference engines and benchmark repositories are separate works
under their own terms.
