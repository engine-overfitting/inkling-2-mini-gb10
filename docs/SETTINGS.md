# Settings

`scripts/inkling`, `scripts/first-replies`, `scripts/trace` and `scripts/check` source `scripts/env.sh` and then `scripts/profile.sh`. `GB10_PROFILE` selects a preset. A variable already set in the environment overrides its preset. `scripts/inkling settings` prints the resolved `GB10_*` values with `INKLING_SNAPSHOT` and `DFLASH2`. Run it with the same overrides to record a configuration. The bare worker, started directly or with `GB10_PROFILE=raw`, uses the defaults in the last column of the tables below. A dash means the profile does not set the variable, so the worker default applies.

## Profiles

| `GB10_PROFILE` | Target weights and KV |
| --- | --- |
| `overfitting` (default) | Keep the original NVFP4 expert codes. Compact the MXFP8 layers and small-row dense projections to six bits. Screen the output head at four bits and rescore a shortlist at BF16. Keep canonical FP8 KV and, for verification rounds, a rotated bit-plane view of distant global rows (`GB10_FAR=1`). Read a question of up to 256 IDs through the canonical rows (`GB10_BRIDGE=1`). Use a staged FP8 scan for big fills. Stop learned chains earlier at long context (`GB10_FLOOR`, `GB10_SIXTH`). `fast`, the earlier name, still selects it. |
| `q5` (experimental) | Start from overfitting, use five bits for the MXFP8 experts and small dense projections and read distant global rows through the packed view with three-bit keys and values. It has neither the far view nor the screen nor the long-context cutoffs. |
| `fp8` | Preserve original model weight values, including BF16 projection weights (12-bit lossless transport), with FP8 KV. |
| `bf16` | Preserve original model weight values and store KV at BF16. The checkpoint's quantized experts still use the native low-precision operations. |
| `raw` | Apply no launcher preset. This exposes the bare worker defaults for experiments. |

```bash
GB10_PROFILE=fp8 scripts/inkling chat 'What is a cache line?'
GB10_PROFILE=bf16 GB10_GUARD=0 GB10_DRAFTER=none scripts/inkling chat -t 0 'Count to five.'
```

**The overfitting target itself is approximate.** The score screen, compact projections, the distant-history view and prefill arithmetic can each change a reply. In fp8 and bf16 greedy search uses a numerical margin to skip low-scoring head tiles (`GB10_GUARD=1`). `GB10_GUARD=0` computes the full head. Even the wider presets need not agree bit for bit with other runtimes. Turning the drafter on or off also changes greedy text. See [reproducible greedy text](DRAFT.md#reproducible-greedy-text).

With an overfitting image already on disk, `GB10_PROFILE=q5 scripts/inkling chat --load book.img` answers with the smaller configuration. On a 1,046,000-token overfitting prefix the development build's 24 first replies ran at 39.92 tok/s against 37.22 for overfitting, and mean KL against the original-weight control more than doubled ([speed](BENCHMARKS.md#reply-precision-and-subsequent-turns), [KL](QUALITY.md#the-optional-q5-profile)). A fresh read with q5 can also change the document state.

## Files and the launcher

| Variable | Default | Meaning |
| --- | --- | --- |
| `INKLING_SNAPSHOT` | `$HOME/models/Inkling-2-Mini` | Checkpoint directory with `model-00001-of-00001.safetensors`, `tokenizer.json` and optionally `mtp.safetensors`. |
| `DFLASH2` | `$HOME/models/Inkling-2-Mini-DFlash2/model.safetensors` if readable | DFlash2 drafter file. An empty value disables discovery. |
| `INKLING_BIN` | `runtime/target/release/inkling-gb10` | Worker executable. Set an absolute path after `scripts/build --client-only`. |
| `CUDA_HOME` | `/usr/local/cuda` | CUDA toolkit for the build. |
| `GB10_START_C` | 70 | `scripts/gpu-run` waits until the GPU is at or below this temperature before starting a job. |
| `GB10_WARM_C` | 80, at most 84 | The launcher pauses the job's process group at this temperature and resumes it at the lower of 73 and the value minus 5. |
| `GB10_INTERVAL` | 1 s, from 0.2 to 2 | Sampling interval of the launcher. |
| `GB10_MONITOR` | unset | CSV file for the launcher's samples: time, available GiB, temperature, SM clock, power and utilization. |
| `GB10_INTERACTIVE` | 1 under `scripts/inkling chat` | The launcher passes Ctrl-C to the client, which stops the reply at a verified round. |

The launcher also refuses to start a job with less than 8 GiB available and stops it at 88 °C or below 4 GiB available.

## Capacity and proposals

| Variable | overfitting | q5 | fp8 | bf16 | Worker | Meaning |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `GB10_CAP` | — | — | — | — | 1,048,576 | Tokens of session storage reserved at start, from 1 to 1,048,576. See [choosing a capacity](ARCHITECTURE.md#choosing-a-capacity). |
| `GB10_DRAFTER` | auto | auto | auto | auto | auto | `auto`, `dflash2`, `dspark` or `none`. `auto` takes DFlash2 when `DFLASH2` is set, DSpark when `mtp.safetensors` exists, and otherwise generates directly. |
| `GB10_WIDTH` | 7 | 7 | 7 | 7 | 4 | Maximum learned proposals per round, 0 to 7. Without a drafter it is 0. |
| `GB10_FRAME` | 1 | 1 | 1 | 1 | 0 | The chat client proposes the assistant role and channel markers in the last prompt chunk. With `GB10_DRAFTER=none` set it to 0 as well. |
| `GB10_MATCH` | — | — | — | — | 8 | Length of the suffix that a copy proposal must match, 4 to 8. |
| `GB10_COPY` | — | — | — | — | on | 0 disables copy proposals. |
| `GB10_EXTEND` | 1 | 1 | — | — | off | Append the continuation found where a learned draft ends in a place the session has seen. |
| `GB10_AUTO` | 1 | 1 | 1 | 1 | off | Stop a learned chain when the product of survival estimates falls below the cutoff. Without it no cutoff applies. |
| `GB10_THRESHOLD` | 0.40 | 0.40 | 0.40 | 0.40 | 0.29 at T=0, else 0.36 | Base cutoff. The cutoff at position `pos` is `GB10_THRESHOLD / (1 + pos / 520000)`. |
| `GB10_SURPRISE` | 1 | 1 | 1 | 1 | off | At positive temperature a rare draw lowers the survival estimate of the positions after it. |
| `GB10_FLOOR` | 0.26 | — | — | — | 0 | Lower bound of the adaptive cutoff. With the defaults it binds from about 280,000 tokens. |
| `GB10_SIXTH` | 0.50 | — | — | — | 0 | Cutoff for the proposal that would make the sixth verification row, while the floor binds and the far view reads distant tiles. See [cutoffs at long context](OPTIMIZATIONS.md#cutoffs-at-long-context). |
| `GB10_DRAFT_BITS` | 4 | 4 | 4 | 4 | 8 | Bits of the drafter's feed-forward weights. |
| `GB10_DRAFT_ATTN` | 6 | 6 | — | — | as `GB10_DRAFT_BITS` | Bits of the drafter's attention, convolution and feature projections. |
| `GB10_DRAFT_SCREEN` | 4 | 4 | 4 | 4 | 0 | Candidates per bin kept by the drafter's vocabulary screen. 0 computes the whole draft head. |
| `GB10_MTP_WINDOW` | — | — | — | — | 0 | DSpark's middle layer: 0 keeps a 2,047-row BF16 history, 1048576 projects all committed rows into a separate FP8 cache. See [where proposals come from](DRAFT.md#where-proposals-come-from). |

## Target precision

| Variable | overfitting | q5 | fp8 | bf16 | Worker | Meaning |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `GB10_MX` | 6 | 5 | 8 | 8 | 8 | MXFP8 expert weights: 5- or 6-bit codebook indices, or 8 for the original codes. |
| `GB10_SCALE6` | 1 | 1 | 1 | 1 | off | Six-bit transport of the NVFP4 scales on the short path. The original bytes round-trip. |
| `GB10_DENSE` | 6 | 5 | 12 | 12 | 16 | Attention and small dense projections: 4-, 5- or 6-bit codes, 8 bits, 12-bit lossless transport, or 16 for BF16 as stored. |
| `GB10_HEAD` | 4 | 4 | 12 | 12 | 16 | Output head, in the same formats. |
| `GB10_HEAD_REFINE` | 8 | 8 | — | — | 0 | At positive temperature, rescore the top entries per bin of the four-bit head at BF16. |
| `GB10_GREEDY_SCREEN` | 8 | 8 | — | — | 0 | At temperature 0, candidates per bin kept after a two-bit proxy and checked at BF16. |
| `GB10_GUARD` | — | — | 1 | 1 | off | At temperature 0, skip low-scoring head tiles by a numerical margin. 0 computes the full head. |
| `GB10_BF16_KV` | — | — | — | 1 | off | Store KV at BF16 instead of FP8. |

## Distant history

| Variable | overfitting | q5 | fp8 | bf16 | Worker | Meaning |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `GB10_KV4` | 1 | 1 | — | — | off | Derive a compressed view of distant global rows. 0 reads every row from canonical FP8. |
| `GB10_HOT` | 16384 | 16384 | — | — | 16384 | Recent positions always read from canonical rows. Distant tiles exist from position `GB10_HOT` + 2,048, 18,432 by default. |
| `GB10_FAR` | 1 | — | — | — | off | Verification rounds read distant tiles through the rotated bit-plane view (`runtime/cuda/far.cuh`). 0 restores the screened packed path. Needs `GB10_KV4`. See [the far view](OPTIMIZATIONS.md#a-rotated-bit-plane-view-of-distant-tiles). |
| `GB10_FAR_T1`, `GB10_FAR_T2` | — | — | — | — | 9.5, 5 | Far view: margins in nats below a row's bound within which a tile is read at its first and second wider tier. |
| `GB10_COLD_BITS` | 43 | 3 | — | — | 4 | Packed view: key and value bits, 4, 3, 43 (4-bit keys, 3-bit values) or 34. With `GB10_FAR` the packed view is reserved only for `GB10_BRIDGE=2` or the census. |
| `GB10_SCREEN_SKIP` | 12 | — | — | — | 0 | Packed path: margin in nats below which a distant tile adds only its packed-score mass and reads no values. Verification rounds ignore it while `GB10_FAR` is on. See [screening distant tiles](OPTIMIZATIONS.md#screening-distant-tiles). |
| `GB10_SCREEN_REFINE` | — | — | — | — | 0 | Packed path: margin within which a distant tile is reread from canonical FP8. |
| `GB10_BRIDGE` | 1 | 1 | 1 | 1 | 0 | A question of 17 to 256 IDs after a long history. 0 reads it in one pass, 1 splits it over the history and reads canonical FP8 rows, 2 splits it and reads the packed view. 2 was the earlier overfitting default, used for every speed number published before the change. See [the question read](BENCHMARKS.md#the-question-read-gb10_bridge). |
| `GB10_PARTS` | 128 | 128 | — | — | 1024 | Largest split count of a global scan, 32 to 1,024. |
| `GB10_FAST_FILL` | 1 | 1 | — | — | off | Staged FP8 scan of distant K and V for prompt fills. |
| `GB10_FILL_SKIP` | — | — | — | — | 1 | 0 selects the previous fill kernel without the zero-page vote. See [reading the document](OPTIMIZATIONS.md#reading-the-document). |

## Kernel paths with unchanged results

These change how kernels are fused or scheduled. The checks recorded in [the optimization notes](OPTIMIZATIONS.md) found the same token IDs or logits with and without them.

| Variable | overfitting | q5 | fp8 | bf16 | Worker | Meaning |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `GB10_TIGHT` | 15 | 15 | 15 | 15 | 0 | Bit flags for short rows: 1 trims unneeded attention work, 2 writes histories inline, 4 and 8 fuse the mixing kernels. |
| `GB10_PREFILL_TILE` | 3 | 3 | 3 | 3 | 1 | Adjacent weight tiles per warp in prompt-sized expert products, 1 or 3. |
| `GB10_BLEND` | 1 | 1 | 1 | 1 | off | Apply and normalize both controller outputs in one launch for prompt rows. |
| `GB10_PAIR` | 1 | 1 | — | — | off | Write normalized controller inputs while forming the FP32 mixtures on prompt passes. |
| `GB10_RELATIVE` | 1 | 1 | 1 | — | 0 | Compute the relative-position terms inside the local attention path for prompt chunks over 256 rows. |
| `GB10_EARLY` | 1 | 1 | 1 | 1 | 0 | Programmatic dependent launch inside the verification graph. |
| `GB10_WARM_EXPERTS` | 4096 | 4096 | 4096 | 4096 | 0 | Bytes of each expert warp's tile stream requested into L2 before it waits. |
| `GB10_WARM` | 4096 | 4096 | 4096 | 4096 | 0 | The same for each dense product. |
| `GB10_BLEND3` | 1 | 1 | 1 | 1 | 0 | The three attention-side controller blends of a visit in shared launches. |
| `GB10_GATES` | 1 | 1 | 1 | 1 | 0 | Controller gain and forget products in a kernel that reproduces the cuBLAS bits for 2 to 16 rows. |

## Diagnostics

`GB10_TRACE=1` writes each round's width, commit count, draft and verifier milliseconds to stderr, and `GB10_TRAFFIC=1` adds the routed demand that `tools/ledger.py` reads ([ledger](ARCHITECTURE.md#start-with-bytes)). `GB10_OVERLAP=1` also logs the target probability of each proposal atom ([diagnosing acceptance](DRAFT.md#diagnosing-acceptance)). `GB10_SCREEN_CENSUS=FILE` writes tile shares and errors of the distant readers, eager only with `GB10_GRAPH=0`, and reserves the packed view. `GB10_FAR_BENCH=1` with `GB10_GRAPH=0` times the far kernel per call.

Developer switches, not for normal use: `GB10_STRIPE` (the scan kernels' tile interleaving, on by default; it is not the sixth-row cutoff), `GB10_PIPE`, `GB10_EXPERT_SWAP`, `GB10_EXPERT_WARPS`, `GB10_WARM_GATES`, `GB10_SPLITS`, `GB10_GROUP`, `GB10_PADDING`, `GB10_READERS`, `GB10_COLUMNS`, `GB10_FILL_FROM`, `GB10_FILL_FENCES`, `GB10_FAR_K1`, `GB10_FAR_VBITS`, `GB10_FAR_SCREEN`, `GB10_FAR_ROWS`, `GB10_FAR_PIPE`, `GB10_FAR_PARTS2`, `GB10_MTP_KEEP`, `GB10_PERTURB`, `GB10_PROBE_HIDDEN` and `GB10_FORCE` in the worker; `GB10_EXTENDED` and `GB10_HEAD_STUDY` in the CUDA tools; `GB10_COMPARE_MIXED`, `GB10_COMPARE_OVERFITTING` (earlier `GB10_COMPARE_FAST`) and `GB10_COMPARE_THREE` in `scripts/compare-replies`; `GB10_CUBLAS_DIR` in `scripts/interleave`. `tests/settings.py` fails when the Rust worker and the CUDA code read the same name without an entry in its list of shared names.
