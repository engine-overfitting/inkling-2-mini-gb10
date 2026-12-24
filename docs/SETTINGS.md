# Settings

`scripts/inkling`, `scripts/first-replies`, `scripts/trace` and `scripts/check` source `scripts/env.sh` and then `scripts/profile.sh`. `GB10_PROFILE` selects a preset. A variable already set in the environment overrides its preset. `scripts/inkling settings` prints the resolved `GB10_*` values with `INKLING_SNAPSHOT` and `DFLASH2`. Run it with the same overrides to record a configuration. The bare worker, started directly or with `GB10_PROFILE=raw`, uses the defaults in the last column of the tables below. A dash means the profile does not set the variable, so the worker default applies.

## Profiles

| `GB10_PROFILE` | Target weights and KV |
| --- | --- |
| `overfitting` (default) | Keep the original NVFP4 expert codes. Compact the MXFP8 layers and small-row dense projections to six bits. Screen the output head at four bits and rescore a shortlist at BF16. Keep canonical FP8 KV and, for verification rounds, a rotated bit-plane view of distant global rows (`GB10_FAR=1`). Read a question of up to 256 IDs through the canonical rows (`GB10_BRIDGE=1`). Use a staged FP8 scan for big fills. Stop learned chains by a calibrated estimate below 280,000 tokens (`GB10_CALIBRATED`) and by fixed cutoffs beyond (`GB10_FLOOR`, `GB10_SIXTH`). `fast`, the earlier name, still selects it. |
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
| `GB10_NVML` | 1 | The launcher reads its samples through the driver's management library. 0, or a library that does not load or answer, starts `nvidia-smi` for each sample, which takes about 60 ms and [slows the running job](OPTIMIZATIONS.md#fewer-resident-blocks-for-the-expert-products). |
| `GB10_MONITOR` | unset | CSV file for the launcher's samples: time, available GiB, temperature, SM clock, power and utilization. |
| `GB10_INTERACTIVE` | 1 under `scripts/inkling chat` | The launcher passes Ctrl-C to the client, which stops the reply at a verified round. |
| `GB10_IMAGE_DIRECT` | 1 | Session images bypass the page cache (`O_DIRECT`). `mount` takes the parts of the file that are already cached from the cache and reads the rest directly. `save` writes whole file blocks directly. 0, or a filesystem without direct transfers, goes through the page cache. The bytes are the same. See [images past the page cache](SESSION.md#images-past-the-page-cache). |

The launcher also refuses to start a job with less than 8 GiB available and stops it at 88 °C or below 4 GiB available.

## Capacity and proposals

| Variable | overfitting | q5 | fp8 | bf16 | Worker | Meaning |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `GB10_CAP` | — | — | — | — | 1,048,576 | Tokens of session storage reserved at start, from 1 to 1,048,576. See [choosing a capacity](ARCHITECTURE.md#choosing-a-capacity). |
| `GB10_DRAFTER` | auto | auto | auto | auto | auto | `auto`, `dflash2`, `dspark` or `none`. `auto` takes DFlash2 when `DFLASH2` is set, DSpark when `mtp.safetensors` exists, and otherwise generates directly. |
| `GB10_WIDTH` | 7 | 7 | 7 | 7 | 4 | Maximum learned proposals per round, 0 to 7. Without a drafter it is 0. |
| `GB10_FRAME` | 1 | 1 | 1 | 1 | 0 | The chat client proposes the assistant role and channel markers in the last prompt chunk. With `GB10_DRAFTER=none` set it to 0 as well. |
| `GB10_MATCH` | — | — | — | — | 8 | Length of the suffix that a copy proposal must match, 4 to 8. |
| `GB10_SOURCES` | — | — | — | — | 1 | Earlier places of a matched suffix that a copy proposal compares, 1 to 1024. It copies from the one whose preceding text agrees longest with the current text, up to 64 tokens. 1 takes the latest place. Values above 1 cost four bytes per session token. See [longer copy matches](OPTIMIZATIONS.md#a-calibrated-stopping-rule-and-longer-copy-matches). |
| `GB10_COPY` | — | — | — | — | on | 0 disables copy proposals. |
| `GB10_EXTEND` | 1 | 1 | — | — | off | Append the continuation found where a learned draft ends in a place the session has seen. |
| `GB10_AUTO` | 1 | 1 | 1 | 1 | off | Stop a learned chain when the product of survival estimates falls below the cutoff. Without it no cutoff applies. |
| `GB10_THRESHOLD` | 0.40 | 0.40 | 0.40 | 0.40 | 0.29 at T=0, else 0.36 | Base cutoff. The cutoff at position `pos` is `GB10_THRESHOLD / (1 + pos / 520000)`. |
| `GB10_SURPRISE` | 1 | 1 | 1 | 1 | off | At positive temperature a rare draw lowers the survival estimate of the positions after it. |
| `GB10_FLOOR` | 0.26 | — | — | — | 0 | Lower bound of the adaptive cutoff. With the defaults it binds from about 280,000 tokens. |
| `GB10_SIXTH` | 0.50 | — | — | — | 0 | Cutoff for the proposal that would make the sixth verification row, while the floor binds and the far view reads distant tiles. See [cutoffs at long context](OPTIMIZATIONS.md#cutoffs-at-long-context). |
| `GB10_CALIBRATED` | 1 | — | — | — | 0 | With `GB10_AUTO=1` and DFlash2 at temperature 1: stop a chain where a calibrated survival estimate falls below the share of a committed token's time that the next row costs, instead of at the cutoffs above. The value scales these shares, 0 to 4; 1 is the measured cost, 0 is off. See [a calibrated stopping rule](OPTIMIZATIONS.md#a-calibrated-stopping-rule-and-longer-copy-matches). |
| `GB10_CALIBRATED_BELOW` | 280000 | — | — | — | 0 | The calibrated rule applies while the session is shorter than this many tokens; from there on the cutoffs above apply. 0: no limit. 280,000 is where `GB10_FLOOR` starts to bind with the default cutoffs. The limit was chosen after the rule had been measured at 4,096, 245,760 and 1,046,000 tokens; no length between the last two was measured. See [the stopping rule with the captured drafter](OPTIMIZATIONS.md#the-stopping-rule-with-the-captured-drafter). |
| `GB10_DRAFT_BITS` | 4 | 4 | 4 | 4 | 8 | Bits of the drafter's feed-forward weights. |
| `GB10_DRAFT_ATTN` | 6 | 6 | — | — | as `GB10_DRAFT_BITS` | Bits of the drafter's attention, convolution and feature projections. Four and five bits were [measured and not adopted](OPTIMIZATIONS.md#cheaper-draft-weights-that-were-not-adopted). |
| `GB10_DRAFT_SCREEN` | 4 | 4 | 4 | 4 | 0 | Candidates per bin kept by the drafter's vocabulary screen. 0 computes the whole draft head. |
| `GB10_DRAFT_FUSE` | 1 | 1 | — | — | 0 | 1 runs DFlash2's query block as one captured graph of fused kernels with its own attention kernel. It needs `GB10_DRAFT_SCREEN` and 4- to 6-bit draft weights, otherwise the separate kernels run. Candidates and scores can differ in rounding. See [the captured drafter](OPTIMIZATIONS.md#one-captured-graph-for-the-drafter). |
| `GB10_DRAFT_KV8` | 1 | 1 | — | — | 0 | With `GB10_DRAFT_FUSE`, keep DFlash2's keys and values as eight-bit integers with one scale per head and position. 0 keeps BF16. |
| `GB10_DRAFT_SHARE` | 1 | — | — | — | 0 | With `GB10_DRAFT_FUSE`, project the newly committed rows in the same launch as the query block, so that the drafter's key and value weights are read once per proposal instead of twice. The proposals are the same bits. See [where a draft step spends its time](OPTIMIZATIONS.md#where-a-draft-step-spends-its-time). |
| `GB10_MTP_WINDOW` | — | — | — | — | 0 | DSpark's middle layer: 0 keeps a 2,047-row BF16 history, 1048576 projects all committed rows into a separate FP8 cache. See [where proposals come from](DRAFT.md#where-proposals-come-from). |

## Target precision

| Variable | overfitting | q5 | fp8 | bf16 | Worker | Meaning |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `GB10_MX` | 6 | 5 | 8 | 8 | 8 | MXFP8 expert weights: 5- or 6-bit codebook indices, or 8 for the original codes. |
| `GB10_SCALE6` | 1 | 1 | 1 | 1 | off | Six-bit transport of the NVFP4 scales on the short path. The original bytes round-trip. |
| `GB10_DENSE` | 6 | 5 | 12 | 12 | 16 | Attention and small dense projections: 4-, 5- or 6-bit codes, 8 bits, 12-bit lossless transport, or 16 for BF16 as stored. |
| `GB10_HEAD` | 4 | 4 | 12 | 12 | 16 | Output head, in the same formats. |
| `GB10_HEAD_REFINE` | 8 | 8 | — | — | 0 | At positive temperature, rescore the top entries per bin of the four-bit head at BF16. |
| `GB10_HEAD_SCREEN` | — | — | — | — | 0 | Experimental. At positive temperature, replaces the head by a calibrated two-bit proxy and rescores at BF16 the tokens whose estimated probability at temperature 1 is at least one over this value, up to 16,384 per row. 0 keeps `GB10_HEAD` and `GB10_HEAD_REFINE`. See [the proxy head](OPTIMIZATIONS.md#a-sampling-head-from-the-two-bit-proxy-optional). |
| `GB10_HEAD_PINS` | — | — | — | — | 0 | Experimental. With `GB10_HEAD_SCREEN`, always rescore at BF16 this many output rows (at most 4,096), those whose two-bit code leaves out the most energy. 256 removes the largest errors of the proxy. The pair measured best at temperatures up to 1 is 256 with `GB10_HEAD_SCREEN=1000000000`. At 1.5 the default head is closer to the BF16 head; nothing was measured between 1 and 1.5. See [pinned rows and a lower floor](OPTIMIZATIONS.md#pinned-rows-and-a-lower-floor). |
| `GB10_HEAD_FLOOR` | — | — | — | — | 0 | Experimental. At positive temperature, replaces the top entries per bin of `GB10_HEAD_REFINE` by a probability floor: the tokens to which `GB10_HEAD` gives a probability at temperature 1 of at least one over this value are rescored at BF16, up to 2,048 per row. `GB10_HEAD_SCREEN` takes precedence. |
| `GB10_GREEDY_SCREEN` | 8 | 8 | — | — | 0 | At temperature 0, candidates per bin kept after a two-bit proxy and checked at BF16. |
| `GB10_GUARD` | — | — | 1 | 1 | off | At temperature 0, skip low-scoring head tiles by a numerical margin. 0 computes the full head. |
| `GB10_BF16_KV` | — | — | — | 1 | off | Store KV at BF16 instead of FP8. |

## Distant history

| Variable | overfitting | q5 | fp8 | bf16 | Worker | Meaning |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `GB10_KV4` | 1 | 1 | — | — | off | Derive a compressed view of distant global rows. 0 reads every row from canonical FP8. |
| `GB10_HOT` | 16384 | 16384 | — | — | 16384 | Recent positions always read from canonical rows. Distant tiles exist from position `GB10_HOT` + 2,048, 18,432 by default. See [a smaller hot window](OPTIMIZATIONS.md#a-smaller-hot-window). |
| `GB10_FAR` | 1 | — | — | — | off | Verification rounds read distant tiles through the rotated bit-plane view (`runtime/cuda/far.cuh`). 0 restores the screened packed path. Needs `GB10_KV4`. See [the far view](OPTIMIZATIONS.md#a-rotated-bit-plane-view-of-distant-tiles). |
| `GB10_FAR_T1`, `GB10_FAR_T2` | — | — | — | — | 9.5, 5 | Far view: margins in nats below a row's bound within which a tile is read at its first and second wider tier. |
| `GB10_FAR_SHARE` | 2 | — | — | — | off | Far view: 1 reads the tiles of a round of six or more rows once per block of threads, through shared memory (`far_share`), 2 also those of one to five rows. 3 is 2 with less shared memory per block, so that more blocks run at once on an SM: `far_solo` for one to five rows, a smaller `far_share` for more. 0 is the earlier pair of kernels. Results are bitwise the same. 3 is not the default because beside the prefetch grid (`GB10_HERALD`) it takes the grid's gain away at 1,046,000 tokens; without the grid, 3 with `GB10_FAR_ORDER=1` took 0.4 to 0.5 ms per round less than 2 without the order ([the measurement](OPTIMIZATIONS.md#the-grid-and-the-far-read-together)). See [one read for all stripes](OPTIMIZATIONS.md#one-read-for-all-stripes) and [the order of the parts and smaller blocks](OPTIMIZATIONS.md#the-order-of-the-parts-and-smaller-blocks). |
| `GB10_FAR_ORDER` | 1 | — | — | — | off | Far view: 1 starts the parts of a distant read in the order of the bytes they read in the previous round, longest first. Needs `GB10_FAR_SHARE`. Results are bitwise the same. See [the order of the parts and smaller blocks](OPTIMIZATIONS.md#the-order-of-the-parts-and-smaller-blocks). |
| `GB10_COLD_BITS` | 43 | 3 | — | — | 4 | Packed view: key and value bits, 4, 3, 43 (4-bit keys, 3-bit values) or 34. With `GB10_FAR` the packed view is reserved only for `GB10_BRIDGE=2` or the census. |
| `GB10_SCREEN_SKIP` | 12 | — | — | — | 0 | Packed path: margin in nats below which a distant tile adds only its packed-score mass and reads no values. Verification rounds ignore it while `GB10_FAR` is on. See [screening distant tiles](OPTIMIZATIONS.md#screening-distant-tiles). |
| `GB10_SCREEN_REFINE` | — | — | — | — | 0 | Packed path: margin within which a distant tile is reread from canonical FP8. |
| `GB10_BRIDGE` | 1 | 1 | 1 | 1 | 0 | A question of 17 to 256 IDs after a long history. 0 reads it in one pass, 1 splits it over the history and reads canonical FP8 rows, 2 splits it and reads the packed view. 2 was the earlier overfitting default, used for every speed number published before the change. See [the question read](BENCHMARKS.md#the-question-read-gb10_bridge). |
| `GB10_PARTS` | 128 | 128 | — | — | 1024 | Largest split count of a global scan, 32 to 1,024. |
| `GB10_FAST_FILL` | 1 | 1 | — | — | off | Staged FP8 scan of distant K and V for prompt fills. |
| `GB10_FILL_SKIP` | — | — | — | — | 1 | 0 selects the previous fill kernel without the zero-page vote. See [reading the document](OPTIMIZATIONS.md#reading-the-document). |
| `GB10_FILL_RING` | — | — | — | — | 0 | Prompt fills: 1 copies the staged distant pages into a ring in shared memory that all warps of a block read, 0 loads them from every warp. Same bits. With 1 `GB10_FILL_SKIP` has no effect: zero pages are always skipped. Together with the next setting and `GB10_PROMPT_PIECES` a chunk at 245,760 tokens takes 25% less time, but long reads peaked at 87 °C instead of 84, and `scripts/gpu-run` stops a job at 88. Off in every profile for that reason. See [prompt chunks through shared memory](OPTIMIZATIONS.md#prompt-chunks-through-shared-memory). |
| `GB10_FILL_WINDOW` | 1 | — | — | — | 0 | The same ring for the canonical tiles of a prompt chunk that need the causal mask or relative terms: the window of a local visit (with `GB10_RELATIVE` and more than 256 rows) and the recent end of a global one (with `GB10_FAST_FILL`). Same bits. See [prompt chunks through shared memory](OPTIMIZATIONS.md#prompt-chunks-through-shared-memory). |

## Kernel paths with unchanged results

These change how kernels are fused or scheduled. The checks recorded in [the optimization notes](OPTIMIZATIONS.md) found the same token IDs or logits with and without them.

| Variable | overfitting | q5 | fp8 | bf16 | Worker | Meaning |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `GB10_TIGHT` | 15 | 15 | 15 | 15 | 0 | Bit flags for short rows: 1 trims unneeded attention work, 2 writes histories inline, 4 and 8 fuse the mixing kernels. |
| `GB10_PREFILL_TILE` | 3 | 3 | 3 | 3 | 1 | Adjacent weight tiles per warp in prompt-sized expert products, 1 or 3. |
| `GB10_PROMPT_PIECES` | 32 | — | — | — | 0 | Pieces of the expert up product of a prompt step of 4,096 rows, 0 or 2 to 256, and proportionally fewer for shorter steps above 256 rows. Each piece is encoded for the down product before the next one runs, so its output stays in L2. Needs `GB10_PREFILL_TILE=3` and 43 MB more device memory. 0 runs each product in one launch. See [prompt chunks through shared memory](OPTIMIZATIONS.md#prompt-chunks-through-shared-memory). |
| `GB10_BLEND` | 1 | 1 | 1 | 1 | off | Apply and normalize both controller outputs in one launch for prompt rows. |
| `GB10_PAIR` | 1 | 1 | — | — | off | Write normalized controller inputs while forming the FP32 mixtures on prompt passes. |
| `GB10_RELATIVE` | 1 | 1 | 1 | — | 0 | Compute the relative-position terms inside the local attention path for prompt chunks over 256 rows. |
| `GB10_EARLY` | 1 | 1 | 1 | 1 | 0 | Programmatic dependent launch inside the verification graph. |
| `GB10_WARM_EXPERTS` | 4096 | 4096 | 4096 | 4096 | 0 | Bytes of each expert warp's tile stream requested into L2 before it waits. |
| `GB10_WARM_UP` | 8192 | 8192 | — | — | as `GB10_WARM_EXPERTS` | The same request for the up products alone, whose streams are twice as long. More than 4,096 bytes helps only with few blocks per SM. |
| `GB10_WARM` | 4096 | 4096 | 4096 | 4096 | 0 | The same for each dense product. |
| `GB10_UP_BLOCKS`, `GB10_DOWN_BLOCKS` | 4 | 4 | — | — | 0 | Blocks per SM of the expert up and down products in a verification round, 0 to 12, set through an unused shared memory request. 0 leaves the limit to the register file, 12 blocks. See [the measurements](OPTIMIZATIONS.md#fewer-resident-blocks-for-the-expert-products). |
| `GB10_BLEND3` | 1 | 1 | 1 | 1 | 0 | The three attention-side controller blends of a visit in shared launches. |
| `GB10_GATES` | 1 | 1 | 1 | 1 | 0 | Controller gain and forget products in a kernel that reproduces the cuBLAS bits for 2 to 16 rows. |
| `GB10_FUSE` | 47 | 1007 | 1007 | 1007 | 0 | Bit flags for the small launches of the verification graph (up to 16 rows, same bits out): 1 attention-side convolution inside the MoE-side mix, 2 block update inside the next visit's mixes, with the controller messages and their norms, 4 query preparation with the relative-position product in place of cuBLAS, 8 key and value preparation beside it, 16 route selection, grouping and input encoding in one launch (no gain, off), 32 the gate kernel applies the blend. The next four keep the launches and shorten their waits: 64 controller and router weights are read through 12-bit lossless planes, 128 the mixes and the query preparation request operands no running launch writes into L2 before they wait, 256 the eight-bit encoders issue every load before their first store, 512 the encoder between the two expert products starts only after the up product has drained. See [fused launches](OPTIMIZATIONS.md#fewer-medium-sized-launches) and, for 64 to 512, [shorter waits in the small launches](OPTIMIZATIONS.md#shorter-waits-in-the-small-launches). The overfitting profile leaves 64 to 512 out: beside the grid of `GB10_HERALD` they measured no gain, and 64 takes the grid's gain away ([the two together](OPTIMIZATIONS.md#the-grid-and-the-shorter-waits-together)). |
| `GB10_HERALD` | 7 | — | — | — | 0 | Bit flags: one small grid beside the verification graph requests weights into L2 while the small kernels run, 1 the next visit's input projections, 2 the output projection (not before the global scan of a history of more than 8,192 rows), 4 ahead of them the weights of those small kernels. It writes nothing. It acts only in captured graphs. See [requesting the next weights while the small kernels run](OPTIMIZATIONS.md#requesting-the-next-weights-while-the-small-kernels-run) and, before combining it with bits 64 to 512 of `GB10_FUSE`, [the two together](OPTIMIZATIONS.md#the-grid-and-the-shorter-waits-together). |
| `GB10_HERALD_BLOCKS` | — | — | — | — | 4 | Blocks of that grid, 1 to 16. Each asks for one 4 KiB piece at a time, so this sets the request rate: with 1 or 2 it falls behind the products, with 8 or more it delays the small kernels. |
| `GB10_HERALD_AT` | — | — | — | — | 0 | The down product reports to it when this block, counted back from the last one with a job, has finished. |

## Diagnostics

`GB10_TRACE=1` writes each round's width, commit count, draft and verifier milliseconds to stderr, and `GB10_TRAFFIC=1` adds the routed demand that `tools/ledger.py` reads ([ledger](ARCHITECTURE.md#start-with-bytes)). `GB10_TRAFFIC=2` also writes the expert batches of each visit. `GB10_OVERLAP=1` also logs the target probability of each proposal atom ([diagnosing acceptance](DRAFT.md#diagnosing-acceptance)). `GB10_SCREEN_CENSUS=FILE` writes tile shares and errors of the distant readers, eager only with `GB10_GRAPH=0`, and reserves the packed view. `GB10_CENSUS_ARMS="t1,t2,flags,bits,hot;..."` replaces the census's list of far-view arms: the two margins, the flags and screen bits of `runtime/cuda/far.cuh`, and a hot window at or above `GB10_HOT` (0 for the same). `tools/margins.py` searches such a census for per-visit margins. `GB10_CLOCK=1` writes one line per verification round to stderr: rows, host microseconds until the graph is submitted, until it is done and until the sampled IDs are back, then the device spans of the graph, the gap after it and the sampling kernels. With DFlash2's captured block `GB10_CLOCK=1` also writes a `DRAFTED` line per learned proposal, in device microseconds: from the last sampled ID to the first draft launch, the input projection, the query block, and from its end to the start of the next verification. `GB10_FAR_BENCH=1` with `GB10_GRAPH=0` times the far kernel per call.

Developer switches, not for normal use: `GB10_STRIPE` (the scan kernels' tile interleaving, on by default; it is not the sixth-row cutoff), `GB10_PIPE`, `GB10_SYNC` (how the host waits for the device: 0 automatic, 1 spin, 2 yield, 4 block), `GB10_EXPERT_SWAP`, `GB10_EXPERT_WARPS`, `GB10_WARM_GATES`, `GB10_SPLITS`, `GB10_GROUP`, `GB10_PADDING`, `GB10_READERS`, `GB10_COLUMNS`, `GB10_FILL_FROM`, `GB10_FILL_FENCES`, `GB10_FAR_K1`, `GB10_FAR_VBITS`, `GB10_FAR_SCREEN`, `GB10_FAR_ROWS`, `GB10_FAR_PIPE`, `GB10_FAR_PARTS2`, `GB10_MTP_KEEP`, `GB10_PERTURB`, `GB10_PROBE_HIDDEN` and `GB10_FORCE` in the worker; `GB10_EXTENDED` and `GB10_HEAD_STUDY` in the CUDA tools; `GB10_COMPARE_MIXED`, `GB10_COMPARE_OVERFITTING` (earlier `GB10_COMPARE_FAST`) and `GB10_COMPARE_THREE` in `scripts/compare-replies`; `GB10_CUBLAS_DIR` in `scripts/interleave`. `tests/settings.py` fails when the Rust worker and the CUDA code read the same name without an entry in its list of shared names.
