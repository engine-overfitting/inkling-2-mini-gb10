# A session on GB10

The unit of work is a first reply to one conversation. The target cost is wall time per committed token. One verifier step reads the weights used by a group of proposed positions, reads the same conversation history for all of them, and commits only a prefix. Accepting one more proposal is useful only when it saves more time on the next step than the extra work it adds here.

## Start with bytes

We used `scripts/probe-device` to characterize the GB10. Here are the [individual runs](../measurements/machine.txt) of the underlying microbenchmarks. Each test isolates one operation. In particular an MMA loop with operands already in registers gives an instruction throughput limit. A matrix product that must fetch its operands is a different workload.

| Workload | Observed on this GB10 |
| --- | ---: |
| Read 1 GiB, three passes | 230.4–234.0 GB/s |
| Copy 1 GiB, counting both directions | 223.5–224.1 GB/s |
| Read 8–16 MiB, within the 24 MiB L2 | 1.24–1.41 TB/s |
| Read 1 GiB alongside 0 / 1 / 4 / 8 / 16 CPU readers | 231 / 224 / 205 / 188 / 176 GB/s |
| cuBLAS BF16 GEMM, square 6,144 | 99.7 TFLOP/s |
| MXFP8 / NVFP4 register MMA, FP32 accumulation | 231 / 463 TFLOP/s |
| Empty kernel, mean interval over 10,000 launches | 2.03 µs |
| Local storage, two 3 GiB transfers | 5.4 / 5.5 GB/s |

The CPU sweep uses 64 MiB per reader and runs in both orders. The table gives the ascending sweep. Storage can be checked separately with `scripts/probe-device --disk`, which makes two direct reads of the local archive. This instruction needs a filesystem that supports `O_DIRECT`. A full load also has to parse metadata, prepare alternate weight layouts and populate the device allocation.

Dividing the byte count by 231 GB/s gives a planning estimate for a streaming kernel.

* One expert handles 2,304 inputs and 1,152 intermediate channels. The fused gate and up projection and the down projection total 7,962,624 weights. In NVFP4 each expert costs 4,478,976 bytes including uncompressed block scales. Eight different experts at each of 44 visits alone would read 1.58 GB for one token.
* The four remaining visits use MXFP8. The equivalent cost there is 8,211,456 bytes per expert. Additional proposed tokens can share reads of already selected experts.
* The attention projections account for about 1.29 billion weight elements per step. The output matrix alone has 201,024 × 2,304 elements. A shared weight read can cover eight positions.
* Each global position has eight KV heads, 128 channels, both K and V, and eight visits. This is 16 KiB per position in FP8 or 16 GiB at 1,048,576 positions. A first-order estimate for one full scan is 74 ms. The derived four-bit view with one FP16 scale per 32 channels needs 9 KiB per distant position. Keeping four bits for K and three for V gives 8 KiB, or 37 ms for a full scan at 231 GB/s before protecting the first 1,024 and most recent 16,384 positions, page rounding, local work and rereads. The far view of the `overfitting` default (`GB10_FAR`, see [the optimization notes](OPTIMIZATIONS.md#a-rotated-bit-plane-view-of-distant-tiles)) stores 5-bit bit planes, about 10.3 KiB per position, but a verification round reads 544 bytes of every distant 16-position tile per KV head and more only near a row's maximum. At the measured tier shares that is 861 bytes per tile at 1,046,000 and 1,118 at 245,760, about 3.4 and 4.4 KiB per distant position over the eight visits. At 1,046,000 one round reads 3.54 GB of distant tiles, or 15.3 ms at 231 GB/s (1.92 ms per visit). The measured distant kernel and merge took 2.1 to 3.0 ms per visit; [reading each tile once for all query stripes](OPTIMIZATIONS.md#one-read-for-all-stripes) has since shortened these calls, those of six or more rows the most.

Use `GB10_TRACE=1 GB10_TRAFFIC=1` with `tools/ledger.py` to replace assumed expert reuse with actual router counts. Its figures count demanded bytes. They omit transient buffers, cache-line waste, graph dispatch and competing memory clients. For example, a short calibration trace at temperature 1 had 140 four-row verifier rounds. Their average weight and KV demand at 231 GB/s corresponds to 24.11 ms. The observed verifier time was 29.74 ms plus 2.51 ms of drafting, committing 2.81 tokens on average. These counts depend strongly on the router and on the text.

```bash
GB10_TRACE=1 GB10_TRAFFIC=1 scripts/inkling chat 'How do frogs breathe?' 2>trace.log
python3 tools/ledger.py trace.log --dense 6 --head 4 --refine 8 --keep 8 \
  --mx 6 --scale6 --hot 16384 --cold-bits 43 --csv widths.csv
```

With the far view of the current default add `--far`. Its tier shares come from `--far-tiers`, from a census file with `--far-census`, or from the measured defaults in `tools/ledger.py`. Each row pools steps of one verification width. For a run-wide average, weight the rows by the number of rounds. The last five columns give the total estimate, measured verify time, draft time, committed tokens and the difference between verify time and the estimate. Times are milliseconds. The ledger is a demand model. The board does not expose those byte counts through this script.

### What one verified round cost

We mounted each overfitting FP8 image separately, then took four questions about chat, code, extraction and quotation, seed 17 at T=1. Each reply had an initial token followed by 159 tokens from verification. Weight by rounds when combining widths. The timed columns are mean elapsed milliseconds inside the worker. The read column divides demand by 231 GB/s. GB here is decimal.

With the final build of 2026-12-20, which reads distant tiles through the far view of the current default (`tools/ledger.py --far` with the tier shares built into the script; runs `val-final-ledger-*`), the [36 width groups](../measurements/rounds-far.csv) account for 2,544 committed tokens in 848 rounds. Roof divides committed tokens by the read time.

| Prefix IDs | Rounds | Rows | Committed | GB / round | KV share | Read ms | Verify ms | Draft ms | Roof tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 198 | 4.64 | 3.212 | 5.99 | 2.6% | 25.93 | 31.54 | 2.90 | 123.9 |
| 245,760 | 209 | 4.77 | 3.043 | 7.39 | 19.0% | 32.00 | 40.06 | 3.06 | 95.1 |
| 966,000 | 219 | 4.63 | 2.904 | 9.64 | 38.8% | 41.74 | 52.50 | 2.99 | 69.6 |
| 1,046,000 | 222 | 4.42 | 2.865 | 9.79 | 40.5% | 42.40 | 53.38 | 3.05 | 67.6 |

The 4,096 row repeats the packed-view trace below in rounds, rows, committed tokens, GB and read time; neither the far view nor the cutoffs act there. Only the verification time differs, 31.54 against 32.84 ms, which is the [scheduling of the verification graph](OPTIMIZATIONS.md#scheduling-the-verification-graph). With the tier shares of this build's own census (`GB10_SCREEN_CENSUS`) in place of the built-in ones, the 1,046,000 row becomes 9.81 GB, 40.6%, 42.47 ms and 67.5 tok/s, and the 245,760 row is unchanged. At 1,046,000 a round demanded 9.79 GB against 15.75 GB in the packed-view trace, which also verified more rows (6.38 against 4.42). In this traced sample 33 of the 222 rounds at 1,046,000 had six or more rows. Measured verification time exceeded the modeled read by 5.61 to 10.98 ms per round. The [ledger of the build of 2026-12-23](BENCHMARKS.md#the-build-of-2026-12-23) puts that excess at 3.95 to 8.34 ms.

The traces below predate the distant-tile screen and the far view: every round read all distant tiles through the packed view, as `GB10_FAR=0` still does. They are kept as the record of that build. The [45 width groups](../measurements/rounds.csv) account for 3,180 committed tokens in 1,028 rounds.

| Prefix IDs | Rounds | Rows | Committed | GB / round | KV share | Read ms | Verify ms | Draft ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 198 | 4.64 | 3.21 | 5.99 | 2.6% | 25.93 | 32.84 | 2.90 |
| 32,768 | 211 | 4.52 | 3.01 | 6.33 | 7.9% | 27.39 | 34.49 | 2.90 |
| 131,072 | 203 | 4.79 | 3.13 | 7.24 | 18.0% | 31.36 | 39.98 | 2.92 |
| 245,760 | 224 | 4.84 | 2.84 | 8.24 | 27.2% | 35.66 | 44.79 | 3.00 |
| 1,046,000 | 192 | 6.38 | 3.31 | 15.75 | 55.9% | 68.19 | 82.84 | 3.07 |

In those traces, at 4K experts account for 73.4% of modeled reads. At 1.046M, the KV portion alone costs an estimated 38.10 ms per verification. KV grows with history while draft latency stays near 3 ms. Even making drafting free at fixed acceptance would save just 3.6% of the latter round. Increasing committed tokens while keeping the same number of history scans has more room to help. Simply verifying more tokens can increase the number of different expert tiles needed.

The model predicts 1.87 and 4.76 GB per **committed** token at the two endpoints. Dividing by measured bandwidth gives about 8.1 and 20.6 ms. At these same endpoints the observed verifier and drafter times together were 11.1 and 25.9 ms per committed token. The difference includes computation, synchronization and unmodeled traffic. These instrumented trials diagnose cost. For serving performance use the [untraced timings](BENCHMARKS.md#first-replies-on-a-resident-document).

To repeat for a single length, start with the images from the [benchmark setup](BENCHMARKS.md#native-first-replies). The traffic counters require a new launch.

```bash
GB10_TRACE=1 GB10_TRAFFIC=1 scripts/first-replies routes-131k \
  --image-dir "$RESULTS/images" --resume 131072 --sizes 131072 \
  --tasks chat code extract quote --seeds 17 --tokens 160 --temp 1
python3 tools/ledger.py "$RESULTS/routes-131k/worker.log" --dense 6 --head 4 --refine 8 \
  --mx 6 --scale6 --hot 16384 --cold-bits 43 --temp 1 --far --csv "$RESULTS/routes-131k.csv"
```

### Kernel durations

For a kernel timeline on a host with Nsight Systems, run `scripts/trace .run/my-trace` in a built checkout with DFlash2 present. Pass a new output directory. The script disables copy proposals so each `open_block` kernel counts one learned draft (`start_block` with `GB10_DRAFT_FUSE=0`). Nsight records CUDA graph nodes separately. `tools/profile.py` reduces the SQLite export by kernel and optionally grid shape. The group includes everything from a draft start to the next draft start or trace end. The interval includes idle gaps. Only the listed kernel durations contribute to the sum of kernel times. Tracing can perturb dispatch, so use untraced runs for final rates.

[One short greeting](../measurements/kernels.csv) finished after 57 tokens, including the first ID. The next 56 came from ten verification rounds with 47 accepted proposals, including a final stop. In this trace the span from the first draft kernel to the end of the last kernel averaged 42.39 ms per round. Summed GPU kernel durations averaged 37.58 ms. The difference includes dispatch, host work, waits and tracing effects.

| Kernel | Calls per round | ms per round | Share of summed kernel time |
| --- | ---: | ---: | ---: |
| `multiply`, grouped expert matrices | 96 | 24.447 | 65.05% |
| `many`, grouped dense projections | 62.5 | 4.242 | 11.29% |
| `compact_single`, packed projections | 69.9 | 3.016 | 8.03% |
| `few_rows`, small BF16 projections | 145 | 0.966 | 2.57% |

Every target visit used two grouped expert matrix launches. Together with the short-context routing counts, the 65% share makes expert traffic a first place to look for a further gain on short messages. A long history shifts the cost toward attention. The mix of ten rounds after a greeting cannot predict that cost.

## Loading and ownership

The Rust binary owns a CUDA executor through a narrow C interface. There is one CUDA context, one compute stream and one cuBLAS handle. The build compiles native `sm_121a` code ahead of time. CUDA runtime and cuBLAS are dynamic dependencies. The Python process renders chat requests, drives the line protocol and decodes responses. No Python package is on the numerical path.

The loader reads the fixed safetensors header length and its fingerprint before resolving offsets. Optional `scripts/verify-model` checks full-file SHA-256 digests. A small set of pinned host readers stage disjoint chunks on independent streams. All weights are resident by the time the engine prints `READY`. Bandwidth matters on unified memory too. Reading tensor files, building derived layouts and retaining the file cache can be visible in system memory use. The reported pool size excludes the driver, executable, host, file cache, lazily allocated checkpoint and temporary image staging.

We kept [the startup lines](../measurements/startup.csv) from eleven HTTP launches of the frozen worker at 65,536, 196,608 or 1,048,576 tokens. The median was **4.85 s**, ranging from 2.64 to 8.48 s. This clock starts in the Rust entry point and stops when weights and session storage are ready. It excludes the queue, shell, Python client, document, first graph capture and service warmup. We did not drop the file cache between trials. Another server was already resident in some launches. This is an observed range of initialization times. Use the `READY` line to check your machine.

## One target forward

The checkpoint stores 24 physical layers. The execution order is `0..5`, then `6..17` three times, then `18..23`, inclusive. Repeated visits share weights and keep independent K/V and convolution histories. Every sixth visit is global. Forty local visits see the current position and up to 1,023 prior positions.

`runtime/cuda/model.cu` schedules the 48 visits. It stores completed residual blocks and the current partial block. A learned query mixes normalized blocks before each sublayer. The two core blocks from the previous pass remain available to four controller streams. Each controller reads a normalized pair through a 64-dimensional bottleneck to compute gain and forget terms. The next pass writes a different pair of blocks. Reusing the previous pair too early changes all later states.

Attention has 24 query heads and eight KV heads. A separate 16-dimensional query projects to 1,024 distance biases per head. Global attention scales the queries with context length. All visits have a learned sink and a sigmoid output gate. The target has short convolutions on K, V and both sublayer outputs. The RoPE kernels in `draft.cu` are specific to the proposers.

`runtime/cuda/moe.cu` selects eight of 128 experts with the biased sigmoid router scores. It normalizes the original sigmoid scores of the selected experts to sum to eight. A route is identified by its token and rank. Grouped jobs read the same expert once for several routes. Products write back to their route slots so the sum over expert ranks has a fixed order. The NVFP4 activation encoder tries two candidate scales per group of 16 and retains the one with smaller absolute error. Both expert formats use native block-scaled tensor-core instructions.

## Layout for small groups

`dense.cu` takes a list of compatible projections with a common input width. Each warp performs part of a dot product. A CTA combines partial sums and stores final columns. In the large projections the same weight tile feeds up to eight verification rows. Prompt-sized dense products use the original BF16 weights through cuBLAS.

`planes.cuh` preserves BF16 weight bits. A warp finds the smallest encoded magnitude in a tile. Eleven bits store the relative magnitudes and one stores the sign. Tiles that cannot use this representation escape to the original packed tile. The other projection formats in `compact.cuh` trade precision for fewer bytes. They fit signed codes to each group of 64 channels and reconstruct BF16 operands at the MMA. The 8-bit format uses one symmetric integer scale per output row.

For NVFP4 expert weights, all the positive E4M3 scale bytes in this release have the same top two bits. The loader verifies this invariant before storing four scale words in three words. This transform preserves the expert and scale codes. Compressing the E4M3 weights of the MXFP8 layers is a separate approximation.

## Choosing a capacity

The primary launch reserves space for the full conversation. The `Device storage` line reports bytes requested from the main device pool at startup. With the overfitting profile, DFlash2 and the tested checkpoint, the following allocations all come from actual launches. The first four rows predate the far view and reserve the packed view, as `GB10_FAR=0` still does.

| `GB10_CAP` | Canonical KV | Prompt layout | Distant layout | Reported pool |
| ---: | ---: | ---: | ---: | ---: |
| 16,384 | 0.25 GiB | 0.25 GiB | 0 | 26.998 GiB |
| 65,536 | 1 GiB | 1 GiB | 0.50 GiB | 28.998 GiB |
| 196,608 | 3 GiB | 3 GiB | 1.50 GiB | 33.998 GiB |
| 1,048,576 | 16 GiB | 16 GiB | 8 GiB | 66.498 GiB |
| 65,536, far view | 1 GiB | 1 GiB | 0.64 GiB | 29.141 GiB |
| 1,048,576, far view | 16 GiB | 16 GiB | 10.30 GiB | 68.795 GiB |

At 16,384 the recent window covers the entire prefix and there is no distant allocation. The three larger lengths are above the thresholds for both derived layouts. Here the global history reservation grows by **40 KiB per token**. This includes two FP8 layouts and one with four-bit keys, three-bit values and scales. The memory is reserved for the whole capacity even though the narrow layout is populated only behind the recent window. Each read chooses the appropriate representation. A normal verification round at a million tokens does not scan all 40 GiB. The fixed part in these four launches, about 26.50 GiB, includes the model, auxiliary layouts, local state, workspace and drafter. The last two rows are later launches with the far view, now the `overfitting` default, in place of the packed one. It stores 10,544 bytes per token (bit planes, scales and block means over the eight visits) instead of 8 KiB, so the reservation grows by about 42.3 KiB per token. The packed view is then reserved only for the census or `GB10_BRIDGE=2`. With `GB10_FAR=0` the same tree reported 66.498 GiB. The 65,536 row comes from `tests/far.py`, which `scripts/check` runs under the overfitting profile at that capacity; in the same test the worker reported 28.998 GiB with `GB10_FAR=0`, as in the second row, and 28.498 GiB with `GB10_KV4=0`, which reserves neither derived view. Other presets and draft checkpoints have different fixed costs.

A wider weight setting can use **less** memory overall. At the same 1,048,576-token capacity, [the fp8 launches](../measurements/profile-launches.csv) reserved **42.672 GiB**. They keep the 16 GiB canonical global history without the two extra representations. The q5 launches reserved **64.948 GiB**. They retain the prompt representation and use three bits for both distant keys and values, which reduces the distant allocation from 8 GiB to 7 GiB including scales. These figures describe the initial pool.

Allow additional space on the shared memory system. The first `base` reserves a 320 MiB checkpoint buffer. Restoring a disk image temporarily allocates space for the live payload while it checks integrity. At a million tokens the FP8 global history alone accounts for nearly 16 GiB there. Transfers can also use up to eight 16 MiB pinned host buffers. Graphs, library workspaces, host token lists, file cache and other processes affect the actual system headroom. Watch `MemAvailable` while testing. Set `GB10_CAP` before launch when a smaller limit is sufficient. A session must fit together with the question, control IDs, thinking and generated text.

## Attention and capture

A K/V tile covers sixteen positions and one KV head. Its channels are permuted for coalesced loads into a warp's MMA operand registers. One warp keeps sixteen queries, their partial outputs and their softmax statistics live across the scan. The three query heads of a KV head are contiguous in the logical work list. Nearby warps can consume the same K/V lines before eviction.

Short queries split long histories over many warps. A second kernel combines their maxima, sums and numerators, adds the sink once and applies the output gate. The same reduction workspace can split a follow-up question with tens of tokens. Dense prompt fills have enough independent query rows to scan without this reduction. The optional staged FP8 fill rearranges distant K and V for 32-channel tensor-core products. The regular scan finishes the causal and relative-bias region.

A CUDA graph covers a verification forward. The key includes the row count, readout path and global split count. The absolute position is device data, so a graph can serve different rounds. In the `overfitting` and `q5` profiles the DFlash2 query block has [its own captured graphs](OPTIMIZATIONS.md#one-captured-graph-for-the-drafter). Compaction, input copies, proposal generation, sampling and the commit decision are outside the target graph. Large eager fills periodically synchronize to bound outstanding work during thermal pauses.

See [session state](SESSION.md) for the rollback and storage rules and [proposing a suffix](DRAFT.md) for the sampling law.
