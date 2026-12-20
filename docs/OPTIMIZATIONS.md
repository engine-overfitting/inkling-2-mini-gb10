# What paid for itself on GB10

The scarce resource in a short reply was bandwidth. The difficult decision was how many possible next tokens should share a read. At a million tokens a round also scans a large part of memory, so it can pay to speculate further. The [byte budget](ARCHITECTURE.md) and [proposal law](DRAFT.md) explain the two sides of that decision.

The timings below are development experiments on one GB10. Compare arms **within each series**. The executable, verification widths and arithmetic changed during development. The effect of two switches can overlap. The [end-to-end tests](BENCHMARKS.md) include the whole generation loop.

## The target

Each small matrix product puts rows from multiple positions into one MMA. The expert path groups jobs by the actual eight-way routing decisions, then writes back in original route order. The short path streams 16-channel weight tiles from memory into registers. A bank of captured graphs covers different verifier widths and different history splits. See [the traces reduced by series](../measurements/verifier.csv).

| Experiment | Mean verifier time before and after | Check |
| --- | ---: | --- |
| Shift the base of the resident weight data by 2,912 bytes | 40.750 → 37.767 ms | Same greedy IDs. A 96-byte shift also helped. Alignment depends on this archive. |
| Transport BF16 dense and head weights in tiles with 12-bit codes and escapes | 50.062 → 46.607 ms | Same greedy IDs. Original BF16 values reconstructed. |
| Fuse short-row mixing, history writes and trim unneeded attention work | 29.894 → 27.703 ms | Same greedy IDs across the four masks tried. |
| Keep six bits of the NVFP4 scales on the short path | 28.122 → 27.892 ms | Original bytes round-trip. The loader rejects an unsupported scale alphabet. |
| Greedy search with a four-bit proxy and tile bounds in the wider profile | 36.438 → 34.346 ms | Same greedy IDs. Margin is device specific. |
| Six-bit small-row dense projections after an eight-bit baseline | 35.265 → 33.838 ms | Changes weights. See numerical checks below. |

Each series uses the same tokens on both arms, reverses the order for the second repetition and reads back the winning ID at every position. The CSV records widths and the hash of the returned token lists. The measurements include two negative results. Packing more tile origins in a single warp operation took 34.556 ms against 34.523 ms. Issuing the next set of weight loads early took 31.09–31.16 ms against 30.95 ms. Both experiments were removed. A different controller implementation changed the digest for a 0.02 ms difference and was also dropped.

### Accuracy costs

* **Dense.** Four-bit projections measured 32.608 ms in the same series as six bits. Against the wide control, mean KL at 1,536 aligned positions went from 0.01602 for six bits to 0.02742 for four. We kept six. The original BF16 matrices serve large prompt products.
* **Expert scales.** NVFP4 scale compression and MXFP8 weight compression have different semantics. Six-bit transport of the scale alphabet changed no logits in the replay. Replacing MXFP8 weights with six-bit codebook indices added 0.000140 nats of KL relative to the same dense projection path. Five-bit indices raised that comparison to 0.000471.
* **Vocabulary.** The screen uses a two-bit centered proxy for greedy search. Retaining 2, 4 and 8 candidates per bin before a BF16 check missed 5, 1 and 0 winners on 1,536 fixed hidden vectors. We use 8. An unseen winner can still be missed. For positive temperature a four-bit projection computes all logits and a BF16 step rewrites the top eight per bin. At four rows the combined time was 1.242 ms versus 2.014 ms for an eight-bit projection. The four-bit hybrid's mean KL against the full head on identical vectors was 0.000092 nats. The test with a complete forward, including hidden state changes, is separate.

The [head measurements](../measurements/readout.csv) and [aligned target results](../measurements/logits.csv) give counts and means. A one-ULP embedding perturbation yielded KL 0.01587 on the short test. That control puts a difference in perspective. It gives no guarantee of equal answers or equal retrieval accuracy.

## Buying more accepted tokens

A fixed seven-proposal round is often too expensive. The default policy tracks the product of approximate survival probabilities and stops before drawing the next token when the product falls below a threshold. The base cutoff of 0.40 declines with context length, in the current default down to a floor of 0.26 ([cutoffs at long context](#cutoffs-at-long-context)). A rare draw can shorten the rest of the chain. A suffix match can extend a learned proposal using an exact historical continuation as a point-mass proposal. A mismatch takes the ordinary rejection path.

We compared each draft at the same 5,088 short and 4,080 document-conditioned positions. These were calibration transcripts, separate from the speedbench prompts. A more precise draft often matched farther into a reply but also took longer to run. Keeping four bits for the feed-forward matrices and six for attention, convolutions and the feature projection gave a useful middle ground.

| DFlash2 precision | Short first-proposal matches | Short median draft | Live T=0 | Live T=1 |
| --- | ---: | ---: | ---: | ---: |
| 4 bits | 77.50% | 2.168 ms | 94.27 | 86.15 |
| 4 bits with 6-bit attention path | 78.66% | 2.367 ms | **96.10** | 90.62 |
| 5 bits | 78.38% | 2.408 ms | 94.97 | **91.04** |

Live results are harmonic mean reply tokens/s on 16 tasks with 160 tokens per task, including drafting and verification. The last two rows are close. We chose the mixed setting for both temperatures. In a separate earlier comparison the external DFlash2 path measured 94.73 and 85.56 against the bundled DSpark path's 78.33 and 71.24. The two implementations have different history limits.

[Fixed-position replay](../measurements/draft-replay.csv) uses `s` for short, `flash` for the 32K document and `mtp` for DSpark. Two digits indicate feed-forward and attention precision, in that order. `keep2` reduces the proxy shortlist. The last two columns simulate a 0.40 cutoff on the fixed transcript. Only the [live calibration runs](../measurements/draft-live.csv) measure the feedback between proposal, verification and the next anchor.

### What does a proposal buy?

We kept the overfitting target, disabled chat framing proposals and tried three drafter settings with the **measured executable**. Each cell below comes from eight different first replies after 4,096 document tokens, seed 67, 160 generated IDs each. We ran in table order for greedy and reverse order for temperature 1. This is a small [live ablation](../measurements/proposal-cost.csv), separate from the calibration and the larger three-seed test.

| Temperature | Proposals | tok/s | IDs per round | Draft ms per round | Target ms per round |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 | None | 56.02 | 1.00 | 0 | 17.85 |
| 0 | DSpark | 80.66 | 2.52 | 2.05 | 29.23 |
| 0 | DFlash2 | **90.42** | 2.94 | 2.88 | 29.60 |
| 1 | None | 54.05 | 1.00 | 0 | 18.50 |
| 1 | DSpark | 76.29 | 2.51 | 2.01 | 30.87 |
| 1 | DFlash2 | **94.58** | 3.37 | 2.82 | 32.85 |

At temperature 1 the direct path needed 1,272 target rounds after the first tokens. DFlash2 needed 377. A round cost nearly twice as much, but the harmonic mean rate was **1.75 times higher**. DSpark was 1.41 times faster than direct generation. Both learned settings beat direct generation on all eight prompts at each temperature. Each setting can change which tokens the model emits. Both learned settings retain the suffix lookup. For instance, 14 of the 377 DFlash2 rounds at temperature 1 were copies. The numbers describe each entire proposal policy.

To repeat, set the paths from the [benchmark setup](BENCHMARKS.md#reproducing-the-experiments). Run the six jobs successively. The script selects the requested drafter explicitly. The original runs selected DSpark by leaving `DFLASH2` empty and verified each worker's ready line.

```bash
for trial in none-0 dspark-0 dflash2-0 dflash2-1 dspark-1 none-1
do
  GB10_CAP=65536 GB10_FRAME=0 GB10_DRAFTER="${trial%-*}" \
    scripts/first-replies "$trial" --sizes 4096 --seeds 67 --tokens 160 --temp "${trial#*-}"
done
```

### How sensitive was the cutoff?

We varied `GB10_MATCH` from four through eight, the base cutoff `GB10_THRESHOLD` from 0.24 through 0.60 in steps of 0.02, and `GB10_EXTEND` on and off. This gives **190 policies**. Use a greedy transcript and a prediction at every possible anchor. On each round, check for an exact suffix in the text preceding that anchor, try the learned chain if necessary and advance past the matching prefix plus one target token. Count a median draft cost only if the drafter runs. Charge the [measured cost by verifier width](../measurements/greedy-ledger.txt) and interpolate between widths when necessary. This estimates milliseconds per committed token on a fixed trace.

On 5,088 short anchors the best policy on those trajectories was the default `8 / 0.40 / on`. On 4,080 anchors after a 32K document, charging an extra 2.85 ms per round for history, the best fit was `6 / 0.42 / on`. It saved an estimated 0.61%. We then left out an entire task across all input reports, chose a policy on the rest, scored the omitted task and repeated. Selection **increased** estimated cost by 0.38% on the short set and 0.57% on the 32K set relative to the fixed default. The [sensitivity table](../measurements/policy.csv) includes other history charges. We kept the original settings.

These are calibration examples. The default was already informed by them. Width can change target arithmetic, expert overlap and cache traffic, and the measured timings depend on more than width alone. Run the actual chat stream before adopting a change.

To try this on fresh replies, start from the benchmark [shell setup](BENCHMARKS.md#reproducing-the-experiments). Use a new output directory and DFlash2.

```bash
(
  set -e
  source scripts/profile.sh
  export GB10_CAP=65536
  scripts/first-replies policy --sizes 32768 --seeds 29 --tokens 256 --temp 0 \
    --image-dir "$RESULTS/prefix"
  cargo build --release --locked --manifest-path runtime/Cargo.toml --example draft_probe
  d="$RESULTS/policy"
  .venv/bin/python tools/draft_input.py "$RESULTS"/prefix/prefix-32768-*.img \
    "$d/replies.jsonl" >"$d/anchors"
  scripts/gpu-run runtime/target/release/examples/draft_probe \
    <"$d/anchors" >"$d/proposals"
  python3 tools/policy.py "$d/anchors" "$d/proposals" \
    measurements/greedy-ledger.txt --history-ms 2.85
)
```

For another device or build, supply the [ledger output](ARCHITECTURE.md) from that configuration, including endpoint widths one and sixteen. Set the extra history charge to zero when the ledger already covers that length.

### Cutoffs at long context

The adaptive cutoff `GB10_THRESHOLD / (1 + pos / 520000)` is 0.40 in an empty session and 0.133 at 1,046,000. It was fitted when a round at a million tokens cost about 85 ms. With the far view and the scheduling changes a round there cost 62.67 ms of verification and 3.02 ms of drafting for 3.285 committed tokens, about 20 ms per committed token. A row cost about 4 ms, and the sixth row, which makes the far reader run a second stripe of query rows, about 7.5 ms. A proposal pays only when its chance of acceptance exceeds the ratio of the two.

Traced 24-reply runs (`GB10_TRACE=1`, seeds 17, 29 and 43) gave the [cost by rows](../measurements/cutoff-rows.csv). The 245,760 run was taken with the scan kernels' tile interleaving switched off by the name collision described below; the other two were not:

| Rows | 1,046,000 ms | 966,000 ms | 245,760 ms |
| ---: | ---: | ---: | ---: |
| 2 | 42.0 | 40.6 | 29.0 |
| 3 | 46.5 | 46.3 | 33.4 |
| 4 | 51.0 | 49.7 | 37.3 |
| 5 | 54.6 | 53.9 | 40.6 |
| 6 | 62.5 | 61.1 | 45.2 |
| 7 | 64.5 | 63.9 | 47.9 |
| 8 | 68.8 | 67.3 | 51.8 |

At 1,046,000 68% of rounds had six or more rows. The survival product overstates acceptance more the deeper the proposal. At 1,046,000 the seven positions were accepted in 72, 48, 34, 24, 21, 17 and 15% of the rounds that offered them, against mean survival estimates of 0.81, 0.61, 0.49, 0.42, 0.38, 0.35 and 0.34 ([per position](../measurements/cutoff-positions.csv)).

The replay truncates each learned chain where a candidate rule would have stopped it, counts min(accepted, kept) + 1 committed tokens and charges the mean time for the new row count plus the round's draft time. Copy rounds and extended rounds keep their rows. Two families were tried: a floor under the adaptive cutoff (`GB10_FLOOR`) and a second cutoff from the proposal that makes the sixth row (`GB10_SIXTH`, first committed as `GB10_STRIPE`). The [replay table](../measurements/cutoff-replay.csv) gives every arm. In the table below and in its `stripe` column, stripe names the sixth-row cutoff. Predicted changes in committed tokens per millisecond:

| Rule | 1,046,000 | 966,000 |
| --- | ---: | ---: |
| floor 0.20 | +4.2% | +3.6% |
| floor 0.26 | +6.6% | +6.0% |
| floor 0.30 | +7.6% | +7.1% |
| stripe 0.45 | +6.1% | +6.4% |
| stripe 0.55 | +6.1% | +6.9% |
| floor 0.26, stripe 0.50 (default) | +8.2% | +8.4% |
| floor 0.30, stripe 0.45 | +8.7% | +8.6% |
| floor 0.30, stripe 0.55 | +8.7% | +9.1% |

Choosing both settings at 1,046,000 gave floor 0.30 and stripe 0.45, which scored +8.6% at 966,000. Choosing at 966,000 gave 0.30 and 0.55, which scored +8.7% at 1,046,000. Leaving one task out of the choice and scoring it gave +8.5% and +9.0%. A floor above 0.2716 binds at 245,760, where the existing cutoff already matched the same arithmetic, so the default is 0.26. The stripe value 0.50 lies between the two in-sample picks. That choice is a judgment, not a replay result.

Both rules act only where the adaptive cutoff has fallen below the floor, which is from about 280,000 tokens with the defaults. The sixth-row rule also needs `GB10_FAR` and a position of at least 18,432, where distant tiles exist. Shorter sessions draw and keep the same proposals as before: the 24 first replies at 4,096 were token-identical to the base engine (`w-pol-4096`). Both settings are `overfitting` defaults; the bare worker leaves them at 0.

One live 24-reply run at 1,046,000 with the rule against the traced run without it:

| Run | tok/s | Verify ms per round | Rows per round | Committed per round | Rounds with 6+ rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| before (`w-tr-1m`) | 49.98 | 62.67 | 6.61 | 3.285 | 68.0% |
| after (`w-pol-1m`) | 52.09 | 54.93 | 4.82 | 3.019 | 19.1% |

The replay predicted 54.63 ms, 4.90 rows and 20.3% of rounds with six or more rows, close to the live run. It also predicted 3.120 committed tokens per round, 3.2% more than the live run, so the live gain was +4.2% against +8.2% predicted. The first proposal was accepted at the same rate in both runs (0.713 and 0.719). The two runs sampled different texts, and 24 sampled replies move committed tokens per round by several percent in either direction, so this run does not settle the difference. The row counts follow the replay.

The live run of the cutoff rules was taken while the sixth-row setting still had its first name, `GB10_STRIPE`. The scan kernels already read that name for tile interleaving (`attention.cu`, on by default), parsed 0.50 as 0 and switched interleaving off. That cost about 31 ms of first-token time at 1,046,000 (median 219 against 186 ms, every reply about 30 ms later). Rounds of six or more rows were 1.2 to 2.5 ms longer in `w-pol-1m` than in the traced run without the rules (64.8, 67.0 and 70.0 against 62.5, 64.5 and 68.8 ms for 6, 7 and 8 rows), but those two runs drew different rounds and texts, and the paired runs after the rename below do not show that cost. The 24 replies at 4,096 were still token-identical to the base engine. The setting is now `GB10_SIXTH`, and `tests/settings.py` fails when the Rust worker and the CUDA code read the same name without an entry in its list of shared names.

After the rename the final build repeated the 24 replies ([first-reply table](BENCHMARKS.md#the-build-of-2026-12-20)). At 1,046,000 it gave 52.02 tok/s, 55.05 ms per round, 4.82 rows and 3.019 committed tokens per round (`fin2-1046000`), at 4,096 90.61 tok/s, 30.68 ms, 4.46 rows and 3.037 (`fin2-4096`). Every reply was token-identical to the runs taken with the collision (`fin-*`), with the same rounds, and the verification time differed by 0.01 to 0.11 ms per round (55.05 against 54.94 ms at 1,046,000), so the `w-pol-1m` row above stands for the rules. These runs were not traced. Traced runs of the final build with four 160-token replies (chat, code, extraction and quotation, seed 17; `val-final-ledger-*`) had six or more rows in 14.9% of 222 rounds at 1,046,000 and in 30.3% of 198 rounds at 4,096, where the rules do not act.

At 245,760 the sixth row cost 4.6 ms against 2.7 to 3.9 ms for the neighbouring rows, measured with interleaving off. A sixth-row cutoff that grows with the distant length, `cutoff + (S - cutoff) * min(1, pos / 1000000)` from 18,432 on, predicted +0.66% there for S = 0.50 and +1.21% for S = 0.70 on `w-tr-245k`, and changed the two long lengths by -0.05% to +0.20%. It was not adopted.

### Why did the 32K greedy comparison lose?

All [98 document replies](../measurements/documents.csv) produced exactly 256 IDs. The worker verified two initial format hints and a third ID with the prompt, leaving 253 IDs in every measured continuation. The table pools just these later rounds. Times are milliseconds per round and include any cooling holds. The client comparison in [the benchmark report](BENCHMARKS.md#fourteen-questions-per-document) also includes the stream transport.

| Document | T | Rounds | IDs per round | Proposals accepted | Draft | Verify |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 0 | 2,190 | 2.773 | 59.51% | 2.866 | 31.737 |
| 32,768 | 1 | 2,809 | 2.882 | 55.01% | 2.872 | 33.438 |
| 131,072 | 0 | 1,603 | 2.841 | 56.12% | 2.940 | 36.778 |
| 131,072 | 1 | 2,050 | 2.962 | 50.62% | 2.857 | 39.272 |

In the 12 greedy 32K losses, the worker needed 96.08 rounds per answer compared with 86.42 in the 12 wins. Mean verification time per round was actually lower in those losses (31.17 vs 32.37 ms). Reducing the number of target passes on these questions is worth investigating. Splitting by outcome cannot identify a cause. The response IDs differ between services and the sampled questions differ from the greedy ones.

## Scheduling the verification graph

A verification round at 4,096 ran 1,442 kernels in one captured graph. Most of them are short and each waited for its predecessor to drain. Four changes leave every product, sum and order unchanged and only change when and how kernels start. The 24 first replies at 4,096 and the four at 245,760 and 1,046,000 were token-identical to the base engine after each change ([runs](../measurements/scheduling.csv)).

* Early dependent launch (`GB10_EARLY`). Listed kernels call `griddepcontrol.wait` before reading earlier results and then `griddepcontrol.launch_dependents`. After capture `early.cuh` turns the edges into those kernels into programmatic edges, 1,105 of 1,442. cuBLAS and attention kernels keep full edges.
* First-bytes prefetch (`GB10_WARM_EXPERTS`, `GB10_WARM`). Before waiting, each expert warp asks L2 for the first 4,096 bytes of its tile stream and scales, and each dense product for the first 4,096 bytes of its tiles or BF16 row, with `cp.async.bulk.prefetch.L2`. An expert product reads the job list written two launches earlier: once a grid can start early its predecessor has passed the wait, so that list is complete. The value only selects what to prefetch. The products read the list again after the wait.
* Shared controller blends (`GB10_BLEND3`). The three attention-side controller blends of a visit run as one normalization, one row product and one control launch.
* A gate kernel in place of cuBLAS (`GB10_GATES`). The two gain and forget GEMMs per blend (BF16 in, FP32 out, 64 deep) run as four sequential m16n8k16 tensor-core products into one zero accumulator per tile. On a probe this matched cuBLAS bit for bit in 150 of 160 cases; all ten differences had one row, where cuBLAS uses a GEMV, so one row keeps cuBLAS.

Per round at 4,096, from two traces of the same four replies ([kernel classes](../measurements/scheduling-kernels.csv)); floors assume 231 GB/s:

| Class | Launches | ms before | ms after | Demanded | Floor ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVFP4 expert up | 44 | 12.876 | 12.510 | 2.60 GB | 11.26 |
| NVFP4 expert down | 44 | 5.885 | 5.793 | 1.31 GB | 5.65 |
| MX expert up and down | 8 | 2.543 | 2.462 | 0.52 GB | 2.23 |
| Dense input projections | 48 | 3.378 | | 743 MB | 3.22 |
| Output projections | 48 | 1.271 | 1.293 | 265 MB | 1.15 |
| Output head | 1 | 1.145 | 1.155 | 246 MB | 1.07 |
| Small kernels | 1,103 / 817 | 3.642 | | about 150 MB | about 0.65 |
| Graph span | 1,442 / 1,156 | 32.566 | 31.220 | | |

With early launch a kernel's duration includes its wait, so the after column is left empty where that wait dominates. The graph span fell by 1.35 ms. The dense projections run at 90 to 95% of the bus. The NVFP4 up projections stay 1.25 ms above their floor, about 33 µs per launch, while the down projections with the same code reach 96%. Grid order, block width, loads that skip L1 and prefetch depth did not change that.

| Length | Replies | Verify ms before | Verify ms after | Draft ms before / after | tok/s before / after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 24 | 31.83, 31.97 | 30.65 | 2.83 / 2.85 | 87.60, 87.26 / 90.66 |
| 245,760 | 4 | 44.55 | 42.93 | 3.00 / 3.00 | 63.28 / 65.52 |
| 1,046,000 | 4 | 73.94 | 71.73 | 3.07 / 3.07 | 38.28 / 39.41 |

The 245,760 row used the build before `GB10_PIPE` was turned off. Two interleaved pairs of eight replies at 4,096 gave 32.24 and 32.32 ms without and 31.13 and 31.05 ms with the first set of changes.

Paired verifier probes ([duels](../measurements/scheduling-duels.csv)) decided each setting; their token digests matched in every arm. On the final defaults `GB10_BLEND3=0` took 34.06 to 34.15 ms against 33.78 to 33.81 with it. `GB10_WARM=4096` took 33.86 and 33.93 against 34.09 and 34.16 without. 8,192 bytes of expert prefetch was slower than 4,096.

These did not help and are off or not committed:

* `GB10_PIPE`, queueing the sampling kernels behind the graph without a host synchronization: 31.25 ms per round either way over two interleaved pairs.
* `GB10_EXPERT_SWAP` and `GB10_EXPERT_WARPS` (2 or 8): within 0.1 ms of the default.
* Selecting and grouping routes in one launch: flat. Joining the query and key preparation into one launch: 0.35 ms slower. Prefetching the next visit's projections from an earlier kernel: flat. Expert weight loads that skip L1: flat.
* Shared-memory staging of the sampling walk: under 1 µs per round, removed.
* Cutting the verification graph into four captured pieces so the device starts before the host has submitted all of it (`GB10_PIECES`, not committed): 30.98 and 30.94 against 31.02 and 31.00 ms. The trace showed 0.61 ms between the last draft operation and the first graph kernel, but most of that was tracing overhead.

The draft path was not changed. Between two verification graphs the trace showed 125 launches, 2.67 ms of kernel time and about 0.30 ms of gaps. Draft time per round, 2.85 ms, was only about 0.28 ms above the drafter's kernel time. Its attention takes position-dependent cuBLAS shapes, so it cannot be captured once, and a bitwise-equal replacement would have to reproduce cuBLAS's summation order over up to 2,055 rows.

## History traffic

Every target position can need the entire global history. We keep full-size FP8 KV as the canonical storage in the overfitting profile, derive a compressed view of distant rows for generation ([the far view](#a-rotated-bit-plane-view-of-distant-tiles) in the current default, packed pages before it and with `GB10_FAR=0`), and prepare a second read layout for long prompt products. These decisions spend extra capacity to save reads.

| One global visit at capacity | 4 rows | 8 rows |
| --- | ---: | ---: |
| 4-bit keys and 4-bit values | 5.851 ms | 6.116 ms |
| 4-bit keys and 3-bit values | 5.428 ms | 5.642 ms |
| 3-bit keys and 4-bit values | 5.223 ms | 5.649 ms |
| 3-bit keys and 3-bit values | 4.742 ms | 5.247 ms |

These are [attention-only measurements](../measurements/attention.csv), averaging the two orders. In 512 reply positions after a common 1,046,000-token prefix the corresponding KL values against original-weight FP8-KV verification were 0.00787, 0.00925, 0.01417 and 0.01571. The extra key bit was worth more than the extra value bit. The overfitting preset keeps that key bit in the packed view, which it reads with `GB10_FAR=0`. Use `GB10_COLD_BITS=4` for 4/4 or `GB10_KV4=0` to avoid the derived low-bit read path.

Two scheduling choices matter even with unchanged storage. Limiting the global split count to 128 reduced one eight-row scan from 6.829 to 5.892 ms in the row-wise split sweep. A short follow-up of 24 rows can leave too few active warps to scan a million positions in one pass. Splitting the history took 10.52 ms in the FP8 case against 87.45 ms without the split. The packed path measured 8.70 ms. These are individual global visits. There are eight of them.

### Screening distant tiles

`GB10_SCREEN_SKIP` and `GB10_SCREEN_REFINE` give two margins in nats for verification rows (at most 16). With either set, a first kernel reads the first 1,024 positions and the canonical window after the cold frontier into 32 partial slots per row. The distant kernel takes the larger of the sink and those partial maxima as a lower bound on each row's final maximum logit and scores every distant tile from the packed keys. Per warp of 16 rows, a tile within REFINE nats of the bound for some row is rescored from canonical FP8 keys and values, a tile below SKIP nats for every row adds only its packed-score mass to the normalizer and reads no values, and every other tile uses the packed values as before. The next tile's packed keys are requested before the current tile's values. Both margins at 0 keep the previous kernel. `GB10_SCREEN_CENSUS=FILE` (eager only, `GB10_GRAPH=0`) writes the counts and errors below.

The distant history is not sharply peaked. In 204 verification rounds after 1,046,000 tokens, 25% of each row's normalizer lay in distant tiles. The share of (warp, tile) pairs with some row within T nats of the bound was 0.6, 2.7, 8.3, 23.5 and 48.8% for T = 4, 6, 8, 10 and 12, and 86% for T = 16 in an earlier 344-round census. For a single row the rates were 0.1, 0.5, 1.9, 6.5 and 17.9%: the union over a warp's 16 rows multiplies them by 3 to 6. Skipping below T left out 17.8, 11.3, 5.6, 1.9 and 0.3% of the normalizer. At 245,760 the warp shares were 1.4, 5.7, 18.7, 45.3 and 72.7%. The true final maximum in place of the bound changed them by at most 1.3 points. A margin derived from the worst case (N e^-T small at N = 10^6 needs T near 20) would read every tile.

Relative L2 error of the attended output against an all-FP8 scan of the same rows, pooled over the eight global visits, with the worst visit as a ratio to the current packed path:

| Arm (refine, skip) | Bytes per distant tile | 1,046,000 | worst visit | 245,760 | worst visit |
| --- | ---: | ---: | ---: | ---: | ---: |
| packed 4-bit K, 3-bit V (current) | 2,048 | 4.61% | 1 | 3.92% | 1 |
| (0, 12) | 1,589 | 4.71% | 1.07 | 3.94% | 1.01 |
| (0, 10) | 1,363 | 5.81% | 1.92 | 4.26% | 1.39 |
| (4, 12) | 1,609 | 2.72% | 0.82 | 1.82% | 0.66 |
| (6, 12) | 1,676 | 1.61% | 0.53 | 0.93% | 0.38 |
| (6, 10) | 1,449 | 3.61% | 1.64 | 1.75% | 0.97 |
| (8, never) | 2,313 | 0.68% | 0.24 | 0.41% | 0.18 |

Byte counts are 1,152 for the packed keys plus 4,096 per refined and 896 per packed-value tile at the measured shares. Refining only, with skip equal to refine, needs T = 10 to match the current error and then reads 2,137 bytes per tile. Nearly all of the current packed-path error comes from the few tiles within 6 to 8 nats of the bound.

Bytes did not predict time for refined tiles. On the same four 256-token replies at 1,046,000, verification took 81.0 and 81.6 ms per round with the current path, 81.8 ms through the split kernels with nothing skipped or refined, 72.9 ms with (0, 12), 78.5 ms with (6, 12) and 72.1 ms with (6, 12) on 3-bit packed keys (`GB10_COLD_BITS=3`, which also changes the question read and the values; 3.44% error). A first version that issued the canonical and packed value loads as one select and waited for the keys before each value load took 93.6 ms with (4, 12).

With `GB10_SCREEN_SKIP=12` and no refinement, 24 sampled replies of 256 tokens on the same resident images (seeds 17, 29 and 43, fresh process per arm, no thermal pause) gave:

| Length | Current path tok/s | (0, 12) tok/s | Rounds | Committed per round | Verify ms per round |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,046,000 | 37.72, 37.42 | 40.88 | 1,909, 1,909 / 1,923 | 3.206 / 3.183 | 82.05, 82.67 / 74.82 |
| 245,760 | 61.76 | 67.83 | 2,058 / 1,892 | 2.974 / 3.235 | 45.19 / 44.73 |
| 131,072 | 72.88 | 71.84 | 1,950 / 2,019 | 3.138 / 3.031 | 40.14 / 39.29 |

Verification time per round fell by 9.2, 1.0 and 2.1%. The rate at 131,072 fell by 1.4% because that run committed 3.4% fewer tokens per round. Before the route was limited to sessions with distant tiles, a run at 4,096 (eight replies, only the split kernels differing) took 31.71 against 32.40 ms per round, and the rate fell from 90.88 to 85.45 tokens/s with 2.952 against 3.208 committed per round. At 245,760 the same sampling spread went the other way. On the 400 long-document lookup questions at 245,760 with `GB10_BRIDGE=1` (the question read from FP8, replies through the distant path) the current path and (0, 12) both answered 286 correctly on the same image; 357 of the 400 replies were token-identical. The current path reproduced all 400 replies of the earlier audit run.

`GB10_SCREEN_SKIP=12` is the `overfitting` default (not `q5`, whose 3-bit keys were not measured; `GB10_SCREEN_SKIP=0` turns it off). Since the far view became the default, verification rounds take the screen only with `GB10_FAR=0`. It acts from the first distant tile on: with `GB10_HOT=16384` the frontier passes 1,024 at position 18,432. Shorter sessions take the previous kernels unchanged, and decode graphs are keyed on the condition. At 4,096 the 24 default first replies were token-identical to the engine without the screen. A greedy reply grown from position 18,299 across the threshold matched `GB10_SCREEN_SKIP=0` token for token until position 18,457. [Per-arm numbers](../measurements/screen.csv) include the diagnostic rows.

### A rotated bit-plane view of distant tiles

`GB10_FAR=1` replaces the packed view and the screened kernel above for verification rows with a second derived view, written from scratch in `runtime/cuda/far.cuh`. It is the `overfitting` default (not `q5` or the bare worker). `GB10_FAR=0` restores the screened packed path. The hot pass is unchanged. Only distant tiles `[64, frontier / 16)` and the merge differ.

The view starts from the canonical FP8 rows of each global visit, KV head and block of 1,024 positions. The encoder removes the block mean from K and from V and rotates both by a signed Hadamard matrix, R = H·D/√128. It then stores one FP16 scale per position and 5-bit uniform codes as bit planes in MMA fragment order. The leading planes alone decode to a coarser uniform code, so one tile can be read at 2, 3, 4 or 5 bits by fetching more planes. The decode builds FP16 pairs with a magic-number subtraction. Extra key bits are ±4, ±2 and ±1 corrections, applied by further MMAs on the same score accumulators. Queries are rotated once before the scan. The merge rotates the distant numerator back. The K block mean enters each row's score as a bias computed by one MMA per block. The V block mean, weighted by the block's whole mass including skipped tiles, is added to the numerator.

Each tile of 16 positions and one KV head is stored in three groups. The first holds 800 bytes: the top two K planes, the K scales and the third K plane. The second holds 1,056 bytes: the fourth K plane, the top two V planes, the third V plane and the V scales. The third holds 768 bytes: the fifth K plane and the fourth and fifth V planes. A warp of 16 rows reads the first 544 bytes of every tile: 2-bit keys and their scales. It scores the tile and votes against each row's lower bound on its maximum, which comes from the hot partials and the sink, as in the screen above.

| Tile read by a warp | Condition | Bytes | Share at 1,046,000 | Share at 245,760 |
| --- | --- | ---: | ---: | ---: |
| Screen: 2-bit keys and scales | always | 544 | 100% | 100% |
| Tier 1: 4-bit keys, 2-bit values and value scales | some row within 9.5 nats of its bound | +1,056 | 26.6% | 46.6% |
| Tier 2: 5-bit keys and values | some row within 5 nats | +1,024 | 3.5% | 8.0% |
| Average |  | 861 | | 1,118 |

A tile below tier 1 adds only its 2-bit score mass to the normalizer and to its block's mean-value weight. The shares are per warp-tile visit, pooled over the eight visits of four 96-token replies (chat, code, extraction and quotation, seed 17), from the census of the development build. The census of the final build measured 26.8% and 3.7% at 1,046,000 and again 46.6% and 8.0% at 245,760. The packed screen of the previous section read 1,592 and 1,797 bytes per tile on the same rows.

Relative L2 error of the attended output against the all-FP8 scan of the same rows, pooled over the eight visits, with the worst visit as a ratio to the current path (`GB10_SCREEN_CENSUS` with `GB10_FAR=1` adds the far arms to the census):

| Arm | 1,046,000 | worst visit | bytes | 245,760 | worst visit | bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| screened packed view, (0, 12) | 6.16% | 1 | 1,592 | 6.45% | 1 | 1,797 |
| far, tiers at 9.5 and 5 nats (default) | 2.50% | 0.51 | 861 | 2.40% | 0.43 | 1,118 |
| far, tiers at 10 and 5 nats | 2.29% | 0.46 | 914 | | | |
| far, 9 and 5 nats, tier-1 values from three bits | 2.71% | 0.59 | 861 | | | |

These are the development build's figures. On the final build (`val-final-census-1046000` and `-245760`) the default arm had 2.45% against 6.12% for the screened packed view at 1,046,000 (ratio 0.399, worst visit 0.51) and 2.40% against 6.45% at 245,760 (0.372, worst visit 0.43). The check requires a ratio of at most 1.02 and a worst visit of at most 1.10.

On the single chat reply (4.47% for the screened path) the default arm had 2.03% error with a worst visit of 0.77. A first version that always read 3-bit keys, with tiers at 12 and 8 nats, had 0.90% error at 1,365 bytes.

Timed per call with events on identical rows at 1,046,000, distant kernel plus merge (`GB10_FAR_BENCH=1 GB10_GRAPH=0`), one stripe of up to 16 rows took 2.1 to 2.5 ms. Two stripes took 2.94 to 3.03 ms with 192 parts in one run and 2.74 to 3.26 ms in another, on different rows. The screened kernel alone took 3.49 to 3.61 and 3.94 to 4.06 ms in an Nsight trace. Reading 861 bytes per tile at 231 GB/s takes 1.92 ms per visit, so one stripe runs at about 80% of the bus and two stripes at about 65%. One stripe is software-pipelined (`far_pipe`, 244 registers, two CTAs per SM). The next tile is scored and its tier loads issued before the current tile is accumulated. Two stripes use `far_scan` (168 registers, three CTAs per SM) with `GB10_FAR_PARTS2=192`.

On the same four 256-token replies per length (seed 17, fresh process per arm):

| Length | Screened verify ms | Far verify ms | Change | Screened tok/s | Far tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,046,000 | 73.81 | 64.44 | −12.7% | 38.33 | 47.89 |
| 966,000 | 71.20 | 63.49 | −10.8% | 40.65 | 46.29 |
| 245,760 | 44.39 | 41.22 | −7.1% | 63.51 | 66.65 |

With the exact scheduling changes of the verification graph merged and `GB10_FAR` on by default, the same four replies took 61.80, 61.34 and 39.55 ms per round at the three lengths (49.88, 47.84 and 69.31 tokens/s, with the same rounds as the far runs above). `GB10_FAR=0` on that tree took 71.76 ms at 1,046,000, so the far view saved 13.9% there. Twenty-four sampled replies of 256 tokens (seeds 17, 29 and 43, no thermal pause in the far runs) before that merge:

| Length | Far tok/s | Rounds | Committed per round | Verify ms per round | Screened tok/s and verify ms |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,046,000 | 48.04 | 1,863 | 3.285 | 65.34 | 40.68, 73.52 |
| 966,000 | 47.70 | 1,932 | 3.168 | 63.36 | 42.22, 71.49 (8 pauses) |
| 245,760 | 68.46 | 1,968 | 3.110 | 42.49 | 64.51, 44.37 |

The final build, with the scheduling changes and the cutoffs at long context, gave 52.02, 54.50 and 70.73 tok/s with the same questions and seeds (55.05, 53.57 and 41.01 ms per round; [first-reply table](BENCHMARKS.md#the-build-of-2026-12-20)). At 245,760, where the cutoffs do not bind, its 24 replies were token-identical to the far run above and a round took 1.48 ms less.

The path acts only where the screen did, once the frontier passes 1,024. At 4,096 the 24 default first replies matched the base engine token for token, both with `GB10_FAR` unset before it became the default and with it on by default after the merge (30.60 against 31.91 ms per round, the difference coming from the scheduling changes). The view takes 10,544 bytes per position over the eight visits, 10.30 GiB at a capacity of 1,048,576. The packed view is no longer reserved unless the census or `GB10_BRIDGE=2` reads it, so the pool grows from 66.498 to 68.795 GiB. Building the view for 1,046,000 positions takes 0.34 s at checkpoint save or image mount, against 0.10 s for the packed view it replaces.

Rejected variants, with numbers from the same harness:

* Always reading 3-bit keys (800 bytes) with tiers at 12 and 8 nats: 3.50 / 4.20 ms per call for one / two stripes against 3.58 / 4.02 ms for the screened kernel, and 74.35 ms per round. The bytes fell, the time did not.
* Pipelining two stripes: 3.11 against 2.92 ms per call. At 244 registers only eight warps fit per SM.
* One warp for up to 24 rows with keys as the A operand (`GB10_FAR_ROWS=1`, no duplicated screen): 13 to 15% slower at three to five rows and 6 to 8% slower at six to eight.
* Part counts: 96 parts were slower. 160 to 256 parts saved 2 to 4% for two stripes and nothing for one.
* Register creep to 180 in the two-stripe kernel (two CTAs per SM) made those calls 7% slower. `__launch_bounds__(128, 3)` keeps three.
* Tier-1 keys left at three bits: 2.72% error and a worst visit of 1.05 on the chat reply, for 53 bytes per tile.
* A tier-1 margin of 8 nats with the 2-bit screen: worst visits of 1.36 to 1.60, outside the accuracy gate.
* Prefetching the screen bytes into L2 two, four or eight tiles ahead: no distance was faster. Two-stripe calls changed by 0 to +3.5% and one-stripe calls by −0.5 to +7.7%.
* Sharing decode and screen work between the two stripe warps. As a bound, running only the first stripe on the same rows took 2,567 to 2,877 µs against 2,741 to 3,257 µs for both, a saving of 6 to 12% with all of the second warp's work removed. mma.sync on this GB10 ran at 62 T MAC/s with either FP16 or FP32 accumulation. The two-stripe calls are therefore not tensor-bound, and most of their time is the first stripe's own unpipelined pass: the same stripe through the pipelined kernel took 2,418 to 2,697 µs. [Per-call numbers](../measurements/far-calls.csv) and [per-arm and per-run numbers](../measurements/far.csv) are kept with the run names.

## Reading the document

A token that has already been read should be reusable. The [checkpoint](SESSION.md) shares the immutable global prefix across independent replies. For a new prompt a warp can amortize its gathered activations over three adjacent weight tiles. For long histories the attention kernel stages distant K and V in an operand layout suitable for FP8 tensor cores. The causal tail and relative bias remain on the ordinary path.

| Paired change | Before | After |
| --- | ---: | ---: |
| Three adjacent tiles in the expert kernel | 3,012 | 3,381 |
| Compute relative terms inside the attention path | 3,381 | 3,548 |
| Fuse controller gains and normalization | 3,586 | 3,770 |
| Write normalized controller inputs while forming FP32 mixtures | 3,754 | 3,913 |

The rates are input tokens/s over 13,569 real token IDs in chunks of 4,096, 4,096, 4,096, 1,024 and 257. Each row is a paired comparison on two documents in opposite orders. The first two rows use the same sweep. The following rows are new executions. All five final-position logit arrays matched within each comparison. The [prompt measurements](../measurements/prefill.csv) include SHA-256 digests for the input and the concatenated per-chunk digest strings. This test isolates scheduling changes. Enabling the staged FP8 arithmetic itself **does** change logits.

The staged kernel packs 256 times each unnormalized probability into E4M3, which has no value below 2^-9. A page whose packed probabilities are zero for the whole warp adds exact zeros in its 16 PV products. With `GB10_FILL_SKIP=1`, the default, one warp vote skips the V loads and those products. `GB10_FILL_SKIP=0` restores the unconditional product. On the GB10 a zero-operand FP8 product left 524,288 random FP32 accumulators unchanged, subnormals included. Only negative zero became +0. The kernel makes −0 only in a rescale, and that page always runs its product. The [attention test](../tests/attention.cu) compares both kernels bitwise on a random and a peaked staged history.

On the speedbench document a temporary counter build found few such pages. The vote skipped 0.17% of (warp, page) pairs below 98,304 tokens of history, 0.70% from there to 237,568 and 3.2% from 983,040 to 1,046,000. Those pages cannot explain the gain. The skipping kernel uses 128 registers instead of 130, so four 128-thread blocks fit on an SM instead of three. The same executable with `GB10_FILL_SKIP=0` runs the 130-register kernel and was as slow as the unmodified build.

| Overfitting profile, one launch per row | Before | After | Pauses after |
| --- | ---: | ---: | ---: |
| 0 → 245,760 tokens | 104.9 s | 92.3 s | 9, 9 s |
| 983,040 → 1,046,000 tokens | 125.7 s | 82.1 s | 10, 10 s |
| 983,040 → 1,046,000 tokens, repeated | 126.1 s | 82.7 s | 12, 12 s |
| 983,040 → 1,046,000 tokens, after is `GB10_FILL_SKIP=0` | 125.7 s | 126.1 s | 0 |
| 0 → 1,046,000 tokens, before is the development run | 1,188.9 s | 901.6 s | 194, 200 s |

Before is the unmodified build in the same session, except in the last row. Times sum the append, flush and checkpoint intervals. They exclude startup, image mounts and image writes. Every KV image matched the unmodified engine byte for byte. That covers 245,760 and 1,046,000 tokens against images from the same session and all ten images of the full read against an earlier unmodified run with the same 196,608-token interval. While reading, the skipping build drew a median 77 W against 59 W on the first 245,760 tokens and 86 W against 51 W on the last segment (GPU power samples above 40 W). The launcher paused it for about a second each time it reached the thermal limit, which was 79 °C for the full read and 80 °C otherwise. The times include those pauses. The full read reached 4,096 / 32,768 / 131,072 / 245,760 / 1,046,000 tokens after 1.15 / 7.82 / 37.27 / 86.42 / 901.65 s, plus 33.63 s of image writes. See [the fill-skip runs](../measurements/fill-skip.csv).

## Repeat a small comparison

Put the pinned speedbench checkout on `PYTHONPATH` as described in [the recipes](BENCHMARKS.md). Use a subshell so the settings do not leak into future tests.

```bash
(
  source scripts/env.sh
  source scripts/profile.sh
  export GB10_CAP=65536
  scripts/gpu-run .venv/bin/python tools/duel.py --width 1 2 3 4 5 8 \
    --rounds 24 --reps 2 -- GB10_TIGHT=0 GB10_TIGHT=15
  scripts/gpu-run .venv/bin/python tools/prefill.py --reps 2 -- GB10_PAIR=0 GB10_PAIR=1
)
```

Use these to assess a change on the current tree. For a release decision also run the actual chat stream and the numerical and retrieval checks. A fixed route pattern, a short prefix and a generated conversation exercise different bottlenecks.
