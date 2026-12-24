# What paid for itself on GB10

The scarce resource in a short reply was bandwidth. The difficult decision was how many possible next tokens should share a read. At a million tokens a round also scans a large part of memory, so it can pay to speculate further. The [byte budget](ARCHITECTURE.md) and [proposal law](DRAFT.md) explain the two sides of that decision.

The timings below are development experiments on one GB10. Compare arms **within each series**. The executable, verification widths and arithmetic changed during development. The effect of two switches can overlap. The [end-to-end tests](BENCHMARKS.md) include the whole generation loop.

Where a section says that replies are token-identical, it compares runs that differ only in the change it describes. The exact changes were each shown on identical replies while the drafter still ran as separate kernels. Since the [captured drafter](#one-captured-graph-for-the-drafter) became the default, its proposals round differently, so the default replies are no longer token-identical to the earlier runs cited here.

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

### A sampling head from the two-bit proxy (optional)

`GB10_HEAD_SCREEN=N` replaces the four-bit projection at positive temperature. The default is 0 in every profile, which keeps the head described above. The option starts from the two-bit copy that the drafter already scans, 115.8 MB instead of 246.1 MB:

* **Calibrated proxy.** Each output row gets the least-squares step of its two-bit code. The product of the query with the mean output row, which the centering removed, is added back. The score is then an estimate of the logit itself.
* **Tail offset.** The code leaves out part of each row's energy. A random residual of that size raises the expected exponential of the logit by half its variance. The estimate adds twice that amount.
* **Probability floor.** Every token whose estimated probability at temperature 1 is at least 1/N is recomputed from its BF16 row, up to 16,384 tokens per row. When more qualify, a histogram in quarter octaves raises the floor, so the choice does not depend on the order in which blocks run. All other tokens keep the estimate and stay in the softmax.

[`tools/head.cu`](../tools/head.cu) with `GB10_HEAD_STUDY=2` compared heads with the full BF16 head on two files of 1,536 recorded hidden vectors. The floor and the tail offset were chosen on the tuning file. The second file, evaluated afterwards, is the one behind the 0.000092 above. **It is not held out**, as this section said before: both files hold the same 1,536 positions of the same text, computed in different chunks, with the same worst rows and a median cosine of 0.99 between them. The table calls it re-chunked. [Later files from real replies](#pinned-rows-and-a-lower-floor) correct what follows from it. No head in this table changed a top token. Tail mass is the reference probability of the tokens not recomputed at BF16. MB is the bytes per call at four rows, and times are for 1 / 4 / 8 rows.

| Head | Vectors | Mean KL | Max KL | Mean TV | Mean tail mass | MB | ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Four bits, BF16 top 8 per bin (default) | tuning | 8.71e-5 | 0.0059 | 3.92e-4 | 2.55e-3 | 283.8 | 1.232 / 1.365 / 1.524 |
| Proxy, N = 20,000,000 | tuning | 7.26e-5 | 0.0079 | 3.18e-5 | 5.57e-5 | 166.1 | 0.621 / 0.808 / 1.017 |
| Proxy, N = 10,000,000 | tuning | 9.90e-5 | 0.0079 | 4.47e-5 | 7.74e-5 | 156.0 | 0.618 / 0.759 / 0.914 |
| Four bits, BF16 top 8 per bin (default) | re-chunked | 9.19e-5 | 0.0071 | 4.27e-4 | 2.72e-3 | 283.8 | 1.172 / 1.300 / 1.414 |
| Proxy, N = 20,000,000 | re-chunked | 8.70e-5 | 0.0222 | 3.54e-5 | 6.24e-5 | 168.1 | 0.576 / 0.754 / 0.943 |
| Proxy, N = 10,000,000 | re-chunked | 1.19e-4 | 0.0222 | 4.94e-5 | 8.60e-5 | 157.4 | 0.581 / 0.719 / 0.877 |

At N = 20,000,000 a row recomputes 2,730 tokens on average on the tuning file and 2,837 on the re-chunked file. The default always recomputes 2,048.

Four runs of the same 24 first replies at 4,096 (seeds 17, 29 and 43, temperature 1, 256 IDs, one executable, N = 20,000,000) ran in the order off, on, on, off, without a thermal pause:

| Run | tok/s | Draft ms per round | Verify ms per round | Digest of the reply IDs |
| --- | ---: | ---: | ---: | --- |
| off | 90.32 | 2.877 | 30.746 | `70e988c172` |
| on | 92.44 | 2.853 | 30.002 | `5db054a1ab` |
| on | 92.60 | 2.865 | 29.931 | `5db054a1ab` |
| off | 90.36 | 2.867 | 30.743 | `70e988c172` |

Verification fell by 0.78 ms per round and the rate rose by 2.4%. 23 of the 24 replies were token-identical between the arms, and the other diverged at ID 235. Every run took 2,015 rounds at 3.037 committed tokens, so the gain is time per round. A paired verifier probe over widths 1 to 8, with `GB10_GREEDY_SCREEN=0` so that it reaches this head, took 36.170 and 36.102 ms with the option off and 35.340 and 35.419 ms with it on. The winning IDs were the same in both arms. That says nothing about the rest of the distribution.

What did not work, with tuning-file figures at four rows:

* **A fixed shortlist per bin.** Recomputing the proxy's top 16, 32 or 64 in each of the 256 bins at BF16 gave KL 1.42e-3, 3.28e-4 and 6.39e-5 in 0.933, 1.342 and 2.153 ms. The number of tokens that matter varies from row to row, and a fixed count is too short for some rows and too long for most.
* **A four-bit stage in between.** Four-bit values for the same shortlists, then BF16 for the top 8 per bin, gave KL 1.47e-3, 4.06e-4 and 1.49e-4. The four-bit layout interleaves four rows in every 32-byte sector, so gathering a single row moves as many bytes as its BF16 row. The longest list would read 455 MB. We simulated the accuracy, computed the bytes and did not time it.
* **The proxy alone.** KL 0.080, with 110 of 1,536 top tokens changed.
* **Other tail offsets.** The tokens left below the floor are selected for a low estimate, so underestimates are overrepresented among them. At a floor of 1/20,000,000 the plain offset gave the tail 0.42 of its true mass, twice the offset 0.84 and three times 1.61. Mean KL was 4.83e-4 without an offset, 1.51e-4, 7.26e-5 and 4.89e-5 at one, two and three times, and 3.14e-4 with a maximum of 0.305 at five times. We took the multiple whose tail mass was closest to the truth, although three times had the lower KL.

A smaller change was first tried in the tool: the default four-bit projection with a floor of 1e-5 (at most 2,048 tokens per row) in place of the top 8 per bin. On the tuning and re-chunked files its mean KL was 8.49e-5 and 8.80e-5, its maximum 0.0027 and 0.0034, both below the default's, and four rows took 1.248 and 1.185 ms.

See [every head and file](../measurements/readout-proxy.csv) and [the reply runs and probes](../measurements/head-replies.csv). In the first table the `held-out` label is the re-chunked file.

#### Pinned rows and a lower floor

Four more vector files were recorded from replies: the first 96 tokens of 16 replies after 4,096, 245,760 and 1,046,000 document tokens, and tokens 96 to 239 of replies after 4,096. **Only the last of them is held out**: it was recorded and evaluated after the settings were fixed. The choices were made as follows:

* The idea of pinned rows came from the worst rows of the tuning file and of its re-chunked copy, and their number from a sweep on the tuning file alone.
* The rule for N was set before the sweep: the smallest N whose mean KL at temperature 1 on the first 96 tokens after 4,096 is at or below the default's, with the tuning file as a check. With 256 pinned rows, N = 300,000,000 gives 7.8e-7 and 1,000,000,000 gives 3.2e-7, against 5.2e-7 for the default.
* The files at the two long lengths were part of the same sweep and were seen before the choice was confirmed, so they are not held out, although the rule does not use them.

The files changed two of the conclusions above:

* **The maximum comes from a few output rows.** Some rows lose much more energy in the two-bit code than others, and the proxy underestimates them by up to 16 nats. Token 220 alone accounts for 0.0157 of the maximum of 0.0222; tokens 149880, 11 and 14 follow. `GB10_HEAD_PINS=256` recomputes a fixed set of 256 rows from BF16 for every query, those whose code leaves out the most energy. The set follows from the weights alone and is built at start.
* **The mean of N = 20,000,000 is not below the default's on replies.** On the first 96 reply tokens it is 12 to 18 times the default's. Pinning does not repair that (5.3e-6 to 6.7e-6 with 256 rows). A floor of 1/1,000,000,000 does.

KL against the full BF16 head at temperature 1, mean / maximum. The last column keeps the four-bit projection and replaces its fixed shortlist by a floor (`GB10_HEAD_FLOOR=10000000`, at most 2,048 tokens per row):

| Vectors | Default | N = 20,000,000 | N = 1,000,000,000, 256 pinned | Four bits, floor 1e-7 |
| --- | ---: | ---: | ---: | ---: |
| tuning, 1,536 | 8.71e-5 / 0.00591 | 7.26e-5 / 0.00789 | 1.62e-5 / 0.00281 | 4.39e-5 / 0.00257 |
| the same text in other chunks, 1,536 | 9.19e-5 / 0.00711 | 8.70e-5 / 0.0222 | 2.02e-5 / 0.00442 | 4.65e-5 / 0.00320 |
| after 4,096, first 96 reply tokens, 1,536 | 5.2e-7 / 1.5e-4 | 6.0e-6 / 1.9e-4 | 3.2e-7 / 8.3e-6 | 8.7e-7 / 7.0e-5 |
| after 245,760, first 96, 1,536 | 3.3e-7 / 4.1e-5 | 6.1e-6 / 2.8e-4 | 3.1e-7 / 5.6e-6 | 7.1e-7 / 1.3e-5 |
| after 1,046,000, first 96, 1,536 | 5.4e-7 / 7.0e-5 | 7.3e-6 / 1.0e-4 | 3.6e-7 / 6.2e-6 | 8.8e-7 / 2.6e-5 |
| after 4,096, tokens 96 to 239, 1,152, held out | 2.8e-6 / 0.00141 | 1.1e-5 / 0.00132 | 1.7e-6 / 0.00137 | 2.1e-6 / 0.00075 |

With both settings the mean and the maximum are below the default's on all six files, on the last one by 3% for the maximum. No head changed a top token.

**Temperature.** The floor is a probability at temperature 1. At 0.6, on tokens 96 to 239, the pair is closer to the full head than the default: 8.9e-10 / 1.2e-6 against 1.2e-7 / 1.3e-4. At 1.5 it is worse: its mean on the four reply files is 1.9e-4 to 2.9e-4 against 2.4e-5 to 6.3e-5, about 5 to 8 times as much, and its largest maximum 0.019 against 0.0042. Nothing was measured between 1 and 1.5.

Runs of 24 first replies (seeds 17, 29 and 43, 256 IDs, temperature 1) on the benchmark images, in the order off, on, on, off at each length, without a thermal pause. The four-bit floor and the full head had one run each at 4,096. Intervals are 95%:

| | Default | N = 1,000,000,000, 256 pinned | Four bits, floor 1e-7 |
| --- | ---: | ---: | ---: |
| Verify ms per round, 4,096 | 28.609 | 28.051 (−0.558, −0.619 to −0.492) | 28.451 (−0.158) |
| Verify ms per round, 245,760 | 39.675 | 39.100 (−0.576, −0.722 to −0.424) | not run |
| Verify ms per round, 1,046,000 | 51.796 | 51.299 (−0.497, −0.534 to −0.459) | not run |
| tok/s, 4,096 | 95.18 | 97.12 (+2.04%, 1.84 to 2.34) | 95.50 (+0.34%, −0.13 to 0.70) |
| tok/s, 245,760 | 76.17 | 77.27 (+1.45%, 1.06 to 1.83) | not run |
| tok/s, 1,046,000 | 57.29 | 57.82 (+0.93%, 0.87 to 1.00) | not run |
| Replies identical to the default's, 4,096 / 245,760 / 1,046,000 | | 21 / 24 / 24 of 24 | 21 of 24 at 4,096 |
| Replies identical to the full BF16 head's, 4,096 | 21 of 24 | 23 of 24 | 21 of 24 |
| 400 lookup questions at 245,760, temperature 1 | 221 right | 221 right, no verdict changed, 390 replies identical | not run |
| The same replies, identical to the full BF16 head's | 393 of 400 | 397 of 400 | not run |

The full BF16 head also answered 221 of the 400 and took 31.491 ms per round at 4,096 (87.14 tok/s).

The lookup test was run at temperature 1, with one fixed seed per question, because a greedy test cannot see any of these settings. At temperature 0 the engine uses the greedy screen (`GB10_GREEDY_SCREEN`) and never reaches the sampling head. The greedy lookup scores and the greedy speedbench texts are therefore unchanged by construction and are no evidence about this head; 40 greedy lookup replies at 245,760 were compared and were identical. InkQC samples at temperature 0.6 and could see it, but was not run with it.

What did not help:

* 256 pinned rows with N = 20,000,000: 0.63 ms less per round in one run that was not alternated, but the mean on the first 96 reply tokens stays 11 to 16 times the default's.
* More pinned rows, at N = 20,000,000 on the tuning file: 1,024 lower the maximum from 0.0031 to 0.0025 for 0.013 ms at four rows, 4,096 to 0.0021 for 0.13 ms.
* A tail offset of one instead of two at N = 1,000,000,000: three times the mean KL on replies.
* N = 2,000,000,000: about 0.6 times the mean of N = 1,000,000,000 on the first 96 reply tokens and 0.98 times on the tuning file, with the same maximum, but on the flat rows of the tuning file 1.31 against 1.19 ms at four rows.
* A floor of 1e-5 under the four-bit head: 8 to 33 times the default's mean KL on replies. The smaller change described above looked good only on the tuning text.

**Why it stays off.** The pair changes the target's arithmetic, so replies are not token-identical to the default. It is worse than the default at temperature 1.5 and untested between 1 and 1.5, and the worker does not yet choose the head by temperature. The gain also depends on the text: replies are mostly sharp, with 1,600 to 2,500 tokens per row above the floor on average. On the flat rows of the tuning file it is 8,286, and the new head saves little at four rows (1.19 against 1.30 ms) and is slower than the default at eight (1.84 against 1.44 ms). Not run: the lookup test at 1,046,000 and InkQC. The four-bit head with a floor of 1e-7 saves 0.16 ms at most and its interval in tok/s includes zero. See [every head, file and temperature](../measurements/head-pins.csv) and [the runs](../measurements/head-pins-runs.csv).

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

The adaptive cutoff `GB10_THRESHOLD / (1 + pos / 520000)` is 0.40 in an empty session and 0.133 at 1,046,000. It was fitted when a round at a million tokens cost about 85 ms. With the far view and the scheduling changes a round there cost 62.67 ms of verification and 3.02 ms of drafting for 3.285 committed tokens, about 20 ms per committed token. A row cost about 4 ms, and the sixth row, which makes the far reader run a second stripe of query rows, about 7.5 ms. A proposal pays only when its chance of acceptance exceeds the ratio of the two. (These costs predate [one read for all stripes](#one-read-for-all-stripes), which lowered the sixth row to about 4.8 ms; the cutoffs were not refitted for it.)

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

### A calibrated stopping rule and longer copy matches

Two later experiments changed what is proposed and left the target's arithmetic alone. Both are settings of the worker and both were left off at first, because no 95% interval of these live runs excludes zero. After [larger runs](#the-stopping-rule-with-the-captured-drafter) on 2026-12-24 the overfitting profile uses the stopping rule in sessions shorter than 280,000 tokens. The copy source stays off.

**The stopping rule** (`GB10_CALIBRATED=1`). The survival product above overstates acceptance, more so with depth. To correct it we traced 24 replies each at 4,096, 245,760 and 1,046,000 with all seven proposals in every learned round (`GB10_TRACE=1 GB10_OVERLAP=1 GB10_AUTO=0 GB10_WIDTH=7 GB10_EXTEND=0`). The log holds the target probability `p` of each drawn token, so min(1, p/q) replaces the accept-or-reject coin. [tools/stopping.py](../tools/stopping.py) fits two logistic functions to the traces of all three lengths together. One estimates the acceptance of a proposal before its draw and decides whether to propose it. The other adds the score that the draw lost to the best candidate and enters only the product for later steps. The remaining inputs are the drafter's confidence, the depth, and the previous step's confidence and loss. As the [verification rule](DRAFT.md#what-the-verifier-guarantees) requires, the decision never sees the draw at its own position.

The [calibration](../measurements/stopping-calibration.csv) at 1,046,000, as the mean probability that the target accepts a chain through the given proposal:

| Through proposal | Measured | Default estimate | Calibrated estimate |
| ---: | ---: | ---: | ---: |
| 1 | 0.721 | 0.806 | 0.726 |
| 4 | 0.208 | 0.369 | 0.213 |
| 7 | 0.072 | 0.190 | 0.065 |

A row pays when this probability exceeds the row's milliseconds divided by the milliseconds a committed token takes. The worker uses a formula for that share: `0.28 - 0.05 * min(pos / 1e6, 1)`, plus `0.11 * min(pos / 1e6, 1)` for the proposal that makes the sixth row where the far view reads distant tiles. The three constants are rounded from a scan of flat cutoffs in the replay, not derived. At 4,096 cutoffs from 0.28 to 0.32 lie within 0.1 points of each other. At 1,046,000 the best are 0.22 to 0.24 with 0.11 to 0.12 more for the sixth row. The formula reaches 0.23 and 0.34 there. Solving for the shares from the measured row times instead scored within 0.2 points of the formula at every length. The traces and row times predate the [captured drafter](#one-captured-graph-for-the-drafter) and [one read for all stripes](#one-read-for-all-stripes), which made the sixth row cheaper. Neither the fit nor the constants were redone for them. A [later check](#the-stopping-rule-with-the-captured-drafter) of the fit found no need to.

The live runs compare the rule with the default cutoffs in one binary: 48 replies per arm, two runs of 24, in the order off, on, on, off ([per run](../measurements/stopping-live.csv)). The intervals are bootstraps over replies paired by question and seed. The [replay](../measurements/stopping-replay.csv) column fits the logistic functions without the task it scores; the formula itself was chosen with all tasks.

| Context | Off tok/s | On tok/s | Rows per round | Committed per round | Verify ms per round | Live change (95% interval) | Replay |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 85.52 | 86.32 | 4.50 → 4.08 | 3.051 → 2.968 | 32.68 → 31.39 | +0.94% (-2.3 to +4.5) | +1.02% |
| 245,760 | 68.02 | 69.45 | 5.14 → 4.04 | 3.091 → 2.847 | 42.40 → 38.00 | +2.10% (-1.8 to +5.6) | +2.43% |
| 1,046,000 | 49.89 | 49.90 | 4.85 → 4.17 | 3.006 → 2.873 | 57.14 → 54.44 | +0.02% (-3.1 to +3.2) | +0.85% |

Other programs loaded the CPU during these runs, so the rates are lower than the published ones. The load was most uneven at 1,046,000. Charging both arms the same mean time for each row count gives +0.93%, +1.93% and +1.16%, with bootstrap standard deviations of 2.9, 2.5 and 2.2 points. With the setting off, the 24 replies of the first run at 4,096 were token-identical to `fin2-4096`.

At the two shorter lengths most of the replay's gain comes from the level of the cutoff rather than from the calibration. The default estimate with a flat cutoff of 0.44 already gives +0.89% at 4,096 and +1.88% at 245,760, where the default cutoff has fallen to 0.27. At 1,046,000 the same cutoff loses 0.29%. A rule that knew every acceptance probability in advance would gain 13.1% at 4,096 and 11.1% at 1,046,000 in this replay, so the calibrated estimate recovers about a tenth of what better information could give. Adding the recent acceptance of the same reply as an input did not help.

The replay scores the recorded round starts. A shorter chain moves the later starts, which only a live run measures. The row times at 4,096 and 245,760 come from traces of four replies. The fit holds for DFlash2 at the default draft precision and at temperature 1; at any other temperature the worker keeps the default cutoffs.

**The copy source** (`GB10_SOURCES=256`). The suffix lookup keeps the latest place of each eight-token key. When a key occurs more than once, the latest place is not always the one that continues the same way. With this setting the worker follows a chain of up to 256 earlier places and copies from the one whose preceding text agrees longest with the current text, up to 64 tokens. A tie keeps the source already being copied, otherwise the latest. Copies are point masses that the target verifies, so replies still follow the distribution the target computes.

An [offline count](../measurements/copy-sources.csv) took every position with a match in 6 to 9 recorded replies per task and added up how many of the next seven tokens each choice of source predicts:

| Context | Task | Latest place | Longest of 32 | Longest of 256 | Best possible |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 | quote | 2,278 | 2,397 | 2,535 | 2,535 |
| 4,096 | edit | 3,011 | 3,150 | 3,288 | 3,288 |
| 4,096 | extract | 1,105 | 1,060 | 1,060 | 1,133 |
| 245,760 | quote | 755 | 759 | 759 | 781 |
| 245,760 | edit | 1,590 | 1,612 | 1,612 | 1,612 |
| 245,760 | extract | 1,008 | 1,072 | 1,082 | 1,082 |
| 1,046,000 | quote | 2,688 | 2,825 | 2,929 | 3,018 |
| 1,046,000 | edit | 2,553 | 2,567 | 2,594 | 2,603 |
| 1,046,000 | extract | 1,004 | 1,022 | 1,022 | 1,054 |

Extraction at 4,096 is the one case that got worse, by 4%. The other five tasks rarely have a choice to make and did not change by more than seven tokens. These are positions, not rounds: a round skips the positions it commits.

Live, on these three tasks only, with 18 replies per arm in the same order:

| Context | Off tok/s | On tok/s | Copy rounds | Accepted share in copy rounds | Committed per copy round | Live change (95% interval) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 101.21 | 101.34 | 67 → 54 | 0.760 → 0.787 | 8.42 → 10.22 | +0.12% (-1.5 to +1.9) |
| 245,760 | 75.69 | 77.00 | 60 → 60 | 0.477 → 0.494 | 5.95 → 6.25 | +1.74% (-0.1 to +4.5) |

Of the 36 pairs of replies 32 were token-identical, so nearly all of the difference at 245,760 comes from the two pairs that diverged there. We did not run this setting live at 1,046,000, nor the two settings together.

#### The stopping rule with the captured drafter

The runs above could not separate the rule from zero, and the drafter has changed since. On 2026-12-24 both settings ran again on the build of 2026-12-23: 256 IDs, temperature 1, eight tasks, new seeds from 101 up, one executable, `GB10_TRACE=1` in every arm, no thermal pause ([every run](../measurements/stopping-dec24-live.csv)). The rule and its constants were fixed before any of these replies was read.

Is it still calibrated? Two new traces that offer all seven proposals, 24 replies each ([every position](../measurements/stopping-dec24-calibration.csv)):

| Through proposal | Length | Measured | Default estimate | Calibrated estimate |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4,096 | 0.742 | 0.811 | 0.733 |
| 1 | 245,760 | 0.731 | 0.808 | 0.728 |
| 4 | 4,096 | 0.224 | 0.382 | 0.224 |
| 4 | 245,760 | 0.222 | 0.375 | 0.219 |
| 7 | 4,096 | 0.071 | 0.198 | 0.067 |
| 7 | 245,760 | 0.072 | 0.185 | 0.062 |

The largest error of the calibrated estimate at any position is 0.010. A new fit, scored on the task it left out, was no better than the old constants, so they stay. There is no new trace at 1,046,000.

**`GB10_CALIBRATED=1` at every length.** Pairs share task and seed, and no pair of replies is identical. The intervals are 95% paired bootstraps:

| Length | Pairs | Off tok/s | On tok/s | Change (95% interval) | Committed per round | Rows per round | Draft ms | Verify ms per round |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 144 | 96.57 | 97.35 | +0.81% (−0.99 to +2.66) | 3.037 → 2.975 | 4.47 → 4.12 | 2.196 → 2.203 | 29.20 → 28.31 |
| 245,760 | 192 | 72.23 | 75.10 | **+3.98%** (+2.44 to +5.53) | 2.950 → 2.791 | 5.02 → 3.96 | 2.284 → 2.269 | 38.52 → 34.86 |
| 1,046,000 | 96 | 56.01 | 55.19 | −1.47% (−3.36 to +0.37) | 3.028 → 2.853 | 4.79 → 4.17 | 2.316 → 2.315 | 51.72 → 49.37 |

Each run and its partner used one block of seeds, 48 replies per arm at the two shorter lengths and 32 at the longest. The changes by block:

| Length | Block 1 | Block 2 | Block 3 | Block 4 | Equal row times (95% interval) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | +1.00% | +0.39% | +1.03% | | +1.12% (−0.69 to +3.00) |
| 245,760 | +6.45% | +3.67% | +2.71% | +3.10% | +4.16% (+2.65 to +5.68) |
| 1,046,000 | −2.27% | −0.99% | −1.15% | | −0.89% (−2.80 to +0.97) |

The last column charges both arms the same mean time for each row count. The result at 245,760 was looked at after 96 and 144 pairs (+5.06%, +4.27%) and the planned 192 were completed. At 4,096 144 of 192 planned pairs were run.

**Why it loses at 1,046,000.** The rule trades committed tokens for shorter rounds. At 245,760 the committed tokens per round fall by 5.4% and verification by 9.5%. At 1,046,000 the committed tokens fall by 5.8% and verification by only 4.6%, 4.4% for the whole round, because the [cutoffs for long context](#cutoffs-at-long-context) already stop the default rule early there. The rounds of the calibrated arm are also 0.33 ms slower at equal row counts, against 0.1 ms at the shorter lengths. The two rules may select different rounds for a given row count; this was not tested. The replay predicted +0.9% at 4,096 and +3.2% at 245,760, which the runs agree with. For 1,046,000 it predicted +0.5 to +1.2% from the older trace, which they do not support.

**A length limit.** The overfitting profile therefore sets `GB10_CALIBRATED=1` with `GB10_CALIBRATED_BELOW=280000`: the rule applies while the session is shorter than 280,000 tokens, and from there on the [cutoffs for long context](#cutoffs-at-long-context) apply as before. A limit of 0, the worker's default, means none. The other profiles do not use the rule. The limit is the length at which the default cutoff reaches `GB10_FLOOR`, 520,000 × (0.40 / 0.26 − 1). It is a fixed number and does not follow `GB10_THRESHOLD` or `GB10_FLOOR` when those are changed. It was chosen after the results above had been seen, and nothing was measured between 245,760 and 1,046,000.

Eight replies per run, seed 17, one executable ([runs](../measurements/stopping-limit.csv)):

| Length | `GB10_CALIBRATED` | `GB10_CALIBRATED_BELOW` | Rows per round | Verify ms | ID digest |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1,046,000 | 1 | 280,000 | 4.80 | 51.901 | `18cd042bd3` |
| 1,046,000 | 0 | 280,000 | 4.80 | 51.914 | `18cd042bd3` |
| 4,096 | 1 | 280,000 | 3.99 | 27.916 | `707a74c322` |
| 4,096 | 1 | 0 | 3.99 | 27.914 | `707a74c322` |

At 1,046,000 the default replies are the ones without the rule and also those of the build of 2026-12-23. At 4,096 the limit changes nothing, and the rule is active: the previous default gives `4732909ee7`. The +3.98% at 245,760 was measured without the limit, which does not act on sessions below 280,000 tokens. Runs with it came later and are below.

So at temperature 1 the default replies below the limit, among them those at 4,096 and 245,760, are no longer token-identical to the previous build. The rule changes only which proposals are made, and the replies still follow the [distribution the target computes](DRAFT.md#what-the-verifier-guarantees). At any other temperature, greedy included, the rule does not act. `GB10_CALIBRATED=0` turns it off and restores the previous replies: with it the build of 2026-12-24 gives the 24 replies of the previous build at 4,096 (`c06ed19746`, `val-dec24-exact-4096-3`, `-4`) and at 245,760 (`b5971075e5`, `val-dec24-exact-245760-3`, `-4`). At 1,046,000 its default replies equal the previous ones (`48745dc5e5`, `val-dec24-new-1046000-2`, `-3`).

**Again on the build of 2026-12-24.** 96 new pairs at 245,760, seeds 201 to 212, gave 74.58 → 76.04 tok/s, +1.96% (−0.7 to +4.7), and +1.3% (−0.9 to +3.7) together with the 24 pairs of the benchmark seeds ([table](BENCHMARKS.md#the-build-of-2026-12-24)). So on that build alone the gain is positive and not resolved. The +3.98% (+2.44 to +5.53) from 192 pairs on the build before is, and the intervals overlap. Rounds and rows changed as before: 3.073 → 2.814 committed tokens, 5.24 → 4.03 rows, 38.97 → 34.79 ms.

**`GB10_SOURCES=256`** at 245,760 on extraction, quotation and editing, 72 pairs: 79.12 → 79.38 tok/s, +0.33% (−0.34 to +1.10). Committed tokens went from 3.446 to 3.466 per round, rows from 5.77 to 5.80 and verification from 41.27 to 41.38 ms, and 60 of the 72 pairs are token-identical. The +1.74% of the first runs did not repeat. The setting stays at 1. It was not run at the other lengths.

Two variants were replayed on the traces and not run live. The default estimate with a flat cutoff gave at best +0.93% at 4,096 (cutoff 0.52) and +2.53% at 245,760 (0.48), no better than the calibrated rule within noise. More inputs, namely the gap to the runner-up, the raw confidence, the odds times the depth and the lowest confidence so far, changed the score by −0.33 to +0.15 points.

### Why did the 32K greedy comparison lose?

All [98 document replies](../measurements/documents.csv) produced exactly 256 IDs. The worker verified two initial format hints and a third ID with the prompt, leaving 253 IDs in every measured continuation. The table pools just these later rounds. Times are milliseconds per round and include any cooling holds. The client comparison in [the benchmark report](BENCHMARKS.md#fourteen-questions-per-document) also includes the stream transport.

| Document | T | Rounds | IDs per round | Proposals accepted | Draft | Verify |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 0 | 2,190 | 2.773 | 59.51% | 2.866 | 31.737 |
| 32,768 | 1 | 2,809 | 2.882 | 55.01% | 2.872 | 33.438 |
| 131,072 | 0 | 1,603 | 2.841 | 56.12% | 2.940 | 36.778 |
| 131,072 | 1 | 2,050 | 2.962 | 50.62% | 2.857 | 39.272 |

In the 12 greedy 32K losses, the worker needed 96.08 rounds per answer compared with 86.42 in the 12 wins. Mean verification time per round was actually lower in those losses (31.17 vs 32.37 ms). Reducing the number of target passes on these questions is worth investigating. Splitting by outcome cannot identify a cause. The response IDs differ between services and the sampled questions differ from the greedy ones.

### One captured graph for the drafter

The DFlash2 step was a sequence of separate launches with two cuBLAS products per attention layer, whose shapes follow the position. `GB10_DRAFT_FUSE=1` replaces it with fused kernels that can be captured once:

* **Attention.** One scan kernel gives each block one of the eight key heads and up to 256 cached rows, and scores them against that head's 32 query vectors. A merge kernel joins the slices and restores the head order. The pair replaces both cuBLAS products, the softmax and the reordering. It sums in its own order, which is where the arithmetic differs from the separate kernels.
* **Shared launches.** The anchor embedding, mask rows and first normalization are one kernel. So are the convolution weights with the input convolution, the rotation of queries with the block's own keys and values, the gate and up products with their activation, and the output convolution with the next normalization. The rescored list goes straight to a top-16 selection instead of two shortlist passes. The kernels use the same [early launch](#scheduling-the-verification-graph) as the verifier.
* **Position on the device.** The position, the anchor ID and the first context row are read from a small device buffer, so no launch parameter depends on them. There is one graph per number of newly committed rows, up to 16. When more rows arrive at once, their keys and values are prepared by separate launches and the query block still runs as a graph.
* **The first product stays outside.** The projection of the target features to the draft width is launched before the graph. With it inside, the median draft was 2,440 and 2,485 µs; outside, 2,388 and 2,396 µs. The likely reason is that it keeps the device busy while the host submits the graph. We did not isolate that.

`GB10_DRAFT_KV8=1` also keeps the drafter's keys and values as eight-bit integers with one scale per head and position, in the memory the BF16 rows used. In alternating probe runs that took the median from 2,328 and 2,308 to 2,198 and 2,176 µs. Both settings need the vocabulary screen and 4- to 6-bit draft weights; otherwise the separate kernels run. DSpark does not use this path. Traced launches per round fell from 118.6 to 68.9 (`val-next-draft-trace-off1` and `-kv1`).

**Draft time.** Replies of 256 tokens at temperature 1 over the eight task kinds ([every run](../measurements/draft-fused-live.csv)). The arm is `separate` for the old kernels, `fused` for the graph with the BF16 cache and `fused-kv8` for the default. Rows are in the order they ran:

| Run (`val-next-draft-...`) | Arm | Seeds | Replies | Draft ms per round | Verify ms per round | tok/s |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `4096-off1` | separate | 17 29 43 | 24 | 2.994 | 32.319 | 85.96 |
| `4096-on1` | fused | 17 29 43 | 24 | 2.453 | 31.666 | 89.13 |
| `4096-on2` | fused | 31 47 59 | 24 | 2.411 | 31.931 | 89.36 |
| `4096-off2` | separate | 31 47 59 | 24 | 2.912 | 31.992 | 89.18 |
| `4096-kv1` | fused-kv8 | 17 29 43 | 24 | 2.270 | 30.749 | 88.89 |
| `4096-kv2` | fused-kv8 | 31 47 59 | 24 | 2.227 | 30.501 | 92.01 |
| `4096-off3` | separate | 17 29 43 | 24 | 2.865 | 30.683 | 90.53 |
| `1046000-kv1` | fused-kv8 | 17 | 8 | 2.355 | 54.786 | 53.85 |
| `1046000-off1` | separate | 17 | 8 | 2.976 | 55.015 | 53.54 |
| `4096-kv3` | fused-kv8 | 71 83 97 | 24 | 2.193 | 31.104 | 92.54 |
| `4096-off4` | separate | 71 83 97 | 24 | 2.880 | 30.494 | 89.40 |
| pooled, nine seeds (`off1`, `off2`, `off4`) | separate | all nine | 72 | **2.928** | 31.592 | 88.15 |
| pooled, nine seeds (`kv1`, `kv2`, `kv3`) | fused-kv8 | all nine | 72 | **2.231** | 30.782 | 91.12 |

The draft step is 0.70 ms shorter at 4,096 and 0.62 ms at 1,046,000. That alone is worth about 2.1% and 1.1% of a round. The pooled rates differ by 3.4%, but part of that is verification time, which the drafter does not change and which moved with the rows per round and with other work on the machine: the one-minute load ranged from about 1 to 56 over these runs. The eight replies at a million tokens show the draft time and support no claim about the rate.

**What changes in the output.** Proposals now differ by rounding and by the cache quantization, so replies are no longer token-identical to those of earlier builds. The verifier is unchanged and the [acceptance rule](DRAFT.md#what-the-verifier-guarantees) is exact for whatever the drafter proposes, so replies still follow the distribution the target computes. [Greedy text is not independent of the draft path](DRAFT.md#reproducible-greedy-text): with this drafter 48 of the 73 greedy speedbench texts equal those of the separate kernels, and the 400 lookup verdicts at 245,760 and at 1,046,000 are the same ([the repeated checks](BENCHMARKS.md#the-build-of-2026-12-23)). In a paired verifier probe the token digests were equal in all four runs, with means of 31.879 and 31.990 ms with the settings off and 31.819 and 31.955 with them on. With both settings at 0 the proposals are byte-identical to the previous kernels and the 24 replies are token-identical to the previous build.

**Are the proposals as good?** We replayed fixed anchors from the replies after 4,096 tokens and compared candidates with the separate kernels ([anchor study](../measurements/draft-fused-anchors.csv)). As a control we flipped the last BF16 bit of the first layer's attention output in the old path:

| Against the separate kernels | Anchors | Same top candidate | Same set of 16 | Shared of 16 | Median score difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| fused, BF16 cache | 2,040 | 99.39% | 81.44% | 15.81 | 0.067 |
| fused, eight-bit cache | 2,040 | 99.06% | 77.02% | 15.76 | 0.078 |
| control, last bit flipped | 1,020 | 99.43% | 81.98% | 15.82 | 0.066 |

The fused kernels alone move the candidates about as much as one flipped bit does. The eight-bit cache moves them a little more. Over all 6,120 anchors neither changes how far the proposals match the recorded reply. Differences are paired, with standard errors that treat anchors as independent; neighbouring anchors overlap, so the true errors are larger:

| Path | Greedy prefix | Change | Probability-weighted prefix | Change | Median draft |
| --- | ---: | ---: | ---: | ---: | ---: |
| separate | 2.2683 | | 1.9974 | | 2,777 µs |
| fused, BF16 cache | 2.2701 | +0.0018 ± 0.0021 | 1.9973 | -0.0001 ± 0.0002 | 2,284 µs |
| fused, eight-bit cache | 2.2686 | +0.0003 ± 0.0026 | 1.9970 | -0.0004 ± 0.0003 | 2,174 µs |

These were tried and not adopted. Times are median µs per draft; repeats of one arm differed by 8 to 45 µs, so most of them are not resolved:

* Rescoring only the best 32, 64 or 128 screened IDs: 2,341, 2,349 and 2,356 against 2,388 and 2,396. The set of 16 stayed the same at only 10.4, 28.8 and 54.5% of positions, and the reply's own token was among the 16 at 68.8, 70.2 and 71.2% of positions against 72.5%.
* Letting kernels that wait for their input request weights or cached rows ahead: 2,399 to 2,473 against 2,388 and 2,396.
* `GB10_WARM` at 8,192, 16,384 and 65,536: 2,379, 2,364 and 2,385 against the same two. On the final code 16,384 gave 2,221 against 2,230. The default stays at 4,096.
* With the first product still in the graph (2,440 and 2,485): writing the result to host memory 2,471, splitting the gate product eight ways 2,460, a larger prefetch for the convolution weights 2,422, a larger or no prefetch for the gate 2,436 and 2,490, and for the cached rows 2,465 and 2,525.

Capture and early launch both contribute: on the first version, 2,432 with both, 2,612 without capture and 2,482 without early launch, against 2,894 for the separate kernels.

The `q5` profile gets the same defaults, because it shares the drafter. Its draft times and the sanitizer runs came later and are [below](#where-a-draft-step-spends-its-time). Live runs of 24 replies at 245,760, 966,000 and 1,046,000 were made later, with [all default changes together](BENCHMARKS.md#the-build-of-2026-12-23).

## Scheduling the verification graph

A verification round at 4,096 ran 1,442 kernels in one captured graph. Most of them are short and each waited for its predecessor to drain. Four changes leave every product, sum and order unchanged and only change when and how kernels start. The 24 first replies at 4,096 and the four at 245,760 and 1,046,000 were token-identical to the base engine after each change ([runs](../measurements/scheduling.csv)). The counts in this section are from those builds; [fused launches](#fewer-medium-sized-launches) later removed about 230 more.

* Early dependent launch (`GB10_EARLY`). Listed kernels call `griddepcontrol.wait` before reading earlier results and then `griddepcontrol.launch_dependents`. After capture `early.cuh` turns the edges into those kernels into programmatic edges, 1,105 of 1,442. cuBLAS and attention kernels keep full edges.
* First-bytes prefetch (`GB10_WARM_EXPERTS`, `GB10_WARM`). Before waiting, each expert warp asks L2 for the first 4,096 bytes of its tile stream and scales (the up products [now ask for 8,192](#fewer-resident-blocks-for-the-expert-products)), and each dense product for the first 4,096 bytes of its tiles or BF16 row, with `cp.async.bulk.prefetch.L2`. An expert product reads the job list written two launches earlier: once a grid can start early its predecessor has passed the wait, so that list is complete. The value only selects what to prefetch. The products read the list again after the wait.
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

With early launch a kernel's duration includes its wait, so the after column is left empty where that wait dominates. The graph span fell by 1.35 ms. The dense projections run at 90 to 95% of the bus. The NVFP4 up projections stay 1.25 ms above their floor, about 33 µs per launch, while the down projections with the same code reach 96%. Grid order, block width, loads that skip L1 and prefetch depth did not change that. Those trials had twelve blocks per SM; [a cap on the resident blocks](#fewer-resident-blocks-for-the-expert-products) with a deeper prefetch did shorten the round.

| Length | Replies | Verify ms before | Verify ms after | Draft ms before / after | tok/s before / after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 24 | 31.83, 31.97 | 30.65 | 2.83 / 2.85 | 87.60, 87.26 / 90.66 |
| 245,760 | 4 | 44.55 | 42.93 | 3.00 / 3.00 | 63.28 / 65.52 |
| 1,046,000 | 4 | 73.94 | 71.73 | 3.07 / 3.07 | 38.28 / 39.41 |

The 245,760 row used the build before `GB10_PIPE` was turned off. Two interleaved pairs of eight replies at 4,096 gave 32.24 and 32.32 ms without and 31.13 and 31.05 ms with the first set of changes.

Paired verifier probes ([duels](../measurements/scheduling-duels.csv)) decided each setting; their token digests matched in every arm. On the final defaults `GB10_BLEND3=0` took 34.06 to 34.15 ms against 33.78 to 33.81 with it. `GB10_WARM=4096` took 33.86 and 33.93 against 34.09 and 34.16 without. 8,192 bytes of expert prefetch was slower than 4,096 with the twelve blocks per SM of that build; with four it is faster for the up products ([below](#fewer-resident-blocks-for-the-expert-products)).

These did not help and are off or not committed:

* `GB10_PIPE`, queueing the sampling kernels behind the graph without a host synchronization: 31.25 ms per round either way over two interleaved pairs.
* `GB10_EXPERT_SWAP` and `GB10_EXPERT_WARPS` (2 or 8): within 0.1 ms of the default.
* Selecting and grouping routes in one launch: flat. Joining the query and key preparation into one launch: 0.35 ms slower. Prefetching the next visit's projections from an earlier kernel: flat. Expert weight loads that skip L1: flat.
* Shared-memory staging of the sampling walk: under 1 µs per round, removed.
* Cutting the verification graph into four captured pieces so the device starts before the host has submitted all of it (`GB10_PIECES`, not committed): 30.98 and 30.94 against 31.02 and 31.00 ms. The trace showed 0.61 ms between the last draft operation and the first graph kernel, but most of that was tracing overhead.

These four changes left the draft path alone. Between two verification graphs the trace showed 125 launches, 2.67 ms of kernel time and about 0.30 ms of gaps. Draft time per round, 2.85 ms, was only about 0.28 ms above the drafter's kernel time. Its attention took position-dependent cuBLAS shapes, so it could not be captured once, and a bitwise-equal replacement would have to reproduce cuBLAS's summation order over up to 2,055 rows. A later change accepted different rounding and captured it ([one captured graph for the drafter](#one-captured-graph-for-the-drafter)).

#### Where a draft step spends its time

A trace of 60 rounds after 4,096 tokens (`val-dec24-draft-trace-base`) splits the captured draft step of the build of 2026-12-23. Bytes are calculated, times say by how much each part moves the end of the completed work, in µs ([ledger](../measurements/draft-ledger.csv)):

| Part | Launches | MB read | Floor at 231 GB/s | Measured |
| --- | ---: | ---: | ---: | ---: |
| Feature projection | 1 | 16.6 | 72 | 79 |
| Keys and values of the newly committed rows | 4 | 18.4 | 80 | 118 |
| Attention and convolution, five layers | 35 | 102.5 | 444 | 606 |
| Feed-forward, five layers | 10 | 127 | 550 | 590 |
| Scan of the draft cache, eight-bit, full window | 10 | 21 | 91 | 156 |
| Vocabulary screen and its filter | 2 | 116.6 | 505 | 540 |
| Rescoring | 1 | up to 33 | up to 143 | 62 |
| Other small kernels | 5 | about 1.4 | 6 | 31 |
| **Total** | 68 | **about 436** | **about 1,890** | **2,182** |

The large products run near the rate of the bus. The excess sits in the short kernels of the five layers, which wait for latency, and in one double read: the key and value weights of the query block were read a second time for the rows committed in the round before. Those 118 µs are 18 for the normalization, 93 for the two projections and 7 for placing the rows. Outside the step, 10.7 µs pass between the last sampled ID and the first draft launch and 11.8 between the end of the draft and the verification. The chain is sampled on the host from 7.6 KB copied back. Moving it to the device could save at most about 12 µs and was not built.

**One read for both.** With `GB10_DRAFT_SHARE=1` the committed rows go through the key and value projections in the launch of the query block, so the 18.4 MB are read once. That leaves about 418 MB and a floor of 1,810 µs. The proposals keep their bits, in a kernel test on random weights and in the replies. Separate executables in the order without, with, with, without, no thermal pause:

| Length | Replies | Draft ms, separate | Draft ms, shared | Paired change of the draft, ms (95%) | Paired change of verification, ms (95%) | ID digest |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4,096 | 24 | 2.207, 2.242 | 2.157, 2.191 | −0.050 (−0.061 to −0.039) | +0.076 (−0.060 to +0.211) | `c06ed19746` |
| 245,760 | 8 | 2.278, 2.284 | 2.258, 2.245 | −0.030 (−0.041 to −0.019) | +0.198 (+0.095 to +0.301) | `2937d51434` |
| 1,046,000 | 8 | 2.337, 2.351 | 2.323, 2.295 | −0.036 (−0.052 to −0.021) | +0.051 (−0.015 to +0.116) | `18cd042bd3` |

The draft is shorter at every length, but these runs show no gain in tok/s: −0.07%, −0.39% and −0.03%, and the interval at 245,760, −0.65 to −0.14%, excludes zero on the wrong side. The setting does not touch the verifier. The two shared runs at 245,760 differ from each other by 0.28 ms of verification, so drift between runs is a likely cause, and the intervals, which pair replies, do not cover it.

An executable that alternated between the two reads from one round to the next, with the roles swapped in a second process, removes that drift. Shared minus separate in µs, mean ± standard error with 5% trimmed at each end ([differences](../measurements/draft-share-alternation.csv)):

| Length | Pairs of rounds | Draft block | Verification graph | Whole round | ID digest |
| ---: | ---: | ---: | ---: | ---: | --- |
| 4,096 | 1,306 | **−48.5 ± 0.4** | +2.0 ± 6.8 | −45.1 ± 7.2 | `4732909ee7` |
| 245,760 | 607 | **−47.9 ± 2.5** | −63.2 ± 25.3 | −117.1 ± 27.0 | `2937d51434` |
| 1,046,000 | 649 | **−50.1 ± 3.7** | +3.7 ± 29.0 | −47.9 ± 30.1 | `18cd042bd3` |

The effect is the draft block: 48 to 50 µs at every length, about 0.15% of a round at 4,096 and 0.1% at the long lengths. The further 63 µs in the verification graph at 245,760 are unexplained, since the setting does not touch the verifier, and the 117 µs there should not be read as the gain. The rule for the default was set beforehand: a faster whole round at both long lengths, with an interval that excludes zero at one of them. That one is 245,760, where the unexplained part contributes; at 1,046,000 the interval of the whole round includes zero. `GB10_DRAFT_SHARE=1` is the default of the overfitting profile and 0 of the others. [Every run](../measurements/draft-share-runs.csv) is listed.

**The `q5` profile.** Eight replies at 4,096 in the order old, new, new, old. The draft took 2.856 and 2.833 ms per round with the separate kernels and **2.116 and 2.152** with the captured graph, the eight-bit cache and the shared read. The shared read is not a default of `q5`, which without it should take about 0.05 ms more. The replies of the two arms differ, so their rates, 95.8 to 96.0 and 99.9 to 100.2 tok/s, do not measure the change.

**Sanitizer.** `tests/drafter.cu` runs the captured block on random weights, and `scripts/check --sanitizers` now includes it. Memcheck reported no error and no leak, synccheck and initcheck no error. Racecheck reported no hazard on the draft kernels with one proposal per path. Without that restriction it ran into its time limit twice, at 90 and 110 s. Synccheck ran before the last edit of three kernels (`rescore_list`, `best16`, `omit`), the others on the final ones. All of them used an executable that still held the screen described next. The whole `--sanitizers` command was not run for this change alone; it passed later on [the build of 2026-12-24](BENCHMARKS.md#the-build-of-2026-12-24).

#### Cheaper draft weights that were not adopted

Each variant proposed at the 6,120 anchors [used above](#one-captured-graph-for-the-drafter). The measure is the expected number of accepted proposals, computed from the target's probability of the recorded reply; the default has 2.6433, or 2.4047 when its chains also stop at the default cutoff. The criterion was a change whose standard error reaches zero. ± is one standard error that treats anchors as independent, which is too small as before ([every variant](../measurements/draft-variants.csv)).

**Fewer bits in the drafter's attention** (`GB10_DRAFT_ATTN`, default 6):

| Bits | Median draft, µs | Accepted proposals | With the cutoff |
| ---: | ---: | ---: | ---: |
| 6 | 2,127 | 2.6433 | 2.4047 |
| 5 | 2,036 | +0.0071 ± 0.0035 | +0.0191 ± 0.0040 |
| 4 | 1,964 | −0.0884 ± 0.0072 | −0.0851 ± 0.0072 |

Four bits are rejected. Five bits pass this study. They were not run live: the 91 µs would be worth about 0.3%, less than 48 replies per arm resolve. The default stays at 6.

**A vocabulary screen in a subspace.** The screen reads 116.6 MB to pick candidates. Projecting the query and the vocabulary to a few hundred fitted directions, at four bits per value, reads much less. The directions were fitted on texts other than the benchmark's. This is not in the code:

| Directions | Kept per bin | Median draft, µs | Accepted proposals |
| --- | ---: | ---: | ---: |
| none, the default | 4 | 2,094 to 2,101 | 2.6433 |
| 256, first set of texts | 4 | 1,708 | −0.3743 ± 0.0137 |
| 320, first set | 4 | 1,719 | −0.2348 ± 0.0109 |
| 384, first set | 4 | 1,757 | −0.1088 ± 0.0070 |
| 512, larger set | 4 | 1,829 | −0.0269 ± 0.0036 |
| 384, larger set | 8 | 1,846 | −0.0152 ± 0.0029 |
| 512, larger set | 8 | 1,910 | −0.0049 ± 0.0022 |
| 384, larger set, recent tokens added | 4 | 1,782 | not kept |
| 512, larger set, recent tokens added | 4 | 1,838 | not kept |
| none, recent tokens added | 4 | 2,112 | not kept |

"Recent tokens" are the last IDs of the session, always offered as candidates beside the screen's own. A first version that let them displace other candidates lost 0.32 accepted proposals. For the last three rows only the times are on record; their scores were read at the time and not kept. The best variant, 512 directions with recent tokens, takes 263 µs off a draft, about 0.8% of a round, and narrowly missed the criterion. It was not run live. Directions fitted on the benchmark's own text looked much better than on other text, so a result obtained that way does not transfer.

**Asking for memory early.** Three variants, removed again. Launching the feature projection on a second stream beside the sampler hid its 80 µs, but the sampler went from 91 to 149. Requesting the same weights into L2 instead took the projection from 81–83 to 62–67 µs and the sampler from 92 to 112–117. Letting the last draft launch ask for the verifier's first weights looked 60 to 90 µs better in a first run, and a second did not repeat it.

### Fewer, medium-sized launches

After the changes above a round still ran more than 1,150 kernels, most of them a few microseconds long. `GB10_FUSE` runs groups of them as one launch each. Every product, sum, rounding and reduction order stays as it was, only the number of launches and what may overlap changes. It is a bit mask. The bits of this section make 47, the default of the build of 2026-12-23, and 0 gives the separate launches. [Four more bits](#shorter-waits-in-the-small-launches) make 1,007, the present default of the `q5`, `fp8` and `bf16` profiles. The overfitting profile keeps 47. The fused kernels run only for steps of up to 16 rows, so prompts are read by the separate launches as before.

| Bit | Default | Fused launch |
| ---: | --- | --- |
| 1 | on | The attention-side convolution runs inside the MoE-side mix |
| 2 | on | The block update runs inside the next visit's mixes, together with the controller messages and the normalized controller inputs |
| 4 | on | Query preparation computes the relative-position logits, one m16n8k16 product each, in place of a cuBLAS GEMM |
| 8 | on | Key and value preparation runs beside the query kernel and waits for it only at its end |
| 16 | off | Route selection, grouping and input encoding in one launch: exact, but no gain |
| 32 | on | The gate kernel applies the controller blend, from weights stored in the order its products read them |

A fused kernel has to issue every load before its first store. In the first versions of bits 1 and 2 each of the nine channels a thread owns was loaded, mixed and stored in turn. Those versions were 0.39 and 0.44 ms per round **slower** than the separate launches (± 0.08 and 0.06). The likely reason is that the compiler cannot move a load above a store that might alias it, so a row waited for memory once per channel. Rewritten with all loads first, the two fusions measured 0.06 ± 0.05 and 0.13 ± 0.04 ms faster in the next probe, and 0.11 and 0.16 ms faster in the final code.

A trace of nine verification graphs (6.78 rows on average) counted 1,154 kernels without fusion and 825 with all six bits. 47 was not traced. Its count, about 921, is derived: bit 16 removes two launches in each of the 48 visits. A later trace of 199 graphs with 47 counted 924.

The logits are the same bits. SHA-256 over the full FP32 logits of steps with 1 to 9, 12 and 16 rows gave `02826b9bd6be1c5d` after a short prefix (117,634,104 bytes) for the build without this code and for `GB10_FUSE` 0, 47 and 63. On the image of 1,046,000 tokens (59,217,168 bytes) 0, 47 and 63 all gave `cb20650420b3fd15`; the build without this code was not run there.

Replies of 256 tokens at temperature 1 ([runs](../measurements/fusion.csv)), 24 at 4,096 and eight at the long lengths. All replies of one length have the same IDs, so rounds, committed tokens and rows are equal too:

| Length | `GB10_FUSE` | Verify ms | Draft ms | tok/s | Digest of the IDs |
| ---: | --- | ---: | ---: | ---: | --- |
| 4,096 | 0 (two runs) | 30.69, 30.69 | 2.86, 2.88 | 90.54, 90.47 | `70e988c172` |
| 4,096 | 63 (two runs) | 29.93, 29.93 | 2.87, 2.87 | 92.57, 92.59 | `70e988c172` |
| 4,096 | 47 | 29.87 | 2.88 | 92.74 | `70e988c172` |
| 245,760 | 0 | 40.31 | 2.98 | 72.16 | `84dc896546` |
| 245,760 | 63 | 39.41 | 3.00 | 73.65 | `84dc896546` |
| 1,046,000 | 0 | 54.96 | 3.04 | 53.53 | `5c6beb5443` |
| 1,046,000 | 63 | 54.20 | 3.04 | 54.24 | `5c6beb5443` |

The runs with 0 and 63 at 4,096 alternated. The run with 47 came later, alone. The long runs used 63, which is 47 plus bit 16; 47 itself was timed there only [together with the other changes](BENCHMARKS.md#the-build-of-2026-12-23). In the paired probe below the two differ by 0.001 ms.

Verifier probes of `tools/duel.py` on the final code ([duels](../measurements/fusion-duels.csv)): 2, 3, 4, 5 and 8 rows, 60 timed steps per arm from an empty session, four repetitions. For each step the fastest repetition counts. The ± is the standard error of the per-step differences. The left column adds a bit to `GB10_FUSE=0` (29.373 ms), the right column removes one from 63 (28.582 ms) and was measured for two bits only. Token digests matched in every arm.

| Bit | Alone, ms | Removed from 63, ms |
| ---: | ---: | ---: |
| 1 | −0.109 ± 0.014 | |
| 2 | −0.155 ± 0.021 | |
| 4 | −0.010 ± 0.007 | +0.105 ± 0.005 |
| 8 | −0.088 ± 0.007 | |
| 16 | +0.091 ± 0.054 | −0.001 ± 0.004 |
| 32 | −0.288 ± 0.027 | |
| All six (63) | −0.765 ± 0.013 | |

Bit 4 gains nothing alone but 0.1 ms once the others are on. Bit 16 gains nothing in either position and is off.

These did not help and are not in the code. All but the last were measured on development builds with more noise between runs, where differences below about 0.15 ms were not resolved.

* Summing the expert outputs inside the fused start of a visit: 0.33 ms slower in the first version, then between 0.57 ms faster and 0.17 ms slower in three later duels.
* Launching the history scan and its merge early: 0.11 ms slower alone, and removing it from the full set gained 0.28 ms.
* Prefetching the controller and router weights in the kernel that starts a visit: −0.297 ms against the separate launches with it, −0.326 without. In the traces that kernel grew from about 11 to 22 µs and the output projection from about 27 to 37 µs.
* Prefetching the output projection: flat with 16 KiB per tile (−0.398 against −0.369 ms), worse with 32 KiB (−0.155).
* Issuing all loads together in the short row products and the merge as well: 0.22 ms slower alone, 0.03 ms slower on top of the others.
* Computing the next visit's controller messages in their own launch: −0.728 against −0.744 ms.

Not run for this change alone: the device checks of the `fp8`, `bf16` and `q5` profiles. They passed on [the build with all default changes](BENCHMARKS.md#the-build-of-2026-12-23), as did the sanitizers on the three small kernel tests. A KV image written with it was not compared byte for byte.

### Shorter waits in the small launches

A trace of 199 verification graphs at 4,096 with `GB10_FUSE=47` (4.34 rows on average) shows what the small kernels still cost. A kernel is charged the time by which it moves the end of the completed work, its *front*. The parts add up to the graph of 28.933 ms and 924 kernels:

| Kernel | Launches | Front ms |
| --- | ---: | ---: |
| Expert up, NVFP4 and MX | 48 | 13.248 |
| Expert down | 48 | 5.764 |
| Dense input projections | 48 | 3.164 |
| Output projections | 48 | 1.267 |
| Output head | 1 | 1.121 |
| **Large products** | 193 | **24.564** |
| Attention scan | 48 | 0.992 |
| Mixes (`compose`) | 96 | 0.739 |
| Four-bit encoder between up and down | 44 | 0.473 |
| Merge of the scan | 48 | 0.352 |
| Controller gates | 47 | 0.292 |
| Query preparation (`prepare_bias`) | 48 | 0.267 |
| Controller row products (`few_rows3`, `few_rows`) | 48 | 0.325 |
| Router | 48 | 0.187 |
| Route selection | 48 | 0.150 |
| Refinement of the head | 1 | 0.143 |
| `settle` | 47 | 0.105 |
| Eight-bit encoders, input and between | 8 | 0.108 |
| Four-bit encoder of the input | 44 | 0.066 |
| Others | | 0.169 |
| **Small kernels** | 731 | **4.368** |

At 1,046,000 (130 graphs, 4.50 rows) the graph takes 50.071 ms with 940 kernels: `far_share` 18.331 ms, the scan 2.072, `far_merge` 0.400 in eight launches that read about 12.8 MB of partial results, and the other small kernels much as above. The bytes demanded per class were not counted again; the floors above are those of the earlier build.

The graph is one chain on one stream, with idle gaps of 0.1 µs. This is the order in a local visit after the first pass, with the front in µs and the large products in brackets. It is the mean of the 88% of these visits that run exactly these kernels:

sum 0.7, mix 8.5, `few_rows3` 8.6, gates 8.6, `settle` 2.8, [dense input 67.7], `prepare_bias` 5.1, `prepare_kv` 0.5, scan 16.2, merge 6.9, [output projection 26.1], mix 5.3, `few_rows` 5.0, gates 3.7, `settle` 1.7, router 4.0, selection 3.1, grouping 0.8, encoder 1.5, [expert up 264.5], encoder 9.8, [expert down 114.2].

| Visit | Small kernels, µs | Large products, µs |
| --- | ---: | ---: |
| local, first pass | 66 | 476 |
| local, later passes | 93 | 472 |
| global, first pass | 100, of which the scan 43 | 462 |
| global, later passes | 130, of which the scan 45 | 463 |

**Most of the small time does not disappear when a small kernel gets shorter.** While one runs, the next large product has already started early and prefetches its first weights. A shorter small kernel leaves less time for that, and the product then waits instead. Two traces show it. Starting the encoder between the two expert products only after the up product has drained cut its front from 0.43 to 0.23 ms and lengthened the down products from 6.21 to 6.39. Requesting the operands of the next small kernels from the expert sum cut three of them by 0.15 ms and lengthened the down products by 0.14. How much of the 4.368 ms overlaps with such a prefetch was not measured. The controller and router weights are the largest part of what small kernels read, about 141 MB per round or 0.61 ms of the bus.

Four bits of `GB10_FUSE` shorten waits and leave the launches as they are. All are on in the `q5`, `fp8` and `bf16` profiles, which makes their default 1,007. The overfitting profile stays at 47: it has the [prefetch grid](#requesting-the-next-weights-while-the-small-kernels-run) for the same idle time, and [beside the grid](#the-grid-and-the-shorter-waits-together) the four bits gain nothing and bit 64 loses. Everything measured in this section was measured without the grid:

| Bit | What it does | Cost of removing it, ms |
| ---: | --- | ---: |
| 64 | Controller and router weights are read through 12-bit lossless planes | +0.018 ± 0.004 |
| 128 | The mixes and the query preparation request operands that no running launch writes before they wait | +0.085 ± 0.004 |
| 256 | The eight-bit encoders issue every load before their first store | +0.017 ± 0.004 |
| 512 | The encoder between the two expert products starts only after the up product has drained | +0.022 ± 0.005 |
| all four | | −0.158 ± 0.012 against 47 |

These are verifier probes with `tools/duel.py` as above (2, 3, 4, 5 and 8 rows, 60 timed steps, four repetitions; 47 took 27.954 ms). The single bits were removed from a set that also held a fifth one, dropped afterwards because it changed nothing (+0.002 ± 0.004). The token digest is the same in every arm. **The ± understates the error of a duel.** Two comparisons of code that turned out to be identical gave +0.022 ± 0.013 and −0.020 ± 0.011, and in development bit 128 alone gave −0.167 ± 0.020, −0.069 ± 0.020 and −0.045 ± 0.003 in three duels, the first two with two repetitions. Only bit 128 and the whole set are clearly above that. The other three bits are marginal by themselves, and bit 512 was never measured alone.

In real replies the gain is smaller. 24 first replies at 4,096, in the order old, new, new, old on the final executable:

| `GB10_FUSE` | Verify ms | Draft ms | tok/s |
| ---: | ---: | ---: | ---: |
| 47 | 28.596, 28.628 | 2.219, 2.216 | 95.25, 95.16 |
| 1,007 | 28.505, 28.540 | 2.204, 2.217 | 95.57, 95.43 |

That is **0.09 ms less per round, 0.3% more tok/s**. All replies are token-identical (`c06ed19746`), without a thermal pause at a one-minute load of 1.0 to 1.9. At the long lengths there is one pair of eight replies each, 39.924 against 39.980 ms at 245,760 and 51.804 against 51.912 at 1,046,000. They show identical tokens (`2937d51434`, `18cd042bd3`) and not a gain. Those four runs, and the duel, used the executable that still held the fifth bit. All these replies ran with the overfitting weights. In `q5`, `fp8` and `bf16`, where the bits are on, no first replies were measured: the default there rests on the identical logits below and on this result.

**Exactness.** With the steps of 1 to 9, 12 and 16 rows [used above](#fewer-medium-sized-launches), 1,007 gave the same `02826b9bd6be1c5d` after a short prefix. In the `q5`, `fp8` and `bf16` profiles 47 and 1,007 agree with each other. On the image of 1,046,000 tokens 1,007 and the build without this change both gave `cb20650420b3fd15`; that run used the earlier of the two executables. The device checks passed on the final one. The planes take device memory: the worker reports 29.193 GiB of storage instead of 29.143.

What did not help, in duels against 47 on development builds, where ± is as unreliable as above:

* More shared memory per expert block, to make room for the encoder that follows: 0.044 ± 0.018 ms slower.
* Starting the attention scan or its merge early: 0.062 and 0.060 ms faster alone, but on top of bits 128 and 256 the pair, with an even spread of their blocks over the SMs, gave −0.079 against −0.067 ms without. Dropped.
* Requesting whole rows of the gate and controller weights: −0.074 ms alone, but −0.061 together with bit 128 against −0.069 for that bit.
* Sixteen-byte loads in the four-bit encoders: together with bit 128 −0.064 ms, against −0.069 for that bit.
* Requesting the operands of the next small kernels in the expert sum: 0.017 ms slower alone. Together with bit 128 three variants gave −0.029, +0.035 and −0.005 ms, against −0.069 for that bit.
* The planes of bit 64 gave less than expected: 24% fewer bytes would be about 0.15 ms at the full bus rate, and the duels show 0.02 to 0.04.

**Not measured: a fork in the graph.** Encoding the expert input on a branch beside the router chain was written, but it did not compile in its only build and was not run. It could hide at most the input encoders, about 0.135 ms per graph, before the cost of the events that join the branches. See [the classes](../measurements/graph-classes.csv), [the path](../measurements/graph-path.csv), [the duels](../measurements/graph-duels.csv) and [the runs](../measurements/graph-runs.csv).

### Requesting the next weights while the small kernels run

What is left above the byte floor? Two kernel traces of the build of 2026-12-23 split the graph by class. A class is charged the time by which it moves the end of the completed work, and its floor is its demanded bytes at 231 GB/s. At 4,096, 192 graphs with 4.27 rows on average:

| Class | Launches | ms | Floor ms | Above the floor, ms | Per launch, µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| NVFP4 expert up | 44 | 11.679 | 10.801 | +0.879 | +20.0 |
| NVFP4 expert down | 44 | 5.021 | 5.417 | −0.397 | −9.0 |
| Dense input projections | 48 | 3.173 | 3.224 | −0.050 | −1.0 |
| MX expert up | 4 | 1.509 | 1.408 | +0.101 | +25.3 |
| Output projections | 48 | 1.262 | 1.149 | +0.113 | +2.4 |
| Output head | 1 | 1.124 | 1.065 | +0.059 | +59.0 |
| MX expert down | 4 | 0.708 | 0.704 | +0.004 | +1.1 |
| **All products** | 193 | **24.476** | **23.768** | **+0.708** | |
| **Small kernels** | 730 | **4.284** | | | +5.9 |

The products together are 0.7 ms, or 3%, above their floor of 23.8 ms. The up product pays about 11 µs per launch to start and then reads at 223 GB/s, by a linear fit over its launches. The down product is below its floor because it requests its first bytes while the encoder before it still runs. The rest of the graph's 28.772 ms is time in which small kernels run and the bus is mostly idle. Four gaps between products hold most of it:

| Gap | ms at 4,096 | ms at 1,046,000 |
| --- | ---: | ---: |
| Dense input projections to output projection | 1.584 | 21.265 |
| Expert down to the next input projections | 0.937 | 1.067 |
| Output projection to expert up | 0.908 | 0.959 |
| Expert up to expert down | 0.468 | 0.539 |

These are the NVFP4 visits. The four MX visits add 0.20 and 0.23 ms. At 1,046,000 (214 graphs, 4.33 rows, 49.479 ms) the products take 25.197 ms against a floor of 24.203, and the first gap contains the distant scan, whose `far_share` alone takes 18.242 ms.

**A grid that only asks for memory** (`GB10_HERALD`). One extra grid of four blocks runs in the captured graph without edges, beside all other launches. The products write a progress word when they end, and the grid follows it. At each stage it asks L2 for weights that a later launch will read, in pieces of 4 KiB:

* bit 1: when a down product ends, the input projections of the next visit;
* bit 2: when the input projections end, the output projection of the same visit. It is skipped for a global scan of more than 8,192 rows, which would evict the weights before they are used;
* bit 4: ahead of either, the weights of the small kernels in between.

A product cannot make this request itself as it finishes. Its own last loads then queue behind the request and the small kernels wait for them, as the first trial below shows. The number of blocks sets the rate of the requests, which has to stay near that of the bus. The grid reads immutable weights and writes nothing, so no result can depend on it. It skips a stage that it reaches too late, and if it cannot run beside the other launches it gives up after 50 million clocks: a slow round, not a wrong one.

`GB10_HERALD=7` is the default of the overfitting profile and 0 of the others. `GB10_HERALD_BLOCKS=4` is the rate, and `GB10_HERALD_AT=0` makes the down product report when its last block with work ends.

**First replies**, 256 IDs at temperature 1, with no thermal pause and one-minute loads of 1.1 to 2.1 ([every run](../measurements/prefetch-runs.csv)). The order was off, on, on, off, or one pair where one value is given:

| Length | Replies | Executable | Verify ms, off | Verify ms, on | tok/s, off | tok/s, on | ID digest |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 4,096 | 24 | development | 28.598, 28.628 | 28.145, 28.162 | 95.26, 95.15 | 96.70, 96.58 | `c06ed19746` |
| 245,760 | 8 | development | 39.871 | 39.586 | 77.58 | 78.06 | `2937d51434` |
| 245,760 | 8 | final | 39.966, 39.929 | 39.483, 39.456 | 77.36, 77.41 | 78.24, 78.32 | `2937d51434` |
| 1,046,000 | 8 | development | 51.707 | 51.626 | 56.93 | 56.98 | `18cd042bd3` |
| 1,046,000 | 8 | development | 51.801, 51.810 | 51.623, 51.551 | 56.80, 56.84 | 56.99, 57.09 | `18cd042bd3` |

That is, with the distant read of the 2026-12-23 build, **0.46 ms less verification per round and 1.5% more tok/s at 4,096**, 0.48 ms and 1.2% at 245,760 with the final executable, and 0.17 ms and 0.3% at 1,046,000, where the distant scan fills most of the idle time. All replies of a length are token-identical. Only the four runs marked final compare the two arms on the executable of this change. The other pairs used two development executables with the same three settings, before unused options were removed. The final executable has one run with the grid at each of the other lengths, 28.043 ms at 4,096 and 51.482 at 1,046,000, with the same digests and no run without it. At 245,760 the development pair shows a smaller gain, 0.29 ms, than the final one. At 1,046,000 the arms do not overlap, but the difference is as small as their spread.

A trace with the grid shows where the time goes. It has 90 graphs of 4.17 rows on the same four replies as its reference, which had a dropped option on that the probe below puts at −0.02 ms. The graph fell from 28.595 to 27.866 ms, the output projections from 1.276 to 0.831 and the input projections from 3.261 to 2.781. The small kernels rose from 4.324 to 4.637, because they wait behind the requests.

**Request rate.** Paired verifier probes with `tools/duel.py` (4,096-token prefix, widths 2, 4, 5 and 7, twelve rounds, two repetitions, one token digest in all 66 arms). Each row is the difference to the arm without the grid in the same job, where a round took 31.9 to 32.1 ms:

| Blocks | Warps per block | Bytes per request | Difference, ms |
| ---: | ---: | ---: | ---: |
| 1 | 1 | 4,096 | +1.650 |
| 1 | 1 | 8,192 | +0.284 |
| 2 | 1 | 4,096 | +0.231 |
| 2 | 1 | 8,192 | −0.313 |
| 4 | 1 | 2,048 | −0.091 |
| **4** | **1** | **4,096** | **−0.448, −0.461, −0.540** |
| 4 | 4 | 4,096 | −0.407 |
| 8 | 4 | 4,096 | −0.139 |
| 8 | 8 | 4,096 | −0.084 |
| 16 | 8 | 4,096 | +0.247 |
| 32 | 4 | 4,096 | +3.070 |

The default ran in three jobs, whose spread of 0.09 ms is the least a difference between two rows must exceed. Too slow a grid falls behind the products, too fast a one delays the small kernels. With 48 blocks, in an earlier job that reported before the down product ended, a round took 16.5 ms more, presumably because the grid kept other launches off the device.

What was tried and dropped ([every arm](../measurements/prefetch-duels.csv), [the traces](../measurements/prefetch-classes.csv)):

* **Requests from the last blocks of the preceding product**, without a grid: −0.153 to +0.062 ms in eleven arms. In a trace of the largest variant the input projections fell from 3.261 to 1.992 ms and the output projections from 1.276 to 0.334, but the NVFP4 down product grew from 4.923 to 7.094. The graph took 28.492 instead of 28.595 ms.
* **The experts of the previous round.** The most-routed expert of a visit was among those of the previous round 85% of the time. Requesting one or two of them ahead gave −0.487 against −0.420 ms at best and +0.764 against +0.231 at worst.
* **A limit on the bytes per stage, or an earlier report of the down product:** −0.594 ms at best against −0.540 for the default in the same job, within the noise. The limit was removed.

Not measured: a prefetch for the output head, whose excess is only 0.06 ms, and the grid in the `q5`, `fp8` and `bf16` profiles. The device checks passed with the grid on. Compute Sanitizer was not run on it. `GB10_TRAFFIC=2` logs the expert batches per visit that the table of classes is computed from.

#### The grid and the shorter waits together

The grid and [bits 64 to 512 of `GB10_FUSE`](#shorter-waits-in-the-small-launches) use the same idle time. One executable that holds both ran 24 first replies at 4,096 per arm. All runs are token-identical to the build of 2026-12-23 (`c06ed19746`), without a thermal pause ([every run](../measurements/grid-fusion.csv)):

| Grid | `GB10_FUSE` | Verify ms per round | tok/s |
| --- | --- | ---: | ---: |
| **7** | **47** | **28.099, 28.039** | **96.84, 97.07** |
| 7 | 1,007 | 28.457, 28.449 | 95.69, 95.74 |
| off | 1,007 | 28.511, 28.469 | 95.54, 95.65 |
| 7 | 111 (47 and bit 64) | 28.557 | 95.34 |
| 7 | 175 (47 and bit 128) | 28.038 | 97.02 |
| 7 | 303 (47 and bit 256) | 28.080 | 96.84 |
| 7 | 559 (47 and bit 512) | 28.068 | 96.89 |
| 7 | 943 (all but bit 64) | 28.042; 28.431 disturbed | 96.99; 95.67 |
| 3 | 1,007 | 28.268 disturbed | 96.23 |

The gains do not add up. With the grid on, bits 128, 256 and 512 change nothing measurable, and bit 64 takes the grid's gain away: 28.45 to 28.56 ms with it, 28.04 to 28.10 without. So the overfitting profile uses `GB10_HERALD=7` with `GB10_FUSE=47`. There is no run of this executable with neither. The off arms of the first table took 28.60 and 28.63 ms and other runs of the 2026-12-23 build that day 28.44 to 28.83, so the spread between series is as large as the gain, and only runs of this one series are compared here.

Two runs are marked as disturbed. The one-minute load rose during them, from 1.00 to 1.68 and from 1.08 to 1.51. A high load alone is not the reason: two of the other runs started at 1.6. The mark rests on the single replies. In the second run with 943, 11 of the 24 replies are within 0.12 ms of the same replies in the second default run and 13 are 0.30 to 1.08 ms slower, while bit 64 costs every reply 0.45 to 0.59 ms. The marks were set after the results had been seen, and the choice of 47 does not depend on them.

The likely cause is what the third part of the grid requests. It asks for the controller and router weights as they are stored, and with bit 64 the small kernels read the same weights from separate lossless planes. The requests then fetch bytes that nobody reads, and the planes arrive late. This is not proven. It fits the run without that part, `GB10_HERALD=3`: after its three disturbed replies at the start the others are 0.05 to 0.28 ms behind the default, not 0.4 to 0.5. A grid that requests the planes where they exist was not tried and is the open next step.

**Power and temperature** in the same runs, from the launcher's samples while the GPU is busy, 65 to 67 per run:

| Grid | `GB10_FUSE` | Mean W | 95th percentile W | Energy, J | Highest °C |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7 | 47 | 37.5, 37.3 | 38.0, 37.8 | 2,404, 2,433 | 66, 66 |
| 7 | 1,007 | 37.0, 37.4 | 37.8, 37.8 | 2,449, 2,434 | 66, 66 |
| off | 1,007 | 37.0, 36.7 | 37.5, 37.4 | 2,448, 2,460 | 66, 67 |

At 4,096 the default draws about 0.5 W, or 1.5%, more than 1,007 without the grid, and the temperature does not differ. The energy for the same replies is not higher, because the runs are shorter.

#### The grid and the far read together

The [order of the parts and the smaller blocks](#the-order-of-the-parts-and-smaller-blocks) of the distant read were measured without the grid, and the grid without them. One executable with all of it ran eight first replies per arm at 1,046,000 (seed 17). All runs are token-identical (`18cd042bd3`), without a thermal pause, at a one-minute load of 0.9 to 1.7 ([every run](../measurements/grid-far.csv)):

| Grid | `GB10_FAR_SHARE` | `GB10_FAR_ORDER` | Verify ms per round | tok/s | Mean W | Highest °C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| off | 2 | 0 | 51.892 | 56.78 | 48.7 | 71 |
| off | 3 | 1 | 51.497, 51.396, 51.414 | 57.20, 57.31, 57.29 | 49.4, 48.4, 48.1 | 73, 73, 74 |
| 7 | 2 | 0 | 51.401, 51.510 | 57.29, 57.19 | 49.7, 49.0 | 73, 74 |
| **7** | **2** | **1** | **51.202** | **57.49** | 50.0 | 73 |
| 7 | 3 | 0 | 52.011 | 56.66 | 50.0 | 74 |
| 7 | 3 | 1 | 51.961, 51.924, 51.967 | 56.70, 56.74, 56.69 | 50.0, 49.0, 49.4 | 74, 74, 75 |

The first row is the behaviour of the build of 2026-12-23. Without the grid the two far settings take 0.40 to 0.50 ms off, as measured before. With the grid and the older blocks the grid takes 0.38 to 0.49 ms off. With the grid and the smaller blocks nothing is left, with or without the order. So the conflict is between the grid and the smaller blocks. Why is not established. `GB10_FAR_SHARE=3` lets more blocks of the distant read run at once on an SM, and the four blocks of the grid have to run beside them, but no measurement here shows that this is the cause.

The overfitting profile therefore uses the grid with `GB10_FAR_SHARE=2 GB10_FAR_ORDER=1`. That arm and the one without any change ran once each. [Two runs of 24 replies](BENCHMARKS.md#the-build-of-2026-12-24) of each whole build later gave 51.80 ms for the build of 2026-12-23 and 51.08 for this one, with the same replies (`val-dec24b-*-1046000-*`). The first two runs, grid with share 3 and share 3 alone, were made about 20 minutes before the others. The gain of the grid alone is larger here than the 0.17 ms [measured first](#requesting-the-next-weights-while-the-small-kernels-run), which had three runs per arm; its size at this length is not settled. Not run: the order with the older blocks and without the grid on this executable, and the arms of this table at 245,760. There only [whole builds](BENCHMARKS.md#the-build-of-2026-12-24) were compared: with the same replies this one took 0.42 ms per round less than the build of 2026-12-23 with share 3 and 0.54 ms less with share 2, in two separate sets of runs.

The grid costs about 0.8 W at this length. With share 3 and the order the mean over the busy samples, 37 to 40 per run, was 50.0, 49.0 and 49.4 W with the grid against 49.4, 48.4 and 48.1 without, and the highest temperature 74, 74 and 75 °C against 73, 73 and 74. With the older blocks it was 49.7 and 49.0 W against 48.7.

### Fewer resident blocks for the expert products

The register file lets twelve blocks of an expert product, 48 warps, reside on one of the 48 SMs. A product of 20 experts then starts about 2,300 weight streams at once and each asks L2 for its first bytes. An unused dynamic shared-memory request caps the residents instead: an SM has 100 KiB of shared memory, so a block that requests 25 KiB leaves room for four. The kernel never touches that memory and every product and sum keeps its order. `GB10_UP_BLOCKS` and `GB10_DOWN_BLOCKS` set the cap and `GB10_WARM_UP` the L2 request of the up streams alone. The `overfitting` and `q5` profiles use 4, 4 and 8,192 bytes. The caps apply only to verification rounds, up to 16 rows (`MaxCheck`); prompt products keep all their blocks.

With `overfitting`, four runs of 24 first replies at 4,096 and four of eight replies (seed 17) at 245,760 and at 1,046,000, each set in the order old, new, new, old from one executable. Old is `GB10_UP_BLOCKS=0 GB10_DOWN_BLOCKS=0 GB10_WARM_UP=4096`. All replies of a length are token-identical ([runs](../measurements/occupancy.csv)):

| Run | Length | Arm | Verify ms | Draft ms | tok/s |
| --- | ---: | --- | ---: | ---: | ---: |
| `val-next-sched-final-1-old` | 4,096 | old | 32.752 | 3.022 | 84.78 |
| `val-next-sched-final-2-new` | 4,096 | new | 32.030 | 3.008 | 86.57 |
| `val-next-sched-final-3-new` | 4,096 | new | 31.826 | 2.979 | 87.15 |
| `val-next-sched-final-4-old` | 4,096 | old | 32.691 | 3.007 | 84.95 |
| `val-next-sched-245760-old1` | 245,760 | old | 42.755 | 3.106 | 68.09 |
| `val-next-sched-245760-new1` | 245,760 | new | 41.545 | 3.103 | 69.94 |
| `val-next-sched-245760-new2` | 245,760 | new | 40.571 | 3.084 | 71.55 |
| `val-next-sched-245760-old2` | 245,760 | old | 41.781 | 3.078 | 69.62 |
| `val-next-sched-1046000-old1` | 1,046,000 | old | 57.792 | 3.133 | 50.95 |
| `val-next-sched-1046000-new1` | 1,046,000 | new | 54.322 | 3.021 | 54.15 |
| `val-next-sched-1046000-new2` | 1,046,000 | new | 54.158 | 3.014 | 54.31 |
| `val-next-sched-1046000-old2` | 1,046,000 | old | 54.909 | 3.011 | 53.61 |

The means fell from 32.72 to 31.93 ms per round at 4,096 and from 42.27 to 41.06 at 245,760. Unrelated CPU jobs ran on the machine during most of these runs (one-minute load 1.5 to 64, in the CSV) and took memory bandwidth, so absolute times are longer than in the tables above. Compare within a length only.

At 1,046,000 those jobs ended between the first run, which finished at a load of 64, and the second, which finished at 2.5. The plain means of the four runs, 56.35 and 54.24 ms, therefore overstate the effect. The three runs after the load had ended give the figure for this length: 54.91 ms old against 54.32 and 54.16 new, 0.6 to 0.75 ms per round, with a single old run behind it.

`q5` was measured at 4,096 only, with four runs of eight first replies (seed 17) in the same order and with the same executable. All four are token-identical, 697 rounds of 4.22 rows and 2.927 committed tokens, without a thermal pause and at a one-minute load of 0.9 to 1.4:

| Run, `q5` | Arm | Verify ms | Draft ms | tok/s |
| --- | --- | ---: | ---: | ---: |
| `val-next-sched-q5-4096-old1` | old | 28.998 | 2.857 | 91.87 |
| `val-next-sched-q5-4096-new1` | new | 28.382 | 2.854 | 93.69 |
| `val-next-sched-q5-4096-new2` | new | 28.552 | 2.833 | 93.25 |
| `val-next-sched-q5-4096-old2` | old | 29.136 | 2.862 | 91.46 |

The mean fell from 29.07 to 28.47 ms per round, by 0.60 ms.

The values came from paired verifier probes with the same token digest in every arm ([duels](../measurements/occupancy-duels.csv), widths 2, 4, 5 and 7, two repetitions in reversed order). The deciding one:

| Blocks per SM, up / down | Up request | Mean ms, both repetitions | Change |
| --- | ---: | ---: | ---: |
| 12 / 12 | 4,096 | 35.299, 35.712 | |
| 3 / 4 | 4,096 | 34.974, 35.601 | -0.22 |
| 4 / 4 | 4,096 | 34.817, 35.413 | -0.39 |
| 3 / 4 | 8,192 | 34.779, 35.234 | -0.50 |
| **4 / 4** | **8,192** | 34.699, 34.155 | **-1.08** |
| 4 / 6 | 8,192 | 34.615, 34.568 | -0.91 |
| 4 / 4 | 12,288 | 34.874, 34.645 | -0.75 |
| 3 / 4 | 12,288 | 34.859, 34.686 | -0.73 |

One arm moved by up to 0.6 ms between repetitions, so the leading arms are not separated from each other.

A synthetic run of the same kernel on random tables of the real size (20 experts, not part of this repository) gave part of the reason. Taken alone, the up product is as efficient as the down product: both read about 208 GB/s under that day's load, after about 11 µs per launch for the launch and the spacer kernel. So nothing in the longer up matrix or its loop makes it slower per byte. The table gives raw µs per launch, the range of the medians of six processes:

| Blocks per SM | L2 request | Up | Down |
| ---: | ---: | ---: | ---: |
| 12 | 4,096 | 289–310 | 150–162 |
| 12 | 8,192 | 297–310 | 156–168 |
| 4 | 4,096 | 285–291 | 145–148 |
| 4 | 8,192 | 280–287 | 149–152 |

With its scales an 8,192-byte request is 9,216 bytes per warp. Twelve blocks per SM ask for 21 MB at once, most of the 24 MiB L2 that also holds the streams already running; four ask for 7 MB. The deeper request then pays for the long up streams and not for the down streams, which are half as long. L2 traffic was not measured, so eviction before use is the likely reason and not an established one. It does not explain why the cap also helped at 4,096 bytes, where twelve blocks ask for 10.6 MB. These differences add up to about 0.5 ms per round, less than the 0.79 ms measured in the engine, and why the up products looked less efficient than the down products in the earlier trace remains open.

These did not help. The first six are duel arms against the reference of their duel:

* The cap alone at two blocks for the up products: +0.30 and -0.38 ms in two duels. At one block: +4.24 ms.
* Three blocks with 2,048-byte requests: +0.07 ms, against -0.63 with 4,096.
* Three blocks with `GB10_EXPERT_SWAP=1`: -0.12 ms, against -0.63 without.
* A second L2 request inside the loop, two passes ahead of the products: -0.52 ms, against -0.63 without. Removed.
* The same request with two blocks: -0.20 ms two passes ahead and -0.47 one pass ahead, against -0.38 without. Removed.
* A 28 KiB request on the fused dense input projections: +0.18 ms. Removed.
* Interleaving the weight tiles of a block's four rows so that one pass reads 8 KiB in sequence, in the synthetic run: up medians of 294 and 295 µs against 297, down 153 and 151 against 152. That is within its noise.
* Tables of 24 layers instead of 6 in the synthetic run, to look for address-translation misses: no consistent difference.
* A host thread that spins while it waits (`GB10_SYNC=1`): +0.01 ms per round. Binding the worker to the fast cores: -0.22 ms, and to the slow cores +0.27, while the two unbound runs differed by 0.27. A second set did not resolve it, nor did [runs on a quiet machine](#binding-page-cache-and-bandwidth-logging), and the worker is not bound.

Little is left on the host side. `GB10_CLOCK=1` splits each round into host and device time. Over two runs of 317 rounds the median round of two rows spent 23.90 ms in the graph and that of five rows 35.51 ms, and in both about 0.09 ms passed outside it, nearly all in the sampling kernels. Submitting the graph took 16 to 19 µs and the gap before sampling 5 to 6 µs, which is why `GB10_PIPE` gained nothing.

The launcher itself cost time. Starting `nvidia-smi` for a sample takes about 60 ms, and an extra one every 0.2 s lengthened verification by 0.56 and 0.46 ms per round against the neighbouring run without. Scaled to the launcher's one sample per second that is about 0.13 ms. `scripts/gpu-run` now reads the same values from the driver's management library in about 1 ms, with no cost visible at the same rate, and keeps `nvidia-smi` as the fallback.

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

Each tile of 16 positions and one KV head is stored in three groups. The first holds 800 bytes: the top two K planes, the K scales and the third K plane. The second holds 1,056 bytes: the fourth K plane, the top two V planes, the third V plane and the V scales. The third holds 768 bytes: the fifth K plane and the fourth and fifth V planes. (The groups have since been [rearranged to match the tiers](#one-read-for-all-stripes).) A warp of 16 rows reads the first 544 bytes of every tile: 2-bit keys and their scales. It scores the tile and votes against each row's lower bound on its maximum, which comes from the hot partials and the sink, as in the screen above.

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

Timed per call with events on identical rows at 1,046,000, distant kernel plus merge (`GB10_FAR_BENCH=1 GB10_GRAPH=0`), one stripe of up to 16 rows took 2.1 to 2.5 ms. Two stripes took 2.94 to 3.03 ms with 192 parts in one run and 2.74 to 3.26 ms in another, on different rows. The screened kernel alone took 3.49 to 3.61 and 3.94 to 4.06 ms in an Nsight trace. Reading 861 bytes per tile at 231 GB/s takes 1.92 ms per visit, so one stripe runs at about 80% of the bus and two stripes at about 65%. ([Later measurements](#the-order-of-the-parts-and-smaller-blocks) with the bytes of the same calls put one stripe closer to it.) One stripe is software-pipelined (`far_pipe`, 244 registers, two CTAs per SM). The next tile is scored and its tier loads issued before the current tile is accumulated. Two stripes use `far_scan` (168 registers, three CTAs per SM) with `GB10_FAR_PARTS2=192`. The current default replaces both kernels with [one that reads each tile once for all stripes](#one-read-for-all-stripes).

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
* Sharing decode and screen work between the two stripe warps. As a bound, running only the first stripe on the same rows took 2,567 to 2,877 µs against 2,741 to 3,257 µs for both, a saving of 6 to 12% with all of the second warp's work removed. ([One read for all stripes](#one-read-for-all-stripes) later saved 12 to 14% at six to eight rows; it also replaces that first pass.) mma.sync on this GB10 ran at 62 T MAC/s with either FP16 or FP32 accumulation. The two-stripe calls are therefore not tensor-bound, and most of their time is the first stripe's own unpipelined pass: the same stripe through the pipelined kernel took 2,418 to 2,697 µs. [Per-call numbers](../measurements/far-calls.csv) and [per-arm and per-run numbers](../measurements/far.csv) are kept with the run names.

#### One read for all stripes

`GB10_FAR_SHARE=2` (the `overfitting` default since the build of 2026-12-23; [3 has smaller blocks](#the-order-of-the-parts-and-smaller-blocks)) replaces `far_scan` and `far_pipe` with one kernel, `far_share`, wherever the 2-bit screen is read. A round of six or more rows has two or three stripes of query rows, and with `far_scan` every stripe read every tile for itself in its own warp. In `far_share` all stripes of one KV head and part are the warps of one block, and a tile is read once. `GB10_FAR_SHARE=1` does this only for two and three stripes, and 0 keeps the two kernels described above.

Thread 0 issues every read as a `cp.async.bulk` copy from global to shared memory, completed by an mbarrier. Reads in flight therefore hold no registers. The 544 screen bytes are copied in runs of consecutive tiles, two runs ahead: runs of two tiles for one stripe and of four for two or three. The K and V block means travel with the run that starts a block. Every stripe scores a tile and votes. After a block barrier thread 0 copies the union of the tiers the stripes asked for, which arrives while the next tile is scored, and the tile is accumulated one tile later. A tile below tier 1 adds its mass straight from registers if no tier read is pending. Only otherwise do its scores wait in shared memory.

Each stripe keeps its own vote, its own bounds and its own order of operations, so another stripe's vote can bring in planes that it then ignores. The results are bitwise equal: two and three stripes follow the arithmetic of `far_scan`, one stripe that of `far_pipe`. On a random view the partials had 0 differing words at 5, 6, 8, 11 and 16 rows at both lengths, and `tests/far.py` passes.

The barrier in the tile loop is needed for more than the union. It protects the slots that are reused, and it keeps the stripes within one phase of the mbarriers, whose waits test only a parity bit. A variant without it deadlocked: a stripe that falls two phases behind waits for a parity that has already passed.

| Stripes | Rows | Earlier kernel: registers, blocks per SM | `far_share` registers | Shared memory per block | Threads per block | Blocks per SM |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 1 | 1 to 5 | `far_pipe`: 246, 2 of 128 threads | 149 | 10,992 B | 32 | 9 |
| 2 | 6 to 10 | `far_scan`: 168, 3 of 128 threads | 152 | 16,240 B | 64 | 6 |
| 3 | 11 to 16 | `far_scan`: 168, 3 of 128 threads | 152 | 19,312 B | 96 | 4 |

The blocks per SM are computed from the 102,400 bytes of shared memory per SM and, for three stripes, from the launch bound of 12 warps. `far_pipe` had 244 registers before the view was regrouped.

The bit planes are regrouped so that each tier is one contiguous copy. The first group is now exactly the screen (544 bytes: the top two K planes and the K scales). The second is tier 1 (1,056 bytes: the third and fourth K planes, the top two V planes and the V scales). The third is tier 2 (1,024 bytes: the fifth K plane and the third, fourth and fifth V planes). The size of the view and the bytes a stripe needs per tile are unchanged. The view is derived when an image is mounted or a checkpoint saved, so image files are unchanged. The regrouping alone made no measurable difference to the earlier kernels.

Distant kernel plus merge, µs per call on identical rows, two interleaved repetitions of each arm (`GB10_FAR_BENCH=1 GB10_GRAPH=0`, with `GB10_SIXTH=0 GB10_FLOOR=0.20` to get more wide rounds; four 96-token replies; `val-next-far-bench2-1046000` and `-245760`):

| Rows | 1,046,000: earlier | `far_share` | Change | 245,760: earlier | `far_share` | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1,892 / 1,862 | 1,759 / 1,791 | −5.4% | 592 / 552 | 530 / 540 | −6.4% |
| 2 | 2,150 / 2,155 | 2,043 / 2,054 | −4.8% | 638 / 616 | 606 / 612 | −2.8% |
| 3 | 2,261 / 2,251 | 2,159 / 2,182 | −3.8% | 664 / 642 | 631 / 628 | −3.6% |
| 4 | 2,366 / 2,358 | 2,269 / 2,281 | −3.7% | 731 / 703 | 693 / 693 | −3.4% |
| 5 | 2,448 / 2,423 | 2,346 / 2,362 | −3.4% | 772 / 754 | 748 / 742 | −2.4% |
| 6 | 2,987 / 2,963 | 2,554 / 2,568 | −13.9% | 972 / 966 | 862 / 859 | −11.2% |
| 7 | 3,155 / 3,151 | 2,720 / 2,726 | −13.6% | 929 / 934 | 831 / 844 | −10.1% |
| 8 | 3,210 / 3,138 | 2,789 / 2,781 | −12.2% | 1,033 / 1,007 | 909 / 914 | −10.6% |
| 16 | — | — | — | 1,605 / 1,579 | 1,476 / 1,477 | −7.3% |

The sixth row, which starts the second stripe, now adds 207 µs per call at 1,046,000 instead of 539. The largest saving is in rounds of six to eight rows. No 16-row call was sampled at 1,046,000.

Replies of 256 tokens with one binary and the setting at 0 and 2 (eight tasks, seed 17, `GB10_TRACE=1`, one run per arm). The IDs are identical in both arms of every pair, so rounds and committed tokens are too:

| Length and cutoffs | Rounds | Rows per round | Verify ms, 0 | Verify ms, 2 | tok/s, 0 | tok/s, 2 | IDs digest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 1,046,000, `GB10_SIXTH=0 GB10_FLOOR=0.20` | 665 | 5.65 | 58.24 | 56.75 | 50.03 | 51.28 | `a11ccddba3` |
| 1,046,000, default | 657 | 4.79 | 54.95 | 53.74 | 53.51 | 54.69 | `5c6beb5443` |
| 245,760, default | 653 | 4.89 | 40.28 | 39.92 | 72.12 | 72.70 | `84dc896546` |

These runs still used the separate draft kernels, and the replies with the default cutoffs were also token-identical to the published runs `fin2-1046000` and `fin2-245760`. At 4,096, where the far view does not act, 24 replies with the setting at 2 were identical to `fin2-4096` (`val-next-far-4096-on`).

Mean verification ms by rows in the same runs, setting 0 → 2, with the number of rounds in each arm:

| Rows | 1,046,000, wide cutoffs | Rounds | 1,046,000, default | Rounds | 245,760, default | Rounds |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 40.26 → 38.38 | 5 | 51.83 → 54.87 | 1 | 28.85 → 28.53 | 3 |
| 2 | 42.19 → 41.17 | 30 | 41.85 → 41.21 | 61 | 29.15 → 28.86 | 79 |
| 3 | 46.38 → 45.95 | 92 | 46.88 → 46.20 | 137 | 33.44 → 33.29 | 139 |
| 4 | 50.41 → 49.98 | 120 | 51.27 → 50.46 | 125 | 37.30 → 37.28 | 124 |
| 5 | 54.44 → 54.43 | 97 | 55.50 → 54.80 | 200 | 40.85 → 40.52 | 92 |
| 6 | 62.36 → 59.25 | 75 | 66.03 → 61.29 | 32 | 45.59 → 44.60 | 54 |
| 7 | 65.04 → 62.33 | 76 | 67.13 → 64.22 | 22 | 47.95 → 47.45 | 38 |
| 8 | 68.47 → 65.97 | 156 | 69.60 → 66.66 | 62 | 51.27 → 50.59 | 114 |
| 16 | 97.58 → 95.44 | 14 | 97.58 → 95.95 | 17 | 75.29 → 74.42 | 10 |

With the wide cutoffs, where six-row rounds are frequent, the step from five to six rows fell from 7.92 to 4.82 ms. The seventh and eighth rows cost 3.08 and 3.64 ms. Under the default cutoffs the step fell from 10.53 to 6.49 ms, on 32 six-row rounds that the higher cutoff had selected. That cutoff, `GB10_SIXTH`, was [fitted to the earlier price](#cutoffs-at-long-context) of the sixth row and has not been refitted. [Per-call numbers](../measurements/far-share-calls.csv) and [reply runs](../measurements/far-share-runs.csv) are kept with the run names.

What did not work, or did not help. Except where a run is named, these are median µs of the kernel alone on a random view at 1,046,000 positions, from a separate timing program. Some were taken while other jobs loaded the machine, so compare only within a pair:

* Deeper rings. At eight rows, screens two tiles ahead with one tile of lag (17,232 bytes per block) took 2,911, and four ahead with three of lag (31,904 bytes) 3,511, against 3,042 for `far_scan`. The larger blocks no longer fit often enough in the SM's shared memory.
* Keeping `far_scan` and giving each warp private deferred tier copies (28,992 bytes per block, and spills at 168 registers): 2,929 against 2,826 at six rows, 3,283 against 2,958 at eight and 4,494 against 3,593 at 16.
* Passing the scores of every tile through shared memory. This gained less than the final kernel: 2,661 against 2,826 at six rows and 2,878 against 2,958 at eight. With all bytes in L2 and no tier read it took 1,496 against 959 for `far_scan`. A later version of the kernel, before the final one, took 2,626, 2,814 and 2,832 µs per call at six, seven and eight rows on the real document, against 2,996, 3,187 and 3,204 (first repetition, `val-next-far-bench-1046000`).
* Three stripes at 1,046,000: 3,144 against 3,070 at 11 rows and 3,432 against 3,392 at 16, 1 to 2% slower. At 245,760 the same kernel was 4 to 5% faster. Whole 16-row rounds did not get slower in the reply runs above, but there were only 14 and 17 of them at 1,046,000.

Not run for this change alone: 24-reply runs at long context, which were made on [the build with all default changes](BENCHMARKS.md#the-build-of-2026-12-23). The sanitizers on these kernels and the tier census on the regrouped view came later ([below](#the-order-of-the-parts-and-smaller-blocks)). The tier shares and errors above are from the earlier layout.

#### The order of the parts and smaller blocks

Where does the time of a distant read go? A kernel trace of the build of 2026-12-23 (four replies of 128 tokens per length, `val-dec24-far-trace-1046000` and `-245760`) attributes each round's time to the kernel that finishes last. Milliseconds per round over the eight global visits:

| Length | Rows | Rounds | `far_share` | Merge | Scan of the recent rows |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,046,000 | 2 | 26 | 16.59 | 0.19 | 1.38 |
| 1,046,000 | 5 | 69 | 18.84 | 0.37 | 1.43 |
| 1,046,000 | 6 | 7 | 20.88 | 0.70 | 1.43 |
| 1,046,000 | 8 | 9 | 20.90 | 0.89 | 1.48 |
| 245,760 | 5 | 25 | 5.49 | 0.29 | 1.43 |
| 245,760 | 6 | 17 | 6.30 | 0.58 | 1.45 |
| 245,760 | 8 | 34 | 6.51 | 0.81 | 1.47 |

The gaps between kernels add up to about 0.06 ms, so nothing waits: the graph is one chain, and only a shorter kernel makes the round shorter. From five to six rows at 1,046,000 `far_share` grows by 2.0 ms and the merge by 0.33 ms. That row count has only seven rounds.

**How far is one stripe from the bus?** Less far than the 80% [given above](#a-rotated-bit-plane-view-of-distant-tiles). That figure divided a floor from the bytes pooled over all row counts by a time that included the merge, and calls with more rows read more tiers. With the bytes of the same calls, and without the merge, `far_share` runs at 89% of 231 GB/s for two to five rows. Little is left there.

Two changes use some of it. Both leave every result bitwise the same. The `overfitting` profile uses the order. It keeps `GB10_FAR_SHARE=2`, because the smaller blocks do not go together with [the prefetch grid](#the-grid-and-the-far-read-together). Everything in this section was measured without the grid:

* **Order** (`GB10_FAR_ORDER=1`). The parts of a read differ in bytes, because tiles near a row's maximum cost more. Blocks start in launch order, so a long part that starts late leaves the bus idle at the end of a call. Each part now notes the bytes it read, the merge ranks the notes, and the next round starts its parts in that order, longest first. The order decides when a part is read and not what is added to what.
* **Smaller blocks** (`GB10_FAR_SHARE=3`). One stripe has its own kernel, `far_solo`. A warp alone needs no union of the votes and no block barrier, and holds the scores of a waiting tile in registers. Twelve of its blocks fit on an SM instead of nine. For two and three stripes `far_share` parks 2 KiB less per block of two stripes. In a trace of start and end times five of the earlier two-stripe blocks ran at once on an SM, not the six computed in the table above.

Distant kernel plus merge, µs per call on identical rows at 1,046,000 (`val-dec24-far-bench3-1046000`, the harness of the previous section). The earlier setting has two interleaved repetitions, the new one a single one. The floor is the bytes of the average stripe at 231 GB/s. For two and three stripes it is lower than what a block has to read, which is the union:

| Rows | `GB10_FAR_SHARE=2` | `GB10_FAR_SHARE=3 GB10_FAR_ORDER=1` | Byte floor |
| ---: | ---: | ---: | ---: |
| 2 | 2,051 / 2,054 | 1,980 | 1,808 |
| 3 | 2,151 / 2,165 | 2,058 | 1,879 |
| 4 | 2,347 / 2,342 | 2,263 | 2,040 |
| 5 | 2,315 / 2,328 | 2,224 | 2,008 |
| 6 | 2,646 / 2,622 | 2,590 | 1,817 |
| 7 | 2,692 / 2,708 | 2,640 | 1,917 |
| 8 | 2,731 / 2,745 | 2,703 | 1,972 |
| 16 | 3,746 / 3,714 | 3,681 | 2,031 |

One stripe gains 3 to 5% and reaches 92 to 93% of the bus without its merge. Two stripes gain 1 to 2%. **The sixth row is not cheaper**: it still costs about 370 µs more per call than the fifth, because five rows gained more than six. (The 207 µs of the previous section came from other rows.) At six rows about 680 µs lie between the kernel and the floor of the average stripe. A split of the two-stripe block into warps that fetch and warps that compute is the open idea for it. It was not built. `GB10_SIXTH` and `GB10_FLOOR` were not refitted, since the row prices barely moved.

Eight first replies per run at 1,046,000 (seed 17, 256 IDs, 663 rounds of 4.80 rows). All runs are token-identical (`18cd042bd3`), without a thermal pause, at a one-minute load of 1.2 to 2.1. Three successive executables were used; `GB10_FAR_SHARE=2 GB10_FAR_ORDER=0` is the previous behaviour in each:

| Setting | Verify ms per round, by executable: first; second; final |
| --- | --- |
| previous | 51.795, 51.907, 51.993; 51.936; 51.677 |
| share 3 without the order | 51.716; —; — |
| share 2 with the order | —; 51.527, 51.706; — |
| share 3 with the order, two-stripe block not yet smaller | 51.414, 51.407, 51.398; 51.349; — |
| share 3 with the order | —; —; 51.146, 51.287 |

With the final executable, in the order new, old, new, share 3 with the order took 51.146 and 51.287 ms against 51.677: **0.46 ms less per round, 0.9%**, and 57.45 instead of 56.94 tok/s. The previous setting ran once there. The present default, share 2 with the order, gave 51.527 and 51.706 against 51.936 on the second executable. With the two earlier executables, before the two-stripe block became smaller, four pairs of runs with the same executable differ by 0.38, 0.50, 0.60 and 0.59 ms. At 245,760 there is no measurable change: 40.025 ms against 39.970 and 40.026, eight replies each, all `2937d51434`. At 4,096 no distant tile exists; 24 replies were token-identical to the previous build's (`c06ed19746`) at 28.599 ms.

Checks. Every partial and output is bitwise equal for `GB10_FAR_SHARE` 0 to 3, and for 2 and 3 with the order, at 1, 5, 6, 8, 11 and 16 rows on a random view at position 20,011. A verifier probe after 40,000 tokens (widths 2 to 16) gave the same token digest with 0, with 2 and with 3 and the order. On the kernel test of the distant read, memcheck and synccheck found 0 errors and racecheck 0 hazards. Initcheck found 0 errors at one row; at six rows it was cut off after 100 s without a result.

The tier census that was missing for the regrouped view has been taken at 1,046,000 with the build of 2026-12-23 (`val-dec24-far-census-1046000`, one thermal pause): 29.2% of the tiles read at tier 1 and 4.2% at tier 2, an error of 2.54%, 0.378 times that of the screened packed view, with a worst visit of 0.48. This passes the limits above. The replies differ from those of the earlier census and the error of the packed view moved with them (6.71% against 6.12%), so the shares say nothing for or against the layout.

What did not help:

* Starting the distant kernel early, while its predecessors still run: 51.67, 51.71 and 51.73 ms per round against 51.41 with the order alone. Removed.
* More read-ahead, longer runs of tiles or fewer resident blocks for one stripe, on a random view: mostly slower. Two runs of two tiles with twelve blocks per SM stay.
* Three stripes: the 16-row calls above show no loss against `far_scan` (4,029 and 3,894 µs), but the smaller block without the order gave 3,767 and 3,904, so its use there is not proven.

[Calls](../measurements/far-order-calls.csv), [runs](../measurements/far-order-runs.csv) and [the trace](../measurements/far-trace.csv).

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

### Prompt chunks through shared memory

A kernel trace of the build of 2026-12-23 shows where a chunk of 4,096 rows spends its time (`val-dec24-prefill-trace-0`, `-245760` and `-983040`). Milliseconds per chunk; the first column is a chunk near the start of an empty session, where some distant pages already exist. The last column is an estimate from byte and MAC counts:

| Kernels | ~0 | 245,760 | 983,040 | What limits them |
| --- | ---: | ---: | ---: | --- |
| distant pages, 8 calls | 43.7 | 1,004.0 | 3,778.3 | latency and occupancy: 43 to 45% of the FP8 tensor peak, little bus traffic |
| expert products | 265.1 | 263.0 | 267.7 | mostly the bus, at about 77% of 231 GB/s |
| dense products in cuBLAS | 163.4 | 162.3 | 162.7 | tensor cores: the floor is about 106 ms |
| controller blends | 128.9 | 127.3 | 128.5 | the bus for one kernel, about 60% of it for the other |
| local window and recent end | 106.6 | 108.0 | 106.8 | occupancy: about 45% of the FP16 tensor rate |
| expert encoding, sums, routing | 99.1 | 98.6 | 99.2 | the bus for the sums, about 55% of it for the encoding |
| other small kernels, staging | 112.0 | 117.1 | 113.7 | not analysed |
| Whole chunk | 922 | 1,882 | 4,659 | |

Three changes address the first, second and fifth rows. Every product, sum and order stays the same:

* **A ring for the distant pages** (`GB10_FILL_RING=1`). In the earlier kernel every warp loaded every page of K and V for itself and waited for memory twice per page. In `staged_pages` one thread copies each page once per block into a ring in shared memory, five pages ahead, and all eight warps of the block read it there.
* **The same ring for the window** (`GB10_FILL_WINDOW=1`). `staged_window` does this for the canonical tiles that need the causal mask or the relative terms: the window of a local visit and the recent end of a global one.
* **The expert up product in pieces** (`GB10_PROMPT_PIECES=32`). The up product of 4,096 rows writes 151 MB, which the encoder of the down product then reads back from DRAM. In 32 pieces each output is encoded while it is still in L2. This takes 43 MB more device memory.

**Defaults.** The `overfitting` profile sets `GB10_FILL_WINDOW=1` and `GB10_PROMPT_PIECES=32`. `GB10_FILL_RING` is off in every profile and remains a setting: it gives most of the gain at long context, but it draws more power and takes away most of the margin to the temperature at which the launcher stops a job. The other profiles set none of the three; `q5` was not run with them.

#### What the default gives

Reads through the probe, one process per row, in run order within each job. The first two jobs read 98,304 tokens from an empty session, the third 49,152 tokens after 196,608, and the fourth repeats the first read at the launcher's default of one sample per second instead of one every 0.45 s. P95 is the 95th percentile of the GPU power while it was busy:

| Job | Setting | Read | Pauses | P95 W | Start °C | Peak °C | J | Fastest chunk |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | settings off | 26.29 s | 0 | 76.1 | 58 | 78 | 1,904 | 896 ms |
| 1 | distant ring | 26.16 s | 5 | 81.5 | 63 | 83 | 1,881 | 899 ms |
| 1 | distant ring, window ring | 26.74 s | 9 | 84.4 | 74 | 85 | 1,926 | 859 ms |
| 1 | settings off | 30.27 s | 8 | 76.7 | 65 | 81 | 2,020 | 899 ms |
| 1 | all three | 26.81 s | 8 | 83.0 | 66 | 86 | 1,844 | 833 ms |
| 1 | pieces | 30.23 s | 10 | 75.8 | 66 | 83 | 1,938 | 872 ms |
| 1 | settings off | 31.56 s | 11 | 76.2 | 66 | 82 | 2,048 | 903 ms |
| 1 | window ring, pieces (default) | 31.81 s | 12 | 77.0 | 66 | 83 | 1,955 | 831 ms |
| 2 | settings off | 26.28 s | 0 | 76.1 | 55 | 78 | 1,909 | 895 ms |
| 2 | window ring, pieces (default) | 27.22 s | 6 | 76.6 | 71 | 82 | 1,871 | 834 ms |
| 2 | settings off | 30.80 s | 8 | 76.5 | 68 | 82 | 2,014 | 898 ms |
| 2 | pieces | 32.27 s | 12 | 75.7 | 66 | 81 | 2,012 | 875 ms |
| 3 | settings off | 29.46 s | 16 | 82.5 | 66 | 84 | 1,818 | 2,033 ms |
| 3 | window ring, pieces (default) | 29.25 s | 16 | 82.6 | 66 | 82 | 1,792 | 2,011 ms |
| 3 | pieces | 29.04 s | 13 | 82.0 | 64 | 82 | 1,805 | 1,989 ms |
| 3 | settings off | 29.37 s | 14 | 83.1 | 64 | 82 | 1,829 | 1,968 ms |
| 4 | settings off | 29.17 s | 3 | 77.1 | 64 | 81 | 1,955 | 899 ms |
| 4 | window ring, pieces (default) | 31.32 s | 8 | 77.3 | 77 | 82 | 1,921 | 842 ms |

* **Speed.** From an empty session the fastest chunk, which is an early one without a pause, takes 831 to 842 ms instead of 895 to 903, about 7% less. No shorter read was shown once pauses set in. Against the later runs of the old kernels in the same job the default took 31.81 s against 30.27 and 31.56, and 27.22 against 30.80, so the two jobs disagree. In the fourth job it was slower, but started at 77 °C instead of 64. After 196,608 tokens the read took 29.25 s against 29.46 and 29.37, and its fastest chunk was not faster than that of both old runs; with 13 to 16 pauses per read no gain can be seen.
* **Energy.** Against those later runs the default used 4% and 7% less in the first two jobs, about 5% together, and 2% less in the fourth. After 196,608 tokens it used 1.4% and 2.0% less than the two old runs. The first run of each of the first two jobs started cool, at 58 and 55 °C, and was not paused. Those two used 1,904 and 1,909 J, within 3% of the default's runs, and are not the reference.
* **Heat.** The default peaked at 82 to 83 °C and the old kernels at 78 to 84. In the first job the default had two samples at 83 °C where the old kernels had none; after 196,608 tokens it was the old kernels that peaked higher.

The pieces alone reached 872 to 875 ms. The window ring alone was not run in this comparison. The final-position logits of all rows of equal length have the same digest.

With exactly the default (no `GB10_FILL_RING`, `GB10_FILL_WINDOW=1`, `GB10_PROMPT_PIECES=32`) a one-pass read of 245,760 tokens writes the image of the 2026-12-20 build byte for byte (`val-dec24-fill-245760`, SHA-256 `1b3d68e8952e8601d1d692892eda0d88e40424fcfc94d089429501715a454e84`), and a read with four flushes on the way writes the five benchmark images (`val-dec24-ckfill-245760`). The 24 replies at 4,096 are those of the 2026-12-23 build with the stopping rule off (`val-dec24-exact-4096-3` and `-4`, `c06ed19746`). The identity checks of images and replies below had all three settings on.

#### What the distant-page ring would add, and why it is off

The measurements from here on compare the previous build with **all three settings on**. They do not describe the default.


Chunk times from one session under the device lock, after the image of the given length. The first chunk after the mount is not counted. The final logits of all arms at a length have the same digest:

| Image | Previous build | New build, three settings off | New build, all three on |
| ---: | ---: | ---: | ---: |
| 4,096, mean of four chunks, two repetitions | 946.9, 948.4 ms | 945.3, 947.2 ms | 857.2, 853.7 ms |
| 245,760, one chunk | 1,884.7 ms | not run | 1,415.8 ms |

That is 10% less time per chunk at the short length and 25% less at 245,760, with the distant-page ring, the latter from a single chunk per arm. In development runs at the short length the window ring took a chunk from 949 to 911 ms, and the pieces took it from 887 to 863 ms on top of both rings. The distant part at 245,760 fell from about 1,004 to about 600 ms, about 71% of the tensor peak; this is inferred from the chunk times and was not traced.

Whole reads with the previous build and with all three settings on, in the order off, on, on, off at each length, with other jobs in between. The launcher sampled the device every 0.45 s. Times include thermal pauses:

| Read | Build | Time | tok/s | Pauses | Median W | Peak °C | Tokens per joule |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 → 245,760 | previous | 104.99 s | 2,340.8 | 44 | 71.7 | 84 | 36.43 |
| 0 → 245,760 | all three on | 90.92 s | 2,703.1 | 47 | 67.8 | 87 | 41.71 |
| 0 → 245,760 | all three on | 87.48 s | 2,809.4 | 40 | 74.1 | 87 | 41.50 |
| 0 → 245,760 | previous | 110.63 s | 2,221.5 | 52 | 65.7 | 84 | 35.81 |
| 983,040 → 1,046,000 | previous | 99.63 s | 632.0 | 53 | 72.7 | 85 | 9.12 |
| 983,040 → 1,046,000 | all three on | 74.27 s | 847.8 | 41 | 68.9 | 84 | 12.01 |
| 983,040 → 1,046,000 | all three on | 73.05 s | 861.9 | 40 | 74.6 | 86 | 11.87 |
| 983,040 → 1,046,000 | previous | 96.37 s | 653.3 | 49 | 71.1 | 84 | 9.29 |

The means fell from 107.8 to 89.2 s (−17%) and from 98.0 to 73.7 s (−25%). Tokens per joule rose by 15% and 30%. This is what `GB10_FILL_RING=1` would buy together with the two defaults. The machine was much warmer than on the day before, when the build of 2026-12-23 read the same 245,760 tokens in 86.469 s with 8 pauses, so only the paired rows can be compared. Under a sustained read the heat sets the pace before the kernels do.

**What it costs is heat.** In the reads from an empty session the GPU peaked at 87 °C against 84 °C with the previous build. The launcher pauses a job at 80 °C and stops it at 88 °C. No read was stopped, but the margin was one degree. The sampled temperature follows the power within one sample, and the median peak after crossing 80 °C was 86 °C against 82. One read sampled every 0.2 s took 80.79 s with 31 pauses and peaked at 86 °C; the previous build was not run at that interval. A full read at the launcher's default of one sample per second was not run.

The distant-page ring is where the heat comes from. In the first job of the table above every row with it had a P95 of 81 to 84 W, against 76 to 77 W for all other rows, and peaked at 83 to 86 °C against 81 to 82 for the warm runs of the old kernels. The power separates the settings better than the peak does, since the pieces alone and the default also touched 83 °C in that job. After 196,608 tokens the old kernels draw 82 to 83 W themselves; the ring was not run in that job. With one block per SM instead of two it still peaked at 85 and 86 °C in the second job, so that variant was removed. A default should not use up the margin to 88 °C, so the ring stays off. Pacing the chunks to bring its power down is the open idea; it was not tried.

**Exactness**, with all three settings on except where the previous build is named. The attention test compares the ring kernels with the earlier ones bitwise. All five one-pass images of 245,760 tokens (two of the previous build, three of the new) have the same SHA-256, which is also that of the image written by the build of 2026-12-20. A read that flushed at 4,096, 32,768, 131,072, 196,608 and 245,760 reproduced the five benchmark images byte for byte, and one of the reads from 983,040 reproduced the benchmark image of 1,046,000. Replies do not use these paths: 24 at 4,096 were token-identical (`c06ed19746`, `val-dec24-prefill-4096-old` and `-new`).

What did not help, in development runs without repetitions:

* Other ring shapes for the distant pages at 245,760, as warps × pages, best chunk: 16 × 4 took 1,483 ms, 8 × 6 1,485, 8 × 4 1,500 and 4 × 3 1,535. The setting uses 8 × 6, which drew less power and was not paused. Every shape but 8 × 6 was paused in at least one of its two chunks, 16 × 8 and 16 × 12 in both (2,370 and 2,281 ms).
* Larger rings for the window at 4,096: 912 to 923 ms against 911 with four warps and four tiles.
* Sharing the expert weights between warps through L1: 948 to 998 against 950 ms.
* The down product and the sum of the experts in batches of columns: 976 to 1,116 against 950 ms. Removed.
* Other numbers of pieces. With both rings 24 took 872 ms and 64 took 904, against 863 with 32. Without the rings 8, 16 and 32 took 958, 939 and 934, against 950 with none.
* Paired loads in the preparation of K and V: 951 against 949 ms. Removed.
* Chunks after 983,040 tokens under one sample per second: 4,944 and 6,226 ms with the previous kernels, 4,990 and 5,008 with the 8 × 6 ring. Thermal pauses decided these times, and no gain was visible.

[Chunks](../measurements/prefill-chunks.csv), [whole reads](../measurements/prefill-reads.csv), [the comparison by setting](../measurements/prefill-thermal.csv) and [the profile](../measurements/prefill-profile.csv).

## Measured and not built

Five ideas were measured before writing a kernel for them. Four stop at the measurement. The fifth, a smaller hot window, is a setting that saves time per round but showed no gain in tokens per second. A last subsection lists changes around the worker that turned out not to be needed. The tools that produced the numbers are in `tools/`; the [tables](../measurements/README.md#ideas-measured-before-building) hold the rows.

### Entropy of the NVFP4 expert codes

NVFP4 experts are about 65% of the bytes of a round at 4,096 tokens, about 3.9 GB, and their E2M1 codes are stored at four bits. A lossless recoding would shorten the read without changing the target. `tools/code_bits.py` counted the codes of 8 of the 128 experts, both matrices, in each of layers 0 to 19. The bar was 8% of the bytes on a layout a kernel could decode.

| Bits per weight | Mean of 20 layers |
| --- | ---: |
| Entropy of the 16 codes | 3.968 |
| Entropy of the 8 magnitudes | 2.968 |
| Entropy of the sign | 1.000 |
| Entropy given the block's scale | 3.958 |
| Entropy given the position in the 16-weight block | 3.968 |
| Entropy given the left neighbour | 3.967 |
| Huffman code | 3.993 |

No layer is below 3.968 or above 3.971. The scale of a block already absorbs its magnitude, so the eight levels are used almost equally often (between 6.9 and 15.1% each) and the sign is a fair coin.

The layouts below follow the [BF16 planes](../runtime/cuda/planes.cuh) for tiles of 1,024 weights. Sizes include an offset per tile and escape lists padded to a word. The last column gives every tile the same slot and rereads the original when a tile overflows it.

| Three-bit layout | Escaped | Bits per weight | With equal slots |
| --- | ---: | ---: | ---: |
| Seven symbols and an escape marker, 4-bit values | 49.4% | 5.020 | 5.200 |
| The same, the seven symbols chosen per tile | 47.6% | 4.979 | 5.101 |
| Eight symbols, escapes as position and value | 42.6% | 8.589 | 9.044 |
| Sign, three magnitudes and a marker, 3-bit values | 56.1% | 4.730 | 4.865 |

All are larger than the four bits they replace. An ideal coder for the codes alone would save 0.7% of the codes and scales together, about 0.1 ms per round. The checkpoint also uses both signed zeros. Merging them and coding the scales ideally as well (4.24 bits of entropy, stored in six) would reach 4.8%. That last figure is an estimate worked out from the entropies, not an output of the tool, and no real decoder reaches it. The study stops there. [Per-layer values](../measurements/code-bits.csv).

### A smaller hot window

`GB10_HOT=16384` recent positions are read from canonical FP8 in every round, 4,096 bytes per tile and KV head. A smaller window hands more of them to the [far view](#a-rotated-bit-plane-view-of-distant-tiles). One census run per length, with `GB10_HOT=4096`, evaluated three windows on the same query rows (four 96-token replies: chat, code, extraction and quotation, seed 17). Errors are pooled relative L2 against the all-FP8 scan, the worst visit is a ratio to the screened packed path.

| Length | Window | Error | Worst visit | Bytes per distant tile |
| ---: | ---: | ---: | ---: | ---: |
| 1,046,000 | 16,384 | 2.554% | 0.510 | 868 |
| 1,046,000 | 8,192 | 2.570% | 0.514 | 872 |
| 1,046,000 | 4,096 | 2.574% | 0.516 | 874 |
| 245,760 | 16,384 | 2.295% | 0.430 | 1,100 |
| 245,760 | 8,192 | 2.303% | 0.431 | 1,095 |
| 245,760 | 4,096 | 2.308% | 0.431 | 1,095 |

The 16,384 rows differ from the published 2.45% and 2.40% because the replies differ: this run produced them under the smaller window. A control census with `GB10_HOT=16384` reproduced the published figures, 2.45% with a worst visit of 0.51 and 2.40% with 0.43.

By bytes a window of 4,096 should save 0.59 ms per round and stripe of query rows at 1,046,000 and 0.66 ms at 245,760. Rounds of six or more rows read two stripes. For the timing we ran eight first replies per run (seed 17, 256 tokens, `GB10_TRACE=1`), alternating the windows on a quiet machine. The replies diverge between windows, so rounds have to be compared at equal row counts. From each round we subtract the median verification time of the 16,384 runs at the same length and row count and average the rest. That median also covers earlier runs under heavy CPU load, so the 16,384 runs below are not at zero. Only differences between rows count.

| Length | Window | Verify ms per round | Rows per round | Excess at the same row count | tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,046,000 | 16,384 | 55.06, 55.00, 54.95 | 4.79 | −0.55, −0.61, −0.66 | 53.42, 53.48, 53.51 |
| 1,046,000 | 8,192 | 53.79, 54.95 | 4.71 | −1.61, −0.45 | 54.48, 53.35 |
| 1,046,000 | 4,096 | 54.73, 54.61 | 4.88 | −1.45, −1.57 | 54.23, 54.38 |
| 245,760 | 16,384 | 40.30, 40.41 | 4.89 | −0.50, −0.39 | 72.11, 71.89 |
| 245,760 | 8,192 | 39.77, 39.85 | 4.97 | −1.39, −1.31 | 66.89, 66.77 |
| 245,760 | 4,096 | 39.83, 40.03 | 5.08 | −1.66, −1.45 | 70.14, 69.89 |

A window of 4,096 saved 0.9 ms per round at 1,046,000 and 1.1 ms at 245,760. A window of 8,192 saved 0.9 ms at 245,760. At 1,046,000 its two runs are 1.2 ms apart and their mean, 0.4 ms, is not reliable. **The tok/s column is not a speed result.** Eight sampled replies that diverge do not settle the tokens committed per round, and at 245,760 the smaller windows show lower rates only because their replies happened to commit fewer (2.861 and 3.004 against 3.124).

Distant tiles start at the window plus 2,048 positions: 18,432 today, 10,240 with 8,192 and 6,144 with 4,096. Sessions below that point take the kernels without distant tiles, so the range in which replies match the engine without the far view bit for bit shrinks to the same point.

A larger comparison on 2026-12-24 settled the default: it stays at 16,384. It used the build of 2026-12-23 with `GB10_HOT` at 16,384 and 4,096, 48 different first replies per arm (two runs of 24, seeds 17, 29 and 43, then 59, 71 and 83) in the order 16,384, 4,096, 4,096, 16,384, on the benchmark images, with `GB10_TRACE=1` in both arms and no thermal pause. The brackets are 95% intervals from a bootstrap:

| 4,096 against 16,384 | 245,760 | 1,046,000 |
| --- | ---: | ---: |
| Verify ms per round at equal rows | −0.69 [−0.80, −0.60] | −0.73 [−0.90, −0.58] |
| Worth in tok/s with the same tokens per round (computed) | about +1.7% | about +1.3% |
| tok/s, measured | −1.9% [−5.2, +1.5] | −0.7% [−4.1, +2.8] |
| Committed per round | −5.1% [−9.0, −1.2] | −2.4% [−6.5, +1.9] |
| Draft and verify ms per round, rows not matched | −1.35 [−1.92, −0.83] | −0.92 [−1.54, −0.28] |
| [Lookup questions](QUALITY.md#missing-numbers-in-long-logs) right, of 400 | 286 → 286 | 215 → 214 |
| Lookup verdicts changed | 0 | 1 |
| Lookup replies token-identical | 364 | 349 |

The lookup answers did not get worse, but the time saved did not turn into speed: the replies with the smaller window committed fewer tokens per round in both samples. At 245,760 that interval excludes zero. Whether it is a cost of the window or the chance of 48 sampled replies is open; about 200 replies per arm would be needed to tell, for a gain of at most 1.7%. The lookup runs with 16,384 are those of [the build of 2026-12-23](BENCHMARKS.md#the-build-of-2026-12-23); the run with 4,096 at 1,046,000 had 56 launcher pauses. A window of 8,192 was not measured again. [Runs and lookups](../measurements/hot-window-pairs.csv).

The same census at a window of 4,096 also measured a wider first tier: margins of 10 and 5 nats gave 2.362% at 1,046,000 for 929 bytes per tile and 2.270% at 245,760 for 1,164. The extra bytes would take back about what the window saves. That variant was not timed and is not a recommendation. [Census arms and every timing run](../measurements/hot-window.csv), the loaded ones included.

### Per-visit tier margins

All eight global visits use margins of 9.5 and 5 nats although their errors differ. Errors add over visits, and a census evaluates every arm on the same rows. One census per length with many global arms (`GB10_CENSUS_ARMS`) therefore scores every table that gives each visit its own arm, and no per-visit setting was needed to test the idea. `tools/margins.py` searched 37 arms, with first margins from 8 to 11 nats, second margins from 4 to 6 and three choices of tier-1 planes. A table had to be no worse than the default in pooled error and in the worst visit at both lengths, and save 5% of the far view's bytes.

| Visit | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First margin | 9.5 | 9.5 | 10 | 9 | 9.5 | 9 | 9.5 | 10 |
| Second margin | 5.5 | 5 | 5 | 4 | 4.5 | 5 | 5.5 | 6 |
| Flags | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 2 |

| Length | Error, default and table | Worst visit | Bytes per tile | Change |
| ---: | ---: | ---: | ---: | ---: |
| 1,046,000 | 2.446%, 2.444% | 0.513, 0.497 | 865, 858 | −0.75% |
| 245,760 | 2.399%, 2.397% | 0.431, 0.431 | 1,118, 1,110 | −0.73% |

That is about 0.1 ms per round at 1,046,000. The table was chosen and scored on the same census, so even this is optimistic. The search is a heuristic, but a bound settles the question: with only the pooled error held, one length at a time, no assignment of these arms saves more than 1.90% at 1,046,000 or 3.18% at 245,760 (Lagrangian bound, computed from the same census). The visits do differ, but bytes moved from one to another buy almost nothing. [Every arm per visit](../measurements/margins.csv).

### Sibling candidates (draft trees)

DFlash2 returns 16 candidates per position and the chain verifies one. A sibling is a second candidate at some position, drawn without replacement and tried against the residual when the chain's own candidate is rejected. An accepted sibling adds one token, the bonus from its own row. It costs one verification row and, in the engine, a tree mask in local attention, convolution history indexed by parent and residual sampling over several candidates. The bar was a predicted 3% at 4,096.

`tools/siblings.py` replays logs of fixed width-seven chains (`GB10_OVERLAP=1`, see [diagnosing acceptance](DRAFT.md#diagnosing-acceptance)) and cuts each chain where the current policy would stop. Since the log holds the target's probability of every candidate, gains are expectations and carry no acceptance noise. At 4,096 the replay gives 2.968 committed tokens and 4.38 rows per round over 3,571 rounds, against 3.037 and 4.46 in the [live run](BENCHMARKS.md#the-build-of-2026-12-20). The log at 1,046,000 has 683 rounds. Rows are priced from [rounds.csv](../measurements/rounds.csv) and [cutoff-rows.csv](../measurements/cutoff-rows.csv).

| Position at 4,096 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chain candidate accepted | 0.750 | 0.727 | 0.720 | 0.698 | 0.688 | 0.678 | 0.725 |
| Sibling accepted after a rejection | 0.239 | 0.190 | 0.173 | 0.160 | 0.151 | 0.124 | 0.159 |
| Tokens gained per sibling | 0.083 | 0.067 | 0.053 | 0.050 | 0.038 | 0.029 | 0.035 |

At the replay's 0.085 tokens per millisecond, a row of 3 to 4 ms must bring 0.25 to 0.34 tokens to pay for itself. The average sibling brings a third of that at the first position and less at the others. What remains is picking the few rounds where it brings more. The oracle below knows the true expected gain, which only the finished verification reveals. The other rules see the proposal alone: a threshold on the sibling's estimated path probability, or a linear fit of the gain to the proposal's statistics.

| Replay, at most one sibling per round | Oracle | Rounds with a sibling | Best rule from the proposal | Same rule, held out |
| --- | ---: | ---: | ---: | ---: |
| 4,096, measured row prices | +2.32% | 26.2% | +0.01% | 0.00% |
| 4,096, a sibling row at 2.4 ms | +2.82% | 32.1% | +0.10% | +0.06% |
| 1,046,000, measured row prices | +2.67% | 28.0% | +0.16% | +0.11% |

Allowing two or four siblings adds at most 0.04 points. More generous oracles do pass 3%. Refitting the chain's cutoff on the same log gives +3.02% at 4,096 and +3.59% at 1,046,000, of which the cutoff alone gives 0.85% and 0.90%. Taking the better of two ways to propose the sibling in hindsight gives +3.22% and +3.63%, and both together +3.90% and +4.51%. With the 2.4 ms row as well, 4,096 reaches +4.53%. None of these is a policy, and the rules that could run stayed below 0.2% throughout. Chains only, therefore. The logs have no copied or extended rounds, which would dilute any gain further. [Replay rows](../measurements/siblings.csv).

### Skipping whole blocks by a score bound

The 2-bit screen reads 544 bytes of every distant tile, 63% of the far view's bytes at 1,046,000. A bound on the best score in a block of 1,024 positions could skip 64 screens at once. The census now counts the (warp, block) pairs in which no tile reaches tier 1, which is the most any such test could skip.

| Length | Pairs | Without a tier-1 tile |
| ---: | ---: | ---: |
| 1,046,000 | 9,959,680 | 9.55% |
| 245,760 | 2,212,160 | 2.70% |

At 1,046,000 a perfect test would save about 0.9 ms per round. It would still have to account for the mass of the skipped positions. Three bounds were then tested on 9.7 million pairs at that length (the census with a window of 4,096, where 9.07% of pairs are cold): the query on the block's mean key plus the query's norm times the block's radius, the same summed over eight groups of 16 channels, and the same per channel, taking the smallest of the three.

**Not one pair was certified.** A second, shorter census measured the gap. Averaged over pairs, the best real score of a block lies 3.5 nats above the tier-1 threshold, between 2.1 and 4.5 by visit. The best bound lies 47 nats above it, between 45 and 49. The keys of a block spread too widely around their mean for a norm bound to say anything within a margin of 9.5 nats. [Counts per visit](../measurements/block-bound.csv).

### Binding, page cache and bandwidth logging

Four changes around the worker were considered on 2026-12-24 and are not needed. (A fifth, [images that bypass the page cache](SESSION.md#images-past-the-page-cache), is built.)

* **Binding the processes to cores.** Launcher, client and worker bound to the ten fast cores against unbound, in the order unbound, bound, bound, unbound, twice, 24 replies at 4,096 per run, all token-identical (`c06ed19746`). Verification took 28.637, 28.641, 28.634 and 28.630 ms per round bound and 28.631, 28.673, 28.632 and 28.993 unbound. The last unbound run ended at a one-minute load of 1.76 and a five-minute load of 2.82; the other three average 28.645. The draft took 2.219 and 2.218 ms. There is no gain on a quiet machine. Under real load from other programs it was not measured. [Runs](../measurements/core-binding.csv).
* **Emptying the page cache before decoding.** A buffered restore leaves up to 16 GiB of the image in the cache. Verification took 51.61 and 51.48 ms per round with it there and 51.44 and 51.55 after evicting it, on identical replies at 1,046,000. Cached pages cost nothing while nobody reads them. [Rows of kind `reply`](../measurements/image-io.csv).
* **Deferring image and checkpoint writes until a reply ends.** That is already so: one thread runs the commands in sequence. A document's checkpoints are written between its groups and synced before the worker answers `OK`.
* **Logging the bandwidth in use.** `GB10_MONITOR` logs time, free memory, temperature, clock, power and utilisation. We found no usable counter of the bytes moved. [`tools/ledger.py`](../tools/ledger.py) gives the average instead: 5.85 GB in 29.28 ms is 200 GB/s at 4,096, and 195 GB/s at 1,046,000.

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
