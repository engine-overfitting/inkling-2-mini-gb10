# How to read the quality checks

The speed setting changes the target. The relevant questions for a patch are whether the output probabilities moved, whether the draft still represents its stated proposal law, and whether the user gets the right visible reply. These require different tests. Treat a faster trace with no measurements on the other two questions as provisional.

## Check the input first

The text client assembles token IDs directly. As a separate control, `tests/template.py` renders the pinned model's `chat_template.jinja` in a Jinja sandbox and tokenizes the result. It compares **every ID** on text, Unicode, multiple messages, tool declarations, nested arguments and long repeated prefixes. The template's training span tags keep their contents. Literal control markers in a user's text are intentionally encoded as text in the client and tested separately.

With the [model files in place](../README.md#run-it), including the template, this optional host check needs no GPU. The serving path has no Jinja dependency.

```bash
source scripts/env.sh
uv run --no-project --with Jinja2==3.1.6 --with tokenizers==0.23.3 python tests/template.py
```

An intermediate codec sorted nested argument keys. The template sorts only the outer argument names. After fixing that difference, all **153 prompts** (434,567 IDs) matched. We also compared the 73 low-effort speedbench prompts across the timed codec, the fixed client and the template. All 27,473 IDs matched, and each prompt's length agreed with the Frank FP8 and gr8 logs. Equal reported lengths alone cannot establish which IDs another server consumed.

## Compare layers

Start from the separate export in [the benchmark setup](BENCHMARKS.md#native-first-replies). The optional example below is a small adapter to the 5090 project's public probe interface. Only the **comparison** binary uses that project's Rust library. Run these commands from this repository.

```bash
scripts/build --analysis
cp tools/reference_probe.rs "$base/runtime/examples/"
(cd "$base/runtime" && cargo build --release --locked --features dspark --example reference_probe)
scripts/gpu-run scripts/compare-layers \
    "$base/runtime/target/release/examples/reference_probe" "$RESULTS/layers"
python3 tools/layers.py "$RESULTS/layers" --csv "$RESULTS/layers.csv"
```

The script reads two consecutive blocks of eight and nine IDs. It captures the last eight output rows in each. Both engines use BF16 KV. The comparison binary uses its ordinary fast arithmetic with the BF16 multirow scan disabled. The GB10 binary runs its wide path. There are two comparisons.

* `local` writes each intermediate **before** replacing it with the corresponding control tensor. The next operation sees the restored value. This can expose a channel permutation or a routing error without letting one early difference change all later expert choices. Some state, such as the histories produced during the first chunk, can carry differences across probes.
* `accumulated` lets every difference propagate. The input token IDs are still identical. An early change can affect routing across many visits.

`GB10_FORCE` applies only to explicit tensor capture in the first test. It has no role in timing or serving. The adapter can expose extra intermediates. The comparison requires the same shape for every named GB10 tensor and a finite result. It reports exact element agreement, maximum absolute error and L2 error divided by the reference norm. The final `logits` record also compares distributions. These tiny examples help locate errors. They cannot estimate the quality of a full conversation.

The [capture table](../measurements/layers.csv) covers 794 named tensors per block in each mode. The input is the system effort setting followed by “Hello!” in the user channel. “Same rank” checks each of eight expert slots by position. “Common” counts the intersection of the two sets for the same token and visit. Logits are compared across the full vocabulary.

| Mode | Block | Same rank | Common | Same top token | Mean KL | Mean TV |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Local | First | 3,072/3,072 | 3,072/3,072 | 8/8 | 1.65e−9 | 0.000019 |
| Local | Second | 3,456/3,456 | 3,456/3,456 | 8/8 | 1.77e−9 | 0.000018 |
| Accumulated | First | 2,214/3,072 | 2,935/3,072 | 7/8 | 0.09896 | 0.12359 |
| Accumulated | Second | 2,291/3,456 | 3,242/3,456 | 5/8 | 0.13494 | 0.13837 |

In local mode the partial residual additions matched element for element. The largest relative L2 errors per tensor at the attention core and MoE output were 0.00173 and 0.00904. The local logit comparison isolates the head because the final hidden state was restored too.

Allowing those differences to accumulate gave **12/16** identical top tokens. Expert selection diverged as early as the second visit. Overall, 94.62% of expert IDs were shared, but only 69.01% occupied the same slot. An order change need not change the selected set. This short opening is a case where the full output distributions differed appreciably even with original weights. It is not evidence that the overfitting target is interchangeable with the control.

### Measure sensitivity during the greeting

To check whether this opening behaves like ordinary conversation, append a fixed bilingual exchange about a window replacement. Keep the original system and user blocks byte for byte. Process the same 273 IDs one by one or in groups. The grouped path takes 8, then 9, then 32 blocks of 8. Compare only the positions present in the original two captures and the following 256. The first position of the nine-row block is omitted on both sides. There is no generation or drafting.

```bash
OPENBLAS_NUM_THREADS=1 scripts/gpu-run .venv/bin/python tools/opening.py \
    "$base/runtime/target/release/examples/reference_probe" "$RESULTS/opening"
```

The adapter and GB10 control both use original weights and BF16 KV. The GB10 noise control toggles the lowest bit of the BF16 input embeddings. A separate arm runs overfitting on the grouped input. The program holds one model at a time and needs about 1.5 GiB of temporary disk. It saves per-position distances and discards the logits.

The [full record](../measurements/opening.csv) shows substantial disagreement. For example, switching from wide to overfitting changed the top token on four of the 16 greeting positions and 27 of the next 256. Mean KL on the latter positions was 0.13028, with a median of 0.01123 and a maximum of 9.10080. The four largest values accounted for 53.6% of the sum.

After seeing those peaks we separated the rows **by the role of the next ID**. This is an exploratory breakdown of the same run. Row 248, which produced that maximum, follows the assistant's end-of-sampling marker and predicts the next user role. Rows 17–28, 81–150 and 164–247 predict the assistant portion of this transcript, including its closing markers. The 90 remaining rows mostly predict the user's input. We keep all three views.

| Reference → candidate | KL, all 256 | KL, assistant 166 | KL, other 90 | Assistant top token matches |
| --- | ---: | ---: | ---: | ---: |
| Port → GB10 wide, single row | 0.11868 | 0.01623 | 0.30760 | 158 |
| Port → GB10 wide, grouped | 0.07322 | 0.01491 | 0.18078 | 159 |
| GB10 wide, single → grouped | 0.03622 | 0.00737 | 0.08944 | 161 |
| GB10 wide → embedding perturbation, grouped | 0.16576 | 0.01584 | 0.44229 | 158 |
| GB10 wide → overfitting, grouped | 0.13028 | 0.02080 | 0.33221 | 159 |

Restricting the rows lowers the apparent error in every arm. Overfitting had higher KL on the assistant rows than either the grouped one-bit perturbation or the grouped comparison between engines, even though the number of top-token matches was similar. Changing the group width alone also changed answers to individual next-token queries. This is one fixed transcript. It gives no guarantee about the probability or correctness of a complete generated answer.

## Compare distributions

Use the same tokens at the same positions, even when a control would choose a different next token. Normalize each row over the 200,058 valid vocabulary entries at temperature 1 using float64 on the host. For a reference row `p` and candidate `q`, KL is `sum p log(p/q)` in nats. TV is `sum |p-q| / 2`. Agreement counts identical argmax IDs. Each position gets one vote. Greedy shortlisting is tested separately because it does not return a complete distribution.

Here are [development controls](../measurements/logits.csv) on 1,536 aligned positions. In each of four blocks the worker first consumed 4,096 more document IDs, then chunks of reply IDs with widths 4, 8, 2, 3, 1, 5, 6 and 3 repeated twelve times. The arms accumulate their own state.

| Reference | Candidate | KL | TV | Greedy agreement |
| --- | --- | ---: | ---: | ---: |
| GB10 original weights, FP8 KV | Flip the low bit of each BF16 input embedding element | 0.01587 | 0.03800 | 95.31% |
| Port with BF16 KV and fallback scan | Port with FP8 KV | 0.01460 | 0.03782 | 95.70% |
| Same BF16 control | GB10 original weights, BF16 KV | 0.01535 | 0.03898 | 95.25% |
| Same BF16 control | GB10 original weights, FP8 KV | 0.01604 | 0.03923 | 95.25% |
| Same BF16 control | GB10 compact path with four-bit head and rescoring | 0.01660 | 0.04016 | 95.25% |
| Same BF16 control | Port with BF16 KV and original multirow scan | 0.68516 | 0.30168 | 69.79% |

The last pair disagreed strongly on the retargeted GB10 build. We use `INKLING_SCANM=0` as one BF16 comparison point and leave the upstream FP8 serving path alone for timing. This finding is specific to the comparison build and the mode tested. It does not establish which implementation is correct on every input. The low-bit perturbation provides a scale for numerical sensitivity in this model. It gives no universal acceptable KL cutoff.

For the vocabulary head, the greedy overfitting profile keeps eight candidates per bin after a two-bit proxy. On the [1,536-row replay](../measurements/readout.csv) that changed zero winners relative to a full BF16 head on the same hidden states. Keeping four missed one and keeping two missed five. Even the eight-candidate screen can miss on new inputs. The positive-temperature path computes a score for every valid ID before normalizing. On hardware, `tests/sampling.cu` checks categorical and residual samples against their probabilities on known distributions. See [the proof and assumptions](DRAFT.md#what-the-verifier-guarantees).

The [aligned continuation commands](BENCHMARKS.md#aligned-distributions) separate two effects. A common image fixes the document KV and isolates the question and generation path. Full replay also exposes changes in the earlier cache. Each size uses 64 positions from each of eight reply types. Individual reply comparisons on a shared prefix do not measure the effect of reading the original document at another precision.

### The measured executable on real replies

[These continuation checks](../measurements/aligned.csv) use the same executable as the timing runs. The FP8-KV control keeps the original weights. Each comparison uses the 64 predictions at the beginning of each of eight independent replies (seed 17), including assistant markers and thinking. Even at 1M the test fits inside the supported capacity. Every candidate follows the same token sequence taken from overfitting, so these distances describe that set of histories.

For a shared 131,072-token image, the overfitting arm and wide control agreed on **501/512** first choices. Mean KL was 0.00819 and mean TV 0.02776, compared with 0.00895 and 0.02690 for the one-bit embedding change on the control. The latter agreed on 497/512. The test holds all previous KV rows fixed. It cannot measure the cost of reading the document with overfitting prefill.

On the shared **1,046,000-token** image, the wide-to-overfitting comparison gave 498/512, KL 0.00761 and TV 0.02581. The wide-to-noise comparison gave 496/512, KL 0.00638 and TV 0.02270. More matching winners can coincide with **greater** divergence. The shared history test does not answer what would happen if the entire million-token document were recomputed using different weights.

We also **recomputed the document** separately with each arm. With 32,768 tokens the overfitting match count dropped from 498 to 492/512 and mean KL went from 0.00790 to 0.01200. The one-ULP embedding change in the replay gave 495/512 and KL 0.01827. The noise run changes the embedding during prefill too. It measures sensitivity to that intervention, with no claim that a smaller KL implies identical answers.

With **131,072 tokens recomputed**, the overfitting arm agreed on 502/512, mean KL 0.01351 and TV 0.03456. The one-ULP arm agreed on 494/512, mean KL 0.01264 and TV 0.03387. Compared with the shared-image overfitting result, this gave one more matching winner but a 65% rise in mean KL. The comparison covers 64 consecutive predictions for each of eight questions. Neighboring positions share state. Treat those 512 observations as a diagnostic on the questions used here.

### The optional q5 profile

We tried reducing the MXFP8 expert weights and narrow dense projections to five bits and old key and value reads to three. These changes were made together. The worker and drafter were unchanged. [Every measured reply](../measurements/replies-frontier.csv) starts with the **same overfitting document cache** as its reference. Speeds are harmonic means over 24 requests. KL uses a separate replay of the first 64 aligned rows per task against the original-weight control, 512 rows at each length.

| Prefix | overfitting tok/s | q5 tok/s | q5 change, 95% seed interval | KL overfitting / q5 | Top choice matches overfitting / q5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 87.08 | 87.82 | +0.85% [−2.67, +4.42] | 0.00787 / 0.00959 | 499 / 502 |
| 32,768 | 80.47 | 83.18 | +3.36% [−0.09, +6.75] | 0.00790 / 0.01139 | 498 / 500 |
| 1,046,000 | 37.22 | 39.92 | +7.24% [+3.14, +11.59] | 0.00761 / 0.01662 | 498 / 491 |

At the longest prefix, q5 won 17 of 24 times. KL more than doubled and mean TV went from 0.02581 to 0.03775. At both shorter lengths the speed interval included zero. These intervals resample seeds within tasks and exclude differences between launches. All 72 sampled outputs diverged somewhere from their overfitting counterparts. The same was true of the 48 [additional timing trials](BENCHMARKS.md#reply-precision-and-subsequent-turns) at 131,072 and 245,760. That is possible even with identical seeds because the target probabilities, proposal acceptance and random stream can all change. The main quality suites used overfitting. We have no corresponding InkQC score or full-document replay for q5.

The [reply precision commands](BENCHMARKS.md#reply-precision-and-subsequent-turns) set the three overrides directly. We added the short name after the experiment. On the same million-token image a new q5 launch reproduced all 256 output IDs of the first chat question with seed 17. This is a check of the preset on a single request.

## Running the checks

```bash
scripts/check --client-only
scripts/check --host-only
scripts/check --sanitizers
scripts/check
```

Choose one of these commands. `--client-only` checks tokenization, the session clients, profiles, benchmark accounting and the published data on a CPU. It needs the pinned `tokenizer.json` and the Python dependencies. `--host-only` adds a CUDA build and the Rust host tests. The full suite also runs on the GB10 with the local weights. The sanitizer run below needs a GB10 and CUDA tooling but no model or Python packages. `tests/` holds independent mathematical checks of kernels and sampling, client tests and live device checks.

## Device instrumentation

Run `scripts/check --sanitizers` separately on the GB10. This builds the small CUDA tests directly and takes the same device lock as the server. It uses Compute Sanitizer for memory access and synchronization checks on transport, attention, sampling and the drafter. The memory pass adds 32 bytes of allocation padding and checks for leaks. The attention and drafter tests also run with racecheck and initcheck; for the drafter, racecheck is limited to the draft kernels and one proposal per path. The random categorical test uses 512 trials here to keep the instrumentation cost manageable. The regular device suite uses 32,768.

With Compute Sanitizer 2025.3.1.0, the first attention synccheck warned of an overflow in tracking `cuda::barrier` structures and ended with an unspecified launch failure. We repeated it on the **same test binary** with `--num-cuda-barriers 64` as suggested by the diagnostic. That pass reported zero errors. Racecheck with the same limit reported no hazards, and initcheck passed on the attention test of 2026-12-18. The initial memory passes reported no errors or leaked allocations on any of the three executables. We also rebuilt the three tests from a clean source archive and reran the complete eight-pass script with this setting. It reported zero errors, zero leaked bytes in the three memory checks and no race hazards. This is evidence about specific launches in the tests. It does not cover every path in a full model run.

Initcheck stopped passing with the changes to the attention test of 2026-12-19, among them a copy of the attention partial state back to the host. On 2026-12-20 `scripts/check --sanitizers` with the measured build (development commit `fca13d0`) exited with status 13: memcheck, synccheck and racecheck reported zero errors, and initcheck reported 1,576,188 errors on `test-attention`, as did the previous build's test binary. Every one is a host-side read by a device-to-host copy in the test of bytes that no kernel writes or reads: 132,924 from the partial-state copy (floats 130 and 131 of each 132-float slot, and the whole copy after the one case whose path writes no partial state) and 1,443,264 from the copy of the whole packed view (pages below token 1,024 and at or beyond the frontier). No report concerns device code (`__global__`), and a case-by-case count of the unwritten bytes reproduces both numbers. The corrected test (development commit `c0b4403`) copies only what the kernels write. With it the complete script exits 0 with zero errors in all eight passes, and the test printed the same 62 lines.

## Test what the user sees

* `tests/live.py` exercises the actual tokenizer and worker, including message continuation, cancellation, restoration and request errors. The loopback tests use the same interface as a streaming client.
* `tests/far.py` runs under the overfitting profile at `GB10_CAP=65536` because distant tiles need 18,432 positions. It reads a 28,122-token ledger whose questions point 10,240 distant positions back or more. Each checkpoint encodes the distant segment that the frontier has passed, and greedy replies must equal those of a fresh worker that mounted the saved image and rebuilt the far view from canonical rows. It repeats this after a greedy copy has crossed a 1,024 boundary of the frontier, so that a segment is encoded inside verification rounds. A seeded temperature-1 reply must repeat after a reset. On the same image the far replies must agree with `GB10_FAR=0` and with the all-FP8 history (`GB10_KV4=0`) for at least 4 leading tokens of each question and 75% of all tokens. When written they matched 90% and 100% of the tokens. The test takes about 40 seconds.
* Speedbench's quality guard asks short questions outside the timed prompts. Its 30 checks can catch a broken engine. Many of the 256-token timing requests end by length and some show only reasoning.
* InkQC covers arithmetic, a set of short evaluation questions and long-context tasks. The [per-seed totals](../measurements/inkqc.csv) and [item outcomes](../measurements/inkqc-items.csv) are for one request at a time. Repeated seeds reuse the same questions. Keep checks that execute generated code in an isolated environment with no model files, credentials or network access.
* `tools/needles.py` inserts records at stratified offsets in ordinary tokenized documents. Each question starts from the document checkpoint. The grader inspects only the visible assistant text. It reports both an exact answer and a unique correctly delimited code, allowing surrounding prose in the latter. It records empty visible answers and truncation separately. Repeated prefixes and additional distractors make this a different task from a single passkey test.


### Fixed InkQC questions

We used [InkQC at 0ba283c](https://github.com/knapcio/inkling-2-mini-spark-bench/blob/0ba283c49e146872b513db8dfd80435696059c0b/scripts/inkqc.py), including its item budgets, seed formula and answer checkers. The SHA-256 over item IDs, budgets and prompts was `341bde518a20fe6c9700c1dcbcbbb33e525d7dc327aa4e1b2b09069e8dc8becd`. The timed and current codecs both matched the model template on **932,641 prompt IDs** across the 295 items. The request logs agree on every input length.

One overfitting worker, one active request, 65,536 token slots, temperature 0.6, `top_p=1`, low effort. Each seed goes through the entire list once. Seed 1 ran on one launch, seeds 2 and 3 on another. The remote server received ordinary non-streaming Chat Completions requests. The grader ran locally through a loopback tunnel. We isolated generated Python in a fresh Bubblewrap namespace with no network, a read-only system tree, a private temporary directory and process limits.

| Seed | GSM8K / 200 | qeval / 75 | Lookup / 20 | Total / 295 | Hit limit | Empty content |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 195 | 70 | 20 | 285 | 3 | 3 |
| 2 | 196 | 70 | 20 | 286 | 5 | 3 |
| 3 | 196 | 70 | 20 | 286 | 3 | 3 |

Together these are **857/885** (96.84%, mean 285.67/295), 352,315 completion tokens and zero request errors. All 11 length finishes and all 9 empty answers scored zero. The official arithmetic checker can read the reasoning field when the answer is empty. We counted empty content independently using the logged content digest. Hitting the limit and producing no visible answer can overlap. A nonempty answer can still be incomplete.

The questions repeat. Of 295 items, 280 passed in all three runs and six failed in all three. Persistent misses were GSM8K 093, 119 and 182 and qeval json_nested, math_m8 and prose_p2. InkQC's 20 long questions use 4K through 32K prompts. The million-token checks below cover a different task. We observed 12 cooling pauses on the first launch and 42 on the second. Use the wall times for planning only. The [public leaderboard](https://github.com/knapcio/inkling-2-mini-spark-bench/tree/0ba283c49e146872b513db8dfd80435696059c0b) also uses more concurrent requests. Treat small differences in its mean scores with caution.

On 2026-12-20 the final build, which reads distant tiles through the far view, ran the three seeds again on the same item digest (`val-final-inkqc-seed1`, `val-final-inkqc-seed2`, `val-final-inkqc-seed3`): 285, 286 and 286 of 295, **857/885** again, with 3, 5 and 3 length finishes and no failed request. All 295 answers of each seed equal item for item those of the earlier run of that seed, the independent audit's for seed 1 and the runs in the table for seeds 2 and 3. Client times were 1,239.3, 1,282.1 and 1,220.6 s ([the three runs](../measurements/inkqc-final.csv)).

To repeat this on a local machine, start `GB10_CAP=65536 scripts/inkling serve`. In an isolated evaluation environment with a loopback connection to the service, use the pinned `scripts/inkqc.py` with `--conc 1 --model thinkingmachines/Inkling-2-Mini --url http://127.0.0.1:8841`, adding `--out`, `--label` and `--seed` for each run. Preserve the per-question report. The scorer can run model-generated Python, so isolate that step from the server, home directory and network.

### Long documents in the community client

The [community sanity client](https://github.com/knapcio/inkling-2-mini-spark-bench/blob/0ba283c49e146872b513db8dfd80435696059c0b/scripts/sanity.py) passed [all 13 checks](../measurements/sanity.csv). We ran the chat, tool, JSON and effort subcommands followed by three different `needle --tokens` sizes on a single resident overfitting server at full capacity. JSON uses the client's non-strict prompt instruction. Strict schema decoding is unsupported. One generated example conforming to its schema does not guarantee the next one will.

| Requested approximate size | Measured input | Full HTTP request | Passphrase found |
| ---: | ---: | ---: | --- |
| 128,000 | 128,023 | 42.3 s | yes |
| 240,000 | 240,104 | 103.8 s | yes |
| 1,040,000 | 1,039,784 | 1,176.0 s | yes |

Each document has a single random passphrase near the middle, temperature 0, effort `none` and a 512-token response limit. The official check searches the visible response for the passphrase. In each run its recorded answer field equaled the requested string. The timer includes reading the new document, answering and transferring the response on loopback. We observed no cooling holds in this launch. The documents and effort differ from both the native speed test and InkQC. Each size was tested once.

### Random codes at eight depths

The [stratified lookup](BENCHMARKS.md#visible-code-retrieval) used a new synthetic document, seed 431087, temperature zero and a budget of 1,024 output tokens with low thinking effort. Before reading the document we inserted 32 records, eight per target length. The position in each eighth is random within its middle half. Records at earlier positions, including some belonging to other sizes, can act as distractors. Each 48-bit code occurs once in the entire document. Questions identify a ticket and ask for its code. A checkpoint reset removes the previous answer.

| Prefix IDs | Earliest / latest tested offset | Exact visible answers | Median output IDs |
| ---: | ---: | ---: | ---: |
| 32,768 | 3,024 / 30,182 | 8/8 | 109.5 |
| 131,072 | 6,747 / 126,075 | 8/8 | 109 |
| 245,760 | 14,753 / 225,104 | 8/8 | 109.5 |
| 1,046,000 | 37,334 / 971,093 | 8/8 | 111.5 |

All [32 answers](../measurements/retrieval-first.csv) matched the expected string after stripping surrounding whitespace. None hit the generation cap. We regenerated the inputs, checked the recorded prefix token hashes and re-extracted answers from the output IDs with a second decoder. Copy proposals were enabled and subject to target verification as usual. The test establishes retrieval of these records in one family of synthetic documents. It does not test synthesis across distant passages.

A second run [read canonical FP8 rows](../measurements/retrieval-fp8.csv) for the same questions. Turning off `GB10_KV4` gave **32/32** exact answers again, with no truncations. The overfitting target weights and prefix images were identical. We independently decoded both sets of output IDs. On 2026-12-20 the final build, which reads distant tiles through the far view, answered the [same 32 questions](../measurements/retrieval-final.csv) with 32/32 exact answers and no truncations (`val-final-needles`). Median output IDs were 109.5, 110.0, 109.5 and 111.0 at the four lengths.

These codes are easy to find. The next test is harder, and the model often fails it at these lengths.

### Missing numbers in long logs

[`tools/lookup.py`](../tools/lookup.py) takes one unambiguous line from a real, already read speedbench log document, removes its `latency_ms` value and asks for that number. The lines sit at evenly spaced depths. The development notes recorded these results. They were not published before.

| Prefix | With thinking, 1,024 tokens | Direct answer |
| ---: | --- | --- |
| 131K | 6/6 | 8 to 9 of 12 |
| 1,046K | overfitting 3/6, canonical FP8 KV 2/6. The rest had not finished thinking. | 4 to 6 of 12, KV read at 3 to 8 bits |

An independent audit (2026-12-18/19, same GB10) asked about 300 unused questions per document image, at temperature 0 with a direct answer. The development scorer takes the first number in the reply. It marks a reply that copies the whole line with the right value as wrong. The audit read the `latency_ms` field first and used the same rule for every engine.

**This is first a weakness of the model.** Stock vLLM with the original weights and BF16 KV answered 212/305 at 246K and 158/307 at 1,046K. The score also moves when the same document is read again. The audit read one 246K document seven times, with overfitting or fp8 and with different chunk boundaries, and answered the same 305 questions with fp8 each time. The scores ranged from 162 to 210 (mean 191, SD 16). Chunking changes only how many rows one pass computes, and with it the rounding. Reading with overfitting or fp8 made no difference (p = 0.83). The single vLLM read at 212 is 1.3 SD above that mean, which does not show that vLLM is better. At 1,046K vLLM scored 158/307, two fp8 reads 152 and 149, and bf16 130, with one or two reads each. That cannot rank them. Only arms that answer on the **same** KV image are comparable.

The table below holds each image fixed and changes only the answering configuration.

| Document image | overfitting, `GB10_BRIDGE=2` | overfitting, `GB10_BRIDGE=1` | fp8 (original weights) |
| --- | ---: | ---: | ---: |
| 131K | 195/299 | 191/299 | 190/299 |
| 246K, first | 198/305 | 210/305 | 210/305 |
| 246K, second | 173/305 | 200/305 | 200/305 |
| 246K, third | 173/305 | 198/305 | 198/305 |
| 246K, fourth | 149/305 | 163/305 | 162/305 |
| 1,046K, first | 137/307 | 152/307 | 152/307 |
| 1,046K, second | 130/307 | not run | 149/307 |

The first column was the overfitting default when these tests ran. Overfitting then read older history through 4-bit keys and 3-bit values. On all six images of 246K and above it scored lower, by 12 to 27 questions. Over the four 246K images the cost was **6.3 points** (95% CI 2.2 to 10.4). At 131K there was no such gap. With one image per length the difference was not significant (p = 0.11). It became clear with more images. `GB10_BRIDGE=1` reads only the question through canonical FP8 rows and left generation on the packed view. On the five images of 246K and above where it was tested, it returned the score to the fp8 level at the same time per round. It is now the overfitting default, where generation reads the far view instead. See [the question read](BENCHMARKS.md#the-question-read-gb10_bridge).

With thinking allowed, the audit saw no clear difference either. At 1,046K vLLM answered 8 and overfitting 3 of the first 20 questions. On 20 new questions vLLM answered 4, overfitting 3, fp8 5 and bf16 5. Most misses ran out of 1,024 tokens before an answer. At 246K vLLM answered 18/20, overfitting 19/20 and fp8 17/20.

The engine's figures above and its long-context figures elsewhere in this repository were measured on images from the audit's reads, which saved checkpoints along the way (4,096, 32,768, 131,072, 196,608 and 245,760 tokens). These are the benchmark images. The final build reproduces them: a read with flushes at the same positions wrote all five byte for byte (`val-final-ckfill-245760`), and on its 245,760 image the 400 questions scored 286 with all 400 replies token-identical to those on the audit's image (`val-final-ckimg-lookup-245760`). The shipped client reads in 4,096-row groups and writes the same image as a read in one pass; where a read starts its groups decides the image ([details](SESSION.md#working-through-a-document)). On 2026-12-20 the same 400 questions per length, greedy with 48 tokens and the same scorer, went to three images of each document and to two lossless servers ([every run](../measurements/lookups.csv), [every pairing](../measurements/lookup-pairs.csv)):

| Correct of 400 | 131,072 | 245,760 | 1,046,000 |
| --- | ---: | ---: | ---: |
| stock vLLM, original weights, BF16 KV, no drafter | 264 | 276 | 224 |
| stock SGLang, original weights, BF16 KV, DSpark verifying greedily | not run | 277 | 213 |
| overfitting, benchmark image (the audit's checkpointed read) | 267 | 286 | 215 |
| overfitting, image read by the shipped client (the one-pass image) | 286 | 268 | 205 |
| overfitting, image read with `GB10_FAST_FILL=0` | 275 | 256 | 208 |

The vLLM runs at 245,760 and 1,046,000 are the independent audit's (`vllm-power-245760`, `vllm-power-1046000`); a rerun at 245,760 on 2026-12-20 scored 276 with all 400 replies token-identical (`vllm-ref245`). The vLLM run at 131,072 (`vllm-ref131`) and both SGLang runs (`sglang-lookup245`, `sglang-lookup1046`) are from 2026-12-20. The engine's runs are `val-final-auditimg-lookup-131072`, `val-final-lookup-245760` and `val-final-lookup-1046000` on the benchmark images, `val-final-clientimg-lookup-131072`, `val-final-fillimg-lookup-245760` and `val-final-fillimg-lookup-1046000` on the client's, and `val-final-xclientimg-lookup-131072`, `val-final-xclientimg-lookup-245760` and `val-final-xclientimg-lookup-1046000` with `GB10_FAST_FILL=0`. The 2026-12-19 build on the client's images scored 268 and 206, almost question for question the same as the final build (`val-base-fillimg-lookup-245760`, `val-base-fillimg-lookup-1046000`).

At 245,760, seven images of the same document, all of which the final build writes, scored 255, 256, 258, 268, 286, 289 and 290: flushes first at 5,000, the `GB10_FAST_FILL=0` read, flushes first at 6,144, the client's read, the benchmark image, a flush at 131,072 and flushes every 32,768 (`val-final-g5000img-lookup-245760`, `val-final-xclientimg-lookup-245760`, `val-final-g6144img-lookup-245760`, `val-final-fillimg-lookup-245760`, `val-final-lookup-245760`, `val-final-b4img-lookup-245760`, `val-final-b2img-lookup-245760`). Six of them differ only in where the read's groups start. Paired, the benchmark image answered 31 more than the image flushed first at 5,000 (57 against 26 discordant, p = 0.0009), and the image flushed every 32,768 answered 22 more than the client's (55 against 33, p = 0.025). The two lossless servers disagree with each other as much as this engine disagrees with either. vLLM against SGLang at 245,760: 230 right on both, 46 only with vLLM, 47 only with SGLang and 77 wrong on both (exact McNemar p = 1.0), 200 of 400 replies token-identical; at 1,046,000, 192 / 32 / 21 / 155 (p = 0.17), 193 identical. The benchmark image against vLLM has 96 discordant answers at 245,760 (53 against 43) and 63 at 1,046,000 (27 against 36).

Paired against vLLM, the benchmark image differs by +3, +10 and −9 questions at the three lengths (p = 0.85, 0.36 and 0.31), the client's image by +22, −8 and −19 (p = 0.059, 0.48 and 0.027), and the `GB10_FAST_FILL=0` image by +11, −20 and −16 (p = 0.32, 0.062 and 0.060). The client's image against the benchmark image is +19 (67 against 48 discordant, p = 0.093), −18 (34 against 52, p = 0.066) and −10 (24 against 34, p = 0.24): the sign changes with the length. Pooled over the three lengths the discordant answers are 137 against 133 for the benchmark image against vLLM (p = 0.86), 142 against 147 for the client's image against vLLM (p = 0.81) and 125 against 134 for the client's image against the benchmark image (p = 0.62); the totals are 768, 759 and 764 of 1,200 for the benchmark image, the client's image and vLLM. At 1,046,000 all three of this engine's images score below vLLM, by 9, 19 and 16, and level with SGLang (215, 205 and 208 against 213; p = 0.90, 0.38 and 0.61).

What this supports, and no more. (1) The test cannot resolve a difference of under about 20 questions between two reads or two implementations; the audit's seven reads above (mean 191, SD 16) showed the same, and these results agree with it. (2) The published 286 and 215 are on the benchmark images; a document read by the shipped client scores 268 and 205; in the pooled comparison neither differs from lossless. (3) At 1,046,000 all three images are below stock vLLM and level with stock SGLang, so the test neither shows nor excludes a cost of a few points from the lossy profile at that length. (4) No read boundary is consistently better, so nothing here supports changing how the client reads.

When a long lookup matters, inspect the actual answers and compare with `GB10_KV4=0` or a wider profile. Changing KV reads on a mounted image leaves the previously computed part of the history intact. Re-read the document if you want to assess a different prompt path. Because a re-read alone can move these scores by more than 20 of 400 questions, compare arms on one image or over several reads.
