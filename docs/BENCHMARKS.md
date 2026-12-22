# Single-conversation measurements

We tested a Linux ARM64 GB10 with 48 SMs, 121.63 GiB reported by CUDA, CUDA 13.0.88 and driver 580.196.07. CPU and GPU share memory. The [original downloads](../README.md#run-it) supply the model and tokenizer unless a recipe specifies another checkpoint. The model fits locally. There is no network inference, sharding, request batching or replay of a previous answer.

Commit ids of this engine in these documents and in [measurements/](../measurements/README.md), such as `98e1b7a` for the audited revision, name development revisions. This repository starts from a single commit and does not contain them.

Two tests answer different questions. The HTTP test compares the service a client sees with a fast [community recipe](https://github.com/knapcio/inkling-2-mini-spark-bench/blob/0ba283c49e146872b513db8dfd80435696059c0b/recipes/frankengine-fp8.md) on **the same GB10**. The native test compares complete first replies with a build of the [RTX 5090 project](https://github.com/engine-overfitting/inkling-2-mini-rtx5090/tree/7fffb6443262de443f756115adb6642108edf708) retargeted to that GB10. None of the reference numbers below is performance on an RTX 5090.

Every speed number in this file was measured with the earlier overfitting default `GB10_BRIDGE=2`, unless a paragraph says otherwise. The default is now 1. See [the question read](#the-question-read-gb10_bridge) for what that changes and what the audit measured with it.

## One active HTTP stream

We started both services once, waited for readiness, warmed up and interleaved the requests. Only one arm ran a request at a time. This is speedbench v1, the full 73 prompts, low effort, concurrency 1, prime enabled, 256 completion tokens maximum and metrics enabled. The first arm is Frankengine TP=1 in its documented FP8 or exact configuration. The overfitting arm uses DFlash2 and a 65,536-token allocation. The wider development control uses 16,384. Neither comparison measures memory use at capacity.

### Against the current Frankengine

An independent audit (2026-12-18/19, same GB10) rebuilt this engine from source at `98e1b7a` and compiled Frankengine [commit 21e4cc4](https://github.com/Alexintosh/Frankengine/tree/21e4cc48ce0a980d767215c9913c7407e30ee986) of 2026-12-09 with upstream's recommended single-machine defaults (FP8, vision enabled). It ran the same interleaved recipe. Upstream had 69 commits between the development reference and this one. The intervals are 95% intervals clustered by prompt.

| Workload | GB10 overfitting tok/s | Frank FP8 21e4cc4 tok/s | Change and 95% CI |
| --- | ---: | ---: | ---: |
| 73 prompts, T=0 | **93.79** | 87.43 | +7.27% [+4.8, +9.8] |
| 73 prompts, T=1, three seeds | **87.49** | 77.37 | +13.07% [+11.2, +15.0] |
| 48 [held-out prompts](#held-out-prompts), T=0 | — | — | +6.46% [+3.2, +9.8] |

The newer Frankengine measured 87.43 tok/s greedy here, close to the 89.0 upstream reports for itself. The older one measured 85.17 in the audit. In the greedy pairing the lead came only from shorter rounds: 31.3 ms here against 33.9 ms, with slightly fewer tokens per round (2.94 against 2.96). In the sampled pairing both favored this engine: 33.1 against 34.8 ms per round and 2.89 against 2.69 tokens per round. The engine binary was the same in all three audit pairings and its greedy outputs matched one for one. These figures are the audit's. Its raw records are not in this repository. All leads cover one conversation. Frankengine can serve several streams at once. Throughput for several users was not compared.

### The development comparison of 2026-11-27

The development runs used Frankengine [commit 7c263df](https://github.com/Alexintosh/Frankengine/tree/7c263dfca8f3bcfe43e9830b0e7fd5b8804c324e) of 2026-11-27. They remain the measurements behind the published CSVs.

| GB10 build and reference | Valid pairs | Wins | Reference tok/s | GB10 tok/s | Paired difference and 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Overfitting, T=1 vs Frank FP8 | 219 | 195 | 75.46 | **88.63** | +17.45% [+15.44, +19.50] |
| Overfitting, T=0 vs Frank FP8 | 73 | 66 | 86.06 | **94.80** | +10.16% [+7.88, +12.48] |
| Earlier original-weight BF16-KV control, T=0 vs Frank exact | 73 | 9 | **78.26** | 70.95 | −9.34% [−11.90, −6.70] |

The rate is the geometric mean of request rates. Both services used the same **assumed** boundary. Divide completion count minus one by the time from the first streamed output to the last. The first event can contain several tokens. We disabled continuous usage for both arms because only one side supported it. At T=0 the median primed time to first token was 27.74 ms vs 50.02 ms. Restricting the comparison to the 68 pairs where both produced all 256 tokens gave 93.64 vs 85.13 tok/s. Both sides passed 30/30 speedbench guard items. These simple prompts can catch gross failures.

At T=1 we used seeds 17, 29 and 43. All 219 [prompt and seed pairs](../measurements/paired-sampled.csv) were valid. The median time to first token after priming was 28.32 vs 49.87 ms. Both engines reached the 256-token ceiling on 199 pairs. Restricting to those pairs gave 87.48 vs 74.38 tok/s (+17.61%). The speedbench interval groups the three paired log ratios by prompt and accounts for seed variation. Different proposals and random draws can yield different text with the same seed. Neither this run nor the greedy comparison paused for cooling.

### All reference runs of that day

The development archive holds three greedy Frank FP8 results on these 73 prompts from 2026-11-27: 87.65 tok/s in a standalone run, 86.92 in a [pilot pairing](../measurements/first-pilot.csv) against an earlier development build and 86.06 in the final pairing. The table above cites only the final pairing. The standalone run has no published CSV. A pairing within one session is the appropriate comparison, because both arms share the machine state. Measured against the standalone 87.65, the 94.80 lead would be +8.2% instead of +10.16%.

The audit repeated this pairing with the rebuilt engine and the same older Frankengine. It measured 95.28 vs 85.17 at T=0 (+11.88%, 95% CI +9.5 to +14.3) and 87.76 vs 74.71 at T=1 with three seeds (+17.46%, CI +15.4 to +19.6). It also recounted with a convention independent of how each server groups tokens: the re-tokenized text after the first event. The leads became +13.90% at T=0 and +19.48% at T=1. The shared first-event convention favors Frank, whose first event carried 5.5 text tokens on average against one here.

### Which prompts benefit?

At temperature 1, the ordering held for each of the six speedbench groups. Code had eight losses and tool use had five. The longest prompt here has 4,930 tokens. In particular, the group called `longctx` here is a different workload from the [document test](#two-questions-about-the-same-document).

| Group | Input IDs | Overfitting / Frank FP8 tok/s | Overfitting wins | Change |
| --- | ---: | ---: | ---: | ---: |
| Tool use | 56–740 | 97.45 / 81.93 | 31/36 | +18.9% |
| Code | 34–143 | 95.11 / 80.36 | 34/42 | +18.4% |
| `longctx` | 814–4,930 | 87.94 / 78.17 | 21/27 | +12.5% |
| Multilingual | 33–45 | 74.56 / 65.05 | 24/24 | +14.6% |
| Prose | 28–41 | 83.29 / 68.21 | 54/54 | +22.1% |
| Structured | 32–51 | 91.96 / 80.79 | 31/36 | +13.8% |

### Held-out prompts

Development iterated on these 73 prompts through five versions, at 60.3, 74.5, 86.8, 91.9 and 93.1 tok/s. That leaves room for settings tuned to this set. The audit therefore wrote [48 new prompts](../measurements/heldout-v1.json) in the same six categories after the engine was frozen: 10 prose, 10 code, 8 structured, 8 multilingual, 6 agentic with tool declarations and 6 long-context prompts. The file holds only the messages, tool declarations and metadata.

**The rule:** develop on the 73 speedbench prompts. Run the held-out set only for a release comparison. Never use it to choose or tune a setting. Report both results side by side. Once a held-out result has guided a change, the set is no longer held out. Write a new set and give it a new version.

Against the 2026-11-27 Frankengine FP8 the held-out set gave **+10.42%** at T=0 (43/48 wins) and **+16.51%** at T=1 (38/48 wins). In the same audit the 73 prompts gave +11.88% and +17.46%. Against the 2026-12-09 Frankengine the greedy held-out lead was **+6.46%** (95% CI +3.2 to +9.8). The audit's T=1 held-out pairing used a single seed, 17.

| Category | 73 prompts, T=0 | Held out, T=0 | 73 prompts, T=1 | Held out, T=1 |
| --- | ---: | ---: | ---: | ---: |
| Tool use | +10.2% | +7.8% | +19.1% | +18.6% |
| Code | +12.5% | +9.3% | +18.3% | +16.9% |
| Long context | +4.3% | +3.5% | +12.4% | +12.6% |
| Multilingual | +17.5% | +14.0% | +14.9% | +14.1% |
| Prose | +11.2% | +13.2% | +22.1% | +22.1% |
| Structured | +16.2% | +12.2% | +13.8% | +13.2% |
| All | +11.9% | +10.4% | +17.5% | +16.5% |

Changes are against Frankengine FP8 7c263df in the audit's pairings. A category has only 6 to 15 prompts, so single categories vary widely.

The existing scripts can run the set. `scripts/interleave` passes its remaining options to the pinned speedbench client, which accepts `--prompts`. These are the audit's commands, with `launcher` as in [the recipe below](#single-stream-and-document-tests).

```bash
GB10_CAP=65536 GB10_MONITOR="$RESULTS/heldout-t0.csv" \
  scripts/gpu-run scripts/interleave heldout-t0 "$launcher" inkling-2-mini \
  --prompts measurements/heldout-v1.json
GB10_CAP=65536 GB10_MONITOR="$RESULTS/heldout-t1.csv" \
  scripts/gpu-run scripts/interleave heldout-t1 "$launcher" inkling-2-mini \
  --prompts measurements/heldout-v1.json --temperature 1 --seeds 17
```

Each run writes the paired JSON, `audit.json` and the `speedbench compare` verdict. `tools/results.py` has no table for the held-out set yet, and no held-out CSV is published here. The audit's records stay with the audit.

### What arrives in 256 tokens?

Every rate above measures committed model tokens, including reasoning. The budget stops many responses before the first content character. The following check counts a request when speedbench recorded at least one content character or a tool call. A partial answer can qualify.

| Temperature | Overfitting with output | Frank FP8 with output | Both | Overfitting / Frank tok/s on those pairs | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 46/73 | 45/73 | 40 | 94.17 / 84.14 | 39 |
| 1 | 133/219 | 136/219 | 114 | 87.24 / 74.45 | 105 |

The last two columns condition on output, so they are descriptive. They still measure the whole stream, including thinking. They say little about time to a finished answer. The chat client allows 4,096 new tokens by default.

A 28 ms first token is often a **reasoning** fragment. For each request we also timed the first SSE event with a content character or a tool-call delta, from the client send time. The first two columns below use only pairs where both servers produced such an event. The last two count **all** requests with such an event within one second, including those whose responses ended before the token ceiling.

| Temperature | First content or tool, median overfitting / Frank | Earlier on overfitting | Overfitting by 1 s | Frank by 1 s |
| --- | ---: | ---: | ---: | ---: |
| 0 | 1.022 / 1.429 s | 31/40 | 20/73 | 15/73 |
| 1 | 1.155 / 1.602 s | 88/114 | 54/219 | 30/219 |

The answers can differ in length and amount of thinking. An early tool delta may have no arguments yet. These clocks say when the client can start showing something besides reasoning.

We can also ignore token boundaries within bursts and time client send to the **last nonempty event**. Among pairs that both generated 256 IDs, the medians at T=1 were 2.990 s on overfitting against 3.627 s on Frank (overfitting earlier in 179/199). At T=0 they were 2.861 s against 3.161 s (61/68). This includes first-event time and excludes the separate prime and final HTTP teardown. Equal output counts can still mean very different answers.

The stream arrives in bursts. At temperature 1 the median longest gap **within a response** was 56.77 ms on overfitting and 51.79 ms on Frank. At temperature zero these were 59.65 and 52.31 ms. A different measure asks how long a reader arriving at a random moment during the stream would wait for the next event. Its median across requests at temperature 1 was 16.55 ms on overfitting and 17.56 ms on Frank. See the [event definitions](../measurements/README.md#stream-arrivals).

In a separate [standalone run](../measurements/standalone.csv) with the full 1,048,576-token allocation, the overfitting worker at T=0 achieved **93.08 tok/s** over 73 requests, with a 28.26 ms median primed first token and 30/30 guard items. Here speedbench had actual completion counts for the first and last events. It timed only tokens between those counts. Use the paired numbers above when comparing to Frank. On 2026-12-20 the final build, at the same allocation, gave 96.74 tok/s with a 26.5 ms median primed first token and 30/30 guard items, and its 73 texts were identical to those of the audit's single-service run of 2026-12-18 (93.44 tok/s, `GB10_BRIDGE=2`); see the [validation table](#the-build-of-2026-12-20).

The intervals come from `speedbench compare`, paired within a single launch session per arm. Temperature, outputs, warmup, cache hits and background traffic matter. We ran an earlier pilot on these same prompts. This is a fixed public test set, with no claim of generalization to a new domain. [Request times](../measurements/paired-greedy.csv) include the losses. Step counters can have different sources across services and were not used to rank them.

**The overfitting target is lossy.** Both Frank FP8 and this profile trade accuracy for speed in different ways. The development control with the original target weights and BF16 KV lost against Frank exact. See [the profiles](SETTINGS.md#profiles) and [numerical controls](../measurements/README.md#reading-the-numerical-controls).

### gr8 bit225 on this machine

We ran the two services together in the pinned gr8 container. Both have a context limit of 16,384 for this test. gr8 keeps eight slots and we use a single stream. Speedbench alternates arms and primes each before the measured request. Both report cumulative counts, so we use the tokens after the first burst through the last burst. Each guard score was 30/30. No temperature holds were observed.

| 73 greedy questions | GB10 overfitting | gr8 bit225 |
| --- | ---: | ---: |
| [Geometric mean tok/s](../measurements/paired-bit225.csv) | 83.90 | **89.96** |
| Both at 256 IDs, 69 pairs | 82.96 | 88.96 |
| Median first event | 30.62 ms | 116.51 ms |
| Median first content or tool, 37 common pairs | 1.211 s | 1.166 s |

Overfitting won 17/73 and **lost 6.73%** on average (paired 95% CI −9.28% to −4.12%). The [audit's repeat](#the-audit-repeated-both-pairings) of this pairing won. The first event is often reasoning. Only 45 and 40 replies respectively reached a content or tool event. Among the 69 equal-length pairs, send to last event took a median 3.172 s against 3.045 s. Overfitting reached it sooner on 23.

The worker binary was identical to the one in the separate launch below. Its inputs and hit counts matched on all 73 prompts. Only 2/73 response hashes matched between the two overfitting runs. The [resolved library files](../measurements/libraries.csv) include CUDA runtime 13.0.88 and cuBLAS 13.0.2.14 in the container. The host uses CUDA runtime 13.0.96 and cuBLAS 13.1.1.3. The [worker counters](../measurements/launches.csv) give 6,712 rounds and 218.15 s after the first bursts here against 6,602 rounds and 196.57 s in the solo run. The separate paired run with Frank matched all 73 solo hashes with 6,602 rounds and 194.96 s. Capacity, service residency and library versions all differ between these experiments. Do not use one as an estimate of the other.

#### Change the math libraries for one arm

We repeated the pair. This time only the GB10 process used the host's `libcublas.so.13` and `libcublasLt.so.13`, both build 13.1.1.3. We checked the loaded files in its process map. Both services still used the container's CUDA runtime. Same binaries, context limits, question order and per-event clocks. Each guard passed 30/30. No thermal holds were recorded.

| 73 greedy questions | GB10 overfitting, host cuBLAS | gr8 bit225 |
| --- | ---: | ---: |
| [Geometric mean tok/s](../measurements/paired-bit225-host.csv) | **92.72** | 89.55 |
| Both at 256 IDs, 68 pairs | 91.78 | 89.09 |
| Median first event | 27.99 ms | 116.57 ms |
| Median first content or tool, 39 common pairs | 1.040 s | 1.186 s |

Overfitting won 48/73. The geometric mean difference in this session was **+3.53%** (paired 95% CI +0.72% to +6.43%). The first content or tool event came earlier in 26 of 39 pairs with output from both. For the 68 pairs that reached the token cap, overfitting reached the last event sooner in 52 and the medians were 2.889 and 3.047 s. The median longest gap between events still favored gr8 at 37.77 vs 60.23 ms.

The GB10 responses with the mounted libraries matched **all 73 solo response hashes**. Its counters returned to 6,602 rounds and 197.41 s. Worker time per round fell from 32.50 to 29.90 ms across these two paired sessions, while the number of rounds changed by 1.64%. We first read this as pointing to the library choice. The audit's repeat below does not support that reading. The interval applies to the arm difference within the second session. It cannot isolate a cross-launch library effect. Even the unchanged gr8 arm matched only 59/73 of its own response hashes between launches. For overfitting that number was 2/73. In the second session the client's four repeated sentinel questions gave 3/4 identical outputs for gr8 and 4/4 for overfitting. Both scored 4/4 in the first session. Sentinels are separate from the 73 timed prompts.

#### The audit repeated both pairings

The independent audit (2026-12-18/19, same GB10) repeated both container pairings with the rebuilt engine and the same mount method.

| 73 greedy questions | GB10 overfitting | gr8 bit225 | Change and 95% CI |
| --- | ---: | ---: | ---: |
| Host cuBLAS for the GB10 worker | **93.61** | 89.18 | +4.97% [+2.3, +7.7] |
| Container's bundled libraries for both | **92.06** | 89.01 | +3.43% [+0.7, +6.3] |

With the bundled libraries this engine won. Its 73 outputs were byte-identical to the losing development run above, at 29.6 ms per round instead of 32.5 ms. The development run was about one tenth slower throughout. The win does not depend on the library swap. The math library does not explain the loss of 83.90 vs 89.96, and its cause is unknown. We keep the losing run and its CSV unchanged. gr8 kept its bundled cuBLAS 13.0.2.14 in every pairing. Nobody tried the same swap on its side.

### Independent launches

The [KindlingAI gr8 bit225 recipe](https://github.com/knapcio/inkling-2-mini-spark-bench/blob/0ba283c49e146872b513db8dfd80435696059c0b/recipes/kindlingai-gr8-bit225.md) is another useful comparison. It uses a different quantization of the model and bundles its drafter. The following are **our measurements** on the same GB10, one service at a time. They use the same 73 prompts and maximum output length at temperature zero. All 73 input lengths agree.

| Service | Allocation in tokens | Rate, geometric mean | Median primed first token | Guard |
| --- | ---: | ---: | ---: | ---: |
| [gr8 bit225](../measurements/bit225.csv) | 147,456 per slot | 89.48 | 116.70 ms | 30/30 |
| [GB10 overfitting](../measurements/standalone.csv) | 1,048,576 | 93.08 | 28.26 ms | 30/30 |

Both servers reported the token counts at both ends of each interval. The speed difference is +4.03%. The cross-session estimate from `speedbench compare` **assumes** 1% standard deviation across launches and gives a conditional 95% interval of +0.23% to +7.97%. With 2% instead, the interval spans −2.10% to +10.53%. One run per service cannot determine that variation.

The gr8 run spent about 1.63 s in two host cooling holds during this suite. GB10 overfitting had none. The main result includes those waits. As a sensitivity check, excluding the two possibly affected jobs from both runs gives 92.72 against 89.34 tok/s, a 3.78% difference. `tools/pause_audit.py` brackets complete speedbench jobs, including the prime, from the rounded wall-clock origin through the start of the next job. These brackets are conservative. No duration has been subtracted from an individual request.

We also ran the [SGLang cookbook](#two-framework-controls) configuration with the original weights and DSpark on this GB10. With the same limit, effort and single-stream client, the [73 timed requests](../measurements/sglang.csv) gave **39.71 tok/s**, 187.39 ms median primed TTFT and 30/30 guard items. Overfitting at 93.08 was 2.34 times as fast on these separate launches. Both had 73 valid exact-boundary timings and no temperature holds.

SGLang reported 40 input IDs on `multilingual-08` where overfitting reported 45. Excluding that prompt gives 39.94 vs 93.31 tok/s. Restricting further to the 67 pairs where both reached 256 IDs gives 39.29 vs 92.38. The median times from sending the primed request until the last nonempty event on that subset were 6.737 s vs 2.875 s. Equal input lengths alone do not establish matching token IDs. SGLang logged a context length of 1,048,576 and a total token pool of 482,304. We exercised only short prompts on that service.

The [vLLM + DFlash2 recipe](#two-framework-controls) delivered [**51.80 tok/s**](../measurements/vllm.csv) with a 166.47 ms median first event and 30/30 on the guard. It ran with a 262,144-token limit. As with SGLang, all 73 timings used exact event counts and there were no thermal holds. Reported prompt lengths matched overfitting on every question. Overfitting led on all 73 at 1.80 times the geometric mean rate.

Both vLLM and overfitting completed 256 tokens on the same 64 questions. Within that subset the geometric means were 51.30 and 92.70 tok/s. Median time from send to last event was 5.248 and 2.851 s respectively. All of these framework comparisons use the same prompt suite, but each service handles its own chat formatting, proposal parameters, cache and sampling. They do not isolate the contribution of one CUDA kernel or predict performance under concurrent load.

#### When the first text arrives

A client can receive a long sequence of reasoning events before any text it would show by default. For each launch below, count all 73 jobs, including those with no output in the indicated channel before the 256-token cap. The last column conditions on the **same 31 prompts** where all four services returned content and reported the same prompt length.

| Service | Any content within the cap | Content within 1 s | Median first content, common 31 |
| --- | ---: | ---: | ---: |
| GB10 overfitting | 43 | 17 | 1.030 s |
| gr8 bit225 | 37 | 10 | 1.189 s |
| vLLM + DFlash2 | 37 | 4 | 1.983 s |
| SGLang + DSpark | 42 | 2 | 3.301 s |

If the application can use a tool event as well, 35 prompts qualify. Their medians in the same order are 0.942, 1.168, 1.948 and 3.146 s. Across all 73 jobs the corresponding counts reaching either channel within one second are 20, 11, 6 and 3. A tool event can be an incomplete argument. The restricted medians describe relatively short reasoning paths. They are not estimates for all 73 requests. The tests above were separate launches, including the gr8 pauses.

## Two questions about the same document

We ran the unmodified speedbench `longctx` client on the overfitting service with a 196,608-token allocation. Each size has two different documents, one initial request and one new question per document. The nominal 8K case asks for four output IDs. Only the other two sizes measure decode, at temperature 0 with low effort and 256 output tokens. These are independent launches.

| Automatic calibration | Median input IDs | Cold TTFT | Follow-up TTFT | Geometric mean decode |
| ---: | ---: | ---: | ---: | ---: |
| 8K | 8,144 | 1.885 s | 0.148 s | — |
| 32K | 32,705 | 7.803 s | 0.147 s | 84.12 tok/s |
| 128K | 130,924 | 42.519 s | 0.185 s | 73.72 tok/s |

For orientation, the [public results](https://github.com/knapcio/inkling-2-mini-spark-bench/tree/0ba283c49e146872b513db8dfd80435696059c0b#full-results) list 81.6 and 58.8 tok/s for Frankengine TP=1 FP8 at 32K and 128K. We saw considerable variation with input. Both calibrations produced 3.2752 characters/token. The client could refine the document length via `/tokenize` on GB10 overfitting. On Frank the client used chat usage for calibration and took its first length estimate. At 32K and 128K those documents were about 13% longer. A cold request here starts without matching model KV. The sizing calls can already have primed CPU tokenization. The exact event counts above also differ from the first-token convention used for Frank.

We then **replayed Frank's actual inputs**, using the same generator, salt and calibration counts. All 12 reported lengths matched. The two columns in each cell below are **overfitting / Frank FP8**. The second question replaces the first at the end of the same long user message. Both clients used total output tokens minus one for decode. The last column averages the sum of both entire request times per document, from send through stream termination. It includes document ingestion and excludes client idle time, model loading and warmup.

| Median initial input | Cold TTFT (s) | Follow-up TTFT (s) | Decode (tok/s) | Time for both requests (s) |
| ---: | ---: | ---: | ---: | ---: |
| 9,188 | 2.196 / 1.899 | 0.151 / 1.900 | — | 2.39 / 3.80 |
| 37,082 | 9.122 / 7.658 | 0.162 / 7.674 | 80.56 / **97.09** | 15.74 / 20.64 |
| 147,600.5 | 50.797 / 37.245 | 0.181 / 37.329 | **70.30** / 61.22 | 58.30 / 82.93 |

Frank served the initial question faster at all three sizes and decoded faster at the middle size. With the second question, total waiting time fell by **23.7%** at the middle size and **29.7%** at the largest. On these prompts Frank reported zero cached tokens. Its [persistent prefix cache](https://github.com/Alexintosh/Frankengine/tree/7c263dfca8f3bcfe43e9830b0e7fd5b8804c324e) can use other prompt structures. A follow-up here asks about the same text without supplying the first answer. Both arms emitted 256 IDs on every decode trial.

Only four rates contribute at each measured size. The [request records](../measurements/longctx.csv) and the [reconstruction procedure](#single-stream-and-document-tests) are more useful than a ranking from these small samples. One 0.48 s watchdog pause occurred during the large replay, between the previous response and the HTTP headers of the second cold request. The clocks include it. The standalone overfitting launch and the Frank launch logged no pauses.

### Fourteen questions per document

We ran a second HTTP experiment with four 32K documents and three 128K documents. Each arm saw the same 98 input strings, low reasoning effort and the same order of questions. Both servers stayed resident. We alternated the leading arm at every question. Each first question went to Frank first. Neither arm had seen the new document in that session. Every subsequent request sent the same document with a different question, omitting previous answers.

The first six questions on each document came from the speedbench document set at T=0. The other eight came from the mixed workload below at T=1. Both arms hit the 256-ID limit in **all 98 pairs**. Every response contained reasoning. Just 9 on overfitting and 8 on Frank included any content characters, all at T=1. Seven pairs had content on both sides. The times below measure the wait for a fixed number of tokens, including thinking. None measures a naturally finished answer. The temperature rows also differ in task mix and cache state. They cannot isolate the effect of sampling.

The entries are **overfitting / Frank FP8**. Decode uses the same first-event convention as the short paired test. “By document” gives the minimum and maximum geometric mean gain among documents of the specified size. Follow-up TTFT is the median excluding the first question.

| Document | T | Overfitting wins | Overfitting / Frank tok/s | Change | By document | Follow-up TTFT (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 0 | 12/24 | 81.10 / 83.77 | −3.18% | −6.7% to +2.3% | 0.149 / 7.212 |
| 32,768 | 1 | 21/32 | 80.89 / 76.12 | +6.26% | +1.9% to +10.7% | 0.156 / 7.231 |
| 131,072 | 0 | 17/18 | 72.73 / 62.83 | +15.76% | +10.5% to +19.3% | 0.176 / 37.024 |
| 131,072 | 1 | 24/24 | 71.67 / 59.60 | +20.26% | +17.8% to +23.2% | 0.183 / 35.490 |

**How long does the reader wait?** The first column of times below is median time to the first streamed token on question one. Each remaining column is mean cumulative request time per document, from client send through stream termination, excluding any time spent on the other server or idle between questions.

| Document | Cold TTFT (s) | One request (s) | Two requests (s) | Fourteen requests (s) |
| ---: | ---: | ---: | ---: | ---: |
| 32,768 | 9.100 / 7.361 | 11.89 / 10.09 | 15.31 / 20.79 | 55.29 / 148.42 |
| 131,072 | 43.675 / 35.811 | 50.17 / 39.91 | 54.27 / 80.74 | 99.22 / 566.88 |

Frank finished the first request sooner on every document. Overfitting finished the first two together sooner on all seven, using 26.35% less time at 32K and 32.78% less at 128K. Overfitting reported 32,708 or 131,012 cached tokens on follow-ups. The reference reported zero cached tokens throughout. These wall times are specific to a question **inside the same user message** as the document. The difference in repeated ingestion dominates at 128K.

#### Effect of cooling

All times include any watchdog holds. The first launch (one document of each size) paused the host process group 305 times, about 483 s in total at a 75 °C threshold. The two confirmation launches used new documents and 79 °C. At 32K we saw 48 pauses totaling about 58 s and at 128K we saw 261 totaling about 439 s. A host pause can overlap queued GPU work. It is unsafe to subtract its duration from a request.

The [timing audit](../measurements/document-holds.csv) uses server timestamps and the serial ordering of the [paired requests](../measurements/documents.csv) to bracket each decode interval. Below, exclude both sides when a hold could touch either decode interval, allowing the indicated slack for clock uncertainty. Pool the retained pairs at each size and temperature.

| Document | T | Retained at 50 ms | Change | Retained at 200 ms | Change |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 32,768 | 0 | 23/24 | −3.34% | 12/24 | +3.24% |
| 32,768 | 1 | 29/32 | +5.01% | 16/32 | +2.85% |
| 131,072 | 0 | 17/18 | +16.39% | 5/18 | +19.24% |
| 131,072 | 1 | 24/24 | +20.26% | 8/24 | +13.91% |

The sign changes for greedy 32K. The other three comparisons retain their direction, with few pairs left at 128K under the larger allowance. Filtering changes the mix of questions. These checks cannot correct for thermal clock changes or give independent samples of new workloads. In particular, the full request times above still reflect all the cooling during prompt processing.

### Against the current Frankengine on documents

The independent audit (2026-12-18/19, same GB10) repeated the document test against the 2026-12-09 Frankengine on two of the archived documents, 28 questions in all. It aligned pauses with server timestamps and temperature records.

Reading a new 32K document, the first token arrived after **7.9 s** here against **4.9 s** on the newer Frankengine. Neither arm hit a thermal pause. The older Frankengine took about 6.9 s. At 128K it was 45.1 s here against 27.8 s, but most pauses fell on the Frankengine side, so the real gap may be larger. From the second question on, this engine reused its cache and the first token arrived in under 0.2 s. At 32K its cumulative time was lower from the second question. Frankengine did not hit its cache with this request format. The gap on a new document grew with the newer Frankengine.

During the answers at 32K, generation against the newer Frankengine was −6.0% greedy and +4.6% sampled. Each group had only 6 to 8 questions, so neither difference is reliable. At 128K the audit measured +17.4% greedy and +24.4% sampled, but 11 of Frankengine's 14 requests met a thermal pause and none of this engine's did. How much that inflates the lead is unknown.

## First replies on a resident document

This experiment uses the task mix and single-session design of the 5090 project with our own documents and prompts. Temperature 1, seeds 17, 29 and 43, low effort, eight types of English text and a 256-token completion in each trial. The document generator, input token IDs and question lengths match. Both workers reset to the end of the document **before every question**, including a change of seed. Only the document can be shared across trials. A reply can still propose text from its own history. The two tables below measured the development worker described under [reproducing the experiments](#reproducing-the-experiments), with `GB10_BRIDGE=2`.

| Document tokens | Port tok/s | GB10 tok/s | Gain | Median first token, port / GB10 | Mean 256 tokens, port / GB10 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 59.90 | **87.08** | +45.38% | 98.0 / 93.9 ms | 4.36 / 3.02 s |
| 32,768 | 56.81 | **80.47** | +41.66% | 104.0 / 99.0 ms | 4.60 / 3.27 s |
| 131,072 | 51.06 | **72.45** | +41.89% | 112.4 / 109.6 ms | 5.11 / 3.63 s |
| 245,760 | 42.67 | **61.41** | +43.93% | 121.7 / 118.7 ms | 6.11 / 4.27 s |
| 1,046,000 | 22.37 | **37.22** | +66.42% | 191.7 / 185.1 ms | 11.61 / 7.04 s |

The timer starts after restoring the in-memory checkpoint and before sending the question. For each reply the client records arrival of the first and last token IDs over the pipe, including control tokens and thinking. The rate is 255 divided by that interval. Each row is the harmonic mean of 24 rates. The mean 256-token time adds first-token time back to that interval. The speed result measures **committed tokens**, not draft attempts or visible words. The runs were separate, not interleaved. The port has its own kernels, precision choices and draft policy. This comparison measures the complete configurations.

| Task | 4K | 32K | 128K | 240K | 1.046M |
| --- | ---: | ---: | ---: | ---: | ---: |
| Chat | 75.8 | 70.8 | 61.6 | 56.2 | 32.2 |
| Prose | 83.9 | 81.2 | 67.1 | 57.5 | 35.9 |
| Code | 80.3 | 74.4 | 89.5 | 60.7 | 35.1 |
| Summarize | 82.3 | 74.1 | 67.5 | 57.7 | 30.2 |
| Reasoning | 82.4 | 84.9 | 74.7 | 65.3 | 42.5 |
| Quote | 103.9 | 93.8 | 77.8 | 66.2 | 42.9 |
| Extract | 94.0 | 76.8 | 69.1 | 63.5 | 39.2 |
| Edit | 102.4 | 94.4 | 79.3 | 66.0 | 45.3 |

**How many answers started?** At least one ordinary text ID had arrived in 15/120 overfitting and 13/120 port responses. One additional overfitting response stopped at the channel marker itself. Of 30,720 emitted IDs per worker, 2,159 on overfitting and 1,825 on the port belonged to the text channel. The rest were thinking and control IDs. Neither side emitted an end-of-turn token within this particular budget. Use the table for model throughput, and the separate long-budget runs to assess answer latency.

The overfitting worker delivered the **first** token sooner in 95/120 pairs and token **256** sooner in 120/120. The narrowest observed gap to token 256 was 80 ms on the 32K quotation task, seed 29. At 1,046,000 the 24 overfitting rates ranged from 29.57 to 51.35 tok/s. Median time to token 256 was 7.17 s and the 22nd fastest request took 8.35 s. This counts a question on an already resident document, even if the answer is still thinking when the test stops.

The [per-question data](../measurements/first-replies.csv) include total draft and verification milliseconds. Document hashes and input lengths were checked before comparison. The older reference log did not store the question ID arrays. We regenerated them with its driver at `b6802e7` and the measured tokenizer, checked equality with the overfitting run and verified all 120 reference lengths. The current driver saves the arrays.

### The question read, `GB10_BRIDGE`

`GB10_BRIDGE` selects how a question of up to 256 IDs reads the older history after a long document ([settings](SETTINGS.md#distant-history)). With 1, now the default of every profile, the question reads canonical FP8 rows. With 2, the earlier overfitting default, it read the packed view too. The independent audit (2026-12-18/19, same GB10) found time per round and time to first token unchanged with 1. At 1,046K tokens a round took about 86 ms with either setting, against 119 ms with the packed view turned off entirely. The first reply after loading a million-token document took about 0.1 s longer. That delay was the packed view being built inside the first reply. It was then moved to checkpoint save (on `mount` or `base`) under every setting: after mounting the 1,046,000-token image the first reply's time to first token fell from 616 ms to 479 ms (470 ms with `GB10_BRIDGE=2`), while the mount itself stayed within its run-to-run spread of 7.2 to 7.6 s (one run each, seed 17). The audit did not measure reading a longer question separately. These were packed-view builds. In the current default generation reads the far view, which is built at the same points (0.34 s at 1,046,000), and the packed view is reserved only for `GB10_BRIDGE=2` or the census. Set `GB10_BRIDGE=2` to repeat the earlier measurements. See [long lookups](QUALITY.md#missing-numbers-in-long-logs) for the accuracy difference.

### After the long-session changes

On 2026-12-19 three changes followed the audit: the [distant-tile screen](OPTIMIZATIONS.md#screening-distant-tiles) for verification rounds (`GB10_SCREEN_SKIP=12` in overfitting), the [fill kernel at higher occupancy](OPTIMIZATIONS.md#reading-the-document) and the packed view built at checkpoint save. `GB10_BRIDGE=1` from the audit is included. Before is commit `98e1b7a` built unchanged on the same GB10. Both builds answered from the same resident images with the questions, seeds and limits of the table above. Each run is a fresh process behind the GPU lock. No run had a thermal pause.

| Document tokens | Seeds | tok/s before | tok/s after | Verify ms per round before / after | Committed per round before / after | Identical replies |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 17, 29, 43 | 87.14 | 87.76 | 31.98 / 31.80 | 3.037 / 3.037 | 24/24 |
| 32,768 | 17, 29, 43 | 80.49 | 78.74 | 33.92 / 33.72 | 2.962 / 2.880 | 0/24 |
| 32,768 | 5, 7, 11, 13, 19, 23 | 82.03 | 79.70 | 34.39 / 33.91 | 3.053 / 2.930 | 0/48 |
| 131,072 | 17, 29, 43 | 72.88 | 69.85 | 40.14 / 38.58 | 3.138 / 2.895 | 0/24 |
| 131,072 | 5, 7, 11, 13, 19, 23 | 69.73 | 72.02 | 39.21 / 39.03 | 2.936 / 3.019 | 0/48 |
| 245,760 | 17, 29, 43 | 61.76 | 64.51 | 45.19 / 44.37 | 2.974 / 3.052 | 0/24 |
| 1,046,000 | 17, 29, 43 | 37.72, 37.42 | **40.68** | 82.05, 82.67 / **73.52** | 3.206 / 3.113 | 0/24 |

A round became 0.6 to 3.9% shorter from 32,768 to 245,760 and 10.7% shorter at 1,046,000, where the rate rose by 8.3%. Speedbench and InkQC were not repeated for these changes; the final build, which keeps them, ran both ([below](#the-build-of-2026-12-20)). Every speedbench prompt ends below the threshold of the screen (the longest has 4,930 tokens). Ten of the 295 InkQC questions are longer.

The screen acts once a distant tile exists, which is from position 18,432 with the default 16,384-token hot window. A session below that runs the previous kernels and the 4,096 replies are token-identical. Above it the attended values differ in the last bits or more, the sampled replies diverge from the first changed draw, and each arm becomes a different sample of texts. With 24 replies the tokens committed per round then differ by several percent in either direction, which is more than the change in round time at the three middle lengths. The six-seed rows repeat 32,768 and 131,072 with 48 replies per arm. At 131,072 the sign reversed. At 32,768 it did not: the new executable gave 79.70 tok/s with the screen and 81.97 with `GB10_SCREEN_SKIP=0` (3.024 committed per round, 34.06 ms), against 82.03 before. Over both seed sets the screen committed 2.913 tokens per round there and the unscreened runs 3.02. Between two seed sets of one build the same figure moved by 0.05 to 0.20 in this table, so that gap of 0.11 lies inside the spread. Only 15,360 positions are distant at that length and a round is at most 1.4% shorter, so the screen has little to gain there, and these runs do not settle whether it costs a few percent of committed tokens. Use verification time per round to compare the kernels and the rate at 1,046,000 for the effect on a long session: a second run of the screen alone on the earlier build gave 40.88 tok/s there with 3.183 committed per round ([the screen's own runs](../measurements/screen.csv)).

The median first token at 1,046,000 moved from 181 and 183 ms to 188 ms. The question is now read from canonical rows (`GB10_BRIDGE=1`). The first reply after the mount took 476 ms against 480 ms.

Reading the last 62,960 tokens up to 1,046,000 took 84.0 s with the final build against 125.7 and 126.1 s before, including 13 one-second cooling pauses. The image it wrote has the SHA-256 of the unmodified engine's image, `3d039141…9fdf5`. [The fill runs](../measurements/fill-skip.csv) cover the whole read. [The first-reply rows](../measurements/long-session.csv) list every run above with its engine digest.

To repeat one length on a resident image:

```bash
scripts/first-replies after-1m --image-dir IMAGES --resume 1046000 --sizes 1046000
GB10_SCREEN_SKIP=0 scripts/first-replies screen-off-1m --image-dir IMAGES --resume 1046000 --sizes 1046000
```

### The build of 2026-12-20

The final build adds three changes to the build above: the [far view](OPTIMIZATIONS.md#a-rotated-bit-plane-view-of-distant-tiles) of distant tiles (`GB10_FAR=1`), the exact [scheduling of the verification graph](OPTIMIZATIONS.md#scheduling-the-verification-graph) and the [cutoffs at long context](OPTIMIZATIONS.md#cutoffs-at-long-context) (`GB10_FLOOR=0.26`, `GB10_SIXTH=0.50`). The runs `fin2-4096`, `fin2-245760`, `fin2-966000` and `fin2-1046000` used the overfitting profile at development commit `fca13d0` (engine `c7529db221a1bf2a`; the development history was squashed, so `fca13d0` and `c0b4403` below are not commits of this repository), the resident images and the questions, seeds and limits of the tables above. Each run is a fresh process behind the GPU lock. No run had a thermal pause.

| Document tokens | tok/s | Rounds | Committed per round | Rows per round | Verify ms per round | Draft ms per round | Median first token | First reply after mount |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | **90.61** | 2,015 | 3.037 | 4.46 | 30.68 | 2.84 | 93.5 ms | 361.1 ms |
| 245,760 | **70.73** | 1,968 | 3.110 | 5.12 | 41.01 | 2.96 | 118.5 ms | 380.9 ms |
| 966,000 | **54.50** | 1,984 | 3.085 | 4.89 | 53.57 | 3.03 | 179.3 ms | 580.7 ms |
| 1,046,000 | **52.02** | 2,027 | 3.019 | 4.82 | 55.05 | 2.99 | 187.4 ms | 577.1 ms |

Every reply has 256 IDs, so the rate over all 24 replies equals the harmonic mean of the eight per-kind rates:

| Task | 4,096 | 245,760 | 966,000 | 1,046,000 |
| --- | ---: | ---: | ---: | ---: |
| Chat | 78.8 | 60.9 | 54.2 | 49.7 |
| Prose | 87.4 | 69.7 | 53.9 | 50.1 |
| Code | 83.6 | 70.5 | 54.4 | 51.2 |
| Summarize | 85.8 | 61.9 | 44.1 | 42.9 |
| Reasoning | 85.8 | 78.9 | 57.8 | 59.0 |
| Quote | 108.1 | 72.9 | 62.0 | 60.4 |
| Extract | 97.7 | 69.5 | 49.4 | 48.9 |
| Edit | 106.6 | 89.2 | 66.4 | 59.1 |

Three, six, four and one of the 24 replies reached the text channel at the four lengths. None ended its turn within 256 IDs. The median first token is the worker's time for a question on the resident document, the 13th of the 24 values.

Against the build of 2026-12-19 (the `after` rows above, and `base-966k` from [the far view's runs](../measurements/far.csv) for 966,000):

| Document tokens | tok/s 12-19 / 12-20 | Change | Verify ms per round 12-19 / 12-20 | Committed per round 12-19 / 12-20 | Median first token 12-19 / 12-20 | Identical replies |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 87.76 / **90.61** | +3.2% | 31.80 / 30.68 | 3.037 / 3.037 | 93.5 / 93.5 ms | 24/24 |
| 245,760 | 64.51 / **70.73** | +9.6% | 44.37 / 41.01 | 3.052 / 3.110 | 118.3 / 118.5 ms | 0/24 |
| 966,000 | 42.22 / **54.50** | +29.1% | 71.49 / 53.57 | 3.145 / 3.085 | 181.0 / 179.3 ms | 0/24 |
| 1,046,000 | 40.68 / **52.02** | +27.9% | 73.52 / 55.05 | 3.113 / 3.019 | 188.5 / 187.4 ms | 0/24 |

A round took 3.5% less time at 4,096, 7.6% less at 245,760 and 25.1% less at both long lengths. At 4,096 neither the far view nor the cutoffs act and the 24 replies are token-identical to the earlier build, so that gain is the scheduling's alone. At 245,760 the cutoffs do not bind and the replies are token-identical to the far view's run before the scheduling merge (`sc-f24-245760`, 42.49 ms per round). At the two long lengths the replies differ, and committed tokens per round moved by −1.9% and −3.0%; 24 sampled replies move that figure by several percent in either direction (see the section above). The earlier build's 966,000 run had eight thermal pauses. The median first token moved by 1.7 ms or less.

The first set of these runs, `fin-*` (engine `018092112e7cf36d`), was taken while the sixth-row setting still had its first name, `GB10_STRIPE`, which the scan kernels also read for tile interleaving and switched off ([the collision](OPTIMIZATIONS.md#cutoffs-at-long-context)). The final runs gave the same token IDs in all 96 replies, the same rounds and committed tokens per round at every length, and verification times within 0.11 ms per round (55.05 against 54.94 ms at 1,046,000). The median first token fell from 225.1 to 187.4 ms at 1,046,000, from 207.2 to 179.3 ms at 966,000 and from 125.0 to 118.5 ms at 245,760, and was 93.4 against 93.5 ms at 4,096. The rename restored the first-token time and left the rate where it was. The `fin-*` runs are not published: their executable is not the final one and their first-token times include the loss.

[The per-reply rows](../measurements/final-replies.csv) and [the per-run rows](../measurements/final-runs.csv) carry the engine digest and an ID digest for every reply.

Validation of the final build:

| Check | Result | Records |
| --- | --- | --- |
| Replies at 4,096 against the 2026-12-19 build | 24/24 token-identical | `val-identity-fin2-4096-vs-kv-base-4096` |
| Replies before and after the rename, at 245,760, 966,000 and 1,046,000 | 24/24 token-identical at each length | `val-identity-fin2-*-vs-fin-*` |
| Attended output against the all-FP8 scan at 1,046,000, eight visits pooled ([census](OPTIMIZATIONS.md#a-rotated-bit-plane-view-of-distant-tiles)) | 2.45% for the far view against 6.12% for the screened packed view: ratio 0.399, worst visit 0.51, limits 1.02 and 1.10 | `val-final-census-1046000` |
| The same at 245,760 | 2.40% against 6.45%: ratio 0.372, worst visit 0.43 | `val-final-census-245760` |
| [Missing numbers](QUALITY.md#missing-numbers-in-long-logs), 400 direct questions on one 1,046,000 image, against the 2026-12-19 build on the same image | 215/400 against 214/400, discordant pairs 1 and 0, exact McNemar p = 1.000; 335 of 400 replies token-identical | `val-final-lookup-1046000` |
| The same on one 245,760 image, against an earlier run (`lookup-245k-b1`, 2026-12-19, `GB10_BRIDGE=1`, screen off) | 286/400 against 286/400, no discordant pair; 365 of 400 replies token-identical | `val-final-lookup-245760` |
| `scripts/check` on the device | exit status 0: the five CPU suites (18, 4, 8, 3 and 48 tests), the kernel tests, 11 live tests each with the bare worker, overfitting and fp8, the greedy screen (overfitting) and guard (fp8) with 0 mismatches in 672 positions each, and `tests/far.py` (1 test, 37.2 s) | `val-final-check` |
| Speedbench, 73 prompts at T=0, one service, capacity 1,048,576 | 73/73 texts identical to the build before the far view became the default (`val-main-speedbench`) and to the audit's run of 2026-12-18 (`solo-t0`), output digest `8f1dca85…53f7d`; guard 30/30, none truncated, no failed request; geometric mean 96.74 tok/s against 95.73, pooled 94.69 against 93.75; median 2.684 tokens and 29.46 ms per step, median first token 26.5 ms; repeated sentinel requests drifted by −0.33% | `val-final-speedbench` |
| [InkQC](QUALITY.md#fixed-inkqc-questions) seed 1, 65,536 slots | 285/295 (GSM8K 195/200, qeval 70/75, long context 20/20), 3 length finishes, no failed request; item digest `341bde518a20fe6c…` and all 295 answers identical item for item to the audit's seed-1 run (285 right and 10 wrong in both); client 1,239.3 s, lock held 1,246 s, 14 launcher pauses at 79 °C | `val-final-inkqc-seed1` |
| InkQC seeds 2 and 3, the same slots and item digest | 286/295 each (GSM8K 196/200, qeval 70/75, long context 20/20), 5 and 3 length finishes, no failed request; all 295 answers of each seed identical item for item to the earlier build's runs of the same seeds; client 1,282.1 and 1,220.6 s, lock held 1,289 and 1,231 s; the records do not count launcher pauses. With seed 1, 857/885 | `val-final-inkqc-seed2`, `val-final-inkqc-seed3` |
| Reading a 245,760-token document into a new session, capacity 262,144 | 83.518 s (2,942.6 tok/s), image written in 2.332 s, no launcher pause, peak 78 °C; the fill-kernel run of 2026-12-19 took 92.335 s with 9 pauses and a peak of 83 °C (`fill-new-246k-1` in [fill-skip.csv](../measurements/fill-skip.csv)) | `val-final-fill-245760` |
| Reading a 1,046,000-token document into a new session in one pass, default capacity | 841.156 s (14 min 1 s, 1,243.5 tok/s), image written in 8.139 s, 305 launcher pauses at 80 °C totalling 167.2 s, peak 84 °C; the image differs from the audit's | `val-final-fill-1046000` |
| The same two documents read by the shipped client (`chat/document.py` `prepare()`, 4,096-row groups) | 245,760 in 83.355 s, no pause, peak 77 °C; 1,046,000 in 911.212 s, 512 pauses totalling 264.5 s, peak 85 °C; both images byte-identical to the one-pass images | `val-final-reads` |
| A read with flushes at the audit's positions (4,096, 32,768, 131,072, 196,608 and 245,760), capacity 262,144, `GB10_BRIDGE=1` | all five images byte-identical to the audit's, which another build wrote at capacity 1,048,576 with `GB10_BRIDGE=2`; on its 245,760 image the 400 lookups scored 286/400, all 400 replies token-identical to `val-final-lookup-245760`. The benchmark images are reproducible with this build | `val-final-ckfill-245760`, `val-final-ckimg-lookup-245760` |
| `scripts/check --sanitizers` | with the measured build (`fca13d0`) exit status 13: memcheck, synccheck and racecheck zero errors; initcheck 1,576,188 errors on `test-attention`, the same as the previous build's test binary, all host-side copies in the test of bytes no kernel writes or reads ([details](QUALITY.md#device-instrumentation)); with the test corrected (`c0b4403`), exit status 0 and zero errors in all eight passes (Compute Sanitizer 2025.3.1.0) | `val-final-check`, `san-control-pre`, `san-fixed`, `san-fixed2` |
| Image of a 245,760-token read in one pass | byte-identical to the one the 2026-12-19 build wrote the same way (SHA-256 `1b3d68e8…54e84`, 4,151,048,264 bytes), so this round did not change the document read; both differ in 70.2% of their cache bytes from the audit's image that the benchmarks mount. The difference comes with where the two reads' groups start, not with the build, `GB10_BRIDGE` or the capacity ([details](SESSION.md#working-through-a-document)) | `val-final-fill-245760`, `val-base-fill-245760`, `val-final-reads` |
| Missing numbers on that single-read image, same build, capacity, 400 questions and scorer as on the audit image | **268/400** against 286/400: 234 right on both, 52 only on the audit image, 34 only on the single-read image, exact McNemar p = 0.066; 215 of 400 replies token-identical; mean question time 265 against 263 ms. The 2026-12-19 build on the same single-read image also scored 268/400, against its own 286/400 on the audit image: 267 right on both builds, 1 only on each, p = 1.0, 364 of 400 replies token-identical. So the 18-question difference comes with how the document was read and predates this round; seven reads of this document scored 255 to 290, and at 131,072 the client's image scored 19 more than the audit's, so the test does not resolve it ([details](QUALITY.md#missing-numbers-in-long-logs)) | `val-final-fillimg-lookup-245760`, `val-base-fillimg-lookup-245760` |
| [Missing numbers](QUALITY.md#missing-numbers-in-long-logs) at 131,072: the audit's image, the client's image and a `GB10_FAST_FILL=0` read, against stock vLLM without a drafter | 267, 286 and 275 against 264/400; exact McNemar p = 0.85, 0.059 and 0.32 | `val-final-auditimg-lookup-131072`, `val-final-clientimg-lookup-131072`, `val-final-xclientimg-lookup-131072`, `vllm-ref131` |
| The same three images at 245,760, against stock vLLM and stock SGLang | 286, 268 and 256 against 276 (vLLM) and 277 (SGLang); against vLLM p = 0.36, 0.48 and 0.062 | `val-final-lookup-245760`, `val-final-fillimg-lookup-245760`, `val-final-xclientimg-lookup-245760`, `vllm-power-245760`, `vllm-ref245`, `sglang-lookup245` |
| The same three images at 1,046,000 | 215, 205 and 208 against 224 (vLLM) and 213 (SGLang); against vLLM p = 0.31, 0.027 and 0.060, against SGLang 0.90, 0.38 and 0.61; the 2026-12-19 build on the client's image 206: 205 right with both builds, 1 only with the 2026-12-19 build, 264 of 400 replies token-identical | `val-final-lookup-1046000`, `val-final-fillimg-lookup-1046000`, `val-final-xclientimg-lookup-1046000`, `val-base-fillimg-lookup-1046000`, `vllm-power-1046000`, `sglang-lookup1046` |
| First replies on the one-pass images, 24 per length | 68.76 tok/s at 245,760 against 70.73 on the audit's image (verification 41.13 against 41.01 ms per round, 3.03 against 3.11 committed per round) and 52.90 at 1,046,000 against 52.02 (54.86 against 55.05 ms, 3.06 against 3.02); 0 of 24 replies token-identical at either length. The rate follows the committed tokens per round, not the image | `onepass-245760`, `onepass-1046000` |
| Speedbench of the 2026-12-19 build, the same day | geometric mean 92.99 tok/s against the final build's 96.74 (+4.0% for the final build), harmonic mean 91.80; 73/73 texts identical to the final build's, digest `8f1dca85…53f7d`; guard 30/30 | `val-base-speedbench` |
| [Codes at eight depths](QUALITY.md#random-codes-at-eight-depths), the 32 records and offsets of the published run | 32/32 exact, none truncated; median output IDs 109.5, 110.0, 109.5 and 111.0 at 32,768, 131,072, 245,760 and 1,046,000 | `val-final-needles`, [replies](../measurements/retrieval-final.csv) |

Replies allowed to run to 2,048 IDs (eight kinds, seed 17, T=1), against the 2026-12-19 build on the same images (`val-final-natural-*` and `val-base-natural-*`):

| Document tokens | Balanced tok/s 12-19 / 12-20 | Pooled tok/s 12-19 / 12-20 | Verify ms per round 12-19 / 12-20 | Committed per round 12-19 / 12-20 | Ended on their own 12-19 / 12-20 | Identical replies |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 97.8 / **101.8** | 100.25 / 104.35 | 34.49 / 33.02 | 3.727 / 3.727 | 4 / 4 of 8 | 8/8 |
| 1,046,000 | 41.4 / **54.5** | 41.94 / 54.80 | 74.77 / 56.43 | 3.259 / 3.249 | 1 / 3 of 8 | 0/8 |

Here the replies have different lengths, so the balanced rate, the harmonic mean of the per-kind rates, differs from the pooled rate. No reply ended in an error. Every reply that reached 2,048 IDs crossed two 1,024-position boundaries. The earlier build's 1,046,000 run had one thermal pause, the final runs none. At 1,046,000 the eight replies first differ between token 6 and token 41, as expected at T=1 once the distant reads change.


#### Other engines on the same prompts

The same document and question IDs, 256 IDs per reply at temperature 1, went to three other engines on the same GB10, one request in flight over HTTP. Each was started with a context of 1,048,576 tokens. Frankengine is the audit's build of [commit 21e4cc4](https://github.com/Alexintosh/Frankengine/tree/21e4cc48ce0a980d767215c9913c7407e30ee986) with its DFlash2 drafter and an FP8 cache. SGLang is the stock image `lmsysorg/sglang@sha256:efac853b…` with DSpark (8 draft tokens) and a BF16 cache. vLLM is the stock image `vllm/vllm-openai@sha256:c2dc759f…` with DFlash2 (7 draft tokens) and a BF16 cache. Their rate divides the tokens after the first by the client's interval from the first to the last streamed event, the quantity measured above but over HTTP instead of the pipe.

| Document tokens | Engine | Replies | tok/s | Median first token, document cached (replies) | Reading the document |
| ---: | --- | ---: | ---: | ---: | ---: |
| 4,096 | overfitting, final build | 24 | **90.61** | 93.5 ms (24) | 1.1 s |
| 4,096 | Frankengine 21e4cc4 | 24 | 76.00 | 164.0 ms (7) | 0.9 s |
| 4,096 | SGLang | 24 | 44.23 | 150.4 ms (23) | 2.2 s |
| 4,096 | vLLM | 24 | 42.50 | 139.5 ms (23) | 1.6 s |
| 245,760 | overfitting, final build | 24 | **70.73** | 118.5 ms (24) | 83.5 s |
| 245,760 | Frankengine 21e4cc4 | 24 | 45.93 | 454.6 ms (23) | 62.6 s |
| 245,760 | vLLM, three launches | 24 | 27.74 | 328.7 ms (21) | 153.5, 157.4 and 156.9 s |
| 245,760 | SGLang | 24 | 25.86 | 231.6 ms (24) | 153.5 s |
| 966,000 | overfitting, final build | 24 | **54.50** | 179.3 ms (24) | not measured |
| 966,000 | Frankengine 21e4cc4 | 8 | 20.51 | 512.6 ms (7) | 518.5 s |
| 966,000 | vLLM | 24 | 14.70 | 999.4 ms (8) | 1,238.0 s from 245,760 |
| 966,000 | SGLang | 24 | 11.83 | 761.4 ms (8) | 1,797.1 s from 245,760 to 965,888 |
| 1,046,000 | overfitting, final build | 24 | **52.02** | 187.4 ms (24) | 841.2 s |
| 1,046,000 | Frankengine 21e4cc4 | 8 | 19.45 | 545.8 ms (7) | 588.3 s |
| 1,046,000 | vLLM | 24 | 12.76 | 981.5 ms (8) | 200.2 s from 965,952 |
| 1,046,000 | SGLang | 24 | 11.13 | 840.8 ms (8) | 331.9 s from 965,888 to 1,045,888 |

With all eight kinds present the rate is also the harmonic mean over kinds. Frankengine's cells at 966,000 and 1,046,000 are one pass of eight replies (seed 17); every other cell has 24. The vLLM row at 245,760 pools three launches with the same command line (`vllm-s245a`, `vllm-s245b` and `vllm-long2`, seeds 17, 29 and 43, each with its own cold read); the first two alone gave 28.57 tok/s over 16 replies. This engine answers from a restored image; its read column is a read into a new session by the final build ([getting there](#getting-there)), not timed at 966,000. For the other engines it is the first-token time of a question on a cold cache, or the time of the document sent alone, extending what the cache held where a start is given. Their medians are on the client's clock over replies whose engine reported the document alone cached, and average the two middle values. At 4,096 Frankengine reported more than the document cached in 16 of its 23 cached replies (46.9 ms median over all 23). At the two long lengths vLLM and SGLang reported 16 tokens past the document cached in their second and third passes; over all 24 replies their medians were 670.2 and 764.1 ms for vLLM and 475.5 and 507.8 ms for SGLang. Three vLLM replies at 966,000 (seed 17) waited 2.14 to 2.17 s for the first token with 965,952 tokens cached; why was not established.

Whether a later question reads the document again depends on how each stock server reuses a document it has already read. vLLM hits its prefix cache in whole 64-token blocks and keeps only the end state of each request, so at 966,000 and 1,046,000, which are not multiples of 64, the document was sent alone first, cut where the questions start; every question then reused at least its whole blocks (965,952 and 1,045,952 tokens). SGLang resumes only on a 128-token grid, and at its default `--hybrid-cache-checkpoints-level 2` keeps one state per path. Started with `--hybrid-cache-checkpoints-level 3` and sent the document alone, cut on the grid (245,760, 965,888 and 1,045,888), it reused the document for every later question. A short test at 131,056 and 131,072 tokens confirmed each rule before the long runs (`vllm-reuse`, and `sglang-reuse2` and `sglang-reuse3` at the two levels). Frankengine needs no such step: its first question reads the document and the other seven reused 966,001 or 1,046,001 tokens. Only a first question on a cold cache read the document (the read times without a start); no later question read it again, and no pause fell inside a reply's decode, so neither enters the rates.

* Frankengine takes the document and the question as two chat messages, three prompt tokens more than the others, with reasoning effort 0.2. Its token count for the first streamed event is estimated. It has no 262,144-token limit: that is the default context of its single-machine (TP=1) launcher profile. Started with `--max-ctx 1048576 --max-model-len 1048576 --park-mb 20480`, the launch of every length here, it read both long documents and answered all eight questions at each to the 256-ID limit. Its server log names the drafter `target/dspark` for every reply from 245,760 on and `dflash2` at 4,096; the launch limits DFlash2 to 6,144 tokens of context (`--dflash2-max-ctx 6144`).
* SGLang has no per-request seed, since a seed turns off its fast sampling path, so its passes are independent samples. Its 4,096 row comes from a launch at the default checkpoint level; the level-3 launch was not run at 4,096.
* Reading the long document, in wall time with the launcher's watchdog running (pause at 79 °C, resume at 73 °C): Frankengine read it cold in 518.5 s at 966,000 and 588.3 s at 1,046,000 (114 and 133 launcher pauses). This engine reads 1,046,000 tokens in 841.2 s (305 pauses), so Frankengine reads a long document faster, 9.8 min against 14 min. vLLM read 245,760 tokens cold in 153.5 to 157.4 s (35 to 41 pauses), extended that to 966,000 in 1,238.0 s (331 pauses) and to 1,046,000 in 200.2 s (62 pauses); read cold, 1,046,000 tokens took 1,618.7 s (`vllm-long`, 391 pauses). SGLang read 245,760 tokens in 153.5 s (17 pauses), extended that to 965,888 in 1,797.1 s (358 pauses) and to 1,045,888 in 331.9 s (38 pauses); read cold, 965,888 tokens took 1,744.1 s (`sglang-long2`, 185 pauses) and 1,045,888 tokens 2,158.3 s (`sglang-lookup1046`). Why SGLang's extension to 965,888 took longer than its cold read of the same tokens was not established. A pause stopped the containerized servers' processes but did not idle the GPU: during the pauses of SGLang's 1,744.1 s read it drew 71.7 W at 96% utilisation (64.5 W and 91.5% outside them), and only 15 s of that read had utilisation under 10%. The read times include the pauses and are not corrected for them.
* The first holds on 2026-12-20 gave single replies at the long lengths. vLLM's second question at 1,046,000 and SGLang's at 966,000 read the document again from the start, for the reasons above, and SGLang's first long hold gave no reply because our harness sent the document before SGLang's start-up warmup had finished, so the warmup request timed out after 600 s and SGLang stopped its own server. The replies of those holds (`vllm-long`, `sglang-long2`, and `sglang-s245a` with three replies at 245,760) stay in [the baseline rows](../measurements/baselines.csv), marked as superseded, and the partial read of the first SGLang hold (`sglang-long`) is in [the read rows](../measurements/reads.csv).


Not measured: throughput with several streams on any engine, this engine's read of the 966,000-token document with the final build, and the 5090 port at 966,000. [The baseline rows](../measurements/baselines.csv) list every run with its version, sample size and caveats, and [the read rows](../measurements/reads.csv) every document read with its pauses.

### Waiting for an entire answer

We repeated the chat question with a budget of 2,304 IDs. The user is moving to a new city for a first job and asks for a month-long plan to make friends. This is a single chat request after the document, with low effort, T=1 and the same three seeds. At each length the worker loaded an image into a new process. The clock starts when sending the question after the restore. The first trial includes any remaining graph warmup.

| Prefix | Output IDs, range | First text | End of turn | Pooled tok/s | Text IDs per elapsed second |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 593–721 | 1.63 s | 9.19 s | 76.23 | 62.60 |
| 32,768 | 455–728 | 1.61 s | 8.92 s | 69.81 | 57.46 |
| 131,072 | 660–713 | 4.01 s | 11.30 s | 62.69 | 42.08 |
| 245,760 | 518–723 | 1.47 s | 12.61 s | 55.88 | 46.66 |
| 1,046,000 | 763–1,191 | 5.77 s | 30.28 s | 30.69 | 23.54 |

All [15 overfitting replies](../measurements/extended-chat.csv) reached the text channel and ended naturally. First text and end times are medians over three seeds. The varying amount of thinking matters. At 131,072 tokens two of the three answers reached the text channel after 256 IDs. The pooled rate divides all output IDs after each first ID by the sum of those stream durations. The last column counts only ordinary text IDs and divides by the full question-to-end time, including the wait through thinking. At the longest prefix there were 2,222 such IDs in 94.39 seconds across three turns. These trials do not grade the advice.

The first 253 to 256 IDs matched their counterparts in the short run. The new budget lets the verifier take a wider step near the old limit. Shortening a generation can change its last few IDs even with an identical seed and image.

### Getting there

Starting with an empty session, we grew one document in stages. At 4,096 / 32,768 / 131,072 / 245,760 / 1,046,000 tokens the cumulative input times were 1.12 / 7.96 / 42.76 / 105.34 / 1,188.91 s. This sums the append, flush and checkpoint intervals, excluding model startup, tokenization, the intervening generations and separately timed disk writes. Writing the images added 34.15 s in total. Time to worker readiness was 3.74 s for this run. File-cache state matters.

The final build read 245,760 tokens into a new session in one pass in 83.5 s (`val-final-fill-245760`) and 1,046,000 in 841.2 s (14 min 1 s), with 305 launcher pauses totalling 167.2 s and a peak of 84 °C, and wrote that image in 8.1 s (`val-final-fill-1046000`). Its read with the audit's flushes reached 4,096 tokens after 1.1 s (`val-final-ckfill-245760`). The shipped client, which reads in 4,096-row groups, took 83.4 s for 245,760 tokens and 911.2 s for 1,046,000 (512 pauses totalling 264.5 s, peak 85 °C) and wrote the one-pass images byte for byte (`val-final-reads`). With `GB10_FAST_FILL=0` a read is slower: 45.1 s at 131,072 against 37.1 s by default, 134.3 and 147.1 s at 245,760, and 1,544.1 s at 1,046,000 with 655 pauses totalling 419.9 s (`val-final-reads131`, `val-final-reads-w2x`, `val-final-reads1m`).

The worker reported 66.50 GiB allocated at capacity 1,048,576 (the packed view; the far view of the current default reserves 68.795 GiB). The lowest system memory available during the experiment was 47.78 GiB. Peak GPU temperature was 75 °C with no thermal pauses. As a boundary test, we appended through 1,048,575 positions and requested two more. The worker produced one, reported `reason=capacity` at 1,048,576 and rejected an additional append.

The 5090 port ran in two launches. The short launch reached 84 °C with no logged holds. The 1,046,000-token launch took 1,451.40 s to reach the document boundary, including six save calls (79.13 s). A 75 °C watchdog paused the host 536 times for roughly 822 s during input. Submitted GPU work could keep running. This prevents a clean comparison of fill speeds. Subtracting the holds would also give a misleading result.

The last resume was logged before the first multirow decode scan. From that resume through shutdown the sensor trace covers 299.39 s at up to 70 °C. All 24 question-to-last-token intervals together occupy 278.74 s. We found no host holds during reply timing. See the [stage times and input digests](../measurements/input-stages.csv) and [launch records](../measurements/input-device.csv). The port exceeded 80 °C during fills, reaching 87 °C at one sample. The GPU and host share cooling and memory. Keep the watchdog running.

## Reproducing the experiments

Use clean checkouts of these public repositories. The links pin the revisions. Set the three checkout paths in the shell. The application itself does not depend on them.

* [knapcio/speedbench at e95a638](https://github.com/knapcio/speedbench/tree/e95a638b5f92d26cc0724e7941abb8053cde3e20) for the unmodified streaming benchmark, comparison tool and document generator
* [Alexintosh/Frankengine at 7c263df](https://github.com/Alexintosh/Frankengine/tree/7c263dfca8f3bcfe43e9830b0e7fd5b8804c324e) (2026-11-27) for TP=1 in the development runs, and [at 21e4cc4](https://github.com/Alexintosh/Frankengine/tree/21e4cc48ce0a980d767215c9913c7407e30ee986) (2026-12-09) for the audit's comparison. Use the newer one, or a later one, for a new comparison and record its commit
* [engine-overfitting/inkling-2-mini-rtx5090 at 7fffb64](https://github.com/engine-overfitting/inkling-2-mini-rtx5090/tree/7fffb6443262de443f756115adb6642108edf708) for the independent port
* [knapcio/inkling-2-mini-spark-bench at 0ba283c](https://github.com/knapcio/inkling-2-mini-spark-bench/tree/0ba283c49e146872b513db8dfd80435696059c0b) for the recipe definitions and quality tests

Use a new directory per experiment. Run from this repository's root. Set the model paths as described in the README. Keep raw token logs, images, generated text and host metadata private. Budget over 100 GiB of free disk for the two large runs and their intermediate images. The document generator is CPU work. The timers start after it has built the document. The scripts take a per-user device lock. Do not nest `scripts/gpu-run` inside another run.

```bash
source scripts/env.sh
export SPEEDBENCH="$HOME/src/speedbench"
export FRANK="$HOME/src/Frankengine"
export RTX="$HOME/src/inkling-2-mini-rtx5090"
export PYTHONPATH="$SPEEDBENCH"
umask 077
mkdir -p .run
export RESULTS="$(mktemp -d "$PWD/.run/experiment.XXXXXX")"
scripts/build --analysis
scripts/verify-model
scripts/inkling settings
python3 tools/results.py
```

The measured overfitting worker was built from `8cf66a6f8994005691b83c35588a3735174d302c`. Its ARM64 ELF SHA-256 was `1ecc0c60d342c9b72c7cab2bd99b4ccd49b082a107e53eb4fd30bc93f23c7e9b`. The public prompt-set digest was `07dc37be5a53d2681d462412fc5f94c69540e7c20233eee84df8f6b7118b73e2`. Keep your worker hash too. A different checkout or toolchain can produce a different binary. The published runs used the earlier overfitting default `GB10_BRIDGE=2`. Set it explicitly to repeat them with the current launcher.

### Native first replies

```bash
GB10_WARM_C=76 GB10_INTERVAL=.45 GB10_START_C=60 \
  scripts/first-replies full --image-dir "$RESULTS/images" --interval 196608 --boundary
```

For a quick smoke run use `scripts/first-replies smoke --sizes 4096 --seeds 17 --tasks chat code --tokens 64`. The complete run reports generation at five prefix lengths. Intermediate saves at multiples of 196,608 serve as recovery points only. The boundary test runs after the last reply and attempts both generation and append with insufficient room. `tools/kinds.py RUN...` turns one or more result directories into a Markdown table with a column per document length: pooled tokens/s for each kind of question, the balanced rate (harmonic mean over kinds), committed tokens, verification and draft milliseconds per round, and the median time to the first token.

Build the baseline in a fresh export. The helper changes the SM target, CUDA driver library search path and Linux `O_DIRECT` constant. It also makes a **separate example** for the large context with image support and a `save` command that calls the existing upstream session writer. We used upstream's normal `chat_server` example for the first four lengths and the additional example with a larger arena for 1,046,000. No attention kernels, sampling logic or weights are replaced. The architecture target of two PTX sources changes along with the build flags. The GB10 build compiles neither this baseline nor the tensor probe of [the layer comparison](QUALITY.md#compare-layers).

```bash
base="$RESULTS/port"
python3 tools/prepare_baseline.py "$RTX" "$base"
(cd "$base" && sha256sum -c "$OLDPWD/measurements/baseline.sha256")
(cd "$base/runtime" && cargo build --locked --release --features dspark \
  --example chat_server --example gb10_reference)

(
  export INKLING_WEIGHT_READ=buffered,4,32
  exe="$base/runtime/target/release/examples"
  GB10_MONITOR="$RESULTS/port-short.csv" scripts/gpu-run .venv/bin/python tools/mixed.py \
    --command "'$exe/chat_server' --dflash2 '$DFLASH2'" \
    --sizes 4096 32768 131072 245760 >"$RESULTS/port-short.jsonl"
  GB10_MONITOR="$RESULTS/port-long.csv" GB10_WARM_C=75 GB10_INTERVAL=.45 \
    scripts/gpu-run .venv/bin/python tools/mixed.py \
    --command "'$exe/gb10_reference' --dflash2 '$DFLASH2' --arena 47000" \
    --image-dir "$RESULTS/port-images" --interval 196608 --boot-image \
    --sizes 1046000 >"$RESULTS/port-long.jsonl"
)

.venv/bin/python tools/mixed_summary.py "$RESULTS/full/replies.jsonl" \
  --reference "$RESULTS/port-short.jsonl" "$RESULTS/port-long.jsonl"
```

### Single-stream and document tests

Use CMake 3.28 or later. We used 4.1.3. Build Frankengine for one device from its native source, with the optional two-device communication directory absent. The launcher must stay in the foreground and accept `HOST` and `PORT`. Leave its configuration files at their defaults. The original two-arm driver used the named arms `frank` and `gb10`. The reusable script names them `reference` and `gb10`.

```bash
export BUILD_DIR="$RESULTS/frank-build" STATE_DIR="$RESULTS/frank-state"
export HEAD_MODEL_DIR="$INKLING_SNAPSHOT" DFLASH2_DIR="$(dirname "$DFLASH2")"
export LOG_DIR="$STATE_DIR/logs"
mkdir -p "$LOG_DIR"
cmake -S "$FRANK/engine/native" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=121a -DINKLING_COMM_SOURCE_DIR="$RESULTS/no-rdma" \
  -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc"
cmake --build "$BUILD_DIR" --target ingine-serve --parallel 8
launcher="$FRANK/scripts/serve_tp1.sh"

GB10_CAP=65536 GB10_WARM_C=75 GB10_INTERVAL=.45 GB10_START_C=60 \
  GB10_MONITOR="$RESULTS/greedy.csv" \
  scripts/gpu-run scripts/interleave greedy "$launcher" inkling-2-mini \
  --quality-guard
GB10_CAP=65536 GB10_WARM_C=75 GB10_INTERVAL=.45 GB10_START_C=60 \
  GB10_MONITOR="$RESULTS/sampled.csv" \
  scripts/gpu-run scripts/interleave sampled "$launcher" inkling-2-mini \
  --temperature 1 --seeds 17,29,43
GB10_CAP=196608 GB10_WARM_C=75 GB10_INTERVAL=.45 GB10_START_C=60 \
  GB10_MONITOR="$RESULTS/documents.csv" \
  scripts/gpu-run scripts/interleave documents "$launcher" inkling-2-mini \
  long-pair --contexts 32768 131072 --reps 1 --salt freeze2026
GB10_CAP=65536 GB10_WARM_C=79 GB10_INTERVAL=.45 GB10_START_C=60 \
  GB10_MONITOR="$RESULTS/further.csv" \
  scripts/gpu-run scripts/interleave further "$launcher" inkling-2-mini \
  long-pair --contexts 32768 --reps 3 --first-seed 217 --salt holdout26
GB10_CAP=196608 GB10_WARM_C=79 GB10_INTERVAL=.45 GB10_START_C=60 \
  GB10_MONITOR="$RESULTS/deeper.csv" \
  scripts/gpu-run scripts/interleave deeper "$launcher" inkling-2-mini \
  long-pair --contexts 131072 --reps 2 --first-seed 839 --salt longfresh
```

For the wider control use `GB10_PROFILE=bf16 GB10_CAP=16384 DENSE_FP8=0 KV_FP8=0 HEAD_NVFP4=0 DENSE_PICO12=1 CERT_HEAD=1` before the greedy command and give it a new label. This exercises the current build. To measure just one server with precise per-event usage, or use the standard long-context client, run these separately.

```bash
GB10_MONITOR="$RESULTS/usage.csv" scripts/gpu-run scripts/speedbench usage run --mode full --metrics --quality-guard
GB10_CAP=196608 GB10_WARM_C=79 GB10_INTERVAL=.45 GB10_START_C=60 GB10_MONITOR="$RESULTS/long.csv" \
  scripts/gpu-run scripts/speedbench long longctx \
  --contexts 8k,32k,128k --decode-contexts 32k,128k --reps 2
```

To check sensitivity to cooling, retain the two server logs, the original settings and the device samples recorded during `interleave`. Use the timezone in the **server logs**. In our tests the local offset was UTC−05:00.

```bash
for slack in 0.05 0.20
do
  python3 tools/long_holds.py "$RESULTS/documents" "$RESULTS/documents.csv" \
    --timezone America/Detroit --slack "$slack" --brief
done
```

The client ran one request at a time and omitted its absolute send times from this workload's output. [long_holds.py](../tools/long_holds.py) bounds those times with logged events. For overfitting the HTTP status occurs after the send and before the first chunk. For Frank the completion log precedes the final usage record. Its server TTFT and decode rate give a lower bound on elapsed time at that log line, allowing for rounding. We constrain adjacent windows by the observed request order and durations, then expand the hold intervals too. A possible intersection excludes **both** requests from a separate sensitivity check. Keep all original times in the main comparison.

To recover precisely the documents from one Frank FP8 `longctx` log, keep the JSON report and the server-side prompt lengths of the large and small calibration calls. On this server they were 7,237 and 518. The rounded characters-per-token value alone can change the text. `--check` reconstructs every prompt locally with the fixed generator, salt and low effort, then validates its length. The common argument parser also takes a URL in this offline mode. The second command issues the requests to the new worker with the same first-event convention as Frank.

```bash
# FRANK_LONG points to your saved longctx JSON. Set these counts from the matching server log.
large=7237
small=518
.venv/bin/python tools/paired_long.py --reference "$FRANK_LONG" \
  --calibration "$large" "$small" --url http://127.0.0.1:8841 --check
GB10_CAP=196608 GB10_WARM_C=79 GB10_INTERVAL=.45 GB10_START_C=60 GB10_MONITOR="$RESULTS/matched.csv" \
  scripts/gpu-run scripts/speedbench matched paired \
  --reference "$FRANK_LONG" --calibration "$large" "$small" --no-continuous-usage
```

### Additional service comparisons

For gr8 use the ARM64 image `ghcr.io/kindlingai/gr8@sha256:63465222330e8b938da2a5b6543912e2ddcd0fbb280b932eb5e7485df16b991c` and [weights at 3037e66](https://huggingface.co/kindlingai/inkling-2-mini-exlr8-k2-k3-k4/tree/3037e66b3f01003ddf2c62b7e1d9469c59104609). We verified the 251 downloaded files against the Hub hashes, leaving out the unused K4 expert shards. Follow the [bit225 launch recipe](https://github.com/knapcio/inkling-2-mini-spark-bench/blob/0ba283c49e146872b513db8dfd80435696059c0b/recipes/kindlingai-gr8-bit225.md) with eight slots, MTP 7, prefill 4,096, chunk 8 and loopback binding. The sole client and server shared a private network namespace. We sampled the device every half second and requested a pause at 78 °C and a resume at 73 °C.

Run the client in the same namespace. Set `TRACE` to the corresponding output of `scripts/gpu-run` and `ARM` to the chosen identifier. Send explicit low effort, leaving the launcher's own default alone.

```bash
python3 -m speedbench run --mode full --metrics --quality-guard \
  --url http://127.0.0.1:8100 --model inkling-2-mini \
  --label "$ARM" --out "$RESULTS/$ARM.json"
python3 tools/pause_audit.py "$TRACE" "$RESULTS/$ARM.json" --warm 78
```

For a two-arm short comparison, use a foreground reference launcher that respects `PORT` and `HOST`, and give `scripts/interleave` the `--event-counts` switch when both servers report cumulative progress. For example, after pointing `BIT225` at that launcher and setting both scratch and result paths in the namespace that runs the comparison, run

```bash
CAP=16384 GB10_CAP=16384 GB10_WARM_C=78 GB10_START_C=60 GB10_INTERVAL=.5 \
  GB10_MONITOR="$RESULTS/bit225.csv" scripts/gpu-run scripts/interleave \
  bit225 "$BIT225" inkling-2-mini --event-counts --quality-guard
python3 tools/pause_audit.py "$RESULTS/bit225.csv" \
  "$RESULTS"/bit225/paired-{reference,gb10}.json --warm 78
```

Run `scripts/libraries` under each candidate environment before comparing. It runs `ldd` on the trusted local worker and hashes the resolved files. A bind mount may retain the same file name while changing the SHA-256. The CUDA compiler and driver version strings alone cannot distinguish those environments.

For the library control, bind the two trusted host files read-only into their own directory inside the container. Name them `/host-math/libcublas.so.13` and `/host-math/libcublasLt.so.13`. Pass `GB10_CUBLAS_DIR=/host-math` on the `scripts/gpu-run scripts/interleave` invocation above and choose new output names. This prepends the directory to `LD_LIBRARY_PATH` for the GB10 service only. The launcher checks both file identities before startup and saves the resolved fingerprints in `libraries.sha256`. The corresponding manual check is

```bash
LD_LIBRARY_PATH="/host-math${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    scripts/libraries --require-cublas /host-math
```

Each service must use its own model path. The smaller ceiling allows both workers to stay resident. The longest timed input here contains 4,930 tokens. Check `audit.json` and the server logs for valid pairs and startup configuration. The wrapper rejects a fallback to final-only usage when per-event counts were requested.

#### Two framework controls

Use the standalone client above with a fresh output path and port 8000 for each service. Client and server run inside the same container with network access limited to loopback. The checkpoint and speedbench trees are read-only. The service may write to a new compile cache and temporary directory. The device watchdog starts before service initialization, with a 79 °C pause threshold, a 73 °C resume threshold and a 450 ms sampling interval. The servers run separately. Do not drop host caches between runs.

* [SGLang cookbook](https://github.com/knapcio/inkling-2-mini-spark-bench/blob/0ba283c49e146872b513db8dfd80435696059c0b/recipes/sglang-cookbook-stock.md) uses `lmsysorg/sglang@sha256:efac853b46811ccb760545b7b29e7119bdf907537ccf6e863fac3011fe8b98de` for Linux ARM64. The image reports SGLang `0.0.0.dev1+g03fde9cc3.d20261120`. Use FA4, BF16, page size 128, eight DSpark draft tokens and static memory fraction 0.45. Keep the recipe's four optimization flags and the native Inkling parsers.
* [vLLM with DFlash2](https://github.com/knapcio/inkling-2-mini-spark-bench/blob/0ba283c49e146872b513db8dfd80435696059c0b/recipes/tonyd2wild-vllm-dflash2.md) uses `vllm/vllm-openai@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e`. The image reports vLLM `0.1.dev25855+g7cb5dae22.cu130`. Apply the four [tonyd2wild overlays](https://github.com/tonyd2wild/Inkling-2-Mini-NVFP4-DGX-Spark/tree/2fe0eb57429013c0ccb1c6535339ae61a9e44d9a/dflash2) against that image, verifying the original and patched digests. Use seven proposals, a 262,144-token maximum and GPU memory utilization 0.80. The target checkpoint is the original release.

### Reply precision and subsequent turns

Here we varied the profile used **after** loading the same document images created with overfitting. The rates cover generation from token one to token 256 at temperature 1, using the same tasks and seeds as [the resident test](#first-replies-on-a-resident-document). Each row has 24 requests per profile. Faster rates can reflect a different continuation and draft acceptance as well as fewer bytes per weight.

| Document tokens | fp8 tok/s | overfitting tok/s | q5 tok/s | q5 wins | q5 change, 95% seed interval |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 72.90 | 87.08 | 87.82 | 12/24 | +0.85% [−2.67, +4.42] |
| 32,768 | 66.22 | 80.47 | 83.18 | 13/24 | +3.36% [−0.09, +6.75] |
| 131,072 | 54.07 | 72.45 | 75.20 | 18/24 | +3.81% [−0.56, +8.22] |
| 245,760 | 46.35 | 61.41 | 66.40 | 16/24 | +8.11% [+2.73, +13.77] |
| 1,046,000 | 23.94 | 37.22 | 39.92 | 17/24 | +7.24% [+3.14, +11.59] |

The [fp8 arm](../measurements/replies-wide.csv) loads original expert and projection weights and reads canonical FP8 KV. All three arms use DFlash2. Its attention projections use four bits in fp8 and six bits in overfitting and q5. The fp8 and q5 launches restore the **overfitting** history from disk, while the overfitting stream starts with that same document still in memory. We verified the input IDs, seeds, lengths and worker digest. [Worker startup and image restore](../measurements/profile-launches.csv) are outside the timed interval. The fp8 column describes an original-weight reply to a history created with the overfitting profile.

At the longest length fp8 averaged 130.04 ms per verification round and required 1,923 rounds after the initial IDs. Both figures cover all 24 trials. In this group fp8 was 35.67% slower than overfitting, with a paired seed interval of [−38.42%, −32.91%]. Across the five lengths fp8 won five individual requests against overfitting. No watchdog hold occurred in the ten separate fp8 or q5 launches.

We added [131,072 and 245,760](../measurements/replies-extension.csv) after seeing results at [the other three lengths](../measurements/replies-frontier.csv). Each interval resamples seed pairs within tasks. Neither launch order nor document choice varies in this calculation. At the longest length q5 more than doubled the [mean KL divergence](QUALITY.md#the-optional-q5-profile) from the original-weight control. For this reason **overfitting remains the default**.

What changed inside a round? At 1,046,000 tokens the worker spent **83.10 → 78.74 ms** on target verification per round and **3.03 → 2.99 ms** on drafting. It also needed **1,909 → 1,876 rounds** to deliver 6,120 new IDs per profile after the first tokens. At 4,096 tokens verification fell **32.00 → 30.97 ms** but the number of rounds rose **2,015 → 2,059**. The longer sequence of rounds offset most of the savings at this length. The streams diverged in every overfitting/q5 pair. These counters describe the complete runs and do not isolate the effect of the kernels on fixed prefixes.

Run each image in a fresh worker. The second loop changes three knobs together. The final loop uses the equivalent `GB10_PROFILE=q5` preset in a clean environment.

```bash
for n in 4096 32768 131072 245760 1046000
do
  GB10_PROFILE=fp8 scripts/first-replies "wide-$n" \
    --image-dir "$RESULTS/images" --resume "$n" --sizes "$n"
done
for n in 4096 32768 1046000
do
  GB10_MX=5 GB10_DENSE=5 GB10_COLD_BITS=3 scripts/first-replies "smaller-$n" \
    --image-dir "$RESULTS/images" --resume "$n" --sizes "$n"
done
for n in 131072 245760
do
  GB10_PROFILE=q5 scripts/first-replies "smaller-$n" \
    --image-dir "$RESULTS/images" --resume "$n" --sizes "$n"
done
.venv/bin/python tools/mixed_summary.py "$RESULTS"/smaller-*/replies.jsonl \
  --reference "$RESULTS/full/replies.jsonl"
.venv/bin/python tools/mixed_summary.py "$RESULTS"/wide-*/replies.jsonl \
  --reference "$RESULTS/full/replies.jsonl"
```

To let a conversation run longer, repeat the same chat question with the same three seeds. This asks for a one-month plan to meet people in a new city. Leave 2,304 tokens for thinking and the answer. With 1,046,000 document tokens the input and this budget fit together. The native client also records the time to the first ordinary token ID in the text channel.

```bash
for n in 4096 32768 131072 245760 1046000
do
  scripts/first-replies "longer-$n" --image-dir "$RESULTS/images" --resume "$n" \
    --sizes "$n" --tasks chat --tokens 2304 --temp 1 --seeds 17 29 43
done
```

For an ongoing chat, [these four user messages](../tools/turns-zh.json) ask for advice about library records, a Python example, a follow-up on duplicates and a batch identifier from the first turn. They start a fresh conversation at each prefix. All replies in a group remain in the history. We use 512 output tokens per turn, low effort and seeds 47–50. `first_s` includes the new user turn and synchronization. `text_s` runs through arrival of the first visible text and can be empty even after the first token arrives. `wall_s` includes the full turn. The `--include-text` option is only for local inspection.

```bash
(
  source scripts/profile.sh
  for t in 1 0
  do
    scripts/gpu-run .venv/bin/python tools/conversation.py tools/turns-zh.json \
      --prefix-dir "$RESULTS/images" --sizes 0 32768 131072 245760 1046000 \
      --temperature "$t" --include-text >"$RESULTS/chat-$t.jsonl"
  done
)
```

### Four successive turns in Chinese

At temperature 1 we appended all four messages and their replies at each starting length. [These timings](../measurements/conversation-trace.csv) start after loading the document, if any. Rates pool the output IDs and elapsed stream times after the first ID of each turn. The last column sums the complete request times, including those first IDs and incoming turns.

| Prior document | Pooled tok/s | Replies at limit | Median wait for text | Four requests |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 85.82 | 0 | 1.80 s | 12.05 s |
| 32,768 | 86.80 | 2 | 3.09 s | 15.66 s |
| 131,072 | 81.87 | 1 | 2.64 s | 15.92 s |
| 245,760 | 74.41 | 2 | 4.97 s | 20.33 s |
| 1,046,000 | 39.93 | 1 | 6.93 s | 36.38 s |

All 20 turns reached visible text. Six hit the 512-token limit, including a Python example after the longest document that reached only 21 ordinary text tokens. On all 15 follow-ups the client reused every prior ID except the pending anchor. Each final turn returned exactly the requested identifier, ignoring surrounding whitespace. The first question supplied that identifier **after** the document and the first reply repeated it in four of the five chats. This checks recent conversation state. The [separate retrieval test](#visible-code-retrieval) puts records inside the document.

We repeated [the same messages at temperature 0](../measurements/conversation-greedy.csv). Each group started again from its own saved document or an empty chat. The greedy run reached visible text in all 20 replies and returned the requested identifier in all five final turns. Two answers hit the limit. The generated text and amount of thinking differ between the two runs. Each cell here comes from just one conversation.

| Prior document | Pooled tok/s | Replies at limit | Median wait for text | Four requests |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 103.36 | 1 | 2.76 s | 13.82 s |
| 32,768 | 97.22 | 1 | 3.18 s | 14.70 s |
| 131,072 | 75.76 | 0 | 3.36 s | 17.48 s |
| 245,760 | 75.97 | 0 | 1.92 s | 14.64 s |
| 1,046,000 | 40.90 | 0 | 6.06 s | 34.60 s |

### Visible code retrieval

Generate a separate document with random ticket and code pairs. It grows across the four sizes. Branch independently from each prefix for each new ticket. Disk space for a second set of images is required. The second run turns off the narrow view of distant KV at read time. This preserves the original history, including any errors in the earlier fill.

```bash
(
  source scripts/profile.sh
  worker="$PWD/runtime/target/release/inkling-gb10"
  scripts/gpu-run .venv/bin/python tools/needles.py --seed 431087 \
    --command "'$worker'" --save "$RESULTS/records" >"$RESULTS/retrieval.jsonl"
  GB10_KV4=0 scripts/gpu-run .venv/bin/python tools/needles.py --seed 431087 \
    --command "'$worker'" --mount "$RESULTS/records" >"$RESULTS/retrieval-fp8.jsonl"
)
```

### Aligned distributions

See [quality checks](QUALITY.md) for the layer adapter, how these probabilities are normalized and the limits of the comparison.

Use the FP8 images from `full`. This reads full logit arrays and can use several GiB of extra disk per comparison. The noise arm and the new engine use the same token stream. The unperturbed wide arm has the original weights with FP8 KV.

```bash
GB10_COMPARE_MIXED=1 GB10_COMPARE_OVERFITTING=1 scripts/gpu-run scripts/compare-replies \
  "$RESULTS"/images/prefix-131072-*.img "$RESULTS/full/replies.jsonl" "$RESULTS/shared"
for n in 32768 131072
do
  scripts/gpu-run scripts/compare-replies "$RESULTS"/images/prefix-"$n"-*.img \
    "$RESULTS/full/replies.jsonl" "$RESULTS/replayed-$n" --core --replay
done
```

Use `--core` immediately after the output directory to compare only the original-weight FP8-KV control, the one-ULP noise control and overfitting. This writes `quality.jsonl` with two comparisons. The full test adds intermediate precision settings and `cache.jsonl` to isolate the effect of history reads. The `--sweep` option in place of `--core` compares wide, overfitting and a five-bit candidate. It also writes `delta.jsonl` comparing overfitting to that candidate. This is the same experimental change as in [the generation loop](#reply-precision-and-subsequent-turns). All modes record the complete arm list in `arms.txt`.

```bash
for n in 4096 32768 1046000
do
  scripts/gpu-run scripts/compare-replies "$RESULTS"/images/prefix-"$n"-*.img \
    "$RESULTS/full/replies.jsonl" "$RESULTS/sweep-$n" --sweep
done
```

Without `--replay` each arm mounts the same document and rebuilds the question and aligned reply. With `--replay` each arm also rebuilds the document from its IDs. Comparing the two checks separates changes in the generation path from changes already present in the prompt cache.
