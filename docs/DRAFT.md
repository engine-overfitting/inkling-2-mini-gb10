# Proposing a suffix

The target session keeps one pending token. It has been emitted or read as input and does not yet have a KV row. Call it the anchor. A verification of width `n` runs the target on the anchor and `n - 1` proposals. Row zero predicts the first proposal. The last row predicts a bonus token. The next anchor is the final token actually emitted.

## Where proposals come from

* A match of the last eight committed IDs can propose a continuation already present in the document or reply. The lookup knows only past tokens. A second consecutive match can grow to fifteen proposals. Resetting a checkpoint drops all reply overrides in the index. The copy starts at the latest match; `GB10_SOURCES` above 1 [compares earlier matches](OPTIMIZATIONS.md#a-calibrated-stopping-rule-and-longer-copy-matches) and takes the longest.
* DFlash2 takes features at target visits 5, 23, 41 and the final normalized hidden state. It conditions five layers on up to 2,047 preceding positions. The eight-position bidirectional query block starts with the anchor. The other positions use the draft mask token. A transition score for each predecessor and candidate lets the host draw a conditional chain with one round trip. In the `overfitting` and `q5` profiles the block runs as [one captured graph](OPTIMIZATIONS.md#one-captured-graph-for-the-drafter) and its attention history is kept as eight-bit integers with one scale per head and position (`GB10_DRAFT_FUSE`, `GB10_DRAFT_KV8`).
* DSpark uses the checkpoint's own `mtp.safetensors`. It mixes the four features using one learned distribution per layer and one more for the recurrent head. Layers zero and two see up to 1,024 committed positions, plus the query block. The middle layer can see up to the full context. Set `GB10_MTP_WINDOW=1048576` to project all committed rows into a separate FP8 cache, or use zero for a 2,047-row BF16 history. A disk image carries the last 2,047 feature rows. After mounting one, only these and subsequent tokens contribute to the middle draft layer. The target still attends to the entire document.
* A chat client may also propose the assistant and content markers. This costs at most two extra rows in the last prompt chunk. These rows go through the ordinary verifier. An unexpected role, a tool call or a different channel is possible.

The implementation of DSpark follows the [published equations in vLLM](https://github.com/vllm-project/vllm/blob/abb8194dc35e4d72e0b81a41ed7d786a96b97e7c/vllm/models/inkling2/nvidia/dspark.py). It computes the query-dependent part of the recurrence for seven steps in one GEMM. On each step the previous ID and the recurrent state supply the remaining terms. The output latent corrects a single hidden row. We gather BF16 output weights for a candidate pool found using the uncorrected queries. This avoids another vocabulary-size table. The recurrent head draws on the GPU so the next step sees the actual sampled predecessor.

Both learned paths keep sixteen IDs per position. The conditional probabilities passed to the verifier are normalized over those sixteen IDs. Candidate search, draft quantization and draft history limits can change acceptance and the sequence of random draws.

## What the verifier guarantees

For a fixed target distribution `p` and the proposal law `q`, a proposed ID `i` is accepted with probability `min(1, p[i]/q[i])`. On rejection, sample from the positive part of `p - q` after renormalization. The accepted mass on each ID is `min(p[i], q[i])`. The residual contributes exactly the missing mass in real arithmetic. Copy and formatting proposals have unit mass on a single ID. The bonus comes directly from `p`. At zero temperature, compare target and proposed IDs until they differ.

A decision to omit a proposal may inspect its distribution and previous draws. Inspecting the sampled ID at that position and then omitting it would bias the output. The optional surprise penalty therefore applies to the next position. The [calibrated stopping rule](OPTIMIZATIONS.md#a-calibrated-stopping-rule-and-longer-copy-matches) (`GB10_CALIBRATED`) uses a draw in the same way, only for later positions. A generated suffix beyond the first rejection is never committed.

The sampling path normalizes over all 200,058 valid target IDs, excluding the physical padding. The guarantee is conditional on the logits actually computed. Quantization, accumulation order and width-dependent kernels can change them. Greedy vocabulary screening is a separate approximation. A shared seed alone does not imply identical outputs across configurations.

### Exercising the rejection path

The [CUDA sampling test](../tests/sampling.cu) puts the first rejection at every possible position for widths 1 through 16 and also exercises the bonus row. It compares five fixed draws for both a point mass and a uniform sixteen-way proposal. The four target atoms span different vocabulary tiles, and a large logit in the padding must be ignored. On the GB10 all 1,360 results matched the host calculation.

A separate 32,768-trial check at each of two temperatures gave acceptance 0.43991 at T=1 and 0.44452 at T=0.37 against an expectation of 0.44. The categorical chi-square statistics were 4.673 and 11.246 for four degrees of freedom. These checks exercise known inputs to the sampler. They cannot detect all the ways an end-to-end model might supply the wrong logits.

For a direct speed comparison, see the [six-launch test](OPTIMIZATIONS.md#what-does-a-proposal-buy) with the same overfitting target. The test counts the time spent drafting, including attempts that fail immediately.

## Reproducible greedy text

Turning the drafter on or off changes greedy output text, even though each mode follows its own computed probabilities. An independent audit (2026-12-18/19, same GB10) generated 128 tokens for 30 greedy prompts with and without the drafter. Only 4 of the 30 outputs were identical. All 26 divergences were at positions where the top probability was at most 66%. In a replay, the token chosen without the drafter was the top choice at all 26 positions. The token chosen with the drafter had a median probability of 89% of the top choice's.

The cause is arithmetic, not verification. Verifying several rows at once uses different kernels and a different summation order than computing one row. For the same prefix, the probability of one token moved from 50.3% to 62.3%. Per position the top token flipped with probability 2.0%. For comparison, a one-ULP perturbation of the input embedding flipped it at 4.5%.

| Prompt, fifth token | Mode | Computed probability | Share of 1,500 samples |
| --- | --- | ---: | ---: |
| Prose | Drafter on | 62.3% | 60.3% |
| Prose | Drafter off | 50.3% | 49.3% |
| Multilingual | Drafter on | 68.9% | 67.7% |
| Multilingual | Drafter off | 83.5% | 83.6% |

Each mode follows the probabilities it computes. The two sets of probabilities differ slightly. The drafter-off rows count only samples whose first four tokens matched the replay. The audit also logged the probabilities used at every verification step. Over 24,385 accept or reject decisions in 240 sampled replies it found no measurable bias. The largest |z| was 0.9 over five overall tests and 1.2 over eight probability bins.

The guarantee [above](#what-the-verifier-guarantees) holds for the logits actually computed. It does not make greedy text independent of the draft path. If you need reproducible greedy text, fix the draft settings (`GB10_DRAFTER`, `GB10_WIDTH`, `GB10_DRAFT_FUSE`, `GB10_DRAFT_KV8` and the other draft options that `scripts/inkling settings` prints) along with the profile, the executable and the math libraries.

## Diagnosing acceptance

`GB10_TRACE=1` writes each round's width, commit count, draft and verifier milliseconds and confidence data to stderr. With `GB10_OVERLAP=1` at positive temperature it also emits the target probability at each proposal atom. Run `tools/overlap.py` on a temperature-one, fixed-width-seven log with copy disabled to estimate the value of changing draft temperature at the recorded round starts. Run an end-to-end benchmark before changing the default.
