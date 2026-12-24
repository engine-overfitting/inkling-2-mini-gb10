# Session state and rollback

The host keeps the complete token log, including special IDs. A settled nonempty session has one pending token. Its position equals the number of materialized KV rows. Appending text can leave additional pending tokens. The next generation or `flush` materializes them in chunks of at most 4,096, leaving the final anchor pending.

A verification writes all its rows in place. The commit position advances by exactly the number of returned tokens, up to the first stop. A rejection makes the abandoned suffix invisible. The next forward overwrites it. Only committed target features condition a new draft.

## Live storage

* Each of the eight global visits keeps the canonical KV table for the full configured capacity. A derived, read-only compressed view covers complete groups of 1,024 distant tokens. The first 1,024 and the recent tail stay in the canonical representation. The derived view is expendable. On rewind its frontier retreats to the last untouched group.
* Each of the forty local visits uses an 8,192-position ring. The maximum prompt chunk and the live sliding window fit at the same time, including when the chunk crosses the end of the ring.
* Each convolution retains its raw inputs in a separate 64-row ring. Its last three inputs plus sixteen possible verification writes and a short rewind fit without aliasing. An eager prompt records the tail after producing all outputs.
* A second 8,192-row ring holds four target features per position. The learned proposers replace temporary mask rows with projections of committed target features. A proposal can never alter the target KV tables.

## One checkpoint

`base` settles the log and records a GPU checkpoint of the mutable tail. It saves the live, tile-aligned local histories, feature tail and convolution rings. Global rows below the checkpoint are shared by all later continuations. `reset` discards the current reply, restores the tail and drops the reply's match-index overrides. Establishing a new base advances the protected prefix. `clear` invalidates it.

The HTTP server tries an exact continuation, a bounded trim and the current checkpoint, in that order. If none matches, it starts a new history. A hit requires token equality. There is no cache of generated responses.

To ask different questions about a large document, send the document and question as **two messages**. When creating an automatic checkpoint, the server can protect everything before a final user or tool message if that prefix has at least 2,048 IDs and accounts for at least half the prompt. A new question can then change in its entirety. This works with multi-part text as well. Editing the earlier messages may require reading the document again. On a pasted document with the question in the same message, the fallback leaves 96 IDs outside the checkpoint. Short prompts through 2,048 IDs use no automatic checkpoint.

The timed client used the 96-ID rule everywhere. Neither the 73 speedbench prompts nor the 295 InkQC items changes its checkpoint position under this rule for separate messages. The CLI and browser continue to use explicit checkpoints.

On a 34,458-ID prefix with four different 880-ID suffixes, the separate-message path reused 34,457 IDs for questions two through four. Their first nonempty reasoning or content events arrived after 372–385 ms. With a fixed 96-ID tail, all three missed and took 8.53–8.54 s. Each pair used the same input IDs and an eight-ID greedy reply budget. This exercises the checkpoint policy on a long changing question. Tokenizing the suffix and verifying the answer still take time.

We [repeated this test](../measurements/branches.csv) recording SHA-256 of both input and output ID sequences. All four input pairs matched. **Three of four** eight-token output pairs matched, including the cold pair. The final pair differed. The follow-up medians were 8.589 s with the tail rule and 0.383 s with the message boundary. Different prefill splits can change floating-point results and subsequent routing, even at temperature zero. The counter measures actual reuse and does not certify identical outputs.

To reproduce, use [the benchmark environment](BENCHMARKS.md#reproducing-the-experiments). The test server uses a transient loopback port. This trace measures an eight-ID prefix of each answer only.

```bash
(
  source scripts/profile.sh
  export GB10_CAP=65536
  scripts/gpu-run .venv/bin/python tools/branches.py >"$RESULTS/branches.jsonl"
)
```

## Encoding a repeated request

The CLI and browser retain committed IDs and append the new turn. An HTTP client can send the entire transcript again. A large document in that transcript can take longer to tokenize than to answer a short follow-up, even if all model rows remain resident.

`Codec.encode` keeps one large string prefix and its token IDs. For the pinned tokenizer there is no normalization step, and literal control spellings in text are treated as ordinary input. The split expression cannot absorb a newline before an ASCII word, digit or basic Han character. It also cannot absorb a space or one of the listed separators **after** one of those characters. A separator can belong to the following token, so that second case keeps the separator in the suffix. A new request must match the cached string exactly up to the cut and pass the split test again. If no such boundary is found in the search window, only the identical string is reused unless the new join itself passes the split test.

We checked 100,000 randomized boundaries against full encoding. For [four alternating repeats on the GB10 CPU](../measurements/codec.csv), each changing a final question, the following are median milliseconds to produce the ID list. These are synthetic repeated passages with a simple question. The GPU was running a separate correctness test. The times omit body parsing, templating, prompt synchronization and any GPU work.

| Passage | Actual tokens | Full encoding | Prefix reuse |
| --- | ---: | ---: | ---: |
| Chinese without line breaks | 1,045,921 | 1,071.25 | 6.47 |
| Chinese with line breaks | 1,045,916 | 1,321.93 | 9.34 |
| English without line breaks | 1,045,697 | 2,224.94 | 7.26 |

Run `source scripts/env.sh` and then `TOKENIZERS_PARALLELISM=false .venv/bin/python tools/codec_bench.py` to repeat at three sizes. Both paths must produce the same list on every trial. This client improvement followed the primary GPU and HTTP timing runs. Their rates and first-token times have been left unchanged.

## Working through a document

The CLI reads a document in 4,096-row groups. One additional token remains as the pending anchor, exactly as in the worker. It flushes at the end of each group and marks the full document after the final group. A later long paste does not replace this checkpoint. An explicit `/mark` replaces it with the current conversation. `/reset` returns to that point and resets the CLI's seed offset.

Use `--document FILE --checkpoint-dir DIR` to save partial progress. Only use directories and files you trust. The interval defaults to 262,144 **rows**. `--checkpoint-every N` takes a positive multiple of 4,096. Every save is a complete image through that many rows plus the pending token. Storage cost grows quadratically with the number of saves at a fixed interval. Near a million tokens the three default intermediate images take roughly 25 GiB together for FP8 KV. BF16 KV roughly doubles that. The optional `--save FILE` writes the final session separately, including any subsequent question and answer.

Rerun the same document command after an interruption. The loader selects the longest matching completed image and compares **all** of its token IDs with the supplied document prefix before continuing. File names depend on the prefix IDs, worker hash, model file path, size and mtime, and execution settings. A changed setting can produce a cache miss. File metadata cannot authenticate a model. Verify the weight files separately. Images are never automatically deleted. A new document with an unchanged prefix can share earlier checkpoints.

Where a read's groups start decides the image, and the CLI's read (tested without `--checkpoint-dir`) writes the same image as a read in one pass. On 2026-12-20 the 2026-12-19 build and the final build each read the same 245,760-token document in one pass and wrote byte-identical images, and the final build's read through `chat/document.py` wrote that image byte for byte at 245,760 and at 1,046,000 tokens (`val-final-reads`): both compute the document in groups that start at multiples of 4,096. The benchmark images come from an earlier read by another build (capacity 1,048,576, `GB10_BRIDGE=2`) that saved checkpoints at 4,096, 32,768, 131,072 and 196,608 tokens. A flush at 4,096, as in that read, computes 4,095 rows and leaves one pending, so the later groups start at 4,095 + 4,096k. A read by the final build at capacity 262,144 with `GB10_BRIDGE=1` that flushed at the same positions wrote all five of those images byte for byte (`val-final-ckfill-245760`), so neither the build, the capacity nor `GB10_BRIDGE` decides the image. Flushing every 8,192 tokens, or only at 4,096, also wrote the audit's image; flushing every 32,768 tokens, only at 131,072, or first at 5,000 or 6,144 wrote four more images (`val-final-reads`, `val-final-reads-w1`). Between the client's image and the audit's the token logs and layouts are identical, 70.2% of the cache bytes differ at 245,760 and 71.1% at 1,046,000, local states 0 to 4 and the first global state are identical, the later local states differ only in the last window, and every later global state differs from position 8,192 on. Against the reads that flushed every 32,768 tokens and at 131,072, the client's later global states first differ at 32,753 and 131,057. With the staged FP8 scan of distant history turned off (`GB10_FAST_FILL=0`, [settings](SETTINGS.md#distant-history)), the client's groups and the audit's group starts wrote the same image, 0 bytes different (`val-final-reads-w2x`), so the dependence on group starts comes with that scan; such a read is slower and its image differs from both of the others. On the 400 lookup questions seven images of the 245,760-token document scored 255 to 290, and no way of reading scored best at every length; see [missing numbers in long logs](QUALITY.md#missing-numbers-in-long-logs).

## Durable images

`save PATH` writes a private file with the token log, per-format metadata, canonical KV spans and the minimum live rings. It never replaces an existing file. Temporary files are linked into place after a successful file sync. Dead rows in the leading and trailing tiles are scrubbed. Images can contain the entire conversation, including tool payloads. Treat them as private and mount only trusted images.

Check [available memory](ARCHITECTURE.md#choosing-a-capacity) before opening a large image. `mount PATH` validates count, token range, file length, cache width and checksums. Data pass through temporary device staging before overwriting the live cache. The loader derives spans from the receiving pitch, so a file can move between capacities that both hold the session. Budget temporary space for an additional copy of the live image. A million-token FP8 image is roughly 16 GiB. The digest detects accidental corruption. It is not authentication.

Use the same model and prefill settings when resuming an experiment. No draft weights, derived pages, sampling state or current user options are serialized. The probability distribution remains conditioned on the loaded prefix. Different draft histories, readout choices or random streams can produce different replies. A disk image is a place to resume generation, not a promise to reproduce the subsequent random draws of an uninterrupted process.

### How long does a restore take?

We [reopened the five overfitting images](../measurements/restores.csv) for the longer chat test, starting a new overfitting worker per image. Each row is a single observation. `Ready` is process launch through the ready line. `Mount` is the client wall time for `mount` after readiness. It excludes constructing the workload, sending the new question and optionally fetching the history back to Python.

| Document IDs | Image GiB | Ready | Mount |
| ---: | ---: | ---: | ---: |
| 4,096 | 0.178 | 3.78 s | 0.20 s |
| 32,768 | 0.615 | 3.70 s | 0.38 s |
| 131,072 | 2.116 | 3.89 s | 1.05 s |
| 245,760 | 3.866 | 4.98 s | 1.87 s |
| 1,046,000 | 16.080 | 5.84 s | 9.09 s |

The largest image occupied 17,265,381,384 bytes. The large input had already been processed in an earlier run. Reopening it avoids [1,189 seconds of fresh input work](BENCHMARKS.md#getting-there) in that configuration. Keeping the session open also avoids loading the worker and image again. File-cache pressure and the state of shared memory can change these times. These rows predate the next change, which shortens the mount of the largest image.

### Images past the page cache

Since the build of 2026-12-24 `mount` and `save` bypass the page cache (`O_DIRECT`; `GB10_IMAGE_DIRECT=0` restores the buffered path). `mount` takes the parts of the file that are already cached from the cache and reads the rest directly. `save` writes whole file blocks directly and the two ends of a segment through the cache. A filesystem without direct transfers falls back to the buffered path. The bytes are the same.

Seconds for `mount` on a running worker, and for `save` including the sync ([every observation](../measurements/image-io.csv)):

| Operation | Image | Buffered | Direct |
| --- | --- | ---: | ---: |
| Mount, from disk | 1,046,000 tokens, 16.080 GiB | 6.76 to 7.48 (seven mounts) | 3.95, 4.05, 4.38 |
| Mount, from disk | 245,760 tokens, 3.866 GiB | 1.72 to 1.82 (six) | 1.14, 1.14 |
| Mount, file fully cached | 1,046,000 | 1.99 | 1.99, 3.24 |
| Mount, file fully cached | 245,760 | 0.50 to 0.52 | 0.49 to 0.52 |
| Save | 1,046,000 | 7.13, 7.20 | 3.34, 3.40 |
| Save | 245,760 | 2.24, 2.26 | 0.97, 0.93 |
| Save | 4,096 tokens, 0.178 GiB | 0.15, 0.15 | 0.29, 0.17 |

The 3.24 s is the first mount of a new worker, the 1.99 s a repeated one. A first version that always read directly mounted the largest image from disk in 3.93 to 4.36 s, but a cached image of 245,760 tokens in 1.02 s instead of 0.51. That is why cached parts now come from the cache.

The disk was not what made the buffered restore slow. With the device pool of 68.8 GiB allocated only 10 to 24 GiB of memory are free. The restore needs 16 GiB of that for its staging copy, and the page cache wants another 16 GiB for the file. The two compete, and the kernel evicts pages, those of the image among them: after a buffered restore a repeated mount often took as long as the first. Without the worker, eight threads read the file in 3.01 and 2.59 s directly, with 0.95 s of CPU time, and in 5.84 and 6.04 s through a cold cache, with 6.3 to 7.0 s of CPU time. A direct restore from disk leaves about 0.2 GiB of the image in the cache instead of 13 to 16. The staging copy is still needed, so [the memory to keep free](ARCHITECTURE.md#choosing-a-capacity) has not changed.

Images of 4,096, 245,760 and 1,046,000 tokens were mounted and saved again with the setting at 1 and at 0. All six files had the SHA-256 of their originals. Eight replies after a direct restore at 1,046,000 were token-identical to those after a buffered one (`7adcae59fc`). Not tested: a filesystem without direct transfers and a damaged image on the direct path.

## Building and running the clients

The tested platform is a Linux GB10, ARM64, CUDA 13.0 with cuBLAS, Rust 1.95, a C++17 host compiler and Python 3.12.3. The build emits native `sm_121a` code for the block-scaled tensor instructions. The worker has no Cargo dependencies. The chat clients tokenize with the released `tokenizer.json` through Python `tokenizers`. Run the scripts from the repository root. `scripts/env.sh` sets `CUDA_HOME` to `/usr/local/cuda`, `INKLING_SNAPSHOT` to `$HOME/models/Inkling-2-Mini` and `DFLASH2` to `$HOME/models/Inkling-2-Mini-DFlash2/model.safetensors` unless they are already set, the last only when that file is readable. With both downloads in those places no export is needed.

`scripts/build` compiles the worker and installs the client packages into a local `.venv`, with `uv` if available or Python's `venv` and `pip`. `--runtime-only` builds only the Rust and CUDA worker. `--analysis` adds NumPy and the other pinned packages of the numerical tools, which need Python 3.12 or newer. `--client-only` skips the compilers: use it with a trusted prebuilt worker and set `INKLING_BIN` to its absolute path. The GB10 still needs a compatible driver, CUDA runtime and cuBLAS. The build never fetches model data. `scripts/verify-model` hashes the large files once. The loader checks the expected layout on each launch.

`scripts/libraries` prints SHA-256 and file names for the local worker, CUDA runtime, cuBLAS and cuBLASLt. Run it from the same environment that will launch the worker. A different library build can move both timings and greedy outputs. The measurements here used cuBLAS 13.1.1.3 on the host. Check the [library fingerprints](../measurements/libraries.csv) before reproducing them.

Leave `DFLASH2` unset to let the launcher find the default file, or set it to the empty string to disable discovery. Without DFlash2 the worker drafts with DSpark from `mtp.safetensors`. Without either checkpoint it generates directly after the initial chat framing. `GB10_DRAFTER=auto|dflash2|dspark|none` chooses explicitly. With `GB10_DRAFTER=none`, set `GB10_FRAME=0` as well to drop the initial role and channel proposals. [Settings](SETTINGS.md) lists the other variables and their defaults per profile.

### Terminal chat

```bash
scripts/inkling chat
scripts/inkling chat --effort none -t 0 -n 256 'Write a haiku about a compiler.'
scripts/inkling chat --document notes.txt --save notes.img
scripts/inkling chat --load notes.img --interactive 'Which dates should I double-check?'
```

The CLI defaults to low effort, temperature 1 and 4,096 new tokens. The limit applies to thinking and visible text together, so a small limit can stop the turn before any visible answer. `--show-reasoning` displays the thinking channel. Ctrl-C during a reply stops at a verified boundary. `/mark` sets a reset point in memory and `/reset` returns there to ask an independent question. Loading an image or reading a new document sets this point automatically. The other commands are `/stats`, `/save FILE`, `/load FILE` and `/quit`. With `--document` the CLI reports progress on stderr. See [working through a document](#working-through-a-document) for `--checkpoint-dir`.

The launcher waits while another job holds the device lock or the GPU is too warm. Stop an earlier interactive process before switching from the CLI to the window or the API.

### Chat window

Run `scripts/inkling ui` and open `http://127.0.0.1:8842/`. With a remote GB10, run `ssh -N -L 8842:127.0.0.1:8842 HOST` on the computer running the browser, with the SSH name of the device as `HOST`. The server binds to loopback. It is for a trusted local user and has no login. Keep the port private.

```bash
scripts/inkling ui --document book.txt --checkpoint-dir .run/book
```

The window sends only the new turn. It shows the time to first visible text on the server, the worker's rate after the initial tokens (including thinking), accepted proposals and context use. Expand **Thinking** to inspect that channel. **Stop** finishes the current round. **Reset** returns to the initial prompt or the image supplied with `--load`. Reloading the tab restores completed turns from RAM while the same process runs. Closing the tab keeps the process alive. Stop it from the terminal when done.

### Local API

```bash
scripts/inkling serve --port 8841
```

In a second shell, try a streaming request.

```bash
curl -N http://127.0.0.1:8841/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"thinkingmachines/Inkling-2-Mini","stream":true,
       "messages":[{"role":"user","content":"Give me a two-line poem about the moon."}],
       "reasoning_effort":"low","temperature":1,"seed":17,"max_tokens":1024,
       "stream_options":{"include_usage":true}}'
```

The HTTP server listens on loopback and serves one request at a time. It has no authentication. Send the full chat history in each request. The server reuses a matching prefix of the previous turn, and [the checkpoint rules above](#one-checkpoint) cover several questions about one document. The API supports a subset of Chat Completions with SSE, separate `reasoning_content`, text, tool declarations and tool-call parsing. The caller runs any tools. Non-strict JSON schema mode puts the schema into the prompt. Strict grammars, images, custom stop strings, logprobs and sampling filters such as `top_p < 1` are unsupported. `reasoning_effort` takes a number in [0, 0.99] or a named level and defaults to high. Use `/health`, `/v1/models`, `/metrics` and `POST /tokenize` for inspection.

## Line protocol

`scripts/inkling runtime` starts a fresh worker. Token IDs are decimal integers. Values from 0 through 200,057 are valid. A command ends with a newline. A successful control command ends in an `OK` line. Invalid input reports `ERR`. The process is local and accepts filesystem paths. The HTTP interface does not expose image operations.

| Command | Operation |
| --- | --- |
| `append ID ...` | Add validated tokens without forcing a forward. |
| `flush` | Materialize all but the anchor. |
| `base` / `reset` / `clear` | Mark a checkpoint, return to it, or discard the session. |
| `trim LENGTH` | Keep a prefix within the rollback limit and at or after the checkpoint. |
| `gen LIMIT SEED TEMP [STOP ...]` | Generate until a stop, the budget or total capacity. |
| `ask LIMIT SEED TEMP CHANNEL [STOP ...]` | Also try verifying the assistant and channel markers during prefill. |
| `stop` | Stop the preceding generation at the next verified round. Drain through its `DONE`. A late stop is ignored and has no reply of its own. |
| `save PATH` / `mount PATH` | Write a new image or restore one. |
| `stats` / `tokens` | Inspect log length and computed rows, or print chunks of IDs. |
| `width N` / `copy 0\|1` | Set the draft length cap from zero to seven or change copy proposals. |
| `quit` | Release the worker. |

Generation emits `T ID elapsed_us length` for each committed ID, `R` for each post-prefill verification and `DONE` with aggregate counters. Elapsed microseconds start at generation dispatch. Several tokens can share a timestamp. The internal decode rate excludes all initial tokens returned by prefill. The HTTP benchmark instead times its visible stream. Always name the clock and token boundary used for a result.
