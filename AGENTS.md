# Working on Inkling for GB10

One owner, one local device, one live text conversation. Optimize the rate at which **verified** reply tokens reach that person. Keep the entire 1,048,576-token budget usable, including the prompt, thinking and delimiters. Build for SM 12.1a. Keep machine-specific paths and model assets outside Git.

## Before a change

* Characterize the board with `scripts/probe-device`. Use `scripts/trace NEW-DIRECTORY` to attribute CUDA time to kernels on a short learned-draft run. Both take the device lock.
* Check the byte budget in [the architecture notes](docs/ARCHITECTURE.md) against the shape you plan to change. Use real routes from `GB10_TRAFFIC=1 GB10_TRACE=1` with `tools/ledger.py`. A roof estimate omits stores, intermediate tensors and synchronization.
* Measure one factor at a time. Keep the old path available while gathering evidence. Alternate the order of arms in one exclusive `scripts/gpu-run` hold. Record the executable and resolved math libraries with `scripts/libraries` along with settings, task set, actual token counts and device trace. A second engine in a paired experiment must be idle during each request to the first.
* Count a proposal only after verification. Measure draft plus target time per committed token. Changing the draw and then shortening the chain at that very position can bias sampling. See [the proposal law](docs/DRAFT.md).

## Before sending a patch

* A data-layout change should round-trip the relevant bytes. A launch or scheduling change should preserve an aligned output digest. A new arithmetic path needs aligned logits, a numerical control, generated replies and a speed test. Separate any change to the target distribution from changes to the drafter.
* Check restoration, a rejected suffix, a turn that crosses the local ring and a generation at capacity whenever you touch state. Only committed data below the frontier can be reused. See [session state](docs/SESSION.md).
* Run `scripts/check` on the target device. For kernel changes also run `scripts/check --sanitizers`. Use `scripts/check --host-only` on a CUDA build machine or `scripts/check --client-only` with Python and the tokenizer. Use `cargo fmt --manifest-path runtime/Cargo.toml`, `clang-format -i` on changed CUDA files and `ruff format` plus `ruff check` for Python.
* Lead with measured tokens/s at the actual input size. Name the target precision, drafter, temperature and output budget. For a proposed optimization, write down the expected gain, the feature it is meant to preserve and the result that would make you stop.
* Report cold input time, reused-prefix time to the first token and the generation rate separately. Keep slower results, failures, thermal pauses and different benchmark settings visible. A geometric mean over requests and a rate over pooled tokens answer different questions.

The CPU and GPU share memory. Leave headroom for the OS and concurrent file reads. The launcher serializes cooperating jobs and watches both temperature and available RAM. Use only one launcher per experiment. Never change system clocks or power limits to improve a result.
