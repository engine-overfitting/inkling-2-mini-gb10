# shellcheck shell=sh
# Source from a POSIX shell or use scripts/inkling.
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export INKLING_SNAPSHOT="${INKLING_SNAPSHOT:-$HOME/models/Inkling-2-Mini}"
if [ -z "${DFLASH2+x}" ] && [ -r "$HOME/models/Inkling-2-Mini-DFlash2/model.safetensors" ]; then
    export DFLASH2="$HOME/models/Inkling-2-Mini-DFlash2/model.safetensors"
fi
