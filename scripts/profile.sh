# shellcheck shell=bash
# Source after scripts/env.sh. All individual settings can be overridden.
# The bare Rust binary deliberately leaves kernel experiments opt-in.
# fast is the earlier name of overfitting. Later tests see the new name.
if [[ ${GB10_PROFILE-} == fast ]]; then GB10_PROFILE=overfitting; fi
export GB10_PROFILE="${GB10_PROFILE:-overfitting}"
case "$GB10_PROFILE" in
    raw) return 0 ;;
    overfitting|q5|fp8|bf16) ;;
    *) echo "Choose GB10_PROFILE=overfitting, q5, fp8, bf16 or raw." >&2; return 2 ;;
esac
export GB10_DRAFTER="${GB10_DRAFTER:-auto}"
width=7
if [[ $GB10_DRAFTER == none ]] || {
    [[ $GB10_DRAFTER == auto && -z "${DFLASH2-}" && ! -f "$INKLING_SNAPSHOT/mtp.safetensors" ]]
}; then
    width=0
fi
export GB10_WIDTH="${GB10_WIDTH:-$width}"
unset width
export GB10_DRAFT_BITS="${GB10_DRAFT_BITS:-4}"
export GB10_DRAFT_SCREEN="${GB10_DRAFT_SCREEN:-4}"
export GB10_AUTO="${GB10_AUTO:-1}"
export GB10_THRESHOLD="${GB10_THRESHOLD:-0.40}"
export GB10_SURPRISE="${GB10_SURPRISE:-1}"
export GB10_FRAME="${GB10_FRAME:-1}"
export GB10_TIGHT="${GB10_TIGHT:-15}"
export GB10_PREFILL_TILE="${GB10_PREFILL_TILE:-3}"
export GB10_BLEND="${GB10_BLEND:-1}"
export GB10_SCALE6="${GB10_SCALE6:-1}"
# Exact scheduling of the verification graph (same token IDs and logits):
# listed kernels start while their predecessor drains and request their
# first weight bytes before waiting (bytes per expert warp and per dense
# tile), the attention-side controller blends share launches, controller
# gates leave cuBLAS for a bitwise-equal kernel. GB10_PIPE (sampling queued
# behind the graph without a host round trip) measured no gain and stays off.
export GB10_EARLY="${GB10_EARLY:-1}"
export GB10_WARM_EXPERTS="${GB10_WARM_EXPERTS:-4096}"
export GB10_WARM="${GB10_WARM:-4096}"
export GB10_BLEND3="${GB10_BLEND3:-1}"
export GB10_GATES="${GB10_GATES:-1}"
case "$GB10_PROFILE" in
    overfitting|q5)
        # q5 keeps the overfitting verifier and drafter, changing only these
        # weight layouts and the derived read of older global rows.
        if [[ $GB10_PROFILE == q5 ]]; then
            export GB10_MX="${GB10_MX:-5}"
            export GB10_DENSE="${GB10_DENSE:-5}"
            export GB10_COLD_BITS="${GB10_COLD_BITS:-3}"
        fi
        if [[ $GB10_DRAFT_BITS == 4 ]]; then
            export GB10_DRAFT_ATTN="${GB10_DRAFT_ATTN:-6}"
        fi
        export GB10_MX="${GB10_MX:-6}"
        export GB10_DENSE="${GB10_DENSE:-6}"
        export GB10_HEAD="${GB10_HEAD:-4}"
        if [[ $GB10_HEAD == 4 ]]; then
            export GB10_HEAD_REFINE="${GB10_HEAD_REFINE:-8}"
        fi
        export GB10_EXTEND="${GB10_EXTEND:-1}"
        export GB10_GREEDY_SCREEN="${GB10_GREEDY_SCREEN:-8}"
        export GB10_KV4="${GB10_KV4:-1}"
        export GB10_HOT="${GB10_HOT:-16384}"
        export GB10_COLD_BITS="${GB10_COLD_BITS:-43}"
        export GB10_PARTS="${GB10_PARTS:-128}"
        # Split a question over the history (1), but read it from the
        # canonical FP8 rows. Replies read older rows through the far view
        # (overfitting, below) or the packed view (q5, or GB10_FAR=0).
        # Reading the question through the packed view (2) cost about
        # six points of long-document lookup accuracy from 246K tokens
        # on at an unchanged round time.
        export GB10_BRIDGE="${GB10_BRIDGE:-1}"
        export GB10_FAST_FILL="${GB10_FAST_FILL:-1}"
        export GB10_PAIR="${GB10_PAIR:-1}"
        export GB10_RELATIVE="${GB10_RELATIVE:-1}"
        # A verification round reads no packed values for distant tiles
        # whose packed-key scores stay 12 nats below every row's known
        # maximum. Measured with 4-bit keys only, so not for q5.
        if [[ $GB10_PROFILE == overfitting ]]; then
            export GB10_SCREEN_SKIP="${GB10_SCREEN_SKIP:-12}"
            # Distant tiles through the rotated bit-plane view (far.cuh):
            # a 2-bit key screen, wider codes only for tiles near a row's
            # maximum. GB10_FAR=0 restores the screened packed view above.
            export GB10_FAR="${GB10_FAR:-1}"
            # Learned-chain cutoffs at long context (session.rs): never
            # below GB10_FLOOR, which binds from about 280K tokens on, and
            # there GB10_SIXTH from the proposal that makes the sixth row,
            # which costs the far reader a second stripe of query rows.
            # Fitted by replaying traced rounds at 1,046,000 and 966,000.
            # (GB10_STRIPE is a different setting: the scan kernels' tile
            # interleaving, on by default.)
            export GB10_FLOOR="${GB10_FLOOR:-0.26}"
            export GB10_SIXTH="${GB10_SIXTH:-0.50}"
        fi
        ;;
    fp8|bf16)
        # Both retain original expert codes and BF16 projection values.
        # In fp8 only the cache uses the narrower floating-point format.
        export GB10_MX="${GB10_MX:-8}"
        export GB10_DENSE="${GB10_DENSE:-12}"
        export GB10_HEAD="${GB10_HEAD:-12}"
        export GB10_GUARD="${GB10_GUARD:-1}"
        export GB10_BRIDGE="${GB10_BRIDGE:-1}"
        if [[ $GB10_PROFILE == bf16 ]]; then
            export GB10_BF16_KV="${GB10_BF16_KV:-1}"
        else
            export GB10_RELATIVE="${GB10_RELATIVE:-1}"
        fi
        ;;
esac
