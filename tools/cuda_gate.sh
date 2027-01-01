#!/usr/bin/env bash
# Run in the selected uv environment. A named commit certifies a clean checkout.
set -euo pipefail

mode=$1
if [[ -n ${2:-} ]]; then
    revision=$(git rev-parse --verify --end-of-options "$2^{commit}")
    if [[ $revision != "$(git rev-parse HEAD)" || -n $(git status --porcelain) ]]; then
        echo "Check out $2 with a clean working tree, or omit the commit to test local edits." >&2
        exit 1
    fi
fi
unset TOMOJAX_TEST_SHARD
export JAX_PLATFORMS=cuda,cpu MPLBACKEND=Agg
out=.artifacts/cuda
mkdir -p "$out"
uv run --no-sync python - "$mode" <<'PY'
import sys

import jax

devices = jax.local_devices(backend="gpu")
print("Local CUDA devices", devices)
if sys.argv[1] == "multi" and len(devices) < 2:
    sys.exit("test-cuda-multi needs at least two visible GPUs. Use just test-sharding on CPU.")
PY
TOMOJAX_REQUIRE_CUDA=1 uv run --no-sync python tools/smoke_accelerator.py
if [[ $mode == multi ]]; then
    exec uv run --no-sync pytest -q -rfEs -m multi_device --junitxml="$out/multi.xml"
fi

# These tests launch their own CUDA processes and need an idle card.
case "$mode" in
    merge) exclusive='fresh_gpu and not stress' ;;
    full) exclusive='fresh_gpu' ;;
    *) echo "Unknown CUDA gate: $mode" >&2; exit 2 ;;
esac

cards=${CUDA_VISIBLE_DEVICES:-0}
CUDA_VISIBLE_DEVICES=${cards%%,*} \
    uv run --no-sync pytest -q -rfEs -m "$exclusive" --junitxml="$out/fresh.xml"
exec just "cuda-$mode"
