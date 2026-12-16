#!/usr/bin/env bash
# Run the same single-GPU checks in a checkout and in GitHub Actions.
set -euo pipefail
export JAX_PLATFORMS=cuda,cpu
out=.artifacts/gpu-qualification
mkdir -p "$out"

uv run --no-sync python -c 'import jax; print(jax.devices("gpu"))'
uv run --no-sync pytest -q -rs --junitxml="$out/tests.xml" \
    tests/test_formal_pose.py \
    tests/test_joseph_projector.py::test_cuda_rounded_crossing_matches_forward_tap \
    tests/test_joseph_projector.py::test_plane_operators_match_independent_physical_ray_matrix \
    tests/test_joseph_projector.py::test_plane_cgls_matches_independent_damped_system_with_tail_batch \
    tests/test_joseph_projector.py::test_long_oblique_planes_and_gather_bounds_agree_with_autodiff \
    tests/test_joseph_projector.py::test_gather_clipped_to_small_shifted_detector_matches_physical_matrix
uv run --no-sync python bench/reconstruction_benchmark.py \
    --sizes 32,64,128 --views 180 --repeats 7 --output "$out/fbp.json"
uv run --no-sync python bench/compare_projectors.py \
    --sizes 32,64 --views 60 --repeats 5 --libraries tomojax,astra --output "$out/projectors.json"
