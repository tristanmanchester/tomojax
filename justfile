set dotenv-load := false

# Keep large test files on scratch when available. Respect an explicit TMPDIR.
export TMPDIR := if env("TMPDIR", "") == "" { `./tools/worktree_tmpdir.sh` } else { env("TMPDIR") }

benchmark_scripts := "bench"
studio_toolchain := "1.99.1"

# Pin one worker per two available CPUs (tests/conftest.py). OpenMP threads
# are local to each worker. Let nproc count the CPUs in the affinity mask.
parallel := "-n " + `echo $(( ($(env -u OMP_NUM_THREADS nproc) + 1) / 2 ))` + " --maxschedchunk 1"

setup *flags:
    ./tools/worktree_setup.sh {{flags}}

format:
    uv run --no-sync ruff format src tests tools examples {{benchmark_scripts}}
    uv run --no-sync ruff check --fix src tests tools examples {{benchmark_scripts}}

lint:
    uv run --no-sync ruff check src tests tools examples {{benchmark_scripts}}

docstrings:
    JAX_PLATFORMS=cpu uv run --no-sync python tools/check_docstrings.py

docs:
    JAX_PLATFORMS=cpu uv run --no-sync python tools/build_api_docs.py
    uv run --no-project --with "griffe>=1.14" python tools/docs_api.py

typecheck:
    uv run --no-sync ty check --output-format concise

audit:
    uv audit --locked

lock-check:
    uv lock --check

imports:
    uv run --no-sync lint-imports --config .importlinter
    uv run --no-sync python tools/check_public_imports.py

test:
    JAX_PLATFORMS=cpu uv run --no-sync pytest -q -m "not gpu" {{parallel}}

lean-cache:
    python3 tools/check_lean.py --cache

lean-check:
    python3 tools/check_lean.py

z3-check:
    command -v g++ >/dev/null
    JAX_PLATFORMS=cpu uv run --no-sync pytest -q tests/test_formal_cuda.py tests/test_formal_slabs.py tests/test_formal_rounding.py

formal-check: lean-check z3-check
    JAX_PLATFORMS=cpu uv run --no-sync pytest -q -m "not gpu" \
        tests/test_formal_pose.py tests/test_formal_cone.py tests/test_formal_operators.py \
        tests/test_cone_pose_columns.py::test_cone_cell_derivative_preserves_constants_and_boundary_support \
        tests/test_numerical_engines.py::test_tv_incidence_matrix \
        tests/test_solver_runtime.py::test_uneven_device_reduction_with_weights_and_one_penalty \
        tests/test_joseph_projector.py::test_plane_operators_match_independent_physical_ray_matrix \
        tests/test_joseph_gather_host.py::test_gather_support_and_layout_equal_exhaustive_float32_ray_sum \
        tests/test_joseph_gather_host.py::test_interval_clipping_keeps_exact_rounded_coordinate_support \
        tests/test_cone_host_slabs.py::test_slab_window_corners_and_source_plane \
        tests/test_cone_host_slabs.py::test_slab_windows_cover_projected_support \
        tests/test_cone_host_slabs.py::test_slab_sweep_is_the_matched_normal_operator \
        tests/test_alignment_fit.py::test_shared_pose_schur_factor_matches_a_dense_constrained_normal_system \
        tests/test_joint_cone.py::test_rigid_gauge_cancels_common_object_coordinates_in_six_dofs \
        tests/test_joint_cone.py::test_cubic_majorizer_bounds_the_signed_normal_matrix_and_initial_step \
        tests/test_joint_cone.py::test_cubic_majorizer_needs_absolute_weights \
        tests/test_solver_runtime.py::test_spdhg_custom_grid_schur_bound_and_noise_follow_the_shifted_lattice

test-cov:
    JAX_PLATFORMS=cpu uv run --no-sync pytest -q tests -m "not gpu" --cov {{parallel}}

package:
    rm -rf dist
    uv build
    uv run --no-sync twine check --strict dist/*
    uv run --no-sync python tools/smoke_installed_wheel.py

studio-wheel:
    rm -rf dist-studio
    cargo build --locked --release --manifest-path studio/Cargo.toml --package tomojax-studio --package tomojax-worker --features static-hdf5 --target-dir studio/target
    uv run --no-sync python tools/build_studio_wheel.py --out-dir dist-studio --check-static
    uv run --no-sync twine check --strict dist-studio/*.whl

# Run Studio's lints, workspace tests and native worker workflows.
studio-check:
    ./tools/cpu_gate.sh just studio-check-cpu

[private]
[parallel]
studio-check-cpu: studio-lint studio-tests studio-workflows

# Integration tests build both executables. Select workspace features for all
# invocations so the ignored workflows can reuse the linked test binaries.
[private]
[env("RUSTUP_TOOLCHAIN", studio_toolchain)]
studio-test-build:
    cargo test --locked --manifest-path studio/Cargo.toml --workspace --no-run

[private]
[env("RUSTUP_TOOLCHAIN", studio_toolchain)]
studio-tests: studio-test-build
    cargo test --locked --manifest-path studio/Cargo.toml --workspace

# Run the worker and application workflows with the selected project interpreter.
[env("RUSTUP_TOOLCHAIN", studio_toolchain)]
[env("TOMOJAX_TEST_PYTHON", absolute_path(env("UV_PROJECT_ENVIRONMENT", ".venv")) / "bin/python")]
studio-workflows: studio-test-build
    cargo test --locked --manifest-path studio/Cargo.toml --workspace --test inline_executor -- --ignored
    cargo test --locked --manifest-path studio/Cargo.toml --workspace --test jobs -- --ignored --test-threads=1
    cargo test --locked --manifest-path studio/Cargo.toml --workspace --test worker_contract -- --ignored
    cargo test --locked --manifest-path studio/Cargo.toml --workspace --bin tomojax-studio real_application -- --ignored

# Build Studio and capture every workspace headless into .artifacts/studio-snap.
[env("RUSTUP_TOOLCHAIN", studio_toolchain)]
studio-verify:
    ./tools/cpu_gate.sh uv run --no-sync python tools/verify_studio.py --build

# Rebuild the watch-movement Studio project and recapture the README and docs pictures.
[env("RUSTUP_TOOLCHAIN", studio_toolchain)]
studio-gallery *args:
    uv run --no-sync python tools/studio_gallery.py {{args}}

[private]
[env("RUSTUP_TOOLCHAIN", studio_toolchain)]
studio-lint:
    cargo fmt --all --manifest-path studio/Cargo.toml --check
    cargo clippy --locked --manifest-path studio/Cargo.toml --workspace --all-targets -- -D warnings

# Rewrites the ratchet and API-surface records; tests/test_architecture.py is what checks them.
guardrails:
    JAX_PLATFORMS=cpu uv run --no-sync python tools/guardrails.py --write

smoke:
    uv run --no-sync python tools/smoke_cli_workflow.py

examples:
    uv run --no-sync python examples/simulate_and_reconstruct.py

accelerator-smoke:
    uv run --no-sync python tools/smoke_accelerator.py

# Check CUDA against independent references and compare projectors with ASTRA.
qualify-gpu:
    ./tools/qualify_gpu.sh

# Complete the CPU merge gate with CUDA, slow fits and CPU sharding.
test-cuda commit="":
    ./tools/cuda_gate.sh merge {{quote(commit)}}

# Repeat the entire suite on CUDA, including storage and memory stress tests.
test-cuda-full commit="":
    ./tools/cuda_gate.sh full {{quote(commit)}}

# The GPU is free to share after the exclusive probes. Sharding uses CPUs only.
[private]
[parallel]
cuda-merge: (cuda-shared "(gpu or cuda or slow or multi_device) and not fresh_gpu and not stress") test-sharding

[private]
[parallel]
cuda-full: (cuda-shared "not fresh_gpu and not stress") test-sharding cuda-storage

# Give the multi-GiB writers one queue so they never compete with each other.
[private]
cuda-storage:
    uv run --no-sync pytest -q -rfEs -m "stress and not fresh_gpu" --junitxml=.artifacts/cuda/storage.xml

[private]
cuda-shared selection:
    uv run --no-sync pytest -q -rfEs -m {{quote(selection)}} -n "${TOMOJAX_CUDA_WORKERS:-3}" --dist worksteal --junitxml=.artifacts/cuda/suite.xml

# Run the hardware sharing checks on a host with at least two visible GPUs.
test-cuda-multi commit="":
    ./tools/cuda_gate.sh multi {{quote(commit)}}

# Exercise sharding on four logical CPU devices, including slow fits.
test-sharding:
    JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=4 uv run --no-sync pytest -q -rfEs -m "multi_device and not gpu" --junitxml=.artifacts/cuda/sharding.xml

benchmark-smoke:
    JAX_PLATFORMS=cpu uv run --no-sync python bench/compare_projectors.py --libraries tomojax --sizes 32 --views 30 --repeats 1
    JAX_PLATFORMS=cpu uv run --no-sync python bench/reconstruction_benchmark.py --sizes 32 --views 60 --repeats 1
    JAX_PLATFORMS=cpu uv run --no-sync python bench/workflow_benchmark.py --sizes 16 --geometries parallel --methods fista spdhg --repeats 1

check: format lint typecheck imports test

fast-check:
    ./tools/cpu_gate.sh just fast-check-cpu

[private]
[parallel]
fast-check-cpu: edit-check imports contract-check

[parallel]
contract-check: architecture-check wire-check

# Short feedback loop for individual edits. Keep the whole project in ty's view.
[parallel]
edit-check: format-check lint typecheck

[private]
wire-check:
    JAX_PLATFORMS=cpu uv run --no-sync python tools/build_wire_options.py --check
    JAX_PLATFORMS=cpu uv run --no-sync python tools/build_wire_schemas.py --check

[private]
format-check:
    uv run --no-sync ruff format --check src tests tools examples {{benchmark_scripts}}

[private]
architecture-check:
    JAX_PLATFORMS=cpu uv run --no-sync pytest -q tests/test_architecture.py tests/test_ci_selection.py \
        tests/test_static_gates.py::test_solver_contracts_reject_mutations \
        tests/test_vocabulary.py::test_the_docs_code_uses_one_vocabulary

# The installed wheel runs in a temporary CPU environment. The checkout smoke
# tests share the selected accelerator and run in sequence.
[private]
[parallel]
ci-preflight: lock-check format-check lint typecheck docstrings imports contract-check package

ci:
    ./tools/cpu_gate.sh just ci-cpu

[private]
[parallel]
ci-cpu: ci-preflight ci-smokes ci-tests benchmark-smoke

[private]
ci-smokes: smoke examples accelerator-smoke

[private]
ci-tests:
    JAX_PLATFORMS=cpu uv run --no-sync pytest -q tests -m "not gpu and not slow" {{parallel}}

# Run both local merge gates against the same clean checkout.
[parallel]
pre-merge commit="HEAD": merge-gate (test-cuda commit)

# Local CPU merge gate. Keep Rust tests from competing with every pytest worker.
[env("UV_PROJECT_ENVIRONMENT", justfile_directory() / ".venv-cpu")]
[env("RUST_TEST_THREADS", env("RUST_TEST_THREADS", "4"))]
merge-gate:
    ./tools/cpu_gate.sh just merge-sync-cpu

[private]
merge-sync-cpu:
    command -v g++ >/dev/null
    uv sync --locked --extra cpu --dev --group examples
    just merge-checks-cpu

[private]
[parallel]
merge-checks-cpu: merge-static-cpu ci-cpu merge-studio-cpu lean-check

[private]
merge-static-cpu: fast-check-cpu docstrings docs

[private]
[env("RUSTUP_TOOLCHAIN", studio_toolchain)]
merge-studio-cpu: studio-check-cpu
    uv run --no-sync python tools/verify_studio.py --build

surface-check:
    uv lock --check
    uv run --no-sync ruff format --check src tests tools examples {{benchmark_scripts}}
    uv run --no-sync ruff check src tests tools examples {{benchmark_scripts}}
    uv run --no-sync python tools/check_public_imports.py
    uv run --no-sync python tools/smoke_cli_workflow.py
    uv run --no-sync python tools/smoke_accelerator.py
    JAX_PLATFORMS=cpu uv run --no-sync pytest -q -m "surface and not numerical and not gpu" {{parallel}}

# Build the documentation site into site/out: the guides are copied from the
# repository's Markdown and the API pages generated from the source by griffe.
site:
    python3 tools/docs_sync.py
    uv run --no-project --with "griffe>=1.14" python tools/docs_api.py
    cd site && pnpm install --frozen-lockfile && pnpm build

# Independent readers for freshly exported volumes; Java artifacts are cached locally.
interop *args:
    JAX_PLATFORMS=cpu uv run --locked --group interop python tools/check_export_readers.py {{args}}
