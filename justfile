set dotenv-load := false

# Keep large test files on scratch when available. Respect an explicit TMPDIR.
export TMPDIR := if env("TMPDIR", "") == "" { `./tools/worktree_tmpdir.sh` } else { env("TMPDIR") }

benchmark_scripts := "bench"
studio_toolchain := "1.99.1"

# CPU tests run on one worker per two logical CPUs, each pinned to its share of the cores
# (tests/conftest.py) and handed one test at a time, the slow ones first.
parallel := "-n " + `echo $(( ($(nproc) + 1) / 2 ))` + " --maxschedchunk 1"

# Each GPU worker needs a CPU and about 1.3 GiB on the first card.
# tests/conftest.py pins each worker and caps its JAX pool.
gpu_parallel := "-n " + `(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null || echo 0) | awk -v cpus="$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)" 'NR == 1 { by_mem = int($1 / 1300); print (by_mem < cpus ? by_mem : cpus) }'` + " --dist worksteal"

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

typecheck:
    uv run --no-sync ty check

lock-check:
    uv lock --check

imports:
    uv run --no-sync lint-imports --config .importlinter
    uv run --no-sync python tools/check_public_imports.py

test:
    JAX_PLATFORMS=cpu uv run --no-sync pytest -q -m "not gpu" {{parallel}}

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
[parallel]
studio-check: studio-lint studio-tests studio-workflows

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

# The worker and application workflows hosted CI runs against the real worker and .venv.
[env("RUSTUP_TOOLCHAIN", studio_toolchain)]
[env("TOMOJAX_TEST_PYTHON", justfile_directory() / ".venv/bin/python")]
studio-workflows: studio-test-build
    cargo test --locked --manifest-path studio/Cargo.toml --workspace --test inline_executor -- --ignored
    cargo test --locked --manifest-path studio/Cargo.toml --workspace --test jobs -- --ignored --test-threads=1
    cargo test --locked --manifest-path studio/Cargo.toml --workspace --test worker_contract -- --ignored
    cargo test --locked --manifest-path studio/Cargo.toml --workspace --bin tomojax-studio real_application -- --ignored

# Build Studio and capture every workspace headless into .artifacts/studio-snap.
[env("RUSTUP_TOOLCHAIN", studio_toolchain)]
studio-verify:
    uv run --no-sync python tools/verify_studio.py --build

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

accelerator-smoke-cuda: (with-gpu-lock "accelerator-smoke-cuda-unlocked")

test-cuda: (with-gpu-lock "test-cuda-unlocked")

# Hold one lock for the entire suite, including its CUDA smoke check.
[private]
with-gpu-lock recipe:
    #!/bin/sh
    set -eu
    set -- {{quote(just_executable())}} --justfile {{quote(justfile())}} {{quote(recipe)}}
    if command -v flock >/dev/null 2>&1; then
        mkdir -p -- "$HOME/.cache"
        exec flock "$HOME/.cache/tomojax-gpu.lock" "$@"
    fi
    exec "$@"

[private]
accelerator-smoke-cuda-unlocked:
    TOMOJAX_REQUIRE_CUDA=1 uv run --no-sync python tools/smoke_accelerator.py

# Run every test with CUDA visible, including unmarked accelerator paths.
# Keep the shared workers' failure list separate from concurrent CPU checks.
[private]
test-cuda-unlocked: accelerator-smoke-cuda-unlocked
    #!/bin/sh
    set -eu
    uv run --no-sync pytest -q -m fresh_gpu
    set -- uv run --no-sync pytest -q -o cache_dir=.pytest_cache/cuda -m "not fresh_gpu"
    if "$@" --cache-clear {{gpu_parallel}}; then
        exit 0
    else
        status=$?
    fi
    # pytest exit 1 reports failing tests. Collection errors, interrupts and
    # internal errors cannot be verified by rerunning a list of failed tests.
    [ "$status" -eq 1 ] || exit "$status"
    exec "$@" --last-failed --last-failed-no-failures none

benchmark-smoke:
    JAX_PLATFORMS=cpu uv run --no-sync python bench/compare_projectors.py --libraries tomojax --sizes 32 --views 30 --repeats 1
    JAX_PLATFORMS=cpu uv run --no-sync python bench/reconstruction_benchmark.py --sizes 32 --views 60 --repeats 1
    JAX_PLATFORMS=cpu uv run --no-sync python bench/workflow_benchmark.py --sizes 16 --geometries parallel --methods fista spdhg --repeats 1

check: format lint typecheck imports test

[parallel]
fast-check: format-check lint fast-typecheck imports architecture-check

[private]
format-check:
    uv run --no-sync ruff format --check src tests tools examples {{benchmark_scripts}}

[private]
fast-typecheck:
    uv run --no-sync ty check --output-format concise

[private]
architecture-check:
    JAX_PLATFORMS=cpu uv run --no-sync pytest -q tests/test_architecture.py

# The installed wheel runs in a temporary CPU environment. The checkout smoke
# tests share the selected accelerator and run in sequence.
[private]
[parallel]
ci-preflight: lock-check format-check lint typecheck docstrings imports package

[parallel]
ci: ci-preflight ci-smokes ci-tests benchmark-smoke

[private]
ci-smokes: smoke examples accelerator-smoke

[private]
ci-tests:
    JAX_PLATFORMS=cpu uv run --no-sync pytest -q tests -m "not gpu and not slow" {{parallel}}

# Full local merge gate on a CUDA machine. ci includes the architecture
# ratchets, formatting, types, imports, and docstrings.
merge-gate:
    uv sync --locked --extra cuda12 --dev
    uv run --no-sync python tools/build_wire_options.py --check
    uv run --no-sync python tools/build_wire_schemas.py --check
    just docs studio-check ci test-cuda studio-verify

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
