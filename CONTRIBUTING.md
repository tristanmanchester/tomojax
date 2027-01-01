# Contributing to TomoJAX

In every change, state the input and geometry, the expected result, what changed, and how you checked it. Check reconstruction or pose error alongside residuals and timings.

## Set up development

With Python 3.12 and [uv](https://docs.astral.sh/uv/getting-started/installation/), run this from the worktree root.

```bash
./tools/worktree_setup.sh
```

The script installs the locked development dependencies with `cuda12` when `nvidia-smi` succeeds on Linux and with `cpu` otherwise. Use `--cpu` or `--cuda` to select an extra explicitly, and `--dry-run` to preview the setup.

The development environment includes Z3. Install g++ for the host CUDA tests and [Elan](https://github.com/leanprover/elan) for the Lean checks in the merge gate. The first `just lean-check` downloads the pinned toolchain and Mathlib dependencies.

In T3 Code, add a project script with `./tools/worktree_setup.sh` as its command and enable `runOnWorktreeCreate` to run it when T3 creates a worktree.

The setup script and just recipes honor `TMPDIR`. By default, they use a per-user directory on `$SCRATCH` or a mounted Linux filesystem labeled `scratch` for large build and test files. Without writable scratch they use `$HOME/.cache/tomojax-tmp`. Cargo builds into this checkout's `studio/target/` by default.

To install optional groups, run `uv sync --locked --extra cpu --dev --group examples` for figures or use `--group benchmark` for comparison libraries. Use `--extra cuda12` for a CUDA environment. See [bench/README.md](bench/README.md).

The [just](https://github.com/casey/just) recipes below run with `uv run --no-sync` so they keep your chosen CPU or CUDA extra. `uv sync` removes manually installed packages such as a locally built TIGRE; keep comparison builds in a separate environment or reinstall them afterwards. You can also run the underlying commands directly from [justfile](justfile).

To enable Git hooks in this checkout, run `uv run --no-sync prek install`. Run the hooks on every tracked file with `uv run --no-sync prek run --all-files`.

## Run checks

| Command | Purpose |
| --- | --- |
| `just format` | Format and auto-fix lint issues with Ruff |
| `just pre-merge [COMMIT]` | Run the CPU and CUDA merge checks in parallel on a clean checkout. Defaults to `HEAD` |
| `just merge-gate` | Local CPU merge gate with lockfile sync, ratchets, wire drift, docs, Lean proofs and mutations, `ci-tests` (`not gpu and not slow`), and software-rendered Studio screenshots |
| `just edit-check` | Check formatting, lint and types across the project in parallel |
| `just contract-check` | Check architecture, API and code-health records, solver mutations, CPU test selection, documentation vocabulary and generated wire files |
| `just fast-check` | Run both checks above and the import checks in parallel, with GPUs hidden |
| `just formal-check` | [Lean proofs, Z3 checks and CPU comparisons](formal/README.md) for projectors, pose derivatives, cone pruning and slabs, TV, CGLS, SPDHG, ring correction, alignment and view sharing |
| `just surface-check` | Read-only format, lint, and public-import checks, CLI and accelerator smoke checks, and surface tests excluding `numerical` and `gpu` (omits `ty`, `lint-imports`, and unconditional architecture tests) |
| `just test` | Every CPU test, in parallel, including the alignment fits marked `slow` |
| `just test-cov` | The same tests with branch coverage |
| `just docstrings` | Validate NumPy-style public API docstrings |
| `just docs` | Build the Python reference HTML into `.artifacts/docs/` and generate the site's API pages |
| `just site` | Sync Markdown guides, generate API pages with `griffe`, and build `tomojax.dev` in `site/`. The Site workflow runs the same steps and deploys on a push to `main` that changes a guide, an image, the package source or `site/` |
| `just audit` | Check the locked dependencies against OSV for known vulnerabilities and adverse project statuses. Requires network access. |
| `just typecheck` | Run `ty check` on `src/tomojax/`, `tools/`, `tests/`, `bench/` and `examples/`. New warnings fail the check. |
| `just imports` | Check dependency layers, cross-module private-name imports, and public-import guardrails |
| `just examples` | Run the public projection and reconstruction example |
| `just package` | Build sdist and wheel, run `twine check --strict`, and smoke-test the installed wheel |
| `just ci` | CPU gate: static checks, package build and smoke test, example, the CPU tests except those marked `slow`, and small analytic benchmarks |
| `just qualify-gpu` | Check one local CUDA GPU against physical ray matrices, analytic data, and ASTRA. Requires the [benchmark dependencies](bench/README.md#repeat-the-single-gpu-checks). |
| `just test-cuda [COMMIT]` | Run CUDA tests, slow functional tests and four-device CPU sharding alongside the CPU gate |
| `just test-cuda-full [COMMIT]` | Run every test with CUDA visible, including cold GPU memory probes and multi-GiB storage tests, plus CPU sharding |
| `just test-sharding` | Check how the solvers divide views and combine results on four logical CPU devices |
| `just test-cuda-multi [COMMIT]` | Run the device sharing tests on two or more local GPUs |
| `just guardrails` | Update the public API and code-health ratchet records after an intentional change |
| `just studio-check` | Studio's `cargo fmt --check`, Clippy with `-D warnings`, workspace tests, and live-worker workflows on Rust 1.99.1 (with GPUs hidden) |
| `just studio-verify` | Build Studio and capture each workspace headless into `.artifacts/studio-snap/`, failing on a missing or blank image |

`just check` formats files before running checks. Use `just ci` for read-only validation. Mark tests that take more than about 10 seconds on a CPU as `slow`. The CUDA gate starts slow functional tests first. See [test selection](tests/README.md#select-a-focused-check) for backend and stress markers. Package recipes overwrite `dist/`, so store release artifacts elsewhere.

For changes to the PyTorch bridge, run the checks below with CUDA PyTorch, DeepInverse, and pytest installed in the same environment as TomoJAX. The [RAM 2 setup](docs/learned-reconstruction.md#set-up-the-watch-experiment) lists compatible versions. The bridge tests need no model weights. Point ty at that environment so it checks the actual autograd signatures. Pytest skips the bridge when PyTorch is absent.

```bash
uv run --no-sync ty check --python "$(command -v python)" src/tomojax/torch.py tests/test_torch.py
python -m pytest -q -rs tests/test_torch.py
```

For numerical changes, save a baseline before editing and compare the same cases afterwards. Add `--quick` to the first command for smaller CPU cases.

```bash
python tools/check_numerical_equivalence.py --save-baseline before.npz
python tools/check_numerical_equivalence.py --compare-baseline before.npz
```

The check limits the RMS difference to `1e-3` of the baseline volume's RMS, each voxel difference to `2e-3` of the phantom's contrast and each fitted translation difference to `0.01` voxel. It also checks the error against ground truth, allowing `--tolerance` plus the error those differences could add.

Before merging, run `just pre-merge HEAD` with an idle GPU. It runs `just merge-gate` and `just test-cuda HEAD` together. The CPU gate covers ordinary tests. Mark CUDA-only cases with `gpu` and use `cuda` for tests that exercise distinct behavior on both backends. For changes to alignment memory planning or large-file storage, run `just test-cuda-full HEAD` with the CPU gate.

`just merge-gate` syncs its CPU and gallery dependencies into `.venv-cpu` so you can keep CUDA in `.venv`. On Linux, the CPU gate uses bubblewrap to hide graphics devices from every subprocess. Studio renders through Mesa lavapipe. Install `vulkan-swrast` on Arch Linux or `mesa-vulkan-drivers` on Debian-based distributions. The wrapper also accepts a private lavapipe manifest at `$XDG_CACHE_HOME/tomojax/lavapipe/lvp_icd.json`, with `~/.cache` as the default cache directory.

`tools/smoke_installed_wheel.py` creates a disposable environment outside the repository, installs the built wheel without a package cache (requiring a real GPU under `--extra cuda12`), and runs `simulate`, `reconstruct`, and `inspect --preview-dir` (checking the three central PNG previews).

## Check GPU results for a release

Run `just merge-gate` and `just test-cuda-full HEAD` on the commit you plan to tag. The CUDA command checks that the working tree is clean and matches the named revision. Omit `HEAD` to test local edits. Leave the first visible GPU idle for the memory measurements. Set `CUDA_VISIBLE_DEVICES` to select the cards.

For changes to device sharing, run `just test-cuda-multi HEAD` on a machine with at least two NVIDIA GPUs. On a fresh host, check out the same commit and run `just setup --cuda` first. The CPU tests check how work is divided. The hardware run also checks transfers between cards and CUDA kernels on each card.

Keep the commit ID, GPU models, driver version, and test summaries with the release evidence. If a change affects numerical results, include the baseline commit and the reconstruction and pose errors from the equivalence check.

The [GPU qualification workflow](.github/workflows/gpu.yml) runs a smaller comparison on one GPU. To enable it, set the repository variable `TOMOJAX_GPU_RUNNER` to the label of an isolated Linux x86-64 runner with an NVIDIA driver for CUDA 12. The job runs on pushes to `main` and manual dispatches on `main`. It skips when the variable is unset. Check the commit ID and download the JUnit and benchmark records from the run. A skipped job supplies no GPU evidence.

For an independent check, give a reviewer the revision and the [reproduction commands](bench/README.md#repeat-the-single-gpu-checks). Record the hardware, versions, errors, and timing samples they report.

## Make a release

1. Update the version in `pyproject.toml` and `src/tomojax/_version.py`, then refresh `uv.lock`. Set the version and release date in `CITATION.cff` and add a matching `## <version> (<date>)` heading to `CHANGELOG.md`.
2. Run `just merge-gate` and `just test-cuda-full HEAD` on that commit, then push to `main`.
3. The push starts CI. Optionally run `gh workflow run Release --ref main` for TestPyPI. Release waits for CI on that commit and stages its tested distributions. If the artifacts have expired, rerun CI on that commit first.
4. Tag the same commit with `git tag v<version> <commit> && git push origin v<version>`. Release checks the package version and requires a successful full CI run on that commit on `main`. It publishes the tested wheel and sdist and the Linux x86-64, Linux Arm64 and macOS Arm64 Studio wheels through the tag-restricted `pypi` environment. The GitHub release includes the Studio tarballs and the version's changelog section. Versions containing `a`, `b`, `rc`, or `dev` are marked as pre-releases.

PyPI accepts each version once; fix a failed release with a new version number.

## Engineering conventions

- Import application code through public module roots or `.api` facades. Keep CLI orchestration separate from numerical code and follow the [import contracts](.importlinter). Keep alignment orchestration separate from the private joint solver. `tools/check_public_imports.py` also rejects importing `_private` functions, classes, or constants from another TomoJAX module. White-box unit tests may import private modules with an explicit `check-public-imports: allow-private` comment; do not export internals just for tests.
- Keep geometry explicit: Python volumes use `(z, y, x)`, projections use `(view, v, u)`, and voxel and detector spacings share one physical length unit. Document parameter frames and units at API boundaries.
- Keep backprojectors as exact transposes of their forward projectors. Test numerical changes against independent analytic or dense references, including shifted, anisotropic, tilted, odd-sized, and boundary cases.
- Validate inputs before expensive work. Reject malformed metadata instead of silently discarding it, and never report a failed solve as success.
- Keep solver defaults and result semantics stable unless a change is tested and recorded in the [changelog](CHANGELOG.md).
- Add regression tests for correctness bugs. Avoid tests that mirror implementation details or rely on host-dependent timing thresholds.

## Design rules

TomoJAX should feel like one small, consistent tool. Check API changes against these rules:

- **One vocabulary.** Each concept has one name across Python, the CLI, and the docs: `method`, `iterations`, `tv_weight`, `nonnegative`, `fit`, `poses`. CLI flags are the Python keywords with hyphens. Internal names (profiles, schedules, solver stages) stay internal.
- **One way to do a thing.** No aliases, no duplicate option spellings, and no modes that merely change defaults.
- **Small interfaces, deep modules.** Hide implementation detail behind small entry points. Compute settings from the data rather than adding options; add a config field only with a clear reason. Export user-facing calls from package roots and expert helpers from `.api`.
- **Keyword-only options.** Accept at most one or two positional arguments for the main subject (`tj.reconstruct(scan, "cgls", iterations=50)`); make all other options keyword-only.
- **Results carry their context.** Return objects that bundle their geometry and settings rather than bare arrays plus separate metadata.
- **Fix the method, don't wrap it.** When a method gets a case wrong, fix its model or statistics instead of detecting the case and bypassing it. For example, do not paper over pose bias on aligned scans with a thresholded "consistency guard" that discards small updates discontinuously; fix the estimator itself with noise-weighted residuals, observability-scaled regularization, and reported uncertainties.
- **A helper earns its name** by having two or more callers, being tested on its own, or naming a concept its caller should not need to know. Keep single-use helpers inline.
- **Fixed CLI shape.** File-producing commands take `tomojax <command> INPUT -o OUTPUT`, refuse to overwrite existing outputs without `--force`, and use exit codes 0 (success), 1 (failure), 2 (usage error), and 130 (interrupted). Keep `--help` short and put expert settings in `--config` TOML files. Interactive and server entry points (`inspect`, `simulate`, `serve`, `mcp`, `studio`) omit `-o` or `INPUT` where not applicable.

`tests/test_architecture.py` enforces the mechanical checks:

- The public API matches `tests/guardrails/api_surface.txt`, so API changes appear in diff review.
- The ratchets in `tests/guardrails/ratchets.json` may decrease but never rise: `*Config` fields, exported names, CLI flags, files over 800 lines, functions over 100 lines (excluding docstrings), explicit `Any`, `cast()` calls, broad `except` handlers, CUDA kernels and compile-time switches, environment-variable reads, lint suppressions, complexity counts, single-use private helpers, `params5_mentions`, `string_normalizers`, `jaxlib_private_imports`, positional options on public APIs, first-device assumptions, private imports in tests, and in Studio's Rust sources, lint `allow` attributes, files over 800 lines, and functions over 100 lines. `python tools/guardrails.py` also prints lines per package, for information.
- CLI flags map cleanly to Python keywords, and `--help` stays concise.

The reconstruction ratchets name each function with open reports, dictionary
state, unrestricted choices, unchecked callbacks or untyped keyword options.
For new solver code, give state named fields, describe fixed diagnostic keys
with `TypedDict`, and match every method with an `assert_never` fallback.
Keep free-form input metadata at the boundary.

The fast checks give feedback on mistakes without waiting for JAX compilation
or a GPU. The mutation test checks that ty rejects wrong field names,
termination values and array roles. The selected method determines which
settings apply, so `method_config` also validates them at runtime. For example,
`tv_weight` is a known keyword but CGLS rejects it. Numerical comparisons and
recovery tests still check reconstruction accuracy and checkpoint behavior.

After an intentional change (or when a ratchet drops), run `just guardrails` and commit the updated records. Do not raise a ratchet to make a change pass; fix the code instead, or explain why the debt is justified in the commit message.

## Documentation and figures

Write public API docstrings in NumPy style with `Parameters`, `Returns` (or `Yields`), and `Raises` sections, stating array shapes, coordinate frames, and units at boundaries. Include short `Examples` on main workflow entry points. Run `just docstrings` to validate coverage and `just docs` to build the HTML reference and generate the site's API pages.

Keep user guides in `docs/` (using US English consistently across code, CLI, schemas, and prose) and module-level interfaces in each package's `README.md`. Check commands against the actual CLI and public API.

The README watch figures come from [examples/reconstruct_watch.py](examples/reconstruct_watch.py), [examples/align_watch.py](examples/align_watch.py), and [examples/render_watch.py](examples/render_watch.py). Record the image scales in the accompanying JSON files and describe how to reproduce the figures in [images/README.md](images/README.md).

## Repository layout and benchmark records

| Location | Contents |
| --- | --- |
| `src/tomojax/` | Installable library, CLI, Python numerical executor (`serve`), and launchers for Studio (`studio`) and MCP (`mcp`) |
| `studio/` | Rust workspace: desktop app (`tomojax-studio`), shared core (`studio-core`), worker and MCP server (`tomojax-worker`), storage/pixel I/O (`tomojax-io`), and durable jobs (`tomojax-jobs`); see [studio/README.md](studio/README.md#verification) for `cargo` checks |
| `plugins/` | Claude Code plugin wrapping `tomojax mcp` and workflow skills |
| `site/` | Documentation website (`tomojax.dev`) generated from repository Markdown and docstrings |
| `tests/` | Public behavior, numerical, and GPU regression tests, plus Z3 models and counterexamples |
| `formal/` | Lean proofs and the [formal verification guide](formal/README.md) |
| `examples/` | Small runnable public API examples |
| `tools/` | Development and packaging checks |
| `docs/` | User guides and measured benchmarks |
| `bench/` | Comparison drivers (not part of the installed package) |
| `images/` | Presentation figures |
| `.artifacts/` | Ignored local runs, logs, and build outputs |

Keep raw benchmark records out of the repository. Benchmark scripts write under `bench/results/` (gitignored); attach any raw JSON files a reviewer needs to the PR or issue. [Measurements](docs/measurements.md) summarizes published speed, accuracy, scaling, and memory results with their conditions (full runner commands are in [bench/README.md](bench/README.md)). When adding new performance numbers, report reconstruction quality alongside cold time, warm time, and peak GPU memory.

## Add an export format

1. Write a block writer and add one `Format` entry to `FORMATS` in
   `src/tomojax/io/_export_formats.py`. Specify the suffixes, file layout,
   supported options and what independent readers recover. A file with an
   embedded record also supplies its record reader. The planner validates those
   options for Python, the CLI, the worker and MCP.
2. Extend the independent readback in `tests/test_export.py` for the format.
   The parameterized test exercises every table entry, each stack axis and
   widths 1, 8 and 11. Add the consumer to `tools/check_export_readers.py` to
   check which calibration and sample values survive import.
3. Run `uv run python tools/build_wire_options.py`, then
   `uv run python tools/build_wire_schemas.py`. Their `--check` modes fail on
   stale client metadata, schemas or the format table in `docs/export.md`.
4. Run `uv run pytest tests/test_export.py`, `just interop` and
   `just fast-check`. The temporary-format test exercises dispatch, inspection,
   the CLI and generated field descriptions. It installs the extra writer and
   its regenerated description in a temporary checkout, then runs MCP and its
   JSON Lines worker against it. They must reject unsupported options and plan
   and write the new format. `just studio-check` exercises the catalog fields
   for volumes and masks. `just studio-verify` queues the same test-only
   format, TIFF, a slice directory and an OME-Zarr pyramid from Studio. It
   compares their decoded samples with CLI exports.
