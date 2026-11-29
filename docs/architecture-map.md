# TomoJAX architecture map

Use the same names across interfaces, including `method`, `iterations`, `tv_weight`, `nonnegative`, `fit` and `poses`. CLI flags hyphenate Python keywords, as in `--tv-weight`. [Contributing guide](../CONTRIBUTING.md#design-rules)

![TomoJAX architecture layers showing the Python API, CLI, Studio, and MCP entry points above tomojax-worker, tomojax serve, and the layered Python library.](images/architecture-map.svg)

## Entry points

| Surface | Where to work |
| --- | --- |
| Python library | `import tomojax as tj` exposes `tj.load`, `tj.reconstruct`, `tj.align` and related operations. Import through package roots or expert `.api` facades. [`src/tomojax/`](../src/tomojax/) · [IO](../src/tomojax/io/) · [Projection](../src/tomojax/forward/) · [Reconstruction](../src/tomojax/recon/) · [Alignment](../src/tomojax/alignment/) |
| CLI | Command dispatch, argument parsing, TOML configuration and file-oriented workflows sit above the Python API. [`src/tomojax/cli/`](../src/tomojax/cli/) · [`main.py`](../src/tomojax/cli/main.py) |
| JSONL worker (`tomojax-worker`) | Rust worker serving bounded NPY/HDF5 pixel planes, file browsing and transfers, durable `process`/`slurm` jobs, and the managed Python executor over local pipes or SSH. [`tomojax-worker`](../studio/crates/tomojax-worker/) · [`tomojax-io`](../studio/crates/tomojax-io/) · [`tomojax-jobs`](../studio/crates/tomojax-jobs/) · [Worker protocol](protocol.md) |
| Python executor (`tomojax serve`) | Python JSON Lines executor owning session handles, validation, numerical operations, progress, and scientific exports behind `tomojax-worker`. [`serve.py`](../src/tomojax/cli/serve.py) · [`transport.py`](../src/tomojax/cli/transport.py) · [Worker protocol](protocol.md) |
| MCP and bundled Skill | `tomojax mcp` launches `tomojax-worker mcp` to expose worker operations, remote connections, and durable jobs to AI agents, and serves guidance from the bundled Skill. Install the Skill with `tomojax skill -o SKILLS_DIR`. [`mcp.py`](../src/tomojax/cli/mcp.py) · [`tomojax-worker/src/mcp/`](../studio/crates/tomojax-worker/src/mcp/) · [`src/tomojax/skill/tomojax/`](../src/tomojax/skill/tomojax/) |
| Studio | `tomojax studio` launches the Rust app. Studio owns projects, durable asset identities, connections, job submission and recovery, and display preferences. [`studio-core`](../studio/crates/studio-core/) (projects, connections, protocol, previews) · [`tomojax-studio`](../studio/crates/tomojax-studio/) (rendering, views, durable job UI) · [Studio architecture](../studio/ARCHITECTURE.md) |

## Library packages

`src/tomojax/__init__.py` resolves each `tj.*` name lazily from one of three private packages. Each package may import those below it in this table, never those above. [Import contracts](../.importlinter)

| Package | Contents |
| --- | --- |
| [`_workflow/`](../src/tomojax/_workflow/) | `tj.reconstruct`, `tj.align`, `tj.project`, `tj.save` and the `tj.load_*` readers in `operations.py`, with the steps they call: settings planning, field of view and region selection, memory estimates, the joint alignment workflow and held-out evaluation. |
| [`_loading/`](../src/tomojax/_loading/) | `tj.load` and `Frames` in `loader.py`, record geometry, frame sources, and `tj.inspect` and `tj.export` in `files.py`. |
| [`_scan/`](../src/tomojax/_scan/) | `Scan`, `Alignment` and `Reconstruction` in `model.py`, `tj.simulate` in `simulation.py`, and ASTRA geometry conversion. |
| Domain packages | `alignment`, `datasets`, `io`, `corrections`, `recon`, `forward`, `backends`, `nuisance`, `motion`, `geometry` and `core`, which the private packages build on. |

Three private modules stay at the root: `_parameters.py` holds the parameter vocabulary every layer shares, `_typed_arrays.py` the array types that public signatures name, and `_version.py` the version.

## Studio workspaces

| Workspace | Responsibilities and starting points |
| --- | --- |
| **Process** | Scan recipe strip (**Load**, **Correct**, **Align**, **Reconstruct**, **Export**) with per-step previews, single-job recipe runs, recipe sharing, TIFF stack prompts, and scan series with Slurm array submission and review. [Step strip](../studio/crates/tomojax-studio/src/ui/steps/mod.rs) · [Series](../studio/crates/tomojax-studio/src/ui/series.rs) · [Inspector](../studio/crates/tomojax-studio/src/ui/inspector.rs) · [Preview control](../studio/crates/tomojax-studio/src/app/previewing.rs) · [Validation and plans](../studio/crates/tomojax-studio/src/app/validation.rs) |
| **Explore** | View volumes in **Planes**, **3D**, **Both**, or **Check against data** modes; measure in physical coordinates; fork a volume's recorded recipe as a new variant; and export results. [Viewer](../studio/crates/tomojax-studio/src/ui/viewer.rs) · [Volume modes](../studio/crates/tomojax-studio/src/ui/viewer/volume.rs) · [Check against data](../studio/crates/tomojax-studio/src/ui/viewer/check.rs) · [Viewing state](../studio/crates/tomojax-studio/src/app/viewing.rs) |
| **Compare** | Inspect paired results side by side, with a split curtain or as a difference. [Viewer](../studio/crates/tomojax-studio/src/ui/viewer.rs) |
| **Jobs** | Track the queue, durable remote and Slurm array jobs, live slice previews, pose tables, and convergence. [Job scheduling](../studio/crates/tomojax-studio/src/app/jobs.rs) · [Durable jobs](../studio/crates/tomojax-studio/src/app/durable.rs) · [Progress views](../studio/crates/tomojax-studio/src/ui/progress.rs) |

## Sources of truth

| Contract | Owner and derived files |
| --- | --- |
| Geometry and frames | The geometry guide defines physical `(x, y, z)`, volume storage `(z, y, x)`, projection storage `(view, v, u)` and positive object rotations in degrees. Grid and detector types and transforms live in the geometry core. [Frame conventions](../src/tomojax/geometry/README.md#frames-and-positive-angles) · [`core/geometry/`](../src/tomojax/core/geometry/) |
| Parameters | Public `*Config` dataclasses own fields and defaults. The options generator produces typed ingress in `wire_options.py` and the operation descriptions in `parameters.json` that Studio uses for forms. [Reconstruction configs](../src/tomojax/recon/) · [`AlignConfig`](../src/tomojax/alignment/_config.py) · [Generator](../tools/build_wire_options.py) · [Wire options](../src/tomojax/cli/wire_options.py) · [Parameter descriptions](../src/tomojax/cli/parameters.json) |
| Protocol schemas | Python wire types define envelopes, operations, products, arrays and progress. The schema generator exports their JSON Schema contract. [`envelope.py`](../src/tomojax/cli/envelope.py) · [`operations.py`](../src/tomojax/cli/operations.py) · [`products.py`](../src/tomojax/cli/products.py) · [`wire/`](../src/tomojax/wire/) · [Generator](../tools/build_wire_schemas.py) · [Generated schemas](protocol/) |
| Public API and ratchets | Package exports define the API. Architecture tests compare the live surface and code-health counts with the recorded API and ratchets. [Root exports](../src/tomojax/__init__.py) · [API record](../tests/guardrails/api_surface.txt) · [Ratchets](../tests/guardrails/ratchets.json) · [Architecture tests](../tests/test_architecture.py) |
| Studio UI | The app derives `UiModel` from project and live service state. `UiState` holds editable drafts and transient interactions. Views send `UiAction` to the app for project, worker and filesystem effects. [View contract](../studio/crates/tomojax-studio/src/ui/model.rs) · [Action dispatch](../studio/crates/tomojax-studio/src/app/actions.rs) |
