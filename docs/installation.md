# Install TomoJAX

TomoJAX supports Python **3.12, 3.13, and 3.14** on Linux (CPU or NVIDIA CUDA 12) and Apple silicon macOS 13+ (CPU). Both CPU and CUDA installs include `imagecodecs` for compressed TIFFs, including LZW-compressed beamline stacks.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and choose the CPU or [CUDA 12](#use-cuda-12) instructions below. Start in a new directory. If you already have a supported environment, activate it and start at `uv pip install`.

## Install a published release

These commands install TomoJAX for CPU use. Add `tomojax-studio` to the install command if you also want the desktop app.

```bash
uv venv --python 3.14
source .venv/bin/activate
uv pip install "tomojax[cpu]"
tomojax --help
```

With standard `venv` and `pip`, create the environment with `python3.14 -m venv .venv`, activate it with `source .venv/bin/activate`, and use `python -m pip install` in place of `uv pip install`.

## Use CUDA 12

On Linux with a working NVIDIA driver, the following commands install TomoJAX and Studio together. Omit `tomojax-studio` if you only need the Python library and CLI.

**Specify the Python version.** Plain `uv venv` can select Python 3.15. TomoJAX 1.0.0 uses CuPy 14.2, which has no wheel for Python 3.15. If `uv` reports that `cupy-cuda12x` has no wheel matching `cp315`, run the commands below in a new directory.

```bash
uv venv --python 3.14
source .venv/bin/activate
uv pip install "tomojax[cuda12]" tomojax-studio
uv pip check
JAX_PLATFORMS=cuda,cpu python -c "import jax; print(jax.devices()); assert jax.default_backend() == 'gpu'"
```

`JAX_PLATFORMS=cuda,cpu` makes CUDA the default and raises an error if it fails to initialize. Keep `cpu` in the list. Streamed reconstructions use JAX callbacks to read data on the host, and joint alignment uses the CPU for small geometry calculations.

The `cuda12` extra installs JAX's CUDA runtime, CuPy, and NVIDIA's runtime and NVRTC wheels for compiling TomoJAX's CUDA C kernels on first use (compiled kernels are cached on disk). These wheels do not replace the system NVIDIA driver. TomoJAX's CUDA kernels, cone beam and alignment included, run on Volta and newer NVIDIA GPUs (compute capability 7.0 and later) with the stock `cuda12` wheels.

## Optional extras and Studio

Combine extras in one install command, such as `tomojax[cuda12,spectra]`:

| Extra | Adds |
| --- | --- |
| `cpu` | JAX CPU backend |
| `zarr` | Write OME-Zarr 0.5 multiscale volumes |
| `cuda12` | JAX CUDA 12 runtime, CuPy, and NVIDIA runtime/NVRTC wheels |
| `fourier-cuda12` | CuPy alone for GPU-accelerated Fourier-slice inversion (`method="fourier"`) alongside `cpu` (automatic backend selection uses NumPy when JAX is on CPU; pass `FourierConfig(backend="cupy")` with a working NVIDIA driver and CUDA runtime) |
| `spectra` | `xraylib` for physical X-ray tube spectra (`corrections.tube_spectrum`) and beam-hardening curves |

The `tomojax-studio` wheel includes [TomoJAX Studio](../studio/README.md) and the worker for [remote sessions](remote.md) and [MCP](mcp.md). If you skipped Studio above, run `uv pip install tomojax-studio` in the same environment. To open the desktop app, run `tomojax studio`.

On Linux (`x86_64` or `aarch64`), Studio requires a Vulkan driver and `libxkbcommon` (plus `libxkbcommon-x11` on X11). On an Apple silicon Mac, Studio reconstructs local projects on the CPU and reaches a GPU on a Linux machine through a [connection](remote.md). The wheel bundles both `tomojax-studio` and `tomojax-worker` with HDF5 statically linked. From a source checkout, build on Linux with Rust **1.99.1** (`uv run --no-sync tomojax studio --build`), or see [build from source](../studio/README.md#build-from-source) for macOS and static-HDF5 Cargo commands.

## Build and install an unreleased wheel

From a source checkout, build the sdist and wheel:

```bash
uv build
```

Then install the built wheel from `dist/` into a fresh environment outside the checkout:

```bash
mkdir /tmp/tomojax-user
cd /tmp/tomojax-user
uv venv --python 3.14
source .venv/bin/activate
uv pip install "/absolute/path/to/tomojax/dist/tomojax-VERSION-py3-none-any.whl[cpu]"
tomojax --help
```

Replace the example path and `VERSION` with the path and version from `uv build`. Use `[cuda12]` for CUDA, or point `uv pip install` at the `.tar.gz` sdist to build in an isolated environment. Both distributions include the GPL-3.0 license. The wheel bundles the CUDA C sources and typing marker. For development setup, see [CONTRIBUTING.md](../CONTRIBUTING.md).

## Verify the installation

Run a small synthetic reconstruction in the activated environment.

```bash
tomojax simulate -o synthetic.nxs --size 32 --n-views 60
tomojax reconstruct synthetic.nxs -o recon.nxs
tomojax inspect recon.nxs --preview-dir previews
```

`inspect` prints `Valid: yes` and writes three central slice previews to `previews/`. Commands refuse to overwrite existing files unless you pass `--force`. Prefix a command with `JAX_PLATFORMS=cpu` to use only the CPU or `JAX_PLATFORMS=cuda,cpu` to require CUDA.

If `tomojax` is not found, check your virtual environment path or activate it with `source .venv/bin/activate`. If CUDA fails to initialize, verify your NVIDIA driver and JAX GPU installation first. If a reconstruction fails with `The CUDA context is lost. Restart the process.`, restart the Python process or worker; a lost CUDA context cannot be recovered in place.

## Maintainer package checks

`tools/smoke_installed_wheel.py` creates a disposable environment outside the checkout, installs the built package without a cache, verifies dependencies and module provenance, requires the requested device, reads an LZW-compressed TIFF, and checks the simulated reconstruction and previews:

```bash
uv run --no-sync twine check --strict dist/*
uv run --no-sync python tools/smoke_installed_wheel.py --python 3.12 --extra cpu
uv run --no-sync python tools/smoke_installed_wheel.py --python 3.12 --extra cuda12
uv run --no-sync python tools/smoke_installed_wheel.py --python 3.12 --artifact sdist
```

Check CPU wheels and sdists on Python 3.12, 3.13, and 3.14, and CUDA wheels on Python 3.12 and 3.14. Pass `--find-links /path/to/wheelhouse` for offline verification (an sdist also needs its build backend in the wheelhouse). Pull requests and pushes to `main` run lint, type checks, package builds, the non-slow CPU test suite (16 shards on Python 3.12), and the uncached wheel/sdist smoke matrix across Python 3.12–3.14 (including the macOS Studio wheel on Apple silicon). Release workflows promote tested artifacts from a passing CI run on that exact commit; CUDA checks run separately on NVIDIA hardware.
