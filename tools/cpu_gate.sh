#!/usr/bin/env bash
# Keep the Linux gate and its subprocesses off graphics and compute devices.
set -euo pipefail
export JAX_PLATFORMS=cpu LIBGL_ALWAYS_SOFTWARE=1
if [[ $(uname -s) != Linux ]]; then exec "$@"; fi
unset CUDA_VISIBLE_DEVICES VK_DRIVER_FILES VK_ICD_FILENAMES
shopt -s nullglob
drivers=(/usr/share/vulkan/icd.d/lvp*.json "${XDG_CACHE_HOME:-$HOME/.cache}"/tomojax/lavapipe/lvp_icd.json)
for driver in "${drivers[@]}"; do
    if [[ -f $driver ]]; then
        export VK_DRIVER_FILES=$driver VK_ICD_FILENAMES=$driver
        break
    fi
done
# Missing software Vulkan must fail a render rather than select a hardware adapter.
export VK_DRIVER_FILES=${VK_DRIVER_FILES:-/dev/null} VK_ICD_FILENAMES=${VK_ICD_FILENAMES:-/dev/null}
unset DISPLAY WAYLAND_DISPLAY
exec bwrap --die-with-parent --bind / / --dev /dev --proc /proc -- "$@"
