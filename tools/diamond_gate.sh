#!/usr/bin/env bash
# Executed on Wilson by diamond_gate.py. Slurm assigns the cards and CPU cores.
set -euo pipefail
umask 077
root=/dls/tmp/$(id -un)/tomojax-gate
repo=$root/repo.git
work=$root/work
export GIT_TERMINAL_PROMPT=0 HOME=$root/home TMPDIR=$root/tmp
export UV_CACHE_DIR=$root/uv-cache UV_PYTHON_INSTALL_DIR=$root/python
export CARGO_HOME=$root/cargo RUSTUP_HOME=$root/rustup CARGO_TARGET_DIR=$root/target
export PATH="$root/bin:$CARGO_HOME/bin:/dls_sw/apps/gcc/14.2.0/8/bin:/dls_sw/apps/cmake/3.29.5/bin:$PATH"
export HDF5_DIR=/dls_sw/apps/hdf5/1.14.6
export LD_LIBRARY_PATH="/dls_sw/apps/gcc/14.2.0/8/lib64:$HDF5_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export XDG_CACHE_HOME=$root/cache PYTHONDONTWRITEBYTECODE=1
mkdir -p "$HOME" "$TMPDIR" "$root"/{runs,bin}
if [[ $1 == bases ]]; then
    exec 9>"$root/repo.lock"
    flock 9
    if [[ ! -d $repo ]]; then
        git clone --bare --single-branch --branch main https://github.com/tristanmanchester/tomojax "$repo"
    fi
    for commit in "$2" "$3"; do
        if [[ -n $commit ]] && git --git-dir="$repo" cat-file -e "$commit^{commit}" 2>/dev/null; then
            echo "$commit"
        fi
    done
    git --git-dir="$repo" for-each-ref --format='%(objectname)' refs/heads/main refs/gate/current
    exit 0
fi
run=$(dirname "$(realpath "$0")")
if [[ $1 == submit ]]; then
    exec 9>"$root/work.lock"
    flock 9
    if [[ -f $run/commit.bundle ]]; then
        read -r bundled ref < <(git bundle list-heads "$run/commit.bundle")
        [[ $bundled == "$2" ]]
        git --git-dir="$repo" fetch --no-tags "$run/commit.bundle" "$ref"
    fi
    git --git-dir="$repo" update-ref refs/gate/current "$2"
    if [[ ! -e $work/.git ]]; then
        git --git-dir="$repo" worktree prune
        git --git-dir="$repo" worktree add --force --detach "$work" "$2"
    else
        git -C "$work" checkout --force --detach "$2"
    fi
    echo "Diamond gate $2 at $run"
    cd "$work"
    case $3 in
        2) allocation=(--gres=gpu:2 --cpus-per-task=12 --mem=64G) ;;
        4) allocation=(--exclusive --gres=gpu:4 --cpus-per-task=40 --mem=0) ;;
        *) exit 2 ;;
    esac
    exec srun -p k11 --constraint=NVIDIA_V100S --nodes=1 --ntasks=1 "${allocation[@]}" --time=02:00:00 bash "$0" job "$3"
fi

cd "$work"
printf 'Slurm job %s on %s, commit %s\n' "$SLURM_JOB_ID" "$(hostname)" "$(git rev-parse HEAD)"
node=$(mktemp -d /tmp/tomojax-gate.XXXXXXXX)
trap 'rm -rf "$node"' EXIT
export TMPDIR=$node XDG_RUNTIME_DIR=$node/runtime
mkdir -m 700 "$XDG_RUNTIME_DIR"
if ! "$root/bin/uv" --version >/dev/null 2>&1; then
    curl -fsSL https://astral.sh/uv/install.sh -o "$node/install-uv"
    UV_UNMANAGED_INSTALL="$root/bin" sh "$node/install-uv"
fi
toolchain=$(sed -n 's/^channel = "\(.*\)"/\1/p' studio/rust-toolchain.toml)
if ! rustc "+$toolchain" --version >/dev/null 2>&1; then
    curl -fsSL https://sh.rustup.rs -o "$node/install-rust"
    sh "$node/install-rust" -y --no-modify-path --default-toolchain "$toolchain" --profile minimal
fi
export RUSTUP_TOOLCHAIN=$toolchain
count=$2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export UV_PROJECT_ENVIRONMENT=$node/.venv
py=$UV_PROJECT_ENVIRONMENT/bin/python
# The checkout stays at a fixed path for the editable install. A single archive
# on NFS avoids both per-file expiry and thousands of node-start metadata reads.
key=$(sha256sum uv.lock pyproject.toml | sha256sum | cut -d' ' -f1)
mkdir -p "$root/environments"
archive=$root/environments/py312-$key.tar.zst
healthy() {
    "$py" -m pytest --version >/dev/null &&
        "$py" -c 'import cupy, h5py, jax, numpy, scipy, tifffile, tomojax, xdist'
}
build_env() {
    rm -rf "$UV_PROJECT_ENVIRONMENT"
    uv venv --relocatable --python 3.12 "$UV_PROJECT_ENVIRONMENT" &&
        uv sync --locked --extra cuda12 --dev --python 3.12 &&
        healthy
}
if [[ ! -s $archive ]] || ! tar -I zstd -xf "$archive" -C "$node" || ! healthy; then
    if ! build_env; then
        # The 30-day purge can also remove individual interpreter or wheel files.
        uv python install --reinstall 3.12
        rm -rf "$UV_CACHE_DIR"
        build_env
    fi
    tar -I 'zstd -T2 -1' -cf "$run/environment.tmp" -C "$node" .venv
    mv -f "$run/environment.tmp" "$archive"
fi
echo "Node-local environment ready in ${SECONDS}s"
export PATH="$UV_PROJECT_ENVIRONMENT/bin:$PATH"
export TOMOJAX_TEST_PYTHON=$py
"$py" -c 'import jax,sys; devices=jax.devices("gpu"); print(devices); assert len(devices)==int(sys.argv[1])' "$count"
# Crate sources unpack with 2006 dates, which /dls/tmp expires at once, so they
# unpack on node-local disk beside a copy of the shared download cache.
crates=/tmp/tomojax-gate-cargo-$(id -un)
mkdir -p "$crates/registry"
cp -a -u "$CARGO_HOME/registry/index" "$CARGO_HOME/registry/cache" "$crates/registry/"
export CARGO_HOME=$crates
(cd studio && cargo build --locked -p tomojax-worker)
TOMOJAX_REQUIRE_CUDA=1 "$py" tools/smoke_accelerator.py
IFS=, read -ra cards <<< "${CUDA_VISIBLE_DEVICES:?Slurm must publish the allocated GPU IDs}"
[[ ${#cards[@]} == "$count" ]]
mapfile -t cpus < <("$py" -c 'import os,sys; n=int(sys.argv[1]); cores=sorted(os.sched_getaffinity(0)); print(*(",".join(map(str,cores[i::n])) for i in range(n)),sep="\n")' "$count")
status=0
for phase in fresh_gpu shared; do
    start=$SECONDS
    pids=()
    for rank in "${!cards[@]}"; do
        (
            export TOMOJAX_TEST_SHARD="$((rank+1))/$count"
            # During isolated peak measurements each process sees only its card.
            # The shared pass sees the full allocation, including tests of multi-GPU operations.
            if [[ $phase == fresh_gpu ]]; then
                export CUDA_VISIBLE_DEVICES=${cards[rank]}
                args=(-m fresh_gpu)
            else
                reordered=("${cards[@]:rank}" "${cards[@]:0:rank}")
                export CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${reordered[*]}")
                export XLA_PYTHON_CLIENT_MEM_FRACTION=0.08
                args=(-m 'not fresh_gpu' -n 3 --dist worksteal)
            fi
            exec taskset -c "${cpus[rank]}" "$py" -m pytest -q -rf \
                -o "cache_dir=$run/pytest-$rank" --junitxml="$run/$phase-$rank.xml" "${args[@]}"
        ) >"$run/$phase-$rank.log" 2>&1 &
        pids+=("$!")
    done
    for rank in "${!cards[@]}"; do
        rc=0
        wait "${pids[rank]}" || rc=$?
        if ((rc)); then
            cat "$run/$phase-$rank.log"
            status=$rc
        else
            tail -n 1 "$run/$phase-$rank.log"
        fi
    done
    echo "$phase took $((SECONDS-start))s"
done
exit "$status"
