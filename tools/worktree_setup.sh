#!/usr/bin/env bash
set -euo pipefail

extra=auto
dry_run=false
for flag in "$@"; do
    case "$flag" in
        --cpu|--cuda)
            if [[ "$extra" != auto ]]; then
                printf 'Choose one of --cpu or --cuda.\n' >&2
                exit 2
            fi
            extra=cpu
            if [[ "$flag" == --cuda ]]; then
                extra=cuda12
            fi
            ;;
        --dry-run) dry_run=true ;;
        *)
            printf 'Unknown option: %s\nUsage: %s [--cpu | --cuda] [--dry-run]\n' "$flag" "$0" >&2
            exit 2
            ;;
    esac
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ "$dry_run" == true ]]; then
    TMPDIR=$(tools/worktree_tmpdir.sh --dry-run)
else
    TMPDIR=$(tools/worktree_tmpdir.sh)
fi
export TMPDIR
platform=$(uname -s)

if [[ "$extra" == auto ]]; then
    extra=cpu
    if [[ "$platform" == Linux ]] && nvidia-smi >/dev/null 2>&1; then
        extra=cuda12
    fi
fi
sync_command=(uv sync --locked --extra "$extra" --dev)

if [[ "$dry_run" == true ]]; then
    printf 'Worktree: %s\n' "$PWD"
    printf 'mkdir -p -- %q\n' "$TMPDIR"
    printf 'export TMPDIR=%q\n' "$TMPDIR"
    printf '%s\n' "${sync_command[*]}"
else
    exec "${sync_command[@]}"
fi
