#!/usr/bin/env bash
# Select a directory for large test and build files. --dry-run creates nothing.
set -eu

dir=${TMPDIR:-}
if [[ -z "$dir" ]]; then
    scratch=${SCRATCH:-}
    if [[ -z "$scratch" ]] && command -v findmnt >/dev/null; then
        scratch=$(findmnt --first-only --noheadings --output TARGET --source LABEL=scratch || true)
    fi
    dir="$HOME/.cache/tomojax-tmp"
    if [[ "$scratch" == /* && -d "$scratch" && -w "$scratch" ]]; then
        private="$scratch/tomojax-tmp-$UID"
        if [[ ! -e "$private" && ! -L "$private" ]]; then
            if [[ ${1:-} == --dry-run ]]; then
                dir="$private"
            else
                # Another checkout for this user may create it concurrently.
                mkdir -m 700 -- "$private" 2>/dev/null || true
            fi
        fi
        if [[ -d "$private" && -O "$private" && -w "$private" && ! -L "$private" ]]; then
            dir="$private"
        fi
    fi
fi
if [[ ${1:-} != --dry-run ]]; then mkdir -p -- "$dir"; fi
printf '%s\n' "$dir"
