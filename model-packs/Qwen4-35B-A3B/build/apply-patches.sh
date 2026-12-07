#!/usr/bin/env bash
set -euo pipefail

vllm_root=${1:?vLLM source directory required}
kernels_root=${2:?vLLM XPU kernels source directory required}
patch_root=$(realpath -- "${3:?patch directory required}")

while IFS=$'\t' read -r repository patch; do
    case "$repository" in
        vllm) tree=$vllm_root ;;
        xpu-kernels) tree=$kernels_root ;;
        *) echo "Unknown patch repository: $repository" >&2; exit 1 ;;
    esac
    printf '%s %s\n' "$repository" "$patch"
    git -C "$tree" apply --check "$patch_root/$patch"
    git -C "$tree" apply "$patch_root/$patch"
done < "$patch_root/series.tsv"
