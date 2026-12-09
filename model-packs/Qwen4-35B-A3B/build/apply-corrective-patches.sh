#!/usr/bin/env bash
set -euo pipefail

tree=$(realpath -- "${1:?Directory containing the vllm package required}")
dist=$(realpath -- "$(dirname -- "${BASH_SOURCE[0]}")/..")
cd "$tree"

sha256sum --check "$dist/manifests/corrective-base-files.sha256"
while IFS= read -r entry; do
    patch="$dist/patches/$entry"
    printf '%s\n' "$entry"
    git apply --check "$patch"
    git apply "$patch"
done < "$dist/patches/corrective-series.txt"
sha256sum --check "$dist/manifests/corrective-files.sha256"
