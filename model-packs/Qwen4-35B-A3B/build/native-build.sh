#!/usr/bin/env bash
set -euo pipefail

kernel_root=${1:?patched vLLM XPU kernels source directory required}
tla_root=${2:?pinned SYCL-TLA directory required}
toolchain=${3:?oneAPI compiler, TBB and UMF directory required}
overlay=${4:?output directory required}
native_targets=${5:?native targets TSV required}

torch_root=/opt/venv/lib/python3.14/site-packages/torch
export PATH="$toolchain/compiler/latest/bin:/opt/venv/bin:/usr/bin:/bin"
export LD_LIBRARY_PATH="$toolchain/compiler/latest/lib:$toolchain/tbb/latest/lib:$toolchain/umf/latest/lib:/opt/venv/lib"

objects=$(mktemp -d)
trap 'find "$objects" -type f -delete; rmdir "$objects"' EXIT

build_target() {
    local source=$1 destination=$2 object="$objects/${2##*/}.o"
    printf 'Building %s -> %s\n' "$source" "$destination"
    mkdir -p "$overlay/${destination%/*}"
    icpx -std=c++20 -O3 -DNDEBUG -D_GLIBCXX_USE_CXX11_ABI=1 \
        -fPIC -fvisibility=hidden -fsycl -fsycl-targets=spir64 \
        -fno-sycl-instrument-device-code -DVLLM_XPU_ENABLE_XE2 \
        -DCUTLASS_ENABLE_HEADERS_ONLY -DCUTLASS_ENABLE_SYCL -DSYCL_INTEL_TARGET \
        -DCUTLASS_VERSIONS_GENERATED \
        -I"$kernel_root/csrc" -I"$tla_root/include" \
        -I"$tla_root/tools/util/include" -I"$tla_root/examples/common" \
        -I"$torch_root/include" -I"$torch_root/include/torch/csrc/api/include" \
        -I/usr/include/python3.14 -c "$kernel_root/$source" -o "$object"

    icpx "$object" -shared -fsycl -fsycl-targets=spir64 \
        -Xspirv-translator \
        -spirv-ext=+SPV_INTEL_split_barrier,+SPV_INTEL_2d_block_io,+SPV_INTEL_subgroup_matrix_multiply_accumulate \
        -L"$torch_root/lib" '-Wl,-rpath,$ORIGIN/../torch/lib:$ORIGIN' \
        -Wl,-Bsymbolic -ltorch -ltorch_cpu -ltorch_xpu -lc10 -lc10_xpu \
        -o "$overlay/$destination"
}

processes=()
while IFS=$'\t' read -r source destination; do
    build_target "$source" "$destination" &
    processes+=("$!")
done < "$native_targets"

status=0
for process in "${processes[@]}"; do
    wait "$process" || status=1
done
exit "$status"
