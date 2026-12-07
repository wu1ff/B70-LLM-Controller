# Build Qwen4-35B-A3B 1.0.0

The source bundle contains six ordered patches, the container and native build recipes, dependency and checkpoint manifests, TP2 and TP4 profiles, and upstream licenses. The complete build context also needs three source archives and the Transformers wheel. The container build takes the compiler, TBB and UMF from the pinned toolchain image. Serving requires the two external pinned checkpoints.

To use the qualified runtime directly, pull `ghcr.io/wu1ff/qwen4-35b-a3b-b70:vllm-dflash2` or its immutable reference `ghcr.io/wu1ff/qwen4-35b-a3b-b70@sha256:d48648daa46a6564b163e4b1bcf5476a9eefe63b3c8c4cbede12e992e199c8db`.

## Assemble the build context

Use Docker Buildx with a Linux amd64 builder and run the commands from the extracted source bundle root. Use GNU `sha256sum` and `tar` for the verification and source-only replay below.

```bash
sha256sum -c SHA256SUMS
mkdir -p inputs
curl -fL -o inputs/vllm.tar.gz \
  https://codeload.github.com/vllm-project/vllm/tar.gz/c605d5447f77d9d28d904b2abf86889fa59e80e5
curl -fL -o inputs/vllm-xpu-kernels.tar.gz \
  https://codeload.github.com/vllm-project/vllm-xpu-kernels/tar.gz/671f1202eb76a565406e915eab45c02ea76fadd5
curl -fL -o inputs/sycl-tla.tar.gz \
  https://codeload.github.com/intel/sycl-tla/tar.gz/7b56b936b87f799f80dde60c2fd8d11c1128cebb
curl -fL -o inputs/transformers-5.25.1-py3-none-any.whl \
  https://files.pythonhosted.org/packages/08/ba/0d36a4c552415561d8e3eb6bb33152e05919a199e14514bcadbca06167fc/transformers-5.25.1-py3-none-any.whl
awk '$2 ~ /^inputs\// && $2 !~ /^inputs\/toolchain\//' manifests/build-inputs.sha256 | sha256sum -c -
```

The upstream revisions and base image digests are in the [source lock](manifests/source-lock.json). The [build-input inventory](manifests/build-inputs.sha256) also covers the compiler driver, available at its inventory path inside the build stage. The Dockerfile verifies all five checksums before applying the patches. Acquire the two base images by digest or make those exact images available to the builder before an isolated build. `--network none` restricts build steps. Base image resolution is handled by BuildKit.

## Replay the patches or build the image

For source inspection, unpack the three locked archives into fresh directories and run the release application script. It checks and applies each patch in [series order](patches/series.tsv) to the named repository. Run this source-only replay with Git available.

```bash
replay=$(mktemp -d)
mkdir "$replay/vllm" "$replay/xpu-kernels" "$replay/sycl-tla"
tar -xzf inputs/vllm.tar.gz --strip-components=1 -C "$replay/vllm"
tar -xzf inputs/vllm-xpu-kernels.tar.gz --strip-components=1 -C "$replay/xpu-kernels"
tar -xzf inputs/sycl-tla.tar.gz --strip-components=1 -C "$replay/sycl-tla"
bash build/apply-patches.sh "$replay/vllm" "$replay/xpu-kernels" "$PWD/patches"
```

The container build performs its own fresh source replay. The [native recipe](build/native-build.sh) builds the nine targets listed in the [native target manifest](manifests/native-targets.tsv). It uses C++20, the Torch XPU ABI, `spir64` and the pinned SYCL-TLA headers for Xe2. The [Dockerfile](build/Dockerfile) builds the patched vLLM wheel and installs it, the native overlay and the locked Transformers wheel over the pinned XPU base. The runtime inherits the vendor XPU kernel wheel and carries the model manifests, profiles and notices. The compiler and build trees stay in build stages.

```bash
image_tag=${QWEN4_IMAGE:-qwen4-35b-a3b-b70:local}
docker buildx build --platform linux/amd64 --network none --no-cache \
  --progress plain --provenance=false --load \
  -f build/Dockerfile -t "$image_tag" .
```

The embedded [source lock](manifests/source-lock.json) preserves the exact build provenance, including the original local image tag. The GHCR tag points to the existing qualified image. To label a local rebuild with the public image name, run `export QWEN4_IMAGE=ghcr.io/wu1ff/qwen4-35b-a3b-b70:vllm-dflash2` before the build command. Buildx uses that value only as the local output tag. A rebuild has its own image identity. [Qualification](TUNING_GUIDE.md#11-final-performance-and-qualification)

## Prepare the external checkpoints

Obtain the exact target and draft snapshots from the Hub. The release manifests record the complete expected file inventories. Use a Hub account with access where required. [Target snapshot](https://huggingface.co/Avesed/Qwen4-35B-A3B-INT4-W4A16/tree/6f04793c74d66204a46488a1911ae6c595185705) · [Drafter snapshot](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) · [Target manifest](manifests/model-target.json) · [Drafter manifest](manifests/model-drafter.json) Verify the listed file sizes and LFS SHA-256 or Git blob SHA-1 values. Write the identity receipt only after verifying the files. The disk PLE loader reads the target receipt, then validates the relevant safetensors headers and tensor spans before creating its read-only mappings.

Run the following from the source bundle root with absolute paths to the two snapshot directories. Use Python 3.11 or later. A snapshot directory may be a writable directory of symlinks to read-only checkpoint blobs.

```bash
python3 - /path/to/target-snapshot /path/to/draft-snapshot <<'PY'
import hashlib
import json
import sys
from pathlib import Path

for role, directory in zip(('target', 'drafter'), sys.argv[1:], strict=True):
    manifest = json.loads(Path(f'manifests/model-{role}.json').read_text())
    root = Path(directory)
    files = manifest['files']
    if isinstance(files, list):
        files = {entry['path']: entry for entry in files}
    for name, expected in files.items():
        path = root / name
        if path.stat().st_size != expected['bytes']:
            raise SystemExit(f'Incorrect file size: {path}')
        if 'sha256' in expected:
            with path.open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            correct = expected['sha256']
        else:
            digest = hashlib.sha1(f"blob {expected['bytes']}\0".encode())
            with path.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(chunk)
            actual = digest.hexdigest()
            correct = expected['git_blob_sha1']
        if actual != correct:
            raise SystemExit(f'Incorrect file hash: {path}')
    receipt = {key: manifest[key] for key in ('repo', 'revision')}
    (root / manifest['identity_file']).write_text(json.dumps(receipt) + '\n')
PY
```

For a managed launch, use B70 LLM Controller 1.0.2 or newer and select the pack from the catalog or import the extracted and verified local pack directory. The [model pack](pack.json) exposes all DRM device nodes, mounts the host's DRM by-path directory read-only and selects GPUs in PCI order using affinity `0,1` for TP2 and `0,1,2,3` for TP4. Controller persists the Triton cache under `/cache/triton/tp2` or `/cache/triton/tp4`. [Controller installation and GPU selection](README.md#b70-llm-controller)

For a standalone launch, mount the verified snapshots read-only at `/checkpoint` and `/draft`. Expose the selected two or four Arc Pro B70 devices and their matching DRM by-path entries to the container, with the container's XPU device permissions configured. The measured standalone launch used 8 GiB shared memory (`--shm-size 8g`) and unlimited memlock (`--ulimit memlock=-1:-1`). Mount a writable, topology-specific cache directory at `/opt/qwen4-triton-cache`. Pass the chosen profile's `env` key-value pairs as container environment variables and its `args` array element by element after the image name. The image entrypoint supplies `vllm serve`. Both advanced launch parameters and their serialized JSON values are already in the shipped profiles. [TP2 profile](profiles/tp2.json) · [TP4 profile](profiles/tp4.json)
