# Build Qwen4-35B-A3B 1.0.2

The Linux amd64 runtime uses `ghcr.io/wu1ff/qwen4-35b-a3b-b70:vllm-dflash2`. Pull `ghcr.io/wu1ff/qwen4-35b-a3b-b70@sha256:c8c940e85752c10c5a528381cb3dfdc34051c67777be66ee4e4bbeb78d8782d3` for exact acquisition. The pack version is 1.0.2. The unchanged runtime config carries the inherited OCI version label `1.0.1`. [Runtime manifest](manifests/runtime-release.json) · [GHCR package](https://github.com/users/wu1ff/packages/container/package/qwen4-35b-a3b-b70)

## Reconstruct and verify the corrective source

Verify the payload from its extracted root. Patches 008–013 apply in sequence to a clean copy of the installed vLLM tree from the pinned 1.0.1 base. The script checks all 13 original files before applying patches and all 15 installed file hashes afterward. It also works from the root of the pinned vLLM source after applying the original six patches with `build/apply-patches.sh`.

```bash
sha256sum -c SHA256SUMS
docker pull --platform linux/amd64 ghcr.io/wu1ff/qwen4-35b-a3b-b70@sha256:9f4bb39a8bec84d5d4ff33ed5b816c7659a2a4fc28d9f7574322b3b6bb4cbd10
base_container=$(docker create --platform linux/amd64 ghcr.io/wu1ff/qwen4-35b-a3b-b70@sha256:9f4bb39a8bec84d5d4ff33ed5b816c7659a2a4fc28d9f7574322b3b6bb4cbd10)
workdir=$(mktemp -d)
docker cp "$base_container:/opt/venv/lib/python3.14/site-packages/vllm" "$workdir/vllm"
docker rm "$base_container"
build/apply-corrective-patches.sh "$workdir"
```

The base contains the Level Zero residency shim and its default preload. Use the source lock, build-input hashes and patch inventory to recover the original vLLM, XPU kernels and toolchain lineage. [Patch inventory](patches/README.md) · [Source lock](manifests/source-lock.json) · [Build inputs](manifests/build-inputs.sha256)

## Assemble a source-derived runtime

From the same source root, use Linux amd64 Docker Buildx with the containerd image store. The final stage inherits the 1.0.1 entrypoint, environment, shim and binaries, then copies the 15 verified Python files into the vLLM package. The source assembly has its own OCI identity. Use the immutable release pull above when deploying the qualified image.

```bash
image_tag=${QWEN4_IMAGE:-qwen4-35b-a3b-b70:local}
docker buildx build --platform linux/amd64 --network=none \
  --provenance=false --sbom=false -f build/Dockerfile.corrective \
  --output "type=image,name=$image_tag,unpack=false" .
```

## Historical source foundations

The 1.0.1 residency build adds one shared object and a default preload over the immutable 1.0.0 base. The original manifest remains available at `ghcr.io/wu1ff/qwen4-35b-a3b-b70@sha256:d48648daa46a6564b163e4b1bcf5476a9eefe63b3c8c4cbede12e992e199c8db`. Use a Linux amd64 Docker Buildx builder with the containerd image store. From the extracted source root, verify the files and build for B70.

```bash
sha256sum -c SHA256SUMS
image_tag=${QWEN4_IMAGE:-qwen4-35b-a3b-b70:local}
docker buildx build --platform linux/amd64 --no-cache \
  --build-arg SOURCE_DATE_EPOCH=0 --network=none \
  --provenance=false --sbom=false \
  -f build/Dockerfile.residency \
  --output "type=image,name=$image_tag,rewrite-timestamp=true,unpack=false" .
docker image inspect --format '{{.Id}}' "$image_tag"
```

The build produces image ID `sha256:9f4bb39a8bec84d5d4ff33ed5b816c7659a2a4fc28d9f7574322b3b6bb4cbd10` and OCI config `sha256:7706bbaeca02a7bdc574d10eb7760eb257524b15c0122d10e6fdc8437ede18bf`. The image exporter normalizes the added layer timestamps and stores the result locally. Docker unpacks it on first use. The builder uses GCC 13.3.0 and the Level Zero 1.32.0 headers and loader supplied by the immutable base. The runtime keeps the same loader and Intel Compute Runtime 26.31.39395.16. Buildx accepts a cached or anonymously acquired immutable base. Build commands inside the image run with network access disabled. [Residency build manifest](manifests/residency-shim.json)

The [residency patch](patches/007-level-zero-peer-residency/level-zero-peer-residency.patch) restores the qualified Flash-Next vLLM shim source byte for byte. The official loader tracer tracks device USM by context, address range and owning device. It redirects eligible peer residency requests to the owning device. Owner requests, unclassified allocations, collective-owned allocations and allocations up to 4 MiB keep their original handling. The loader reports successful callback registration and cumulative callback activity in the serving logs. The shared object must appear in each serving process's GPU worker mappings, and a qualification run should report peer redirections.

The original [source-build recipe](build/Dockerfile) and six ordered vLLM and native patches are retained for the 1.0.0 base. Place the locked vLLM, vLLM XPU kernels and SYCL-TLA archives and the Transformers wheel in `inputs/` using the names in `manifests/build-inputs.sha256`. The builder obtains the pinned oneAPI toolchain from its OCI image and verifies the compiler at build time. The 007 patch applies in the derivative image recipe. The base's embedded source lock preserves its original build provenance. [Patch inventory](patches/README.md) · [1.0.0 base source bundle](https://github.com/wu1ff/B70-LLM-Controller/releases/download/qwen4-35b-a3b-v1.0.0/release-1.0.0-source.tar.gz)

### Rebuild the original source foundation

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

### Replay the original and corrective series

For source inspection, unpack the three locked archives into fresh directories and run the release application script. It checks and applies each patch in [series order](patches/series.tsv) to the named repository. Run this source-only replay with Git available.

```bash
replay=$(mktemp -d)
mkdir "$replay/vllm" "$replay/xpu-kernels" "$replay/sycl-tla"
tar -xzf inputs/vllm.tar.gz --strip-components=1 -C "$replay/vllm"
tar -xzf inputs/vllm-xpu-kernels.tar.gz --strip-components=1 -C "$replay/xpu-kernels"
tar -xzf inputs/sycl-tla.tar.gz --strip-components=1 -C "$replay/sycl-tla"
bash build/apply-patches.sh "$replay/vllm" "$replay/xpu-kernels" "$PWD/patches"
bash build/apply-corrective-patches.sh "$replay/vllm"
```

Build the historical base with `-f build/Dockerfile` after preparing the input context. That recipe applies only the original series and uses the nine [native build targets](manifests/native-targets.tsv). The 1.0.2 assembly instead starts from the immutable 1.0.1 runtime.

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

For a managed launch, use B70 LLM Controller 1.0.2 or newer and install 1.0.2 from the catalog or import the extracted and verified local pack directory. The pack exposes all DRM device nodes, mounts the host's DRM by-path directory read-only and selects GPUs in PCI order using affinity `0,1` for TP2 and `0,1,2,3` for TP4. Controller persists the Triton cache under `/cache/triton/tp2` or `/cache/triton/tp4`. [Pack manifest](pack.json) · [Controller installation and GPU selection](README.md#b70-llm-controller)

For a standalone launch, mount the verified snapshots read-only at `/checkpoint` and `/draft`. Expose the selected two or four Arc Pro B70 devices and their matching DRM by-path entries to the container, with the container's XPU device permissions configured. The measured standalone launch used 8 GiB shared memory (`--shm-size 8g`) and unlimited memlock (`--ulimit memlock=-1:-1`). Mount a writable, topology-specific cache directory at `/opt/qwen4-triton-cache`. Pass the chosen profile's `env` key-value pairs as container environment variables and its `args` array element by element after the image name. The image entrypoint supplies `vllm serve`. Both advanced launch parameters and their serialized JSON values are already in the shipped profiles. [TP2 profile](profiles/tp2.json) · [TP4 profile](profiles/tp4.json)
