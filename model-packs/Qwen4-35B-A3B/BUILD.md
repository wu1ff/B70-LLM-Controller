# Build Qwen4-35B-A3B 1.0.1

The Linux amd64 runtime is published as `ghcr.io/wu1ff/qwen4-35b-a3b-b70:vllm-dflash2`. For exact acquisition, pull `ghcr.io/wu1ff/qwen4-35b-a3b-b70@sha256:9f4bb39a8bec84d5d4ff33ed5b816c7659a2a4fc28d9f7574322b3b6bb4cbd10`. [GHCR package](https://github.com/users/wu1ff/packages/container/package/qwen4-35b-a3b-b70)

## Reproduce the 1.0.1 runtime

The residency update adds one shared object and a default preload over the immutable 1.0.0 base. The original manifest remains available at `ghcr.io/wu1ff/qwen4-35b-a3b-b70@sha256:d48648daa46a6564b163e4b1bcf5476a9eefe63b3c8c4cbede12e992e199c8db`. Use a Linux amd64 Docker Buildx builder with the containerd image store. From the extracted source root, verify the files and build for B70.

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

The original source-build recipe and its six ordered vLLM and native patches are retained for the 1.0.0 base. The 007 patch applies in the derivative image recipe. The base's embedded source lock preserves its original build provenance. [Patch inventory](patches/README.md) · [1.0.0 base source bundle](https://github.com/wu1ff/B70-LLM-Controller/releases/download/qwen4-35b-a3b-v1.0.0/release-1.0.0-source.tar.gz)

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

For a managed launch, use B70 LLM Controller 1.0.2 or newer and install 1.0.1 from the catalog or import the extracted and verified local pack directory. The pack exposes all DRM device nodes, mounts the host's DRM by-path directory read-only and selects GPUs in PCI order using affinity `0,1` for TP2 and `0,1,2,3` for TP4. Controller persists the Triton cache under `/cache/triton/tp2` or `/cache/triton/tp4`. [Pack manifest](pack.json) · [Controller installation and GPU selection](README.md#b70-llm-controller)

For a standalone launch, mount the verified snapshots read-only at `/checkpoint` and `/draft`. Expose the selected two or four Arc Pro B70 devices and their matching DRM by-path entries to the container, with the container's XPU device permissions configured. The measured standalone launch used 8 GiB shared memory (`--shm-size 8g`) and unlimited memlock (`--ulimit memlock=-1:-1`). Mount a writable, topology-specific cache directory at `/opt/qwen4-triton-cache`. Pass the chosen profile's `env` key-value pairs as container environment variables and its `args` array element by element after the image name. The image entrypoint supplies `vllm serve`. Both advanced launch parameters and their serialized JSON values are already in the shipped profiles. [TP2 profile](profiles/tp2.json) · [TP4 profile](profiles/tp4.json)
