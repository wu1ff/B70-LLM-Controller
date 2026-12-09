# Qwen4-35B-A3B 1.0.2 — Intel Arc Pro B70

This vLLM model pack serves a Qwen4-35B-A3B INT4 W4A16 target and trained BF16 DFlash2 drafter on two or four Intel Arc Pro B70 GPUs through an OpenAI-compatible API.

## BetterBench performance

| BetterBench 0.6.1 | TP2 | TP4 |
| --- | ---: | ---: |
| Weighted single-stream decode (tok/s) | **241.5** | **316.4** |
| Weighted time to first token p50 (ms) | 51.7 | 40.1 |
| Weighted stream-update gap p50 / p99 (ms) | 14.12 / 14.89 | 10.77 / 11.10 |
| C4 aggregate decode (tok/s) | 497.3 | 723.4 |
| Cold prefill median range across five depths (tok/s) | 6,909–7,141 | 6,719–8,269 |
| Measured requests completed | 392/392 | 392/392 |

Stock BetterBench ran once per topology on the qualified 1.0.2 runtime, with zero request errors. Decode and concurrency used temperature 1.0, top-p 0.95 and top-k 20. The prefill sweep used temperature 0 and a 16-token output cap. TP2 used PCI `03:00.0` and `83:00.0` (Level Zero `0,2` on the benchmark host). TP4 used `03:00.0`, `43:00.0`, `83:00.0` and `c8:00.0`. The test host had an EPYC 7443, 256 GiB of RAM, NVMe checkpoint storage and the Linux `xe` driver. [BetterBench 0.6.1](https://github.com/GGZ14/BetterBench/releases/tag/v0.6.1) · [Benchmark tables and qualification](TUNING_GUIDE.md#11-final-performance-and-qualification)

## Corrective release

Version 1.0.2 fixes a four-rank disk-PLE collective replay defect that silently corrupted prefill and could produce non-finite state and degenerate generation. It also corrects stateless GDN scheduling, oneDNN determinism and draft convolution isolation. The verifier handles invalid proposals, and the engine fails requests with invalid target distributions and invalidates suspect prefix-cache branches. The original Level Zero residency correction is included. **Users on 1.0.0 and 1.0.1 should upgrade.** [Correctness investigation and replay](TUNING_GUIDE.md#11-final-performance-and-qualification)

## Runtime architecture

- Native Xe2 group-32 W4A16 executes the target's INT4 routed experts with BF16 activations. Native Qwen Sparse Attention (QSA) serves long contexts alongside Gated DeltaNet recurrent layers.
- Disk-backed per-layer embeddings (PLE) map the original FP8 tables read-only from the checkpoint. Main KV, sparse indexer KV and draft KV caches all use BF16.
- The trained BF16 DFlash2 drafter proposes up to seven tokens per step (K7), with probabilistic drafting and STANDARD target verification.
- Automatic prefix caching (APC), FULL and PIECEWISE execution graphs, and 2,048-token prefill chunks are enabled in both profiles. The target and drafter use the same tensor-parallel degree. [Engineering details](TUNING_GUIDE.md)

## System requirements and capabilities

Use Linux amd64 with a working Intel `xe` driver and Level Zero stack, Docker, and access to the selected GPUs' card and render devices. Allow about **44.4 GiB** of NVMe storage for the two pinned checkpoints, plus space for the runtime image and persistent compiler caches.

Budget host RAM above the observed **34.3 GiB for TP2** and **49.5 GiB for TP4** of system-wide use (`MemTotal − MemAvailable`) with 1.0.1 after a 98,304-token cold request. Allow headroom for other workloads and about **19 GiB** of reclaimable PLE file cache for warm reads. The residency correction reduced driver-accounted host memory at readiness by **49.4 GiB on TP2** and **88.7 GiB on TP4**. These sizing measurements come from a 256 GiB host. [Memory accounting and long-context measurements](TUNING_GUIDE.md#level-zero-peer-residency)

| Profile | GPUs | GPU memory utilization setting | Reported shared KV pool | Image input per request |
| --- | --- | ---: | ---: | --- |
| [TP2](profiles/tp2.json) | 2× 32 GiB Arc Pro B70 | 91.5% | 1,130,581 tokens | 1 image, up to 336 × 336 |
| [TP4](profiles/tp4.json) | 4× 32 GiB Arc Pro B70 | 83% | 1,459,837 tokens | 2 images, up to 336 × 336 each |

TP2 needs more free memory per card at startup. The clean-image engine targeted 27.72 GiB per card on TP2 and 25.15 GiB on TP4, using its reported device capacity. Both profiles admit **1,048,576 input-plus-output tokens per request** at the model's native limit. Four concurrent request slots share the listed cache pool. The 1.0.2 runtime passed the admission-boundary check on both topologies. Focused verification reached 98,304 input tokens on TP2 and replayed a 129,436-token prompt on TP4. The full-length execution measurement comes from the earlier FP8 TP4 implementation. [Context and cache qualification](TUNING_GUIDE.md#11-final-performance-and-qualification)

The API supports streaming, separated Qwen4 reasoning, automatic function tool calls with tool-result continuation, schema-constrained structured output, and the bounded image inputs above. The target handles vision. The drafter is text-only, and video is disabled.

## Installation and operation

### B70 LLM Controller

1. Install B70 LLM Controller **1.0.2 or newer** and run `b70ctl --version` to check it. Open **Model Packs → Browse Available Packs** and choose **Qwen4-35B-A3B INT4 DFlash2 (Controller 1.0.2+)**, version **1.0.2**. [Controller release](https://github.com/wu1ff/B70-LLM-Controller/releases/tag/v1.0.2)
2. Select the **Qwen4-35B-A3B INT4** target. Controller acquires the corrected runtime by its immutable GHCR digest, installs or reuses the pinned checkpoints, and mounts them read-only. For a local import, download and extract the 1.0.2 model-pack archive, verify `sha256sum -c SHA256SUMS` from its root, and select that directory in **Model Packs → Import Local Pack**. [Pack release](https://github.com/wu1ff/B70-LLM-Controller/releases/tag/qwen4-35b-a3b-v1.0.2) · [Pack manifest](pack.json) · [Checkpoint preparation](BUILD.md#prepare-the-external-checkpoints)
3. In **Run Model**, choose **Qwen4-35B-A3B INT4**, the card count, the **1,048,576** context profile and **DFlash2**. Use **Local** to bind `127.0.0.1` or **LAN** to bind all IPv4 interfaces. The default host port is 8000.
4. Use **Runtime** to check readiness, view logs or stop serving. When `GET /health` returns HTTP 200, use `/v1` on the selected host port and API model ID `qwen4-int4`. The compatibility alias `qwen4-fp8` serves the same INT4 checkpoint. Controller binds a persistent cache at `/cache` for the runtime image and host stack. Triton uses `/cache/triton/tp2` for TP2 and `/cache/triton/tp4` for TP4 so each topology can reuse its own compiled kernels across launches.

To upgrade 1.0.1 or 1.0.0, stop the running service through **Runtime**, select the Qwen4 entry marked **Update Available** in **Browse Available Packs**, and confirm the update to **1.0.2**. Relaunch from the 1.0.2 pack. Installed older manifests keep their original immutable image pins when the public tag moves. For a local import, select version 1.0.2 in **Run Model** and use **Finish Update** when the catalog offers to retire the old installation.

The managed launch exposes the complete `/dev/dri` device directory and mounts `/dev/dri/by-path` read-only for oneCCL. Level Zero enumerates GPUs in ascending PCI order and applies each profile's `ZE_AFFINITY_MASK`. Use `xpu-smi discovery` to check PCI addresses on an all-B70 host. The shipped TP2 mask `0,1` selects the first two devices, which are `0000:03:00.0` and `0000:43:00.0` on the benchmark host. TP4 uses `0,1,2,3`. The launch uses a flat device hierarchy, Docker's default seccomp profile, private IPC and 8 GiB of shared memory.

For a different pair or a mixed-GPU host, identify the intended cards in the complete PCI-ordered Level Zero device list. After verifying the extracted files and before importing, update the relevant profile's `launch.environment.ZE_AFFINITY_MASK` in `pack.json` if the indices differ. Select exactly two indices for TP2 or four for TP4. [Pack manifest](pack.json)

### Standalone Docker

The 1.0.2 runtime is published at `ghcr.io/wu1ff/qwen4-35b-a3b-b70:vllm-dflash2`. Pull the immutable digest below and recreate any standalone container using an earlier image. Preserve the checkpoint mounts and the persistent compiler cache. [GHCR package](https://github.com/users/wu1ff/packages/container/package/qwen4-35b-a3b-b70)

1. Follow the checkpoint instructions to download and verify both pinned snapshots. Mount them read-only at `/checkpoint` and `/draft`. Use materialized snapshots or make any linked Hub blobs visible in the container. [Checkpoint preparation](BUILD.md#prepare-the-external-checkpoints)
2. Pull the pinned 1.0.2 image and launch the chosen profile as shown below. Expose the selected B70s and their matching DRM by-path entries, set 8 GiB shared memory and unlimited memlock, and retain a writable Triton cache for that topology. [TP2 profile](profiles/tp2.json) · [TP4 profile](profiles/tp4.json)

```bash
docker pull --platform linux/amd64 ghcr.io/wu1ff/qwen4-35b-a3b-b70@sha256:c8c940e85752c10c5a528381cb3dfdc34051c67777be66ee4e4bbeb78d8782d3
```

<details>
<summary>Standalone Docker launch example</summary>

Run from the bundle root after checkpoint preparation. Replace the snapshot paths and PCI addresses with your own. Use full PCI addresses, including the domain. For TP4, use `tp4` and four addresses. The example binds the host port to loopback and streams the server log in the foreground. Set `QWEN4_IMAGE` in the environment if the image has a different local tag.

```bash
python3 - tp2 /path/to/target-snapshot /path/to/draft-snapshot \
  YOUR_FIRST_PCI_ADDRESS YOUR_SECOND_PCI_ADDRESS <<'PY'
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

topology, target, draft, *addresses = sys.argv[1:]
if topology not in ('tp2', 'tp4'):
    raise SystemExit('Select tp2 or tp4.')
if len(set(addresses)) != int(topology[-1]) or len(addresses) != int(topology[-1]):
    raise SystemExit('Give one distinct full PCI address per GPU.')

profile = json.loads(Path(f'profiles/{topology}.json').read_text())
cache = Path.home() / '.cache' / 'qwen4-35b-a3b' / topology
cache.mkdir(parents=True, exist_ok=True)
image = os.environ.get(
    'QWEN4_IMAGE',
    'ghcr.io/wu1ff/qwen4-35b-a3b-b70@sha256:c8c940e85752c10c5a528381cb3dfdc34051c67777be66ee4e4bbeb78d8782d3',
)
command = [
    'docker', 'run', '--rm', '--init', '--pull=never', '--name', f'qwen4-{topology}',
    '--publish', '127.0.0.1:8000:8000', '--shm-size', '8g', '--ulimit', 'memlock=-1:-1',
    '--mount', f'type=bind,src={Path(target).resolve(strict=True)},dst=/checkpoint,readonly',
    '--mount', f'type=bind,src={Path(draft).resolve(strict=True)},dst=/draft,readonly',
    '--mount', f'type=bind,src={cache},dst=/opt/qwen4-triton-cache',
]
for key, value in profile['env'].items():
    command.extend(['--env', f'{key}={value}'])

with TemporaryDirectory(prefix='qwen4-drm-') as directory:
    by_path = Path(directory)
    by_path.chmod(0o755)
    for address in addresses:
        for kind in ('card', 'render'):
            link = f'pci-{address}-{kind}'
            device = (Path('/dev/dri/by-path') / link).resolve(strict=True)
            if not device.is_char_device():
                raise SystemExit(f'Expected a DRM device at {device}')
            (by_path / link).symlink_to(f'../{device.name}')
            command.extend(['--device', str(device)])
    command.extend(['--mount', f'type=bind,src={by_path},dst=/dev/dri/by-path,readonly'])
    raise SystemExit(subprocess.call([*command, image, *profile['args']]))
PY
```

Use `docker logs qwen4-tp2` to inspect startup and `docker stop qwen4-tp2` to stop it. For TP4 use `qwen4-tp4`.

</details>

## Source, attribution and technical documentation

- Thien Tran (`gau-nernst`), `minedec`, Bugen Zhao, `wufann`, `billishyahao`, and Hongxia Yang contributed the Qwen4 MoE foundation included in the pinned vLLM base. [vLLM PR #71659](https://github.com/vllm-project/vllm/pull/71659)
- Artur Fierka (`afierka-intel`) contributed the pinned Intel XPU port shipped as the first patch in the series. [vLLM PR #71939](https://github.com/vllm-project/vllm/pull/71939) · [Pinned contribution](https://github.com/vllm-project/vllm/commit/b4116a4828cdda5a7a549f9cc0156f59b88f0246)
- Qwen provides the original model. Avesed provides the INT4 W4A16 target at `6f04793c74d66204a46488a1911ae6c595185705`. RadixArk provides the trained BF16 DFlash2 drafter at `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`. The checkpoints are acquired separately under their respective terms. [Target snapshot](https://huggingface.co/Avesed/Qwen4-35B-A3B-INT4-W4A16/tree/6f04793c74d66204a46488a1911ae6c595185705) · [Drafter snapshot](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7)

Special thanks to [Jayp142](https://github.com/Jayp142) for reporting the generation degeneration in [issue #11](https://github.com/wu1ff/B70-LLM-Controller/issues/11), providing detailed diagnostic evidence, and helping drive the correctness investigation that resulted in this release.

The source bundle includes the original six patches, the residency shim and six corrective patches, with pinned manifests, build recipes, profiles and upstream licenses. [Tuning guide](TUNING_GUIDE.md) · [Build and checkpoint instructions](BUILD.md) · [Patch inventory](patches/README.md) · [Runtime manifest](manifests/runtime-release.json) · [Checksums](SHA256SUMS)
