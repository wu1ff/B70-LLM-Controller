# Qwen4-35B-A3B 1.0.1 — Intel Arc Pro B70

1.0.1 reduces driver-owned host memory by directing eligible Level Zero peer residency requests to the GPU that owns the allocation. The runtime enables the correction for standalone and Controller-managed TP2 and TP4. [Residency implementation and measurements](TUNING_GUIDE.md#level-zero-peer-residency)

This vLLM model pack serves Qwen4-35B-A3B with an INT4 W4A16 target and a trained BF16 DFlash2 drafter. One image serves either two or four Intel Arc Pro B70 GPUs through an OpenAI-compatible API.

**Benchmark system**

| Component | Configuration |
| --- | --- |
| GPUs | 4× Intel Arc Pro B70 (Xe2), 32,656 MiB reported per card. TP2 used two cards in the same system. |
| CPU and RAM | AMD EPYC 7443, 24 cores / 48 threads, 256 GiB installed RAM |
| Checkpoint storage | Solidigm SSDPFKNU020TZ NVMe SSD |
| Host | Ubuntu 26.04 LTS x86-64, Linux `7.2.0-070200-generic` with the `xe` driver |
| Runtime | vLLM `0.35.0rc1+gc605d54471939.xpu`, Python 3.14.10, Torch 2.15.0+xpu, Triton 3.9.0+xpu, Transformers 5.25.1, oneCCL 2022.1.2 |

## BetterBench performance

One BetterBench 0.6.1 run per topology used corpus 1.0 on the accepted pre-packaging implementation. The published TP2 measurements used the physical GPUs at `0000:03:00.0` and `0000:83:00.0` on the benchmark host, corresponding to PCI-ordered Level Zero affinity `0,2`. Subsequent functional checks and a short C1–C4 comparison qualified the clean 1.0.0 image. Qualification for 1.0.1 used a separate warmed C1–C4 comparison against 1.0.0, plus functional and residency checks. [BetterBench 0.6.1](https://github.com/GGZ14/BetterBench/releases/tag/v0.6.1) · [Qualification details](TUNING_GUIDE.md#11-final-performance-and-qualification)

| Weighted single-stream metric | TP2 | TP4 |
| --- | ---: | ---: |
| Decode (tok/s) | **244.2** | **311.8** |
| Time to first token (TTFT, ms) | **51.4** | **39.8** |

Decode and concurrency used **temperature 1.0, top-p 0.95, top-k 20**, with no client seed. Prefill used greedy sampling at temperature 0.0 with a 16-token output cap. Each topology completed all 392 measured requests, plus 34 warmups. On each topology, 127 of 160 measured single-stream requests reached the stock output cap.

### Single-stream decode by category

| Category | BetterBench weight | TP2 median (tok/s) | TP4 median (tok/s) |
| --- | ---: | ---: | ---: |
| Chat | 0% | 181.6 | 233.2 |
| Code | 30% | 263.4 | 350.4 |
| File edit | 10% | 246.0 | 341.4 |
| JSON | 15% | 338.1 | 419.1 |
| Math | 0% | 348.0 | 459.0 |
| Prose | 15% | 163.5 | 208.0 |
| Reasoning | 20% | 196.0 | 235.4 |
| Summarization | 10% | 261.5 | 313.6 |

Weighted decode and TTFT use the category medians and BetterBench's stock weights.

### Concurrency

| Concurrent requests | TP2 aggregate (tok/s) | TP4 aggregate (tok/s) | TP2 median request decode (tok/s) | TP4 median request decode (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| C1 | 221.9 | 283.6 | 258.2 | 337.0 |
| C2 | 325.1 | 442.0 | 203.0 | 284.9 |
| C3 | 433.7 | 616.5 | 177.9 | 257.9 |
| C4 | 487.0 | 721.7 | 150.3 | 226.9 |

Each level measured 48 requests. Aggregate throughput divides total completion tokens by elapsed wall time for the level, including TTFT.

### Prefill

| Nominal fixture (tokens) | Actual median prompt tokens TP2 / TP4 | Median prefill (tok/s) TP2 / TP4 | Median TTFT (ms) TP2 / TP4 |
| ---: | ---: | ---: | ---: |
| 2,000 | 1,517 / 1,520.5 | 7,100.7 / 8,626.9 | 211.8 / 174.6 |
| 8,000 | 5,926.5 / 5,931.5 | 7,152.6 / 7,328.9 | 831.6 / 807.9 |
| 16,000 | 11,845.5 / 11,801.5 | 7,191.9 / 7,155.9 | 1,647.9 / 1,649.9 |
| 32,000 | 23,511.5 / 23,598 | 7,088.2 / 7,013.5 | 3,315.6 / 3,365.8 |
| 64,000 | 46,989.5 / 47,093 | 6,951.3 / 6,856.3 | 6,764.3 / 6,872.1 |

Each fixture had eight measured requests. Prefill throughput is the median of actual prompt tokens divided by TTFT per request.

## Real-world long-context performance

### NEON DRIFT — A Cyberpunk Flythrough

A DeepSeek Harness coding and visual-debugging session used the pre-packaging TP4 INT4 service with `xhigh` reasoning. Across **271 inference requests** and **339 tool calls**, it generated **406,512 tokens**, reached **478,608 actual prompt tokens** in a single request, and recorded **zero compactions or inference failures**. Weighted prompt-cache reuse was **98.06%**.

| Actual prompt depth | Requests | Pooled client-observed decode (tok/s) |
| --- | ---: | ---: |
| Under 64K | 9 | 219.5 |
| 64K to under 128K | 13 | 270.5 |
| 128K to under 256K | 95 | 215.4 |
| 256K to under 384K | 77 | 194.5 |
| 384K to under 445K | 41 | 178.7 |
| Above 445K | 36 | ≈180.1 |
| **Whole session** | **271** | **208.7** |

Here K means 1,000 tokens. The deepest request generated a short 159-token reply. The **78,647,757 cumulative input tokens** include repeated cached prefixes across requests. Actual depth is the prompt token count of an individual request. Pooled decode divides total generated tokens by summed Harness decode time. Its clock includes client and transport overhead, and server-side timing was unavailable for this session. [Long-context evidence and timing definitions](TUNING_GUIDE.md#11-final-performance-and-qualification)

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
| [TP4](profiles/tp4.json) | 4× 32 GiB Arc Pro B70 | 83% | 1,459,277 tokens | 2 images, up to 336 × 336 each |

TP2 needs more free memory per card at startup. The clean-image engine targeted 27.72 GiB per card on TP2 and 25.15 GiB on TP4, using its reported device capacity. Both profiles admit **1,048,576 input-plus-output tokens per request** at the model's native limit. Four concurrent request slots share the listed cache pool. The 1.0.1 qualification confirmed the same admission limit and KV pools and ran cold prompts up to **98,304 input tokens on TP2** and **196,608 on TP4**. The full-length execution measurement comes from the earlier FP8 TP4 implementation. [Context and cache qualification](TUNING_GUIDE.md#11-final-performance-and-qualification)

The API supports streaming, separated Qwen4 reasoning, automatic function tool calls with tool-result continuation, schema-constrained structured output, and the bounded image inputs above. The target handles vision. The drafter is text-only, and video is disabled.

## Installation and operation

### B70 LLM Controller

1. Install B70 LLM Controller **1.0.2 or newer** and run `b70ctl --version` to check it. Open **Model Packs → Browse Available Packs** and choose **Qwen4-35B-A3B INT4 DFlash2 (Controller 1.0.2+)**, version **1.0.1**. [Controller release](https://github.com/wu1ff/B70-LLM-Controller/releases/tag/v1.0.2)
2. Select the **Qwen4-35B-A3B INT4** target. Controller acquires the corrected runtime by its immutable GHCR digest, installs or reuses the pinned checkpoints, and mounts them read-only. For a local import, download and extract the 1.0.1 model-pack archive, verify `sha256sum -c SHA256SUMS` from its root, and select that directory in **Model Packs → Import Local Pack**. [Pack release](https://github.com/wu1ff/B70-LLM-Controller/releases/tag/qwen4-35b-a3b-v1.0.1) · [Pack manifest](pack.json) · [Checkpoint preparation](BUILD.md#prepare-the-external-checkpoints)
3. In **Run Model**, choose **Qwen4-35B-A3B INT4**, the card count, the **1,048,576** context profile and **DFlash2**. Use **Local** to bind `127.0.0.1` or **LAN** to bind all IPv4 interfaces. The default host port is 8000.
4. Use **Runtime** to check readiness, view logs or stop serving. When `GET /health` returns HTTP 200, use `/v1` on the selected host port and API model ID `qwen4-int4`. The compatibility alias `qwen4-fp8` serves the same INT4 checkpoint. Controller binds a persistent cache at `/cache` for the runtime image and host stack. Triton uses `/cache/triton/tp2` for TP2 and `/cache/triton/tp4` for TP4 so each topology can reuse its own compiled kernels across launches.

To upgrade an existing 1.0.0 installation, stop its running service through **Runtime**, reopen **Browse Available Packs**, select the Qwen4 entry marked **Update Available**, and confirm the update to **1.0.1**. Then launch from the 1.0.1 pack. An installed 1.0.0 manifest stays pinned to the old image digest even after the public tag moves. If you imported 1.0.1 locally, select that version in **Run Model** and use **Finish Update** in the catalog to retire 1.0.0.

The managed launch exposes the complete `/dev/dri` device directory and mounts `/dev/dri/by-path` read-only for oneCCL. Level Zero enumerates GPUs in ascending PCI order and applies each profile's `ZE_AFFINITY_MASK`. Use `xpu-smi discovery` to check PCI addresses on an all-B70 host. The shipped TP2 mask `0,1` selects the first two devices, which are `0000:03:00.0` and `0000:43:00.0` on the benchmark host. TP4 uses `0,1,2,3`. The launch uses a flat device hierarchy, Docker's default seccomp profile, private IPC and 8 GiB of shared memory.

For a different pair or a mixed-GPU host, identify the intended cards in the complete PCI-ordered Level Zero device list. After verifying the extracted files and before importing, update the relevant profile's `launch.environment.ZE_AFFINITY_MASK` in `pack.json` if the indices differ. Select exactly two indices for TP2 or four for TP4. [Pack manifest](pack.json)

### Standalone Docker

The 1.0.1 runtime is published at `ghcr.io/wu1ff/qwen4-35b-a3b-b70:vllm-dflash2`. The launch example defaults to the corrected immutable reference. If you previously pinned the 1.0.0 digest, update the image reference and recreate the container with the corrected image. [GHCR package](https://github.com/users/wu1ff/packages/container/package/qwen4-35b-a3b-b70)

1. Follow the checkpoint instructions to download and verify both pinned snapshots. Mount them read-only at `/checkpoint` and `/draft`. Use materialized snapshots or make any linked Hub blobs visible in the container. [Checkpoint preparation](BUILD.md#prepare-the-external-checkpoints)
2. Pull the pinned 1.0.1 image and launch the chosen profile as shown below. Expose the selected B70s and their matching DRM by-path entries, set 8 GiB shared memory and unlimited memlock, and retain a writable Triton cache for that topology. [TP2 profile](profiles/tp2.json) · [TP4 profile](profiles/tp4.json)

```bash
docker pull --platform linux/amd64 ghcr.io/wu1ff/qwen4-35b-a3b-b70@sha256:9f4bb39a8bec84d5d4ff33ed5b816c7659a2a4fc28d9f7574322b3b6bb4cbd10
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
    'ghcr.io/wu1ff/qwen4-35b-a3b-b70@sha256:9f4bb39a8bec84d5d4ff33ed5b816c7659a2a4fc28d9f7574322b3b6bb4cbd10',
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

The source bundle includes the six base patches, the 007 residency patch, pinned dependency and checkpoint manifests, both build recipes and serving profiles, and upstream licenses. [Tuning guide](TUNING_GUIDE.md) · [Build and checkpoint instructions](BUILD.md) · [Patch inventory](patches/README.md) · [Source lock](manifests/source-lock.json) · [Residency build manifest](manifests/residency-shim.json) · [Checksums](SHA256SUMS) · [Licenses](licenses/)
