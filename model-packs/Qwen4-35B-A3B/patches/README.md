# Patch inventory

The 1.0.0 base build applies 001–006 in [`series.tsv`](series.tsv) to the locked vLLM and XPU kernel source. The 1.0.1 residency stage applies 007 over the immutable 1.0.0 runtime. Version 1.0.2 applies 008–013 in [`corrective-series.txt`](corrective-series.txt) over the immutable 1.0.1 runtime's installed vLLM source. See the [build instructions](../BUILD.md) for source-tree verification and runtime assembly.

| Patch | Build input | Change |
| --- | --- | --- |
| [001](001-qwen4-xpu-upstream/71939-upstream.patch) | vLLM | Pinned Intel XPU contribution for Qwen4 from Artur Fierka. |
| [002](002-disk-backed-ple/disk-backed-ple.patch) | vLLM | Read-only disk-backed FP8 PLE and bounded pinned staging. |
| [003](003-qwen4-xpu-target/qwen4-xpu-target.patch) | vLLM | Native Qwen4 XPU target, attention and expert dispatch. |
| [004](004-dflash2-and-verification/dflash2-and-verification.patch) | vLLM | DFlash2 integration, exact verification and distributed vocabulary work. |
| [005](005-w4a16-kernel-integration/w4a16-kernel-integration.patch) | vLLM XPU kernels | W4A16 bindings and native routing. |
| [006](006-qwen4-native-extensions/qwen4-native-extensions.patch) | vLLM XPU kernels | Xe2 W4A16, Gated DeltaNet and hyperconnection native operators. |
| [007](007-level-zero-peer-residency/level-zero-peer-residency.patch) | 1.0.1 residency stage | Owner-directed Level Zero residency shim from Flash-Next vLLM 1.0.6. The recipe compiles and preloads it by default. |
| [008](008-stateless-gdn-prefill-scheduling/stateless-gdn-prefill-scheduling.patch) | vLLM | Keep a fresh GDN prefill out of speculative decode padding. |
| [009](009-deterministic-onednn-primitives/deterministic-onednn-primitives.patch) | vLLM | Select deterministic oneDNN primitives per INT4 worker. |
| [010](010-dflash2-convolution-request-isolation/dflash2-convolution-request-isolation.patch) | vLLM | Mask cross-request draft convolution taps at the load. |
| [011](011-disk-ple-collective-graph-isolation/disk-ple-collective-graph-isolation.patch) | vLLM | Run the disk-PLE int8 all-reduce in an eager break during breakable capture. |
| [012](012-standard-invalid-proposal-protection/standard-invalid-proposal-protection.patch) | vLLM | Resample from the target distribution when the draft normalization is non-finite. |
| [013](013-invalid-target-and-prefix-cache-containment/invalid-target-and-prefix-cache-containment.patch) | vLLM | Detect invalid target rows, fail affected requests with a retryable error and unhash suspect prefix-cache branches. |

[Residency source and binary identities](../manifests/residency-shim.json) · [Payload checksums](../SHA256SUMS) · [Tuning guide](../TUNING_GUIDE.md#10-the-selected-vllm-implementation)
