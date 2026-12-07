# Patch inventory

The 1.0.0 base build applies the six patches in `series.tsv` to the locked vLLM and vLLM XPU kernel source trees in order. The 1.0.1 build uses that immutable runtime as its base and applies 007 in a separate build stage. [Base patch order](series.tsv) · [Build instructions](../BUILD.md)

| Patch | Build input | Change |
| --- | --- | --- |
| [001](001-qwen4-xpu-upstream/71939-upstream.patch) | vLLM | Pinned Intel XPU contribution for Qwen4 from Artur Fierka. |
| [002](002-disk-backed-ple/disk-backed-ple.patch) | vLLM | Read-only disk-backed FP8 PLE and bounded pinned staging. |
| [003](003-qwen4-xpu-target/qwen4-xpu-target.patch) | vLLM | Native Qwen4 XPU target, attention and expert dispatch. |
| [004](004-dflash2-and-verification/dflash2-and-verification.patch) | vLLM | DFlash2 integration, exact verification and distributed vocabulary work. |
| [005](005-w4a16-kernel-integration/w4a16-kernel-integration.patch) | vLLM XPU kernels | W4A16 bindings and native routing. |
| [006](006-qwen4-native-extensions/qwen4-native-extensions.patch) | vLLM XPU kernels | Xe2 W4A16, Gated DeltaNet and hyperconnection native operators. |
| [007](007-level-zero-peer-residency/level-zero-peer-residency.patch) | 1.0.1 residency stage | Owner-directed Level Zero residency shim from Flash-Next vLLM 1.0.6. The recipe compiles and preloads it by default. |

[Residency source and binary identities](../manifests/residency-shim.json) · [Payload checksums](../SHA256SUMS) · [Tuning guide](../TUNING_GUIDE.md#10-the-selected-vllm-implementation)
