# Qwen4-35B-A3B: a practical vLLM DFlash2 tuning guide

Qwen4-35B-A3B 1.0.2 serves a group-32 INT4 target and the trained BF16 DFlash2 drafter on two or four Intel Arc Pro B70 GPUs. The release uses BF16 caches, native Qwen4 sparse attention and STANDARD verification. Its development path started with the official FP8 checkpoint. The INT4 checkpoint first earned its place through memory capacity. Faster native routed execution, sparse attention and distributed vocabulary work later made it the stronger serving implementation. The runtime retains the Level Zero peer-residency correction from 1.0.1. Version 1.0.2 adds generation-correctness fixes and invalid-target containment. [Residency implementation](#level-zero-peer-residency)

C1–C4 denote client concurrency or occupied verifier width as indicated. K7 means seven drafted tokens. TTFT is time to first token or content-bearing update according to the client used. Component clocks, whole serving windows and practical client observations retain their original denominators in the tables below.

## 1. Runtime, model and correctness boundaries

### Qualification platform

| Component | Selected configuration |
| --- | --- |
| Accelerator | Two or four Intel Arc Pro B70 (Xe2), 32,656 MiB reported per card. Linux `xe`, Level Zero and NVMe storage for checkpoint access. |
| Runtime | Linux amd64 XPU base pinned by digest. Python 3.14.10, Torch 2.15.0+xpu, Triton 3.9.0+xpu, Transformers 5.25.1 and oneCCL 2022.1.2. vLLM `0.35.0rc1+gc605d54471939.xpu`. See the [source lock](manifests/source-lock.json). |
| Target | `Avesed/Qwen4-35B-A3B-INT4-W4A16` at `6f04793c74d66204a46488a1911ae6c595185705`. Symmetric group-32 INT4 routed experts with BF16 scales and activations, FP32 recurrent state, BF16 convolution state and original FP8 PLE. See the [target manifest](manifests/model-target.json). |
| Draft | `RadixArk/Qwen4-35B-A3B-Dflash2` at `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`. BF16 checkpoint and BF16 sliding KV. See the [drafter manifest](manifests/model-drafter.json). |
| Serving | TP2 or TP4, four request slots, 2,048-token prefill chunks, automatic prefix caching (APC), BF16 main and indexer KV, and 1,048,576 input-plus-output admission. |
| Speculation | Seven proposals plus an anchor, top-16 draft support, realized conditional proposal probabilities, STANDARD, and target and draft tensor parallelism at the same degree. |

The target has 40 transformer layers, 30 Gated DeltaNet (GDN) and 10 Qwen Sparse Attention (QSA). Hidden width is 2,048. Hyperconnection (HC) mixes four residual streams through rank-256 projections over the flattened 8,192-wide input. Each routed layer has 256 experts, top-8 routing and expert intermediate width 512. The native W4A16 operators see TP-local expert widths of 256 or 128. Target vocabulary storage has 248,320 rows. The indexer compresses four tokens per group and selects at most 512 groups, with history from the open group handled separately. This geometry determines which execution ideas transfer from a dense-attention model.

### Upstream foundation and the serving contract

Thien Tran and the upstream contributors supplied the Qwen4 MoE foundation in vLLM PR #71659. It added the Qwen4 MoE architecture and configuration on the Qwen4Exp implementation, QSA cache support on the supported NVIDIA routes and native Qwen4 chat, reasoning and tool handling. Its head is `90d317c06a31765c1ab8326ac1afe60533be01a4`, included by merge `937ab3837e9b19af5e79681c800e3c2edd3920e5` in the pinned base `c605d5447f77d9d28d904b2abf86889fa59e80e5`. [vLLM PR #71659][foundation] · [Merged commit][foundation-merge]

Artur Fierka supplied the Intel XPU Qwen4 port in the exact revision of vLLM PR #71939 shipped here, `b4116a4828cdda5a7a549f9cc0156f59b88f0246`, patch ID `eb4089ffee097549459590e593fc2a5246f55865`. It wired the XPU model and QSA execution, XPU-specific launch geometry, NVFP4 support, pinned-host PLE and XPU tests. An earlier revision is pinned because the PR evolved. The subsequent release work supplies disk PLE, the Qwen4 target optimizations, DFlash2 integration and distributed verification, and native group-32 Xe2 W4A16 execution. [vLLM PR #71939][xpu-pr] · [Pinned XPU contribution][xpu-commit] · [Source lock](manifests/source-lock.json)

| Investigation | Conditions and measurements | Outcome |
| --- | --- | --- |
| Official FP8 eager foundation | Real E4M3 block-128 expert execution on Xe2, BF16 main and indexer caches, pinned FP8 PLE and XCCL on both topologies. Observed device model storage was about 18.57 GiB/rank on TP2 and 9.74 on TP4 before the separate BF16 draft was added. | Established the checkpoint loader, native Qwen4 frontend, model state and XPU dispatch used in later comparisons. |
| Native in-model MTP | The target's own prediction layer uses HC feedback and QSA state. Fixed K3 was the qualified choice in the bounded native-MTP study. TP2 K7 completed short samples but stalled on longer prefill on two runs, with automatic Xe recovery. | MTP is a separate learned proposal mechanism and a historical baseline. The DFlash2-specific depth trials are in §6. |
| DFlash2 with Qwen4 feature taps | Five captures at layers 20/24/28/32/36 in the runtime, each 2,048 wide, after PLE and the attention-input HC mix. Concatenate to 10,240 features as expected by the draft projection. A residual-stream mean changes the trained input. | The attention-input tap matched the intended conditioning. Both early graph profiles passed 30/30 bounded authored checks. Eager mode produced useful output with recorded failures in the same family of tasks. |

The draft uses five causal GQA layers with 16 query and two KV heads of width 128 and a 2,048-token sliding window. The eight-position query supplies the anchor and seven proposed positions. The two learned BF16 codebooks have shape `[248320, 256]`. The target supplies the BF16 embedding and vocabulary head. Committed features must survive until their draft context K/V is written to the proper request slots. A request's effective history includes only the verified and retained prefix, with stops and output caps applied in order. [DFlash2 algorithm][dflash2]

## 2. GDN metadata, recurrence and address safety

### Prepare shared geometry while preserving individual state

GDN convolution and recurrence use the scheduler's actual row extents and group-specific state indices. FP32 recurrence and BF16 convolution history must describe the same accepted position after a verification round. Recurrent groups can share planning data for the same positions, while their backing destinations and restore indices stay distinct. Speculative steps can populate intermediate states, and acceptance chooses the state that becomes visible on the next forward. Prefix cache ownership is granted only to the state corresponding to the committed prefix.

| Investigation | Conditions and measurements | Outcome |
| --- | --- | --- |
| Reusable recurrent metadata | Earlier graph integration kept the per-group scheduling tensors at stable addresses and refreshed the current request rows on replay. Live probes checked changing request layouts, rejected suffixes and reused slots alongside independent QSA and PLE state. | Preserve per-group ownership and replay inputs through both FULL and ordinary execution. Stale metadata reuse across groups or changed bindings is inadmissible. |
| Native speculative convolution | A dedicated Xe2 convolution followed by the native delta-rule step replaced the monolithic path for eligible pure verification. The comparison covered 200 trials with one to four requests, both reorder modes and both SD/DS state layouts. | The separated kernel survived with matching convolution outputs and state on the tested operands. Mixed or unsupported layouts keep their applicable ordinary path. |
| Joined QKVZ and B/A | One checkpoint-valued GEMM exposes strided views to the native convolution, with 24 real projection comparisons at worst relative L2 `5.95e-5` and bitwise strided-convolution checks. The first native build reused an existing SYCL kernel identity with another parameter layout and produced garbled TP2 output. | Distinct kernel identities and guarded strides recovered the state/outputs. The selected worker enables the joined projection on both topologies, independently of expert reference order. It eliminates the separate B/A GEMM, measured near 3.4 µs per layer. |
| Recurrence launch and rollback | Eligible shapes use 64 work-items and two value channels per subgroup. Verification still materializes the eight FP32 positions, around 4 MB/layer on TP4 and 8 MB/layer on TP2 in the measured layout. | Preserve native accepted-offset state writes. A committed-only layout with replay of accepted tokens would need a new state lifecycle. It remains untested in serving. |

### Address width and tensor layout are separate checks

The shipped native convolution and recurrence widen state indices before multiplying by a state stride. Packed views validate state length and respect the underlying strides. This protects the element address where it crosses a signed 32-bit product. Slot identity, row extent and stride layout each require their own checks. The long-position FP8/DFlash2 probes checked live accepted-prefix state, separate cache groups and isolated request reuse, including 53 compression-slot checks per TP2 rank in the allocator-frontier run. Those checks cover the cache geometry exercised by the long-position probes. The selected packed and standard GDN source is in the [native extensions patch](patches/006-qwen4-native-extensions/qwen4-native-extensions.patch).

## 3. Graphs, ownership and communication

### Capture real work at the occupied width

At K7, uniform C1–C4 verification exercises 8, 16, 24 or 32 target rows. FULL replay has a descriptor for each width and separate QSA choices within it. Breakable PIECEWISE prefill has its own token-count grid. Disk PLE finishes its bounded publish before the device graph reads it. Graph-owned metadata and sampler staging survive replay, and per-request values are copied into those owned buffers after admission. A warmed replay and the first execution of a compiled signature are separate latency cases.

| Investigation | Conditions and measurements | Outcome |
| --- | --- | --- |
| Breakable graph execution and APC | Early FP8/DFlash2 on a 96-output-token screen moved C1/C4 from 19.1/62.6 to 126.9/227.7 aggregate tok/s on TP2 and 17.1/66.4 to 122.3/295.5 on TP4 as graph and APC were enabled together. Isolated APC tests used aligned, divergent and salted prefixes. | Kept graph and cache support. The rate change covers both mechanisms together. |
| Stable graph bindings | A sampler graph retained temporary input addresses and later faulted. Rotating admission buffers needed owned staging for seeds, temperature and filters. A model-name predicate also left the first short-QSA captures inactive until dispatch matched the loaded model type. | Check actual replay bindings and active routes. Use persistent graph staging and prewarm eligible sampled and greedy widths. |
| Request and position ownership | A local BF16 head produces vocabulary shards. Request sharding exchanges full vocabulary rows to request owners. The first uneven splits were correct but added 4–7 ms. Fixed-count padded XCCL exchange makes uneven routing possible, with padding removed on receipt. On the position-owned route, ranks take contiguous verification positions within each request and gather compact decisions. | Retain position-owned STANDARD for eligible C1–C4, with request sharding and an eager single-request position sampler available on eligible alternative routes. Each rank sees the complete represented distribution for its rows. A shared earliest rejection or bonus determines the committed prefix. |
| Sampler capture and fallback | The graph path covers uniform K7 batches of one to four requests with eligible greedy or small-top-k sampling. Seeds and absolute positions remain request-scoped. Logprobs, grammar, masks, penalties or other unsupported cases follow the appropriate fuller route, as do ineligible shapes. | Keep the full-vocabulary path available. Captured filter or sampler algorithms must agree on route across the ranks that enter a collective. |

### Collective topology changes timing and arithmetic

A row-parallel reduction can overwrite a private GEMM output because it has a single consumer chain. The final path removes 40 defensive copies per target forward plus copies in the draft, while reducing the same operands. The TP2 low-latency experiment cut an eight-row collective from 19.0 to 7.8 µs. A later TP4 graph control measured ARC at 15.3 µs versus 26.5 µs for oneshot, and the matched 2,048-chunk serving change removed about 0.25 ms from the C1 cycle. Both final profiles use `CCL_SYCL_ALLREDUCE_ARC=1`. TP4 has more peers per collective and smaller local expert and projection shards. The balance favors TP4 for the final decode workload.

ARC and oneshot had similar deviation from a single-rounded FP32 sum in the four-rank study. They can produce different BF16 words. An earlier ARC profile changed chunking to 4,096 at the same time and failed strict output checks. It cannot assign those failures to the collective. TP4's retained reference-order expert route preserves its chosen accumulation schedule. Native whole-expert placement later left the slowest TP4 rank at 73.4 µs against 54.9 µs for tensor sharding at eight rows. Whole-expert EP is excluded in both shipped profiles.

## 4. Native kernels and the numerical target

### Group-32 W4A16 on Xe2

The compressed-tensors loader takes the checkpoint's packed INT32 values and BF16 group scales and maps the offset-binary nibbles to signed INT4. Every rank retains all 256 expert identities, with tensor-sharded gate/up and down projections. Native Xe2 DPAS uses the supplied per-group scaling and BF16 activation/epilogue boundaries. The down projection has K=256 on TP2 and K=128 on TP4. This layout drives the chosen tiles, subgroup schedules and prefetch. It also permits guarded fallback to the inherited vendor grouped route at other widths.

| Investigation | Conditions and measurements | Outcome |
| --- | --- | --- |
| Small-row grouped GEMM | Eight-row tiles, a tuned prefetch schedule, scale loads ahead of use and a subgroup prefix scan. In the component study, two routed GEMMs at eight rows moved from 86.9 to 47.1 µs on TP4 and from 112.4 to 84.6 µs on TP2. At 32 rows they moved 117.9→84.6 and 170.5→146.3 µs. | Keep group-32 specialization. Deeper register rings, spread tile mapping, small-M DPAS variants and extra scale prefetch produced little gain or lost. |
| Direct queue and medium prefill | Sort or compact top-8 routes once, reuse the queue across gate/up and down, and emit only routed rows. Preserve the BF16 gate/up boundary before SiLU/multiply. Eight-row full MoE moved 62.2→50.2 µs on TP4 and 93.3→80.2 µs on TP2 in warmed rotating-layer probes. TP2 later reached 71.8 µs from a 76.7 µs control. | The small route uses direct activation rows and compact intermediate rows. Gate/up and down select their prefill tiles independently. TP4 retains reference-order arithmetic on its protected path. |
| Group scaling and layout alternatives | Post-DPAS group scaling saved a few µs but moved expert output relative L2 by about 0.7%. K=64/128 timing-only controls used deliberately incorrect scales and had spills when pipelined. Lossless DPAS-lane packing lost at every TP2 verify width and offered no robust wider TP4 advantage. The exact fused decode/scale variant gave no gain at eight or more rows. | Retain checkpoint group scaling and a shared packed weight layout across decode and prefill. These are measured exclusions under the tested geometry. |
| Fused Triton route and shared-expert epilogue | Per-row softmax/top-8 uses the vendor reduction order and lowest-index tie rule. The last row builds the queue and resets the persistent counter. Across 1,200 randomized trials and 800 graph replays IDs, activations, gates and queue matched. Route weights differed by at most `1.8e-7`. The eight-row TP4 route fell 12.5→4.9 µs and its shared epilogue 12.6→5.5 µs. | Retain plain, renormalized top-8 with valid padding and no expert load balancing or routing capture. Other router contracts keep their existing path. |
| Full real-weight MLP | Across four checkpoint layers, both topologies, both TP4 orders and 8–32 rows, all 144 expert-ID comparisons agreed and 100 full outputs were bitwise equal. Worst relative L2 was `5.97e-5`. The eight-row TP4 block improved from about 65 to 56 µs. | The selected execution passed the routing and numerical controls on those widths and rank layouts, with the measured differences above. |

### Hyperconnection and rounding boundaries

HC down projects four residual streams into a compact activation for injection. The native split uses eight contiguous FP32 partial sums before BF16 projection and fused SiLU/injection. The up route fuses sigmoid gating and the four-stream mix. The rotating-weight probes gave maximum relative L2 of `0.000385` for down/injection and `0.000076` for up/mix. An earlier exact-order down projection matched oneDNN at rows 2–32 but took 17.4 versus 16.2 µs at eight rows and 19.6 versus 15.2 µs at 32. It lost on latency, and single-row oneDNN selected a different arithmetic route. The selected path keeps the qualified arithmetic and guards, including a fallback where batch invariance requires it.

In the retained INT4 comparison, 233 teacher-forced tokens gave mean absolute logprob changes of 0.0213 nats on TP2 and 0.0717 on TP4 against their previous build. The prior build's TP2-to-TP4 comparison was 0.0803 nats. Both topologies kept top-1 on 63/64 fresh-KV positions across the 2,048-token transition and on 64/64 across 32,768. This is a measured target-distribution change with accepted functional outcomes. STANDARD verifies against the distribution represented by the target that actually ran.

## 5. BF16, FP8 and INT4 experiments

### Expert precision and serving economy

| Investigation | Conditions and measurements | Outcome |
| --- | --- | --- |
| FP8 block weights with BF16 activations | The official checkpoint uses E4M3 expert matrices and FP32 block-128 scales. The XPU routed path uses native DPAS and scales its partials. Retiling small rows, staging prefixes and decoupling GDN convolution helped bring a historical TP4 cycle from 18.77 to 16.73 ms before PLE population. | Established a fast official-checkpoint baseline. Weight FP8 here describes a storage and compute route, separate from FP8 cache or PLE transport. |
| Initial W4A16 through the vendor kernel | On the eight-row component, INT4/FP8 full routed time was 123.8/145.3 µs on TP2 and 97.1/73.5 µs on TP4. Initial TP4 C1 cycle was 17.45 ms on INT4 versus 16.35 on the tuned FP8 profile. INT4 cut model residency by 6.56 GiB/rank on TP2 and 3.28 GiB/rank on TP4. | Memory made INT4 valuable before it led in decode. The vendor INT4 route remained slower at the smaller TP4 shape. The routed and prefill specializations in §4 changed the execution economics. |
| Checkpoint scope | The Avesed capture retains BF16 target dense projections, vocabulary, router, shared expert, vision, GDN and related paths. Comparison with the official FP8 source identified 120 changed BF16 HC tensors. The 128 FP8 PLE slices and scalar were byte-identical after reconciling the repacked shard. | All target-quality comparisons reflect the actual respective checkpoints. They cannot isolate just an expert-precision substitution. |
| Quantized main and indexer KV | Earlier BF16 target-activation profiles screened BF16/BF16, FP8/BF16, BF16/FP8, NVFP4/BF16, NVFP4/FP8 and FP8/FP8 main/indexer combinations. Individual FP8 substitutions and NVFP4/FP8 passed the bounded checks on both topologies. NVFP4/BF16 failed the TP2 code gate. FP8/FP8 failed a code gate on both, intermittently on TP4. NVFP4 main cache produced roughly 10.6–12.0% relative attention L2 versus BF16 on those controls. | Retain BF16 main, indexer and draft cache in the final INT4 profiles. The smaller quantized caches showed capacity benefits on their earlier profiles and lack equivalent final DFlash2 qualification. |
| BF16 head compression | Lossless exponent planes reduced a TP4 vocabulary shard from 254.3 to 200.3 MB in the prototype. The best eight-row time was 432.3 versus 437.5 µs. Seven-row head evaluation lost at 508.6 versus 439.2 µs. | Keep the dense BF16 target and draft head. Distributed processing changes where vocabulary rows are evaluated and sampled. |

The separate draft convolution is a BF16 execution change. Its grouped implementation rounds coefficients, products and accumulation at the original boundaries and disables FP fusion for the relevant Triton kernel. All 60 additional convolution comparisons in the native INT4 campaign matched bitwise. That lets the learned selector consume the original represented features. A faster selector-score tile changed 48 of 716,800 probed FP32 scores without changing the tested row argmax and was excluded because the sampler consumes probabilities across the full support.

## 6. Proposal quality, depth and verification policy

### Use the trained proposal distribution

The draft projects committed target features to K/V with the appropriate slot mapping. For each proposal position it forms 16 candidates from the shared vocabulary head. The learned selector scores those candidates conditioned on the anchor or the actually drawn preceding token. The original trained scorer is retained. The pre-temperature FP32 scores for the realized conditional distribution are cached in the persistent request slot with `−∞` outside support. The verifier reconstructs that proposal distribution `q` at the request temperature. The target distribution `p` comes from the active target after its request sampling controls.

STANDARD accepts proposal `x` with probability `min(1, p(x)/q(x))`. At the first rejection the replacement is sampled from normalized positive mass `[p−q]+`. After seven accepts, the final target row supplies the bonus draw. An eligible positional graph performs the ordinary per-row acceptance and residual draws using the persistent request's scores, seed and absolute position. It publishes only the prefix through the earliest rejection or the bonus. Target stop processing then trims to EOS, an explicit stop or the output budget and resolves outstanding placeholders. A 17-case scheduler oracle passed EOS and explicit stop at each of eight positions and the length-cap case. The older Flash-Next thinking/EOS guard was screened out because it changes the target policy and the Qwen4 parser, metadata and scheduler use their own semantics.

| Investigation | Conditions and measurements | Outcome |
| --- | --- | --- |
| K3, K5 and K7 on the FP8 target | At TP4 C1, K3/K5/K7 took 14.99/15.84/16.42 ms and returned 2.71/3.02/3.40 tokens per verification. C1 throughput fell about 13%/8% for K3/K5. K5 gained 7.6% at C2 on one pass and lost at C4. | Keep fixed K7. Concurrency-adaptive depth remains untested for the shipped DFlash2 implementation. |
| FP8 versus INT4 proposal alignment | On 87 paired sampled TP4 requests FP8/INT4 returned 3.228/3.164 tokens per verification, with a paired 95% interval of −0.037 to +0.164 for the difference. The matched greedy 29-request interval was −0.188 to +0.145. | No resolved advantage for either checkpoint in that cohort. Prompt and decode policy can substantially shift acceptance. |
| Lossless candidate traffic | Each rank sends BF16 score bits with candidate IDs in a single exchange. Two Triton top-k stages preserve the represented values and use lowest-ID tie order. On 560 rows the values agreed, with ID differences confined to ties against the unspecified XPU `topk` order. TP4 component time fell 109→53 µs and TP2 160→47 µs. | Keep candidate exchange and the defined tie rule. Small batches also shard the draft context projection by output channel, all-gathering the complete independent dot products. |
| Target vocabulary filtering | The early small-k optimization rebuilt the full sorted tail for the native softmax and cumulative sum. Adversarial tests exposed candidate overflow, NaN and signed-zero cases. The corrected route matched all 19 edge cases and 300 random probes. General or unsupported inputs use the appropriate stock path. | The fast path saves sort work while preserving the represented target filter in its tested domain. Sparse gathered masks apply the target row decision without replicating all filter work. |
| Further policy changes | Relaxed acceptance, BLOCK verification, proposal recalibration and lossy vocabulary transport were screened out. An early compact cross-rank candidate packet passed its component oracle but the host overflow check raised live TP4 C1 cycle to 14.55 ms. | Exact STANDARD with the original trained scores remains the qualified policy. Published BLOCK acceptance uses different target, hardware and workload conditions. |

## 7. Host overhead, PLE and memory residency

### Preserve the checkpoint's FP8 PLE representation

The single PLE layer has 16 n-gram heads with width 128. Its lookup table has 160,003,584 FP8 rows in 128 slices distributed across 11 safetensors shards. The 20,480,458,752 table bytes and one BF16 scale are preserved. Native dispatch validates the checkpoint identity, shard headers, tensor spans and scale, then maps only the rank-owned byte ranges read-only. The ordinary weight loader bypasses the row tensors. At serving time the n-gram IDs come from committed request history and the eligible continuation, including the applicable predecessor tokens. Rank-owned rows are staged as bytes, dequantized at consumption and combined across the rank owners.

The physical device holds a bounded stage for a 2,048-row dispatch. The clean image reported 4,458,496 pinned host bytes per rank including IDs and padding, and 4,194,304 device bytes per rank. Mapped spans were approximately 9.54 GiB/rank on TP2 and 4.77 on TP4. Mapped virtual address space, resident filesystem cache, pinned host memory and device storage are different accounting domains. Linux can reclaim file pages, and cold reads can introduce I/O latency.

| Investigation | Conditions and measurements | Outcome |
| --- | --- | --- |
| From pinned whole table to file backing | The FP8 foundation pinned about 9.54 GiB/rank on TP2 and 4.77 on TP4. Read-only mmap retained the exact rows and scalar. Internal rows, tensor boundaries, ten file crossings and TP shard edges passed the byte and live hash controls. In the early 4,096-token eager comparison warm disk TTFT was 952.4 ms on TP2 and 588.1 on TP4. Mostly cold one-off samples took 2,688.3 and 1,515.0 ms. | Use disk backing. Filesystem cache and process page-table state affect tail latency even when BF16 device execution is unchanged. |
| Populate at load, gather randomly | In the historical cold-cache TP4 trial, population off left 0.1% resident at readiness and measured a 17.90 ms first C1 cycle. Sequential advice plus `MADV_POPULATE_READ` reached full residence, added about eight seconds at startup and measured 16.42 ms. Random or will-need population added roughly 52–54 seconds. Warm cache with population disabled measured 16.46–16.50 ms. | Sequential population then random advice for gathers. Sparse page faults are a meaningful control variable. This startup comparison was on the earlier FP8/DFlash2 profile. |
| Bounded gather, copy and publish | Long gathers divide work across threads. Short gathers avoid worker dispatch. CPU preparation fences the device-to-host ID copy, fills only the active or padded region, then publishes to the fixed device buffer under stream/event ownership. The next consumer depends on copy completion. | Keep read-only data, padding handling and stage ownership. Failed publication quarantines the stage. Reload is unsupported for this route. |
| Vectorized gather and polling | Later host-only probes measured vectorized gather at 25→19 µs TP4 and 49→29 µs TP2. Spin-wait trimmed about 26 µs of wakeup latency. | Neither shipped. Completion polling consumes a CPU core per rank, and the probe measured only a subspan of the critical path. |

Each rank sees one local BF16 KV head over five draft layers, so logical resident draft KV costs 2,560 bytes per window token per rank. One 2,048-token window is about 5 MiB/rank before block rounding and lookahead. A separate replicated `4 × 7 × 248320` FP32 realized-proposal cache takes about 26.5 MiB per rank. These operands, the full-vocabulary sampling workspace and graph allocations have different lifetimes. Each of these buffers has its own ownership requirements under compression or paging.

### Level Zero peer residency

On the 1.0.0 runtime, `zeContextMakeMemoryResident` requests against a peer GPU could cause the driver to back a device USM allocation with system-memory GTT on the peer while the original allocation remained in the owner's VRAM. With large runtime pools this drove host RAM use up even though process RSS and pinned PLE buffers changed little. Matched runs recorded this memory in the host's `GPUActive` counter and corroborated it with per-client resident GTT in DRM `fdinfo`. [Intel Compute Runtime issue #968](https://github.com/intel/compute-runtime/issues/968)

Patch 007 reuses the Flash-Next vLLM 1.0.6 owner-directed residency shim. A `zeMemAllocDevice` epilogue tracks successful device USM allocations by Level Zero context, base address, size and owner device. The successful `zeMemFree` callback removes the record. A `zeContextMakeMemoryResident` prologue classifies the entire requested range in its context and substitutes the owner device for an eligible peer request. The original pointer and byte count proceed through the normal loader and driver call. Owner-device requests and unclassified ranges pass through. Allocations of **4 MiB or less** keep their peer handling for runtime pools. Allocations with oneCCL (`libccl.so.*`) on the allocation call stack keep their peer handling for collectives. [Patch 007](patches/007-level-zero-peer-residency/level-zero-peer-residency.patch)

The image preloads the shared object for both launch paths. Its constructor sets `ZE_ENABLE_TRACING_LAYER=1`, initializes Level Zero and enables the official loader tracer with the residency prologue and allocation/free epilogues. Tracer setup failure stops the process. Historical residency qualification checked the shim, Level Zero loader and oneCCL mappings on all GPU workers and correlated PIDs with the active tracer and callback summaries. A two-GPU probe exercised owner handling, a preserved pool peer call, a redirected 5 MiB peer call, an untracked host pointer and successful frees. Across the standalone GPU workers at readiness, `peer_suppressed` counted 343 redirects on TP2 and 882 on TP4. Controller launches recorded 343 and 897, respectively. These counters count calls. [Build integration](BUILD.md#historical-source-foundations)

| Standalone observation | 1.0.0 → 1.0.1 `GPUActive` (GiB) | Driver-accounted reduction | 1.0.0 → 1.0.1 host used (GiB) |
| --- | ---: | ---: | ---: |
| TP2 ready | 55.29 → 5.88 | 49.41 GiB (89.4%) | 83.92 → 33.83 |
| TP2 after 98,304 cold input tokens | 55.55 → 5.90 | 49.65 GiB (89.4%) | 84.22 → 34.30 |
| TP4 ready | 99.70 → 11.04 | 88.65 GiB (88.9%) | 137.30 → 47.95 |
| TP4 after 98,304 cold input tokens | 100.71 → 12.07 | 88.64 GiB (88.0%) | 138.72 → 49.49 |

Host used is `MemTotal − MemAvailable` on the 256 GiB test system. Filesystem pages remained reclaimable, including about 19.07 GiB of page-rounded PLE mappings. Physical VRAM on the serving cards at readiness stayed within 2.02 MiB per card of the 1.0.0 observations.

Both topologies completed cold 32,768- and 98,304-token prompts with zero cached input tokens in the matched standalone runs. Both Controller profiles completed the cold 32,768-token check. Corrected standalone TP4 also retrieved a code near token 120,000 from a cold 196,608-token prompt. `GPUActive` peaked at 12.08 GiB, about 16 MiB above the 98,304-token sample, and physical VRAM stayed flat between those samples. The 1.0.1 KV pools remained **1,130,581 tokens on TP2** and **1,459,277 on TP4**, with four slots sharing the pool and the **1,048,576-token** input-plus-output request limit. [Historical 1.0.1 qualification](https://github.com/wu1ff/B70-LLM-Controller/blob/qwen4-35b-a3b-v1.0.1/model-packs/Qwen4-35B-A3B/TUNING_GUIDE.md#101-residency-and-performance-qualification)

## 8. Attention, prefill, admission and cache capacity

### Select attention by actual causal extent

For eligible short requests the causal extent is within the 2,048-token QSA budget. The short FULL graph reads causal pages directly. It still writes raw and compressed indexer keys for subsequent long sparse replays. Longer uniform verification up to a scheduler-proven 32,768-token batch bound uses a capped selector descriptor. At larger extents the full selector sees the full causal page table. Sparse execution uses top-512 compressed blocks and the open-group tail, with a BF16 QK/softmax/PV path for both topologies in decode and eligible TP2 sparse prefills. TP4 sparse prefill uses the existing native traversal. Guard decisions use the whole batch bound and actual loaded model, so a single out-of-class request cannot enter an insufficient graph.

| Investigation | Conditions and measurements | Outcome |
| --- | --- | --- |
| QSA position preparation and history | Fused normalization and M-RoPE prepare main query/key, index query where needed and the output gate. Compression reads the old raw ring before the fused writer stores compressed keys, raw keys and three position coordinates. At eight rows post-pooling work fell 22.8→8.3 µs. | Preserve the group's old history across chunk boundaries and keep writes on the short route. Paging, padding and rank-local row counts remain part of route admission. |
| Short prefill and general sparse attention | Tiled paged causal attention serves eligible short prefill. At 256 rows, 8K context and eight local Q heads the sparse attention component took 1.04 ms versus 3.71 in its control. Alternative dense-masked and block-union paths lost or gave limited benefit. The widest fused tile exceeded workgroup local memory. | Retain shape-specific dispatch. Longer history still requires the selector and full page-table fallback. |
| Indexer and prefill graph geometry | Smaller BF16 indexer tiles matched sampled FP32 scores and cut the 512-query/32K index score stage from 2.72 to 0.15 ms. Launch-grid row counts avoid separate partial PV/merge builds for odd tails. Fourteen tail comparisons matched bitwise. More page-aligned PIECEWISE bins reduced uncaptured tails. | The matched TP2 ~11.8K fixture moved 3,747→7,166 tok/s. The historical TP4 stock ~47K band moved 5,543→6,845 tok/s. These gains include graph and dispatch changes. An apparent later prefill loss came from missing graph sizes and cleared when those captures were restored. |
| Sustained fresh-KV depth | With 256 returned tokens, final pre-packaging TP4 cycle times at 4,096 / 16,384 / 32,768 input were 11.32 / 11.70 / 12.31 ms. TP2 was 14.42 / 14.80 / 15.38 ms. A preceding graph build with ARC measured 12.64 / 15.74 ms at 131,072 for TP4 / TP2. | The selector grows with context while sparse value work is bounded by selection. These fixed-output decode windows isolate cycle cost at the tested depths. |

### Admission, physical cache and requests at depth

The target's QSA main and compressed-index pages, GDN groups, PLE convolution and raw index rings share a physical backing pool with fixed state reservations and per-group strides. Multiple descriptors can alias the same storage. Summing descriptor sizes would double-count that pool. The raw ring is request-local and outside APC. The draft's projected context belongs to a committed position, with its query anchor separate. The in-model MTP route requires a next-token-dependent prefix hash. Admission has to account for fixed grouped state and draft lookahead as well as requested input and output.

| Implementation and topology | Admission and actual execution | Result |
| --- | --- | --- |
| Earlier FP8 DFlash2, TP2 | On a clean 262,144-token operating profile. A separate allocator diagnostic reached 300,576 prompt tokens with a 96-token output budget. | Cold 262,048-token retrieval and the diagnostic frontier retrieval returned correct results and EOS. The standing profile remained at 262,144 tokens. |
| Earlier FP8 DFlash2, TP4 | Native 1,048,576 input plus output qualified with 1,048,480 cold input and 96 reserved outputs. A separate forced run filled all 96. | Correct cold retrieval at 724.208 s client TTFT and 1,448 newly computed prompt tok/s on the server prefill clock. Repeat hits reused 1,048,320 tokens. Tested rejection just over limit, cancellation and post-eviction miss. A later optimized FP8 build repeated the native retrieval at 723.3 s. |
| Earlier FP8 DFlash2, TP4 independent concurrency | Four independent contexts of 245,664+96 each completed cold and warm without preemption. C2 at 524,192+96 and C3 at 335,776+96 each returned the original retrieval correctly. | One follow-up calculation in each C2 and C3 cohort failed even after warm repeats. Correct source access and correct multi-turn arithmetic were separate observations. |
| Selected INT4 serving geometry | Both topologies admit 1,048,576 tokens. Startup on the clean image reported 1,130,581 pool tokens TP2 and 1,459,277 TP4. The preceding tuned INT4 stack supplied the depth screens in this section and the TP4 practical session in §11. | The clean image checked advertised and engine admission, BF16 cache allocation and short APC behavior. Full native execution was qualified on the earlier FP8 TP4 implementation. Four simultaneous slots share the pool. |

## 9. Integration and alternatives screened before execution

| Integration or alternative | Conditions and measurements | Disposition |
| --- | --- | --- |
| Qwen4-specific source integration | The upstream XPU branch and earlier independent Qwen4 XPU work provided suitable precision, state and test references. The selected stack used the pinned Qwen4 foundation and exact Intel contribution, then checked its own FP8 bring-up and later INT4 model type. | Use Qwen4-specific geometry and frontend. An older dense adapter, group-128 complete-expert kernels and older positional or page grids were screened by source and were incompatible as direct substitutions. [Earlier Qwen4 XPU work][xpu-early] |
| Multimodal and request protocols | The Python frontend uses the Qwen4 tokenizer and reasoning/tool parsers. Smoke covered execute-and-check code, schema replay, reasoning plus EOS, a linked tool result and ordered vision on TP4. Earlier runs also covered streaming, cancellation and slot reuse. | The shipped allowance is one TP2 or two TP4 images with a 336 × 336 bound and zero video. Full native multimodal length, broader media pressure and longer mixed-workload soak remain untested. |
| Native Xe2 weight formats | Day-zero CUDA QSA/FP4 and other vendor or community checkpoints have different layouts and backends. The official FP8 tensor format requires block-scale math. The selected INT4 path requires its own compressed-tensors pack and group width. | Reuse numerical or paging tests where compatible. Cross-vendor CUDA kernel transfer and further quantization of the selected head or draft were screened out. |
| Target state alternatives | Earlier recurrence donor paths had incompatible metadata and ownership geometry. The upstream replay-state alternative applies to non-speculative execution. Different context/parallel layouts require different state and collective proofs. | The selected release stays on TP2/TP4. Committed-only recurrent storage, physical draft-KV head sharding, alternate PP/DP/context parallelism and custom peer collectives have no end-to-end qualification here. |
| Observer and route failures | Eager Torch XPU profiling produced a one-step attribution window but could stall the engine afterward. Other experiments hit device-lost with transient sampler graph storage, and a small-router Triton tile faulted during an isolated microbenchmark. | Blocked diagnostics and rejected code paths supply bounded evidence only. The selected measurements come from ordinary serving windows and the component results use their stated scopes. |

## 10. The selected vLLM implementation

The 1.0.0 base applies patches 001–004 to the pinned vLLM source and 005–006 to the pinned vLLM XPU kernel tree. Native GDN, HC and W4A16 libraries are built against the pinned SYCL-TLA headers and oneAPI ABI. The vendored XPU runtime wheel supplies the remaining inherited operators. The selected base passed verification of all nine library outputs and ten XPU operator registrations. The native source includes the final grouped/prefill template rename and removes unused register-ring, fused decode/scale, scale-prefetch and spread-tile experiments from the shipped headers. The recorded cleanup rebuild matched the nine native binaries byte for byte. The 1.0.1 recipe applies patch 007 in a separate shim stage against the immutable base. It copies the resulting shared object into one additional layer and sets the default `LD_PRELOAD`. [Build recipe](build/Dockerfile.residency) · [Residency build manifest](manifests/residency-shim.json) Version 1.0.2 applies patches 008–013 over the immutable 1.0.1 runtime, covering 15 installed vLLM files. [Corrective builds](BUILD.md) · [Full patch inventory](patches/README.md)

| Patch | Selected implementation and reason | Release source |
| --- | --- | --- |
| 001 | Exact Intel XPU contribution on the pinned Qwen4 MoE base. Supplies XPU QSA and model integration plus upstream tests. Its NVFP4 code is present and the release profiles choose BF16. | [Qwen4 XPU upstream patch](patches/001-qwen4-xpu-upstream/71939-upstream.patch) |
| 002 | Read-only FP8 PLE spans, pinned bounded staging, published checkpoint header manifests, loader bypass and matching committed token history. | [Disk-backed PLE](patches/002-disk-backed-ple/disk-backed-ple.patch) |
| 003 | Native target dispatch, HC, GDN bindings, QSA short/bounded/full route geometry, QSA stores and indexing, in-place reductions and guarded fused W4A16 MLP routing/epilogue. | [Qwen4 XPU target](patches/003-qwen4-xpu-target/qwen4-xpu-target.patch) |
| 004 | Qwen4 DFlash2 eligibility, BF16 draft convolution, vocabulary top-k/transport and context projection, STANDARD position and request ownership, exact-filter handling, and `Qwen4Int4Worker` integration. | [DFlash2 and verification](patches/004-dflash2-and-verification/dflash2-and-verification.patch) |
| 005 | W4A16 Python binding and dispatch of grouped, routed, medium and prefill routes, with inherited vendor fallback. | [W4A16 kernel integration](patches/005-w4a16-kernel-integration/w4a16-kernel-integration.patch) |
| 006 | Native Xe2 group-32 W4A16 operator implementations, three GDN native families and native HC. | [Qwen4 native extensions](patches/006-qwen4-native-extensions/qwen4-native-extensions.patch) |
| 007 | Owner-directed Level Zero peer residency for eligible tracked device allocations, preserving owner, oneCCL, unclassified and small-pool cases. | [Level Zero peer residency](patches/007-level-zero-peer-residency/level-zero-peer-residency.patch) |

### Effective serving configuration

The actual release worker is `vllm.v1.worker.qwen4_int4_worker.Qwen4Int4Worker`. The API serves `qwen4-int4` with the compatibility alias `qwen4-fp8`. It uses the `/checkpoint` and `/draft` read-only mounts, `qwen4` tokenizer and parsers, and BF16 cache throughout. Expert parallelism is disabled. Batch-sharded sampling, APC and ARC are enabled. See the [TP2 profile](profiles/tp2.json) and [TP4 profile](profiles/tp4.json).

| Profile setting | TP2 | TP4 |
| --- | --- | --- |
| `--tensor-parallel-size` and `draft_tensor_parallel_size` | 2 | 4 |
| `--gpu-memory-utilization` | 0.915 | 0.83 |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | 128 | 256 |
| `QWEN4_XPU_MOE_REFERENCE_ORDER` | 0 | 1 |
| Image allowance (336 × 336) | 1 | 2 |
| `--max-model-len` / `--max-num-batched-tokens` / `--max-num-seqs` | 1,048,576 / 2,048 / 4 | 1,048,576 / 2,048 / 4 |

The TP4 `--speculative-config` value is shown below. TP2 sets `draft_tensor_parallel_size` to 2.

```json
{
  "method": "dflash",
  "model": "/draft",
  "num_speculative_tokens": 7,
  "draft_tensor_parallel_size": 4,
  "rejection_sample_method": "standard",
  "draft_sample_method": "probabilistic",
  "kv_cache_dtype": "bfloat16",
  "attention_backend": "TRITON_ATTN"
}
```

Both profiles set `cudagraph_mode` to `FULL_AND_PIECEWISE` with `use_breakable_cudagraph` enabled. FULL captures decode request sizes 1, 2, 3 and 4. PIECEWISE captures 8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 576, 768, 1,024, 1,152, 1,280, 1,536, 1,600, 1,728, 1,920 and 2,048 prefill tokens. `--engram-config` enables disk offload with CPU offload disabled. The selected environment includes:

```text
CCL_SYCL_ALLREDUCE_ARC=1
QWEN4_XPU_DFLASH2_FUSED=1
QWEN4_XPU_GENERAL_SPARSE_ATTN=1
QWEN4_XPU_SHORT_QSA=1
QWEN4_XPU_HC_SPLIT_DOWN=1
QWEN4_XPU_NATIVE_HC=1
QWEN4_XPU_VERIFY_ROW_FILTER=1
QWEN4_XPU_VERIFY_ROW_SAMPLER=1
QWEN4_XPU_W4A16_FUSED_MLP=1
QWEN4_XPU_W4A16_PREFILL=1
QWEN4_XPU_W4A16_ROUTED=1
```

The source distribution carries the checksummed patches, pinned manifests, recipes, profiles and licenses. Rebuilding the 1.0.0 base adds separately obtained source archives and the Transformers wheel. The 1.0.1 recipe compiles the shim against the immutable 1.0.0 base. The 1.0.2 recipe inherits that shim and verifies the reconstructed Python files against the released runtime. Checkpoints and the runtime compiler cache are consumed at serving time. [Build instructions](BUILD.md) · [Patch inventory](patches/README.md) · [Native target list](manifests/native-targets.tsv) · [Source checksums](SHA256SUMS)

## 11. Final performance and qualification

### Stock BetterBench 0.6.1 on the corrected runtime

One stock run per topology used BetterBench `v0.6.1` at `f72bb9011a830fd98e82ab89d01e549efa76e9c5` with corpus 1.0 (29 prompts, eight categories, hash `e332dceff176d033`). Both used the qualified 1.0.2 runtime with warmed persistent compiler caches. Decode and concurrency used temperature 1.0, top-p 0.95, top-k 20 and no client seed. Each topology completed 160 single-stream, 192 concurrency and 40 prefill requests, plus 34 warmups. All 392 measured requests per topology succeeded. There were no prefix-cache hits or containment events in the benchmark. [BetterBench 0.6.1][betterbench]

TP4 used PCI addresses `0000:03:00.0`, `0000:43:00.0`, `0000:83:00.0` and `0000:c8:00.0` (PCI-ordered affinity `0,1,2,3`). TP2 exposed only `0000:03:00.0` and `0000:83:00.0` and their DRM by-path entries (host Level Zero indices `0,2`). The Controller TP2 default is `0,1`, which selects `03:00.0` and `43:00.0` on this host.

| Metric | TP2 | TP4 |
| --- | ---: | ---: |
| Measured requests completed / errors | 392/392 / 0 | 392/392 / 0 |
| CLI duration | 11m 51s | 9m 36s |
| Single-stream requests reaching output cap | 125/160 | 128/160 |

#### Single-stream decode

Twenty measured requests per category. BetterBench weights code 0.30, reasoning 0.20, prose 0.15, JSON 0.15, file edit 0.10 and summarization 0.10. Chat and math carry zero weight. Stream-update gaps measure time between updates, each of which can carry multiple tokens. The TTFT p99s for 20 samples are undersampled.

| Category | TP4 decode p50 (tok/s) | TP2 decode p50 | TP4 TTFT p50 / p99 (ms) | TP2 TTFT p50 / p99 | TP4 update gap p50 / p99 (ms) | TP2 update gap p50 / p99 | Tokens per update TP4 / TP2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | 227.0 | 185.6 | 42.4 / 44.7 | 53.8 / 57.2 | 10.76 / 11.16 | 14.04 / 14.64 | 2.56 / 2.58 |
| Code | 347.9 | 264.1 | 40.1 / 40.7 | 51.8 / 52.7 | 10.78 / 11.10 | 14.15 / 14.93 | 3.26 / 3.33 |
| File edit | 356.6 | 269.4 | 42.6 / 48.7 | 52.4 / 61.1 | 10.82 / 11.22 | 14.18 / 14.98 | 3.72 / 3.66 |
| JSON | 407.1 | 318.3 | 39.8 / 42.0 | 51.8 / 53.9 | 10.76 / 11.08 | 14.02 / 14.66 | 4.15 / 4.25 |
| Math | 451.8 | 342.1 | 37.7 / 41.9 | 47.5 / 54.9 | 10.78 / 11.14 | 14.13 / 14.96 | 4.49 / 4.57 |
| Prose | 212.0 | 168.3 | 38.0 / 40.5 | 48.5 / 54.3 | 10.71 / 11.01 | 14.02 / 14.72 | 2.20 / 2.26 |
| Reasoning | 255.1 | 181.0 | 39.8 / 42.0 | 51.7 / 55.5 | 10.79 / 11.11 | 14.17 / 15.01 | 2.50 / 2.47 |
| Summarization | 325.1 | 261.7 | 42.1 / 48.3 | 55.6 / 61.1 | 10.80 / 11.18 | 14.12 / 15.01 | 3.35 / 3.43 |
| **Weighted** | **316.4** | **241.5** | **40.1** | **51.7** | **10.77 / 11.10** | **14.12 / 14.89** | |

#### Concurrency

Each level had 48 requests. Aggregate throughput divides completion tokens by the full level wall time. Per-request rates describe the distribution of individual decode rates. Two TP4 C2 TTFT observations reached 1.38 s and 1.82 s, with the other 46 at or below 72 ms.

| Level | TP4 aggregate (tok/s) | TP2 aggregate | TP4 per-request decode p50 / p10 / min | TP2 per-request p50 / p10 / min | TP4 TTFT p50 / p99 (ms) | TP2 TTFT p50 / p99 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 292.6 | 220.6 | 338.3 / 216.1 / 169.4 | 257.9 / 157.3 / 144.9 | 40.1 / 47.7 | 51.9 / 61.2 |
| C2 | 447.0 | 331.4 | 290.0 / 172.0 / 71.2 | 202.4 / 121.0 / 111.9 | 55.2 / 1,610.8 | 75.4 / 175.0 |
| C3 | 599.6 | 431.7 | 264.0 / 153.8 / 133.1 | 178.3 / 112.0 / 95.2 | 60.8 / 98.3 | 83.5 / 134.0 |
| C4 | 723.4 | 497.3 | 218.7 / 148.4 / 130.6 | 153.0 / 99.0 / 83.7 | 64.7 / 105.2 | 90.1 / 141.4 |

#### Cold prefill

The stock prefill phase used temperature 0, a 16-token output cap, two warmups and eight measured requests per fixture. Rates divide each actual prompt count by its TTFT before aggregation.

| Fixture target | Prompt tokens p50 (TP4 / TP2) | TP4 TTFT p50 (ms) | TP2 TTFT p50 | TP4 PP tok/s low 1% / median / p99 | TP2 PP tok/s low 1% / median / p99 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | 1,526.5 / 1,517.5 | 182.9 | 218.7 | 8,141 / **8,269** / 8,355 | 6,811 / **6,909** / 6,961 |
| 8,000 | 5,949.5 / 5,922.5 | 825.2 | 838.6 | 7,067 / **7,195** / 7,248 | 7,025 / **7,062** / 7,182 |
| 16,000 | 11,899.5 / 11,816.5 | 1,699.4 | 1,653.7 | 6,979 / **6,998** / 7,015 | 7,122 / **7,141** / 7,163 |
| 32,000 | 23,608.5 / 23,562.5 | 3,435.4 | 3,319.0 | 6,850 / **6,864** / 6,886 | 7,081 / **7,104** / 7,113 |
| 64,000 | 47,082 / 47,118 | 7,007.8 | 6,801.6 | 6,712 / **6,719** / 6,725 | 6,925 / **6,935** / 6,972 |

#### Speculative acceptance

These serving counter deltas cover all 426 requests per topology, including warmups and prefill. Mean acceptance length includes the anchor token. Verified proposals and acceptance are aggregated across requests.

| | Drafts | Proposed = verified | Accepted | Accepted / proposed | Mean acceptance length |
| --- | ---: | ---: | ---: | ---: | ---: |
| TP4 | 48,730 | 341,110 | 104,984 | **30.78%** | 3.154 |
| TP2 | 48,580 | 340,060 | 105,168 | **30.93%** | 3.165 |

Accepted per draft at positions 1–7 was 69.6%, 47.2%, 32.7%, 24.0%, 18.2%, 13.9% and 10.9% on TP2. On TP4 it was 69.4%, 46.9%, 32.5%, 23.8%, 18.0%, 13.9% and 10.9%.

### Correctness incidents and corrections

On the earlier runtime, a long, tool-enabled multimodal continuation intermittently degenerated into repeated punctuation from its first generated token. In a failing replay, STANDARD accepted none of the first 329 proposals. Follow-up traffic could reuse affected automatic prefix cache (APC) state, and a separate drafter defect could spread non-finite values to a neighboring request. A separate repetition report had near-maximal acceptance and remains unexplained.

Special thanks to [Jayp142](https://github.com/Jayp142) for reporting the generation degeneration in [issue #11](https://github.com/wu1ff/B70-LLM-Controller/issues/11), providing detailed diagnostic evidence, and helping drive the correctness investigation that resulted in this release.

**Stateless GDN scheduling.** A fresh one-token prompt with zero computed state acquired seven speculative placeholders when another request was decoding. The phase guard correctly chose PIECEWISE, but the Gated DeltaNet (GDN) prefill committed convolution and recurrent state for all eight positions. Rejecting placeholders later corrected the logical frontier after state had already been written. The scheduler now skips waiting-request padding for stateless GDN/Mamba prefills. On the corrected runtime, six solo and six mixed cases used width one with zero placeholders. A one-token extension of a 4,608-token cached prefix retained legitimate width-eight FULL dispatch. The regression used the final runner with CPU-only dispatch tracing. Greedy token parity between solo and mixed batches remains unestablished when top logits tie. [Scheduler patch](patches/008-stateless-gdn-prefill-scheduling/stateless-gdn-prefill-scheduling.patch)

**oneDNN determinism.** Identical BF16 inputs to the merged hyperconnection down-and-inject projection, shaped `[M, 8192] × [272, 8192]ᵀ`, could differ by one BF16 rounding step at widths 768, 1,728, 1,900 and 1,920. Differences propagated through the target and changed logprobs. The tested operands and outputs remained finite. Each INT4 worker now enables `torch.backends.mkldnn.deterministic` before building or capturing primitives. The affected shapes reproduced deterministically after the change, with no measurable cost in the shape sweep. [oneDNN patch](patches/009-deterministic-onednn-primitives/deterministic-onednn-primitives.patch)

**DFlash2 convolution isolation.** At a draft request boundary, the XPU grouped convolution could read the preceding request's last row and then multiply the product by zero. IEEE arithmetic propagates NaN from `NaN × 0` and `Inf × 0`. The load now requires the tap to be inside the current request's block and supplies zero for the masked lane. A three-request fixture poisoned boundary rows with NaN and Inf, and the corrected neighbors matched the clean run bit for bit. A finite-input comparison found only a signed-zero difference. This correction covers the XPU kernel. [Convolution patch](patches/010-dflash2-convolution-request-isolation/dflash2-convolution-request-isolation.patch)

#### Four-rank oneCCL ARC graph replay

The earliest non-finite incident input originated in the four-rank oneCCL ARC all-reduce combining vocabulary-sharded disk-PLE embeddings for decoder layer 1. The collective reduces an int8 view of the FP8 PLE staging bytes. With ARC enabled, consecutive replays of a PIECEWISE graph segment returned stale, rank-dependent mixtures of bytes with message sizes in the open interval from 2 to 3.75 MiB. The first replay and the eager control were exact. The production-shaped reproducer observed these affected widths and byte windows.

| Prefill dispatch width (tokens) | PLE collective (MiB) | Corrupt rows, inclusive and zero-based |
| ---: | ---: | ---: |
| 1,152 | 2.25 | 192–959 |
| 1,280 | 2.50 | 320–959 |
| 1,536 | 3.00 | 576–959 |
| 1,600 | 3.125 | 640–959 |
| 1,728 | 3.375 | 768–959 |

Widths through 1,024 and widths 1,920 and 2,048 were exact in the same production-shaped reproducer. The bad window affected about 11–67% of rows per affected chunk. Many corrupt bytes still encoded finite FP8 values and silently altered the embeddings. Other bytes encoded NaN, which the projection expanded across the hidden row and the GDN recurrence carried into later state and output. At 1,728 tokens the real incident showed this path from row 953. The original collective path reproduced the failure at TP4. Tested TP2 controls were exact.

The correction makes only this XPU disk-PLE all-reduce an eager break in breakable PIECEWISE capture. The graph allocates the output buffer and the eager segment runs the same out-of-place reduction over the same bytes before copying into that buffer. The function executes inline under FULL capture. ARC, FP8 storage, summation and all other graph routes retain their settings. Replayed segments with the corrected reduction passed exact byte comparisons. [Disk-PLE patch](patches/011-disk-ple-collective-graph-isolation/disk-ple-collective-graph-isolation.patch)

**Production graph collective integrity.** The earlier corrected build's composition fixture covered all 45 replayable graph shapes per topology. This included 21 target PIECEWISE widths, 12 target FULL decode shapes, four FULL draft shapes and eight STANDARD sampler shapes. At each topology the fixture produced 512 replays, 25,214 exact checks per rank and zero wrong results. Restoring the original in-graph PLE reduce reproduced the TP4 stale window. On the final runtime, inspection found the same collective operation, dtype, shape, group and sequence in the production capture plan after invalid-target detection was added. In-engine audits found zero cross-rank differences over 515 TP4 and 512 TP2 steps in the compared target and draft state and defined sampler results.

#### Invalid proposals and invalid target distributions

STANDARD now checks the rejected step's global draft log-sum-exp across vocabulary shards. When the normalization is NaN or infinite, the verifier resamples from the target distribution, the law for an absent proposal. Ordinary `−Inf` masks with a finite normalization still use the usual proposal residual. The guard reuses the existing reduction. In 40 injected trials for each of NaN and positive infinity, the guarded sampler matched the absent-proposal result. Finite, masked and absent-proposal controls preserved their outputs. [Proposal guard](patches/012-standard-invalid-proposal-protection/standard-invalid-proposal-protection.patch)

Target rows are checked before sampling or grammar masks. A row is invalid if it contains NaN or positive infinity, or has no finite entry. The check covers first-token and non-speculative sampling, row-sharded and graph verification, rejection and bonus tokens. Fixed-shape kernels feed a per-request flag through existing gather and async host-copy paths. The flagged step emits no tokens and publishes no new cache entries. Existing request cleanup retires affected state and returns HTTP 503 (`invalid_target_distribution`), or an error event if streaming has started. The error is retryable. A recently retired request's late output can still trigger containment, and invalid in-flight output is discarded.

APC containment follows hash ancestry across all seven KV groups, including QSA, GDN and disk-PLE checkpoints, and DFlash2 sliding-window blocks. The last validated token frontier sets the first suspect hash block. With no validated frontier since admission, the suspect range starts at block zero. A parent index connects every suspect key to its cached descendants, including branches published by finished requests. The scheduler unhashes every copy after the failing requests release their blocks. Live references and deferred-free fences still govern storage lifetime. A live consumer whose cache hit covered a suspect position fails with retryable `invalid_shared_state` if it has yet to validate that hit. Previously validated sharers and independent requests continue. Fault-injection tests on both topologies covered cache reuse, detached checkpoints, descendants, cancellation, ordinary masks and slot reuse. Removing descendant invalidation let a stale child become reachable after clean republication. [Containment patch](patches/013-invalid-target-and-prefix-cache-containment/invalid-target-and-prefix-cache-containment.patch)

**Parent-index pruning.** Pruning retains the ancestor path of every live, recent or still-cached chain, including ancestors previously evicted from all pools. The in-image CPU fixture used real block pools, seven groups across three pools and a reduced threshold. Across 600 containment cycles and 6,116 prunes, all 77,616 suspect cached blocks were unhashed. Zero descendants became reachable after clean republication and consumer identification had zero violations. Four mutation controls exposed missing ancestry, omitted pruning roots or incomplete descendant closure. Production qualification traffic did not reach the pruning threshold.

### Authentic incident replay

A fresh production TP4 instance replayed the original three-request sequence and the independent follow-up with the original sampling, tools and image inputs. All four completed coherently with valid tool calls. No tool calls were executed, and there were zero containment events.

The last coherent request (S55) reused 126,720 cached prompt tokens in both the historical session and the replays. The first degenerate request (S56) historically reused 110,592 cached tokens. Both reconstructed S56 replays ran cold at the same 129,436-token prompt depth. The earlier runtime reproduced the failure, and the corrected runtime completed coherently.

| Request | Prompt tokens | Cached prompt tokens | Completion tokens | Accepted / proposed |
| --- | ---: | ---: | ---: | ---: |
| Preceding continuation | 127,141 | 0 | 2,387 | 1,520 / 6,062 (25.1%) |
| Last coherent historical request | 128,956 | 126,720 | 188 | 122 / 455 (26.8%) |
| First degenerate historical request | 129,436 | 0 | 1,265 | 750 / 3,598 (20.8%) |
| Independent follow-up | 10,920 | 0 | 5,225 | 2,613 / 18,277 (14.3%) |

This was one authentic TP4 replay. A prior corrected TP2 check used an adapted sequence with one image omitted. The root-cause evidence comes from instrumented reproduction and the collective controls. The replay confirms coherent generation for the original workload on the qualified runtime.

### Corrected runtime serving contract

Both profiles retained BF16 caches, native QSA, read-only disk PLE, K7 STANDARD, batch-sharded sampling, ARC, and FULL and PIECEWISE graph capture. The Level Zero shim loaded in every GPU worker. The advertised input-plus-output limit remained 1,048,576, and the over-limit request returned HTTP 400 with the following request succeeding. Measured BF16 KV capacity was 1,130,581 tokens at TP2 and 1,459,837 at TP4. Focused checks covered tools, reasoning, structured output, vision limits, APC, mixed C1–C4 traffic and DFlash2 decode at depth. The corrected runtime reached 98,304 input tokens at TP2 in focused qualification and 129,436 at TP4 in the incident replay. The 196,608-token residency observation in §7 is historical 1.0.1 evidence.

### Historical practical session

A historical coding and visual-debugging session used the TP4 INT4 implementation before the corrective release. It exercised multi-turn work, tool results and application tests. The following client-observed aggregates describe that earlier session. Corrected-runtime qualification is reported above.

| Measurement | Value |
| --- | ---: |
| Inference requests and completed turns | 271 / 4 |
| Tool calls | 339 |
| Peak actual prompt tokens | 478,608 |
| Substantive corrective completion | 471,934 prompt tokens, 624 completion tokens |
| Generated tokens | 406,512 |
| Cumulative input tokens | 78,647,757 |
| Cached input tokens | 77,122,944 |
| Weighted prompt-cache reuse | 98.06% |
| Pooled client-observed decode | 208.7 tok/s |
| Median client-observed TTFT | 826 ms |
| Requests above 445,000 actual prompt tokens | 36 at about 180.1 pooled tok/s |
| Reported compactions and request failures | 0 / 0 |

The 478,608-token peak produced 159 output tokens over 0.813 s of observed decode in the short final response. Sustained deeper examples include 3,761 output tokens at 450,548 input (175.9 tok/s) and 1,552 output tokens at 466,461 input (166.4 tok/s). Two of the seven requests above 470,000 had at least 512 output tokens and pooled at 166.3 tok/s. Depth, prompt-cache fraction and the output workload changed together. 

Actual prompt size is the provider's request usage, including cached input. The cumulative values sum repeated prefixes across requests and represent traffic across the session. The cache reuse percentage divides total cache-read tokens by total prompt tokens. The session used a separate heuristic context projection for the client display. That estimate differs from actual request usage. Pooled decode divides all completion tokens by the sum of the client decode durations, from the first qualifying reasoning/text/tool delta to assistant-message settlement. TTFT measures step start to that first delta. These clocks include client and transport work and differ from the benchmark client and server clocks. Server timing, KV pressure and speculative acceptance for this session remain unmeasured in the available records. Completion usage combines reasoning, visible text and tool-related output in one count. The session exercised roughly 46% of the configured window at its peak.

## 12. Qualification limits and remaining performance work

- Invalid-target containment detects non-finite distributions. Finite corruption and coherent-looking but wrong generations remain outside that check. The vendor-internal cause of the ARC replay error remains unknown, and the eager break covers the demonstrated production collective. The separate high-acceptance repetition report remains unresolved.
- Non-finite state originating at an unsampled row in the final attention layer can remain below a validated frontier when sparse attention skips it. A later reader can fail and may repeat that failure if the affected row stays cached.
- When the origin cannot be excluded, APC invalidates the whole affected subtree. One already-submitted async step may still run, and the entire flagged step is dropped. Late retired output can cause an idempotent second invalidation and duplicate warning. Parent-index pruning is a linear sweep at the configured threshold and was verified in the reduced-threshold fixture.
- The authentic replay was a single TP4 sample. The native context limit was checked at admission. A full 1,048,576-token prefill, concurrent near-limit workloads and a long soak were outside the corrected image's qualification.
- The stock benchmark ran once per topology with no timed telemetry. The TP2 benchmark used PCI-ordered affinity `0,2`; performance of the default `0,1` pair was outside that benchmark. The two TP4 C2 TTFT outliers remain unexplained.

The selected implementation benefited from reducing real work within the measured geometry. INT4 first released about 13.1 GiB of device memory across the target, then the native routing and prefill kernels turned that capacity gain into a decode gain. Vocabulary sharding preserved complete per-row distributions and reduced replicated processing. Shape-specific attention replaced full selector work only where the same causal result and required history writes were available. Disk PLE preserved the checkpoint table bytes and reduced pinned residency, with startup and first-use behavior that depends on filesystem and runtime state.

The historical TP4 C1 isolated replay measurements were 8.26 ms target, 1.28 ms draft and 0.60 ms sampler, with a roughly 10.74 ms serving cycle in the bounded screen. A separate eager attribution on the preceding INT4 target estimated about 5.4 ms in weight streaming, about 1.0 ms in 81 target all-reduces and about 2 ms in small kernels. The eager profile and isolated replay measurements have different clock boundaries. The selector measured about 45–55 µs per QSA layer at long context. Recurrent writes, collectives, remaining glue and the dependent PLE publish provide more specific headroom than a peak matrix-rate estimate.

| Remaining question | Measured basis and limit |
| --- | --- |
| Lower collective and vocabulary cost | A custom peer reduction was estimated to offer 0.4–0.6 ms at TP4 C1 and has no integrated result. It requires a new graph-safe address, ordering and lifetime contract. The tested lossless vocabulary compression added a resident layout and slowed the seven-row head. |
| Reduce GDN state traffic | Avoiding speculative intermediate writes was estimated at about 0.2 ms TP4 and 0.35 ms TP2 per cycle. That estimate assumes a new policy can replay accepted tokens while preserving APC checkpoints, preemption and mixed batch state. It remains untested. |
| Long-context selector and host publish | A replacement for the exact top-512 selector has an estimated opportunity near 0.3 ms at 32K or above. Earlier persistent scoring lost at the largest tested synthetic depth. An earlier ID transfer and vectorized event-driven PLE gather was estimated at about 0.1 ms per cycle, with its complete ordering still unverified. |
| HC and router | The native HC projection approached the measured read floor. Fusing downstream combine/normalization was estimated at 0.10–0.15 ms, and a different small-row router/shared projection at 0.08–0.10 ms. The tried Triton projection cost 20–50 µs against about 8 µs for oneDNN and one tile faulted. |


[foundation]: https://github.com/vllm-project/vllm/pull/71659
[foundation-merge]: https://github.com/vllm-project/vllm/commit/937ab3837e9b19af5e79681c800e3c2edd3920e5
[xpu-pr]: https://github.com/vllm-project/vllm/pull/71939
[xpu-commit]: https://github.com/vllm-project/vllm/commit/b4116a4828cdda5a7a549f9cc0156f59b88f0246
[xpu-early]: https://github.com/vllm-project/vllm/pull/71866
[dflash2]: https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash2/
[betterbench]: https://github.com/GGZ14/BetterBench/releases/tag/v0.6.1
