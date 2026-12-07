# Qwen4-35B-A3B: a practical vLLM DFlash2 tuning guide

Qwen4-35B-A3B 1.0.1 serves a group-32 INT4 target and the trained BF16 DFlash2 drafter on two or four Intel Arc Pro B70 GPUs. The release uses BF16 caches, native Qwen4 sparse attention and STANDARD verification. Its development path started with the official FP8 checkpoint. The INT4 checkpoint first earned its place through memory capacity. Faster native routed execution, sparse attention and distributed vocabulary work later made it the stronger serving implementation. Version 1.0.1 also contains the host-memory cost of Level Zero peer residency. [Residency implementation](#level-zero-peer-residency)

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

The image preloads the shared object for both launch paths. Its constructor sets `ZE_ENABLE_TRACING_LAYER=1`, initializes Level Zero and enables the official loader tracer with the residency prologue and allocation/free epilogues. Tracer setup failure stops the process. Qualification checked the shim, Level Zero loader and oneCCL mappings on all GPU workers and correlated PIDs with the active tracer and callback summaries. A two-GPU probe exercised owner handling, a preserved pool peer call, a redirected 5 MiB peer call, an untracked host pointer and successful frees. Across the standalone GPU workers at readiness, `peer_suppressed` counted 343 redirects on TP2 and 882 on TP4. Controller launches recorded 343 and 897, respectively. These counters count calls. [Build integration](BUILD.md#reproduce-the-101-runtime)

| Standalone observation | 1.0.0 → 1.0.1 `GPUActive` (GiB) | Driver-accounted reduction | 1.0.0 → 1.0.1 host used (GiB) |
| --- | ---: | ---: | ---: |
| TP2 ready | 55.29 → 5.88 | 49.41 GiB (89.4%) | 83.92 → 33.83 |
| TP2 after 98,304 cold input tokens | 55.55 → 5.90 | 49.65 GiB (89.4%) | 84.22 → 34.30 |
| TP4 ready | 99.70 → 11.04 | 88.65 GiB (88.9%) | 137.30 → 47.95 |
| TP4 after 98,304 cold input tokens | 100.71 → 12.07 | 88.64 GiB (88.0%) | 138.72 → 49.49 |

Host used is `MemTotal − MemAvailable` on the 256 GiB test system. Filesystem pages remained reclaimable, including about 19.07 GiB of page-rounded PLE mappings. Physical VRAM on the serving cards at readiness stayed within 2.02 MiB per card of the 1.0.0 observations.

Both topologies completed cold 32,768- and 98,304-token prompts with zero cached input tokens in the matched standalone runs. Both Controller profiles completed the cold 32,768-token check. Corrected standalone TP4 also retrieved a code near token 120,000 from a cold 196,608-token prompt. `GPUActive` peaked at 12.08 GiB, about 16 MiB above the 98,304-token sample, and physical VRAM stayed flat between those samples. The 1.0.1 KV pools remained **1,130,581 tokens on TP2** and **1,459,277 on TP4**, with four slots sharing the pool and the **1,048,576-token** input-plus-output request limit. [Corrective release parity screen](#101-residency-and-performance-qualification)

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

The 1.0.0 base applies patches 001–004 to the pinned vLLM source and 005–006 to the pinned vLLM XPU kernel tree. Native GDN, HC and W4A16 libraries are built against the pinned SYCL-TLA headers and oneAPI ABI. The vendored XPU runtime wheel supplies the remaining inherited operators. The selected base passed verification of all nine library outputs and ten XPU operator registrations. The native source includes the final grouped/prefill template rename and removes unused register-ring, fused decode/scale, scale-prefetch and spread-tile experiments from the shipped headers. The recorded cleanup rebuild matched the nine native binaries byte for byte. The 1.0.1 recipe applies patch 007 in a separate shim stage against the immutable base. It copies the resulting shared object into one additional layer and sets the default `LD_PRELOAD`. [Build recipe](build/Dockerfile.residency) · [Residency build manifest](manifests/residency-shim.json)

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

The source distribution carries the checksummed patches, pinned manifests, recipes, profiles and licenses. Rebuilding the 1.0.0 base adds separately obtained source archives and the Transformers wheel. The 1.0.1 recipe consumes the immutable base and builds the shim against its Level Zero loader. Checkpoints and the runtime compiler cache are consumed at serving time. [Build instructions](BUILD.md) · [Patch inventory](patches/README.md) · [Native target list](manifests/native-targets.tsv) · [Source checksums](SHA256SUMS)

## 11. Final performance and qualification

The published TP2 benchmark measurements used the physical GPUs at `0000:03:00.0` and `0000:83:00.0` on the benchmark host, corresponding to PCI-ordered Level Zero affinity `0,2`. The Controller pack defaults to `0,1`.

### BetterBench 0.6.1 on the accepted pre-packaging build

One run per topology used BetterBench `v0.6.1` at `f72bb9011a830fd98e82ab89d01e549efa76e9c5` and corpus 1.0 (29 prompts, eight categories, hash `e332dceff176d033`). Decode and concurrency sent temperature 1.0, top-p 0.95 and top-k 20, with no client seed. Prefill explicitly sent temperature 0.0 with a 16-token output cap. Each topology completed 160 single-stream requests, 192 concurrency requests and 40 prefill requests, plus 34 warmups. All 392 measured requests succeeded. The timed benchmark build used the accepted implementation before the clean packaging rebuild. [BetterBench 0.6.1][betterbench]

| Weighted metric | TP2 | TP4 |
| --- | ---: | ---: |
| Single-stream decode, tok/s | **244.2** | **311.8** |
| TTFT p50, ms | **51.4** | **39.8** |
| Stream-update gap p50 / p99, ms | 14.11 / 14.90 | 10.76 / 11.15 |
| CLI duration | 11m 53s | 9m 38s |
| Single-stream requests reaching output cap | 127/160 | 127/160 |

| Category | Weight | TP2 decode p50 tok/s | TP4 decode p50 tok/s | TP2 TTFT p50 / p99 ms | TP4 TTFT p50 / p99 ms | TP2 update gap p50 / p99 ms | TP4 update gap p50 / p99 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chat | 0.00 | 181.6 | 233.2 | 54.5 / 58.8 | 41.9 / 45.3 | 14.05 / 14.85 | 10.74 / 11.13 |
| Code | 0.30 | 263.4 | 350.4 | 49.4 / 53.7 | 40.0 / 40.6 | 14.14 / 14.82 | 10.78 / 11.15 |
| File edit | 0.10 | 246.0 | 341.4 | 55.7 / 61.2 | 40.8 / 48.6 | 14.18 / 15.12 | 10.80 / 11.25 |
| JSON | 0.15 | 338.1 | 419.1 | 51.4 / 53.7 | 40.0 / 41.7 | 14.01 / 14.77 | 10.74 / 11.11 |
| Math | 0.00 | 348.0 | 459.0 | 47.8 / 55.0 | 37.6 / 42.2 | 14.11 / 14.96 | 10.77 / 11.22 |
| Prose | 0.15 | 163.5 | 208.0 | 51.0 / 54.5 | 36.9 / 40.6 | 14.00 / 14.88 | 10.69 / 11.06 |
| Reasoning | 0.20 | 196.0 | 235.4 | 50.8 / 54.1 | 39.9 / 42.5 | 14.16 / 14.92 | 10.78 / 11.11 |
| Summarization | 0.10 | 261.5 | 313.6 | 55.0 / 61.3 | 42.0 / 48.0 | 14.13 / 15.12 | 10.79 / 11.33 |

| Concurrency (48 requests per level) | TP2 / TP4 aggregate tok/s | TP2 / TP4 median request decode tok/s | TP2 TTFT p50 / p99 ms | TP4 TTFT p50 / p99 ms |
| --- | ---: | ---: | ---: | ---: |
| C1 | 221.9 / 283.6 | 258.2 / 337.0 | 51.9 / 61.0 | 39.7 / 47.6 |
| C2 | 325.1 / 442.0 | 203.0 / 284.9 | 75.8 / 198.1 | 55.4 / 1,498.2 |
| C3 | 433.7 / 616.5 | 177.9 / 257.9 | 84.5 / 127.0 | 60.5 / 99.8 |
| C4 | 487.0 / 721.7 | 150.3 / 226.9 | 90.3 / 138.7 | 64.5 / 104.5 |

Two TP4 C2 requests took 1.38 s and 1.60 s to first token. The cause remains undetermined. TTFT tails based on 20 category samples or 48 concurrency samples are undersampled under the BetterBench p99 rule.

| Nominal prefill fixture | Actual median prompt tokens TP2 / TP4 | Median prefill tok/s TP2 / TP4 | Median TTFT ms TP2 / TP4 |
| ---: | ---: | ---: | ---: |
| 2,000 | 1,517.0 / 1,520.5 | 7,100.7 / 8,626.9 | 211.8 / 174.6 |
| 8,000 | 5,926.5 / 5,931.5 | 7,152.6 / 7,328.9 | 831.6 / 807.9 |
| 16,000 | 11,845.5 / 11,801.5 | 7,191.9 / 7,155.9 | 1,647.9 / 1,649.9 |
| 32,000 | 23,511.5 / 23,598.0 | 7,088.2 / 7,013.5 | 3,315.6 / 3,365.8 |
| 64,000 | 46,989.5 / 47,093.0 | 6,951.3 / 6,856.3 | 6,764.3 / 6,872.1 |

Speculation counts are idle-to-idle serving counter deltas spanning all 426 requests per topology, including warmups and the fixed-temperature prefill phase.

| Profile | Drafts | Proposed | Verified | Accepted | Accepted / proposed | Accepted / draft | Mean acceptance length |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP2 | 48,872 | 342,104 | 342,104 | 104,667 | 30.60% | 2.142 | 3.142 |
| TP4 | 49,400 | 345,800 | 345,800 | 104,744 | 30.29% | 2.120 | 3.120 |

| Accepted / verified at proposal position | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP2 | 69.5% | 46.8% | 32.3% | 23.4% | 17.7% | 13.7% | 10.9% |
| TP4 | 69.0% | 46.2% | 31.8% | 23.2% | 17.5% | 13.6% | 10.7% |

### Interpret the denominators

| Metric | Measurement boundary |
| --- | --- |
| Single-request decode | BetterBench divides `(completion_tokens − 1)` by the time from first to last content-bearing update. Completion includes reasoning. |
| Weighted decode, TTFT and update gaps | Arithmetic weighted averages of category statistics. Decode and TTFT use category medians. Gap percentiles are computed on the category's update events before weighting the corresponding percentiles. |
| Concurrency aggregate | Sum of successful completion tokens over the entire level's wall time including TTFT and drain. Median request decode is a separate statistic. |
| Prefill | Median of each actual prompt count divided by its TTFT. The ratio is computed before aggregation. A nominal 64K fixture sends about 47K tokens. |
| Stream gaps | Time between content-bearing updates, which can contain several tokens. The percentile describes the update-event population. |
| Speculative acceptance | Accepted/proposed divides draft tokens by draft tokens. Mean acceptance length adds one verifier token to accepted/draft. Position-specific rates use verified tokens at that position as the denominator. |

The earlier temperature-0.7 TP4 stock run on the preceding execution profile reported 307.7 tok/s weighted decode, about 41 ms weighted TTFT and 718.9 aggregate tok/s at C4. Its image and temperature differed, so the comparison cannot isolate either effect. The final stock run also hit the configured output cap in 127/160 single-stream requests on each topology. Decode speed includes those completions. Useful-answer latency requires observing content that answers the task.

### Clean 1.0.0 image qualification and short-screen parity

These historical checks used the clean 1.0.0 image at `ghcr.io/wu1ff/qwen4-35b-a3b-b70@sha256:d48648daa46a6564b163e4b1bcf5476a9eefe63b3c8c4cbede12e992e199c8db`. The startup checks confirmed native group-32 weights and execution eligibility across all 40 routed layers, loaded all nine libraries on all workers, selected native QSA/indexing and mapped read-only PLE. FULL and all 21 PIECEWISE sizes captured. Greedy and sampled reasoning with EOS, executable interval merging, linked tools, structured output, streaming, cancellation and slot reuse passed both topologies. The one-image case passed both, with a successful ordered two-image case on TP4.

| Clean image smoke | TP2 | TP4 |
| --- | ---: | ---: |
| BF16 cache pool tokens | 1,130,581 | 1,459,277 |
| Advertised context limit | 1,048,576 | 1,048,576 |
| DFlash2 rounds / proposals verified / accepted | 3,487 / 24,409 / 9,033 | 3,416 / 23,912 / 9,074 |
| APC reuse on each of two hit queries | 3,456 tokens | 4,032 tokens |
| APC isolated queries and retrieval correctness | Zero hits, six correct values | Zero hits, six correct values |

One correct APC value was wrapped in bold on each topology and failed the strict literal check. TP4's first warm hit spent 4.84 s while PLE kernels compiled. After that compilation, a replay on the same 4,032-token hit took 107 ms. This is first-use behavior and separate from the warmed screen below.

| Profile | C1 / C2 / C3 / C4 aggregate tok/s | C1 / C2 / C3 / C4 median update gap ms |
| --- | --- | --- |
| TP2 pre-packaging control | 242.1 / 381.0 / 451.9 / 516.4 | 14.05 / 17.28 / 19.61 / 22.10 |
| TP2 clean 1.0.0 | 229.9 / 376.3 / 442.6 / 507.0 | 14.03 / 17.19 / 19.70 / 22.00 |
| TP4 pre-packaging control | 316.8 / 488.8 / 627.9 / 766.5 | 10.75 / 12.32 / 13.87 / 15.23 |
| TP4 clean 1.0.0 | 326.1 / 484.9 / 588.5 / 662.7 | 10.75 / 12.27 / 13.90 / 15.24 |

The matched screens used 11 seeded chat, code and math prompts per level with a 192-token cap. The update gap is the median of request medians, and C1 cycle estimates stayed within 0.3%. TP4 C4 repeats returned 815.9 and 814.1 tok/s with gaps of 15.24 and 15.27 ms. The three waves delivered 2,112 tokens each with 3.374, 3.859 and 3.690 tokens per verification. TP4 C3 repeats reached 655.4 and 615.3 tok/s with 13.88 ms gaps. The short screen supports cadence parity within its measured bounds. The clean image’s measured scope was functional smoke and the short parity screen.

### 1.0.1 residency and performance qualification

The corrected `vllm-dflash2` image was compared directly with clean 1.0.0 using 11 matched, seeded chat, code and math fixtures per concurrency on each topology. This warmed screen and the cold residency checks in §7 are the 1.0.1 measurements. The BetterBench tables above retain the original pre-packaging measurements. [Corrective image identity](manifests/residency-shim.json)

| TP | Concurrency | Output cap | 1.0.0 → 1.0.1 aggregate tok/s | 1.0.0 → 1.0.1 median update gap (ms) |
| --- | ---: | ---: | ---: | ---: |
| TP2 | 1 | 192 | 251.73 → 249.64 | 14.01 → 14.02 |
| TP2 | 2 | 64 | 329.02 → 327.62 | 16.91 → 16.75 |
| TP2 | 3 | 192 | 474.27 → 446.93 | 19.58 → 19.67 |
| TP2 | 4 | 192 | 523.24 → 522.17 | 22.06 → 22.10 |
| TP4 | 1 | 192 | 313.15 → 307.41 | 10.77 → 10.74 |
| TP4 | 2 | 192 | 485.98 → 488.64 | 12.40 → 12.27 |
| TP4 | 3 | 192 | 623.96 → 648.30 | 13.97 → 13.94 |
| TP4 | 4 | 192 | 729.45 → 775.93 | 15.35 → 15.24 |

Median streamed update gaps stayed within 1.1%, supporting parity in warmed decode cadence. TP2 C3 aggregate throughput fell 5.8% in the 192-token window with 7.7% fewer tokens per verification and rose 4.2% in the separate 64-token window. The TP2 C2 pair uses the 64-token window because source-archive replay overlapped the 192-token run. Both topologies also passed functional checks for reasoning and EOS, code, tool continuation, structured output, vision limits, APC and DFlash2, with working ARC-enabled XCCL collectives checked under Controller 1.0.2.

### Practical session · NEON DRIFT — A Cyberpunk Flythrough

A DeepSeek Harness coding session used the TP4 INT4 service with `xhigh` reasoning. It exercised multi-turn application implementation and visual debugging using tool results, application tests and revised rendering checks. It is practical continuity evidence on the serving implementation before packaging. The table reports sanitized aggregates and timings.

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
| Recorded compactions and inference failures | 0 / 0 |

The 478,608-token peak produced 159 output tokens over 0.813 s of observed decode in the short final response. Sustained deeper examples include 3,761 output tokens at 450,548 input (175.9 tok/s) and 1,552 output tokens at 466,461 input (166.4 tok/s). Two of the seven requests above 470,000 had at least 512 output tokens and pooled at 166.3 tok/s. Depth, prompt-cache fraction and the output workload changed together. Some render checks used invalid readback state, so the recorded diagnostics cannot establish a unique cause for the visual defect.

Actual prompt size is the provider's request usage, including cached input. The cumulative values sum repeated prefixes across requests and represent traffic across the session. The cache reuse percentage divides total cache-read tokens by total prompt tokens. The session used a separate heuristic context projection for the client display. That estimate differs from actual request usage. Pooled decode divides all completion tokens by the sum of the client decode durations, from the first qualifying reasoning/text/tool delta to assistant-message settlement. TTFT measures step start to that first delta. These clocks include client and transport work and differ from the benchmark client and server clocks. Server timing, KV pressure and speculative acceptance for this session remain unmeasured in the available records. Completion usage combines reasoning, visible text and tool-related output in one count. The session exercised roughly 46% of the configured window at its peak.

## 12. Lessons, limits and worthwhile next work

The selected implementation benefited from reducing real work within the measured geometry. INT4 first released about 13.1 GiB of device memory across the target, then the native routing and prefill kernels turned that capacity gain into a decode gain. Vocabulary sharding preserved complete per-row distributions and reduced replicated processing. Shape-specific attention replaced full selector work only where the same causal result and required history writes were available. Disk PLE preserved the checkpoint table bytes and reduced pinned residency, with startup and first-use behavior that depends on filesystem and runtime state.

The reported TP4 C1 isolated replay measurements were 8.26 ms target, 1.28 ms draft and 0.60 ms sampler, with a roughly 10.74 ms serving cycle in the bounded screen. A separate eager attribution on the preceding INT4 target estimated about 5.4 ms in weight streaming, about 1.0 ms in 81 target all-reduces and about 2 ms in small kernels. The eager profile and isolated replay measurements have different clock boundaries. The selector measured about 45–55 µs per QSA layer at long context. Recurrent writes, collectives, remaining glue and the dependent PLE publish provide more specific headroom than a peak matrix-rate estimate.

| Remaining question | Measured basis and limit |
| --- | --- |
| Lower collective and vocabulary cost | A custom peer reduction was estimated to offer 0.4–0.6 ms at TP4 C1 and has no integrated result. It requires a new graph-safe address, ordering and lifetime contract. The tested lossless vocabulary compression added a resident layout and slowed the seven-row head. |
| Reduce GDN state traffic | Avoiding speculative intermediate writes was estimated at about 0.2 ms TP4 and 0.35 ms TP2 per cycle. That estimate assumes a new policy can replay accepted tokens while preserving APC checkpoints, preemption and mixed batch state. It remains untested. |
| Long-context selector and host publish | A replacement for the exact top-512 selector has an estimated opportunity near 0.3 ms at 32K or above. Earlier persistent scoring lost at the largest tested synthetic depth. An earlier ID transfer and vectorized event-driven PLE gather was estimated at about 0.1 ms per cycle, with its complete ordering still unverified. |
| HC and router | The native HC projection approached the measured read floor. Fusing downstream combine/normalization was estimated at 0.10–0.15 ms, and a different small-row router/shared projection at 0.08–0.10 ms. The tried Triton projection cost 20–50 µs against about 8 µs for oneDNN and one tile faulted. |
| Qualification bounds | Source reconstruction and the clean smoke are recorded. The clean image's native-length behavior and long soak, multiple simultaneous near-native requests, full native multimodal input and broader alternate topology behavior remain unmeasured. The historical 42/45 authored check result includes long-answer caps and a structured value failure. It is distinct from the final selected implementation's focused qualification. |

[foundation]: https://github.com/vllm-project/vllm/pull/71659
[foundation-merge]: https://github.com/vllm-project/vllm/commit/937ab3837e9b19af5e79681c800e3c2edd3920e5
[xpu-pr]: https://github.com/vllm-project/vllm/pull/71939
[xpu-commit]: https://github.com/vllm-project/vllm/commit/b4116a4828cdda5a7a549f9cc0156f59b88f0246
[xpu-early]: https://github.com/vllm-project/vllm/pull/71866
[dflash2]: https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash2/
[betterbench]: https://github.com/GGZ14/BetterBench/releases/tag/v0.6.1
