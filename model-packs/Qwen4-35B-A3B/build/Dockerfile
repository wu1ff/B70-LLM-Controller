FROM intel/deep-learning-essentials@sha256:f5a3127b3bc4e856defe185dffa827aee4bc359b8705e766ce3d0f578a969477 AS oneapi
FROM scratch AS toolchain
COPY --from=oneapi /opt/intel/oneapi/compiler /toolchain/compiler
COPY --from=oneapi /opt/intel/oneapi/tbb /toolchain/tbb
COPY --from=oneapi /opt/intel/oneapi/umf /toolchain/umf

FROM vllm/vllm-openai-xpu@sha256:b3c962a496f75c8dc0aa1750ee6971273a8756dc9d2ca996ed51d531700f4347 AS sources
WORKDIR /build
COPY patches/ /build/patches/
COPY build/apply-patches.sh build/native-build.sh /build/
COPY manifests/build-inputs.sha256 manifests/native-targets.tsv /build/
COPY inputs/vllm.tar.gz inputs/vllm-xpu-kernels.tar.gz inputs/sycl-tla.tar.gz /build/inputs/
COPY inputs/transformers-5.25.1-py3-none-any.whl /build/inputs/
RUN --network=none --mount=type=bind,from=toolchain,source=/toolchain,target=/build/inputs/toolchain \
    sha256sum --check build-inputs.sha256 && \
    mkdir vllm xpu-kernels sycl-tla /overlay && \
    tar -xzf inputs/vllm.tar.gz --strip-components=1 -C vllm && \
    tar -xzf inputs/vllm-xpu-kernels.tar.gz --strip-components=1 -C xpu-kernels && \
    tar -xzf inputs/sycl-tla.tar.gz --strip-components=1 -C sycl-tla && \
    ./apply-patches.sh /build/vllm /build/xpu-kernels /build/patches

FROM sources AS native
RUN --network=none --mount=type=bind,from=toolchain,source=/toolchain,target=/build/inputs/toolchain \
    /build/inputs/toolchain/compiler/latest/bin/icpx --version && \
    ./native-build.sh /build/xpu-kernels /build/sycl-tla /build/inputs/toolchain /overlay /build/native-targets.tsv && \
    install -m 644 xpu-kernels/vllm_xpu_kernels/fused_moe_interface.py \
        xpu-kernels/vllm_xpu_kernels/qwen4_w4a16.py /overlay/vllm_xpu_kernels/ && \
    find /overlay -name '*.so' -type f -print0 | sort -z | xargs -0 sha256sum

FROM sources AS build
ENV SETUPTOOLS_SCM_PRETEND_VERSION=0.35.0rc1+gc605d54471939.xpu \
    VLLM_SKIP_VERSION_SUFFIX=1 \
    VLLM_TARGET_DEVICE=xpu
WORKDIR /build/vllm
RUN --network=none (python setup.py bdist_wheel --dist-dir=/wheels --py-limited-api=cp38 >/tmp/wheel-build.log 2>&1 || \
    { tail -100 /tmp/wheel-build.log; exit 1; }) && \
    sha256sum /wheels/*.whl

FROM vllm/vllm-openai-xpu@sha256:b3c962a496f75c8dc0aa1750ee6971273a8756dc9d2ca996ed51d531700f4347
LABEL org.opencontainers.image.title="Qwen4-35B-A3B B70 runtime" \
      org.opencontainers.image.version="1.0.0" \
      org.opencontainers.image.revision="c605d5447f77d9d28d904b2abf86889fa59e80e5" \
      io.qwen4.xpu.integration="b4116a4828cdda5a7a549f9cc0156f59b88f0246" \
      io.qwen4.checkpoint.revision="6f04793c74d66204a46488a1911ae6c595185705" \
      io.qwen4.ple="readonly-mmap"
WORKDIR /opt
RUN --network=none --mount=type=bind,from=build,source=/wheels,target=/wheels \
    --mount=type=bind,from=build,source=/build/inputs,target=/inputs \
    uv pip install --offline --no-cache --no-deps /wheels/*.whl /inputs/transformers-5.25.1-py3-none-any.whl && \
    rm -rf /vllm-workspace /root/.cache/uv
COPY --from=native /overlay/ /opt/venv/lib/python3.14/site-packages/
COPY licenses/ /usr/share/licenses/qwen4-xpu/
COPY manifests/model-target.json manifests/model-drafter.json manifests/source-lock.json /usr/share/qwen4-xpu/manifests/
COPY profiles/ /usr/share/qwen4-xpu/profiles/
ENV VLLM_USE_RUST_FRONTEND=0 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1
ENTRYPOINT ["/opt/venv/bin/vllm", "serve"]
