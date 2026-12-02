# syntax=docker/dockerfile:1.7

ARG CUDA_DEVEL_IMAGE=nvidia/cuda:13.2.1-devel-ubuntu24.04@sha256:44a9504c6dfb50b1241464241b02a93871928f373de6f5a644cf5fe9f080aa63
ARG CUDA_RUNTIME_IMAGE=nvidia/cuda:13.2.1-runtime-ubuntu24.04@sha256:4c17c2e7474ca1d470428b25e87e95756f51e7da3b663859894a03bc5a7ebdae
ARG LLAMA_CPP_COMMIT=64a155d242cb427766055ea9caea6f34df1ca94b
ARG LLMBENCH_CUDA_ARCHITECTURES=89;120

FROM ${CUDA_DEVEL_IMAGE} AS llama-build
ARG LLAMA_CPP_COMMIT
ARG LLMBENCH_CUDA_ARCHITECTURES
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential ca-certificates cmake git ninja-build pkg-config \
    && rm -rf /var/lib/apt/lists/*
RUN git init /src/llama.cpp \
    && cd /src/llama.cpp \
    && git remote add origin https://github.com/ggml-org/llama.cpp.git \
    && git fetch --depth 1 origin "${LLAMA_CPP_COMMIT}" \
    && git checkout --detach FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${LLAMA_CPP_COMMIT}"
# The benchmark uses the server API, so skip embedded UI assets and their
# unpinned Hugging Face fallback, which may not match this llama.cpp commit.
RUN cmake -S /src/llama.cpp -B /src/llama.cpp/build -G Ninja \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON \
      -DCMAKE_CUDA_ARCHITECTURES="${LLMBENCH_CUDA_ARCHITECTURES}" \
      -DLLAMA_CURL=OFF \
      -DLLAMA_BUILD_UI=OFF \
      -DLLAMA_USE_PREBUILT_UI=OFF \
      -DBUILD_SHARED_LIBS=OFF \
    && cmake --build /src/llama.cpp/build --target llama-bench llama-server -j"$(nproc)" \
    && test -x /src/llama.cpp/build/bin/llama-bench \
    && test -x /src/llama.cpp/build/bin/llama-server \
    && ldd /src/llama.cpp/build/bin/llama-bench | grep -q 'libcuda.so.1'

FROM ${CUDA_RUNTIME_IMAGE} AS runtime
ARG CUDA_DEVEL_IMAGE
ARG CUDA_RUNTIME_IMAGE
ARG LLAMA_CPP_COMMIT
ARG LLMBENCH_CUDA_ARCHITECTURES
ARG SECURITY_REFRESH=manual
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:/opt/llama.cpp:${PATH} \
    HF_HOME=/workspace/.cache/huggingface \
    LLMBENCH_EXECUTION_ENV=docker \
    LLMBENCH_CONTAINER_RUNTIME=docker \
    LLMBENCH_CUDA_DEVEL_IMAGE=${CUDA_DEVEL_IMAGE} \
    LLMBENCH_CUDA_RUNTIME_IMAGE=${CUDA_RUNTIME_IMAGE} \
    LLMBENCH_LLAMA_CPP_COMMIT=${LLAMA_CPP_COMMIT} \
    LLMBENCH_CUDA_ARCHITECTURES=${LLMBENCH_CUDA_ARCHITECTURES} \
    LLMBENCH_LLAMA_DIR=/opt/llama.cpp
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
      ca-certificates libgomp1 python3 python3-venv \
    && python3 -m venv /opt/venv \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/llmbench
COPY pyproject.toml README.md LICENSE VERSION ./
COPY llmbench ./llmbench
# pip wird nach der Installation wieder entfernt: Zur Laufzeit braucht ihn
# niemand, und pip bringt eigene, veraltete Kopien von msgpack/setuptools mit
# (pip/_vendor), die der Sicherheitsscan als HIGH meldet.
RUN /opt/venv/bin/pip install --no-cache-dir --upgrade pip setuptools wheel \
    && /opt/venv/bin/pip install --no-cache-dir . \
    && /opt/venv/bin/python -m pip uninstall -y pip wheel

RUN mkdir -p /opt/llama.cpp /workspace/models /workspace/results /workspace/.cache/huggingface
COPY --from=llama-build /src/llama.cpp/build/bin/llama-bench /opt/llama.cpp/llama-bench
COPY --from=llama-build /src/llama.cpp/build/bin/llama-server /opt/llama.cpp/llama-server
COPY docker/entrypoint.sh /usr/local/bin/llmbench-entrypoint
RUN chmod 0755 /opt/llama.cpp/llama-bench /opt/llama.cpp/llama-server /usr/local/bin/llmbench-entrypoint

# Sicherheitsupdates absichtlich als letzter veraenderlicher Runtime-Layer:
# SECURITY_REFRESH wechselt in CI taeglich. So wird apt wirklich neu ausgefuehrt,
# ohne den teuren llama.cpp-Build oder die Python-Installation zu entwerten.
RUN echo "Ubuntu security refresh: ${SECURITY_REFRESH}" \
    && apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*

LABEL org.opencontainers.image.title="llm-server-benchmark" \
      org.opencontainers.image.description="Reproducible CUDA llama.cpp benchmark runtime" \
      io.llmbench.llama-cpp-commit="${LLAMA_CPP_COMMIT}" \
      io.llmbench.cuda-architectures="${LLMBENCH_CUDA_ARCHITECTURES}" \
      io.llmbench.cuda-devel-image="${CUDA_DEVEL_IMAGE}" \
      io.llmbench.cuda-runtime-image="${CUDA_RUNTIME_IMAGE}"

WORKDIR /workspace
# Das offizielle NVIDIA-Entrypoint-Skript bleibt davor geschaltet, damit dessen
# Runtime-Hooks nicht durch den llmbench-Entrypoint verloren gehen.
ENTRYPOINT ["/opt/nvidia/nvidia_entrypoint.sh", "/usr/local/bin/llmbench-entrypoint"]
CMD ["python", "-m", "llmbench", "--help"]
