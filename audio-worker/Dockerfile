FROM debian:bookworm-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    git \
    libcurl4-openssl-dev \
    && rm -rf /var/lib/apt/lists/*

ARG LLAMA_CPP_REF=master
ARG GGML_NATIVE=OFF
ARG GGML_AVX2=ON
ARG GGML_FMA=ON

WORKDIR /src
RUN for i in 1 2 3 4 5; do \
      git clone --depth 1 --branch "${LLAMA_CPP_REF}" https://github.com/ggml-org/llama.cpp.git . && break || \
      (rm -rf ./* ./.git && sleep 3); \
    done \
    && test -f CMakeLists.txt

RUN cmake -B build \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=OFF \
        -DGGML_NATIVE="${GGML_NATIVE}" \
        -DGGML_AVX2="${GGML_AVX2}" \
        -DGGML_FMA="${GGML_FMA}" \
    && cmake --build build --config Release --target llama-server -j"$(nproc)" \
    && cp build/bin/llama-server /usr/local/bin/llama-server

FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libcurl4 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/bin/llama-server /usr/local/bin/llama-server

EXPOSE 8080

ENTRYPOINT ["/usr/local/bin/llama-server"]
