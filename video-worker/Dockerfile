FROM debian:bookworm-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    cmake \
    git \
    && rm -rf /var/lib/apt/lists/*

ARG SD_CPP_REF=master
ARG GGML_NATIVE=OFF
ARG GGML_AVX2=ON
ARG GGML_FMA=ON

WORKDIR /src
RUN for i in 1 2 3 4 5; do \
      git clone --depth 1 --branch "${SD_CPP_REF}" https://github.com/leejet/stable-diffusion.cpp.git . && break || \
      (rm -rf ./* ./.git && sleep 3); \
    done \
    && test -f CMakeLists.txt

RUN for i in 1 2 3 4 5; do \
      git submodule update --init --depth 1 ggml thirdparty/libwebm thirdparty/libwebp && break || sleep 3; \
    done

RUN mkdir -p build && cd build \
    && cmake .. \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE="${GGML_NATIVE}" \
        -DGGML_AVX2="${GGML_AVX2}" \
        -DGGML_FMA="${GGML_FMA}" \
    && cmake --build . --config Release --target sd-cli -j"$(nproc)" \
    && if [ -f bin/sd-cli ]; then cp bin/sd-cli /usr/local/bin/sd-cli; else cp sd-cli /usr/local/bin/sd-cli; fi

FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /usr/local/bin/sd-cli /usr/local/bin/sd-cli

WORKDIR /app
RUN pip install --no-cache-dir fastapi uvicorn pydantic

COPY server.py ./

EXPOSE 8080

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8080"]
