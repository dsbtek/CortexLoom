#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="$(dirname "$SCRIPT_DIR")/models"
VIDEO_MODELS_DIR="$MODELS_DIR/video"
mkdir -p "$MODELS_DIR"

WITH_VIDEO=false
VIDEO_ONLY=false

for arg in "$@"; do
  case "$arg" in
    --with-video)
      WITH_VIDEO=true
      ;;
    --video-only)
      WITH_VIDEO=true
      VIDEO_ONLY=true
      ;;
    -h|--help)
      echo "Usage: $0 [--with-video | --video-only]"
      echo "  (default)     Download core LLM & embedding GGUF models into ./models/"
      echo "  --with-video  Also download Wan 2.1 1.3B video models into ./models/video/"
      echo "  --video-only  Download only Wan 2.1 1.3B video models into ./models/video/"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

download_if_missing() {
  local base_dir="$1"
  local filename="$2"
  local url="$3"
  local target="$base_dir/$filename"

  mkdir -p "$(dirname "$target")"
  if [[ -f "$target" ]]; then
    echo "[skip] $filename already exists"
    return 0
  fi

  echo "[download] $filename"
  curl -fL --progress-bar -o "${target}.part" "$url"
  mv "${target}.part" "$target"
  echo "[done] $filename"
}

if [[ "$VIDEO_ONLY" == false ]]; then
  download_if_missing \
    "$MODELS_DIR" \
    "Llama-3.2-1B-Instruct-Q4_K_M.gguf" \
    "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf"

  download_if_missing \
    "$MODELS_DIR" \
    "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf" \
    "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"

  download_if_missing \
    "$MODELS_DIR" \
    "all-MiniLM-L6-v2-ggml-model-f16.gguf" \
    "https://huggingface.co/second-state/All-MiniLM-L6-v2-Embedding-GGUF/resolve/main/all-MiniLM-L6-v2-ggml-model-f16.gguf"
fi

if [[ "$WITH_VIDEO" == true ]]; then
  mkdir -p "$VIDEO_MODELS_DIR"
  download_if_missing \
    "$VIDEO_MODELS_DIR" \
    "Wan2.1-T2V-1.3B-calibrated-Q4_K_S.gguf" \
    "https://huggingface.co/off-grid-ai/Wan2.1-T2V-1.3B-GGUF/resolve/main/Wan2.1-T2V-1.3B-calibrated-Q4_K_S.gguf"

  download_if_missing \
    "$VIDEO_MODELS_DIR" \
    "umt5-xxl-encoder-Q4_K_M.gguf" \
    "https://huggingface.co/off-grid-ai/Video-Companions-GGUF/resolve/main/umt5-xxl-encoder-Q4_K_M.gguf"

  download_if_missing \
    "$VIDEO_MODELS_DIR" \
    "wan_2.1_vae.safetensors" \
    "https://huggingface.co/off-grid-ai/Video-Companions-GGUF/resolve/main/wan_2.1_vae.safetensors"
fi

