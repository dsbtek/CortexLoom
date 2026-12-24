# CPU Video Generation Guide (`stable-diffusion.cpp` + Wan 2.1 1.3B)

This guide covers running **Wan 2.1 1.3B Text-to-Video** on CPU using `stable-diffusion.cpp`, integrated directly into **CortexLoom** via the shared `./models/video/` directory, the `video-gen` sidecar service, and request-based routing (`model: "auto"` or `/v1/videos/generations`).

---

## 1. System Architecture & Environment Profile

- **OS**: Pop!_OS 24.04 LTS (`x86_64`)
- **CPU**: Intel Core i7-4810MQ (4 Cores / 8 Threads, AVX2 / FMA3)
- **Memory**: 15.52 GiB System RAM
- **Storage**: ~934 GiB SSD
- **Compute Backend**: Pure CPU (`ggml` with AVX2/FMA3 acceleration). Legacy AMD Radeon HD 8790M (GCN 1.0) is bypassed due to lack of modern ROCm/Vulkan compute support.

> [!IMPORTANT]
> Video diffusion models require **~5–8 GB** for weights and text encoders plus several gigabytes for intermediate latent frame buffers during VAE decoding. Because CortexLoom's `llama.cpp` containers already use ~2.2–2.5 GiB RAM, `video-gen` runs `sd-cli` **on demand per job** and frees its memory immediately after each render. Configure a **16 GB SSD swapfile** before running video jobs.

---

## 2. Integrated CortexLoom Setup (Recommended)

### 2.1 Download Video Models into `./models/video/`

Video models are stored alongside the existing CortexLoom GGUF models under `./models/` (mounted read-only as `/models` in Docker Compose):

```bash
chmod +x scripts/download-models.sh
./scripts/download-models.sh --with-video
# Or download only the video models (~4.7 GB total):
./scripts/download-models.sh --video-only
```

This downloads:
- `models/video/Wan2.1-T2V-1.3B-calibrated-Q4_K_S.gguf` (~816 MB) — Quantized diffusion model
- `models/video/umt5-xxl-encoder-Q4_K_M.gguf` (~3.66 GB) — Quantized UMT5-XXL text encoder
- `models/video/wan_2.1_vae.safetensors` (~254 MB) — Wan 2.1 3D causal video VAE

Verify all files are present:

```bash
ls -lh models/video/
```

### 2.2 Start CortexLoom with the `video` Profile

```bash
docker compose --profile video up -d --build
```

Check router and video worker health:

```bash
curl -s http://localhost:8080/health
curl -s http://localhost:8080/v1/models
```

### 2.3 Generate Videos via the Router

#### Option A: Direct Async Video API (`POST /v1/videos/generations`)

```bash
curl -s -X POST http://localhost:8080/v1/videos/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "wan2.1-t2v-1.3b",
    "prompt": "a cinematic drone shot of ocean waves crashing on rocky cliffs at sunset, high detail, 4k",
    "negative_prompt": "blurry, distorted, low quality, static, watermark",
    "width": 512,
    "height": 320,
    "frames": 17,
    "steps": 15,
    "cfg_scale": 6.0
  }'
```

Poll job status and download the `.mp4` once `status` is `"completed"`:

```bash
curl -s http://localhost:8080/v1/videos/<JOB_ID>
curl -L -o output.mp4 http://localhost:8080/v1/videos/<JOB_ID>/content
```

#### Option B: Request-Based Auto-Routing (`model: "auto"`)

When `"model": "auto"` is passed to `POST /v1/chat/completions`, the router inspects the prompt intent and automatically selects the right backend (`coder`, `sql-assistant`, `json-extractor`, `code-reviewer`, `summarizer`, `translator`, `general-assistant`, or `wan2.1-t2v-1.3b`):

```bash
curl -s -D - -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "auto",
    "messages": [
      {"role": "user", "content": "Generate a short video of ocean waves crashing on rocky cliffs at sunset"}
    ]
  }'
```

The response includes `X-Routed-Model: wan2.1-t2v-1.3b`, `X-Route-Reason: rule:video`, and a `video_job` object containing `job_id`, `status_url`, and `content_url`.

> [!TIP]
> Set `AUTO_ROUTE_CLASSIFIER=true` in `.env` if you want ambiguous prompts to fall back to `llama-3.2-1b` intent classification after the fast deterministic rules.

---

## 3. Host Prerequisites & 16 GB SSD Swapfile

### 3.1 Check Current Memory & Swap

```bash
free -h
```

### 3.2 Configure a 16 GB Swapfile

If total swap is less than `16Gi`, create and activate a dedicated swapfile:

```bash
# Allocate a 16 GB swapfile
sudo fallocate -l 16G /swapfile
sudo chmod 600 /swapfile

# Format and enable swap
sudo mkswap /swapfile
sudo swapon /swapfile

# Persist swap across reboots (only if not already present)
grep -q '^/swapfile ' /etc/fstab || echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# Reduce swappiness so Linux prioritizes physical RAM first
echo 'vm.swappiness=10' | sudo tee /etc/sysctl.d/99-swappiness.conf
sudo sysctl --system
```

> [!NOTE]
> On Btrfs or certain copy-on-write filesystems, `swapon /swapfile` may fail on `fallocate`-created files. Use `sudo dd if=/dev/zero of=/swapfile bs=1M count=16384 status=progress` as a fallback if needed.

---

## 4. Standalone `stable-diffusion.cpp` CLI Reference

If you prefer compiling and running `sd-cli` directly on the host (pointing at the same `./models/video/` directory):

### 4.1 Install Build Dependencies & Compile (Haswell AVX2/FMA3)

```bash
sudo apt update
sudo apt install -y build-essential cmake git curl ffmpeg

mkdir -p ~/ai-video && cd ~/ai-video
git clone --recursive https://github.com/leejet/stable-diffusion.cpp.git
cd stable-diffusion.cpp

mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build . --config Release -j4

./bin/sd-cli --help
```

> [!NOTE]
> Depending on the `stable-diffusion.cpp` commit, the binary is placed at either `./bin/sd-cli` or `./sd-cli` inside `build/`.

### 4.2 Baseline Smoke Test (`512x320`, 17 Frames)

Before rendering on a laptop, set Pop!_OS to High Performance (`system76-power profile performance`):

```bash
./bin/sd-cli -M vid_gen \
  --diffusion-model /path/to/ai-models/models/video/Wan2.1-T2V-1.3B-calibrated-Q4_K_S.gguf \
  --t5xxl /path/to/ai-models/models/video/umt5-xxl-encoder-Q4_K_M.gguf \
  --vae /path/to/ai-models/models/video/wan_2.1_vae.safetensors \
  -p "a cinematic drone shot of ocean waves crashing on rocky cliffs at sunset, high detail, 4k" \
  -n "blurry, distorted, low quality, static, watermark" \
  -W 512 -H 320 \
  --video-frames 17 \
  --fps 16 \
  --steps 15 \
  --cfg-scale 6.0 \
  --sampling-method euler \
  --threads 4 \
  --fa \
  --vae-tiling \
  -o ./test_output.mp4
```

### 4.3 Production Quality Run (`832x480`, 33 Frames)

```bash
./bin/sd-cli -M vid_gen \
  --diffusion-model /path/to/ai-models/models/video/Wan2.1-T2V-1.3B-calibrated-Q4_K_S.gguf \
  --t5xxl /path/to/ai-models/models/video/umt5-xxl-encoder-Q4_K_M.gguf \
  --vae /path/to/ai-models/models/video/wan_2.1_vae.safetensors \
  -p "a cozy wooden cabin in a snowy pine forest at night, warm light glowing from windows, gentle snowfall" \
  -n "blurry, jittery, deformed, low contrast, static" \
  -W 832 -H 480 \
  --video-frames 33 \
  --fps 16 \
  --steps 20 \
  --cfg-scale 6.0 \
  --sampling-method euler \
  --threads 4 \
  --fa \
  --vae-tiling \
  -o ./cabin_480p.mp4
```

### 4.4 Flag Reference

| Flag | Example Value | Technical Purpose |
| --- | --- | --- |
| `-M vid_gen` | — | Activates video diffusion pipeline mode. |
| `--diffusion-model` | `Wan2.1-T2V-1.3B-calibrated-Q4_K_S.gguf` | Path to the quantized Wan 2.1 diffusion weights. |
| `--t5xxl` | `umt5-xxl-encoder-Q4_K_M.gguf` | Path to the quantized UMT5-XXL text encoder. |
| `--vae` | `wan_2.1_vae.safetensors` | Path to the causal 3D video VAE. |
| `-W` / `-H` | `512` / `320` or `832` / `480` | Output width and height (must be multiples of 16). |
| `--video-frames` | `17` or `33` | Wan's temporal VAE expects frame counts following `4n + 1` (e.g., 17, 33, 49). |
| `--fps` | `16` | Output frame rate for the encoded MP4. |
| `--threads` | `4` | Pins execution to 4 physical cores, avoiding SMT/Hyper-Threading cache thrashing. |
| `--fa` | — | Enables Flash Attention (`--diffusion-fa` on some builds), lowering peak attention RAM usage. |
| `--vae-tiling` | — | Processes spatial tiles sequentially during pixel decoding, preventing end-of-run OOM spikes. |

---

## 5. Monitoring & Troubleshooting

- **Monitor RAM & Thermal Throttling**: Run `watch -n 2 "free -h && sensors"` in a second terminal (`sudo apt install -y lm-sensors` if needed) to verify physical RAM stays below 15 GiB and CPU package temperatures stay under 95°C during sustained AVX2 loads.
- **Out of Memory (`Killed` / exit code 137)**:
  - Close heavy browsers before rendering, or stop idle LLM containers temporarily (`docker compose stop llama-3.2-1b qwen2.5-1.5b`).
  - Lower `-W` and `-H` to smaller multiples of 16 (e.g., `512x320` or `640x368`) and keep `--video-frames 17`.
  - Verify `swapon --show` lists your 16 GB `/swapfile`.
- **Playback Compatibility**: If a media player struggles with the raw output encoding, re-encode to standard H.264:

```bash
ffmpeg -i input.mp4 -c:v libx264 -pix_fmt yuv420p output_h264.mp4
```
