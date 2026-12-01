Technical Setup Guide: CPU Video Generation with stable-diffusion.cpp


1. System Architecture & Environment Profile

• OS: Pop!_OS 24.04 LTS (x86_64)
• CPU: Intel Core i7-4810MQ (4 Cores / 8 Threads, AVX2 / FMA3 instruction sets)
• Memory: 15.52 GiB System RAM
• Storage: ~934 GiB SSD
• Compute Backend: Pure CPU (ggml with AVX2 acceleration). Legacy AMD Radeon HD 8790M (GCN 1.0) is bypassed due to lack of modern ROCm/Vulkan compute support.

2. Prerequisites & Swap Memory Configuration

Video diffusion models require roughly 5–8 GB for weights and encoders plus several gigabytes for intermediate latent frame buffers during VAE decoding. To prevent the Linux Out-Of-Memory (oom-killer) daemon from terminating the process, configure a 16 GB swapfile on your SSD before compiling or running inference.

2.1 Install Build Dependencies

Open a terminal and install the C/C++ compiler toolchain, CMake, Git, and ffmpeg (for inspecting/converting output video):
bash
sudo apt update
sudo apt install -y build-essential cmake git wget ffmpeg
Use code with caution.

2.2 Configure a 16 GB SSD Swapfile

Check your current memory and swap allocation:
bash
free -h
Use code with caution.
If total swap is less than 16Gi, create and activate a dedicated swapfile:
bash
# Allocate a 16 GB swapfile
sudo fallocate -l 16G /swapfile
sudo chmod 600 /swapfile

# Format and enable swap
sudo mkswap /swapfile
sudo swapon /swapfile

# Persist swap across reboots
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# Reduce swappiness so Linux prioritizes physical RAM first
echo 'vm.swappiness=10' | sudo tee -a /etc/sysctl.conf
sudo sysctl -p
Use code with caution.

3. Compiling stable-diffusion.cpp for Haswell (AVX2)

Compiling natively ensures binary compatibility with Pop!_OS 24.04's glibc version and enables -march=native optimizations for your i7-4810MQ's AVX2 and FMA3 registers.
bash
# Create a workspace directory
mkdir -p ~/ai-video && cd ~/ai-video

# Clone the repository with ggml submodules
git clone --recursive https://github.com
cd stable-diffusion.cpp

# Configure and build with native CPU instruction optimizations
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON
cmake --build . --config Release -j4
Use code with caution.
Verify the compiled binary exists and executes:
bash
./bin/sd-cli --help
Use code with caution.
(Note: Depending on the commit version, the binary is placed in either ./bin/sd-cli or ./sd-cli inside the build directory.)

4. Model & Companion File Acquisition

Create a dedicated models directory and download the quantized Wan 2.1 1.3B components (~4.7 GB total).
bash
mkdir -p ~/ai-video/models && cd ~/ai-video/models

# 1. Quantized Diffusion Model (~816 MB)
wget -c "https://huggingface.co"

# 2. Quantized UMT5-XXL Text Encoder (~3.66 GB)
wget -c "https://huggingface.co"

# 3. Wan 2.1 Video VAE (~254 MB)
wget -c "https://huggingface.co"
Use code with caution.

5. Inference Execution & Optimization Parameters

Before starting a render, set your Pop!_OS power profile to High Performance via the COSMIC top-bar system menu (or via terminal using system76-power profile performance).

5.1 Baseline Smoke Test (Fast Validation)

Run a low-resolution, 17-frame generation first to validate memory stability and benchmark per-step speed on your CPU:
bash
cd ~/ai-video/stable-diffusion.cpp/build

./bin/sd-cli -M vid_gen \
  --diffusion-model ~/ai-video/models/Wan2.1-T2V-1.3B-calibrated-Q4_K_S.gguf \
  --t5xxl ~/ai-video/models/umt5-xxl-encoder-Q4_K_M.gguf \
  --vae ~/ai-video/models/wan_2.1_vae.safetensors \
  -p "a cinematic drone shot of ocean waves crashing on rocky cliffs at sunset, high detail, 4k" \
  -n "blurry, distorted, low quality, static, watermark" \
  -W 512 -H 320 \
  --video-frames 17 \
  --steps 15 \
  --cfg-scale 6.0 \
  --sampling-method euler \
  --threads 4 \
  --fa \
  --vae-tiling \
  -o ~/ai-video/test_output.mp4
Use code with caution.

5.2 Production Quality Run (480p / ~2 Seconds)

Once the baseline succeeds, scale up to Wan 2.1's native 480p aspect ratio (832x480) and 33 frames:
bash
./bin/sd-cli -M vid_gen \
  --diffusion-model ~/ai-video/models/Wan2.1-T2V-1.3B-calibrated-Q4_K_S.gguf \
  --t5xxl ~/ai-video/models/umt5-xxl-encoder-Q4_K_M.gguf \
  --vae ~/ai-video/models/wan_2.1_vae.safetensors \
  -p "a cozy wooden cabin in a snowy pine forest at night, warm light glowing from windows, gentle snowfall" \
  -n "blurry, jittery, deformed, low contrast, static" \
  -W 832 -H 480 \
  --video-frames 33 \
  --steps 20 \
  --cfg-scale 6.0 \
  --sampling-method euler \
  --threads 4 \
  --fa \
  --vae-tiling \
  -o ~/ai-video/cabin_480p.mp4
Use code with caution.

5.3 Flag Reference Table


Flag	Value	Technical Purpose
-M vid_gen	—	Activates video diffusion pipeline mode.
--threads	4	Pins execution to the i7-4810MQ's 4 physical cores, avoiding SMT/Hyper-Threading cache thrashing.
--fa	—	Enables Flash Attention, lowering peak attention-matrix RAM usage and accelerating CPU throughput.
--vae-tiling	—	Processes spatial tiles sequentially during final pixel decoding, preventing end-of-run OOM spikes.
--video-frames	17 or 33	Wan's temporal VAE expects frame counts following 4n + 1 (e.g., 17, 33, 49).


6. Monitoring & Troubleshooting

• Monitor RAM & Thermal Throttling: Open a second terminal and run watch -n 2 "free -h && sensors" (install lm-sensors if needed) to verify physical RAM stays below 15 GiB and CPU package temperatures stay under 95°C during sustained AVX2 loads.
• Out of Memory (Killed message): Close browsers (Firefox/Chrome) before rendering, lower -W and -H to multiples of 16 (e.g., 640x368), or verify swapon --show lists your 16 GB /swapfile.
• Playback Compatibility: If a media player struggles with raw output encoding, re-encode to standard H.264:bash
ffmpeg -i ~/ai-video/cabin_480p.mp4 -c:v libx264 -pix_fmt yuv420p ~/ai-video/cabin_480p_h264.mp4
Use code with caution.
If you would like, I can:
• Export this documentation as a downloadable Markdown (.md) or PDF file
• Add an Image-to-Video (I2V) section using the compatible Wan 2.1 I2V GGUF model
