# ArcFlux

Native **C++20 / SYCL (Level Zero)** inference engine for **FLUX.3 Image Klein** on **Intel Arc Battlemage (Xe2 / B580)** GPUs.

## Goals & Architecture

ArcFlux is designed from the ground up to maximize **FLUX.3 Image Klein** throughput on 12 GB Intel Arc B580 cards without Python/PyTorch overhead:

1. **Native Xe2 XMX `INT8-ConvRot` DiT (`flux3-image-klein-int8-convrot.safetensors`)**
   - Fused **Fast Walsh-Hadamard Transform (`FWHT-256`) + `LayerNorm`/`AdaLN`/`SwiGLU` + dynamic row-wise `INT8` quantization** in a single SYCL kernel (eliminating the intermediate `H256` BF16 matmul and VRAM round-trip).
   - Hardware XMX `INT8 x INT8 -> INT32` GEMMs via oneMKL SYCL BLAS with fused `[QKV; MLP_in]` projections (`[3072, 27648]`).
   - Fused `QK-RMSNorm + 4D RoPE` and XMX FlashAttention.
2. **Quantized Qwen3-VL-4B Text Encoder (`GGUF Q4_K / Q8_0` & `FP8 / BF16 safetensors`)**
   - Prefill-only text encoder extracting hidden states from layers `(4, 8, 12, 16, 20, 24, 28, 32)`.
   - Supports **asymmetric dual-device pipelining** on Intel Core Ultra + Arc B580 systems: discrete B580 (`level_zero:0`) holds `INT8 DiT + BF16 VAE` permanently in VRAM while the integrated GPU (`level_zero:1`) encodes prompt `N+1` in parallel.
3. **Zero-Copy Model Loading**
   - `mmap`-backed zero-copy `safetensors` loader (supporting `I8`, `U8`, `F8_E4M3`, `BF16`, `F16`, `F32`, `F64`) and GGUF loader for quantized Qwen3 text encoders.
4. **Reference Latent & Feature Caching**
   - Persistent in-memory reference image caching across batch generations.

## Building

Requires **Intel oneAPI** (`icpx`, `oneMKL`, `ocloc` for AOT compilation):

```sh
source /opt/intel/oneapi/setvars.sh --force
cmake -S . -B build -G Ninja -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release -DARCFLUX_AOT_TARGETS=bmg_g21
cmake --build build -j
```

Configure default model paths and generation flags persistently (`~/.config/arcflux/config.toml`):

```sh
./build/arcflux --save-config \
  --dit /path/to/flux3-image-klein-int8-convrot.safetensors \
  --te /path/to/Qwen3-VL-4B-Instruct-Q8_0.gguf \
  --vae /path/to/ae.safetensors \
  --tokenizer /path/to/tokenizer.json \
  --width 1024 --height 1024 --steps 16

./build/arcflux --show-config
```

Generate a `1024×1024` PNG end-to-end (Qwen3-VL-4B GGUF → FLUX.3 INT8-ConvRot DiT → BF16 VAE → PNG):

```sh
./build/arcflux \
  --prompt "A glowing futuristic cyberpunk street in Tokyo at dusk, wet asphalt reflecting neon cyan and amber signs, cinematic 35mm film photography" \
  --seed 42 --out out.png
```

Run the device/model probe and kernel verification suite:

```sh
./build/arcflux-probe /path/to/flux3-image-klein-int8-convrot.safetensors /path/to/Qwen3-VL-4B-Instruct-Q8_0.gguf
./build/test-kernels
```

## Benchmarks (Intel Arc B580 12 GB, `FLUX.3 Image Klein` `INT8-ConvRot`, `1024×1024`, 16 Euler steps)

| Engine | DiT Load Time | 16-Step Denoise (`1024×1024`) | Per-Step | Peak Kernels |
|---|---:|---:|---:|---|
| PyTorch XPU (`flux3_xpu_opt.py`, `torch.compile=True`) | 3.92 s | 9.329 s | 583.0 ms | `torch._int_mm` + Inductor |
| **ArcFlux (C++20 / SYCL + oneMKL + oneDNN SDPA)** | **1.36 s** | **9.083 s** | **567.7 ms** | **166.3 TOPS** INT8 GEMM, **67.9 TFLOPS** XMX SDPA, **0.63 ms** fused LN+AdaLN+FWHT-256+INT8 |

16-step numerical parity vs PyTorch XPU (`8×8` latent, 528 block evaluations): **`cosine = 0.99930`**, `pt_rms = 1.0135` vs `af_rms = 1.0129`.

**Quantized `Qwen3-VL-4B` GGUF Text Encoder (`Q8_0`, 32 layers, `token_embd` mmap'd on host):**
- **VRAM:** **3.20 GiB** (`~2.6 GiB` in `Q6_K`, `~1.85 GiB` in `Q4_K`) — fits simultaneously alongside `INT8 DiT` (5.43 GiB) and `BF16 VAE` (~0.32 GiB) on a single 12 GB Arc B580!
- **Latency (80 tokens → `[80, 20480]` BF16):** **101.4 ms** on B580.
- **Numerical parity vs PyTorch BF16 `Qwen3VLForConditionalGeneration` across all 8 extracted layers `(4, 8, 12, 16, 20, 24, 28, 32)`:** **`cosine = 0.999998`** (0 NaNs).

## Roadmap

- [x] **Milestone 1 — Foundation & Core Kernels**: Multi-device Level Zero runtime (`B580` + `iGPU`), zero-copy `safetensors` + `GGUF` loaders, fused `FWHT-256 + INT8` quantization, `oneMKL` `INT8` GEMM, `QK-RMSNorm + 4D RoPE` verification.
- [x] **Milestone 2 — FLUX.3 DiT**: `Flux3DiT` (5 early + 28 single blocks), fused SLM `SwiGLU+FWHT-256`, vectorized `int4 -> bf16x4` epilogue, oneDNN Xe2 XMX FlashAttention (+ custom SYCL XMX fallback), 16-step Euler loop, `cosine=0.99930` parity & faster than `torch.compile` PyTorch XPU.
- [x] **Milestone 3 — Quantized Qwen3-VL-4B Text Encoder**: GGUF `Q8_0` / `Q6_K` / `Q4_K` / `F16` / `BF16` prefill engine (`src/qwen3_te.cpp`), 32-layer trim + host-mmap `token_embd` (3.20 GiB VRAM in `Q8_0`), 101 ms / 80 tokens on B580, **`cosine = 0.999998`** vs PyTorch BF16.
- [x] **Milestone 4 — BF16 VAE, PNG Output & End-to-End CLI**: `Flux3VaeDecoder` (`0.09 GiB` VRAM, tiled `im2col` + `oneMKL` XMX `Conv2D`, `1.46 s` decode at `1024×1024`), zlib RGB PNG writer, and full `arcflux` CLI (`10.8 s` total compute for `1024×1024`, visually verified).

## Credits & Acknowledgments

- **[ArcAngel](https://github.com/itstxl/arcangel)** by **[itstxl](https://github.com/itstxl)** — huge credit for the pioneering Intel Arc Battlemage (Xe2) SYCL / Level Zero engine design, `device.cpp` / `gguf_file.cpp` / `quant.h` foundations, oneMKL integration, and Xe2 XMX optimization patterns that directly inspired and accelerated ArcFlux.
- **`safetensors.cpp`** — zero-dependency `JSONParser.hpp` and `mmap` safetensors parsing patterns adapted for zero-copy GPU weight loading.
