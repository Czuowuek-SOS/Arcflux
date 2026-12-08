# ArcFlux — Qwen-Image-2.1 Implementation Guidelines (for Qwen4 35B-A3B)

This document is the complete, authoritative specification for implementing **Qwen-Image-2.1 (INT8-ConvRot DiT + BF16 RGBA VAE + Qwen3-VL-8B Text Encoder)** inside the **ArcFlux** C++20 / SYCL (Intel Arc Battlemage Xe2 / `bmg_g21`) codebase.

Follow every specification, tensor name, shape, and SYCL rule below strictly. Do not invent undocumented APIs or placeholder stubs.

---

## 1. Codebase & SYCL Rules (MUST FOLLOW)

1. **Compiler & Target**: Intel `icpx` with `-std=c++20 -fsycl -fsycl-targets=intel_gpu_bmg_g21 -O3 -Wall -Wextra`.
2. **Namespace**: Everything goes inside `namespace arcflux { ... }`.
3. **BFloat16 type**: Always use `arcflux::bf16` (`sycl::ext::oneapi::bfloat16` from `"kernels.h"`).
4. **No FP64 on GPU**: Never use `double` inside SYCL device kernels (Xe2 has minimal FP64). Use `float` for all device math and accumulations.
5. **Async `q.memcpy` Lifetime Rule (CRITICAL)**:
   - `q.memcpy(dst, stack_vec.data(), bytes)` is ASYNCHRONOUS.
   - ALWAYS call `.wait()` before a stack-local `std::vector` goes out of scope or before calling `sycl::free()` on a buffer used by a prior kernel!
6. **Sub-group size**: Annotate SYCL `nd_range` reduction/SLM kernels with `[[sycl::reqd_sub_group_size(16)]]`.
7. **Safetensors loader (`"safetensors_mmap.h"`)**:
   - Class: `SafeTensorsFile sf(path);`
   - Lookup: `const SafeTensorView & tv = sf.get(name);` (throws if missing) or `const SafeTensorView * tv = sf.find(name);` (returns `nullptr` if missing).
   - Fields on `SafeTensorView`: `tv.dtype` (`DType::I8`, `DType::U8`, `DType::BF16`, `DType::F32`, `DType::F16`), `tv.shape` (`std::vector<int64_t>`), `tv.data` (`const uint8_t *`), `tv.n_bytes`, `tv.n_elements()`.
8. **Reuse existing `src/kernels.h` primitives**:
   - `layernorm_adaln_convrot_quant_int8(q, x_bf16, scale_mod, shift_mod, q_i8, s_f32, M, K)` — LayerNorm (`eps=1e-6`) + `(1 + scale) * ln + shift` + Radix-4 `H256` + row-wise INT8 quant. (For no-shift modulation, pass `SegMod::single(d_zero_4096, M)` as `shift_mod`!)
   - `convrot_h256_quant_int8(q, x_bf16, q_i8, s_f32, M, K, scratch_f32)` — Radix-4 `H256` + INT8 quant (for `attn.to_out.0` input!).
   - `swiglu_convrot_quant_int8(q, gate_up_bf16, row_stride, col_offset, q_i8, s_f32, M, K, scratch_f32)` — SwiGLU (`silu(gate) * up`, where `gate` is first `K` cols and `up` is second `K` cols) + `H256` + INT8 quant! Here `row_stride = 24576`, `col_offset = 0`, `K = 12288`.
   - `int8_gemm_scale_bf16(q, a_i8, b_nk_i8, s_x, s_w, tmp_i32, out_bf16, M, N, K)` — computes `out[M, N] = (a_i8 * b_nk_i8^T) * (s_x[m] * s_w[n])` in BF16.
   - `bf16_gemm(q, a_bf16, b_nk_bf16, out_bf16, M, N, K)` — computes `out[M, N] = a * b^T` in BF16.
   - `qk_rmsnorm_rope_4d(q, q_bf16, k_bf16, q_scale_f32, k_scale_f32, freqs_f32, H, L)` — in-place RMSNorm (`eps=1e-6`) + 2×2 RoPE rotation on `[H, L, 128]` using `freqs_f32` of shape `[L, 64, 4]` (`[cos, -sin, sin, cos]` per pair).
   - `layernorm_adaln_bf16(q, x_bf16, scale_bf16, shift_bf16, out_bf16, M, K)` — LayerNorm (`eps=1e-6`) + `(1 + scale) * ln + shift`.
   - `silu_bf16(q, in, out, n)`, `add_bf16(q, a, b, out, n)`, `f32_to_bf16(q, in, out, n)`, `euler_step_f32_bf16(q, state_f32, vel_bf16, dt, n)`.
   - `make_timestep_embed(float t)` from `"flux3_dit.h"` — sinusoidal timestep embedding `[256]` BF16 (note: check `cos` first / `sin` second convention!).

---

## 2. Module A — Qwen-Image-2.1 Single-Stream INT8-ConvRot DiT (`src/qwen_image21_dit.{h,cpp}`)

### 2.1 Architecture Constants (`QwenImage21Config`)
- `HIDDEN = 4096`
- `HEADS = 32`
- `HEAD_DIM = 128`
- `MLP_HIDDEN = 12288` (`mlp_ratio = 3`)
- `NUM_LAYERS = 32` (`transformer_blocks.0` .. `transformer_blocks.31`)
- `IN_CHANNELS = 64`, `OUT_CHANNELS = 64`, `PATCH_SIZE = 1`
- `CONTEXT_IN_DIM = 4096`
- `TIME_DIM = 256`
- `ROPE_THETA = 10000.0f`, `AXES_DIMS_ROPE = {16, 56, 56}` (sum = `128`, i.e. `{8, 28, 28}` pairs = `64` pairs)
- `EPS = 1e-6f`

### 2.2 Exact Tensor Names & Shapes in `qwen_image_2.1_turbo_int8_convrot.safetensors`
Global tensors (all `BF16`, **NO biases**):
- `img_in.weight` `[4096, 64]`
- `txt_in.text_norm.weight` `[4096]` (**ZeroCenteredRMSNorm**: `w_eff = weight_f32 + 1.0f`!)
- `txt_in.in_layer.weight` `[4096, 4096]`
- `txt_in.out_layer.weight` `[4096, 4096]`
- `time_text_embed.timestep_embedder.linear_1.weight` `[4096, 256]`
- `time_text_embed.timestep_embedder.linear_2.weight` `[4096, 4096]`
- `modulation.1.weight` `[16384, 4096]` (shared across all 32 blocks!)
- `norm_out.linear.weight` `[4096, 4096]`
- `proj_out.weight` `[64, 4096]`

Per-block tensors for `i = 0..31` (prefix `transformer_blocks.{i}.`):
- `attn.norm_q.weight` `BF16 [128]` (convert to `float[128]` on GPU for `qk_rmsnorm_rope_4d`)
- `attn.norm_k.weight` `BF16 [128]` (convert to `float[128]` on GPU for `qk_rmsnorm_rope_4d`)
- `attn.to_q.weight` `I8 [4096, 4096]`, `attn.to_q.weight_scale` `F32 [4096, 1]`
- `attn.to_k.weight` `I8 [4096, 4096]`, `attn.to_k.weight_scale` `F32 [4096, 1]`
- `attn.to_v.weight` `I8 [4096, 4096]`, `attn.to_v.weight_scale` `F32 [4096, 1]`
- `attn.to_out.0.weight` `I8 [4096, 4096]`, `attn.to_out.0.weight_scale` `F32 [4096, 1]`
- `img_mlp.gate_up.weight` `I8 [24576, 4096]`, `img_mlp.gate_up.weight_scale` `F32 [24576, 1]`
- `img_mlp.out.weight` `I8 [4096, 12288]`, `img_mlp.out.weight_scale` `F32 [4096, 1]`
- *(Ignore `*.comfy_quant` U8 metadata tensors — all quantized weights use `convrot_groupsize = 256`.)*
- **Optimization**: At load time, fuse `[to_q; to_k; to_v]` into a single contiguous `I8 [12288, 4096]` weight + `F32 [12288]` scale! That cuts 3 GEMMs down to 1 single XMX GEMM per block!

### 2.3 Exact Forward Pass Mathematics (Verified against ComfyUI `comfy/ldm/qwen_image21/model.py`)
1. **Text Projection (`txt_in`)**:
   - `y = ZeroCenteredRMSNorm(txt_raw, text_norm.weight, eps=1e-6)`:
     `rms = rsqrt(mean(x^2) + 1e-6)`, `y[c] = x[c] * rms * (weight[c] + 1.0f)`.
   - `y = gelu_tanh(y @ in_layer^T)` where `gelu_tanh(v) = 0.5 * v * (1 + tanh(sqrt(2/pi) * (v + 0.044715 * v^3)))`.
   - `txt_emb = y @ out_layer^T` (`[n_txt, 4096]` BF16).
2. **Timestep & Shared Modulation**:
   - For a sampling step with `sigma` (from `1.0` down to `0.0`):
     `t_round = static_cast<float>(static_cast<bf16>(static_cast<float>(static_cast<bf16>(sigma * 1000.0f)) / 1000.0f))`.
   - Compute `temb(t)` via `sinusoidal(t, 256) -> linear_1 -> SiLU -> linear_2` for both `t = t_round` (target image) and `t = 0.0f` (prefix text + refs).
   - Compute `mod = modulation.1(SiLU(temb))` -> split into 4 vectors of 4096:
     `scale1 = mod[0..4095]`
     `gate1  = tanh(mod[4096..8191])`  **(CRITICAL: apply `tanh` to `gate1` and `gate2`!)**
     `scale2 = mod[8192..12287]`
     `gate2  = tanh(mod[12288..16383])`
3. **3D mRoPE Position IDs (`axes_dims_rope = {16, 56, 56}`, `theta = 10000`)**:
   - Text tokens `[0..n_txt)`: `id[i] = (pos + i, pos + i, pos + i)`, then `pos += n_txt`.
   - Reference image `r` of latent size `(h_r, w_r)` (if any):
     `hh[y] = y - (h_r - h_r / 2) + 0.5f * ((h_r % 2) - (H_tgt % 2))`
     `ww[x] = x - (w_r - w_r / 2) + 0.5f * ((w_r % 2) - (W_tgt % 2))`
     `id[y, x] = (pos, hh[y], ww[x])`, then `pos += max(h_r, w_r)`.
   - Target image of latent size `(H_tgt, W_tgt)`:
     `hh[y] = y - (H_tgt - H_tgt / 2)`
     `ww[x] = x - (W_tgt - W_tgt / 2)`
     `id[y, x] = (pos, hh[y], ww[x])`.
   - Build `freqs_f32` of shape `[L, 64, 4]` (`[cos, -sin, sin, cos]` per pair) across the 3 axes `(16, 56, 56)` -> `(8, 28, 28)` pairs, where for axis `a` of dim `D_a`: `omega[j] = 1.0f / powf(10000.0f, 2.0f * j / D_a)` for `j = 0 .. D_a/2 - 1`.
4. **Prefix KV Cache + 32 Transformer Blocks**:
   - **Pre-pass (once before the Euler loop, using `t = 0` modulation!)**:
     Run `prefix_states` (`[txt_emb; ref_embs...]`, length `L_prefix`) through blocks `0..31`:
     - `q_act, s_act = layernorm_adaln_convrot_quant_int8(x, scale1_p, zero)`
     - `qkv = int8_gemm_scale_bf16(q_act, W_qkv_fused)` -> split into `Q, K, V [32, L_prefix, 128]` + `qk_rmsnorm_rope_4d(Q, K, norm_q, norm_k, freqs_prefix)`
     - **Save `K, V` into `prefix_k[layer]` and `prefix_v[layer]`** (in host RAM or device VRAM; `[32, L_prefix, 128]` BF16 is only ~16 MiB across all 32 layers for `L_prefix = 64`!).
     - Attention on prefix: causal for text tokens, full up to segment end for ref image tokens.
     - `attn_out = int8_gemm_scale_bf16(convrot_h256_quant_int8(attn_res), W_to_out)`
     - `x += gate1_p * attn_out`
     - `q_act, s_act = layernorm_adaln_convrot_quant_int8(x, scale2_p, zero)`
     - `gate_up = int8_gemm_scale_bf16(q_act, W_gate_up)` `[L_prefix, 24576]`
     - `q_act, s_act = swiglu_convrot_quant_int8(gate_up, 24576, 0, ..., 12288)`
     - `mlp_out = int8_gemm_scale_bf16(q_act, W_mlp_out)`
     - `x += gate2_p * mlp_out`
   - **Per Euler step (`step = 0..n_steps-1`, ONLY `n_img = H_tgt * W_tgt` target tokens!)**:
     - `x = bf16_gemm(f32_to_bf16(latents_f32), img_in.weight)` `[n_img, 4096]`
     - For `layer = 0..31`:
       - Compute `Q_t, K_t, V_t` `[32, n_img, 128]` via `layernorm_adaln_convrot_quant_int8(x, scale1_t, zero)` -> fused QKV INT8 GEMM -> QK-RMSNorm + 3D RoPE.
       - Concatenate `K_full = [prefix_k[layer], K_t]` and `V_full = [prefix_v[layer], V_t]` along sequence dim (`L_kv = L_prefix + n_img`).
       - Run **unmasked full attention** `Q_t [32, n_img, 128]` against `K_full, V_full [32, L_kv, 128]` -> `attn_res [n_img, 4096]`.
       - `attn_out = int8_gemm_scale_bf16(convrot_h256_quant_int8(attn_res), W_to_out)`
       - `x += gate1_t * attn_out`
       - `q_act, s_act = layernorm_adaln_convrot_quant_int8(x, scale2_t, zero)`
       - `gate_up = int8_gemm_scale_bf16(q_act, W_gate_up)`
       - `q_act, s_act = swiglu_convrot_quant_int8(gate_up, 24576, 0, ..., 12288)`
       - `mlp_out = int8_gemm_scale_bf16(q_act, W_mlp_out)`
       - `x += gate2_t * mlp_out`
     - **LastLayer (`norm_out` + `proj_out`)**:
       - `scale_out = bf16_gemm(SiLU(temb_t), norm_out.linear.weight)` `[4096]`
       - `h_norm = layernorm_adaln_bf16(x, scale_out, d_zero_4096)`
       - `vel = bf16_gemm(h_norm, proj_out.weight)` `[n_img, 64]`
       - `euler_step_f32_bf16(latents_f32, vel, sigma_next - sigma_cur, n_img * 64)`
5. **FlowMatch Euler Schedule for Qwen-Image-2.1 Turbo**:
   - Linear sigmas from `1.0` to `0.0` (e.g. `steps = 8`), optionally shifted with `mu = 0.69` (`exp(mu) / (exp(mu) + (1/t - 1))`), `sigmas[steps] = 0.0f`.

---

## 3. Module B — Qwen-Image-2.1 BF16 RGBA VAE Decoder (`src/qwen_image21_vae.{h,cpp}`)

### 3.1 Exact Architecture (from `qwen_image_2.1_vae_bf16.safetensors` + `AutoencoderKLQwenImage21`)
- Input: denoised latents `[h_lat * w_lat * 64]` FP32 (where `H_out = 16 * h_lat`, `W_out = 16 * w_lat`).
- Output: **RGBA uint8 `[H_out * W_out * 4]`**!
- **Step 0 — Denormalize latents**:
  `z[y, x, c] = latents[y, x, c] * latents_std[c] + latents_mean[c]` (exact 64-element arrays from `vae/config.json`).
- **All 5D Conv3D weights have `k_t = 1`**, so for single image (`T = 1`) they are **pure 2D convolutions** (`[C_out, C_in, 3, 3]` or `[C_out, C_in, 1, 1]`)! Ignore `time_conv` weights completely for `T = 1` (in `Resample::forward`, when `feat_cache == None` or first chunk `T = 1`, `time_conv` is NOT applied!).
- **`RMS_norm` (channel-wise per pixel)**:
  For each pixel `(y, x)` across `C` channels:
  `rms = rsqrt(mean_c(x[c]^2) + 1e-12f)`
  `out[c] = x[c] * rms * gamma[c]` (NO bias! `gamma` is `[C]`).
- **`ResidualBlock`**:
  - `h = SiLU(RMS_norm(in, residual.0.gamma))`
  - `h = conv3x3(h, residual.2.weight, residual.2.bias)`
  - `h = SiLU(RMS_norm(h, residual.3.gamma))`
  - `h = conv3x3(h, residual.6.weight, residual.6.bias)`
  - `skip = has_shortcut ? conv1x1(in, shortcut.weight, shortcut.bias) : in`
  - `out = h + skip`
- **Decoder graph**:
  1. `conv2` (`1x1`, `64 -> 64`) -> `decoder.conv1` (`3x3`, `64 -> 1152`)
  2. `decoder.middle.0` (ResBlock `1152 -> 1152`)
  3. `decoder.middle.1` (AttentionBlock: `RMS_norm(norm.gamma)` -> `1x1 to_qkv` `[3456, 1152]` -> single-head scaled dot-product attention `scale = 1/sqrt(1152)` -> `1x1 proj` `[1152, 1152]` + residual)
  4. `decoder.middle.2` (ResBlock `1152 -> 1152`)
  5. **5 `decoder.upsamples.{0..4}` stages** (`Up_ResidualBlock` with `is_residual = true`, 3 ResBlocks each):
     - Stage `0`: `1152 -> 1152`, `up_flag=true`, `factor_t=2, factor_s=2` (2× nearest + `resample.1` 3×3) + **`DupUp3D` shortcut**!
     - Stage `1`: `1152 -> 1152`, `up_flag=true`, `factor_t=2, factor_s=2` + **`DupUp3D` shortcut**!
     - Stage `2`: `1152 -> 576`,  `up_flag=true`, `factor_t=2, factor_s=2` + **`DupUp3D` shortcut**!
     - Stage `3`: `576 -> 288`,   `up_flag=true`, `factor_t=1, factor_s=2` + **`DupUp3D` shortcut**!
     - Stage `4`: `288 -> 144`,   `up_flag=false` (no upsample, no `DupUp3D` shortcut).
  6. **Exact `DupUp3D` residual shortcut for `T = 1` (`first_chunk = true`)**:
     For input `x` of shape `[H, W, C_in]` and output of shape `[2*H, 2*W, C_out]`:
     `factor = factor_t * 4`, `repeats = C_out * factor / C_in`.
     For each output `(y_out, x_out, c_out)` with `y = y_out / 2, sy = y_out % 2, x = x_out / 2, sx = x_out % 2`, and `st = factor_t - 1` (last temporal slice):
     The flat replicated channel index is `flat = ((c_out * factor_t + st) * 2 + sy) * 2 + sx`.
     The source channel is `c_in = flat / repeats`.
     `out[y_out, x_out, c_out] += x[y, x, c_in]`.
     *(Verify: for Stage 0 `C_in=1152, C_out=1152, factor_t=2`: `repeats=8`, `c_in = (((c_out*2 + 1)*2 + sy)*2 + sx) / 8 = c_out`! For Stage 2 `C_in=1152, C_out=576, factor_t=2`: `repeats=4`, `c_in = (((c_out*2 + 1)*2 + sy)*2 + sx) / 4 = 2*c_out + 1`! For Stage 3 `C_in=576, C_out=288, factor_t=1`: `repeats=2`, `c_in = ((c_out*2 + sy)*2 + sx) / 2 = 2*c_out + sy`!)*
  7. `decoder.head`: `SiLU(RMS_norm(x, head.0.gamma))` -> `conv3x3(head.2.weight, head.2.bias)` (`144 -> 4` **RGBA**).
  8. Clamp `[-1, 1]` -> `[0, 255]` uint8 RGBA.
- **Memory safety**: Use tiled `im2col` (`IM2COL_CAP = 16M bf16` = 32 MiB) so `1024×1024` fits cleanly in 12 GB Arc B580 VRAM!

---

## 4. Module C — `Qwen3TextEncoder` Single-Layer Mode & RGBA PNG Writer

1. In `src/qwen3_te.{h,cpp}`:
   - Add a constructor flag or method `encode_last_hidden(const std::vector<int32_t> & token_ids, const std::vector<uint8_t> * attention_mask = nullptr, bool drop_system_turn = true)`:
     - Runs ALL `n_layer_` layers (for `Qwen3-VL-8B`, `n_layer_ = 36`, `n_embd_ = 4096`) and returns the raw output of the **last layer WITHOUT final RMSNorm** (`[L_kept, n_embd_]` BF16).
     - When `drop_system_turn == true`, finds the **second** occurrence of `<|im_start|>` (`token_id == 151644`) and slices off all tokens before it!
   - Make sure `Qwen3TextEncoder` loads all `n_layer_` layers when `all_layers = true` (currently it caps at `32` for FLUX.3's 32-layer extraction).
2. In `src/png_write.h`:
   - Add `encode_png_rgba(int width, int height, const uint8_t * rgba)` and `write_png_rgba(...)` using PNG `color_type = 6` (8-bit RGBA).
