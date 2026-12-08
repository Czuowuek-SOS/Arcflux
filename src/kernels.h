// Core SYCL / oneMKL kernels for FLUX.3 Image Klein on Intel Arc Battlemage (Xe2).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace arcflux {

using bf16 = sycl::ext::oneapi::bfloat16;

// Up to 3 contiguous token segments (e.g. [image, image_cond, text]) sharing one modulation vector per segment.
struct SegMod {
    const bf16 * v0 = nullptr;  // segment 0: [0, end0)
    const bf16 * v1 = nullptr;  // segment 1: [end0, end1)
    const bf16 * v2 = nullptr;  // segment 2: [end1, M)
    int end0 = 0;
    int end1 = 0;

    static SegMod single(const bf16 * v, int M) { return {v, v, v, M, M}; }
};

// Fused Radix-4 Hadamard H256 (H4^{x4}) + dynamic row-wise INT8 quantization.
void convrot_h256_quant_int8(
    sycl::queue & q,
    const bf16 * x_bf16,
    int8_t * q_int8,
    float * s_f32,
    int M,
    int K,
    float * scratch_f32 = nullptr);

// Fused LayerNorm (eps=1e-6) + AdaLN modulation ((1 + scale) * ln + shift) + H256 + INT8 quantization.
// Supports both single-stream (1 mod vector) and joint multi-stream (up to 3 segments without expand/cat).
void layernorm_adaln_convrot_quant_int8(
    sycl::queue & q,
    const bf16 * x_bf16,
    SegMod scale_mod,
    SegMod shift_mod,
    int8_t * q_int8,
    float * s_f32,
    int M,
    int K);

// Fused SwiGLU (silu(gate) * up) + H256 + INT8 quantization.
// mlp_in_bf16 has stride row_stride (>= 2*K) and starts at col_offset (so it can read directly from fused [QKV; MLP_in]!).
void swiglu_convrot_quant_int8(
    sycl::queue & q,
    const bf16 * fused_bf16,
    int row_stride,
    int col_offset,
    int8_t * q_int8,
    float * s_f32,
    int M,
    int K,
    float * scratch_f32);

// INT8 x INT8 -> INT32 GEMM via oneMKL SYCL BLAS (A[M, K] * B[N, K]^T) + dequant epilogue to BF16.
void int8_gemm_scale_bf16(
    sycl::queue & q,
    const int8_t * a_i8,
    const int8_t * b_nk_i8,
    const float * s_x,
    const float * s_w,
    int32_t * tmp_i32,
    bf16 * out_bf16,
    int M,
    int N,
    int K);

// BF16 x BF16 -> BF16 GEMM via oneMKL SYCL BLAS: out[M, N] = A[M, K] * B[N, K]^T.
void bf16_gemm(
    sycl::queue & q,
    const bf16 * a_bf16,
    const bf16 * b_nk_bf16,
    bf16 * out_bf16,
    int M,
    int N,
    int K);

// Fused QKV split (from fused[L, fused_stride] first 3*H*128 cols) + QK-RMSNorm + 4D RoPE -> [H, L, 128] Q, K, V.
void qkv_split_rmsnorm_rope_4d(
    sycl::queue & q,
    const bf16 * fused_bf16,
    int fused_stride,
    const float * q_scale,
    const float * k_scale,
    const float * freqs_f32,
    bf16 * q_out,
    bf16 * k_out,
    bf16 * v_out,
    int H,
    int L);

// Standalone in-place QK-RMSNorm + 4D RoPE on [H, L, 128] Q, K (for unit tests).
void qk_rmsnorm_rope_4d(
    sycl::queue & q,
    bf16 * q_bf16,
    bf16 * k_bf16,
    const float * q_scale,
    const float * k_scale,
    const float * freqs_f32,
    int H,
    int L);

// Bidirectional XMX FlashAttention (head_dim = 128, BF16):
// q_in, k_in, v_in: [H, L, 128] bf16
// out:              [L, H * 128] bf16 (directly transposed back to token-major layout!)
void flash_attn_xmx_bf16(
    sycl::queue & q,
    const bf16 * q_in,
    const bf16 * k_in,
    const bf16 * v_in,
    bf16 * out,
    int H,
    int L);

// Asymmetric / optionally causal XMX FlashAttention (head_dim = 128, BF16):
// q_in:       [H, L_q, 128] bf16
// k_in, v_in: [H, L_kv, 128] bf16
// out:        [L_q, H * 128] bf16
// Uses oneDNN SYCL Graph SDPA for unmasked L_q != L_kv (e.g. Prefix KV Cache) and exact SYCL online-softmax for causal.
void flash_attn_xmx_bf16_asym(
    sycl::queue & q,
    const bf16 * q_in,
    const bf16 * k_in,
    const bf16 * v_in,
    bf16 * out,
    int H,
    int L_q,
    int L_kv,
    bool causal = false);

// Fused gated residual update: x[m, k] += gate[seg(m), k] * (a[m, k] + b[m, k]).
void gated_residual_add(
    sycl::queue & q,
    bf16 * x_bf16,
    const bf16 * a_bf16,
    const bf16 * b_bf16,
    SegMod gate_mod,
    int M,
    int K);

// Elementwise / small helper kernels for DiT embeddings, LastLayer, and Euler step.
void silu_bf16(sycl::queue & q, const bf16 * in, bf16 * out, int n);
void add_bf16(sycl::queue & q, const bf16 * a, const bf16 * b, bf16 * out, int n);
void layernorm_adaln_bf16(
    sycl::queue & q,
    const bf16 * x_bf16,
    const bf16 * scale_bf16,
    const bf16 * shift_bf16,
    bf16 * out_bf16,
    int M,
    int K);
void f32_to_bf16(sycl::queue & q, const float * in, bf16 * out, int n);
void euler_step_f32_bf16(sycl::queue & q, float * state_f32, const bf16 * vel_bf16, float dt, int n);

}  // namespace arcflux
