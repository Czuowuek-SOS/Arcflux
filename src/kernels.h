// Core SYCL / oneMKL kernels for FLUX.3 Image Klein on Intel Arc Battlemage (Xe2).
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>

namespace arcflux {

using bf16 = sycl::ext::oneapi::bfloat16;

// Fused Radix-4 Hadamard H256 (H4^{x4}) + dynamic row-wise INT8 quantization.
// x_bf16: [M, K] bf16 (K must be a multiple of 256)
// q_int8: [M, K] int8
// s_f32:  [M]    float32 (row-wise scale = max(|x_rot|) / 127)
// scratch_f32: optional [M, K] float32 buffer used only when K > 4096 (e.g. K = 9216); nullptr ok for K <= 4096.
void convrot_h256_quant_int8(
    sycl::queue & q,
    const bf16 * x_bf16,
    int8_t * q_int8,
    float * s_f32,
    int M,
    int K,
    float * scratch_f32 = nullptr);

// Fused LayerNorm (eps=1e-6) + AdaLN modulation ((1 + scale) * ln + shift) + H256 + INT8 quantization.
// scale_bf16, shift_bf16: [1, K] (if per_token_mod == false) or [M, K] (if per_token_mod == true).
void layernorm_adaln_convrot_quant_int8(
    sycl::queue & q,
    const bf16 * x_bf16,
    const bf16 * scale_bf16,
    const bf16 * shift_bf16,
    bool per_token_mod,
    int8_t * q_int8,
    float * s_f32,
    int M,
    int K);

// Fused SwiGLU (silu(gate) * up) + H256 + INT8 quantization.
// mlp_in_bf16: [M, 2 * K] bf16 (first K = gate, second K = up; K must be a multiple of 256, e.g. 9216).
// scratch_f32: [M, K] float32 temporary buffer (required when K > 4096).
void swiglu_convrot_quant_int8(
    sycl::queue & q,
    const bf16 * mlp_in_bf16,
    int8_t * q_int8,
    float * s_f32,
    int M,
    int K,
    float * scratch_f32);

// INT8 x INT8 -> INT32 GEMM via oneMKL SYCL BLAS (A[M, K] * B[N, K]^T) + fused dequant epilogue to BF16:
// out_bf16[m, n] = bf16(int32_acc[m, n] * s_x[m] * s_w[n]).
// tmp_i32: [M, N] int32_t scratch buffer on device.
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

// Fused QK-RMSNorm (eps=1e-6) + 4D RoPE in-place on q_bf16 and k_bf16.
// q_bf16, k_bf16: [H, L, 128] bf16 (head_dim == 128)
// q_scale, k_scale: [128] float32
// freqs_f32: [L, 64, 4] float32 (each pair stores [cos, -sin, sin, cos])
void qk_rmsnorm_rope_4d(
    sycl::queue & q,
    bf16 * q_bf16,
    bf16 * k_bf16,
    const float * q_scale,
    const float * k_scale,
    const float * freqs_f32,
    int H,
    int L);

}  // namespace arcflux
