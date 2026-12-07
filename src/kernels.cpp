// Core SYCL / oneMKL kernels for FLUX.3 Image Klein on Intel Arc Battlemage (Xe2).
#include "kernels.h"

#ifdef ARCFLUX_MKL
#include <oneapi/mkl/blas.hpp>
#endif

#include <cmath>
#include <stdexcept>

namespace arcflux {

namespace {

// In-place 256-point Radix-4 Hadamard transform in SLM: H_256 = H_4^{\otimes 4},
// where H_4 = 0.5 * [[1,1,1,-1], [1,1,-1,1], [1,-1,1,1], [-1,1,1,1]].
// Must be called by a 256-thread work-group (tid in [0, 255]).
inline void fwht256_radix4_slm(
    float * tile,
    int tid,
    const sycl::group<1> & grp) {
    // 4 stages: stride = 1, 4, 16, 64
#pragma unroll
    for (int shift = 0; shift < 8; shift += 2) {
        const int stride = 1 << shift;
        const int lane = (tid >> shift) & 3;
        const int base = tid - (lane << shift);

        const float v0 = tile[base + 0 * stride];
        const float v1 = tile[base + 1 * stride];
        const float v2 = tile[base + 2 * stride];
        const float v3 = tile[base + 3 * stride];

        const float sum = v0 + v1 + v2 + v3;
        const float neg = (lane == 0) ? v3 : (lane == 1) ? v2 : (lane == 2) ? v1 : v0;
        const float out = 0.5f * (sum - 2.0f * neg);

        sycl::group_barrier(grp);
        tile[tid] = out;
        sycl::group_barrier(grp);
    }
}

inline int8_t quant_i8(float val, float inv_scale) {
    float q = sycl::rint(val * inv_scale);
    q = sycl::fmin(sycl::fmax(q, -127.0f), 127.0f);
    return static_cast<int8_t>(static_cast<int>(q));
}

}  // namespace

void convrot_h256_quant_int8(
    sycl::queue & q,
    const bf16 * x_bf16,
    int8_t * q_int8,
    float * s_f32,
    int M,
    int K,
    float * scratch_f32) {
    if (K % 256 != 0) throw std::runtime_error("convrot_h256_quant_int8: K must be a multiple of 256");
    const int nblk = K / 256;
    if (nblk <= 16) {
        // Fast register-resident path (K <= 4096, e.g. K = 3072): zero VRAM scratch traffic!
        q.submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> tile(256, cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(M) * 256, 256),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const auto grp = it.get_group();
                    const int m = static_cast<int>(it.get_group(0));
                    const int tid = static_cast<int>(it.get_local_id(0));
                    float * slm = tile.template get_multi_ptr<sycl::access::decorated::no>().get();

                    const bf16 * xrow = x_bf16 + static_cast<size_t>(m) * K;
                    int8_t * qrow = q_int8 + static_cast<size_t>(m) * K;

                    float reg[16];
                    float local_max = 0.0f;
                    for (int b = 0; b < nblk; ++b) {
                        slm[tid] = static_cast<float>(xrow[b * 256 + tid]);
                        sycl::group_barrier(grp);
                        fwht256_radix4_slm(slm, tid, grp);
                        const float v = slm[tid];
                        reg[b] = v;
                        local_max = sycl::fmax(local_max, sycl::fabs(v));
                    }

                    const float row_max = sycl::reduce_over_group(grp, local_max, sycl::maximum<float>{});
                    const float scale = sycl::fmax(row_max * (1.0f / 127.0f), 1e-12f);
                    const float inv_s = 1.0f / scale;
                    if (tid == 0) s_f32[m] = scale;

                    for (int b = 0; b < nblk; ++b) {
                        qrow[b * 256 + tid] = quant_i8(reg[b], inv_s);
                    }
                });
        });
    } else {
        if (!scratch_f32) throw std::runtime_error("convrot_h256_quant_int8: scratch_f32 required for K > 4096");
        q.submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> tile(256, cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(M) * 256, 256),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const auto grp = it.get_group();
                    const int m = static_cast<int>(it.get_group(0));
                    const int tid = static_cast<int>(it.get_local_id(0));
                    float * slm = tile.template get_multi_ptr<sycl::access::decorated::no>().get();

                    const bf16 * xrow = x_bf16 + static_cast<size_t>(m) * K;
                    float * srow = scratch_f32 + static_cast<size_t>(m) * K;
                    int8_t * qrow = q_int8 + static_cast<size_t>(m) * K;

                    float local_max = 0.0f;
                    for (int b = 0; b < nblk; ++b) {
                        slm[tid] = static_cast<float>(xrow[b * 256 + tid]);
                        sycl::group_barrier(grp);
                        fwht256_radix4_slm(slm, tid, grp);
                        const float v = slm[tid];
                        srow[b * 256 + tid] = v;
                        local_max = sycl::fmax(local_max, sycl::fabs(v));
                    }

                    const float row_max = sycl::reduce_over_group(grp, local_max, sycl::maximum<float>{});
                    const float scale = sycl::fmax(row_max * (1.0f / 127.0f), 1e-12f);
                    const float inv_s = 1.0f / scale;
                    if (tid == 0) s_f32[m] = scale;

                    for (int b = 0; b < nblk; ++b) {
                        qrow[b * 256 + tid] = quant_i8(srow[b * 256 + tid], inv_s);
                    }
                });
        });
    }
}

void layernorm_adaln_convrot_quant_int8(
    sycl::queue & q,
    const bf16 * x_bf16,
    const bf16 * scale_bf16,
    const bf16 * shift_bf16,
    bool per_token_mod,
    int8_t * q_int8,
    float * s_f32,
    int M,
    int K) {
    if (K % 256 != 0 || K > 4096) {
        throw std::runtime_error("layernorm_adaln_convrot_quant_int8: K must be a multiple of 256 and <= 4096");
    }
    const int nblk = K / 256;
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> tile(256, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(M) * 256, 256),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const auto grp = it.get_group();
                const int m = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                float * slm = tile.template get_multi_ptr<sycl::access::decorated::no>().get();

                const bf16 * xrow = x_bf16 + static_cast<size_t>(m) * K;
                const bf16 * sc_row = per_token_mod ? (scale_bf16 + static_cast<size_t>(m) * K) : scale_bf16;
                const bf16 * sh_row = per_token_mod ? (shift_bf16 + static_cast<size_t>(m) * K) : shift_bf16;
                int8_t * qrow = q_int8 + static_cast<size_t>(m) * K;

                // Pass 1: load row into registers and compute mean & variance for LayerNorm
                float reg[16];
                float lsum = 0.0f;
                for (int b = 0; b < nblk; ++b) {
                    const float v = static_cast<float>(xrow[b * 256 + tid]);
                    reg[b] = v;
                    lsum += v;
                }
                const float mean = sycl::reduce_over_group(grp, lsum, sycl::plus<float>{}) / static_cast<float>(K);

                float lvar = 0.0f;
                for (int b = 0; b < nblk; ++b) {
                    const float d = reg[b] - mean;
                    reg[b] = d;
                    lvar += d * d;
                }
                const float inv_std = sycl::rsqrt(
                    sycl::reduce_over_group(grp, lvar, sycl::plus<float>{}) / static_cast<float>(K) + 1e-6f);

                // Pass 2: AdaLN modulation -> bf16 rounding parity -> Radix-4 H256 -> track row max
                float local_max = 0.0f;
                for (int b = 0; b < nblk; ++b) {
                    const int idx = b * 256 + tid;
                    const float sc = static_cast<float>(sc_row[idx]);
                    const float sh = static_cast<float>(sh_row[idx]);
                    const float mod_val = (1.0f + sc) * (reg[b] * inv_std) + sh;
                    slm[tid] = static_cast<float>(static_cast<bf16>(mod_val));
                    sycl::group_barrier(grp);
                    fwht256_radix4_slm(slm, tid, grp);
                    const float rv = slm[tid];
                    reg[b] = rv;
                    local_max = sycl::fmax(local_max, sycl::fabs(rv));
                }

                const float row_max = sycl::reduce_over_group(grp, local_max, sycl::maximum<float>{});
                const float scale = sycl::fmax(row_max * (1.0f / 127.0f), 1e-12f);
                const float inv_s = 1.0f / scale;
                if (tid == 0) s_f32[m] = scale;

                for (int b = 0; b < nblk; ++b) {
                    qrow[b * 256 + tid] = quant_i8(reg[b], inv_s);
                }
            });
    });
}

void swiglu_convrot_quant_int8(
    sycl::queue & q,
    const bf16 * mlp_in_bf16,
    int8_t * q_int8,
    float * s_f32,
    int M,
    int K,
    float * scratch_f32) {
    if (K % 256 != 0) throw std::runtime_error("swiglu_convrot_quant_int8: K must be a multiple of 256");
    if (!scratch_f32) throw std::runtime_error("swiglu_convrot_quant_int8: scratch_f32 is required");
    const int nblk = K / 256;

    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> tile(256, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(M) * 256, 256),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const auto grp = it.get_group();
                const int m = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                float * slm = tile.template get_multi_ptr<sycl::access::decorated::no>().get();

                const bf16 * gate_row = mlp_in_bf16 + static_cast<size_t>(m) * (2 * K);
                const bf16 * up_row = gate_row + K;
                float * srow = scratch_f32 + static_cast<size_t>(m) * K;
                int8_t * qrow = q_int8 + static_cast<size_t>(m) * K;

                float local_max = 0.0f;
                for (int b = 0; b < nblk; ++b) {
                    const int idx = b * 256 + tid;
                    const float g = static_cast<float>(gate_row[idx]);
                    const float u = static_cast<float>(up_row[idx]);
                    const float act = (g / (1.0f + sycl::exp(-g))) * u;
                    slm[tid] = static_cast<float>(static_cast<bf16>(act));
                    sycl::group_barrier(grp);
                    fwht256_radix4_slm(slm, tid, grp);
                    const float rv = slm[tid];
                    srow[idx] = rv;
                    local_max = sycl::fmax(local_max, sycl::fabs(rv));
                }

                const float row_max = sycl::reduce_over_group(grp, local_max, sycl::maximum<float>{});
                const float scale = sycl::fmax(row_max * (1.0f / 127.0f), 1e-12f);
                const float inv_s = 1.0f / scale;
                if (tid == 0) s_f32[m] = scale;

                for (int b = 0; b < nblk; ++b) {
                    const int idx = b * 256 + tid;
                    qrow[idx] = quant_i8(srow[idx], inv_s);
                }
            });
    });
}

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
    int K) {
#ifdef ARCFLUX_MKL
    // Row-major: C[M, N] = A[M, K] * B[N, K]^T
    oneapi::mkl::blas::row_major::gemm(
        q,
        oneapi::mkl::transpose::nontrans,
        oneapi::mkl::transpose::trans,
        static_cast<std::int64_t>(M),
        static_cast<std::int64_t>(N),
        static_cast<std::int64_t>(K),
        1.0f,
        a_i8, static_cast<std::int64_t>(K),
        b_nk_i8, static_cast<std::int64_t>(K),
        0.0f,
        tmp_i32, static_cast<std::int64_t>(N));
#else
    throw std::runtime_error("int8_gemm_scale_bf16: built without ARCFLUX_MKL");
#endif

    const size_t total = static_cast<size_t>(M) * N;
    const size_t wg = 256;
    const size_t gs = ((total + wg - 1) / wg) * wg;
    q.parallel_for(
        sycl::nd_range<1>(gs, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t idx = it.get_global_id(0);
            if (idx >= total) return;
            const int m = static_cast<int>(idx / N);
            const int n = static_cast<int>(idx % N);
            const float val = static_cast<float>(tmp_i32[idx]) * (s_x[m] * s_w[n]);
            out_bf16[idx] = static_cast<bf16>(val);
        });
}

void qk_rmsnorm_rope_4d(
    sycl::queue & q,
    bf16 * q_bf16,
    bf16 * k_bf16,
    const float * q_scale,
    const float * k_scale,
    const float * freqs_f32,
    int H,
    int L) {
    // 1 work-group of 64 threads per (head, token): each thread handles 1 pair (2d, 2d+1) of head_dim=128.
    const size_t n_groups = static_cast<size_t>(H) * L;
    q.parallel_for(
        sycl::nd_range<1>(n_groups * 64, 64),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto grp = it.get_group();
            const int gi = static_cast<int>(it.get_group(0));
            const int p = static_cast<int>(it.get_local_id(0));  // pair index in [0, 63]
            const int l = gi % L;
            const size_t base = static_cast<size_t>(gi) * 128;

            const float * fp = freqs_f32 + (static_cast<size_t>(l) * 64 + p) * 4;
            const float f00 = fp[0], f01 = fp[1], f10 = fp[2], f11 = fp[3];

            // Q
            {
                const float x0 = static_cast<float>(q_bf16[base + 2 * p]);
                const float x1 = static_cast<float>(q_bf16[base + 2 * p + 1]);
                const float ss = sycl::reduce_over_group(grp, x0 * x0 + x1 * x1, sycl::plus<float>{});
                const float inv = sycl::rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
                const float y0 = x0 * inv * q_scale[2 * p];
                const float y1 = x1 * inv * q_scale[2 * p + 1];
                q_bf16[base + 2 * p]     = static_cast<bf16>(f00 * y0 + f01 * y1);
                q_bf16[base + 2 * p + 1] = static_cast<bf16>(f10 * y0 + f11 * y1);
            }

            // K
            {
                const float x0 = static_cast<float>(k_bf16[base + 2 * p]);
                const float x1 = static_cast<float>(k_bf16[base + 2 * p + 1]);
                const float ss = sycl::reduce_over_group(grp, x0 * x0 + x1 * x1, sycl::plus<float>{});
                const float inv = sycl::rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
                const float y0 = x0 * inv * k_scale[2 * p];
                const float y1 = x1 * inv * k_scale[2 * p + 1];
                k_bf16[base + 2 * p]     = static_cast<bf16>(f00 * y0 + f01 * y1);
                k_bf16[base + 2 * p + 1] = static_cast<bf16>(f10 * y0 + f11 * y1);
            }
        });
}

}  // namespace arcflux
