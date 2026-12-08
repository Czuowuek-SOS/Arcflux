// Core SYCL / oneMKL kernels for FLUX.3 Image Klein on Intel Arc Battlemage (Xe2).
// XMX joint_matrix FlashAttention pattern inspired by ArcAngel (https://github.com/itstxl/arcangel).
#include "kernels.h"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#ifdef ARCFLUX_MKL
#include <oneapi/mkl/blas.hpp>
#endif

#ifdef ARCFLUX_ONEDNN
#include <oneapi/dnnl/dnnl_graph.hpp>
#include <oneapi/dnnl/dnnl_graph_sycl.hpp>
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include <unordered_map>
#endif

#include <cmath>
#include <stdexcept>

namespace arcflux {

namespace xmx = sycl::ext::oneapi::experimental::matrix;

namespace {

inline void fwht256_radix4_slm(float * tile, int tid, const sycl::group<1> & grp) {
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

inline const bf16 * pick_seg(const SegMod & mod, int m) {
    return (m < mod.end0) ? mod.v0 : ((m < mod.end1) ? mod.v1 : mod.v2);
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
    SegMod scale_mod,
    SegMod shift_mod,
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
                const bf16 * sc_row = pick_seg(scale_mod, m);
                const bf16 * sh_row = pick_seg(shift_mod, m);
                int8_t * qrow = q_int8 + static_cast<size_t>(m) * K;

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
    const bf16 * fused_bf16,
    int row_stride,
    int col_offset,
    int8_t * q_int8,
    float * s_f32,
    int M,
    int K,
    float * scratch_f32) {
    if (K % 256 != 0) throw std::runtime_error("swiglu_convrot_quant_int8: K must be a multiple of 256");
    const int nblk = K / 256;

    if (K <= 16384) {
        // Fast SLM-resident path (e.g. K=9216 -> 36 KB SLM on Xe2 128 KB SLM): ZERO VRAM scratch traffic!
        q.submit([&](sycl::handler & cgh) {
            sycl::local_accessor<float, 1> slm_row(static_cast<size_t>(K), cgh);
            cgh.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(M) * 256, 256),
                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const auto grp = it.get_group();
                    const int m = static_cast<int>(it.get_group(0));
                    const int tid = static_cast<int>(it.get_local_id(0));
                    float * srow = slm_row.template get_multi_ptr<sycl::access::decorated::no>().get();

                    const bf16 * gate_row = fused_bf16 + static_cast<size_t>(m) * row_stride + col_offset;
                    const bf16 * up_row = gate_row + K;
                    int8_t * qrow = q_int8 + static_cast<size_t>(m) * K;

                    float local_max = 0.0f;
                    for (int b = 0; b < nblk; ++b) {
                        const int off = b * 256;
                        const int idx = off + tid;
                        const float g = static_cast<float>(gate_row[idx]);
                        const float u = static_cast<float>(up_row[idx]);
                        const float act = (g / (1.0f + sycl::exp(-g))) * u;
                        float * tile = srow + off;
                        tile[tid] = static_cast<float>(static_cast<bf16>(act));
                        sycl::group_barrier(grp);
                        fwht256_radix4_slm(tile, tid, grp);
                        local_max = sycl::fmax(local_max, sycl::fabs(tile[tid]));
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
        return;
    }

    if (!scratch_f32) throw std::runtime_error("swiglu_convrot_quant_int8: scratch_f32 is required for K > 16384");
    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> tile(256, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(M) * 256, 256),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const auto grp = it.get_group();
                const int m = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                float * slm = tile.template get_multi_ptr<sycl::access::decorated::no>().get();

                const bf16 * gate_row = fused_bf16 + static_cast<size_t>(m) * row_stride + col_offset;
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

    if ((N & 3) == 0) {
        const int N4 = N >> 2;
        const size_t wg = 256;
        const size_t n_cols = ((static_cast<size_t>(N4) + wg - 1) / wg) * wg;
        q.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(M), n_cols), sycl::range<2>(1, wg)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                const int m = static_cast<int>(it.get_global_id(0));
                const int n4 = static_cast<int>(it.get_global_id(1));
                if (n4 >= N4) return;
                const size_t base = static_cast<size_t>(m) * N4 + n4;
                const float sx = s_x[m];
                const sycl::int4 iv = reinterpret_cast<const sycl::int4 *>(tmp_i32)[base];
                const sycl::float4 sw = reinterpret_cast<const sycl::float4 *>(s_w)[n4];
                sycl::vec<bf16, 4> ov(
                    static_cast<bf16>(static_cast<float>(iv.x()) * (sx * sw.x())),
                    static_cast<bf16>(static_cast<float>(iv.y()) * (sx * sw.y())),
                    static_cast<bf16>(static_cast<float>(iv.z()) * (sx * sw.z())),
                    static_cast<bf16>(static_cast<float>(iv.w()) * (sx * sw.w())));
                reinterpret_cast<sycl::vec<bf16, 4> *>(out_bf16)[base] = ov;
            });
    } else {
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
}

void bf16_gemm(
    sycl::queue & q,
    const bf16 * a_bf16,
    const bf16 * b_nk_bf16,
    bf16 * out_bf16,
    int M,
    int N,
    int K) {
#ifdef ARCFLUX_MKL
    oneapi::mkl::blas::row_major::gemm(
        q,
        oneapi::mkl::transpose::nontrans,
        oneapi::mkl::transpose::trans,
        static_cast<std::int64_t>(M),
        static_cast<std::int64_t>(N),
        static_cast<std::int64_t>(K),
        1.0f,
        reinterpret_cast<const oneapi::mkl::bfloat16 *>(a_bf16), static_cast<std::int64_t>(K),
        reinterpret_cast<const oneapi::mkl::bfloat16 *>(b_nk_bf16), static_cast<std::int64_t>(K),
        0.0f,
        reinterpret_cast<oneapi::mkl::bfloat16 *>(out_bf16), static_cast<std::int64_t>(N));
#else
    throw std::runtime_error("bf16_gemm: built without ARCFLUX_MKL");
#endif
}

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
    int L) {
    const int hidden = H * 128;
    const size_t n_groups = static_cast<size_t>(H) * L;
    q.parallel_for(
        sycl::nd_range<1>(n_groups * 64, 64),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto grp = it.get_group();
            const int gi = static_cast<int>(it.get_group(0));
            const int p = static_cast<int>(it.get_local_id(0));  // pair in [0, 63]
            const int h = gi / L;
            const int l = gi % L;

            const bf16 * src_row = fused_bf16 + static_cast<size_t>(l) * fused_stride;
            const bf16 * q_src = src_row + h * 128;
            const bf16 * k_src = src_row + hidden + h * 128;
            const bf16 * v_src = src_row + 2 * hidden + h * 128;

            const size_t dst_base = (static_cast<size_t>(h) * L + l) * 128;
            const float * fp = freqs_f32 + (static_cast<size_t>(l) * 64 + p) * 4;
            const float f00 = fp[0], f01 = fp[1], f10 = fp[2], f11 = fp[3];

            // Q: RMSNorm + 4D RoPE
            {
                const float x0 = static_cast<float>(q_src[2 * p]);
                const float x1 = static_cast<float>(q_src[2 * p + 1]);
                const float ss = sycl::reduce_over_group(grp, x0 * x0 + x1 * x1, sycl::plus<float>{});
                const float inv = sycl::rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
                const float y0 = x0 * inv * q_scale[2 * p];
                const float y1 = x1 * inv * q_scale[2 * p + 1];
                q_out[dst_base + 2 * p]     = static_cast<bf16>(f00 * y0 + f01 * y1);
                q_out[dst_base + 2 * p + 1] = static_cast<bf16>(f10 * y0 + f11 * y1);
            }

            // K: RMSNorm + 4D RoPE
            {
                const float x0 = static_cast<float>(k_src[2 * p]);
                const float x1 = static_cast<float>(k_src[2 * p + 1]);
                const float ss = sycl::reduce_over_group(grp, x0 * x0 + x1 * x1, sycl::plus<float>{});
                const float inv = sycl::rsqrt(ss * (1.0f / 128.0f) + 1e-6f);
                const float y0 = x0 * inv * k_scale[2 * p];
                const float y1 = x1 * inv * k_scale[2 * p + 1];
                k_out[dst_base + 2 * p]     = static_cast<bf16>(f00 * y0 + f01 * y1);
                k_out[dst_base + 2 * p + 1] = static_cast<bf16>(f10 * y0 + f11 * y1);
            }

            // V: direct copy to [H, L, 128]
            v_out[dst_base + 2 * p]     = v_src[2 * p];
            v_out[dst_base + 2 * p + 1] = v_src[2 * p + 1];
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
    const size_t n_groups = static_cast<size_t>(H) * L;
    q.parallel_for(
        sycl::nd_range<1>(n_groups * 64, 64),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto grp = it.get_group();
            const int gi = static_cast<int>(it.get_group(0));
            const int p = static_cast<int>(it.get_local_id(0));
            const int l = gi % L;
            const size_t base = static_cast<size_t>(gi) * 128;

            const float * fp = freqs_f32 + (static_cast<size_t>(l) * 64 + p) * 4;
            const float f00 = fp[0], f01 = fp[1], f10 = fp[2], f11 = fp[3];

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

void flash_attn_xmx_bf16_asym(
    sycl::queue & q,
    const bf16 * q_in,
    const bf16 * k_in,
    const bf16 * v_in,
    bf16 * out,
    int H,
    int L_q,
    int L_kv,
    bool causal) {
#ifdef ARCFLUX_ONEDNN
    if (!causal) {
        using namespace dnnl::graph;
        struct SdpaAsymEntry {
            bool ok = false;
            compiled_partition cp;
            std::vector<logical_tensor> ins;
            logical_tensor out_lt;
            size_t id_q = 0, id_k = 0, id_v = 0, id_sc = 0;
            bf16 * scale_dev = nullptr;
            bf16 * tmp_out = nullptr;
            bool out_strided_ok = false;
        };
        static sycl::queue * cached_q_ptr = nullptr;
        static dnnl::engine eng;
        static dnnl::stream strm;
        static std::unordered_map<uint64_t, SdpaAsymEntry> cache;

        if (cached_q_ptr != &q) {
            cached_q_ptr = &q;
            cache.clear();
            auto alloc = sycl_interop::make_allocator(
                [](size_t size, size_t align, const void * dev, const void * ctx) -> void * {
                    return sycl::aligned_alloc_device(
                        align > 0 ? align : 64, size,
                        *static_cast<const sycl::device *>(dev),
                        *static_cast<const sycl::context *>(ctx));
                },
                [](void * p, const void *, const void * ctx, void *) {
                    if (p) sycl::free(p, *static_cast<const sycl::context *>(ctx));
                });
            eng = sycl_interop::make_engine_with_allocator(q.get_device(), q.get_context(), alloc);
            strm = dnnl::sycl_interop::make_stream(eng, q);
        }

        const uint64_t key = (static_cast<uint64_t>(H) << 48) ^
                             (static_cast<uint64_t>(L_q) << 24) ^
                             static_cast<uint64_t>(L_kv);
        auto it = cache.find(key);
        if (it == cache.end()) {
            SdpaAsymEntry e;
            try {
                using ltype = logical_tensor::layout_type;
                using dt = logical_tensor::data_type;
                using ldims = logical_tensor::dims;
                constexpr int64_t D = 128;
                const ldims q_sz  = {1, H, L_q, D};
                const ldims kv_sz = {1, H, L_kv, D};
                const ldims s_sz  = {1, H, L_q, L_kv};
                const ldims sc_sz = {1, 1, 1, 1};
                const ldims out_strided = {static_cast<int64_t>(H) * L_q * D, D, static_cast<int64_t>(H) * D, 1};

                auto build = [&](bool direct_strided) -> bool {
                    size_t id = 1;
                    auto tq = logical_tensor(id++, dt::bf16, q_sz,  ltype::strided);
                    auto tk = logical_tensor(id++, dt::bf16, kv_sz, ltype::strided);
                    auto ts = logical_tensor(id++, dt::f32,  s_sz,  ltype::strided);
                    auto bmm1 = op(id++, op::kind::MatMul, "bmm1");
                    bmm1.set_attr<bool>(op::attr::transpose_b, true);
                    bmm1.add_inputs({tq, tk});
                    bmm1.add_outputs({ts});

                    auto tsc = logical_tensor(id++, dt::bf16, sc_sz, ltype::strided);
                    auto tscaled = logical_tensor(id++, dt::f32, s_sz, ltype::strided);
                    auto sdiv = op(id++, op::kind::Divide, "scale_div");
                    sdiv.add_inputs({ts, tsc});
                    sdiv.add_outputs({tscaled});

                    auto tprob = logical_tensor(id++, dt::bf16, s_sz, ltype::strided);
                    auto smax = op(id++, op::kind::SoftMax, "softmax");
                    smax.set_attr<int64_t>(op::attr::axis, -1);
                    smax.set_attr<std::string>(op::attr::mode, "inf_as_zero");
                    smax.add_inputs({tscaled});
                    smax.add_outputs({tprob});

                    auto tv = logical_tensor(id++, dt::bf16, kv_sz, ltype::strided);
                    auto tout = direct_strided
                        ? logical_tensor(id++, dt::bf16, q_sz, out_strided)
                        : logical_tensor(id++, dt::bf16, q_sz, ltype::strided);
                    auto bmm2 = op(id++, op::kind::MatMul, "bmm2");
                    bmm2.add_inputs({tprob, tv});
                    bmm2.add_outputs({tout});

                    graph g(eng.get_kind());
                    g.add_op(bmm1);
                    g.add_op(sdiv);
                    g.add_op(smax);
                    g.add_op(bmm2);
                    g.finalize();
                    auto parts = g.get_partitions();
                    if (parts.size() != 1 || !parts[0].is_supported()) return false;

                    e.ins = parts[0].get_input_ports();
                    e.out_lt = parts[0].get_output_ports()[0];
                    e.cp = parts[0].compile(e.ins, {e.out_lt}, eng);
                    e.out_lt = e.cp.query_logical_tensor(e.out_lt.get_id());
                    e.id_q = tq.get_id();
                    e.id_k = tk.get_id();
                    e.id_v = tv.get_id();
                    e.id_sc = tsc.get_id();
                    e.out_strided_ok = direct_strided;
                    return true;
                };

                bool built = build(true);
                if (!built) built = build(false);
                if (built) {
                    e.scale_dev = sycl::malloc_device<bf16>(1, q);
                    bf16 h_sqrt_d = static_cast<bf16>(std::sqrt(128.0f));
                    q.memcpy(e.scale_dev, &h_sqrt_d, sizeof(bf16)).wait();
                    if (!e.out_strided_ok) {
                        e.tmp_out = sycl::malloc_device<bf16>(static_cast<size_t>(H) * L_q * 128, q);
                    }
                    e.ok = true;
                }
            } catch (...) {
                e.ok = false;
            }
            it = cache.emplace(key, std::move(e)).first;
        }

        if (it->second.ok) {
            auto & e = it->second;
            std::vector<tensor> in_t;
            in_t.reserve(e.ins.size());
            for (const auto & lt : e.ins) {
                void * ptr = nullptr;
                const size_t lid = lt.get_id();
                if (lid == e.id_q) ptr = const_cast<bf16 *>(q_in);
                else if (lid == e.id_k) ptr = const_cast<bf16 *>(k_in);
                else if (lid == e.id_v) ptr = const_cast<bf16 *>(v_in);
                else if (lid == e.id_sc) ptr = e.scale_dev;
                in_t.emplace_back(lt, eng, ptr);
            }
            bf16 * dst_ptr = e.out_strided_ok ? out : e.tmp_out;
            std::vector<tensor> out_vec;
            out_vec.emplace_back(e.out_lt, eng, dst_ptr);
            sycl_interop::execute(e.cp, strm, in_t, out_vec);

            if (!e.out_strided_ok) {
                const int D = 128;
                const int hidden = H * D;
                const size_t total = static_cast<size_t>(H) * L_q * D;
                const size_t wg = 256;
                const size_t gs = ((total + wg - 1) / wg) * wg;
                const bf16 * src = e.tmp_out;
                q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> ix) {
                    const size_t idx = ix.get_global_id(0);
                    if (idx >= total) return;
                    const int d = static_cast<int>(idx % D);
                    const int l = static_cast<int>((idx / D) % L_q);
                    const int h = static_cast<int>(idx / (static_cast<size_t>(L_q) * D));
                    out[static_cast<size_t>(l) * hidden + h * D + d] = src[idx];
                });
            }
            return;
        }
    }
#endif

    // Exact SYCL online-softmax FP32-accumulated attention (supports arbitrary L_q, L_kv, and causal mask).
    // 1 sub-group of 16 threads per (head, q_row), each thread holds 8 of the 128 head dims!
    constexpr int D = 128;
    constexpr int SG = 16;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int hidden = H * D;
    const size_t n_rows = static_cast<size_t>(H) * L_q;

    q.parallel_for(
        sycl::nd_range<1>(n_rows * SG, SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const size_t wg_id = it.get_group(0);
            const int lane = static_cast<int>(it.get_local_id(0));  // 0..15 -> 8 dims each
            const int h = static_cast<int>(wg_id / L_q);
            const int qi = static_cast<int>(wg_id % L_q);

            const bf16 * qr = q_in + (static_cast<size_t>(h) * L_q + qi) * D + lane * 8;
            float qv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) qv[i] = static_cast<float>(qr[i]);

            const int k_limit = causal ? std::min(L_kv, qi + 1) : L_kv;
            float m = -1e30f;
            float lsum = 0.0f;
            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            const bf16 * kh_base = k_in + static_cast<size_t>(h) * L_kv * D;
            const bf16 * vh_base = v_in + static_cast<size_t>(h) * L_kv * D;

            for (int ki = 0; ki < k_limit; ++ki) {
                const bf16 * kr = kh_base + static_cast<size_t>(ki) * D + lane * 8;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) dot += qv[i] * static_cast<float>(kr[i]);
                float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>{}) * scale;

                const float mn = sycl::fmax(m, score);
                const float alpha = sycl::exp(m - mn);
                const float p = sycl::exp(score - mn);
                lsum = lsum * alpha + p;
                m = mn;

                const bf16 * vr = vh_base + static_cast<size_t>(ki) * D + lane * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = acc[i] * alpha + p * static_cast<float>(vr[i]);
            }

            const float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
            bf16 * dst = out + static_cast<size_t>(qi) * hidden + h * D + lane * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = static_cast<bf16>(acc[i] * inv_l);
        });
}

void flash_attn_xmx_bf16(
    sycl::queue & q,
    const bf16 * q_in,
    const bf16 * k_in,
    const bf16 * v_in,
    bf16 * out,
    int H,
    int L) {
    flash_attn_xmx_bf16_asym(q, q_in, k_in, v_in, out, H, L, L, false);
    return;
#ifdef ARCFLUX_ONEDNN_UNUSED_LEGACY
    {
        using namespace dnnl::graph;
        struct SdpaCacheEntry {
            bool ok = false;
            compiled_partition cp;
            std::vector<logical_tensor> ins;
            logical_tensor out_lt;
            size_t id_q = 0, id_k = 0, id_v = 0, id_sc = 0;
            bf16 * scale_dev = nullptr;
            bf16 * tmp_out = nullptr;
            bool out_strided_ok = false;
        };
        static sycl::queue * cached_q_ptr = nullptr;
        static dnnl::engine eng;
        static dnnl::stream strm;
        static std::unordered_map<uint64_t, SdpaCacheEntry> cache;

        // Re-bind engine/stream if queue changed
        if (cached_q_ptr != &q) {
            cached_q_ptr = &q;
            cache.clear();
            auto alloc = sycl_interop::make_allocator(
                [](size_t size, size_t align, const void * dev, const void * ctx) -> void * {
                    return sycl::aligned_alloc_device(
                        align > 0 ? align : 64, size,
                        *static_cast<const sycl::device *>(dev),
                        *static_cast<const sycl::context *>(ctx));
                },
                [](void * p, const void *, const void * ctx, void *) {
                    if (p) sycl::free(p, *static_cast<const sycl::context *>(ctx));
                });
            eng = sycl_interop::make_engine_with_allocator(q.get_device(), q.get_context(), alloc);
            strm = dnnl::sycl_interop::make_stream(eng, q);
        }

        const uint64_t key = (static_cast<uint64_t>(H) << 32) | static_cast<uint64_t>(L);
        auto it = cache.find(key);
        if (it == cache.end()) {
            SdpaCacheEntry e;
            try {
                using ltype = logical_tensor::layout_type;
                using dt = logical_tensor::data_type;
                using ldims = logical_tensor::dims;
                constexpr int64_t D = 128;
                const ldims qkv_sz = {1, H, L, D};
                const ldims s_sz   = {1, H, L, L};
                const ldims sc_sz  = {1, 1, 1, 1};
                // Try direct transposed output strides [H*L*D, D, H*D, 1] so no post-permute is needed!
                const ldims out_strided = {static_cast<int64_t>(H) * L * D, D, static_cast<int64_t>(H) * D, 1};

                auto build = [&](bool direct_strided) -> bool {
                    size_t id = 1;
                    auto tq = logical_tensor(id++, dt::bf16, qkv_sz, ltype::strided);
                    auto tk = logical_tensor(id++, dt::bf16, qkv_sz, ltype::strided);
                    auto ts = logical_tensor(id++, dt::f32,  s_sz,   ltype::strided);
                    auto bmm1 = op(id++, op::kind::MatMul, "bmm1");
                    bmm1.set_attr<bool>(op::attr::transpose_b, true);
                    bmm1.add_inputs({tq, tk});
                    bmm1.add_outputs({ts});

                    auto tsc = logical_tensor(id++, dt::bf16, sc_sz, ltype::strided);
                    auto tscaled = logical_tensor(id++, dt::f32, s_sz, ltype::strided);
                    auto sdiv = op(id++, op::kind::Divide, "scale_div");
                    sdiv.add_inputs({ts, tsc});
                    sdiv.add_outputs({tscaled});

                    auto tprob = logical_tensor(id++, dt::bf16, s_sz, ltype::strided);
                    auto smax = op(id++, op::kind::SoftMax, "softmax");
                    smax.set_attr<int64_t>(op::attr::axis, -1);
                    smax.set_attr<std::string>(op::attr::mode, "inf_as_zero");
                    smax.add_inputs({tscaled});
                    smax.add_outputs({tprob});

                    auto tv = logical_tensor(id++, dt::bf16, qkv_sz, ltype::strided);
                    auto tout = direct_strided
                        ? logical_tensor(id++, dt::bf16, qkv_sz, out_strided)
                        : logical_tensor(id++, dt::bf16, qkv_sz, ltype::strided);
                    auto bmm2 = op(id++, op::kind::MatMul, "bmm2");
                    bmm2.add_inputs({tprob, tv});
                    bmm2.add_outputs({tout});

                    graph g(eng.get_kind());
                    g.add_op(bmm1);
                    g.add_op(sdiv);
                    g.add_op(smax);
                    g.add_op(bmm2);
                    g.finalize();
                    auto parts = g.get_partitions();
                    if (parts.size() != 1 || !parts[0].is_supported()) return false;

                    e.ins = parts[0].get_input_ports();
                    e.out_lt = parts[0].get_output_ports()[0];
                    e.cp = parts[0].compile(e.ins, {e.out_lt}, eng);
                    e.out_lt = e.cp.query_logical_tensor(e.out_lt.get_id());
                    e.id_q = tq.get_id();
                    e.id_k = tk.get_id();
                    e.id_v = tv.get_id();
                    e.id_sc = tsc.get_id();
                    e.out_strided_ok = direct_strided;
                    return true;
                };

                bool built = build(true);
                if (!built) built = build(false);
                if (built) {
                    e.scale_dev = sycl::malloc_device<bf16>(1, q);
                    bf16 h_sqrt_d = static_cast<bf16>(std::sqrt(128.0f));
                    q.memcpy(e.scale_dev, &h_sqrt_d, sizeof(bf16)).wait();
                    if (!e.out_strided_ok) {
                        e.tmp_out = sycl::malloc_device<bf16>(static_cast<size_t>(H) * L * 128, q);
                    }
                    e.ok = true;
                }
            } catch (...) {
                e.ok = false;
            }
            it = cache.emplace(key, std::move(e)).first;
        }

        if (it->second.ok) {
            auto & e = it->second;
            std::vector<tensor> in_t;
            in_t.reserve(e.ins.size());
            for (const auto & lt : e.ins) {
                void * ptr = nullptr;
                const size_t lid = lt.get_id();
                if (lid == e.id_q) ptr = const_cast<bf16 *>(q_in);
                else if (lid == e.id_k) ptr = const_cast<bf16 *>(k_in);
                else if (lid == e.id_v) ptr = const_cast<bf16 *>(v_in);
                else if (lid == e.id_sc) ptr = e.scale_dev;
                in_t.emplace_back(lt, eng, ptr);
            }
            bf16 * dst_ptr = e.out_strided_ok ? out : e.tmp_out;
            std::vector<tensor> out_vec;
            out_vec.emplace_back(e.out_lt, eng, dst_ptr);
            sycl_interop::execute(e.cp, strm, in_t, out_vec);

            if (!e.out_strided_ok) {
                const int D = 128;
                const int hidden = H * D;
                const size_t total = static_cast<size_t>(H) * L * D;
                const size_t wg = 256;
                const size_t gs = ((total + wg - 1) / wg) * wg;
                const bf16 * src = e.tmp_out;
                q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> ix) {
                    const size_t idx = ix.get_global_id(0);
                    if (idx >= total) return;
                    const int d = static_cast<int>(idx % D);
                    const int l = static_cast<int>((idx / D) % L);
                    const int h = static_cast<int>(idx / (static_cast<size_t>(L) * D));
                    out[static_cast<size_t>(l) * hidden + h * D + d] = src[idx];
                });
            }
            return;
        }
    }
#endif
    // Fallback: custom SYCL XMX joint_matrix FlashAttention
    constexpr int WG_SG = 8;
    constexpr int WG = WG_SG * 16;     // 128 threads
    constexpr int Q_TILE = WG_SG * 8;  // 64 queries per work-group
    constexpr int K_TILE = 32;
    constexpr int D = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const int n_qtiles = (L + Q_TILE - 1) / Q_TILE;
    const int hidden = H * D;
    namespace syclex = sycl::ext::oneapi::experimental;

    q.submit([&](sycl::handler & cgh) {
        sycl::local_accessor<bf16, 1> sq(Q_TILE * D, cgh);             // [64, 128] scaled Q (16 KB)
        sycl::local_accessor<bf16, 1> sk(2 * D * 16, cgh);             // 2 x K^T packed [64][16][2] (8 KB)
        sycl::local_accessor<bf16, 1> sv(2 * 16 * D, cgh);             // 2 x V   packed [8][128][2] (8 KB)
        sycl::local_accessor<float, 1> ss(WG_SG * 8 * K_TILE, cgh);    // scores per sub-group [8][8][32] (8 KB)
        sycl::local_accessor<bf16, 1> sp(WG_SG * 8 * K_TILE, cgh);     // probs  per sub-group [8][8][32] (4 KB)

        cgh.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(H) * n_qtiles * WG, WG),
            syclex::properties{sycl::ext::intel::experimental::grf_size<256>},
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                const auto sg = it.get_sub_group();
                const auto grp = it.get_group();
                const int gi = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int sgi = lid / 16;
                const int lane = lid % 16;

                const int h = gi / n_qtiles;
                const int qt = gi % n_qtiles;
                const int q0 = qt * Q_TILE;

                const bf16 * Qh = q_in + static_cast<size_t>(h) * L * D;
                const bf16 * Kh = k_in + static_cast<size_t>(h) * L * D;
                const bf16 * Vh = v_in + static_cast<size_t>(h) * L * D;

                // Coalesced load of Q tile [64, 128]: each thread loads 1 column (d = lid) across all 64 rows
                for (int r = 0; r < Q_TILE; ++r) {
                    const int qr = q0 + r;
                    sq[r * D + lid] = (qr < L)
                        ? static_cast<bf16>(static_cast<float>(Qh[static_cast<size_t>(qr) * D + lid]) * scale)
                        : bf16(0.0f);
                }

                auto pq = sq.template get_multi_ptr<sycl::access::decorated::no>() + sgi * 8 * D;
                auto pk = sk.template get_multi_ptr<sycl::access::decorated::no>();
                auto pv = sv.template get_multi_ptr<sycl::access::decorated::no>();
                auto pss = ss.template get_multi_ptr<sycl::access::decorated::no>() + sgi * 8 * K_TILE;
                auto psp = sp.template get_multi_ptr<sycl::access::decorated::no>() + sgi * 8 * K_TILE;

                xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> o[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) xmx::joint_matrix_fill(sg, o[j], 0.0f);

                float m[8], lsum[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    m[r] = -INFINITY;
                    lsum[r] = 0.0f;
                }

                sycl::group_barrier(grp);

                for (int k0 = 0; k0 < L; k0 += K_TILE) {
                    const int kn = sycl::min(K_TILE, L - k0);

                    // 100% coalesced load of K and V: thread lid reads column d=lid for each key row!
                    const int dp = lid >> 1;
                    const int par = lid & 1;
                    for (int t = 0; t < 2; ++t) {
                        const int kt0 = k0 + t * 16;
                        const int kbase = t * D * 16;
                        const int vbase = t * 16 * D;
#pragma unroll
                        for (int k = 0; k < 16; ++k) {
                            const int gk = kt0 + k;
                            const bf16 kval = (gk < L) ? Kh[static_cast<size_t>(gk) * D + lid] : bf16(0.0f);
                            const bf16 vval = (gk < L) ? Vh[static_cast<size_t>(gk) * D + lid] : bf16(0.0f);
                            sk[kbase + (dp * 16 + k) * 2 + par] = kval;
                            sv[vbase + ((k >> 1) * D + lid) * 2 + (k & 1)] = vval;
                        }
                    }
                    sycl::group_barrier(grp);

                    // Scores = Q_sg[8, 128] * K_tile[32, 128]^T -> [8, 32]
                    xmx::joint_matrix<sycl::sub_group, float, xmx::use::accumulator, 8, 16> sc0, sc1;
                    xmx::joint_matrix_fill(sg, sc0, 0.0f);
                    xmx::joint_matrix_fill(sg, sc1, 0.0f);
#pragma unroll
                    for (int kk = 0; kk < D; kk += 16) {
                        xmx::joint_matrix<sycl::sub_group, bf16, xmx::use::a, 8, 16, xmx::layout::row_major> ma;
                        xmx::joint_matrix_load(sg, ma, pq + kk, D);
                        xmx::joint_matrix<sycl::sub_group, bf16, xmx::use::b, 16, 16, xmx::layout::ext_intel_packed> mb0, mb1;
                        xmx::joint_matrix_load(sg, mb0, pk + kk * 16, 32);
                        xmx::joint_matrix_load(sg, mb1, pk + D * 16 + kk * 16, 32);
                        xmx::joint_matrix_mad(sg, sc0, ma, mb0, sc0);
                        xmx::joint_matrix_mad(sg, sc1, ma, mb1, sc1);
                    }
                    xmx::joint_matrix_store(sg, sc0, pss, K_TILE, xmx::layout::row_major);
                    xmx::joint_matrix_store(sg, sc1, pss + 16, K_TILE, xmx::layout::row_major);
                    sycl::group_barrier(sg);

                    // Online softmax over 32 keys
                    float alpha[8];
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float s0 = (lane < kn) ? pss[r * K_TILE + lane] : -INFINITY;
                        const float s1 = (lane + 16 < kn) ? pss[r * K_TILE + lane + 16] : -INFINITY;
                        const float rmax = sycl::reduce_over_group(sg, sycl::fmax(s0, s1), sycl::maximum<float>{});
                        const float mn = sycl::fmax(m[r], rmax);
                        const float a = (m[r] == -INFINITY) ? 0.0f : sycl::exp(m[r] - mn);
                        const float p0 = (lane < kn) ? sycl::exp(s0 - mn) : 0.0f;
                        const float p1 = (lane + 16 < kn) ? sycl::exp(s1 - mn) : 0.0f;
                        const float psum = sycl::reduce_over_group(sg, p0 + p1, sycl::plus<float>{});
                        alpha[r] = a;
                        m[r] = mn;
                        lsum[r] = lsum[r] * a + psum;
                        psp[r * K_TILE + lane] = static_cast<bf16>(p0);
                        psp[r * K_TILE + lane + 16] = static_cast<bf16>(p1);
                    }
                    sycl::group_barrier(sg);

                    xmx::joint_matrix<sycl::sub_group, bf16, xmx::use::a, 8, 16, xmx::layout::row_major> mp0, mp1;
                    xmx::joint_matrix_load(sg, mp0, psp, K_TILE);
                    xmx::joint_matrix_load(sg, mp1, psp + 16, K_TILE);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        sycl::ext::intel::experimental::matrix::joint_matrix_apply(
                            sg, o[j], [&](float & v, size_t row, size_t) { v *= alpha[row]; });
                        xmx::joint_matrix<sycl::sub_group, bf16, xmx::use::b, 16, 16, xmx::layout::ext_intel_packed> mv0, mv1;
                        xmx::joint_matrix_load(sg, mv0, pv + j * 16 * 2, D * 2);
                        xmx::joint_matrix_load(sg, mv1, pv + 16 * D + j * 16 * 2, D * 2);
                        xmx::joint_matrix_mad(sg, o[j], mp0, mv0, o[j]);
                        xmx::joint_matrix_mad(sg, o[j], mp1, mv1, o[j]);
                    }
                    sycl::group_barrier(grp);
                }

#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    xmx::joint_matrix_store(sg, o[j], pss, 16, xmx::layout::row_major);
                    sycl::group_barrier(sg);
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int qr = q0 + sgi * 8 + r;
                        if (qr < L) {
                            const float inv_l = (lsum[r] > 0.0f) ? (1.0f / lsum[r]) : 0.0f;
                            out[static_cast<size_t>(qr) * hidden + h * D + j * 16 + lane] =
                                static_cast<bf16>(pss[r * 16 + lane] * inv_l);
                        }
                    }
                    sycl::group_barrier(sg);
                }
            });
    });
}

void gated_residual_add(
    sycl::queue & q,
    bf16 * x_bf16,
    const bf16 * a_bf16,
    const bf16 * b_bf16,
    SegMod gate_mod,
    int M,
    int K) {
    const size_t total = static_cast<size_t>(M) * K;
    const size_t wg = 256;
    const size_t gs = ((total + wg - 1) / wg) * wg;
    q.parallel_for(
        sycl::nd_range<1>(gs, wg),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t idx = it.get_global_id(0);
            if (idx >= total) return;
            const int m = static_cast<int>(idx / K);
            const int k = static_cast<int>(idx % K);
            const float g = static_cast<float>(pick_seg(gate_mod, m)[k]);
            const float v = static_cast<float>(x_bf16[idx]) +
                            g * (static_cast<float>(a_bf16[idx]) + static_cast<float>(b_bf16[idx]));
            x_bf16[idx] = static_cast<bf16>(v);
        });
}

void silu_bf16(sycl::queue & q, const bf16 * in, bf16 * out, int n) {
    const size_t wg = 256;
    const size_t gs = ((static_cast<size_t>(n) + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i >= n) return;
        const float x = static_cast<float>(in[i]);
        out[i] = static_cast<bf16>(x / (1.0f + sycl::exp(-x)));
    });
}

void add_bf16(sycl::queue & q, const bf16 * a, const bf16 * b, bf16 * out, int n) {
    const size_t wg = 256;
    const size_t gs = ((static_cast<size_t>(n) + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i >= n) return;
        out[i] = static_cast<bf16>(static_cast<float>(a[i]) + static_cast<float>(b[i]));
    });
}

void layernorm_adaln_bf16(
    sycl::queue & q,
    const bf16 * x_bf16,
    const bf16 * scale_bf16,
    const bf16 * shift_bf16,
    bf16 * out_bf16,
    int M,
    int K) {
    if (K % 256 != 0 || K > 4096) throw std::runtime_error("layernorm_adaln_bf16: K must be multiple of 256 and <= 4096");
    const int nblk = K / 256;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(M) * 256, 256),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto grp = it.get_group();
            const int m = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const bf16 * xrow = x_bf16 + static_cast<size_t>(m) * K;
            bf16 * orow = out_bf16 + static_cast<size_t>(m) * K;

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

            for (int b = 0; b < nblk; ++b) {
                const int idx = b * 256 + tid;
                const float sc = static_cast<float>(scale_bf16[idx]);
                const float sh = static_cast<float>(shift_bf16[idx]);
                orow[idx] = static_cast<bf16>((1.0f + sc) * (reg[b] * inv_std) + sh);
            }
        });
}

void f32_to_bf16(sycl::queue & q, const float * in, bf16 * out, int n) {
    const size_t wg = 256;
    const size_t gs = ((static_cast<size_t>(n) + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i >= n) return;
        out[i] = static_cast<bf16>(in[i]);
    });
}

void euler_step_f32_bf16(sycl::queue & q, float * state_f32, const bf16 * vel_bf16, float dt, int n) {
    const size_t wg = 256;
    const size_t gs = ((static_cast<size_t>(n) + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i >= n) return;
        state_f32[i] += dt * static_cast<float>(vel_bf16[i]);
    });
}

}  // namespace arcflux
