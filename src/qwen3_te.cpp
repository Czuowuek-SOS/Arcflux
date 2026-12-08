// Quantized GGUF Qwen3-VL-4B Text Encoder (Q8_0, Q6_K, Q4_K, F16, BF16, F32) for ArcFlux.
// GGUF block dequantization layouts follow ggml / ArcAngel (https://github.com/itstxl/arcangel).
#include "qwen3_te.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

namespace arcflux {

namespace {

inline float f16_bits_to_f32_host(uint16_t h) {
    uint32_t sign = (uint32_t(h) & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            f = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(float));
    return out;
}

inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// Host-side single-row dequantizer for token_embd.weight (keeps 394 MiB embedding table off VRAM).
void dequant_row_host(const uint8_t * src, uint32_t type, int cols, bf16 * dst) {
    const auto t = static_cast<GgmlType>(type);
    if (t == GgmlType::F32) {
        const auto * p = reinterpret_cast<const float *>(src);
        for (int i = 0; i < cols; ++i) dst[i] = static_cast<bf16>(p[i]);
    } else if (t == GgmlType::BF16) {
        std::memcpy(dst, src, static_cast<size_t>(cols) * sizeof(bf16));
    } else if (t == GgmlType::F16) {
        const auto * p = reinterpret_cast<const uint16_t *>(src);
        for (int i = 0; i < cols; ++i) dst[i] = static_cast<bf16>(f16_bits_to_f32_host(p[i]));
    } else if (t == GgmlType::Q8_0) {
        const int nb = cols / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = src + static_cast<size_t>(b) * 34;
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float d = f16_bits_to_f32_host(dh);
            const auto * qs = reinterpret_cast<const int8_t *>(blk + 2);
            for (int i = 0; i < 32; ++i) dst[b * 32 + i] = static_cast<bf16>(d * qs[i]);
        }
    } else if (t == GgmlType::Q6_K) {
        const int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = src + static_cast<size_t>(b) * 210;
            const uint8_t * ql = blk;
            const uint8_t * qh = blk + 128;
            const auto * sc = reinterpret_cast<const int8_t *>(blk + 192);
            uint16_t dh;
            std::memcpy(&dh, blk + 208, 2);
            const float d = f16_bits_to_f32_host(dh);
            bf16 * y = dst + b * 256;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int8_t q1 = static_cast<int8_t>((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int8_t q2 = static_cast<int8_t>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int8_t q3 = static_cast<int8_t>((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int8_t q4 = static_cast<int8_t>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l + 0]  = static_cast<bf16>(d * sc[is + 0] * q1);
                    y[l + 32] = static_cast<bf16>(d * sc[is + 2] * q2);
                    y[l + 64] = static_cast<bf16>(d * sc[is + 4] * q3);
                    y[l + 96] = static_cast<bf16>(d * sc[is + 6] * q4);
                }
                y += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
    } else if (t == GgmlType::Q4_K) {
        const int nb = cols / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = src + static_cast<size_t>(b) * 144;
            uint16_t dh, dminh;
            std::memcpy(&dh, blk, 2);
            std::memcpy(&dminh, blk + 2, 2);
            const float d = f16_bits_to_f32_host(dh);
            const float dmin = f16_bits_to_f32_host(dminh);
            const uint8_t * scales = blk + 4;
            const uint8_t * qs = blk + 16;
            bf16 * y = dst + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4(is + 0, scales, sc1, m1);
                get_scale_min_k4(is + 1, scales, sc2, m2);
                const float d1 = d * sc1, mn1 = dmin * m1;
                const float d2 = d * sc2, mn2 = dmin * m2;
                for (int l = 0; l < 32; ++l) {
                    y[j + l]      = static_cast<bf16>(d1 * (qs[l] & 0xF) - mn1);
                    y[j + l + 32] = static_cast<bf16>(d2 * (qs[l] >> 4)  - mn2);
                }
                qs += 32;
                is += 2;
            }
        }
    } else {
        throw std::runtime_error("Qwen3TextEncoder: unsupported token_embd GGUF type");
    }
}

// GPU dequantization kernels: GGUF quantized matrix [rows, cols] -> bf16 [rows, cols].
void dequant_to_bf16_gpu(sycl::queue & q, const uint8_t * src, uint32_t type, bf16 * dst, int rows, int cols) {
    const auto t = static_cast<GgmlType>(type);
    const size_t total = static_cast<size_t>(rows) * cols;
    const size_t wg = 256;

    if (t == GgmlType::BF16) {
        q.memcpy(dst, src, total * sizeof(bf16));
        return;
    }
    if (t == GgmlType::F16) {
        const auto * s16 = reinterpret_cast<const sycl::half *>(src);
        const size_t gs = ((total + wg - 1) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_id(0);
            if (i < total) dst[i] = static_cast<bf16>(static_cast<float>(s16[i]));
        });
        return;
    }
    if (t == GgmlType::F32) {
        const auto * s32 = reinterpret_cast<const float *>(src);
        const size_t gs = ((total + wg - 1) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_id(0);
            if (i < total) dst[i] = static_cast<bf16>(s32[i]);
        });
        return;
    }
    if (t == GgmlType::Q8_0) {
        // 32 elems per block (34 bytes: f16 d + 32 int8)
        const size_t n_blocks = total / 32;
        const size_t gs = ((total + wg - 1) / wg) * wg;
        q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t idx = it.get_global_id(0);
            if (idx >= total) return;
            const size_t b = idx >> 5;
            const int l = static_cast<int>(idx & 31);
            const uint8_t * blk = src + b * 34;
            sycl::half dh;
            std::memcpy(&dh, blk, 2);
            const float d = static_cast<float>(dh);
            const int8_t qv = static_cast<int8_t>(blk[2 + l]);
            dst[idx] = static_cast<bf16>(d * static_cast<float>(qv));
        });
        (void) n_blocks;
        return;
    }
    if (t == GgmlType::Q6_K) {
        // 256 elems per block (210 bytes): 1 work-group of 64 threads per superblock (4 elems/thread)
        const size_t n_blocks = total / 256;
        q.parallel_for(sycl::nd_range<1>(n_blocks * 64, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t b = it.get_group(0);
            const int tid = static_cast<int>(it.get_local_id(0));  // 0..63 -> n_half = tid/32, l = tid%32
            const int nh = tid >> 5;
            const int l = tid & 31;
            const uint8_t * blk = src + b * 210;
            const uint8_t * ql = blk + nh * 64;
            const uint8_t * qh = blk + 128 + nh * 32;
            const int8_t * sc = reinterpret_cast<const int8_t *>(blk + 192) + nh * 8;
            sycl::half dh;
            std::memcpy(&dh, blk + 208, 2);
            const float d = static_cast<float>(dh);
            const int is = l >> 4;
            const int q1 = static_cast<int>((ql[l + 0]  & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l + 0]  >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
            bf16 * y = dst + b * 256 + nh * 128;
            y[l + 0]  = static_cast<bf16>(d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1));
            y[l + 32] = static_cast<bf16>(d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2));
            y[l + 64] = static_cast<bf16>(d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3));
            y[l + 96] = static_cast<bf16>(d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4));
        });
        return;
    }
    if (t == GgmlType::Q4_K) {
        // 256 elems per block (144 bytes): 1 work-group of 128 threads per superblock (2 elems/thread)
        const size_t n_blocks = total / 256;
        q.parallel_for(sycl::nd_range<1>(n_blocks * 128, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const size_t b = it.get_group(0);
            const int tid = static_cast<int>(it.get_local_id(0));  // 0..127 -> grp64 = tid/32, l = tid%32
            const int g64 = tid >> 5;
            const int l = tid & 31;
            const uint8_t * blk = src + b * 144;
            sycl::half dh, dminh;
            std::memcpy(&dh, blk, 2);
            std::memcpy(&dminh, blk + 2, 2);
            const float d = static_cast<float>(dh);
            const float dmin = static_cast<float>(dminh);
            const uint8_t * scales = blk + 4;
            const uint8_t qbyte = blk[16 + g64 * 32 + l];

            uint8_t sc1, m1, sc2, m2;
            const int is = g64 * 2;
            get_scale_min_k4(is + 0, scales, sc1, m1);
            get_scale_min_k4(is + 1, scales, sc2, m2);
            bf16 * y = dst + b * 256 + g64 * 64;
            y[l]      = static_cast<bf16>(d * sc1 * static_cast<float>(qbyte & 0xF) - dmin * m1);
            y[l + 32] = static_cast<bf16>(d * sc2 * static_cast<float>(qbyte >> 4)  - dmin * m2);
        });
        return;
    }
    throw std::runtime_error("Qwen3TextEncoder: unsupported GPU GGUF weight type");
}

// RMSNorm: out[l, d] = bf16(x[l, d] * rsqrt(mean(x^2) + eps) * w[d])
void rmsnorm_bf16(sycl::queue & q, const bf16 * x, const float * w, bf16 * out, int L, int D, float eps) {
    constexpr int WG = 256;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(L) * WG, WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto grp = it.get_group();
            const int l = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const bf16 * xr = x + static_cast<size_t>(l) * D;
            bf16 * orow = out + static_cast<size_t>(l) * D;

            float ss = 0.0f;
            for (int d = tid; d < D; d += WG) {
                const float v = static_cast<float>(xr[d]);
                ss += v * v;
            }
            const float inv = sycl::rsqrt(sycl::reduce_over_group(grp, ss, sycl::plus<float>{}) / static_cast<float>(D) + eps);
            for (int d = tid; d < D; d += WG) {
                orow[d] = static_cast<bf16>(static_cast<float>(xr[d]) * inv * w[d]);
            }
        });
}

// Fused QK-RMSNorm + Neox 1D RoPE (half-rotated: pairs (d, d + 64)) in-place on [L, H*128] / [L, Hkv*128].
void qk_norm_rope_neox_1d(
    sycl::queue & q,
    bf16 * q_buf,
    bf16 * k_buf,
    const float * q_norm,
    const float * k_norm,
    const int32_t * pos_ids,
    int H,
    int Hkv,
    int L,
    float eps,
    float theta) {
    // 64 threads per (token, head) -> each thread handles pair (d, d + 64) of head_dim = 128
    const int total_heads = H + Hkv;
    const size_t n_groups = static_cast<size_t>(L) * total_heads;
    const float log_theta = std::log(theta);
    q.parallel_for(
        sycl::nd_range<1>(n_groups * 64, 64),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto grp = it.get_group();
            const int gi = static_cast<int>(it.get_group(0));
            const int d = static_cast<int>(it.get_local_id(0));  // 0..63
            const int l = gi / total_heads;
            const int h_idx = gi % total_heads;
            const bool is_q = (h_idx < H);
            const int h = is_q ? h_idx : (h_idx - H);

            bf16 * ptr = is_q
                ? (q_buf + (static_cast<size_t>(l) * H + h) * 128)
                : (k_buf + (static_cast<size_t>(l) * Hkv + h) * 128);
            const float * nw = is_q ? q_norm : k_norm;

            const float x0 = static_cast<float>(ptr[d]);
            const float x1 = static_cast<float>(ptr[d + 64]);
            const float ss = sycl::reduce_over_group(grp, x0 * x0 + x1 * x1, sycl::plus<float>{});
            const float inv = sycl::rsqrt(ss * (1.0f / 128.0f) + eps);
            const float y0 = x0 * inv * nw[d];
            const float y1 = x1 * inv * nw[d + 64];

            const float pos = static_cast<float>(pos_ids[l]);
            const float freq = sycl::exp(-log_theta * (static_cast<float>(2 * d) / 128.0f));
            const float ang = pos * freq;
            const float c = sycl::cos(ang);
            const float s = sycl::sin(ang);

            ptr[d]      = static_cast<bf16>(y0 * c - y1 * s);
            ptr[d + 64] = static_cast<bf16>(y1 * c + y0 * s);
        });
}

// Causal GQA prefill attention: Q [L, H*128], K/V [L, Hkv*128] -> Out [L, H*128].
// Supports optional padding mask (mask[k] == 0 masked out for k != q).
void causal_gqa_attn_bf16(
    sycl::queue & q,
    const bf16 * q_buf,
    const bf16 * k_buf,
    const bf16 * v_buf,
    const uint8_t * mask,
    bf16 * out_buf,
    int H,
    int Hkv,
    int L) {
    const int rep = H / Hkv;
    const float scale = 1.0f / std::sqrt(128.0f);
    // 1 sub-group (16 threads) per (query token l, head h): each thread owns 8 dims (d = lane*8 .. lane*8+7)
    const size_t n_groups = static_cast<size_t>(L) * H;
    q.parallel_for(
        sycl::nd_range<1>(n_groups * 16, 16),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg = it.get_sub_group();
            const int gi = static_cast<int>(it.get_group(0));
            const int lane = static_cast<int>(it.get_local_id(0));
            const int qi = gi / H;
            const int h = gi % H;
            const int kvh = h / rep;

            const bf16 * qr = q_buf + (static_cast<size_t>(qi) * H + h) * 128 + lane * 8;
            float qv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) qv[i] = static_cast<float>(qr[i]) * scale;

            float acc[8] = {};
            float m = -INFINITY;
            float lsum = 0.0f;
            const bool q_valid = (mask[qi] != 0);

            for (int ki = 0; ki <= qi; ++ki) {
                if (q_valid && mask[ki] == 0) continue;
                const bf16 * kr = k_buf + (static_cast<size_t>(ki) * Hkv + kvh) * 128 + lane * 8;
                float dot = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) dot += qv[i] * static_cast<float>(kr[i]);
                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>{});

                const float mn = sycl::fmax(m, score);
                const float a = (m == -INFINITY) ? 0.0f : sycl::exp(m - mn);
                const float p = sycl::exp(score - mn);
                lsum = lsum * a + p;
                m = mn;

                const bf16 * vr = v_buf + (static_cast<size_t>(ki) * Hkv + kvh) * 128 + lane * 8;
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[i] = acc[i] * a + p * static_cast<float>(vr[i]);
            }

            const float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
            bf16 * dst = out_buf + (static_cast<size_t>(qi) * H + h) * 128 + lane * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) dst[i] = static_cast<bf16>(acc[i] * inv_l);
        });
}

void swiglu_mul_bf16(sycl::queue & q, const bf16 * gate, const bf16 * up, bf16 * out, int n) {
    const size_t wg = 256;
    const size_t gs = ((static_cast<size_t>(n) + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
        const int i = static_cast<int>(it.get_global_id(0));
        if (i >= n) return;
        const float g = static_cast<float>(gate[i]);
        const float u = static_cast<float>(up[i]);
        out[i] = static_cast<bf16>((g / (1.0f + sycl::exp(-g))) * u);
    });
}

}  // namespace

Qwen3TextEncoder::Qwen3TextEncoder(sycl::queue & q, const std::string & gguf_path, bool all_layers) : q_(q) {
    gguf_ = std::make_unique<GgufFile>(gguf_path);
    const std::string arch = gguf_->get("general.architecture").s;
    auto get_i = [&](const std::string & suffix, int def) {
        const auto * v = gguf_->find(arch + "." + suffix);
        return v ? static_cast<int>(v->as_int()) : def;
    };
    auto get_f = [&](const std::string & suffix, float def) {
        const auto * v = gguf_->find(arch + "." + suffix);
        return v ? static_cast<float>(v->as_float()) : def;
    };

    cfg_.n_layer = get_i("block_count", 36);
    cfg_.n_used_layers = all_layers ? cfg_.n_layer : std::min(32, cfg_.n_layer);
    cfg_.n_embd = get_i("embedding_length", 2560);
    cfg_.n_ff = get_i("feed_forward_length", 9728);
    cfg_.n_head = get_i("attention.head_count", 32);
    cfg_.n_head_kv = get_i("attention.head_count_kv", 8);
    cfg_.head_dim = get_i("attention.key_length", 128);
    cfg_.rms_eps = get_f("attention.layer_norm_rms_epsilon", 1e-6f);
    cfg_.rope_theta = get_f("rope.freq_base", 5000000.0f);

    tok_embd_ = gguf_->tensor("token_embd.weight");
    if (!tok_embd_) throw std::runtime_error("Qwen3TextEncoder: missing token_embd.weight");

    auto upload_f32 = [&](const std::string & name) -> float * {
        const auto * t = gguf_->tensor(name);
        if (!t) throw std::runtime_error("Qwen3TextEncoder: missing " + name);
        const size_t n = static_cast<size_t>(t->n_elements());
        auto * p = sycl::malloc_device<float>(n, q_);
        owned_ptrs_.push_back(p);
        weight_bytes_ += n * sizeof(float);
        if (static_cast<GgmlType>(t->type) == GgmlType::F32) {
            q_.memcpy(p, t->data, t->n_bytes).wait();
        } else {
            std::vector<bf16> tmp_bf(n);
            dequant_row_host(t->data, t->type, static_cast<int>(n), tmp_bf.data());
            std::vector<float> tmp_f(n);
            for (size_t i = 0; i < n; ++i) tmp_f[i] = static_cast<float>(tmp_bf[i]);
            q_.memcpy(p, tmp_f.data(), n * sizeof(float)).wait();
        }
        return p;
    };

    auto upload_w = [&](const std::string & name) -> DevTensor {
        const auto * t = gguf_->tensor(name);
        if (!t) throw std::runtime_error("Qwen3TextEncoder: missing " + name);
        DevTensor dt;
        dt.type = t->type;
        dt.cols = static_cast<int>(t->ne[0]);
        dt.rows = static_cast<int>(t->ne[1]);
        dt.ptr = sycl::malloc_device<uint8_t>(t->n_bytes, q_);
        owned_ptrs_.push_back(dt.ptr);
        weight_bytes_ += t->n_bytes;
        q_.memcpy(dt.ptr, t->data, t->n_bytes).wait();
        gguf_->release(t->data, t->n_bytes);
        dequant_cap_ = std::max(dequant_cap_, static_cast<size_t>(dt.rows) * dt.cols);
        return dt;
    };

    layers_.resize(cfg_.n_used_layers);
    for (int l = 0; l < cfg_.n_used_layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto & L = layers_[l];
        L.attn_norm = upload_f32(p + "attn_norm.weight");
        L.ffn_norm  = upload_f32(p + "ffn_norm.weight");
        L.q_norm    = upload_f32(p + "attn_q_norm.weight");
        L.k_norm    = upload_f32(p + "attn_k_norm.weight");
        L.wq     = upload_w(p + "attn_q.weight");
        L.wk     = upload_w(p + "attn_k.weight");
        L.wv     = upload_w(p + "attn_v.weight");
        L.wo     = upload_w(p + "attn_output.weight");
        L.w_gate = upload_w(p + "ffn_gate.weight");
        L.w_up   = upload_w(p + "ffn_up.weight");
        L.w_down = upload_w(p + "ffn_down.weight");
    }

    dequant_buf_ = sycl::malloc_device<bf16>(dequant_cap_, q_);
    owned_ptrs_.push_back(dequant_buf_);
}

Qwen3TextEncoder::~Qwen3TextEncoder() {
    for (void * p : owned_ptrs_) sycl::free(p, q_);
}

void Qwen3TextEncoder::dequant_and_gemm(const bf16 * x_bf16, const DevTensor & w, bf16 * out_bf16, int L) {
    dequant_to_bf16_gpu(q_, w.ptr, w.type, dequant_buf_, w.rows, w.cols);
    bf16_gemm(q_, x_bf16, dequant_buf_, out_bf16, L, w.rows, w.cols);
}

void Qwen3TextEncoder::lookup_embeddings_host(const std::vector<int32_t> & token_ids, std::vector<bf16> & out) {
    const int L = static_cast<int>(token_ids.size());
    const int D = cfg_.n_embd;
    const auto * ti = type_info(tok_embd_->type);
    if (!ti) throw std::runtime_error("Qwen3TextEncoder: unknown token_embd type");
    const size_t row_bytes = (static_cast<size_t>(D) / ti->block_elems) * ti->block_bytes;
    out.resize(static_cast<size_t>(L) * D);
    for (int i = 0; i < L; ++i) {
        const int32_t tid = token_ids[i];
        if (tid < 0 || tid >= tok_embd_->ne[1]) throw std::runtime_error("Qwen3TextEncoder: token id out of range");
        dequant_row_host(tok_embd_->data + static_cast<size_t>(tid) * row_bytes, tok_embd_->type, D, out.data() + static_cast<size_t>(i) * D);
    }
}

std::vector<bf16> Qwen3TextEncoder::encode(
    const std::vector<int32_t> & token_ids,
    const std::vector<uint8_t> * attention_mask,
    const std::vector<int32_t> * position_ids) {
    const int L = static_cast<int>(token_ids.size());
    const int D = cfg_.n_embd;
    const int FF = cfg_.n_ff;
    const int Q_DIM = cfg_.n_head * cfg_.head_dim;
    const int KV_DIM = cfg_.n_head_kv * cfg_.head_dim;

    std::vector<bf16> h_emb;
    lookup_embeddings_host(token_ids, h_emb);

    std::vector<uint8_t> h_mask(L, 1);
    if (attention_mask && static_cast<int>(attention_mask->size()) == L) h_mask = *attention_mask;
    std::vector<int32_t> h_pos(L);
    if (position_ids && static_cast<int>(position_ids->size()) == L) {
        h_pos = *position_ids;
    } else {
        int c = 0;
        for (int i = 0; i < L; ++i) h_pos[i] = h_mask[i] ? c++ : 1;
    }

    auto * d_x     = sycl::malloc_device<bf16>(static_cast<size_t>(L) * D, q_);
    auto * d_norm  = sycl::malloc_device<bf16>(static_cast<size_t>(L) * D, q_);
    auto * d_q     = sycl::malloc_device<bf16>(static_cast<size_t>(L) * Q_DIM, q_);
    auto * d_k     = sycl::malloc_device<bf16>(static_cast<size_t>(L) * KV_DIM, q_);
    auto * d_v     = sycl::malloc_device<bf16>(static_cast<size_t>(L) * KV_DIM, q_);
    auto * d_att   = sycl::malloc_device<bf16>(static_cast<size_t>(L) * Q_DIM, q_);
    auto * d_proj  = sycl::malloc_device<bf16>(static_cast<size_t>(L) * D, q_);
    auto * d_gate  = sycl::malloc_device<bf16>(static_cast<size_t>(L) * FF, q_);
    auto * d_up    = sycl::malloc_device<bf16>(static_cast<size_t>(L) * FF, q_);
    auto * d_mask  = sycl::malloc_device<uint8_t>(L, q_);
    auto * d_pos   = sycl::malloc_device<int32_t>(L, q_);

    q_.memcpy(d_x, h_emb.data(), h_emb.size() * sizeof(bf16));
    q_.memcpy(d_mask, h_mask.data(), L * sizeof(uint8_t));
    q_.memcpy(d_pos, h_pos.data(), L * sizeof(int32_t)).wait();

    // Output buffer: [L, 8 * 2560 = 20480] bf16
    std::vector<bf16> out(static_cast<size_t>(L) * 8 * D);
    std::vector<bf16> h_layer(static_cast<size_t>(L) * D);

    for (int l = 0; l < cfg_.n_used_layers; ++l) {
        const auto & lw = layers_[l];

        // Attention block
        rmsnorm_bf16(q_, d_x, lw.attn_norm, d_norm, L, D, cfg_.rms_eps);
        dequant_and_gemm(d_norm, lw.wq, d_q, L);
        dequant_and_gemm(d_norm, lw.wk, d_k, L);
        dequant_and_gemm(d_norm, lw.wv, d_v, L);
        qk_norm_rope_neox_1d(q_, d_q, d_k, lw.q_norm, lw.k_norm, d_pos, cfg_.n_head, cfg_.n_head_kv, L, cfg_.rms_eps, cfg_.rope_theta);
        causal_gqa_attn_bf16(q_, d_q, d_k, d_v, d_mask, d_att, cfg_.n_head, cfg_.n_head_kv, L);
        dequant_and_gemm(d_att, lw.wo, d_proj, L);
        add_bf16(q_, d_x, d_proj, d_x, L * D);

        // MLP block
        rmsnorm_bf16(q_, d_x, lw.ffn_norm, d_norm, L, D, cfg_.rms_eps);
        dequant_and_gemm(d_norm, lw.w_gate, d_gate, L);
        dequant_and_gemm(d_norm, lw.w_up, d_up, L);
        swiglu_mul_bf16(q_, d_gate, d_up, d_gate, L * FF);
        dequant_and_gemm(d_gate, lw.w_down, d_proj, L);
        add_bf16(q_, d_x, d_proj, d_x, L * D);

        // Extract hidden_states[4, 8, 12, 16, 20, 24, 28, 32] -> after layers 3, 7, 11, 15, 19, 23, 27, 31
        if ((l + 1) % 4 == 0) {
            const int slot = (l + 1) / 4 - 1;  // 0..7
            q_.memcpy(h_layer.data(), d_x, h_layer.size() * sizeof(bf16)).wait();
            for (int tok = 0; tok < L; ++tok) {
                std::memcpy(
                    out.data() + (static_cast<size_t>(tok) * 8 + slot) * D,
                    h_layer.data() + static_cast<size_t>(tok) * D,
                    static_cast<size_t>(D) * sizeof(bf16));
            }
        }
    }

    sycl::free(d_x, q_); sycl::free(d_norm, q_);
    sycl::free(d_q, q_); sycl::free(d_k, q_); sycl::free(d_v, q_);
    sycl::free(d_att, q_); sycl::free(d_proj, q_);
    sycl::free(d_gate, q_); sycl::free(d_up, q_);
    sycl::free(d_mask, q_); sycl::free(d_pos, q_);
    return out;
}

std::vector<bf16> Qwen3TextEncoder::encode_last_hidden(
    const std::vector<int32_t> & token_ids,
    const std::vector<uint8_t> * attention_mask,
    bool drop_system_turn) {
    const int L = static_cast<int>(token_ids.size());
    if (L <= 0) return {};

    const int D = cfg_.n_embd;
    const int FF = cfg_.n_ff;
    const int Q_DIM = cfg_.n_head * cfg_.head_dim;
    const int KV_DIM = cfg_.n_head_kv * cfg_.head_dim;

    std::vector<bf16> h_emb;
    lookup_embeddings_host(token_ids, h_emb);

    std::vector<uint8_t> h_mask(L, 1);
    if (attention_mask && static_cast<int>(attention_mask->size()) == L) {
        h_mask = *attention_mask;
    }

    std::vector<int32_t> h_pos(L);
    int c = 0;
    for (int i = 0; i < L; ++i) h_pos[i] = h_mask[i] ? c++ : 1;

    auto * d_x     = sycl::malloc_device<bf16>(static_cast<size_t>(L) * D, q_);
    auto * d_norm  = sycl::malloc_device<bf16>(static_cast<size_t>(L) * D, q_);
    auto * d_q     = sycl::malloc_device<bf16>(static_cast<size_t>(L) * Q_DIM, q_);
    auto * d_k     = sycl::malloc_device<bf16>(static_cast<size_t>(L) * KV_DIM, q_);
    auto * d_v     = sycl::malloc_device<bf16>(static_cast<size_t>(L) * KV_DIM, q_);
    auto * d_att   = sycl::malloc_device<bf16>(static_cast<size_t>(L) * Q_DIM, q_);
    auto * d_proj  = sycl::malloc_device<bf16>(static_cast<size_t>(L) * D, q_);
    auto * d_gate  = sycl::malloc_device<bf16>(static_cast<size_t>(L) * FF, q_);
    auto * d_up    = sycl::malloc_device<bf16>(static_cast<size_t>(L) * FF, q_);
    auto * d_mask  = sycl::malloc_device<uint8_t>(L, q_);
    auto * d_pos   = sycl::malloc_device<int32_t>(L, q_);

    q_.memcpy(d_x, h_emb.data(), h_emb.size() * sizeof(bf16));
    q_.memcpy(d_mask, h_mask.data(), L * sizeof(uint8_t));
    q_.memcpy(d_pos, h_pos.data(), L * sizeof(int32_t)).wait();

    for (int l = 0; l < cfg_.n_used_layers; ++l) {
        const auto & lw = layers_[l];
        rmsnorm_bf16(q_, d_x, lw.attn_norm, d_norm, L, D, cfg_.rms_eps);
        dequant_and_gemm(d_norm, lw.wq, d_q, L);
        dequant_and_gemm(d_norm, lw.wk, d_k, L);
        dequant_and_gemm(d_norm, lw.wv, d_v, L);
        qk_norm_rope_neox_1d(q_, d_q, d_k, lw.q_norm, lw.k_norm, d_pos, cfg_.n_head, cfg_.n_head_kv, L, cfg_.rms_eps, cfg_.rope_theta);
        causal_gqa_attn_bf16(q_, d_q, d_k, d_v, d_mask, d_att, cfg_.n_head, cfg_.n_head_kv, L);
        dequant_and_gemm(d_att, lw.wo, d_proj, L);
        add_bf16(q_, d_x, d_proj, d_x, L * D);

        rmsnorm_bf16(q_, d_x, lw.ffn_norm, d_norm, L, D, cfg_.rms_eps);
        dequant_and_gemm(d_norm, lw.w_gate, d_gate, L);
        dequant_and_gemm(d_norm, lw.w_up, d_up, L);
        swiglu_mul_bf16(q_, d_gate, d_up, d_gate, L * FF);
        dequant_and_gemm(d_gate, lw.w_down, d_proj, L);
        add_bf16(q_, d_x, d_proj, d_x, L * D);
    }

    std::vector<bf16> h_all(static_cast<size_t>(L) * D);
    q_.memcpy(h_all.data(), d_x, h_all.size() * sizeof(bf16)).wait();

    sycl::free(d_x, q_); sycl::free(d_norm, q_);
    sycl::free(d_q, q_); sycl::free(d_k, q_); sycl::free(d_v, q_);
    sycl::free(d_att, q_); sycl::free(d_proj, q_);
    sycl::free(d_gate, q_); sycl::free(d_up, q_);
    sycl::free(d_mask, q_); sycl::free(d_pos, q_);

    int start_tok = 0;
    if (drop_system_turn) {
        int seen = 0;
        for (int i = 0; i < L; ++i) {
            if (token_ids[i] == 151644) {  // <|im_start|>
                ++seen;
                if (seen == 2) {
                    start_tok = i;
                    break;
                }
            }
        }
    }
    if (start_tok == 0) return h_all;
    return std::vector<bf16>(h_all.begin() + static_cast<size_t>(start_tok) * D, h_all.end());
}

}  // namespace arcflux
