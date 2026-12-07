// Native SYCL / oneMKL BF16 AutoEncoder (VAE Decoder) for FLUX.3 Image Klein.
#include "vae.h"
#include "safetensors_mmap.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace arcflux {

namespace {

// GroupNorm (32 groups, eps=1e-6) + optional SiLU on NHWC [H * W, C] bf16.
void groupnorm_nhwc(
    sycl::queue & q,
    const bf16 * in,
    const float * w,
    const float * b,
    bf16 * out,
    int HW,
    int C,
    bool apply_silu) {
    constexpr int G = 32;
    const int g_size = C / G;
    constexpr int WG = 256;

    // 1 work-group per group (32 WGs)
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(G) * WG, WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto grp = it.get_group();
            const int g = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const int c0 = g * g_size;
            const size_t n_elems = static_cast<size_t>(HW) * g_size;

            float sum = 0.0f;
            for (size_t i = tid; i < n_elems; i += WG) {
                const int hw = static_cast<int>(i / g_size);
                const int c = c0 + static_cast<int>(i % g_size);
                sum += static_cast<float>(in[static_cast<size_t>(hw) * C + c]);
            }
            const float mean = sycl::reduce_over_group(grp, sum, sycl::plus<float>{}) / static_cast<float>(n_elems);

            float var_sum = 0.0f;
            for (size_t i = tid; i < n_elems; i += WG) {
                const int hw = static_cast<int>(i / g_size);
                const int c = c0 + static_cast<int>(i % g_size);
                const float d = static_cast<float>(in[static_cast<size_t>(hw) * C + c]) - mean;
                var_sum += d * d;
            }
            const float inv_std = sycl::rsqrt(
                sycl::reduce_over_group(grp, var_sum, sycl::plus<float>{}) / static_cast<float>(n_elems) + 1e-6f);

            for (size_t i = tid; i < n_elems; i += WG) {
                const int hw = static_cast<int>(i / g_size);
                const int c = c0 + static_cast<int>(i % g_size);
                const size_t idx = static_cast<size_t>(hw) * C + c;
                float v = (static_cast<float>(in[idx]) - mean) * inv_std * w[c] + b[c];
                if (apply_silu) v = v / (1.0f + sycl::exp(-v));
                out[idx] = static_cast<bf16>(v);
            }
        });
}

void add_bias_nhwc(sycl::queue & q, bf16 * x, const bf16 * bias, int HW, int C) {
    const size_t total = static_cast<size_t>(HW) * C;
    const size_t wg = 256;
    const size_t gs = ((total + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const int c = static_cast<int>(idx % C);
        x[idx] = static_cast<bf16>(static_cast<float>(x[idx]) + static_cast<float>(bias[c]));
    });
}

// Tiled im2col 3x3 (pad=1, stride=1) for rows [y0, y0 + strip_h) of NHWC [H, W, C_in].
// Output layout: [strip_h * W, C_in * 9] where col = c * 9 + ky * 3 + kx (matches OIHW weights directly!).
void im2col_3x3_strip(
    sycl::queue & q,
    const bf16 * in,
    bf16 * col,
    int H,
    int W,
    int C_in,
    int y0,
    int strip_h) {
    const int K = C_in * 9;
    const size_t total = static_cast<size_t>(strip_h) * W * K;
    const size_t wg = 256;
    const size_t gs = ((total + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const int k_idx = static_cast<int>(idx % K);
        const size_t pix = idx / K;
        const int sy = static_cast<int>(pix / W);
        const int x = static_cast<int>(pix % W);
        const int y = y0 + sy;

        const int c = k_idx / 9;
        const int kk = k_idx % 9;
        const int ky = kk / 3 - 1;
        const int kx = kk % 3 - 1;
        const int iy = y + ky;
        const int ix = x + kx;

        if (iy >= 0 && iy < H && ix >= 0 && ix < W) {
            col[idx] = in[(static_cast<size_t>(iy) * W + ix) * C_in + c];
        } else {
            col[idx] = bf16(0.0f);
        }
    });
}

// Tiled im2col 3x3 (stride=2, asymmetric pad right=1 bottom=1) for output rows [oy0, oy0 + strip_h).
// Matches FLUX AE Downsample: F.pad(x, (0, 1, 0, 1)) -> conv2d(stride=2, padding=0).
void im2col_3x3_stride2_strip(
    sycl::queue & q,
    const bf16 * in,
    bf16 * col,
    int H_in,
    int W_in,
    int C_in,
    int oy0,
    int strip_h) {
    const int W_out = W_in / 2;
    const int K = C_in * 9;
    const size_t total = static_cast<size_t>(strip_h) * W_out * K;
    const size_t wg = 256;
    const size_t gs = ((total + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const int k_idx = static_cast<int>(idx % K);
        const size_t pix = idx / K;
        const int sy = static_cast<int>(pix / W_out);
        const int ox = static_cast<int>(pix % W_out);
        const int oy = oy0 + sy;

        const int c = k_idx / 9;
        const int kk = k_idx % 9;
        const int ky = kk / 3;
        const int kx = kk % 3;
        const int iy = oy * 2 + ky;
        const int ix = ox * 2 + kx;

        if (iy < H_in && ix < W_in) {
            col[idx] = in[(static_cast<size_t>(iy) * W_in + ix) * C_in + c];
        } else {
            col[idx] = bf16(0.0f);
        }
    });
}

// Nearest-neighbor 2x upsample on NHWC [H, W, C] -> [2*H, 2*W, C].
void upsample_2x_nhwc(sycl::queue & q, const bf16 * in, bf16 * out, int H, int W, int C) {
    const int H2 = H * 2, W2 = W * 2;
    const size_t total = static_cast<size_t>(H2) * W2 * C;
    const size_t wg = 256;
    const size_t gs = ((total + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const int c = static_cast<int>(idx % C);
        const size_t pix = idx / C;
        const int y = static_cast<int>(pix / W2);
        const int x = static_cast<int>(pix % W2);
        out[idx] = in[(static_cast<size_t>(y >> 1) * W + (x >> 1)) * C + c];
    });
}

// Row-wise scaled softmax on [M, L] bf16 (in-place, scale = 1/sqrt(512)).
void row_softmax_scaled_bf16(sycl::queue & q, bf16 * mat, int M, int L, float scale) {
    constexpr int WG = 256;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto grp = it.get_group();
            const int m = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            bf16 * row = mat + static_cast<size_t>(m) * L;

            float lmax = -INFINITY;
            for (int l = tid; l < L; l += WG) {
                lmax = sycl::fmax(lmax, static_cast<float>(row[l]) * scale);
            }
            const float rmax = sycl::reduce_over_group(grp, lmax, sycl::maximum<float>{});

            float lsum = 0.0f;
            for (int l = tid; l < L; l += WG) {
                const float e = sycl::exp(static_cast<float>(row[l]) * scale - rmax);
                row[l] = static_cast<bf16>(e);
                lsum += e;
            }
            const float inv = 1.0f / sycl::reduce_over_group(grp, lsum, sycl::plus<float>{});
            for (int l = tid; l < L; l += WG) {
                row[l] = static_cast<bf16>(static_cast<float>(row[l]) * inv);
            }
        });
}

// Transpose [L, C] -> [C, L] bf16 (for mid_attn V^T so bf16_gemm computes P[M, L] * V[L, C]).
void transpose_bf16(sycl::queue & q, const bf16 * in, bf16 * out, int rows, int cols) {
    const size_t total = static_cast<size_t>(rows) * cols;
    const size_t wg = 256;
    const size_t gs = ((total + wg - 1) / wg) * wg;
    q.parallel_for(sycl::nd_range<1>(gs, wg), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const int r = static_cast<int>(idx / cols);
        const int c = static_cast<int>(idx % cols);
        out[static_cast<size_t>(c) * rows + r] = in[idx];
    });
}

}  // namespace

Flux3VaeDecoder::Flux3VaeDecoder(sycl::queue & q, const std::string & ae_safetensors_path) : q_(q) {
    SafeTensorsFile sf(ae_safetensors_path);

    auto load_f32_host = [&](const std::string & name) {
        const auto & tv = sf.get(name);
        std::vector<float> out(static_cast<size_t>(tv.n_elements()));
        if (tv.dtype == DType::F32) {
            std::memcpy(out.data(), tv.data, tv.n_bytes);
        } else if (tv.dtype == DType::BF16) {
            const auto * p = reinterpret_cast<const bf16 *>(tv.data);
            for (size_t i = 0; i < out.size(); ++i) out[i] = static_cast<float>(p[i]);
        } else {
            throw std::runtime_error("VAE: unexpected dtype for " + name);
        }
        return out;
    };

    bn_mean_ = load_f32_host("bn.running_mean");
    auto bn_var = load_f32_host("bn.running_var");
    bn_std_.resize(bn_var.size());
    for (size_t i = 0; i < bn_var.size(); ++i) bn_std_[i] = std::sqrt(bn_var[i] + 1e-4f);

    auto upload_bf16 = [&](const std::string & name) -> bf16 * {
        auto h = load_f32_host(name);
        std::vector<bf16> hbf(h.size());
        for (size_t i = 0; i < h.size(); ++i) hbf[i] = static_cast<bf16>(h[i]);
        auto * p = sycl::malloc_device<bf16>(hbf.size(), q_);
        owned_ptrs_.push_back(p);
        weight_bytes_ += hbf.size() * sizeof(bf16);
        q_.memcpy(p, hbf.data(), hbf.size() * sizeof(bf16)).wait();
        return p;
    };

    auto upload_f32 = [&](const std::string & name) -> float * {
        auto h = load_f32_host(name);
        auto * p = sycl::malloc_device<float>(h.size(), q_);
        owned_ptrs_.push_back(p);
        weight_bytes_ += h.size() * sizeof(float);
        q_.memcpy(p, h.data(), h.size() * sizeof(float)).wait();
        return p;
    };

    auto load_conv = [&](const std::string & pref) -> ConvW {
        const auto & tv = sf.get(pref + ".weight");
        ConvW cw;
        cw.c_out = static_cast<int>(tv.shape[0]);
        cw.c_in = static_cast<int>(tv.shape[1]);
        cw.k = static_cast<int>(tv.shape[2]);
        cw.w = upload_bf16(pref + ".weight");
        cw.b = upload_bf16(pref + ".bias");
        return cw;
    };

    auto load_norm = [&](const std::string & pref) -> NormW {
        const auto & tv = sf.get(pref + ".weight");
        NormW nw;
        nw.c = static_cast<int>(tv.shape[0]);
        nw.w = upload_f32(pref + ".weight");
        nw.b = upload_f32(pref + ".bias");
        return nw;
    };

    auto load_resblock = [&](const std::string & pref) -> ResBlockW {
        ResBlockW rb;
        rb.norm1 = load_norm(pref + ".norm1");
        rb.norm2 = load_norm(pref + ".norm2");
        rb.conv1 = load_conv(pref + ".conv1");
        rb.conv2 = load_conv(pref + ".conv2");
        if (sf.find(pref + ".nin_shortcut.weight")) {
            rb.has_shortcut = true;
            rb.shortcut = load_conv(pref + ".nin_shortcut");
        }
        return rb;
    };

    post_quant_conv_ = load_conv("decoder.post_quant_conv");
    conv_in_ = load_conv("decoder.conv_in");
    mid_b1_ = load_resblock("decoder.mid.block_1");
    mid_b2_ = load_resblock("decoder.mid.block_2");
    mid_attn_.norm = load_norm("decoder.mid.attn_1.norm");
    mid_attn_.q = load_conv("decoder.mid.attn_1.q");
    mid_attn_.k = load_conv("decoder.mid.attn_1.k");
    mid_attn_.v = load_conv("decoder.mid.attn_1.v");
    mid_attn_.proj_out = load_conv("decoder.mid.attn_1.proj_out");

    for (int lvl = 0; lvl < 4; ++lvl) {
        const std::string lp = "decoder.up." + std::to_string(lvl);
        for (int b = 0; b < 3; ++b) {
            up_[lvl].blocks[b] = load_resblock(lp + ".block." + std::to_string(b));
        }
        if (sf.find(lp + ".upsample.conv.weight")) {
            up_[lvl].has_upsample = true;
            up_[lvl].upsample_conv = load_conv(lp + ".upsample.conv");
        }
    }

    norm_out_ = load_norm("decoder.norm_out");
    conv_out_ = load_conv("decoder.conv_out");
}

Flux3VaeDecoder::~Flux3VaeDecoder() {
    for (void * p : owned_ptrs_) sycl::free(p, q_);
}

void Flux3VaeDecoder::conv2d_nhwc(
    const ConvW & cw,
    const bf16 * in,
    bf16 * out,
    int H,
    int W,
    bf16 * im2col_buf,
    int max_strip_rows) {
    const int HW = H * W;
    if (cw.k == 1) {
        bf16_gemm(q_, in, cw.w, out, HW, cw.c_out, cw.c_in);
        add_bias_nhwc(q_, out, cw.b, HW, cw.c_out);
        return;
    }
    // 3x3 conv via tiled im2col strips + oneMKL BF16 XMX GEMM
    const int K = cw.c_in * 9;
    const int strip_h = std::max(1, std::min(H, max_strip_rows));
    for (int y0 = 0; y0 < H; y0 += strip_h) {
        const int sh = std::min(strip_h, H - y0);
        im2col_3x3_strip(q_, in, im2col_buf, H, W, cw.c_in, y0, sh);
        bf16 * out_strip = out + static_cast<size_t>(y0) * W * cw.c_out;
        bf16_gemm(q_, im2col_buf, cw.w, out_strip, sh * W, cw.c_out, K);
        add_bias_nhwc(q_, out_strip, cw.b, sh * W, cw.c_out);
    }
}

void Flux3VaeDecoder::run_resblock(
    const ResBlockW & rb,
    const bf16 * in,
    bf16 * out,
    bf16 * tmp,
    int H,
    int W,
    bf16 * im2col_buf,
    int max_strip_rows) {
    const int HW = H * W;
    // h = conv1(silu(norm1(in)))
    groupnorm_nhwc(q_, in, rb.norm1.w, rb.norm1.b, tmp, HW, rb.norm1.c, true);
    conv2d_nhwc(rb.conv1, tmp, out, H, W, im2col_buf, max_strip_rows);
    // h = conv2(silu(norm2(h)))
    groupnorm_nhwc(q_, out, rb.norm2.w, rb.norm2.b, tmp, HW, rb.norm2.c, true);
    conv2d_nhwc(rb.conv2, tmp, out, H, W, im2col_buf, max_strip_rows);
    // residual
    if (rb.has_shortcut) {
        conv2d_nhwc(rb.shortcut, in, tmp, H, W, im2col_buf, max_strip_rows);
        add_bf16(q_, out, tmp, out, HW * rb.conv2.c_out);
    } else {
        add_bf16(q_, out, in, out, HW * rb.conv2.c_out);
    }
}

void Flux3VaeDecoder::run_mid_attn(const bf16 * in, bf16 * out, bf16 * tmp, int H, int W) {
    const int L = H * W;
    constexpr int C = 512;
    groupnorm_nhwc(q_, in, mid_attn_.norm.w, mid_attn_.norm.b, tmp, L, C, false);

    auto * dq  = sycl::malloc_device<bf16>(static_cast<size_t>(L) * C, q_);
    auto * dk  = sycl::malloc_device<bf16>(static_cast<size_t>(L) * C, q_);
    auto * dv  = sycl::malloc_device<bf16>(static_cast<size_t>(L) * C, q_);
    auto * dvt = sycl::malloc_device<bf16>(static_cast<size_t>(L) * C, q_);
    auto * datt = sycl::malloc_device<bf16>(static_cast<size_t>(L) * C, q_);

    conv2d_nhwc(mid_attn_.q, tmp, dq, H, W, nullptr, 1);
    conv2d_nhwc(mid_attn_.k, tmp, dk, H, W, nullptr, 1);
    conv2d_nhwc(mid_attn_.v, tmp, dv, H, W, nullptr, 1);
    transpose_bf16(q_, dv, dvt, L, C);

    // Tiled XMX self-attention in strips of 512 queries (uses only ~16-32 MiB score buffer!)
    const int Q_STRIP = std::min(L, 512);
    auto * dscores = sycl::malloc_device<bf16>(static_cast<size_t>(Q_STRIP) * L, q_);
    const float scale = 1.0f / std::sqrt(static_cast<float>(C));

    for (int q0 = 0; q0 < L; q0 += Q_STRIP) {
        const int qn = std::min(Q_STRIP, L - q0);
        bf16_gemm(q_, dq + static_cast<size_t>(q0) * C, dk, dscores, qn, L, C);
        row_softmax_scaled_bf16(q_, dscores, qn, L, scale);
        bf16_gemm(q_, dscores, dvt, datt + static_cast<size_t>(q0) * C, qn, C, L);
    }

    conv2d_nhwc(mid_attn_.proj_out, datt, out, H, W, nullptr, 1);
    add_bf16(q_, out, in, out, L * C);

    q_.wait();
    sycl::free(dscores, q_);
    sycl::free(dq, q_); sycl::free(dk, q_); sycl::free(dv, q_); sycl::free(dvt, q_); sycl::free(datt, q_);
}

std::vector<uint8_t> Flux3VaeDecoder::decode_to_rgb(const float * latents_f32, int h_lat, int w_lat) {
    // 1. Unscale by BN stats (FP32) and unpatchify [h_lat, w_lat, 128] -> NHWC [2*h_lat, 2*w_lat, 32] bf16
    const int H0 = 2 * h_lat;
    const int W0 = 2 * w_lat;
    constexpr int E = 32;
    std::vector<bf16> h_z(static_cast<size_t>(H0) * W0 * E);
    for (int y = 0; y < h_lat; ++y) {
        for (int x = 0; x < w_lat; ++x) {
            const float * tok = latents_f32 + (static_cast<size_t>(y) * w_lat + x) * 128;
            for (int e = 0; e < E; ++e) {
                for (int py = 0; py < 2; ++py) {
                    for (int px = 0; px < 2; ++px) {
                        const int c = (e * 2 + py) * 2 + px;
                        const float v = tok[c] * bn_std_[c] + bn_mean_[c];
                        h_z[(static_cast<size_t>(2 * y + py) * W0 + (2 * x + px)) * E + e] = static_cast<bf16>(v);
                    }
                }
            }
        }
    }

    // Peak feature map size is after up.1.upsample: full resolution (16*h_lat x 16*w_lat) with 256 channels!
    const int H_out = 16 * h_lat;
    const int W_out = 16 * w_lat;
    const size_t max_feat = static_cast<size_t>(H_out) * W_out * 256;

    // Bounded im2col buffer: ~32 MiB cap (16M bf16) for generous resident VRAM headroom
    constexpr size_t IM2COL_CAP = 16ULL * 1024 * 1024;
    auto * buf_a = sycl::malloc_device<bf16>(max_feat, q_);
    auto * buf_b = sycl::malloc_device<bf16>(max_feat, q_);
    auto * buf_tmp = sycl::malloc_device<bf16>(max_feat, q_);
    auto * im2col_buf = sycl::malloc_device<bf16>(IM2COL_CAP, q_);

    auto strip_rows = [&](int W, int C_in) {
        const size_t per_row = static_cast<size_t>(W) * C_in * 9;
        return static_cast<int>(std::max<size_t>(1, IM2COL_CAP / per_row));
    };

    q_.memcpy(buf_a, h_z.data(), h_z.size() * sizeof(bf16)).wait();

    int H = H0, W = W0;
    // post_quant_conv (1x1: 32->32) -> conv_in (3x3: 32->512)
    conv2d_nhwc(post_quant_conv_, buf_a, buf_b, H, W, im2col_buf, strip_rows(W, 32));
    conv2d_nhwc(conv_in_, buf_b, buf_a, H, W, im2col_buf, strip_rows(W, 32));

    // mid: block_1 -> attn_1 -> block_2
    run_resblock(mid_b1_, buf_a, buf_b, buf_tmp, H, W, im2col_buf, strip_rows(W, 512));
    run_mid_attn(buf_b, buf_a, buf_tmp, H, W);
    run_resblock(mid_b2_, buf_a, buf_b, buf_tmp, H, W, im2col_buf, strip_rows(W, 512));
    std::swap(buf_a, buf_b);  // current state in buf_a

    // up levels: 3 -> 2 -> 1 -> 0
    for (int lvl = 3; lvl >= 0; --lvl) {
        const auto & ul = up_[lvl];
        for (int b = 0; b < 3; ++b) {
            const int c_max = std::max(ul.blocks[b].conv1.c_in, ul.blocks[b].conv2.c_in);
            run_resblock(ul.blocks[b], buf_a, buf_b, buf_tmp, H, W, im2col_buf, strip_rows(W, c_max));
            std::swap(buf_a, buf_b);
        }
        if (ul.has_upsample) {
            const int c = ul.upsample_conv.c_in;
            upsample_2x_nhwc(q_, buf_a, buf_b, H, W, c);
            H *= 2;
            W *= 2;
            conv2d_nhwc(ul.upsample_conv, buf_b, buf_a, H, W, im2col_buf, strip_rows(W, c));
        }
    }

    // norm_out -> silu -> conv_out (128 -> 3)
    groupnorm_nhwc(q_, buf_a, norm_out_.w, norm_out_.b, buf_b, H * W, 128, true);
    conv2d_nhwc(conv_out_, buf_b, buf_a, H, W, im2col_buf, strip_rows(W, 128));

    std::vector<bf16> h_rgb_bf16(static_cast<size_t>(H) * W * 3);
    q_.memcpy(h_rgb_bf16.data(), buf_a, h_rgb_bf16.size() * sizeof(bf16)).wait();

    sycl::free(buf_a, q_);
    sycl::free(buf_b, q_);
    sycl::free(buf_tmp, q_);
    sycl::free(im2col_buf, q_);

    std::vector<uint8_t> rgb(h_rgb_bf16.size());
    for (size_t i = 0; i < rgb.size(); ++i) {
        float v = static_cast<float>(h_rgb_bf16[i]);
        v = std::clamp(v, -1.0f, 1.0f);
        v = (v + 1.0f) * 127.5f;
        rgb[i] = static_cast<uint8_t>(std::clamp(std::lround(v), 0L, 255L));
    }
    return rgb;
}

// ============================================================================
// Flux3VaeEncoder (BF16 NHWC)
// ============================================================================

Flux3VaeEncoder::Flux3VaeEncoder(sycl::queue & q, const std::string & ae_safetensors_path)
    : q_(q) {
    SafeTensorsFile sf(ae_safetensors_path);

    // Load BatchNorm running stats for 128-channel patchified latents
    {
        const auto & m_tv = sf.get("bn.running_mean");
        const auto & v_tv = sf.get("bn.running_var");
        bn_mean_.resize(128);
        bn_std_.resize(128);
        std::memcpy(bn_mean_.data(), m_tv.data, 128 * sizeof(float));
        const auto * var = reinterpret_cast<const float *>(v_tv.data);
        for (int i = 0; i < 128; ++i) {
            bn_std_[i] = std::sqrt(var[i] + 1e-4f);
        }
    }

    auto upload_bf16 = [&](const std::string & name) -> bf16 * {
        const auto & tv = sf.get(name);
        const size_t n = static_cast<size_t>(tv.n_elements());
        auto * p = sycl::malloc_device<bf16>(n, q_);
        if (!p) throw std::runtime_error("Flux3VaeEncoder: OOM allocating " + name);
        owned_ptrs_.push_back(p);
        weight_bytes_ += n * sizeof(bf16);

        if (tv.dtype == DType::BF16) {
            q_.memcpy(p, tv.data, n * sizeof(bf16)).wait();
        } else if (tv.dtype == DType::F32) {
            std::vector<bf16> tmp(n);
            const auto * src = reinterpret_cast<const float *>(tv.data);
            for (size_t i = 0; i < n; ++i) tmp[i] = static_cast<bf16>(src[i]);
            q_.memcpy(p, tmp.data(), n * sizeof(bf16)).wait();
        } else {
            throw std::runtime_error("Flux3VaeEncoder: unsupported dtype for " + name);
        }
        return p;
    };

    auto upload_f32 = [&](const std::string & name) -> float * {
        const auto & tv = sf.get(name);
        const size_t n = static_cast<size_t>(tv.n_elements());
        auto * p = sycl::malloc_device<float>(n, q_);
        if (!p) throw std::runtime_error("Flux3VaeEncoder: OOM allocating " + name);
        owned_ptrs_.push_back(p);
        weight_bytes_ += n * sizeof(float);

        if (tv.dtype == DType::F32) {
            q_.memcpy(p, tv.data, n * sizeof(float)).wait();
        } else if (tv.dtype == DType::BF16) {
            std::vector<float> tmp(n);
            const auto * src = reinterpret_cast<const bf16 *>(tv.data);
            for (size_t i = 0; i < n; ++i) tmp[i] = static_cast<float>(src[i]);
            q_.memcpy(p, tmp.data(), n * sizeof(float)).wait();
        } else {
            throw std::runtime_error("Flux3VaeEncoder: unsupported dtype for " + name);
        }
        return p;
    };

    auto load_conv = [&](const std::string & pref) -> ConvW {
        const auto & tv = sf.get(pref + ".weight");
        ConvW cw;
        cw.c_out = static_cast<int>(tv.shape[0]);
        cw.c_in = static_cast<int>(tv.shape[1]);
        cw.k = static_cast<int>(tv.shape[2]);
        cw.w = upload_bf16(pref + ".weight");
        cw.b = upload_bf16(pref + ".bias");
        return cw;
    };

    auto load_norm = [&](const std::string & pref) -> NormW {
        const auto & tv = sf.get(pref + ".weight");
        NormW nw;
        nw.c = static_cast<int>(tv.shape[0]);
        nw.w = upload_f32(pref + ".weight");
        nw.b = upload_f32(pref + ".bias");
        return nw;
    };

    auto load_resblock = [&](const std::string & pref) -> ResBlockW {
        ResBlockW rb;
        rb.norm1 = load_norm(pref + ".norm1");
        rb.norm2 = load_norm(pref + ".norm2");
        rb.conv1 = load_conv(pref + ".conv1");
        rb.conv2 = load_conv(pref + ".conv2");
        if (sf.find(pref + ".nin_shortcut.weight")) {
            rb.has_shortcut = true;
            rb.shortcut = load_conv(pref + ".nin_shortcut");
        }
        return rb;
    };

    conv_in_ = load_conv("encoder.conv_in");
    for (int lvl = 0; lvl < 4; ++lvl) {
        const std::string lp = "encoder.down." + std::to_string(lvl);
        for (int b = 0; b < 2; ++b) {
            down_[lvl].blocks[b] = load_resblock(lp + ".block." + std::to_string(b));
        }
        if (sf.find(lp + ".downsample.conv.weight")) {
            down_[lvl].has_downsample = true;
            down_[lvl].downsample_conv = load_conv(lp + ".downsample.conv");
        }
    }
    mid_b1_ = load_resblock("encoder.mid.block_1");
    mid_b2_ = load_resblock("encoder.mid.block_2");
    mid_attn_.norm = load_norm("encoder.mid.attn_1.norm");
    mid_attn_.q = load_conv("encoder.mid.attn_1.q");
    mid_attn_.k = load_conv("encoder.mid.attn_1.k");
    mid_attn_.v = load_conv("encoder.mid.attn_1.v");
    mid_attn_.proj_out = load_conv("encoder.mid.attn_1.proj_out");
    norm_out_ = load_norm("encoder.norm_out");
    conv_out_ = load_conv("encoder.conv_out");
    quant_conv_ = load_conv("encoder.quant_conv");
}

Flux3VaeEncoder::~Flux3VaeEncoder() {
    for (void * p : owned_ptrs_) sycl::free(p, q_);
}

void Flux3VaeEncoder::conv2d_nhwc(
    const ConvW & cw,
    const bf16 * in,
    bf16 * out,
    int H,
    int W,
    bf16 * im2col_buf,
    int max_strip_rows) {
    const int HW = H * W;
    if (cw.k == 1) {
        bf16_gemm(q_, in, cw.w, out, HW, cw.c_out, cw.c_in);
        add_bias_nhwc(q_, out, cw.b, HW, cw.c_out);
        return;
    }
    const int K = cw.c_in * 9;
    const int strip_h = std::max(1, std::min(H, max_strip_rows));
    for (int y0 = 0; y0 < H; y0 += strip_h) {
        const int sh = std::min(strip_h, H - y0);
        im2col_3x3_strip(q_, in, im2col_buf, H, W, cw.c_in, y0, sh);
        bf16 * out_strip = out + static_cast<size_t>(y0) * W * cw.c_out;
        bf16_gemm(q_, im2col_buf, cw.w, out_strip, sh * W, cw.c_out, K);
        add_bias_nhwc(q_, out_strip, cw.b, sh * W, cw.c_out);
    }
}

void Flux3VaeEncoder::downsample_conv_nhwc(
    const ConvW & cw,
    const bf16 * in,
    bf16 * out,
    int H_in,
    int W_in,
    bf16 * im2col_buf,
    int max_strip_rows) {
    const int H_out = H_in / 2;
    const int W_out = W_in / 2;
    const int K = cw.c_in * 9;
    const int strip_h = std::max(1, std::min(H_out, max_strip_rows));
    for (int oy0 = 0; oy0 < H_out; oy0 += strip_h) {
        const int sh = std::min(strip_h, H_out - oy0);
        im2col_3x3_stride2_strip(q_, in, im2col_buf, H_in, W_in, cw.c_in, oy0, sh);
        bf16 * out_strip = out + static_cast<size_t>(oy0) * W_out * cw.c_out;
        bf16_gemm(q_, im2col_buf, cw.w, out_strip, sh * W_out, cw.c_out, K);
        add_bias_nhwc(q_, out_strip, cw.b, sh * W_out, cw.c_out);
    }
}

void Flux3VaeEncoder::run_resblock(
    const ResBlockW & rb,
    const bf16 * in,
    bf16 * out,
    bf16 * tmp,
    int H,
    int W,
    bf16 * im2col_buf,
    int max_strip_rows) {
    const int HW = H * W;
    const int c_in = rb.conv1.c_in;
    const int c_out = rb.conv2.c_out;

    groupnorm_nhwc(q_, in, rb.norm1.w, rb.norm1.b, tmp, HW, c_in, true);
    conv2d_nhwc(rb.conv1, tmp, out, H, W, im2col_buf, max_strip_rows);
    groupnorm_nhwc(q_, out, rb.norm2.w, rb.norm2.b, tmp, HW, c_out, true);
    conv2d_nhwc(rb.conv2, tmp, out, H, W, im2col_buf, max_strip_rows);

    if (rb.has_shortcut) {
        conv2d_nhwc(rb.shortcut, in, tmp, H, W, im2col_buf, max_strip_rows);
        add_bf16(q_, out, tmp, out, static_cast<size_t>(HW) * c_out);
    } else {
        add_bf16(q_, out, in, out, static_cast<size_t>(HW) * c_out);
    }
}

void Flux3VaeEncoder::run_mid_attn(const bf16 * in, bf16 * out, bf16 * tmp, int H, int W) {
    const int L = H * W;
    constexpr int C = 512;

    groupnorm_nhwc(q_, in, mid_attn_.norm.w, mid_attn_.norm.b, tmp, L, C, false);

    auto * q_buf = sycl::malloc_device<bf16>(static_cast<size_t>(L) * C, q_);
    auto * k_buf = sycl::malloc_device<bf16>(static_cast<size_t>(L) * C, q_);
    auto * v_buf = sycl::malloc_device<bf16>(static_cast<size_t>(L) * C, q_);
    auto * vt_buf = sycl::malloc_device<bf16>(static_cast<size_t>(L) * C, q_);
    auto * attn_out = sycl::malloc_device<bf16>(static_cast<size_t>(L) * C, q_);

    conv2d_nhwc(mid_attn_.q, tmp, q_buf, H, W, nullptr, 1);
    conv2d_nhwc(mid_attn_.k, tmp, k_buf, H, W, nullptr, 1);
    conv2d_nhwc(mid_attn_.v, tmp, v_buf, H, W, nullptr, 1);
    transpose_bf16(q_, v_buf, vt_buf, L, C);

    constexpr int TILE = 512;
    auto * scores = sycl::malloc_device<bf16>(static_cast<size_t>(TILE) * L, q_);
    const float scale = 1.0f / std::sqrt(static_cast<float>(C));

    for (int m0 = 0; m0 < L; m0 += TILE) {
        const int bm = std::min(TILE, L - m0);
        bf16_gemm(q_, q_buf + static_cast<size_t>(m0) * C, k_buf, scores, bm, L, C);
        row_softmax_scaled_bf16(q_, scores, bm, L, scale);
        bf16_gemm(q_, scores, vt_buf, attn_out + static_cast<size_t>(m0) * C, bm, C, L);
    }

    conv2d_nhwc(mid_attn_.proj_out, attn_out, out, H, W, nullptr, 1);
    add_bf16(q_, out, in, out, static_cast<size_t>(L) * C);

    q_.wait();
    sycl::free(q_buf, q_);
    sycl::free(k_buf, q_);
    sycl::free(v_buf, q_);
    sycl::free(vt_buf, q_);
    sycl::free(attn_out, q_);
    sycl::free(scores, q_);
}

std::vector<bf16> Flux3VaeEncoder::encode_rgb_to_latents(const uint8_t * rgb, int H_in, int W_in) {
    if (H_in % 16 != 0 || W_in % 16 != 0 || H_in < 64 || W_in < 64) {
        throw std::runtime_error("Flux3VaeEncoder: H and W must be multiples of 16 (>= 64)");
    }

    // Convert RGB8 -> [-1, 1] BF16 NHWC
    std::vector<bf16> h_in(static_cast<size_t>(H_in) * W_in * 3);
    for (size_t i = 0; i < h_in.size(); ++i) {
        h_in[i] = static_cast<bf16>(static_cast<float>(rgb[i]) / 127.5f - 1.0f);
    }

    // Peak feature map is at down.0: H_in * W_in * 128
    const size_t max_feat = static_cast<size_t>(H_in) * W_in * 128;
    constexpr size_t IM2COL_CAP = 16ULL * 1024 * 1024;
    auto * buf_a = sycl::malloc_device<bf16>(max_feat, q_);
    auto * buf_b = sycl::malloc_device<bf16>(max_feat, q_);
    auto * buf_tmp = sycl::malloc_device<bf16>(max_feat, q_);
    auto * im2col_buf = sycl::malloc_device<bf16>(IM2COL_CAP, q_);

    auto strip_rows = [&](int W, int C_in) {
        const size_t per_row = static_cast<size_t>(W) * C_in * 9;
        return static_cast<int>(std::max<size_t>(1, IM2COL_CAP / per_row));
    };

    q_.memcpy(buf_a, h_in.data(), h_in.size() * sizeof(bf16)).wait();

    int H = H_in, W = W_in;
    // conv_in (3 -> 128)
    conv2d_nhwc(conv_in_, buf_a, buf_b, H, W, im2col_buf, strip_rows(W, 3));
    std::swap(buf_a, buf_b);

    // down levels: 0 -> 1 -> 2 -> 3
    for (int lvl = 0; lvl < 4; ++lvl) {
        const auto & dl = down_[lvl];
        for (int b = 0; b < 2; ++b) {
            const int c_max = std::max(dl.blocks[b].conv1.c_in, dl.blocks[b].conv2.c_in);
            run_resblock(dl.blocks[b], buf_a, buf_b, buf_tmp, H, W, im2col_buf, strip_rows(W, c_max));
            std::swap(buf_a, buf_b);
        }
        if (dl.has_downsample) {
            const int c = dl.downsample_conv.c_in;
            downsample_conv_nhwc(dl.downsample_conv, buf_a, buf_b, H, W, im2col_buf, strip_rows(W / 2, c));
            std::swap(buf_a, buf_b);
            H /= 2;
            W /= 2;
        }
    }

    // mid: block_1 -> attn_1 -> block_2
    run_resblock(mid_b1_, buf_a, buf_b, buf_tmp, H, W, im2col_buf, strip_rows(W, 512));
    run_mid_attn(buf_b, buf_a, buf_tmp, H, W);
    run_resblock(mid_b2_, buf_a, buf_b, buf_tmp, H, W, im2col_buf, strip_rows(W, 512));
    std::swap(buf_a, buf_b);

    // norm_out -> silu -> conv_out (512 -> 64) -> quant_conv (64 -> 64)
    groupnorm_nhwc(q_, buf_a, norm_out_.w, norm_out_.b, buf_b, H * W, 512, true);
    conv2d_nhwc(conv_out_, buf_b, buf_a, H, W, im2col_buf, strip_rows(W, 512));
    conv2d_nhwc(quant_conv_, buf_a, buf_b, H, W, im2col_buf, 1);

    // Copy [H, W, 64] moments to host, take mean (first 32 ch), patchify 2x2 -> [h_lat, w_lat, 128] + BN normalize
    std::vector<bf16> h_moments(static_cast<size_t>(H) * W * 64);
    q_.memcpy(h_moments.data(), buf_b, h_moments.size() * sizeof(bf16)).wait();

    sycl::free(buf_a, q_);
    sycl::free(buf_b, q_);
    sycl::free(buf_tmp, q_);
    sycl::free(im2col_buf, q_);

    const int h_lat = H / 2;
    const int w_lat = W / 2;
    constexpr int E = 32;
    std::vector<bf16> latents(static_cast<size_t>(h_lat) * w_lat * 128);
    for (int y = 0; y < h_lat; ++y) {
        for (int x = 0; x < w_lat; ++x) {
            bf16 * tok = latents.data() + (static_cast<size_t>(y) * w_lat + x) * 128;
            for (int e = 0; e < E; ++e) {
                for (int py = 0; py < 2; ++py) {
                    for (int px = 0; px < 2; ++px) {
                        const int c = (e * 2 + py) * 2 + px;
                        const float raw = static_cast<float>(
                            h_moments[(static_cast<size_t>(2 * y + py) * W + (2 * x + px)) * 64 + e]);
                        tok[c] = static_cast<bf16>((raw - bn_mean_[c]) / bn_std_[c]);
                    }
                }
            }
        }
    }
    return latents;
}

}  // namespace arcflux
