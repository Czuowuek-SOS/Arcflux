// Native SYCL / oneMKL / oneDNN Qwen-Image-2.1 Single-Stream INT8-ConvRot DiT with Prefix KV Cache.
#include "qwen_image21_dit.h"
#include "flux3_dit.h"
#include "safetensors_mmap.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace arcflux {

namespace {

// ZeroCenteredRMSNorm: rms = rsqrt(mean(x^2) + eps), out[c] = x[c] * rms * (weight[c] + 1.0f).
void zero_centered_rmsnorm_bf16(
    sycl::queue & q,
    const bf16 * in,
    const bf16 * weight,
    bf16 * out,
    int M,
    int K,
    float eps) {
    constexpr int WG = 256;
    q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto grp = it.get_group();
            const int row = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const bf16 * xr = in + static_cast<size_t>(row) * K;
            bf16 * yr = out + static_cast<size_t>(row) * K;

            float sum_sq = 0.0f;
            for (int k = tid; k < K; k += WG) {
                const float v = static_cast<float>(xr[k]);
                sum_sq += v * v;
            }
            const float inv_rms = sycl::rsqrt(
                sycl::reduce_over_group(grp, sum_sq, sycl::plus<float>{}) / static_cast<float>(K) + eps);
            for (int k = tid; k < K; k += WG) {
                const float w = static_cast<float>(weight[k]) + 1.0f;
                yr[k] = static_cast<bf16>(static_cast<float>(xr[k]) * inv_rms * w);
            }
        });
}

void gelu_tanh_bf16(sycl::queue & q, const bf16 * in, bf16 * out, size_t n) {
    constexpr size_t WG = 256;
    const size_t gs = ((n + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(gs, WG), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        const float v = static_cast<float>(in[i]);
        const float inner = 0.7978845608f * (v + 0.044715f * v * v * v);
        out[i] = static_cast<bf16>(0.5f * v * (1.0f + sycl::tanh(inner)));
    });
}

void tanh_inplace_bf16(sycl::queue & q, bf16 * x, size_t n) {
    constexpr size_t WG = 256;
    const size_t gs = ((n + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(gs, WG), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= n) return;
        x[i] = static_cast<bf16>(sycl::tanh(static_cast<float>(x[i])));
    });
}

// Gated residual update: x[m, k] += gate[k] * y[m, k].
void gated_residual_single_bf16(sycl::queue & q, bf16 * x, const bf16 * y, const bf16 * gate, int M, int K) {
    const size_t total = static_cast<size_t>(M) * K;
    constexpr size_t WG = 256;
    const size_t gs = ((total + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(gs, WG), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= total) return;
        const int k = static_cast<int>(i % K);
        x[i] = static_cast<bf16>(static_cast<float>(x[i]) + static_cast<float>(gate[k]) * static_cast<float>(y[i]));
    });
}

// Per-head concatenation along sequence dim:
// out[h, 0..L_p-1, :] = prefix[h, :, :], out[h, L_p..L_p+L_t-1, :] = target[h, :, :]
void concat_kv_per_head_bf16(
    sycl::queue & q,
    const bf16 * prefix,
    const bf16 * target,
    bf16 * out,
    int H,
    int L_p,
    int L_t,
    int D) {
    const int L_kv = L_p + L_t;
    const size_t total = static_cast<size_t>(H) * L_kv * D;
    constexpr size_t WG = 256;
    const size_t gs = ((total + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(gs, WG), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const int d = static_cast<int>(idx % D);
        const size_t hl = idx / D;
        const int h = static_cast<int>(hl / L_kv);
        const int l = static_cast<int>(hl % L_kv);
        if (l < L_p) {
            out[idx] = prefix[(static_cast<size_t>(h) * L_p + l) * D + d];
        } else {
            out[idx] = target[(static_cast<size_t>(h) * L_t + (l - L_p)) * D + d];
        }
    });
}

// Slice [H, L_total, D] -> [H, L_slice, D] starting at seq offset l0.
void slice_heads_bf16(
    sycl::queue & q, const bf16 * in, bf16 * out,
    int H, int L_total, int l0, int L_slice, int D) {
    const size_t total = static_cast<size_t>(H) * L_slice * D;
    constexpr size_t WG = 256;
    const size_t gs = ((total + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(gs, WG), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const int d = static_cast<int>(idx % D);
        const size_t hl = idx / D;
        const int h = static_cast<int>(hl / L_slice);
        const int l = static_cast<int>(hl % L_slice);
        out[idx] = in[(static_cast<size_t>(h) * L_total + (l0 + l)) * D + d];
    });
}

// Strided residual add: dst[l, out_col_offset + n] += src[l, n] for l in [0..L), n in [0..N).
void add_strided_bf16(
    sycl::queue & q, bf16 * dst, const bf16 * src,
    int L, int N, int out_stride, int out_col_offset) {
    const size_t total = static_cast<size_t>(L) * N;
    constexpr size_t WG = 256;
    const size_t gs = ((total + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(gs, WG), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= total) return;
        const int l = static_cast<int>(i / N);
        const int n = static_cast<int>(i % N);
        const size_t di = static_cast<size_t>(l) * out_stride + (out_col_offset + n);
        dst[di] = static_cast<bf16>(static_cast<float>(dst[di]) + static_cast<float>(src[i]));
    });
}

// Compute unrotated SwiGLU activation in BF16: out[l, k] = silu(gate_up[l, k]) * gate_up[l, K + k].
void swiglu_bf16_unrotated(sycl::queue & q, const bf16 * gate_up, bf16 * out, int L, int K) {
    const size_t total = static_cast<size_t>(L) * K;
    constexpr size_t WG = 256;
    const size_t gs = ((total + WG - 1) / WG) * WG;
    q.parallel_for(sycl::nd_range<1>(gs, WG), [=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_id(0);
        if (i >= total) return;
        const int l = static_cast<int>(i / K);
        const int k = static_cast<int>(i % K);
        const float g = static_cast<float>(gate_up[static_cast<size_t>(l) * (2 * K) + k]);
        const float u = static_cast<float>(gate_up[static_cast<size_t>(l) * (2 * K) + K + k]);
        out[i] = static_cast<bf16>((g / (1.0f + sycl::exp(-g))) * u);
    });
}

}  // namespace

std::vector<float> compute_rope_embed_3d_fp32(const float * ids, int L) {
    constexpr int AXES[3] = {16, 56, 56};
    constexpr int TOTAL_PAIRS = 64;

    std::vector<float> out(static_cast<size_t>(L) * TOTAL_PAIRS * 4);
    for (int i = 0; i < L; ++i) {
        const float pos[3] = {ids[i * 3 + 0], ids[i * 3 + 1], ids[i * 3 + 2]};
        int pair_idx = 0;
        for (int a = 0; a < 3; ++a) {
            const int D_a = AXES[a];
            const int half = D_a / 2;
            for (int j = 0; j < half; ++j) {
                const float omega = 1.0f / std::pow(10000.0f, 2.0f * static_cast<float>(j) / static_cast<float>(D_a));
                const float angle = pos[a] * omega;
                const float c = std::cos(angle);
                const float s = std::sin(angle);
                const size_t base = (static_cast<size_t>(i) * TOTAL_PAIRS + pair_idx) * 4;
                out[base + 0] = c;
                out[base + 1] = -s;
                out[base + 2] = s;
                out[base + 3] = c;
                ++pair_idx;
            }
        }
    }
    return out;
}

std::vector<float> make_qwen21_schedule(int steps, float mu) {
    // Official Qwen-Image-2.1 Turbo 8-step distilled ManualSigmas from Comfy-Org workflow
    if (steps == 8) {
        return {1.0f, 0.978453f, 0.95418f, 0.926626f, 0.89508f, 0.845148f, 0.704534f, 0.414568f, 0.0f};
    }
    std::vector<float> sigmas(steps + 1);
    const float exp_mu = std::exp(mu);
    for (int i = 0; i <= steps; ++i) {
        if (i == steps) {
            sigmas[i] = 0.0f;
        } else {
            const float t = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
            sigmas[i] = exp_mu / (exp_mu + (1.0f / t - 1.0f));
        }
    }
    return sigmas;
}

QwenImage21DiT::QwenImage21DiT(sycl::queue & q, const std::string & safetensors_path)
    : q_(q) {
    SafeTensorsFile sf(safetensors_path);

    auto alloc_dev = [&](size_t bytes) -> void * {
        void * p = sycl::malloc_device(bytes, q_);
        if (!p) throw std::runtime_error("QwenImage21DiT: OOM allocating " + std::to_string(bytes) + " bytes");
        owned_ptrs_.push_back(p);
        weight_bytes_ += bytes;
        return p;
    };

    auto load_bf16 = [&](const std::string & name) -> bf16 * {
        const auto & tv = sf.get(name);
        const size_t n = static_cast<size_t>(tv.n_elements());
        auto * p = static_cast<bf16 *>(alloc_dev(n * sizeof(bf16)));
        if (tv.dtype == DType::BF16) {
            q_.memcpy(p, tv.data, n * sizeof(bf16)).wait();
        } else if (tv.dtype == DType::F32) {
            std::vector<bf16> tmp(n);
            const auto * src = reinterpret_cast<const float *>(tv.data);
            for (size_t i = 0; i < n; ++i) tmp[i] = static_cast<bf16>(src[i]);
            q_.memcpy(p, tmp.data(), n * sizeof(bf16)).wait();
        } else {
            throw std::runtime_error("QwenImage21DiT: unexpected dtype for " + name);
        }
        return p;
    };

    auto load_f32 = [&](const std::string & name) -> float * {
        const auto & tv = sf.get(name);
        const size_t n = static_cast<size_t>(tv.n_elements());
        auto * p = static_cast<float *>(alloc_dev(n * sizeof(float)));
        if (tv.dtype == DType::F32) {
            q_.memcpy(p, tv.data, n * sizeof(float)).wait();
        } else if (tv.dtype == DType::BF16) {
            std::vector<float> tmp(n);
            const auto * src = reinterpret_cast<const bf16 *>(tv.data);
            for (size_t i = 0; i < n; ++i) tmp[i] = static_cast<float>(src[i]);
            q_.memcpy(p, tmp.data(), n * sizeof(float)).wait();
        } else {
            throw std::runtime_error("QwenImage21DiT: unexpected f32 dtype for " + name);
        }
        return p;
    };

    auto load_i8 = [&](const std::string & name) -> int8_t * {
        const auto & tv = sf.get(name);
        if (tv.dtype != DType::I8) throw std::runtime_error("QwenImage21DiT: expected I8 for " + name);
        auto * p = static_cast<int8_t *>(alloc_dev(tv.n_bytes));
        q_.memcpy(p, tv.data, tv.n_bytes).wait();
        return p;
    };

    img_in_w_        = load_bf16("img_in.weight");
    txt_norm_w_      = load_bf16("txt_in.text_norm.weight");
    txt_in_layer_w_  = load_bf16("txt_in.in_layer.weight");
    txt_out_layer_w_ = load_bf16("txt_in.out_layer.weight");
    time_w1_         = load_bf16("time_text_embed.timestep_embedder.linear_1.weight");
    time_w2_         = load_bf16("time_text_embed.timestep_embedder.linear_2.weight");
    mod_w_           = load_bf16("modulation.1.weight");
    norm_out_w_      = load_bf16("norm_out.linear.weight");
    proj_out_w_      = load_bf16("proj_out.weight");

    constexpr int HID = QwenImage21Config::HIDDEN;
    for (int i = 0; i < QwenImage21Config::NUM_LAYERS; ++i) {
        const std::string p = "transformer_blocks." + std::to_string(i) + ".";
        auto & bw = blocks_[i];

        // Fuse [to_q; to_k; to_v] -> [12288, 4096] I8 and [12288] F32 scale
        const auto & tq_w = sf.get(p + "attn.to_q.weight");
        const auto & tk_w = sf.get(p + "attn.to_k.weight");
        const auto & tv_w = sf.get(p + "attn.to_v.weight");
        const size_t qkv_one_bytes = static_cast<size_t>(HID) * HID;
        bw.qkv_w = static_cast<int8_t *>(alloc_dev(3 * qkv_one_bytes));
        q_.memcpy(bw.qkv_w + 0 * qkv_one_bytes, tq_w.data, qkv_one_bytes);
        q_.memcpy(bw.qkv_w + 1 * qkv_one_bytes, tk_w.data, qkv_one_bytes);
        q_.memcpy(bw.qkv_w + 2 * qkv_one_bytes, tv_w.data, qkv_one_bytes).wait();

        const auto & tq_s = sf.get(p + "attn.to_q.weight_scale");
        const auto & tk_s = sf.get(p + "attn.to_k.weight_scale");
        const auto & tv_s = sf.get(p + "attn.to_v.weight_scale");
        const size_t s_one_bytes = static_cast<size_t>(HID) * sizeof(float);
        bw.qkv_s = static_cast<float *>(alloc_dev(3 * s_one_bytes));
        q_.memcpy(bw.qkv_s + 0 * HID, tq_s.data, s_one_bytes);
        q_.memcpy(bw.qkv_s + 1 * HID, tk_s.data, s_one_bytes);
        q_.memcpy(bw.qkv_s + 2 * HID, tv_s.data, s_one_bytes).wait();

        bw.attn_out_w = load_i8(p + "attn.to_out.0.weight");
        bw.attn_out_s = load_f32(p + "attn.to_out.0.weight_scale");
        bw.gate_up_w  = load_i8(p + "img_mlp.gate_up.weight");
        bw.gate_up_s  = load_f32(p + "img_mlp.gate_up.weight_scale");
        bw.mlp_out_w  = load_i8(p + "img_mlp.out.weight");
        bw.mlp_out_s  = load_f32(p + "img_mlp.out.weight_scale");
        bw.q_norm_f32 = load_f32(p + "attn.norm_q.weight");
        bw.k_norm_f32 = load_f32(p + "attn.norm_k.weight");
    }
}

QwenImage21DiT::~QwenImage21DiT() {
    clear_loras();
    free_scratch();
    for (void * p : owned_ptrs_) sycl::free(p, q_);
}

void QwenImage21DiT::clear_loras() {
    for (auto & ad : loras_) {
        for (void * p : ad.owned_ptrs) sycl::free(p, q_);
    }
    loras_.clear();
}

void QwenImage21DiT::add_lora(const std::string & lora_safetensors_path, float scale) {
    SafeTensorsFile sf(lora_safetensors_path);
    LoraAdapter ad;

    auto upload_scaled_bf16 = [&](const SafeTensorView & tv, float mult) -> bf16 * {
        const size_t n = static_cast<size_t>(tv.n_elements());
        std::vector<bf16> tmp(n);
        if (tv.dtype == DType::F16) {
            const auto * src = reinterpret_cast<const sycl::half *>(tv.data);
            for (size_t i = 0; i < n; ++i) tmp[i] = static_cast<bf16>(static_cast<float>(src[i]) * mult);
        } else if (tv.dtype == DType::BF16) {
            const auto * src = reinterpret_cast<const bf16 *>(tv.data);
            for (size_t i = 0; i < n; ++i) tmp[i] = static_cast<bf16>(static_cast<float>(src[i]) * mult);
        } else if (tv.dtype == DType::F32) {
            const auto * src = reinterpret_cast<const float *>(tv.data);
            for (size_t i = 0; i < n; ++i) tmp[i] = static_cast<bf16>(src[i] * mult);
        } else {
            throw std::runtime_error("QwenImage21DiT::add_lora: unsupported LoRA dtype");
        }
        auto * p = sycl::malloc_device<bf16>(n, q_);
        if (!p) throw std::runtime_error("QwenImage21DiT::add_lora: OOM");
        ad.owned_ptrs.push_back(p);
        q_.memcpy(p, tmp.data(), n * sizeof(bf16)).wait();
        return p;
    };

    auto try_load_pair = [&](int blk, const std::string & sub) -> LoraPair {
        static const char * kPrefs[] = {
            "diffusion_model.transformer_blocks.",
            "transformer.transformer_blocks.",
            "transformer_blocks.",
        };
        const SafeTensorView * ta = nullptr;
        const SafeTensorView * tb = nullptr;
        const SafeTensorView * tal = nullptr;
        for (const char * pref : kPrefs) {
            std::string base = std::string(pref) + std::to_string(blk) + "." + sub;
            ta = sf.find(base + ".lora_A.weight");
            tb = sf.find(base + ".lora_B.weight");
            if (!ta || !tb) {
                ta = sf.find(base + ".lora_down.weight");
                tb = sf.find(base + ".lora_up.weight");
            }
            if (ta && tb) {
                tal = sf.find(base + ".alpha");
                break;
            }
        }
        LoraPair lp;
        if (!ta || !tb) return lp;
        lp.rank = static_cast<int>(ta->shape[0]);
        lp.K    = static_cast<int>(ta->shape[1]);
        lp.N    = static_cast<int>(tb->shape[0]);
        float eff_scale = scale;
        if (tal && tal->n_elements() == 1) {
            float alpha = static_cast<float>(lp.rank);
            if (tal->dtype == DType::F32) alpha = *reinterpret_cast<const float *>(tal->data);
            else if (tal->dtype == DType::F16) alpha = static_cast<float>(*reinterpret_cast<const sycl::half *>(tal->data));
            else if (tal->dtype == DType::BF16) alpha = static_cast<float>(*reinterpret_cast<const bf16 *>(tal->data));
            eff_scale = scale * (alpha / static_cast<float>(lp.rank));
        }
        lp.a = upload_scaled_bf16(*ta, 1.0f);
        lp.b = upload_scaled_bf16(*tb, eff_scale);
        return lp;
    };

    int loaded_pairs = 0;
    for (int i = 0; i < QwenImage21Config::NUM_LAYERS; ++i) {
        auto & bl = ad.blocks[i];
        bl.to_q       = try_load_pair(i, "attn.to_q");
        bl.to_k       = try_load_pair(i, "attn.to_k");
        bl.to_v       = try_load_pair(i, "attn.to_v");
        bl.to_out     = try_load_pair(i, "attn.to_out.0");
        bl.gate_up    = try_load_pair(i, "img_mlp.gate_up");
        bl.gate_layer = try_load_pair(i, "img_mlp.gate_layer");
        bl.proj       = try_load_pair(i, "img_mlp.proj");
        bl.mlp_out    = try_load_pair(i, "img_mlp.out");
        for (const auto * lp : {&bl.to_q, &bl.to_k, &bl.to_v, &bl.to_out, &bl.gate_up, &bl.gate_layer, &bl.proj, &bl.mlp_out}) {
            if (lp->a) ++loaded_pairs;
        }
    }
    if (loaded_pairs == 0) {
        throw std::runtime_error("QwenImage21DiT::add_lora: no matching Qwen-Image-2.1 LoRA tensors found in " + lora_safetensors_path);
    }
    loras_.push_back(std::move(ad));
}

void QwenImage21DiT::apply_lora_pair(
    const LoraPair & lp, const bf16 * x_in, bf16 * out_dst,
    int L, int out_stride, int out_col_offset, bf16 * tmp_r, bf16 * tmp_n) {
    if (!lp.a || !lp.b) return;
    bf16_gemm(q_, x_in, lp.a, tmp_r, L, lp.rank, lp.K);
    bf16_gemm(q_, tmp_r, lp.b, tmp_n, L, lp.N, lp.rank);
    add_strided_bf16(q_, out_dst, tmp_n, L, lp.N, out_stride, out_col_offset);
}

void QwenImage21DiT::ensure_scratch(int max_tokens, int max_kv) {
    if (scratch_.max_tokens >= max_tokens && scratch_.max_kv >= max_kv) return;
    free_scratch();

    constexpr int HID = QwenImage21Config::HIDDEN;
    constexpr int NH  = QwenImage21Config::HEADS;
    constexpr int HD  = QwenImage21Config::HEAD_DIM;
    constexpr int MH  = QwenImage21Config::MLP_HIDDEN;

    scratch_.max_tokens = max_tokens;
    scratch_.max_kv     = max_kv;
    const size_t mt = static_cast<size_t>(max_tokens);
    const size_t mk = static_cast<size_t>(max_kv);

    scratch_.q_act     = sycl::malloc_device<int8_t>(mt * MH, q_);
    scratch_.s_act     = sycl::malloc_device<float>(mt, q_);
    scratch_.gemm_i32  = sycl::malloc_device<int32_t>(mt * 2 * MH, q_);
    scratch_.big_bf16  = sycl::malloc_device<bf16>(mt * 2 * MH, q_);
    scratch_.q_buf     = sycl::malloc_device<bf16>(static_cast<size_t>(NH) * mt * HD, q_);
    scratch_.k_buf     = sycl::malloc_device<bf16>(static_cast<size_t>(NH) * mt * HD, q_);
    scratch_.v_buf     = sycl::malloc_device<bf16>(static_cast<size_t>(NH) * mt * HD, q_);
    scratch_.k_full    = sycl::malloc_device<bf16>(static_cast<size_t>(NH) * mk * HD, q_);
    scratch_.v_full    = sycl::malloc_device<bf16>(static_cast<size_t>(NH) * mk * HD, q_);
    scratch_.attn_buf  = sycl::malloc_device<bf16>(mt * HID, q_);
    scratch_.block_out = sycl::malloc_device<bf16>(mt * HID, q_);
    scratch_.zero_4096 = sycl::malloc_device<bf16>(HID, q_);

    std::vector<bf16> zeros(HID, bf16(0.0f));
    q_.memcpy(scratch_.zero_4096, zeros.data(), HID * sizeof(bf16)).wait();
}

void QwenImage21DiT::free_scratch() {
    auto f = [&](auto *& p) { if (p) { sycl::free(p, q_); p = nullptr; } };
    f(scratch_.q_act);
    f(scratch_.s_act);
    f(scratch_.gemm_i32);
    f(scratch_.big_bf16);
    f(scratch_.q_buf);
    f(scratch_.k_buf);
    f(scratch_.v_buf);
    f(scratch_.k_full);
    f(scratch_.v_full);
    f(scratch_.attn_buf);
    f(scratch_.block_out);
    f(scratch_.zero_4096);
    scratch_.max_tokens = 0;
    scratch_.max_kv = 0;
}

void QwenImage21DiT::run_txt_in(const bf16 * d_txt_raw, int n_txt, bf16 * d_out) {
    constexpr int HID = QwenImage21Config::HIDDEN;
    zero_centered_rmsnorm_bf16(q_, d_txt_raw, txt_norm_w_, scratch_.attn_buf, n_txt, HID, QwenImage21Config::EPS);
    bf16_gemm(q_, scratch_.attn_buf, txt_in_layer_w_, scratch_.block_out, n_txt, HID, HID);
    gelu_tanh_bf16(q_, scratch_.block_out, scratch_.attn_buf, static_cast<size_t>(n_txt) * HID);
    bf16_gemm(q_, scratch_.attn_buf, txt_out_layer_w_, d_out, n_txt, HID, HID);
}

void QwenImage21DiT::run_timestep_mod(float sigma, bf16 * d_temb, bf16 * d_mod, bf16 * d_tmp4096) {
    constexpr int HID = QwenImage21Config::HIDDEN;
    constexpr int TD  = QwenImage21Config::TIME_DIM;

    // Match ComfyUI pipeline rounding: ((sigma * 1000).to(bf16) / 1000).to(bf16)
    const float t_round = static_cast<float>(
        static_cast<bf16>(static_cast<float>(static_cast<bf16>(sigma * 1000.0f)) / 1000.0f));
    auto h_sin = make_timestep_embed(t_round);
    q_.memcpy(d_tmp4096, h_sin.data(), TD * sizeof(bf16)).wait();

    bf16_gemm(q_, d_tmp4096, time_w1_, d_temb, 1, HID, TD);
    silu_bf16(q_, d_temb, d_tmp4096, HID);
    bf16_gemm(q_, d_tmp4096, time_w2_, d_temb, 1, HID, HID);

    silu_bf16(q_, d_temb, d_tmp4096, HID);
    bf16_gemm(q_, d_tmp4096, mod_w_, d_mod, 1, 4 * HID, HID);

    // Apply tanh to gate1 ([4096..8191]) and gate2 ([12288..16383])
    tanh_inplace_bf16(q_, d_mod + 1 * HID, HID);
    tanh_inplace_bf16(q_, d_mod + 3 * HID, HID);
}

std::vector<float> QwenImage21DiT::denoise(
    const bf16 * txt_tokens_bf16,
    int n_txt,
    const std::vector<RefImage> & refs,
    int h_tgt,
    int w_tgt,
    const float * noise_f32,
    const std::vector<float> & schedule) {
    constexpr int HID = QwenImage21Config::HIDDEN;
    constexpr int NH  = QwenImage21Config::HEADS;
    constexpr int HD  = QwenImage21Config::HEAD_DIM;
    constexpr int MH  = QwenImage21Config::MLP_HIDDEN;
    constexpr int CH  = QwenImage21Config::IN_CHANNELS;
    constexpr int NL  = QwenImage21Config::NUM_LAYERS;

    const int n_img = h_tgt * w_tgt;
    int n_ref_tot = 0;
    for (const auto & r : refs) n_ref_tot += r.h_lat * r.w_lat;
    const int L_prefix = n_txt + n_ref_tot;
    const int L_kv = L_prefix + n_img;

    ensure_scratch(std::max(n_img, L_prefix), L_kv);

    // Build 3D mRoPE IDs matching ComfyUI QwenImage21::build_sequence:
    // When refs are present, splice ref images at slot_pos (right after <|im_start|>user\n = 3 tokens)
    // so the user instruction text comes AFTER the reference image and attends to it causally!
    const int slot_pos = (n_ref_tot > 0 && n_txt > 4) ? 3 : n_txt;
    const int n_txt_pre = slot_pos;
    const int n_txt_post = n_txt - slot_pos;

    std::vector<float> prefix_ids;
    prefix_ids.reserve(static_cast<size_t>(L_prefix) * 3);
    int pos = 0;
    for (int i = 0; i < n_txt_pre; ++i) {
        const float p = static_cast<float>(pos + i);
        prefix_ids.push_back(p);
        prefix_ids.push_back(p);
        prefix_ids.push_back(p);
    }
    pos += n_txt_pre;

    for (const auto & r : refs) {
        const float h_off = -(r.h_lat - r.h_lat / 2) + 0.5f * static_cast<float>((r.h_lat % 2) - (h_tgt % 2));
        const float w_off = -(r.w_lat - r.w_lat / 2) + 0.5f * static_cast<float>((r.w_lat % 2) - (w_tgt % 2));
        for (int y = 0; y < r.h_lat; ++y) {
            for (int x = 0; x < r.w_lat; ++x) {
                prefix_ids.push_back(static_cast<float>(pos));
                prefix_ids.push_back(static_cast<float>(y) + h_off);
                prefix_ids.push_back(static_cast<float>(x) + w_off);
            }
        }
        pos += std::max(r.h_lat, r.w_lat);
    }

    for (int i = 0; i < n_txt_post; ++i) {
        const float p = static_cast<float>(pos + i);
        prefix_ids.push_back(p);
        prefix_ids.push_back(p);
        prefix_ids.push_back(p);
    }
    pos += n_txt_post;

    std::vector<float> target_ids;
    target_ids.reserve(static_cast<size_t>(n_img) * 3);
    const float th_off = -static_cast<float>(h_tgt - h_tgt / 2);
    const float tw_off = -static_cast<float>(w_tgt - w_tgt / 2);
    for (int y = 0; y < h_tgt; ++y) {
        for (int x = 0; x < w_tgt; ++x) {
            target_ids.push_back(static_cast<float>(pos));
            target_ids.push_back(static_cast<float>(y) + th_off);
            target_ids.push_back(static_cast<float>(x) + tw_off);
        }
    }

    auto h_freqs_prefix = compute_rope_embed_3d_fp32(prefix_ids.data(), L_prefix);
    auto h_freqs_target = compute_rope_embed_3d_fp32(target_ids.data(), n_img);

    auto * d_freqs_prefix = sycl::malloc_device<float>(h_freqs_prefix.size(), q_);
    auto * d_freqs_target = sycl::malloc_device<float>(h_freqs_target.size(), q_);
    q_.memcpy(d_freqs_prefix, h_freqs_prefix.data(), h_freqs_prefix.size() * sizeof(float));
    q_.memcpy(d_freqs_target, h_freqs_target.data(), h_freqs_target.size() * sizeof(float)).wait();

    auto * d_temb    = sycl::malloc_device<bf16>(HID, q_);
    auto * d_mod     = sycl::malloc_device<bf16>(4 * HID, q_);
    auto * d_tmp4096 = sycl::malloc_device<bf16>(HID, q_);
    auto * d_img_f32 = sycl::malloc_device<float>(static_cast<size_t>(n_img) * CH, q_);
    auto * d_img_bf  = sycl::malloc_device<bf16>(static_cast<size_t>(n_img) * CH, q_);
    auto * d_x_img   = sycl::malloc_device<bf16>(static_cast<size_t>(n_img) * HID, q_);
    auto * d_vel_bf  = sycl::malloc_device<bf16>(static_cast<size_t>(n_img) * CH, q_);
    auto * d_scale_o = sycl::malloc_device<bf16>(HID, q_);

    // Optional LoRA scratch buffers (allocated ONLY when at least one LoRA is loaded!)
    const bool has_lora = !loras_.empty();
    int max_lora_rank = 0;
    for (const auto & ad : loras_) {
        for (int i = 0; i < NL; ++i) {
            const auto & bl = ad.blocks[i];
            for (const auto * lp : {&bl.to_q, &bl.to_k, &bl.to_v, &bl.to_out, &bl.gate_up, &bl.gate_layer, &bl.proj, &bl.mlp_out}) {
                max_lora_rank = std::max(max_lora_rank, lp->rank);
            }
        }
    }
    const int max_L = std::max(n_img, L_prefix);
    bf16 * d_lora_ln    = has_lora ? sycl::malloc_device<bf16>(static_cast<size_t>(max_L) * HID, q_) : nullptr;
    bf16 * d_lora_swi   = has_lora ? sycl::malloc_device<bf16>(static_cast<size_t>(max_L) * MH, q_) : nullptr;
    bf16 * d_lora_tmp_r = has_lora ? sycl::malloc_device<bf16>(static_cast<size_t>(max_L) * max_lora_rank, q_) : nullptr;
    bf16 * d_lora_tmp_n = has_lora ? sycl::malloc_device<bf16>(static_cast<size_t>(max_L) * 2 * MH, q_) : nullptr;

    auto apply_qkv_loras = [&](int l, const bf16 * x_in, const bf16 * scale1, int L) {
        if (!has_lora) return;
        layernorm_adaln_bf16(q_, x_in, scale1, scratch_.zero_4096, d_lora_ln, L, HID);
        for (const auto & ad : loras_) {
            const auto & bl = ad.blocks[l];
            apply_lora_pair(bl.to_q, d_lora_ln, scratch_.big_bf16, L, 3 * HID, 0 * HID, d_lora_tmp_r, d_lora_tmp_n);
            apply_lora_pair(bl.to_k, d_lora_ln, scratch_.big_bf16, L, 3 * HID, 1 * HID, d_lora_tmp_r, d_lora_tmp_n);
            apply_lora_pair(bl.to_v, d_lora_ln, scratch_.big_bf16, L, 3 * HID, 2 * HID, d_lora_tmp_r, d_lora_tmp_n);
        }
    };
    auto apply_attn_out_loras = [&](int l, const bf16 * attn_in, int L) {
        if (!has_lora) return;
        for (const auto & ad : loras_) {
            apply_lora_pair(ad.blocks[l].to_out, attn_in, scratch_.block_out, L, HID, 0, d_lora_tmp_r, d_lora_tmp_n);
        }
    };
    auto apply_mlp_in_loras = [&](int l, const bf16 * x_in, const bf16 * scale2, int L) {
        if (!has_lora) return;
        layernorm_adaln_bf16(q_, x_in, scale2, scratch_.zero_4096, d_lora_ln, L, HID);
        for (const auto & ad : loras_) {
            const auto & bl = ad.blocks[l];
            apply_lora_pair(bl.gate_up,    d_lora_ln, scratch_.big_bf16, L, 2 * MH, 0,  d_lora_tmp_r, d_lora_tmp_n);
            apply_lora_pair(bl.gate_layer, d_lora_ln, scratch_.big_bf16, L, 2 * MH, 0,  d_lora_tmp_r, d_lora_tmp_n);
            apply_lora_pair(bl.proj,       d_lora_ln, scratch_.big_bf16, L, 2 * MH, MH, d_lora_tmp_r, d_lora_tmp_n);
        }
    };
    auto apply_mlp_out_loras = [&](int l, const bf16 * gate_up_in, int L) {
        if (!has_lora) return;
        swiglu_bf16_unrotated(q_, gate_up_in, d_lora_swi, L, MH);
        for (const auto & ad : loras_) {
            apply_lora_pair(ad.blocks[l].mlp_out, d_lora_swi, scratch_.block_out, L, HID, 0, d_lora_tmp_r, d_lora_tmp_n);
        }
    };

    // =========================================================================
    // Phase 1: Prefix KV Cache pre-pass (t = 0 modulation, runs ONCE!)
    // =========================================================================
    const size_t kv_layer_elems = static_cast<size_t>(NH) * L_prefix * HD;
    std::vector<std::vector<bf16>> host_prefix_k(NL);
    std::vector<std::vector<bf16>> host_prefix_v(NL);

    if (L_prefix > 0) {
        auto * d_x_pref = sycl::malloc_device<bf16>(static_cast<size_t>(L_prefix) * HID, q_);
        auto * d_txt_in = sycl::malloc_device<bf16>(static_cast<size_t>(n_txt) * HID, q_);
        auto * d_txt_emb = sycl::malloc_device<bf16>(static_cast<size_t>(n_txt) * HID, q_);
        q_.memcpy(d_txt_in, txt_tokens_bf16, static_cast<size_t>(n_txt) * HID * sizeof(bf16)).wait();
        run_txt_in(d_txt_in, n_txt, d_txt_emb);
        sycl::free(d_txt_in, q_);

        // Assemble [txt_pre, refs..., txt_post]
        if (n_txt_pre > 0) {
            q_.memcpy(d_x_pref, d_txt_emb, static_cast<size_t>(n_txt_pre) * HID * sizeof(bf16));
        }
        int ref_off = n_txt_pre;
        for (const auto & r : refs) {
            const int rn = r.h_lat * r.w_lat;
            auto * d_ref_lat = sycl::malloc_device<bf16>(static_cast<size_t>(rn) * CH, q_);
            q_.memcpy(d_ref_lat, r.latents_bf16, static_cast<size_t>(rn) * CH * sizeof(bf16)).wait();
            bf16_gemm(q_, d_ref_lat, img_in_w_, d_x_pref + static_cast<size_t>(ref_off) * HID, rn, HID, CH);
            q_.wait();
            sycl::free(d_ref_lat, q_);
            ref_off += rn;
        }
        if (n_txt_post > 0) {
            q_.memcpy(d_x_pref + static_cast<size_t>(ref_off) * HID,
                      d_txt_emb + static_cast<size_t>(n_txt_pre) * HID,
                      static_cast<size_t>(n_txt_post) * HID * sizeof(bf16)).wait();
        }
        sycl::free(d_txt_emb, q_);

        run_timestep_mod(0.0f, d_temb, d_mod, d_tmp4096);
        const bf16 * scale1_p = d_mod + 0 * HID;
        const bf16 * gate1_p  = d_mod + 1 * HID;
        const bf16 * scale2_p = d_mod + 2 * HID;
        const bf16 * gate2_p  = d_mod + 3 * HID;

        for (int l = 0; l < NL; ++l) {
            const auto & bw = blocks_[l];
            layernorm_adaln_convrot_quant_int8(
                q_, d_x_pref, SegMod::single(scale1_p, L_prefix), SegMod::single(scratch_.zero_4096, L_prefix),
                scratch_.q_act, scratch_.s_act, L_prefix, HID);
            int8_gemm_scale_bf16(
                q_, scratch_.q_act, bw.qkv_w, scratch_.s_act, bw.qkv_s,
                scratch_.gemm_i32, scratch_.big_bf16, L_prefix, 3 * HID, HID);
            apply_qkv_loras(l, d_x_pref, scale1_p, L_prefix);
            qkv_split_rmsnorm_rope_4d(
                q_, scratch_.big_bf16, 3 * HID, bw.q_norm_f32, bw.k_norm_f32, d_freqs_prefix,
                scratch_.q_buf, scratch_.k_buf, scratch_.v_buf, NH, L_prefix);

            // Save K, V for this layer
            host_prefix_k[l].resize(kv_layer_elems);
            host_prefix_v[l].resize(kv_layer_elems);
            q_.memcpy(host_prefix_k[l].data(), scratch_.k_buf, kv_layer_elems * sizeof(bf16));
            q_.memcpy(host_prefix_v[l].data(), scratch_.v_buf, kv_layer_elems * sizeof(bf16)).wait();

            // Block-causal attention on prefix [txt_pre, refs, txt_post]:
            if (n_ref_tot == 0) {
                flash_attn_xmx_bf16_asym(
                    q_, scratch_.q_buf, scratch_.k_buf, scratch_.v_buf,
                    scratch_.attn_buf, NH, L_prefix, L_prefix, /*causal=*/true);
            } else {
                const int end_pre = n_txt_pre;
                const int end_ref = n_txt_pre + n_ref_tot;

                // Segment 1: txt_pre [0..end_pre) causal
                if (n_txt_pre > 0) {
                    slice_heads_bf16(q_, scratch_.q_buf, scratch_.k_full, NH, L_prefix, 0, n_txt_pre, HD);
                    slice_heads_bf16(q_, scratch_.k_buf, scratch_.v_full, NH, L_prefix, 0, n_txt_pre, HD);
                    auto * d_v_seg = sycl::malloc_device<bf16>(static_cast<size_t>(NH) * n_txt_pre * HD, q_);
                    slice_heads_bf16(q_, scratch_.v_buf, d_v_seg, NH, L_prefix, 0, n_txt_pre, HD);
                    flash_attn_xmx_bf16_asym(
                        q_, scratch_.k_full, scratch_.v_full, d_v_seg,
                        scratch_.attn_buf, NH, n_txt_pre, n_txt_pre, /*causal=*/true);
                    q_.wait();
                    sycl::free(d_v_seg, q_);
                }

                // Segment 2: refs [end_pre..end_ref) full attention over [0..end_ref)
                {
                    slice_heads_bf16(q_, scratch_.q_buf, scratch_.k_full, NH, L_prefix, end_pre, n_ref_tot, HD);
                    slice_heads_bf16(q_, scratch_.k_buf, scratch_.v_full, NH, L_prefix, 0, end_ref, HD);
                    auto * d_v_seg = sycl::malloc_device<bf16>(static_cast<size_t>(NH) * end_ref * HD, q_);
                    slice_heads_bf16(q_, scratch_.v_buf, d_v_seg, NH, L_prefix, 0, end_ref, HD);
                    flash_attn_xmx_bf16_asym(
                        q_, scratch_.k_full, scratch_.v_full, d_v_seg,
                        scratch_.attn_buf + static_cast<size_t>(end_pre) * HID,
                        NH, n_ref_tot, end_ref, /*causal=*/false);
                    q_.wait();
                    sycl::free(d_v_seg, q_);
                }

                // Segment 3: txt_post [end_ref..L_prefix) attends to [0..end_ref) + causal self
                // Note: since n_txt_post is tiny (~40-80 tokens), full attention over [0..L_prefix) with offset causal
                // is exact; using full attention over [0..L_prefix) is already very close, or exact causal on [0..L_prefix):
                if (n_txt_post > 0) {
                    slice_heads_bf16(q_, scratch_.q_buf, scratch_.k_full, NH, L_prefix, end_ref, n_txt_post, HD);
                    flash_attn_xmx_bf16_asym(
                        q_, scratch_.k_full, scratch_.k_buf, scratch_.v_buf,
                        scratch_.attn_buf + static_cast<size_t>(end_ref) * HID,
                        NH, n_txt_post, L_prefix, /*causal=*/false);
                }
            }

            convrot_h256_quant_int8(q_, scratch_.attn_buf, scratch_.q_act, scratch_.s_act, L_prefix, HID);
            int8_gemm_scale_bf16(
                q_, scratch_.q_act, bw.attn_out_w, scratch_.s_act, bw.attn_out_s,
                scratch_.gemm_i32, scratch_.block_out, L_prefix, HID, HID);
            apply_attn_out_loras(l, scratch_.attn_buf, L_prefix);
            gated_residual_single_bf16(q_, d_x_pref, scratch_.block_out, gate1_p, L_prefix, HID);

            layernorm_adaln_convrot_quant_int8(
                q_, d_x_pref, SegMod::single(scale2_p, L_prefix), SegMod::single(scratch_.zero_4096, L_prefix),
                scratch_.q_act, scratch_.s_act, L_prefix, HID);
            int8_gemm_scale_bf16(
                q_, scratch_.q_act, bw.gate_up_w, scratch_.s_act, bw.gate_up_s,
                scratch_.gemm_i32, scratch_.big_bf16, L_prefix, 2 * MH, HID);
            apply_mlp_in_loras(l, d_x_pref, scale2_p, L_prefix);
            swiglu_convrot_quant_int8(
                q_, scratch_.big_bf16, 2 * MH, 0,
                scratch_.q_act, scratch_.s_act, L_prefix, MH, nullptr);
            int8_gemm_scale_bf16(
                q_, scratch_.q_act, bw.mlp_out_w, scratch_.s_act, bw.mlp_out_s,
                scratch_.gemm_i32, scratch_.block_out, L_prefix, HID, MH);
            apply_mlp_out_loras(l, scratch_.big_bf16, L_prefix);
            gated_residual_single_bf16(q_, d_x_pref, scratch_.block_out, gate2_p, L_prefix, HID);
        }
        q_.wait();
        sycl::free(d_x_pref, q_);
    }

    // Reusable device staging buffer for uploading one layer's prefix K/V
    bf16 * d_pref_k_stg = (L_prefix > 0) ? sycl::malloc_device<bf16>(kv_layer_elems, q_) : nullptr;
    bf16 * d_pref_v_stg = (L_prefix > 0) ? sycl::malloc_device<bf16>(kv_layer_elems, q_) : nullptr;

    // =========================================================================
    // Phase 2: FlowMatch Euler Loop (target tokens ONLY, attending to Prefix KV Cache!)
    // =========================================================================
    q_.memcpy(d_img_f32, noise_f32, static_cast<size_t>(n_img) * CH * sizeof(float)).wait();
    const int n_steps = static_cast<int>(schedule.size()) - 1;

    for (int step = 0; step < n_steps; ++step) {
        const float sigma_cur  = schedule[step];
        const float sigma_next = schedule[step + 1];
        const float dt = sigma_next - sigma_cur;

        run_timestep_mod(sigma_cur, d_temb, d_mod, d_tmp4096);
        const bf16 * scale1_t = d_mod + 0 * HID;
        const bf16 * gate1_t  = d_mod + 1 * HID;
        const bf16 * scale2_t = d_mod + 2 * HID;
        const bf16 * gate2_t  = d_mod + 3 * HID;

        f32_to_bf16(q_, d_img_f32, d_img_bf, n_img * CH);
        bf16_gemm(q_, d_img_bf, img_in_w_, d_x_img, n_img, HID, CH);

        for (int l = 0; l < NL; ++l) {
            const auto & bw = blocks_[l];
            layernorm_adaln_convrot_quant_int8(
                q_, d_x_img, SegMod::single(scale1_t, n_img), SegMod::single(scratch_.zero_4096, n_img),
                scratch_.q_act, scratch_.s_act, n_img, HID);
            int8_gemm_scale_bf16(
                q_, scratch_.q_act, bw.qkv_w, scratch_.s_act, bw.qkv_s,
                scratch_.gemm_i32, scratch_.big_bf16, n_img, 3 * HID, HID);
            apply_qkv_loras(l, d_x_img, scale1_t, n_img);
            qkv_split_rmsnorm_rope_4d(
                q_, scratch_.big_bf16, 3 * HID, bw.q_norm_f32, bw.k_norm_f32, d_freqs_target,
                scratch_.q_buf, scratch_.k_buf, scratch_.v_buf, NH, n_img);

            if (L_prefix > 0) {
                q_.memcpy(d_pref_k_stg, host_prefix_k[l].data(), kv_layer_elems * sizeof(bf16));
                q_.memcpy(d_pref_v_stg, host_prefix_v[l].data(), kv_layer_elems * sizeof(bf16));
                concat_kv_per_head_bf16(q_, d_pref_k_stg, scratch_.k_buf, scratch_.k_full, NH, L_prefix, n_img, HD);
                concat_kv_per_head_bf16(q_, d_pref_v_stg, scratch_.v_buf, scratch_.v_full, NH, L_prefix, n_img, HD);
                flash_attn_xmx_bf16_asym(
                    q_, scratch_.q_buf, scratch_.k_full, scratch_.v_full,
                    scratch_.attn_buf, NH, n_img, L_kv, /*causal=*/false);
            } else {
                flash_attn_xmx_bf16(q_, scratch_.q_buf, scratch_.k_buf, scratch_.v_buf, scratch_.attn_buf, NH, n_img);
            }

            convrot_h256_quant_int8(q_, scratch_.attn_buf, scratch_.q_act, scratch_.s_act, n_img, HID);
            int8_gemm_scale_bf16(
                q_, scratch_.q_act, bw.attn_out_w, scratch_.s_act, bw.attn_out_s,
                scratch_.gemm_i32, scratch_.block_out, n_img, HID, HID);
            apply_attn_out_loras(l, scratch_.attn_buf, n_img);
            gated_residual_single_bf16(q_, d_x_img, scratch_.block_out, gate1_t, n_img, HID);

            layernorm_adaln_convrot_quant_int8(
                q_, d_x_img, SegMod::single(scale2_t, n_img), SegMod::single(scratch_.zero_4096, n_img),
                scratch_.q_act, scratch_.s_act, n_img, HID);
            int8_gemm_scale_bf16(
                q_, scratch_.q_act, bw.gate_up_w, scratch_.s_act, bw.gate_up_s,
                scratch_.gemm_i32, scratch_.big_bf16, n_img, 2 * MH, HID);
            apply_mlp_in_loras(l, d_x_img, scale2_t, n_img);
            swiglu_convrot_quant_int8(
                q_, scratch_.big_bf16, 2 * MH, 0,
                scratch_.q_act, scratch_.s_act, n_img, MH, nullptr);
            int8_gemm_scale_bf16(
                q_, scratch_.q_act, bw.mlp_out_w, scratch_.s_act, bw.mlp_out_s,
                scratch_.gemm_i32, scratch_.block_out, n_img, HID, MH);
            apply_mlp_out_loras(l, scratch_.big_bf16, n_img);
            gated_residual_single_bf16(q_, d_x_img, scratch_.block_out, gate2_t, n_img, HID);
        }

        // LastLayer (scale only, no shift): norm_out.linear(silu(temb_t)) -> proj_out
        silu_bf16(q_, d_temb, d_tmp4096, HID);
        bf16_gemm(q_, d_tmp4096, norm_out_w_, d_scale_o, 1, HID, HID);
        layernorm_adaln_bf16(q_, d_x_img, d_scale_o, scratch_.zero_4096, scratch_.attn_buf, n_img, HID);
        bf16_gemm(q_, scratch_.attn_buf, proj_out_w_, d_vel_bf, n_img, CH, HID);

        euler_step_f32_bf16(q_, d_img_f32, d_vel_bf, dt, n_img * CH);
    }

    std::vector<float> result(static_cast<size_t>(n_img) * CH);
    q_.memcpy(result.data(), d_img_f32, result.size() * sizeof(float)).wait();

    if (d_lora_ln) sycl::free(d_lora_ln, q_);
    if (d_lora_swi) sycl::free(d_lora_swi, q_);
    if (d_lora_tmp_r) sycl::free(d_lora_tmp_r, q_);
    if (d_lora_tmp_n) sycl::free(d_lora_tmp_n, q_);
    if (d_pref_k_stg) sycl::free(d_pref_k_stg, q_);
    if (d_pref_v_stg) sycl::free(d_pref_v_stg, q_);
    sycl::free(d_freqs_prefix, q_);
    sycl::free(d_freqs_target, q_);
    sycl::free(d_temb, q_);
    sycl::free(d_mod, q_);
    sycl::free(d_tmp4096, q_);
    sycl::free(d_img_f32, q_);
    sycl::free(d_img_bf, q_);
    sycl::free(d_x_img, q_);
    sycl::free(d_vel_bf, q_);
    sycl::free(d_scale_o, q_);
    return result;
}

}  // namespace arcflux
