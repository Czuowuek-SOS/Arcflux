// Native SYCL / oneMKL FLUX.3 Image Klein INT8-ConvRot DiT engine.
#include "flux3_dit.h"
#include "safetensors_mmap.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace arcflux {

std::vector<float> compute_rope_embed_4d_fp32(const float * ids, int L) {
    // AXES_DIM = (32, 32, 32, 32), each axis contributes 16 (2x2) rotation blocks -> 64 blocks * 4 floats per token.
    std::vector<float> out(static_cast<size_t>(L) * 64 * 4);
    float inv_freq[16];
    for (int j = 0; j < 16; ++j) {
        inv_freq[j] = 1.0f / std::pow(Flux3Config::THETA, static_cast<float>(2 * j) / 32.0f);
    }
    for (int l = 0; l < L; ++l) {
        float * dst = out.data() + static_cast<size_t>(l) * 64 * 4;
        for (int axis = 0; axis < 4; ++axis) {
            const float pos = ids[l * 4 + axis];
            for (int j = 0; j < 16; ++j) {
                const float ang = pos * inv_freq[j];
                const float c = std::cos(ang);
                const float s = std::sin(ang);
                float * p = dst + (axis * 16 + j) * 4;
                p[0] = c;
                p[1] = -s;
                p[2] = s;
                p[3] = c;
            }
        }
    }
    return out;
}

std::vector<float> make_flux3_schedule(int steps, float alpha) {
    std::vector<float> ts(steps + 1);
    for (int i = 0; i <= steps; ++i) {
        const float x = 1.0f - static_cast<float>(i) / static_cast<float>(steps);
        ts[i] = alpha * x / (1.0f + (alpha - 1.0f) * x);
    }
    return ts;
}

std::vector<bf16> make_timestep_embed(float t) {
    constexpr int DIM = Flux3Config::TIME_DIM;
    constexpr int HALF = DIM / 2;
    std::vector<bf16> out(DIM);
    const float t_scaled = 1000.0f * t;
    const float log_p = std::log(10000.0f);
    for (int i = 0; i < HALF; ++i) {
        const float freq = std::exp(-log_p * static_cast<float>(i) / static_cast<float>(HALF));
        const float arg = t_scaled * freq;
        out[i] = static_cast<bf16>(std::cos(arg));
        out[HALF + i] = static_cast<bf16>(std::sin(arg));
    }
    return out;
}

namespace {

template <typename T>
T * alloc_dev(sycl::queue & q, size_t count, std::vector<void *> & owned, size_t & total_bytes) {
    T * p = sycl::malloc_device<T>(count, q);
    if (!p) throw std::runtime_error("Flux3DiT: sycl::malloc_device failed");
    owned.push_back(p);
    total_bytes += count * sizeof(T);
    return p;
}

bf16 * load_bf16_tensor(
    sycl::queue & q,
    const SafeTensorsFile & sf,
    const std::string & name,
    std::vector<void *> & owned,
    size_t & total_bytes) {
    const auto & tv = sf.get(name);
    if (tv.dtype != DType::BF16) {
        throw std::runtime_error("Flux3DiT: expected BF16 for '" + name + "', got " + dtype_name(tv.dtype));
    }
    const size_t n = static_cast<size_t>(tv.n_elements());
    bf16 * p = alloc_dev<bf16>(q, n, owned, total_bytes);
    q.memcpy(p, tv.data, tv.n_bytes).wait();
    sf.release(tv.data, tv.n_bytes);
    return p;
}

float * load_scale_f32(
    sycl::queue & q,
    const SafeTensorsFile & sf,
    const std::string & name,
    std::vector<void *> & owned,
    size_t & total_bytes) {
    const auto & tv = sf.get(name);
    const size_t n = static_cast<size_t>(tv.n_elements());
    float * p = alloc_dev<float>(q, n, owned, total_bytes);
    if (tv.dtype == DType::F32) {
        q.memcpy(p, tv.data, tv.n_bytes).wait();
    } else if (tv.dtype == DType::BF16) {
        std::vector<float> tmp(n);
        const auto * src = reinterpret_cast<const bf16 *>(tv.data);
        for (size_t i = 0; i < n; ++i) tmp[i] = static_cast<float>(src[i]);
        q.memcpy(p, tmp.data(), n * sizeof(float)).wait();
    } else {
        throw std::runtime_error("Flux3DiT: unexpected scale dtype for '" + name + "'");
    }
    sf.release(tv.data, tv.n_bytes);
    return p;
}

}  // namespace

Flux3DiT::Flux3DiT(sycl::queue & q, const std::string & safetensors_path) : q_(q) {
    SafeTensorsFile sf(safetensors_path);

    auto load_block = [&](const std::string & pref, BlockWeights & b) {
        const auto & w_qkv = sf.get(pref + "qkv.weight");
        const auto & s_qkv = sf.get(pref + "qkv.weight_scale");
        const auto & w_mlp = sf.get(pref + "mlp_in.weight");
        const auto & s_mlp = sf.get(pref + "mlp_in.weight_scale");

        const size_t qkv_elems = static_cast<size_t>(w_qkv.n_elements());
        const size_t mlp_elems = static_cast<size_t>(w_mlp.n_elements());
        b.qkv_mlp_w = alloc_dev<int8_t>(q_, qkv_elems + mlp_elems, owned_ptrs_, weight_bytes_);
        q_.memcpy(b.qkv_mlp_w, w_qkv.data, w_qkv.n_bytes);
        q_.memcpy(b.qkv_mlp_w + qkv_elems, w_mlp.data, w_mlp.n_bytes);

        const size_t sq_n = static_cast<size_t>(s_qkv.n_elements());
        const size_t sm_n = static_cast<size_t>(s_mlp.n_elements());
        b.qkv_mlp_s = alloc_dev<float>(q_, sq_n + sm_n, owned_ptrs_, weight_bytes_);
        q_.memcpy(b.qkv_mlp_s, s_qkv.data, s_qkv.n_bytes);
        q_.memcpy(b.qkv_mlp_s + sq_n, s_mlp.data, s_mlp.n_bytes);

        const auto & w_ao = sf.get(pref + "attn_out.weight");
        b.attn_out_w = alloc_dev<int8_t>(q_, static_cast<size_t>(w_ao.n_elements()), owned_ptrs_, weight_bytes_);
        q_.memcpy(b.attn_out_w, w_ao.data, w_ao.n_bytes);
        b.attn_out_s = load_scale_f32(q_, sf, pref + "attn_out.weight_scale", owned_ptrs_, weight_bytes_);

        const auto & w_mo = sf.get(pref + "mlp_out.weight");
        b.mlp_out_w = alloc_dev<int8_t>(q_, static_cast<size_t>(w_mo.n_elements()), owned_ptrs_, weight_bytes_);
        q_.memcpy(b.mlp_out_w, w_mo.data, w_mo.n_bytes);
        b.mlp_out_s = load_scale_f32(q_, sf, pref + "mlp_out.weight_scale", owned_ptrs_, weight_bytes_);

        b.q_norm_s = load_scale_f32(q_, sf, pref + "norm.query_norm.scale", owned_ptrs_, weight_bytes_);
        b.k_norm_s = load_scale_f32(q_, sf, pref + "norm.key_norm.scale", owned_ptrs_, weight_bytes_);

        q_.wait();
        sf.release(w_qkv.data, w_qkv.n_bytes);
        sf.release(w_mlp.data, w_mlp.n_bytes);
        sf.release(w_ao.data, w_ao.n_bytes);
        sf.release(w_mo.data, w_mo.n_bytes);
    };

    for (int d = 0; d < Flux3Config::DEPTH; ++d) {
        load_block("content_mode_blocks.image." + std::to_string(d) + ".", img_blocks_[d]);
        load_block("content_mode_blocks.image_cond." + std::to_string(d) + ".", cond_blocks_[d]);
        load_block("txt_mode_blocks." + std::to_string(d) + ".", txt_blocks_[d]);
    }
    for (int d = 0; d < Flux3Config::DEPTH_SINGLE; ++d) {
        load_block("single_blocks." + std::to_string(d) + ".", single_blocks_[d]);
    }

    emb_in_img_ = load_bf16_tensor(q_, sf, "emb_in.image.weight", owned_ptrs_, weight_bytes_);
    emb_in_cond_ = load_bf16_tensor(q_, sf, "emb_in.image_cond.weight", owned_ptrs_, weight_bytes_);
    txt_in_ = load_bf16_tensor(q_, sf, "txt_in.weight", owned_ptrs_, weight_bytes_);
    time_in_w0_ = load_bf16_tensor(q_, sf, "time_in.in_layer.weight", owned_ptrs_, weight_bytes_);
    time_in_w1_ = load_bf16_tensor(q_, sf, "time_in.out_layer.weight", owned_ptrs_, weight_bytes_);
    ref_time_in_w0_ = load_bf16_tensor(q_, sf, "ref_time_in.in_layer.weight", owned_ptrs_, weight_bytes_);
    ref_time_in_w1_ = load_bf16_tensor(q_, sf, "ref_time_in.out_layer.weight", owned_ptrs_, weight_bytes_);
    early_mod_img_ = load_bf16_tensor(q_, sf, "early_stream_modulations.image.lin.weight", owned_ptrs_, weight_bytes_);
    early_mod_cond_ = load_bf16_tensor(q_, sf, "early_stream_modulations.image_cond.lin.weight", owned_ptrs_, weight_bytes_);
    early_mod_txt_ = load_bf16_tensor(q_, sf, "early_stream_modulations.txt.lin.weight", owned_ptrs_, weight_bytes_);
    single_mod_img_ = load_bf16_tensor(q_, sf, "single_stream_modulations.image.lin.weight", owned_ptrs_, weight_bytes_);
    single_mod_cond_ = load_bf16_tensor(q_, sf, "single_stream_modulations.image_cond.lin.weight", owned_ptrs_, weight_bytes_);
    single_mod_txt_ = load_bf16_tensor(q_, sf, "single_stream_modulations.txt.lin.weight", owned_ptrs_, weight_bytes_);
    final_adaln_w_ = load_bf16_tensor(q_, sf, "final_layer.image.adaLN_modulation.1.weight", owned_ptrs_, weight_bytes_);
    final_linear_w_ = load_bf16_tensor(q_, sf, "final_layer.image.linear.weight", owned_ptrs_, weight_bytes_);
}

Flux3DiT::~Flux3DiT() {
    free_scratch();
    for (void * p : owned_ptrs_) sycl::free(p, q_);
}

void Flux3DiT::free_scratch() {
    auto fr = [&](auto *& p) { if (p) { sycl::free(p, q_); p = nullptr; } };
    fr(scratch_.fused);
    fr(scratch_.gemm_i32);
    fr(scratch_.q_act);
    fr(scratch_.s_act);
    fr(scratch_.swiglu_tmp);
    fr(scratch_.q_buf);
    fr(scratch_.k_buf);
    fr(scratch_.v_buf);
    fr(scratch_.attn_buf);
    fr(scratch_.attn_out);
    fr(scratch_.mlp_out);
    scratch_.max_tokens = 0;
}

void Flux3DiT::ensure_scratch(int max_tokens) {
    if (scratch_.max_tokens >= max_tokens) return;
    free_scratch();
    const size_t M = static_cast<size_t>(max_tokens);
    scratch_.fused      = sycl::malloc_device<bf16>(M * 27648, q_);
    scratch_.gemm_i32   = sycl::malloc_device<int32_t>(M * 27648, q_);
    scratch_.q_act      = sycl::malloc_device<int8_t>(M * Flux3Config::MLP_HIDDEN, q_);
    scratch_.s_act      = sycl::malloc_device<float>(M, q_);
    scratch_.swiglu_tmp = nullptr;  // K=9216 runs fully in 36 KB SLM on Xe2!
    scratch_.q_buf      = sycl::malloc_device<bf16>(M * Flux3Config::HIDDEN, q_);
    scratch_.k_buf      = sycl::malloc_device<bf16>(M * Flux3Config::HIDDEN, q_);
    scratch_.v_buf      = sycl::malloc_device<bf16>(M * Flux3Config::HIDDEN, q_);
    scratch_.attn_buf   = sycl::malloc_device<bf16>(M * Flux3Config::HIDDEN, q_);
    scratch_.attn_out   = sycl::malloc_device<bf16>(M * Flux3Config::HIDDEN, q_);
    scratch_.mlp_out    = sycl::malloc_device<bf16>(M * Flux3Config::HIDDEN, q_);
    scratch_.max_tokens = max_tokens;
}

void Flux3DiT::run_mlp_embedder(const bf16 * w_in, const bf16 * w_out, const bf16 * in_256, bf16 * tmp_3072, bf16 * out_3072) {
    bf16_gemm(q_, in_256, w_in, tmp_3072, 1, Flux3Config::HIDDEN, Flux3Config::TIME_DIM);
    silu_bf16(q_, tmp_3072, tmp_3072, Flux3Config::HIDDEN);
    bf16_gemm(q_, tmp_3072, w_out, out_3072, 1, Flux3Config::HIDDEN, Flux3Config::HIDDEN);
}

void Flux3DiT::run_mode_mod(const bf16 * w_9216, const bf16 * vec_3072, bf16 * tmp_3072, bf16 * out_9216) {
    silu_bf16(q_, vec_3072, tmp_3072, Flux3Config::HIDDEN);
    bf16_gemm(q_, tmp_3072, w_9216, out_9216, 1, 3 * Flux3Config::HIDDEN, Flux3Config::HIDDEN);
}

void Flux3DiT::run_block(
    const BlockWeights & blk,
    bf16 * x,
    const float * freqs_dev,
    SegMod shift_mod,
    SegMod scale_mod,
    SegMod gate_mod,
    int L) {
    constexpr int H = Flux3Config::HEADS;
    constexpr int HID = Flux3Config::HIDDEN;
    constexpr int MLP = Flux3Config::MLP_HIDDEN;
    constexpr int FUSED_N = 3 * HID + 2 * MLP;  // 27648

    // 1. Fused LN + AdaLN + Radix-4 H256 + INT8 quant -> [L, 3072] int8
    layernorm_adaln_convrot_quant_int8(q_, x, scale_mod, shift_mod, scratch_.q_act, scratch_.s_act, L, HID);

    // 2. Fused [QKV; MLP_in] INT8 GEMM -> scratch_.fused [L, 27648] bf16
    int8_gemm_scale_bf16(
        q_, scratch_.q_act, blk.qkv_mlp_w, scratch_.s_act, blk.qkv_mlp_s,
        scratch_.gemm_i32, scratch_.fused, L, FUSED_N, HID);

    // 3. Fused QKV split + QK-RMSNorm + 4D RoPE -> [H, L, 128] Q, K, V
    qkv_split_rmsnorm_rope_4d(
        q_, scratch_.fused, FUSED_N, blk.q_norm_s, blk.k_norm_s, freqs_dev,
        scratch_.q_buf, scratch_.k_buf, scratch_.v_buf, H, L);

    // 4. Bidirectional XMX FlashAttention -> scratch_.attn_buf [L, 3072] bf16
    flash_attn_xmx_bf16(q_, scratch_.q_buf, scratch_.k_buf, scratch_.v_buf, scratch_.attn_buf, H, L);

    // 5. Attention output projection: H256+INT8 quant -> INT8 GEMM -> scratch_.attn_out [L, 3072]
    convrot_h256_quant_int8(q_, scratch_.attn_buf, scratch_.q_act, scratch_.s_act, L, HID);
    int8_gemm_scale_bf16(
        q_, scratch_.q_act, blk.attn_out_w, scratch_.s_act, blk.attn_out_s,
        scratch_.gemm_i32, scratch_.attn_out, L, HID, HID);

    // 6. MLP output projection: fused SwiGLU + H256 + INT8 quant (reading directly from scratch_.fused[:, 9216:]) -> INT8 GEMM
    swiglu_convrot_quant_int8(
        q_, scratch_.fused, FUSED_N, 3 * HID, scratch_.q_act, scratch_.s_act, L, MLP, scratch_.swiglu_tmp);
    int8_gemm_scale_bf16(
        q_, scratch_.q_act, blk.mlp_out_w, scratch_.s_act, blk.mlp_out_s,
        scratch_.gemm_i32, scratch_.mlp_out, L, HID, MLP);

    // 7. Fused gated residual: x += gate * (attn_out + mlp_out)
    gated_residual_add(q_, x, scratch_.attn_out, scratch_.mlp_out, gate_mod, L, HID);
}

std::vector<float> Flux3DiT::denoise(
    const float * image_noise_f32,
    const float * image_ids,
    int n_img,
    const bf16 * txt_tokens_bf16,
    const float * txt_ids,
    int n_txt,
    const bf16 * cond_tokens_bf16,
    const float * cond_ids,
    int n_cond,
    const std::vector<float> & schedule,
    const std::string & cond_cache_key,
    bool * cond_cache_hit) {
    constexpr int HID = Flux3Config::HIDDEN;
    constexpr int CH = Flux3Config::LATENT_CHANNELS;
    const bool has_cond = (n_cond > 0 && cond_tokens_bf16 && cond_ids);
    const int n_joint = n_img + (has_cond ? n_cond : 0) + n_txt;
    ensure_scratch(n_joint);

    // Precompute 4D RoPE on host (FP32) and upload once
    auto h_freqs_img = compute_rope_embed_4d_fp32(image_ids, n_img);
    auto h_freqs_txt = compute_rope_embed_4d_fp32(txt_ids, n_txt);
    std::vector<float> h_freqs_cond;
    std::vector<float> h_joint_ids(static_cast<size_t>(n_joint) * 4);
    std::memcpy(h_joint_ids.data(), image_ids, static_cast<size_t>(n_img) * 4 * sizeof(float));
    int off_id = n_img;
    if (has_cond) {
        h_freqs_cond = compute_rope_embed_4d_fp32(cond_ids, n_cond);
        std::memcpy(h_joint_ids.data() + static_cast<size_t>(off_id) * 4, cond_ids, static_cast<size_t>(n_cond) * 4 * sizeof(float));
        off_id += n_cond;
    }
    std::memcpy(h_joint_ids.data() + static_cast<size_t>(off_id) * 4, txt_ids, static_cast<size_t>(n_txt) * 4 * sizeof(float));
    auto h_freqs_joint = compute_rope_embed_4d_fp32(h_joint_ids.data(), n_joint);

    auto * d_freqs_img   = sycl::malloc_device<float>(h_freqs_img.size(), q_);
    auto * d_freqs_txt   = sycl::malloc_device<float>(h_freqs_txt.size(), q_);
    auto * d_freqs_cond  = has_cond ? sycl::malloc_device<float>(h_freqs_cond.size(), q_) : nullptr;
    auto * d_freqs_joint = sycl::malloc_device<float>(h_freqs_joint.size(), q_);
    q_.memcpy(d_freqs_img, h_freqs_img.data(), h_freqs_img.size() * sizeof(float));
    q_.memcpy(d_freqs_txt, h_freqs_txt.data(), h_freqs_txt.size() * sizeof(float));
    if (has_cond) q_.memcpy(d_freqs_cond, h_freqs_cond.data(), h_freqs_cond.size() * sizeof(float));
    q_.memcpy(d_freqs_joint, h_freqs_joint.data(), h_freqs_joint.size() * sizeof(float)).wait();

    // Static projections computed ONCE per image
    auto * d_txt_raw  = sycl::malloc_device<bf16>(static_cast<size_t>(n_txt) * Flux3Config::TXT_DIM, q_);
    auto * d_txt_base = sycl::malloc_device<bf16>(static_cast<size_t>(n_txt) * HID, q_);
    q_.memcpy(d_txt_raw, txt_tokens_bf16, static_cast<size_t>(n_txt) * Flux3Config::TXT_DIM * sizeof(bf16));
    bf16_gemm(q_, d_txt_raw, txt_in_, d_txt_base, n_txt, HID, Flux3Config::TXT_DIM);
    q_.wait();
    sycl::free(d_txt_raw, q_);

    bf16 * d_cond_base = nullptr;
    if (has_cond) {
        auto * d_cond_raw = sycl::malloc_device<bf16>(static_cast<size_t>(n_cond) * CH, q_);
        d_cond_base = sycl::malloc_device<bf16>(static_cast<size_t>(n_cond) * HID, q_);
        q_.memcpy(d_cond_raw, cond_tokens_bf16, static_cast<size_t>(n_cond) * CH * sizeof(bf16));
        bf16_gemm(q_, d_cond_raw, emb_in_cond_, d_cond_base, n_cond, HID, CH);
        q_.wait();
        sycl::free(d_cond_raw, q_);
    }

    // Per-step working buffers
    auto * d_img_f32  = sycl::malloc_device<float>(static_cast<size_t>(n_img) * CH, q_);
    auto * d_img_bf16 = sycl::malloc_device<bf16>(static_cast<size_t>(n_img) * CH, q_);
    auto * d_vel_bf16 = sycl::malloc_device<bf16>(static_cast<size_t>(n_img) * CH, q_);
    auto * d_h_joint  = sycl::malloc_device<bf16>(static_cast<size_t>(n_joint) * HID, q_);
    q_.memcpy(d_img_f32, image_noise_f32, static_cast<size_t>(n_img) * CH * sizeof(float));

    // Small modulation & timestep buffers (all tiny)
    auto * d_temb       = sycl::malloc_device<bf16>(Flux3Config::TIME_DIM, q_);
    auto * d_tmp3072    = sycl::malloc_device<bf16>(HID, q_);
    auto * d_clean_base = sycl::malloc_device<bf16>(HID, q_);
    auto * d_ref_vec    = sycl::malloc_device<bf16>(HID, q_);
    auto * d_vec_img    = sycl::malloc_device<bf16>(HID, q_);
    auto * d_vec_clean  = sycl::malloc_device<bf16>(HID, q_);
    auto * d_e_img      = sycl::malloc_device<bf16>(3 * HID, q_);
    auto * d_e_cond     = sycl::malloc_device<bf16>(3 * HID, q_);
    auto * d_e_txt      = sycl::malloc_device<bf16>(3 * HID, q_);
    auto * d_s_img      = sycl::malloc_device<bf16>(3 * HID, q_);
    auto * d_s_cond     = sycl::malloc_device<bf16>(3 * HID, q_);
    auto * d_s_txt      = sycl::malloc_device<bf16>(3 * HID, q_);
    auto * d_final_mod  = sycl::malloc_device<bf16>(2 * HID, q_);

    // clean_time_base = time_in(timestep_embedding(0.0))
    auto h_zero = make_timestep_embed(0.0f);
    q_.memcpy(d_temb, h_zero.data(), h_zero.size() * sizeof(bf16)).wait();
    run_mlp_embedder(time_in_w0_, time_in_w1_, d_temb, d_tmp3072, d_clean_base);

    const int n_steps = static_cast<int>(schedule.size()) - 1;
    bf16 * x_img_ptr  = d_h_joint;
    bf16 * x_cond_ptr = d_h_joint + static_cast<size_t>(n_img) * HID;
    bf16 * x_txt_ptr  = d_h_joint + static_cast<size_t>(n_img + (has_cond ? n_cond : 0)) * HID;

    // Tier-2 cache lookup for early cond_blocks_[0..4]
    std::string full_cond_key;
    const std::vector<std::vector<bf16>> * cached_cond_steps = nullptr;
    std::vector<std::vector<bf16>> recording_cond_steps;
    const bool use_cond_cache = has_cond && !cond_cache_key.empty();
    if (cond_cache_hit) *cond_cache_hit = false;
    if (use_cond_cache) {
        full_cond_key = cond_cache_key + ":s" + std::to_string(n_steps);
        if (auto it = cond_block_cache_.find(full_cond_key);
            it != cond_block_cache_.end() && static_cast<int>(it->second.size()) == n_steps) {
            cached_cond_steps = &it->second;
            if (cond_cache_hit) *cond_cache_hit = true;
        } else {
            recording_cond_steps.resize(n_steps);
        }
    }

    for (int step = 0; step < n_steps; ++step) {
        const float t_cur = schedule[step];
        const float t_next = schedule[step + 1];
        const float dt = t_next - t_cur;

        // ref_vec = ref_time_in(t_next)
        auto h_tn = make_timestep_embed(t_next);
        q_.memcpy(d_temb, h_tn.data(), h_tn.size() * sizeof(bf16)).wait();
        run_mlp_embedder(ref_time_in_w0_, ref_time_in_w1_, d_temb, d_tmp3072, d_ref_vec);

        // vec_img = time_in(t_cur) + ref_vec; vec_clean = clean_time_base + ref_vec
        auto h_tc = make_timestep_embed(t_cur);
        q_.memcpy(d_temb, h_tc.data(), h_tc.size() * sizeof(bf16)).wait();
        run_mlp_embedder(time_in_w0_, time_in_w1_, d_temb, d_tmp3072, d_vec_img);
        add_bf16(q_, d_vec_img, d_ref_vec, d_vec_img, HID);
        add_bf16(q_, d_clean_base, d_ref_vec, d_vec_clean, HID);

        // Stream modulations (shift, scale, gate packed as [0..3071], [3072..6143], [6144..9215])
        run_mode_mod(early_mod_img_, d_vec_img, d_tmp3072, d_e_img);
        run_mode_mod(early_mod_txt_, d_vec_clean, d_tmp3072, d_e_txt);
        run_mode_mod(single_mod_img_, d_vec_img, d_tmp3072, d_s_img);
        run_mode_mod(single_mod_txt_, d_vec_clean, d_tmp3072, d_s_txt);
        if (has_cond) {
            run_mode_mod(early_mod_cond_, d_vec_clean, d_tmp3072, d_e_cond);
            run_mode_mod(single_mod_cond_, d_vec_clean, d_tmp3072, d_s_cond);
        }

        // Initialize streams directly inside d_h_joint (zero concat copy needed before single_blocks!)
        f32_to_bf16(q_, d_img_f32, d_img_bf16, n_img * CH);
        bf16_gemm(q_, d_img_bf16, emb_in_img_, x_img_ptr, n_img, HID, CH);
        if (has_cond) {
            if (cached_cond_steps) {
                q_.memcpy(x_cond_ptr, (*cached_cond_steps)[step].data(),
                          static_cast<size_t>(n_cond) * HID * sizeof(bf16));
            } else {
                q_.memcpy(x_cond_ptr, d_cond_base, static_cast<size_t>(n_cond) * HID * sizeof(bf16));
            }
        }
        q_.memcpy(x_txt_ptr, d_txt_base, static_cast<size_t>(n_txt) * HID * sizeof(bf16));

        // 5 early modality-specific blocks
        for (int d = 0; d < Flux3Config::DEPTH; ++d) {
            run_block(img_blocks_[d], x_img_ptr, d_freqs_img,
                      SegMod::single(d_e_img, n_img),
                      SegMod::single(d_e_img + HID, n_img),
                      SegMod::single(d_e_img + 2 * HID, n_img), n_img);
            if (has_cond && !cached_cond_steps) {
                run_block(cond_blocks_[d], x_cond_ptr, d_freqs_cond,
                          SegMod::single(d_e_cond, n_cond),
                          SegMod::single(d_e_cond + HID, n_cond),
                          SegMod::single(d_e_cond + 2 * HID, n_cond), n_cond);
            }
            run_block(txt_blocks_[d], x_txt_ptr, d_freqs_txt,
                      SegMod::single(d_e_txt, n_txt),
                      SegMod::single(d_e_txt + HID, n_txt),
                      SegMod::single(d_e_txt + 2 * HID, n_txt), n_txt);
        }

        if (use_cond_cache && !cached_cond_steps) {
            auto & dst = recording_cond_steps[step];
            dst.resize(static_cast<size_t>(n_cond) * HID);
            q_.memcpy(dst.data(), x_cond_ptr, dst.size() * sizeof(bf16)).wait();
        }

        // 28 joint single_blocks (d_h_joint is already [image, image_cond?, txt]!)
        const int end0 = n_img;
        const int end1 = n_img + (has_cond ? n_cond : 0);
        const SegMod j_shift{d_s_img, has_cond ? d_s_cond : d_s_txt, d_s_txt, end0, end1};
        const SegMod j_scale{d_s_img + HID, has_cond ? (d_s_cond + HID) : (d_s_txt + HID), d_s_txt + HID, end0, end1};
        const SegMod j_gate{d_s_img + 2 * HID, has_cond ? (d_s_cond + 2 * HID) : (d_s_txt + 2 * HID), d_s_txt + 2 * HID, end0, end1};

        for (int d = 0; d < Flux3Config::DEPTH_SINGLE; ++d) {
            run_block(single_blocks_[d], d_h_joint, d_freqs_joint, j_shift, j_scale, j_gate, n_joint);
        }

        // LastLayer on h[:n_img]: shift, scale = adaLN(silu(vec_img)) -> linear(mod(ln(h)))
        silu_bf16(q_, d_vec_img, d_tmp3072, HID);
        bf16_gemm(q_, d_tmp3072, final_adaln_w_, d_final_mod, 1, 2 * HID, HID);
        layernorm_adaln_bf16(q_, x_img_ptr, d_final_mod + HID, d_final_mod, scratch_.attn_buf, n_img, HID);
        bf16_gemm(q_, scratch_.attn_buf, final_linear_w_, d_vel_bf16, n_img, CH, HID);

        // Euler step in FP32
        euler_step_f32_bf16(q_, d_img_f32, d_vel_bf16, dt, n_img * CH);
    }

    if (use_cond_cache && !cached_cond_steps) {
        if (cond_block_cache_.size() >= 4) cond_block_cache_.clear();
        cond_block_cache_.emplace(full_cond_key, std::move(recording_cond_steps));
    }

    std::vector<float> result(static_cast<size_t>(n_img) * CH);
    q_.memcpy(result.data(), d_img_f32, result.size() * sizeof(float)).wait();

    // Free per-call temporary buffers
    sycl::free(d_freqs_img, q_); sycl::free(d_freqs_txt, q_);
    if (d_freqs_cond) sycl::free(d_freqs_cond, q_);
    sycl::free(d_freqs_joint, q_);
    sycl::free(d_txt_base, q_);
    if (d_cond_base) sycl::free(d_cond_base, q_);
    sycl::free(d_img_f32, q_); sycl::free(d_img_bf16, q_); sycl::free(d_vel_bf16, q_);
    sycl::free(d_h_joint, q_);
    sycl::free(d_temb, q_); sycl::free(d_tmp3072, q_);
    sycl::free(d_clean_base, q_); sycl::free(d_ref_vec, q_);
    sycl::free(d_vec_img, q_); sycl::free(d_vec_clean, q_);
    sycl::free(d_e_img, q_); sycl::free(d_e_cond, q_); sycl::free(d_e_txt, q_);
    sycl::free(d_s_img, q_); sycl::free(d_s_cond, q_); sycl::free(d_s_txt, q_);
    sycl::free(d_final_mod, q_);

    return result;
}

}  // namespace arcflux
