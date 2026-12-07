// Native SYCL / oneMKL FLUX.3 Image Klein INT8-ConvRot DiT engine.
#pragma once

#include "kernels.h"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace arcflux {

struct Flux3Config {
    static constexpr int HIDDEN = 3072;
    static constexpr int HEADS = 24;
    static constexpr int HEAD_DIM = 128;
    static constexpr int MLP_HIDDEN = 9216;
    static constexpr int DEPTH = 5;
    static constexpr int DEPTH_SINGLE = 28;
    static constexpr int LATENT_CHANNELS = 128;
    static constexpr int TXT_DIM = 20480;
    static constexpr int TIME_DIM = 256;
    static constexpr float THETA = 10000.0f;
};

// Host-side 4D RoPE precomputation in FP32 (zero FP64 on Xe2):
// ids: [L * 4] float32 -> returns [L * 64 * 4] float32 ([cos, -sin, sin, cos] per pair).
std::vector<float> compute_rope_embed_4d_fp32(const float * ids, int L);

// Flow-map shifted Euler schedule (matches flux3_xpu_opt.py::timesteps).
std::vector<float> make_flux3_schedule(int steps = 16, float alpha = 16.0f);

// Sinusoidal timestep embedding [256] bf16 on host.
std::vector<bf16> make_timestep_embed(float t);

class Flux3DiT {
public:
    Flux3DiT(sycl::queue & q, const std::string & safetensors_path);
    ~Flux3DiT();
    Flux3DiT(const Flux3DiT &) = delete;
    Flux3DiT & operator=(const Flux3DiT &) = delete;

    // Run full Euler flow-map denoising on GPU.
    // image_noise_f32: [n_img * 128] float32 (host) -> returns denoised latents [n_img * 128] float32 (host)
    // image_ids:       [n_img * 4] float32 (host)
    // txt_tokens_bf16: [n_txt * 20480] bf16 (host)
    // txt_ids:         [n_txt * 4] float32 (host)
    // cond_tokens_bf16:[n_cond * 128] bf16 (host, nullable when n_cond == 0)
    // cond_ids:        [n_cond * 4] float32 (host, nullable when n_cond == 0)
    // schedule:        [steps + 1] float32 (host)
    std::vector<float> denoise(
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
        const std::string & cond_cache_key = "",
        bool * cond_cache_hit = nullptr);

    void release_scratch() { free_scratch(); }
    void clear_cond_cache() { cond_block_cache_.clear(); }
    size_t cond_cache_entries() const { return cond_block_cache_.size(); }

    size_t vram_weights_bytes() const { return weight_bytes_; }

private:
    struct BlockWeights {
        int8_t * qkv_mlp_w = nullptr;   // [27648, 3072]
        float * qkv_mlp_s = nullptr;    // [27648]
        int8_t * attn_out_w = nullptr;  // [3072, 3072]
        float * attn_out_s = nullptr;   // [3072]
        int8_t * mlp_out_w = nullptr;   // [3072, 9216]
        float * mlp_out_s = nullptr;    // [3072]
        float * q_norm_s = nullptr;     // [128]
        float * k_norm_s = nullptr;     // [128]
    };

    struct Scratch {
        int max_tokens = 0;
        bf16 * fused = nullptr;         // [max_tokens, 27648]
        int32_t * gemm_i32 = nullptr;   // [max_tokens, 27648]
        int8_t * q_act = nullptr;       // [max_tokens, 9216]
        float * s_act = nullptr;        // [max_tokens]
        float * swiglu_tmp = nullptr;   // [max_tokens, 9216]
        bf16 * q_buf = nullptr;         // [24, max_tokens, 128]
        bf16 * k_buf = nullptr;         // [24, max_tokens, 128]
        bf16 * v_buf = nullptr;         // [24, max_tokens, 128]
        bf16 * attn_buf = nullptr;      // [max_tokens, 3072]
        bf16 * attn_out = nullptr;      // [max_tokens, 3072]
        bf16 * mlp_out = nullptr;       // [max_tokens, 3072]
    };

    void ensure_scratch(int max_tokens);
    void free_scratch();
    void run_block(
        const BlockWeights & blk,
        bf16 * x,
        const float * freqs_dev,
        SegMod shift_mod,
        SegMod scale_mod,
        SegMod gate_mod,
        int L);
    void run_mlp_embedder(const bf16 * w_in, const bf16 * w_out, const bf16 * in_256, bf16 * tmp_3072, bf16 * out_3072);
    void run_mode_mod(const bf16 * w_9216, const bf16 * vec_3072, bf16 * tmp_3072, bf16 * out_9216);

    sycl::queue & q_;
    size_t weight_bytes_ = 0;
    std::vector<void *> owned_ptrs_;

    BlockWeights img_blocks_[Flux3Config::DEPTH];
    BlockWeights cond_blocks_[Flux3Config::DEPTH];
    BlockWeights txt_blocks_[Flux3Config::DEPTH];
    BlockWeights single_blocks_[Flux3Config::DEPTH_SINGLE];

    bf16 * emb_in_img_ = nullptr;         // [3072, 128]
    bf16 * emb_in_cond_ = nullptr;        // [3072, 128]
    bf16 * txt_in_ = nullptr;             // [3072, 20480]
    bf16 * time_in_w0_ = nullptr;         // [3072, 256]
    bf16 * time_in_w1_ = nullptr;         // [3072, 3072]
    bf16 * ref_time_in_w0_ = nullptr;     // [3072, 256]
    bf16 * ref_time_in_w1_ = nullptr;     // [3072, 3072]
    bf16 * early_mod_img_ = nullptr;      // [9216, 3072]
    bf16 * early_mod_cond_ = nullptr;     // [9216, 3072]
    bf16 * early_mod_txt_ = nullptr;      // [9216, 3072]
    bf16 * single_mod_img_ = nullptr;     // [9216, 3072]
    bf16 * single_mod_cond_ = nullptr;    // [9216, 3072]
    bf16 * single_mod_txt_ = nullptr;     // [9216, 3072]
    bf16 * final_adaln_w_ = nullptr;      // [6144, 3072]
    bf16 * final_linear_w_ = nullptr;     // [128, 3072]

    Scratch scratch_;

    // Tier-2 RAM cache for early cond_blocks_[0..4] outputs: key -> [n_steps][n_cond * 3072] bf16
    std::unordered_map<std::string, std::vector<std::vector<bf16>>> cond_block_cache_;
};

}  // namespace arcflux
