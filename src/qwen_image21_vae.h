#pragma once

#include "kernels.h"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace arcflux {

class QwenImage21VaeDecoder {
public:
    QwenImage21VaeDecoder(sycl::queue & q, const std::string & vae_safetensors_path);
    ~QwenImage21VaeDecoder();
    QwenImage21VaeDecoder(const QwenImage21VaeDecoder &) = delete;
    QwenImage21VaeDecoder & operator=(const QwenImage21VaeDecoder &) = delete;

    // Decode denoised latents [h_lat * w_lat * 64] float32 -> RGBA uint8 [H * W * 4]
    // where H = 16*h_lat, W = 16*w_lat.
    std::vector<uint8_t> decode_to_rgba(const float * latents_f32, int h_lat, int w_lat);

    size_t vram_weights_bytes() const { return weight_bytes_; }

private:
    struct ConvW {
        bf16 * w = nullptr;  // [C_out, C_in * k * k] bf16
        bf16 * b = nullptr;  // [C_out] bf16
        int c_out = 0;
        int c_in = 0;
        int k = 1;  // 1 or 3
    };

    struct NormW {
        bf16 * gamma = nullptr;  // [C] bf16
        int c = 0;
    };

    struct ResBlockW {
        NormW norm1, norm2;
        ConvW conv1, conv2;
        bool has_shortcut = false;
        ConvW shortcut;
    };

    struct MidAttnW {
        NormW norm;
        ConvW qkv;       // [3456, 1152]
        ConvW proj_out;  // [1152, 1152]
    };

    struct UpStageW {
        ResBlockW blocks[3];
        bool has_upsample = false;
        ConvW upsample_conv;  // 3x3 conv after nearest upsample
        int factor_t = 1;
        int factor_s = 1;
    };

    struct HeadW {
        NormW norm;
        ConvW conv;  // 3x3, 144 -> 4
    };

    // Core operations
    void conv2d_nhwc(const ConvW & cw, const bf16 * in, bf16 * out,
                     int H, int W, bf16 * im2col_buf, int max_strip_rows);

    void rms_norm_silu(const bf16 * in, bf16 * out, const NormW & nw, int HW, int C);

    void run_resblock(const ResBlockW & rb, const bf16 * in, bf16 * out,
                      bf16 * tmp, int H, int W, bf16 * im2col_buf, int max_strip_rows);

    void run_mid_attn(const bf16 * in, bf16 * out, bf16 * tmp, int H, int W);

    void run_up_stage(const UpStageW & stage, const bf16 * in, bf16 * out,
                      bf16 * tmp, int H, int W, bf16 * im2col_buf, int max_strip_rows);

    void dup_up3d_shortcut(const bf16 * in, bf16 * out,
                           int H_in, int W_in, int C_in, int C_out,
                           int factor_t, int factor_s);

    void denormalize_latents(const float * latents_f32, bf16 * out,
                             int h_lat, int w_lat);

    void clamp_to_rgba(const bf16 * in, uint8_t * out, int n_pixels);

    sycl::queue & q_;
    size_t weight_bytes_ = 0;
    std::vector<void *> owned_ptrs_;

    // Latent normalization constants (host-side)
    float latents_mean_[64];
    float latents_std_[64];

    // Decoder weights
    ConvW conv2_;       // 1x1, 64 -> 64
    ConvW conv1_;       // 3x3, 64 -> 1152
    ResBlockW mid_b0_;  // 1152 -> 1152
    MidAttnW mid_attn_;
    ResBlockW mid_b2_;  // 1152 -> 1152
    UpStageW up_[5];    // stages 0..4
    HeadW head_;
};

class QwenImage21VaeEncoder {
public:
    QwenImage21VaeEncoder(sycl::queue & q, const std::string & vae_safetensors_path);
    ~QwenImage21VaeEncoder();
    QwenImage21VaeEncoder(const QwenImage21VaeEncoder &) = delete;
    QwenImage21VaeEncoder & operator=(const QwenImage21VaeEncoder &) = delete;

    // Encode RGBA uint8 [H * W * 4] (H, W multiples of 16) -> normalized latents [(H/16)*(W/16)*64] bf16.
    std::vector<bf16> encode_rgba_to_latents(const uint8_t * rgba, int H, int W);

    size_t vram_weights_bytes() const { return weight_bytes_; }

private:
    struct ConvW {
        bf16 * w = nullptr;
        bf16 * b = nullptr;
        int c_out = 0;
        int c_in = 0;
        int k = 1;
    };
    struct NormW {
        bf16 * gamma = nullptr;
        int c = 0;
    };
    struct ResBlockW {
        NormW norm1, norm2;
        ConvW conv1, conv2;
        bool has_shortcut = false;
        ConvW shortcut;
    };
    struct MidAttnW {
        NormW norm;
        ConvW qkv;
        ConvW proj_out;
    };
    struct DownStageW {
        ResBlockW blocks[2];
        bool has_downsample = false;
        ConvW downsample_conv;
        int factor_t = 1;
        int factor_s = 1;
    };
    struct HeadW {
        NormW norm;
        ConvW conv;
    };

    void conv2d_nhwc(const ConvW & cw, const bf16 * in, bf16 * out, int H, int W, bf16 * im2col_buf, int max_strip_rows);
    void downsample_conv_nhwc(const ConvW & cw, const bf16 * in, bf16 * out, int H_in, int W_in, bf16 * im2col_buf, int max_strip_rows);
    void run_resblock(const ResBlockW & rb, const bf16 * in, bf16 * out, bf16 * tmp, int H, int W, bf16 * im2col_buf, int max_strip_rows);
    void run_mid_attn(const bf16 * in, bf16 * out, bf16 * tmp, int H, int W);

    sycl::queue & q_;
    size_t weight_bytes_ = 0;
    std::vector<void *> owned_ptrs_;
    float latents_mean_[64];
    float latents_std_[64];

    ConvW conv_in_;     // encoder.conv1 (4 -> 96)
    DownStageW down_[5];
    ResBlockW mid_b0_;
    MidAttnW mid_attn_;
    ResBlockW mid_b2_;
    HeadW head_;        // encoder.head (768 -> 128)
    ConvW quant_conv_;  // conv1 (128 -> 128)
};

}  // namespace arcflux
