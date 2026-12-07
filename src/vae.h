// Native SYCL / oneMKL BF16 AutoEncoder (VAE Decoder) for FLUX.3 Image Klein.
// Uses NHWC layout with tiled im2col + oneMKL BF16 XMX GEMMs (<300 MiB scratch at 1024x1024).
#pragma once

#include "kernels.h"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace arcflux {

class Flux3VaeDecoder {
public:
    Flux3VaeDecoder(sycl::queue & q, const std::string & ae_safetensors_path);
    ~Flux3VaeDecoder();
    Flux3VaeDecoder(const Flux3VaeDecoder &) = delete;
    Flux3VaeDecoder & operator=(const Flux3VaeDecoder &) = delete;

    // Decode FLUX.3 latents [h_lat * w_lat * 128] float32 -> RGB uint8 [H * W * 3] where H = 16*h_lat, W = 16*w_lat.
    std::vector<uint8_t> decode_to_rgb(const float * latents_f32, int h_lat, int w_lat);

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
        float * w = nullptr;  // [C] f32
        float * b = nullptr;  // [C] f32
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
        ConvW q, k, v, proj_out;
    };

    struct UpLevelW {
        ResBlockW blocks[3];
        bool has_upsample = false;
        ConvW upsample_conv;
    };

    void conv2d_nhwc(const ConvW & cw, const bf16 * in, bf16 * out, int H, int W, bf16 * im2col_buf, int max_strip_rows);
    void run_resblock(const ResBlockW & rb, const bf16 * in, bf16 * out, bf16 * tmp, int H, int W, bf16 * im2col_buf, int max_strip_rows);
    void run_mid_attn(const bf16 * in, bf16 * out, bf16 * tmp, int H, int W);

    sycl::queue & q_;
    size_t weight_bytes_ = 0;
    std::vector<void *> owned_ptrs_;

    std::vector<float> bn_mean_;  // [128] host f32
    std::vector<float> bn_std_;   // [128] host f32 (sqrt(var + 1e-4))

    ConvW post_quant_conv_;
    ConvW conv_in_;
    ResBlockW mid_b1_, mid_b2_;
    MidAttnW mid_attn_;
    UpLevelW up_[4];  // executed in order 3 -> 2 -> 1 -> 0
    NormW norm_out_;
    ConvW conv_out_;
};

class Flux3VaeEncoder {
public:
    Flux3VaeEncoder(sycl::queue & q, const std::string & ae_safetensors_path);
    ~Flux3VaeEncoder();
    Flux3VaeEncoder(const Flux3VaeEncoder &) = delete;
    Flux3VaeEncoder & operator=(const Flux3VaeEncoder &) = delete;

    // Encode RGB uint8 [H * W * 3] (H, W multiples of 16) -> FLUX.3 normalized latents [(H/16)*(W/16)*128] bf16.
    std::vector<bf16> encode_rgb_to_latents(const uint8_t * rgb, int H, int W);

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
        float * w = nullptr;
        float * b = nullptr;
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
        ConvW q, k, v, proj_out;
    };

    struct DownLevelW {
        ResBlockW blocks[2];
        bool has_downsample = false;
        ConvW downsample_conv;
    };

    void conv2d_nhwc(const ConvW & cw, const bf16 * in, bf16 * out, int H, int W, bf16 * im2col_buf, int max_strip_rows);
    void downsample_conv_nhwc(const ConvW & cw, const bf16 * in, bf16 * out, int H_in, int W_in, bf16 * im2col_buf, int max_strip_rows);
    void run_resblock(const ResBlockW & rb, const bf16 * in, bf16 * out, bf16 * tmp, int H, int W, bf16 * im2col_buf, int max_strip_rows);
    void run_mid_attn(const bf16 * in, bf16 * out, bf16 * tmp, int H, int W);

    sycl::queue & q_;
    size_t weight_bytes_ = 0;
    std::vector<void *> owned_ptrs_;

    std::vector<float> bn_mean_;  // [128] host f32
    std::vector<float> bn_std_;   // [128] host f32 (sqrt(var + 1e-4))

    ConvW conv_in_;
    DownLevelW down_[4];  // executed in order 0 -> 1 -> 2 -> 3
    ResBlockW mid_b1_, mid_b2_;
    MidAttnW mid_attn_;
    NormW norm_out_;
    ConvW conv_out_;
    ConvW quant_conv_;
};

}  // namespace arcflux
