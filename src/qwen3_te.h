// Quantized GGUF Qwen3-VL-4B Text Encoder (prefill-only) for FLUX.3 Image Klein.
// Supports Q8_0, Q6_K, Q4_K, F16, BF16, and F32 GGUF weights on Intel Arc B580 or iGPU.
// Loads only layers 0..31 (extracting hidden states after layers 3,7,11,15,19,23,27,31 -> 8x2560 = 20480)
// and keeps token_embd.weight mmap'd on host to save ~394 MiB VRAM.
#pragma once

#include "gguf_file.h"
#include "kernels.h"

#include <sycl/sycl.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace arcflux {

struct Qwen3Config {
    int n_layer = 36;
    int n_used_layers = 32;  // FLUX.3 extracts hidden_states[4,8,12,16,20,24,28,32] -> layers 0..31
    int n_embd = 2560;
    int n_ff = 9728;
    int n_head = 32;
    int n_head_kv = 8;
    int head_dim = 128;
    float rms_eps = 1e-6f;
    float rope_theta = 5000000.0f;
};

class Qwen3TextEncoder {
public:
    Qwen3TextEncoder(sycl::queue & q, const std::string & gguf_path, bool all_layers = false);
    ~Qwen3TextEncoder();
    Qwen3TextEncoder(const Qwen3TextEncoder &) = delete;
    Qwen3TextEncoder & operator=(const Qwen3TextEncoder &) = delete;

    // Encode a single padded/unpadded prompt into FLUX.3's [L, 20480] bf16 conditioning tensor.
    // attention_mask: 1 for real tokens, 0 for padding (nullable -> all 1s).
    // position_ids:   per-token 1D position (nullable -> 0..L-1).
    std::vector<bf16> encode(
        const std::vector<int32_t> & token_ids,
        const std::vector<uint8_t> * attention_mask = nullptr,
        const std::vector<int32_t> * position_ids = nullptr);

    // Encode prompt for Qwen-Image-2.1: runs all loaded layers and returns raw last-layer hidden state
    // [L_kept, n_embd] bf16 WITHOUT final RMSNorm. If drop_system_turn is true, drops everything before
    // the second <|im_start|> token (id == 151644).
    std::vector<bf16> encode_last_hidden(
        const std::vector<int32_t> & token_ids,
        const std::vector<uint8_t> * attention_mask = nullptr,
        bool drop_system_turn = true);

    const Qwen3Config & config() const { return cfg_; }
    size_t vram_weights_bytes() const { return weight_bytes_; }

private:
    struct DevTensor {
        uint8_t * ptr = nullptr;
        uint32_t type = 0;  // GgmlType
        int rows = 0;       // ne[1] (output features)
        int cols = 0;       // ne[0] (input features)
    };

    struct LayerWeights {
        float * attn_norm = nullptr;  // [n_embd]
        float * ffn_norm = nullptr;   // [n_embd]
        float * q_norm = nullptr;     // [head_dim]
        float * k_norm = nullptr;     // [head_dim]
        DevTensor wq, wk, wv, wo;
        DevTensor w_gate, w_up, w_down;
    };

    void dequant_and_gemm(const bf16 * x_bf16, const DevTensor & w, bf16 * out_bf16, int L);
    void lookup_embeddings_host(const std::vector<int32_t> & token_ids, std::vector<bf16> & out);

    sycl::queue & q_;
    Qwen3Config cfg_;
    std::unique_ptr<GgufFile> gguf_;
    const GgufTensor * tok_embd_ = nullptr;  // kept mmap'd on host!

    size_t weight_bytes_ = 0;
    std::vector<void *> owned_ptrs_;
    std::vector<LayerWeights> layers_;

    bf16 * dequant_buf_ = nullptr;  // reusable [max(rows*cols)] bf16 scratch (~50 MiB)
    size_t dequant_cap_ = 0;
};

}  // namespace arcflux
