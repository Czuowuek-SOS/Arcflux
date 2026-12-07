#pragma once

#include "config.h"
#include "flux3_dit.h"
#include "qwen3_te.h"
#include "ref_cache.h"
#include "vae.h"

#include <sycl/sycl.hpp>

#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace arcflux {

struct GenerateRequest {
    std::string prompt;
    int width = 1024;
    int height = 1024;
    int steps = 16;
    uint64_t seed = 42;
    int ref_max_side = 1024;
    std::vector<std::string> ref_paths;
    std::vector<std::vector<uint8_t>> ref_bytes;
};

struct GenerateResult {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
    std::vector<uint8_t> png;
    double tok_ms = 0.0;
    double ref_ms = 0.0;
    double te_ms = 0.0;
    double dit_ms = 0.0;
    double vae_ms = 0.0;
    double png_ms = 0.0;
    double total_ms = 0.0;
    int ref_latent_hits = 0;
    int ref_latent_misses = 0;
    bool cond_block_cache_hit = false;
};

struct EngineStatus {
    std::string dit_device;
    std::string te_device;
    double vram_weights_gib = 0.0;
    double dit_free_gib = 0.0;
    double dit_total_gib = 0.0;
    size_t ref_latent_cache_entries = 0;
    size_t cond_block_cache_entries = 0;
    double uptime_sec = 0.0;
    uint64_t total_requests = 0;
};

// Tokenize a prompt via the Python tokenizer helper script.
bool tokenize_prompt_via_helper(
    const std::string & python_bin,
    const std::string & helper_script,
    const std::string & tokenizer_path,
    const std::string & prompt,
    std::vector<int32_t> & ids,
    std::vector<uint8_t> & mask);

// Resident multi-model engine: keeps Qwen3-VL-4B, FLUX.3 INT8 DiT, BF16 VAE Decoder & Encoder in VRAM.
class ResidentEngine {
public:
    ResidentEngine(const Config & cfg, std::string helper_script);

    GenerateResult generate(const GenerateRequest & req);
    EngineStatus status() const;
    void clear_caches();

private:
    Config cfg_;
    std::string helper_script_;

    sycl::queue q_dit_;
    sycl::queue q_te_;
    std::string dit_dev_name_;
    std::string te_dev_name_;

    std::unique_ptr<Qwen3TextEncoder> te_;
    std::unique_ptr<Flux3DiT> dit_;
    std::unique_ptr<Flux3VaeDecoder> vae_dec_;
    std::unique_ptr<Flux3VaeEncoder> vae_enc_;
    RefLatentCache ref_cache_;

    std::chrono::steady_clock::time_point start_time_;
    uint64_t total_requests_ = 0;
    mutable std::mutex mu_;
};

}  // namespace arcflux
