#pragma once

#include "kernels.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace arcflux {

struct CachedRefLatent {
    std::string key;
    int h_lat = 0;
    int w_lat = 0;
    std::vector<bf16> latents;  // [h_lat * w_lat * 128]
};

// Resolve default cache dir: $ARCFLUX_CACHE_DIR -> $XDG_CACHE_HOME/arcflux/refs -> $HOME/.cache/arcflux/refs
std::filesystem::path default_ref_cache_dir();

// Tier-1 Reference Latent Cache (RAM + Disk).
class RefLatentCache {
public:
    explicit RefLatentCache(std::filesystem::path cache_dir = default_ref_cache_dir());

    using EncodeFn = std::function<std::vector<bf16>(const uint8_t * rgb, int H, int W)>;

    // Get or encode a reference image from file path. Sets *cache_hit if provided.
    const CachedRefLatent & get_or_encode_file(
        const std::string & path,
        int max_side,
        const EncodeFn & encode_fn,
        bool * cache_hit = nullptr);

    // Get or encode a reference image from raw file bytes (PNG/JPEG/etc.). Sets *cache_hit if provided.
    const CachedRefLatent & get_or_encode_bytes(
        const uint8_t * data,
        size_t len,
        int max_side,
        const EncodeFn & encode_fn,
        bool * cache_hit = nullptr);

    size_t ram_entries() const { return ram_.size(); }
    void clear_ram() { ram_.clear(); }

private:
    bool try_load_disk(const std::string & key, CachedRefLatent & out) const;
    void save_disk(const CachedRefLatent & item) const;

    std::filesystem::path cache_dir_;
    std::unordered_map<std::string, CachedRefLatent> ram_;
};

// Concatenate 1+ cached reference latents into Flux3DiT cond_tokens + 4D cond_ids + combined cache key.
void pack_ref_latents(
    const std::vector<const CachedRefLatent *> & refs,
    std::vector<bf16> & out_tokens,
    std::vector<float> & out_ids,
    std::string & out_combined_key);

}  // namespace arcflux
