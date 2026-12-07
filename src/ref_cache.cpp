#include "ref_cache.h"
#include "img_io.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>

namespace arcflux {

namespace {

std::string get_env_str(const char * name) {
    const char * v = std::getenv(name);
    return (v && *v) ? std::string(v) : std::string();
}

// 128-bit FNV-1a-like dual hash (two independent 64-bit FNV-1a streams) for collision-free cache keys.
std::string hash_bytes_hex(const uint8_t * data, size_t len, int max_side) {
    uint64_t h1 = 14695981039346656037ULL;
    uint64_t h2 = 1099511628211ULL ^ 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < len; ++i) {
        h1 ^= data[i];
        h1 *= 1099511628211ULL;
        h2 ^= static_cast<uint64_t>(data[i]) + (i & 0xFF);
        h2 *= 0x100000001B3ULL;
    }
    h1 ^= static_cast<uint64_t>(len);
    h1 *= 1099511628211ULL;
    h2 ^= static_cast<uint64_t>(max_side);
    h2 *= 0x100000001B3ULL;

    char buf[64];
    std::snprintf(buf, sizeof(buf), "%016llx%016llx_m%d",
                  static_cast<unsigned long long>(h1),
                  static_cast<unsigned long long>(h2),
                  max_side);
    return std::string(buf);
}

struct DiskHeader {
    char magic[4];
    int32_t h_lat;
    int32_t w_lat;
    uint32_t reserved;
};

}  // namespace

std::filesystem::path default_ref_cache_dir() {
    if (auto p = get_env_str("ARCFLUX_CACHE_DIR"); !p.empty()) {
        return std::filesystem::path(p) / "refs";
    }
    if (auto xdg = get_env_str("XDG_CACHE_HOME"); !xdg.empty()) {
        return std::filesystem::path(xdg) / "arcflux" / "refs";
    }
    if (auto home = get_env_str("HOME"); !home.empty()) {
        return std::filesystem::path(home) / ".cache" / "arcflux" / "refs";
    }
    return std::filesystem::path(".arcflux_cache") / "refs";
}

RefLatentCache::RefLatentCache(std::filesystem::path cache_dir)
    : cache_dir_(std::move(cache_dir)) {}

bool RefLatentCache::try_load_disk(const std::string & key, CachedRefLatent & out) const {
    const auto p = cache_dir_ / (key + ".aflat");
    std::ifstream in(p, std::ios::binary);
    if (!in) return false;
    DiskHeader hdr {};
    if (!in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr))) return false;
    if (std::memcmp(hdr.magic, "AFL1", 4) != 0 || hdr.h_lat <= 0 || hdr.w_lat <= 0) return false;
    const size_t n = static_cast<size_t>(hdr.h_lat) * hdr.w_lat * 128;
    out.key = key;
    out.h_lat = hdr.h_lat;
    out.w_lat = hdr.w_lat;
    out.latents.resize(n);
    if (!in.read(reinterpret_cast<char *>(out.latents.data()), static_cast<std::streamsize>(n * sizeof(bf16)))) {
        return false;
    }
    return true;
}

void RefLatentCache::save_disk(const CachedRefLatent & item) const {
    std::error_code ec;
    std::filesystem::create_directories(cache_dir_, ec);
    if (ec) return;
    const auto tmp = cache_dir_ / (item.key + ".tmp");
    const auto dst = cache_dir_ / (item.key + ".aflat");
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return;
    DiskHeader hdr {{'A', 'F', 'L', '1'}, item.h_lat, item.w_lat, 0};
    out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char *>(item.latents.data()),
              static_cast<std::streamsize>(item.latents.size() * sizeof(bf16)));
    out.close();
    if (out.good()) {
        std::filesystem::rename(tmp, dst, ec);
    }
}

const CachedRefLatent & RefLatentCache::get_or_encode_file(
    const std::string & path,
    int max_side,
    const EncodeFn & encode_fn,
    bool * cache_hit) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("Reference image not found: " + path);
    }
    const auto sz = in.tellg();
    if (sz <= 0) {
        throw std::runtime_error("Reference image is empty: " + path);
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    if (!in.read(reinterpret_cast<char *>(bytes.data()), sz)) {
        throw std::runtime_error("Failed to read reference image: " + path);
    }
    return get_or_encode_bytes(bytes.data(), bytes.size(), max_side, encode_fn, cache_hit);
}

const CachedRefLatent & RefLatentCache::get_or_encode_bytes(
    const uint8_t * data,
    size_t len,
    int max_side,
    const EncodeFn & encode_fn,
    bool * cache_hit) {
    const std::string key = hash_bytes_hex(data, len, max_side);
    if (auto it = ram_.find(key); it != ram_.end()) {
        if (cache_hit) *cache_hit = true;
        return it->second;
    }

    CachedRefLatent item;
    if (try_load_disk(key, item)) {
        if (cache_hit) *cache_hit = true;
        if (ram_.size() >= 32) ram_.clear();
        auto [it, _] = ram_.emplace(key, std::move(item));
        return it->second;
    }

    if (cache_hit) *cache_hit = false;
    RgbImage img = load_image_rgb_from_memory(data, len);
    RgbImage resized = resize_for_flux3_ref(img, max_side);

    item.key = key;
    item.h_lat = resized.height / 16;
    item.w_lat = resized.width / 16;
    item.latents = encode_fn(resized.rgb.data(), resized.height, resized.width);
    save_disk(item);

    if (ram_.size() >= 32) ram_.clear();
    auto [it, _] = ram_.emplace(key, std::move(item));
    return it->second;
}

void pack_ref_latents(
    const std::vector<const CachedRefLatent *> & refs,
    std::vector<bf16> & out_tokens,
    std::vector<float> & out_ids,
    std::string & out_combined_key) {
    out_tokens.clear();
    out_ids.clear();
    out_combined_key.clear();
    if (refs.empty()) return;

    size_t total_tok = 0;
    for (const auto * r : refs) {
        total_tok += static_cast<size_t>(r->h_lat) * r->w_lat;
    }
    out_tokens.reserve(total_tok * 128);
    out_ids.reserve(total_tok * 4);

    for (size_t ri = 0; ri < refs.size(); ++ri) {
        const auto * r = refs[ri];
        if (ri > 0) out_combined_key.push_back('+');
        out_combined_key += r->key;

        out_tokens.insert(out_tokens.end(), r->latents.begin(), r->latents.end());
        // FLUX.3 reference time coordinate: t = 10 * (ri + 1)
        const float t_coord = static_cast<float>(10 * (ri + 1));
        for (int y = 0; y < r->h_lat; ++y) {
            for (int x = 0; x < r->w_lat; ++x) {
                out_ids.push_back(t_coord);
                out_ids.push_back(0.5f * static_cast<float>(y));
                out_ids.push_back(0.5f * static_cast<float>(x));
                out_ids.push_back(0.0f);
            }
        }
    }
}

}  // namespace arcflux
