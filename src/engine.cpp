#include "engine.h"
#include "device.h"
#include "png_write.h"

#include <cstdio>
#include <random>
#include <sstream>
#include <stdexcept>

namespace arcflux {

namespace {

std::string shell_quote(const std::string & s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

}  // namespace

bool tokenize_prompt_via_helper(
    const std::string & python_bin,
    const std::string & helper_script,
    const std::string & tokenizer_path,
    const std::string & prompt,
    std::vector<int32_t> & ids,
    std::vector<uint8_t> & mask) {
    std::string py = python_bin.empty() ? "python3" : python_bin;
    std::string cmd = shell_quote(py) + " " + shell_quote(helper_script) +
                      " --tokenizer " + shell_quote(tokenizer_path) +
                      " --prompt " + shell_quote(prompt);

    FILE * pipe = ::popen(cmd.c_str(), "r");
    if (!pipe) return false;
    std::string json;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), pipe)) json.append(buf, n);
    int rc = ::pclose(pipe);
    if (rc != 0 || json.empty()) return false;

    auto parse_int_array = [&](const std::string & key, std::vector<int> & dst) -> bool {
        size_t p = json.find("\"" + key + "\"");
        if (p == std::string::npos) return false;
        size_t lb = json.find('[', p);
        size_t rb = json.find(']', lb);
        if (lb == std::string::npos || rb == std::string::npos) return false;
        std::istringstream iss(json.substr(lb + 1, rb - lb - 1));
        std::string item;
        while (std::getline(iss, item, ',')) {
            if (!item.empty()) dst.push_back(std::stoi(item));
        }
        return !dst.empty();
    };

    std::vector<int> raw_ids, raw_mask;
    if (!parse_int_array("ids", raw_ids) || !parse_int_array("mask", raw_mask) || raw_ids.size() != raw_mask.size()) {
        return false;
    }
    ids.assign(raw_ids.begin(), raw_ids.end());
    mask.resize(raw_mask.size());
    for (size_t i = 0; i < raw_mask.size(); ++i) mask[i] = static_cast<uint8_t>(raw_mask[i]);
    return true;
}

ResidentEngine::ResidentEngine(const Config & cfg, std::string helper_script)
    : cfg_(cfg),
      helper_script_(std::move(helper_script)),
      q_dit_(make_dit_queue()),
      q_te_((cfg.te_igpu && make_igpu_queue().has_value()) ? make_igpu_queue().value() : q_dit_),
      start_time_(std::chrono::steady_clock::now()) {
    auto dit_info = describe_device(q_dit_.get_device());
    auto te_info = describe_device(q_te_.get_device());
    dit_dev_name_ = dit_info.name;
    te_dev_name_ = te_info.name;

    std::printf("[ResidentEngine] DiT/VAE device: %s (free %.2f / %.2f GiB)\n",
                dit_info.name.c_str(), dit_info.free_bytes / 1073741824.0, dit_info.total_bytes / 1073741824.0);
    std::printf("[ResidentEngine] TE device:      %s\n", te_info.name.c_str());

    auto t0 = std::chrono::steady_clock::now();
    te_ = std::make_unique<Qwen3TextEncoder>(q_te_, cfg_.te);
    auto t1 = std::chrono::steady_clock::now();
    dit_ = std::make_unique<Flux3DiT>(q_dit_, cfg_.dit);
    auto t2 = std::chrono::steady_clock::now();
    vae_dec_ = std::make_unique<Flux3VaeDecoder>(q_dit_, cfg_.vae);
    vae_enc_ = std::make_unique<Flux3VaeEncoder>(q_dit_, cfg_.vae);
    auto t3 = std::chrono::steady_clock::now();

    const double total_w_gib = (te_->vram_weights_bytes() + dit_->vram_weights_bytes() +
                                vae_dec_->vram_weights_bytes() + vae_enc_->vram_weights_bytes()) / 1073741824.0;
    std::printf("[ResidentEngine] Loaded TE (%.2fs, %.2f GiB), DiT (%.2fs, %.2f GiB), VAE dec+enc (%.2fs, %.2f GiB) -> total %.2f GiB\n",
                std::chrono::duration<double>(t1 - t0).count(), te_->vram_weights_bytes() / 1073741824.0,
                std::chrono::duration<double>(t2 - t1).count(), dit_->vram_weights_bytes() / 1073741824.0,
                std::chrono::duration<double>(t3 - t2).count(),
                (vae_dec_->vram_weights_bytes() + vae_enc_->vram_weights_bytes()) / 1073741824.0,
                total_w_gib);
    std::fflush(stdout);
}

GenerateResult ResidentEngine::generate(const GenerateRequest & req) {
    if (req.prompt.empty()) {
        throw std::runtime_error("prompt must not be empty");
    }
    if (req.width % 16 != 0 || req.height % 16 != 0 || req.width < 64 || req.height < 64) {
        throw std::runtime_error("width and height must be multiples of 16 (>= 64)");
    }
    if (req.steps < 1 || req.steps > 100) {
        throw std::runtime_error("steps must be in [1, 100]");
    }

    std::lock_guard<std::mutex> lock(mu_);
    const auto t_start = std::chrono::steady_clock::now();
    GenerateResult res;
    res.width = req.width;
    res.height = req.height;

    // 1. Tokenize
    std::vector<int32_t> tok_ids;
    std::vector<uint8_t> tok_mask;
    if (!tokenize_prompt_via_helper(cfg_.python, helper_script_, cfg_.tokenizer, req.prompt, tok_ids, tok_mask)) {
        throw std::runtime_error("Failed to tokenize prompt");
    }
    const auto t_tok = std::chrono::steady_clock::now();
    res.tok_ms = std::chrono::duration<double, std::milli>(t_tok - t_start).count();

    // 2. Reference images (Tier-1 RAM + Disk latent cache)
    std::vector<const CachedRefLatent *> refs;
    if (!req.ref_paths.empty() || !req.ref_bytes.empty()) {
        // Release DiT scratch before potential VAE encoding so 12 GB GPU stays spacious
        dit_->release_scratch();
        auto enc_fn = [&](const uint8_t * rgb, int H, int W) {
            return vae_enc_->encode_rgb_to_latents(rgb, H, W);
        };
        for (const auto & p : req.ref_paths) {
            bool hit = false;
            refs.push_back(&ref_cache_.get_or_encode_file(p, req.ref_max_side, enc_fn, &hit));
            if (hit) ++res.ref_latent_hits; else ++res.ref_latent_misses;
        }
        for (const auto & b : req.ref_bytes) {
            bool hit = false;
            refs.push_back(&ref_cache_.get_or_encode_bytes(b.data(), b.size(), req.ref_max_side, enc_fn, &hit));
            if (hit) ++res.ref_latent_hits; else ++res.ref_latent_misses;
        }
    }
    std::vector<bf16> cond_tokens;
    std::vector<float> cond_ids;
    std::string cond_key;
    pack_ref_latents(refs, cond_tokens, cond_ids, cond_key);
    const int n_cond = static_cast<int>(cond_ids.size() / 4);
    const auto t_ref = std::chrono::steady_clock::now();
    res.ref_ms = std::chrono::duration<double, std::milli>(t_ref - t_tok).count();

    // 3. Text Encoder
    auto txt_cond = te_->encode(tok_ids, &tok_mask);
    const auto t_te = std::chrono::steady_clock::now();
    res.te_ms = std::chrono::duration<double, std::milli>(t_te - t_ref).count();

    // 4. DiT Denoise (with Tier-2 cond_blocks cache when refs are present)
    const int h_lat = req.height / 16;
    const int w_lat = req.width / 16;
    const int n_img = h_lat * w_lat;
    const int n_txt = static_cast<int>(tok_ids.size());

    std::mt19937_64 rng(req.seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> noise(static_cast<size_t>(n_img) * 128);
    for (auto & v : noise) v = nd(rng);

    std::vector<float> img_ids(static_cast<size_t>(n_img) * 4, 0.0f);
    for (int y = 0; y < h_lat; ++y) {
        for (int x = 0; x < w_lat; ++x) {
            const int idx = y * w_lat + x;
            img_ids[idx * 4 + 1] = 0.5f * static_cast<float>(y);
            img_ids[idx * 4 + 2] = 0.5f * static_cast<float>(x);
        }
    }
    std::vector<float> txt_ids(static_cast<size_t>(n_txt) * 4, 0.0f);
    for (int i = 0; i < n_txt; ++i) txt_ids[i * 4 + 3] = static_cast<float>(i);

    auto schedule = make_flux3_schedule(req.steps, 16.0f);
    auto latents = dit_->denoise(
        noise.data(), img_ids.data(), n_img,
        txt_cond.data(), txt_ids.data(), n_txt,
        n_cond > 0 ? cond_tokens.data() : nullptr,
        n_cond > 0 ? cond_ids.data() : nullptr,
        n_cond,
        schedule,
        cond_key,
        &res.cond_block_cache_hit);
    const auto t_dit = std::chrono::steady_clock::now();
    res.dit_ms = std::chrono::duration<double, std::milli>(t_dit - t_te).count();

    // Release DiT scratch before VAE decode for safe 12 GB VRAM headroom
    dit_->release_scratch();

    // 5. VAE Decode + PNG Encode
    res.rgb = vae_dec_->decode_to_rgb(latents.data(), h_lat, w_lat);
    const auto t_vae = std::chrono::steady_clock::now();
    res.vae_ms = std::chrono::duration<double, std::milli>(t_vae - t_dit).count();

    res.png = encode_png_rgb(req.width, req.height, res.rgb.data());
    const auto t_end = std::chrono::steady_clock::now();
    res.png_ms = std::chrono::duration<double, std::milli>(t_end - t_vae).count();
    res.total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();

    ++total_requests_;
    return res;
}

EngineStatus ResidentEngine::status() const {
    std::lock_guard<std::mutex> lock(mu_);
    EngineStatus st;
    st.dit_device = dit_dev_name_;
    st.te_device = te_dev_name_;
    st.vram_weights_gib = (te_->vram_weights_bytes() + dit_->vram_weights_bytes() +
                           vae_dec_->vram_weights_bytes() + vae_enc_->vram_weights_bytes()) / 1073741824.0;
    auto info = describe_device(q_dit_.get_device());
    st.dit_free_gib = info.free_bytes / 1073741824.0;
    st.dit_total_gib = info.total_bytes / 1073741824.0;
    st.ref_latent_cache_entries = ref_cache_.ram_entries();
    st.cond_block_cache_entries = dit_->cond_cache_entries();
    st.uptime_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - start_time_).count();
    st.total_requests = total_requests_;
    return st;
}

void ResidentEngine::clear_caches() {
    std::lock_guard<std::mutex> lock(mu_);
    ref_cache_.clear_ram();
    dit_->clear_cond_cache();
}

}  // namespace arcflux
