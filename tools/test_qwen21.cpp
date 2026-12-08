// End-to-end test CLI for Qwen-Image-2.1 Turbo (INT8-ConvRot DiT + Qwen3-VL-8B GGUF + BF16 RGBA VAE).
#include "device.h"
#include "png_write.h"
#include "qwen3_te.h"
#include "qwen_image21_dit.h"
#include "qwen_image21_vae.h"

#include <stb/stb_image.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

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

bool tokenize_qwen21(
    const std::string & helper,
    const std::string & tok_path,
    const std::string & prompt,
    std::vector<int32_t> & ids,
    std::vector<uint8_t> & mask) {
    std::string py = "/home/jaro/Development/torchbox/.venv/bin/python";
    if (!std::filesystem::exists(py)) py = "python3";
    std::string cmd = shell_quote(py) + " " + shell_quote(helper) +
                      " --qwen21 --tokenizer " + shell_quote(tok_path) +
                      " --prompt " + shell_quote(prompt);
    FILE * pipe = ::popen(cmd.c_str(), "r");
    if (!pipe) return false;
    std::string json;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), pipe)) json.append(buf, n);
    if (::pclose(pipe) != 0 || json.empty()) return false;

    auto parse_arr = [&](const std::string & key, std::vector<int> & dst) {
        size_t p = json.find("\"" + key + "\"");
        if (p == std::string::npos) return false;
        size_t lb = json.find('[', p), rb = json.find(']', lb);
        if (lb == std::string::npos || rb == std::string::npos) return false;
        std::istringstream iss(json.substr(lb + 1, rb - lb - 1));
        std::string item;
        while (std::getline(iss, item, ',')) {
            if (!item.empty()) dst.push_back(std::stoi(item));
        }
        return !dst.empty();
    };
    std::vector<int> ri, rm;
    if (!parse_arr("ids", ri) || !parse_arr("mask", rm)) return false;
    ids.assign(ri.begin(), ri.end());
    mask.resize(rm.size());
    for (size_t i = 0; i < rm.size(); ++i) mask[i] = static_cast<uint8_t>(rm[i]);
    return true;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        std::string prompt = "A cute chubby grey tabby cat cartoon sticker waving hello, clean thick brown outlines, flat pastel shading, transparent background";
        std::string out_path = "qwen21_out.png";
        std::string dit_path = "/mnt/testowy/Models/Qwen-Image-2.1/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors";
        std::string te_path  = "/mnt/testowy/Models/Qwen-Image-2.1/text_encoders/Qwen3-VL-8B-Instruct-Q6_K.gguf";
        std::string vae_path = "/mnt/testowy/Models/Qwen-Image-2.1/vae/qwen_image_2.1_vae_bf16.safetensors";
        std::string tok_path = "/mnt/testowy/Models/Qwen-Image-2.1/text_encoders/tokenizer.json";
        std::vector<std::string> ref_paths;
        std::vector<std::pair<std::string, float>> loras;
        int width = 1024;
        int height = 1024;
        int steps = 8;
        uint64_t seed = 42;
        bool te_igpu = false;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto need = [&](const char * n) -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + n);
                return argv[++i];
            };
            if (a == "-p" || a == "--prompt") prompt = need("--prompt");
            else if (a == "-o" || a == "--out") out_path = need("--out");
            else if (a == "-W" || a == "--width") width = std::stoi(need("--width"));
            else if (a == "-H" || a == "--height") height = std::stoi(need("--height"));
            else if (a == "-s" || a == "--steps") steps = std::stoi(need("--steps"));
            else if (a == "--seed") seed = std::stoull(need("--seed"));
            else if (a == "-r" || a == "--ref") ref_paths.push_back(need("--ref"));
            else if (a == "--lora") {
                std::string spec = need("--lora");
                float sc = 1.0f;
                if (auto col = spec.rfind(':'); col != std::string::npos) {
                    sc = std::stof(spec.substr(col + 1));
                    spec = spec.substr(0, col);
                }
                loras.emplace_back(spec, sc);
            }
            else if (a == "--te-igpu") te_igpu = true;
        }

        const auto t_total0 = std::chrono::steady_clock::now();
        std::filesystem::path exe_dir = std::filesystem::weakly_canonical(argv[0]).parent_path();
        std::string helper = (exe_dir.parent_path() / "scripts" / "tokenize_prompt.py").string();

        std::vector<int32_t> tok_ids;
        std::vector<uint8_t> tok_mask;
        if (!tokenize_qwen21(helper, tok_path, prompt, tok_ids, tok_mask)) {
            throw std::runtime_error("Tokenization failed");
        }
        std::printf("[1/4] Tokenized Qwen-Image-2.1 prompt -> %zu tokens\n", tok_ids.size());

        sycl::queue q_dit = arcflux::make_dit_queue();
        auto info = arcflux::describe_device(q_dit.get_device());
        std::printf("[Device] %s (free %.2f / %.2f GiB)\n",
                    info.name.c_str(), info.free_bytes / 1073741824.0, info.total_bytes / 1073741824.0);

        std::vector<arcflux::bf16> txt_cond;
        int n_txt = 0;
        {
            sycl::queue q_te = (te_igpu && arcflux::make_igpu_queue().has_value())
                ? arcflux::make_igpu_queue().value()
                : q_dit;
            auto t0 = std::chrono::steady_clock::now();
            arcflux::Qwen3TextEncoder te(q_te, te_path, /*all_layers=*/true);
            auto t1 = std::chrono::steady_clock::now();
            txt_cond = te.encode_last_hidden(tok_ids, &tok_mask, /*drop_system_turn=*/true);
            auto t2 = std::chrono::steady_clock::now();
            n_txt = static_cast<int>(txt_cond.size() / te.config().n_embd);
            std::printf("[2/4] Qwen3-VL-8B GGUF (%.2f GiB, %d layers): load %.2fs, encode %.1f ms -> %d kept tokens x %d\n",
                        te.vram_weights_bytes() / 1073741824.0, te.config().n_used_layers,
                        std::chrono::duration<double>(t1 - t0).count(),
                        std::chrono::duration<double, std::milli>(t2 - t1).count(),
                        n_txt, te.config().n_embd);
        }

        const int h_lat = height / 16;
        const int w_lat = width / 16;
        const int n_img = h_lat * w_lat;

        std::mt19937_64 rng(seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> noise(static_cast<size_t>(n_img) * 64);
        for (auto & v : noise) v = nd(rng);

        std::vector<std::vector<arcflux::bf16>> ref_lat_storage;
        std::vector<arcflux::RefImage> refs;
        if (!ref_paths.empty()) {
            auto t0 = std::chrono::steady_clock::now();
            arcflux::QwenImage21VaeEncoder enc(q_dit, vae_path);
            auto t1 = std::chrono::steady_clock::now();
            for (const auto & rp : ref_paths) {
                int rw = 0, rh = 0, rc = 0;
                uint8_t * raw = stbi_load(rp.c_str(), &rw, &rh, &rc, 4);
                if (!raw) throw std::runtime_error("Failed to load RGBA ref image: " + rp);
                std::vector<uint8_t> rgba(raw, raw + static_cast<size_t>(rw) * rh * 4);
                stbi_image_free(raw);
                ref_lat_storage.push_back(enc.encode_rgba_to_latents(rgba.data(), rh, rw));
                refs.push_back({ref_lat_storage.back().data(), rh / 16, rw / 16});
            }
            auto t2 = std::chrono::steady_clock::now();
            std::printf("[Ref] Encoded %zu RGBA ref(s) via QwenImage21VaeEncoder (%.2f GiB): load %.2fs, encode %.1f ms\n",
                        refs.size(), enc.vram_weights_bytes() / 1073741824.0,
                        std::chrono::duration<double>(t1 - t0).count(),
                        std::chrono::duration<double, std::milli>(t2 - t1).count());
        }

        auto schedule = arcflux::make_qwen21_schedule(steps, 0.69f);
        std::vector<float> latents;
        {
            auto t0 = std::chrono::steady_clock::now();
            arcflux::QwenImage21DiT dit(q_dit, dit_path);
            for (const auto & [lp, ls] : loras) {
                dit.add_lora(lp, ls);
                std::printf("[LoRA] Loaded %s (scale=%.2f)\n", lp.c_str(), ls);
            }
            auto t1 = std::chrono::steady_clock::now();
            latents = dit.denoise(txt_cond.data(), n_txt, refs, h_lat, w_lat, noise.data(), schedule);
            auto t2 = std::chrono::steady_clock::now();
            std::printf("[3/4] Qwen-Image-2.1 Turbo INT8 DiT (%.2f GiB, %dx%d, %d steps): load %.2fs, denoise %.2fs (%.1f ms/step)\n",
                        dit.vram_weights_bytes() / 1073741824.0, width, height, steps,
                        std::chrono::duration<double>(t1 - t0).count(),
                        std::chrono::duration<double>(t2 - t1).count(),
                        std::chrono::duration<double, std::milli>(t2 - t1).count() / steps);
        }

        {
            auto t0 = std::chrono::steady_clock::now();
            arcflux::QwenImage21VaeDecoder vae(q_dit, vae_path);
            auto t1 = std::chrono::steady_clock::now();
            auto rgba = vae.decode_to_rgba(latents.data(), h_lat, w_lat);
            auto t2 = std::chrono::steady_clock::now();
            arcflux::write_png_rgba(out_path, width, height, rgba.data());
            auto t3 = std::chrono::steady_clock::now();
            std::printf("[4/4] Qwen-Image-2.1 BF16 RGBA VAE (%.2f GiB): load %.2fs, decode %.2fs, PNG write %.0f ms -> %s\n",
                        vae.vram_weights_bytes() / 1073741824.0,
                        std::chrono::duration<double>(t1 - t0).count(),
                        std::chrono::duration<double>(t2 - t1).count(),
                        std::chrono::duration<double, std::milli>(t3 - t2).count(),
                        out_path.c_str());
        }

        const auto t_total1 = std::chrono::steady_clock::now();
        std::printf("Total end-to-end time: %.2f s\n", std::chrono::duration<double>(t_total1 - t_total0).count());
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
