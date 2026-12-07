// ArcFlux CLI: End-to-end FLUX.3 Image Klein (Qwen3-VL-4B GGUF + INT8-ConvRot DiT + BF16 VAE -> PNG).
#include "device.h"
#include "flux3_dit.h"
#include "png_write.h"
#include "qwen3_te.h"
#include "vae.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(const char * prog) {
    std::printf(
        "ArcFlux - Native SYCL/Level Zero FLUX.3 Image Klein engine for Intel Arc Battlemage\n\n"
        "Usage:\n"
        "  %s --prompt \"...\" [options]\n\n"
        "Options:\n"
        "  -p, --prompt TEXT       Text prompt to generate\n"
        "  -o, --out PATH          Output PNG file path (default: out.png)\n"
        "  -W, --width INT         Image width, multiple of 16 (default: 1024)\n"
        "  -H, --height INT        Image height, multiple of 16 (default: 1024)\n"
        "  -s, --steps INT         Euler flow-map steps (default: 16)\n"
        "      --seed INT          RNG seed (default: 42)\n"
        "      --dit PATH          INT8-ConvRot DiT safetensors path\n"
        "      --te PATH           Qwen3-VL-4B GGUF path (Q8_0/Q6_K/Q4_K)\n"
        "      --vae PATH          AutoEncoder ae.safetensors path\n"
        "      --tokenizer PATH    Path to tokenizer.json or model directory\n"
        "      --te-igpu           Run Qwen3 Text Encoder on integrated GPU (level_zero:1)\n"
        "  -h, --help              Show this help message\n",
        prog);
}

std::string shell_quote(const std::string & s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

bool tokenize_via_helper(
    const std::string & helper_script,
    const std::string & tokenizer_path,
    const std::string & prompt,
    std::vector<int32_t> & ids,
    std::vector<uint8_t> & mask) {
    // Prefer torchbox venv python if available (has fast rust `tokenizers`), else system python3
    std::string py = "python3";
    if (std::filesystem::exists("/home/jaro/Development/torchbox/.venv/bin/python")) {
        py = "/home/jaro/Development/torchbox/.venv/bin/python";
    }
    std::string cmd = py + " " + shell_quote(helper_script) +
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

}  // namespace

int main(int argc, char ** argv) {
    std::string prompt;
    std::string out_path = "out.png";
    std::string dit_path = "/mnt/testowy/Models/FLUX.3-image-klein-int8/flux3-image-klein-int8-convrot.safetensors";
    std::string te_path  = "/mnt/testowy/Models/FLUX.3-image-klein-int8/Qwen3-VL-4B-Instruct-Q8_0.gguf";
    std::string vae_path = "/mnt/testowy/Models/FLUX.3-image-klein-int8/ae.safetensors";
    std::string tok_path = "/mnt/testowy/Models/FLUX.3-image-klein-fp8/text_encoder/tokenizer.json";
    int width = 1024;
    int height = 1024;
    int steps = 16;
    uint64_t seed = 42;
    bool te_igpu = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
            return argv[++i];
        };
        if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
        else if (a == "-p" || a == "--prompt") prompt = need("--prompt");
        else if (a == "-o" || a == "--out") out_path = need("--out");
        else if (a == "-W" || a == "--width") width = std::stoi(need("--width"));
        else if (a == "-H" || a == "--height") height = std::stoi(need("--height"));
        else if (a == "-s" || a == "--steps") steps = std::stoi(need("--steps"));
        else if (a == "--seed") seed = std::stoull(need("--seed"));
        else if (a == "--dit") dit_path = need("--dit");
        else if (a == "--te") te_path = need("--te");
        else if (a == "--vae") vae_path = need("--vae");
        else if (a == "--tokenizer") tok_path = need("--tokenizer");
        else if (a == "--te-igpu") te_igpu = true;
        else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (prompt.empty()) {
        std::fprintf(stderr, "Error: --prompt is required.\n");
        print_usage(argv[0]);
        return 2;
    }
    if (width % 16 != 0 || height % 16 != 0 || width < 64 || height < 64) {
        std::fprintf(stderr, "Error: width and height must be multiples of 16 (>= 64).\n");
        return 2;
    }

    const auto t_total0 = std::chrono::steady_clock::now();

    // Locate helper script relative to binary or repo
    std::filesystem::path exe_dir = std::filesystem::weakly_canonical(argv[0]).parent_path();
    std::string helper = (exe_dir.parent_path() / "scripts" / "tokenize_prompt.py").string();
    if (!std::filesystem::exists(helper)) {
        helper = "/home/jaro/Development/llama/arcflux/scripts/tokenize_prompt.py";
    }

    std::vector<int32_t> tok_ids;
    std::vector<uint8_t> tok_mask;
    if (!tokenize_via_helper(helper, tok_path, prompt, tok_ids, tok_mask)) {
        std::fprintf(stderr, "Error: failed to tokenize prompt via %s\n", helper.c_str());
        return 1;
    }
    const int n_txt = static_cast<int>(tok_ids.size());
    std::printf("[1/4] Tokenized prompt -> %d tokens\n", n_txt);

    // Phase 1: Text Encoding (Qwen3-VL-4B GGUF)
    sycl::queue q_dit = arcflux::make_dit_queue();
    auto dit_info = arcflux::describe_device(q_dit.get_device());
    std::printf("[Device] DiT/VAE: %s (free %.2f / %.2f GiB)\n",
                dit_info.name.c_str(), dit_info.free_bytes / 1073741824.0, dit_info.total_bytes / 1073741824.0);

    std::vector<arcflux::bf16> txt_cond;
    {
        sycl::queue q_te = (te_igpu && arcflux::make_igpu_queue().has_value())
            ? arcflux::make_igpu_queue().value()
            : q_dit;
        auto t0 = std::chrono::steady_clock::now();
        arcflux::Qwen3TextEncoder te(q_te, te_path);
        auto t1 = std::chrono::steady_clock::now();
        txt_cond = te.encode(tok_ids, &tok_mask);
        auto t2 = std::chrono::steady_clock::now();
        std::printf("[2/4] Qwen3-VL-4B GGUF (%.2f GiB): load %.2fs, encode %.1f ms\n",
                    te.vram_weights_bytes() / 1073741824.0,
                    std::chrono::duration<double>(t1 - t0).count(),
                    std::chrono::duration<double, std::milli>(t2 - t1).count());
    }  // release TE VRAM for single-shot CLI headroom

    // Phase 2: FLUX.3 INT8-ConvRot DiT Denoising
    const int h_lat = height / 16;
    const int w_lat = width / 16;
    const int n_img = h_lat * w_lat;

    std::mt19937_64 rng(seed);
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

    auto schedule = arcflux::make_flux3_schedule(steps, 16.0f);
    std::vector<float> latents;
    {
        auto t0 = std::chrono::steady_clock::now();
        arcflux::Flux3DiT dit(q_dit, dit_path);
        auto t1 = std::chrono::steady_clock::now();
        latents = dit.denoise(noise.data(), img_ids.data(), n_img, txt_cond.data(), txt_ids.data(), n_txt, nullptr, nullptr, 0, schedule);
        auto t2 = std::chrono::steady_clock::now();
        std::printf("[3/4] FLUX.3 INT8 DiT (%dx%d, %d steps): load %.2fs, denoise %.2fs (%.1f ms/step)\n",
                    width, height, steps,
                    std::chrono::duration<double>(t1 - t0).count(),
                    std::chrono::duration<double>(t2 - t1).count(),
                    std::chrono::duration<double, std::milli>(t2 - t1).count() / steps);
    }

    // Phase 3: BF16 VAE Decode + PNG Write
    {
        auto t0 = std::chrono::steady_clock::now();
        arcflux::Flux3VaeDecoder vae(q_dit, vae_path);
        auto t1 = std::chrono::steady_clock::now();
        auto rgb = vae.decode_to_rgb(latents.data(), h_lat, w_lat);
        auto t2 = std::chrono::steady_clock::now();
        arcflux::write_png_rgb(out_path, width, height, rgb.data());
        auto t3 = std::chrono::steady_clock::now();
        std::printf("[4/4] BF16 VAE (%.2f GiB): load %.2fs, decode %.2fs, PNG write %.0f ms -> %s\n",
                    vae.vram_weights_bytes() / 1073741824.0,
                    std::chrono::duration<double>(t1 - t0).count(),
                    std::chrono::duration<double>(t2 - t1).count(),
                    std::chrono::duration<double, std::milli>(t3 - t2).count(),
                    out_path.c_str());
    }

    const auto t_total1 = std::chrono::steady_clock::now();
    std::printf("Total end-to-end time: %.2f s\n", std::chrono::duration<double>(t_total1 - t_total0).count());
    return 0;
}
