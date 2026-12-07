#include "setup_wizard.h"
#include "device.h"
#include "hf_download.h"
#include "term_preview.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace arcflux {

namespace {

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string trim(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string prompt_line(const std::string & label, const std::string & def_val = "") {
    if (def_val.empty()) {
        std::printf("%s: ", label.c_str());
    } else {
        std::printf("%s [%s]: ", label.c_str(), def_val.c_str());
    }
    std::fflush(stdout);
    std::string line;
    if (!std::getline(std::cin, line)) {
        return def_val;
    }
    line = trim(line);
    return line.empty() ? def_val : line;
}

bool prompt_yes_no(const std::string & label, bool def_yes) {
    std::string ans = to_lower(prompt_line(label, def_yes ? "Y/n" : "y/N"));
    if (ans == "y/n" || ans == "y" || ans == "yes") return true;
    if (ans == "n" || ans == "no") return false;
    return def_yes;
}

std::string format_size(const std::filesystem::path & p) {
    std::error_code ec;
    auto sz = std::filesystem::file_size(p, ec);
    if (ec || sz == 0) return "";
    char buf[32];
    if (sz >= 1073741824ULL) {
        std::snprintf(buf, sizeof(buf), "%.2f GiB", sz / 1073741824.0);
    } else {
        std::snprintf(buf, sizeof(buf), "%.1f MiB", sz / 1048576.0);
    }
    return buf;
}

struct DiscoveredModels {
    std::string dit;
    std::string vae;
    std::string tokenizer;
    std::map<std::string, std::string> ggufs;  // quant tag ("Q8_0", "Q6_K", "Q4_K_M", ...) -> path
};

void inspect_file(const std::filesystem::path & p, DiscoveredModels & out) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(p, ec)) return;
    if (std::filesystem::file_size(p, ec) == 0) return;

    const std::string name = to_lower(p.filename().string());
    if (name == "ae.safetensors" && out.vae.empty()) {
        out.vae = p.string();
    } else if (name == "tokenizer.json" && out.tokenizer.empty()) {
        out.tokenizer = p.string();
    } else if (name.find("convrot") != std::string::npos && name.size() > 12 &&
               name.substr(name.size() - 12) == ".safetensors" && out.dit.empty()) {
        out.dit = p.string();
    } else if (name.size() > 5 && name.substr(name.size() - 5) == ".gguf" &&
               name.find("qwen") != std::string::npos &&
               name.find("mmproj") == std::string::npos) {
        if (name.find("q8_0") != std::string::npos && !out.ggufs.count("Q8_0")) out.ggufs["Q8_0"] = p.string();
        else if (name.find("q6_k") != std::string::npos && !out.ggufs.count("Q6_K")) out.ggufs["Q6_K"] = p.string();
        else if (name.find("q4_k_m") != std::string::npos && !out.ggufs.count("Q4_K_M")) out.ggufs["Q4_K_M"] = p.string();
        else if (name.find("q4_k") != std::string::npos && !out.ggufs.count("Q4_K_M")) out.ggufs["Q4_K_M"] = p.string();
    }
}

DiscoveredModels scan_local_models(const Config & cfg, const std::filesystem::path & models_dir) {
    DiscoveredModels found;
    // 1. Prioritize currently configured paths if they exist
    auto check_cfg = [&](const std::string & p) {
        if (!p.empty()) inspect_file(p, found);
    };
    check_cfg(cfg.dit);
    check_cfg(cfg.te);
    check_cfg(cfg.vae);
    check_cfg(cfg.tokenizer);

    // 2. Scan sibling directories of configured models + models_dir
    std::vector<std::filesystem::path> roots;
    roots.push_back(models_dir);
    for (const auto & p : {cfg.dit, cfg.te, cfg.vae}) {
        if (!p.empty()) {
            auto par = std::filesystem::path(p).parent_path();
            if (!par.empty()) roots.push_back(par);
        }
    }

    std::error_code ec;
    for (const auto & root : roots) {
        if (!std::filesystem::exists(root, ec)) continue;
        for (auto it = std::filesystem::recursive_directory_iterator(
                 root, std::filesystem::directory_options::skip_permission_denied, ec);
             it != std::filesystem::recursive_directory_iterator();
             it.increment(ec)) {
            if (it.depth() > 3) {
                it.disable_recursion_pending();
                continue;
            }
            inspect_file(it->path(), found);
        }
    }
    return found;
}

bool is_hf_spec(const std::string & s) {
    if (s.empty() || s[0] == '/' || s[0] == '.') return false;
    std::error_code ec;
    if (std::filesystem::exists(s, ec)) return false;
    return s.find('/') != std::string::npos;
}

}  // namespace

int run_setup_wizard(
    const std::filesystem::path & config_path,
    Config & cfg,
    const std::filesystem::path & models_dir) {
    std::printf("=================================================================\n");
    std::printf("  ArcFlux Interactive Setup Wizard\n");
    std::printf("=================================================================\n\n");

    // Step 1: Hardware Detection
    double vram_gib = 12.0;
    bool has_igpu = false;
    std::string gpu_name = "Unknown GPU";
    std::string igpu_name;
    try {
        sycl::queue q_dit = make_dit_queue();
        auto info = describe_device(q_dit.get_device());
        gpu_name = info.name;
        vram_gib = info.total_bytes / 1073741824.0;
        std::printf("[1/5] Hardware Detection\n");
        std::printf("  Primary GPU : %s (%.2f GiB VRAM, %.2f GiB free)\n",
                    gpu_name.c_str(), vram_gib, info.free_bytes / 1073741824.0);
        if (auto ig = make_igpu_queue(); ig.has_value()) {
            has_igpu = true;
            igpu_name = describe_device(ig->get_device()).name;
            std::printf("  iGPU        : %s (available for --te-igpu offload)\n", igpu_name.c_str());
        }
    } catch (const std::exception & e) {
        std::printf("[1/5] Hardware Detection (warning: %s)\n", e.what());
    }

    const std::string rec_quant = (vram_gib >= 11.0) ? "Q6_K" : "Q4_K_M";
    if (vram_gib >= 11.0) {
        std::printf("  Recommendation: Q6_K (~2.6 GiB) for optimal resident server headroom, or Q8_0 (3.20 GiB) for max fidelity.\n\n");
    } else {
        std::printf("  Recommendation: Q4_K_M (~1.85 GiB)%s to stay comfortably within %.1f GiB VRAM.\n\n",
                    has_igpu ? " + iGPU text encoder offload" : "", vram_gib);
    }

    auto found = scan_local_models(cfg, models_dir);

    // Step 2: FLUX.3 INT8-ConvRot DiT
    std::printf("[2/5] FLUX.3 Image Klein INT8-ConvRot DiT (~5.43 GiB)\n");
    const std::string local_dit = !cfg.dit.empty() && std::filesystem::exists(cfg.dit) ? cfg.dit : found.dit;
    if (!local_dit.empty()) {
        std::printf("  [1] Use local file (%s) [downloaded]: %s\n", format_size(local_dit).c_str(), local_dit.c_str());
        std::printf("  [2] Download from Hugging Face (mosche-brain/FLUX.3-image-klein-int8-convrot)\n");
        std::printf("  [3] Enter custom local path or HF repo\n");
        std::string c = prompt_line("  Select DiT option", "1");
        if (c == "1") {
            cfg.dit = local_dit;
        } else if (c == "2") {
            cfg.dit = hf_resolve_and_download("mosche-brain/FLUX.3-image-klein-int8-convrot", HfFileKind::Safetensors, models_dir);
        } else {
            std::string custom = prompt_line("  Path or HF repo (org/repo[:file])");
            cfg.dit = is_hf_spec(custom)
                ? hf_resolve_and_download(custom, HfFileKind::Safetensors, models_dir)
                : custom;
        }
    } else {
        std::printf("  [1] Download from Hugging Face (mosche-brain/FLUX.3-image-klein-int8-convrot) [recommended]\n");
        std::printf("  [2] Enter local safetensors path or custom HF repo\n");
        std::string c = prompt_line("  Select DiT option", "1");
        if (c == "1") {
            cfg.dit = hf_resolve_and_download("mosche-brain/FLUX.3-image-klein-int8-convrot", HfFileKind::Safetensors, models_dir);
        } else {
            std::string custom = prompt_line("  Path or HF repo (org/repo[:file])");
            cfg.dit = is_hf_spec(custom)
                ? hf_resolve_and_download(custom, HfFileKind::Safetensors, models_dir)
                : custom;
        }
    }
    std::printf("\n");

    // Step 3: Qwen3-VL-4B Text Encoder GGUF
    std::printf("[3/5] Qwen3-VL-4B Text Encoder (GGUF)\n");
    struct QuantOpt {
        const char * tag;
        const char * desc;
        const char * hf_spec;
    };
    const QuantOpt qopts[3] = {
        {"Q6_K",   "~2.60 GiB VRAM — best balance of quality & resident headroom", "unsloth/Qwen3-VL-4B-Instruct-GGUF:Q6_K"},
        {"Q8_0",   " 3.20 GiB VRAM — highest fidelity (cosine=0.999998 vs BF16)", "unsloth/Qwen3-VL-4B-Instruct-GGUF:Q8_0"},
        {"Q4_K_M", "~1.85 GiB VRAM — smallest footprint for 8-10 GiB GPUs",       "unsloth/Qwen3-VL-4B-Instruct-GGUF:Q4_K_M"},
    };

    int def_q_idx = 1;
    // Prefer an already-downloaded quant if it matches or is configured, else hardware recommendation
    for (int i = 0; i < 3; ++i) {
        if (rec_quant == qopts[i].tag) def_q_idx = i + 1;
    }
    if (!cfg.te.empty() && std::filesystem::exists(cfg.te)) {
        std::string tl = to_lower(cfg.te);
        for (int i = 0; i < 3; ++i) {
            if (tl.find(to_lower(qopts[i].tag)) != std::string::npos) {
                def_q_idx = i + 1;
                break;
            }
        }
    }

    for (int i = 0; i < 3; ++i) {
        const bool is_rec = (rec_quant == qopts[i].tag);
        auto it = found.ggufs.find(qopts[i].tag);
        const bool is_dl = (it != found.ggufs.end());
        std::printf("  [%d] %-6s (%s)%s%s\n",
                    i + 1,
                    qopts[i].tag,
                    qopts[i].desc,
                    is_rec ? " [recommended]" : "",
                    is_dl ? " [downloaded]" : "");
        if (is_dl) {
            std::printf("             -> %s (%s)\n", it->second.c_str(), format_size(it->second).c_str());
        }
    }
    std::printf("  [4] Enter custom local .gguf path or HF repo\n");

    std::string qc = prompt_line("  Select Text Encoder quant", std::to_string(def_q_idx));
    if (qc == "1" || qc == "2" || qc == "3") {
        const auto & opt = qopts[std::stoi(qc) - 1];
        if (auto it = found.ggufs.find(opt.tag); it != found.ggufs.end()) {
            cfg.te = it->second;
            std::printf("  Using local %s: %s\n", opt.tag, cfg.te.c_str());
        } else {
            cfg.te = hf_resolve_and_download(opt.hf_spec, HfFileKind::GGUF, models_dir);
        }
    } else {
        std::string custom = prompt_line("  Path or HF repo (org/repo:quant)");
        cfg.te = is_hf_spec(custom)
            ? hf_resolve_and_download(custom, HfFileKind::GGUF, models_dir)
            : custom;
    }

    if (has_igpu) {
        const bool def_igpu = (vram_gib < 11.0) ? true : cfg.te_igpu;
        cfg.te_igpu = prompt_yes_no("  Offload Qwen3 Text Encoder to iGPU (" + igpu_name + ")?", def_igpu);
    }
    std::printf("\n");

    // Step 4: Tokenizer & AutoEncoder (VAE)
    std::printf("[4/5] Tokenizer & AutoEncoder (VAE)\n");
    const std::string local_tok = !cfg.tokenizer.empty() && std::filesystem::exists(cfg.tokenizer) ? cfg.tokenizer : found.tokenizer;
    if (!local_tok.empty()) {
        std::printf("  Tokenizer [downloaded]: %s\n", local_tok.c_str());
        if (prompt_yes_no("  Keep this tokenizer.json?", true)) {
            cfg.tokenizer = local_tok;
        } else {
            cfg.tokenizer = hf_resolve_and_download("Qwen/Qwen3-VL-4B-Instruct:tokenizer.json", HfFileKind::Tokenizer, models_dir);
        }
    } else {
        std::printf("  Downloading Qwen3-VL-4B tokenizer.json (~11 MiB, public)...\n");
        cfg.tokenizer = hf_resolve_and_download("Qwen/Qwen3-VL-4B-Instruct:tokenizer.json", HfFileKind::Tokenizer, models_dir);
    }

    const std::string local_vae = !cfg.vae.empty() && std::filesystem::exists(cfg.vae) ? cfg.vae : found.vae;
    if (!local_vae.empty()) {
        std::printf("  [1] Use local ae.safetensors (%s) [downloaded]: %s\n", format_size(local_vae).c_str(), local_vae.c_str());
        std::printf("  [2] Download from Hugging Face (black-forest-labs/flux-3-image-klein:ae.safetensors)\n");
        std::printf("  [3] Enter custom local path or HF repo\n");
        std::string vc = prompt_line("  Select VAE option", "1");
        if (vc == "1") {
            cfg.vae = local_vae;
        } else if (vc == "2") {
            cfg.vae = hf_resolve_and_download("black-forest-labs/flux-3-image-klein:ae.safetensors", HfFileKind::Safetensors, models_dir);
        } else {
            std::string custom = prompt_line("  Path or HF repo (org/repo:ae.safetensors)");
            cfg.vae = is_hf_spec(custom)
                ? hf_resolve_and_download(custom, HfFileKind::Safetensors, models_dir)
                : custom;
        }
    } else {
        std::printf("  [1] Download ae.safetensors from Hugging Face (black-forest-labs/flux-3-image-klein:ae.safetensors)\n");
        std::printf("  [2] Enter local ae.safetensors path or custom HF repo\n");
        std::string vc = prompt_line("  Select VAE option", "1");
        if (vc == "1") {
            cfg.vae = hf_resolve_and_download("black-forest-labs/flux-3-image-klein:ae.safetensors", HfFileKind::Safetensors, models_dir);
        } else {
            std::string custom = prompt_line("  Path or HF repo (org/repo:ae.safetensors)");
            cfg.vae = is_hf_spec(custom)
                ? hf_resolve_and_download(custom, HfFileKind::Safetensors, models_dir)
                : custom;
        }
    }
    std::printf("\n");

    // Step 5: Defaults & Terminal Preview
    std::printf("[5/5] Default Generation Settings\n");
    std::string def_res = std::to_string(cfg.width) + "x" + std::to_string(cfg.height);
    std::string res = prompt_line("  Default resolution (WxH, multiples of 16)", def_res);
    if (auto x = res.find('x'); x != std::string::npos) {
        int w = std::stoi(res.substr(0, x));
        int h = std::stoi(res.substr(x + 1));
        if (w >= 64 && h >= 64 && w % 16 == 0 && h % 16 == 0) {
            cfg.width = w;
            cfg.height = h;
        }
    }
    cfg.steps = std::stoi(prompt_line("  Default Euler steps", std::to_string(cfg.steps)));

    const auto proto = detect_preview_protocol();
    const bool gpu_term = (proto == PreviewProtocol::Kitty || proto == PreviewProtocol::ITerm2);
    const bool def_prev = cfg.preview || gpu_term;
    std::string prev_hint = gpu_term ? " (GPU inline graphics detected!)" : " (ANSI half-block fallback)";
    cfg.preview = prompt_yes_no("  Enable inline terminal image preview by default?" + prev_hint, def_prev);

    std::string save_err;
    if (!save_config(config_path, cfg, &save_err)) {
        std::fprintf(stderr, "Error saving configuration: %s\n", save_err.c_str());
        return 1;
    }

    std::printf("\n=================================================================\n");
    std::printf("  Setup complete! Saved configuration to:\n  %s\n", config_path.c_str());
    std::printf("=================================================================\n\n");
    std::printf("Try generating your first image:\n");
    std::printf("  arcflux -p \"A glowing cyberpunk street in Tokyo at dusk, 35mm film\" -o out.png\n\n");
    std::printf("Or start the resident HTTP server / daemon:\n");
    std::printf("  arcflux --serve --port %d\n", cfg.port);
    return 0;
}

}  // namespace arcflux
