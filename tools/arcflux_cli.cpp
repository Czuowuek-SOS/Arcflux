// ArcFlux CLI & Resident HTTP Server/Daemon for FLUX.3 Image Klein on Intel Arc Battlemage.
#include "config.h"
#include "device.h"
#include "engine.h"
#include "flux3_dit.h"
#include "hf_download.h"
#include "http_server.h"
#include "png_write.h"
#include "qwen3_te.h"
#include "ref_cache.h"
#include "setup_wizard.h"
#include "term_preview.h"
#include "vae.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage(const char * prog) {
    const auto cfg_path = arcflux::default_config_path();
    std::printf(
        "ArcFlux - Native SYCL/Level Zero FLUX.3 Image Klein engine for Intel Arc Battlemage\n\n"
        "Usage:\n"
        "  %s --setup                        Interactive hardware-aware setup & model downloader\n"
        "  %s --prompt \"...\" [options]       Generate a single image (one-shot)\n"
        "  %s --serve [options]              Start resident HTTP server (models kept in VRAM)\n"
        "  %s --save-config [options]        Save default paths and flags persistently\n"
        "  %s --show-config                  Show active config file and effective defaults\n\n"
        "Generation options:\n"
        "  -p, --prompt TEXT       Text prompt to generate\n"
        "  -o, --out PATH          Output PNG file path (default: out.png)\n"
        "  -W, --width INT         Image width, multiple of 16 (default: 1024)\n"
        "  -H, --height INT        Image height, multiple of 16 (default: 1024)\n"
        "  -s, --steps INT         Euler flow-map steps (default: 16)\n"
        "      --seed INT          RNG seed (default: 42)\n"
        "  -r, --ref PATH          Reference image path (repeatable; latents cached on disk)\n"
        "      --ref-max-side INT  Max side length for reference images (default: 1024)\n"
        "      --te-igpu           Run Qwen3 Text Encoder on integrated GPU (level_zero:1)\n"
        "      --no-te-igpu        Run Qwen3 Text Encoder on primary GPU (overrides config)\n"
        "      --preview           Display generated image inline in terminal (Kitty/iTerm2/ANSI)\n"
        "      --no-preview        Disable inline terminal preview (overrides config)\n\n"
        "Server & Daemon options:\n"
        "      --serve             Run resident HTTP server (GET /health, POST /v1/images/generations, POST /v1/generate)\n"
        "      --host ADDR         Bind address (default: 127.0.0.1)\n"
        "      --port INT          Bind port (default: 8188)\n"
        "      --daemon            Fork into background daemon (requires --serve)\n"
        "      --pid-file PATH     Write daemon PID to file\n"
        "      --log-file PATH     Redirect daemon stdout/stderr to log file (default: /tmp/arcflux-daemon.log)\n\n"
        "Model paths:\n"
        "      --dit PATH          INT8-ConvRot DiT safetensors path\n"
        "      --te PATH           Qwen3-VL-4B GGUF path (Q8_0/Q6_K/Q4_K)\n"
        "      --vae PATH          AutoEncoder ae.safetensors path\n"
        "      --tokenizer PATH    Path to tokenizer.json or model directory\n"
        "      --python PATH       Python executable for tokenizer helper (default: auto)\n\n"
        "Hugging Face downloads (auto-cached in ~/.cache/arcflux/models, supports $HF_TOKEN):\n"
        "      --hf-te SPEC        Download GGUF text encoder (e.g. unsloth/Qwen3-VL-4B-Instruct-GGUF:Q6_K)\n"
        "      --hf-dit SPEC       Download DiT safetensors (org/repo[:file])\n"
        "      --hf-vae SPEC       Download VAE safetensors (org/repo[:file])\n"
        "      --hf-tokenizer SPEC Download tokenizer.json (org/repo[:file])\n"
        "      --models-dir PATH   Override local Hugging Face download cache directory\n\n"
        "Configuration:\n"
        "      --setup             Launch interactive setup wizard (hardware check + HF downloads)\n"
        "      --config PATH       Config file path (default: %s)\n"
        "      --save-config       Persist effective model paths and default flags to config\n"
        "      --show-config       Print effective configuration and exit\n"
        "  -h, --help              Show this help message\n\n"
        "Precedence: built-in defaults < config.toml < ARCFLUX_* env vars < CLI flags.\n",
        prog, prog, prog, prog, prog, cfg_path.c_str());
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        std::filesystem::path config_path = arcflux::default_config_path();
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "-h" || a == "--help") {
                print_usage(argv[0]);
                return 0;
            }
            if (a == "--config") {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for --config");
                config_path = argv[++i];
            }
        }

        arcflux::Config cfg;
        std::string cfg_err;
        bool cfg_loaded = arcflux::load_config(config_path, cfg, &cfg_err);
        if (!cfg_err.empty()) {
            std::fprintf(stderr, "Error loading config: %s\n", cfg_err.c_str());
            return 2;
        }
        arcflux::apply_env_overrides(cfg);

        std::string prompt;
        std::vector<std::string> ref_paths;
        bool save_cfg = false;
        bool show_cfg = false;
        bool setup_mode = false;
        bool serve_mode = false;
        bool daemon_mode = false;
        std::string pid_file;
        std::string log_file;
        std::string hf_te;
        std::string hf_dit;
        std::string hf_vae;
        std::string hf_tok;
        std::filesystem::path models_dir = arcflux::default_models_dir();

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto need = [&](const char * name) -> std::string {
                if (i + 1 >= argc) throw std::runtime_error(std::string("Missing value for ") + name);
                return argv[++i];
            };
            if (a == "-h" || a == "--help") { print_usage(argv[0]); return 0; }
            else if (a == "--config") { (void)need("--config"); }
            else if (a == "--save-config") save_cfg = true;
            else if (a == "--show-config") show_cfg = true;
            else if (a == "--setup" || a == "setup") setup_mode = true;
            else if (a == "--serve" || a == "serve") serve_mode = true;
            else if (a == "--daemon") daemon_mode = true;
            else if (a == "--host") cfg.host = need("--host");
            else if (a == "--port") cfg.port = std::stoi(need("--port"));
            else if (a == "--pid-file") pid_file = need("--pid-file");
            else if (a == "--log-file") log_file = need("--log-file");
            else if (a == "-p" || a == "--prompt") prompt = need("--prompt");
            else if (a == "-o" || a == "--out") cfg.out = need("--out");
            else if (a == "-W" || a == "--width") cfg.width = std::stoi(need("--width"));
            else if (a == "-H" || a == "--height") cfg.height = std::stoi(need("--height"));
            else if (a == "-s" || a == "--steps") cfg.steps = std::stoi(need("--steps"));
            else if (a == "--seed") cfg.seed = std::stoull(need("--seed"));
            else if (a == "-r" || a == "--ref") ref_paths.push_back(need("--ref"));
            else if (a == "--ref-max-side") cfg.ref_max_side = std::stoi(need("--ref-max-side"));
            else if (a == "--dit") cfg.dit = need("--dit");
            else if (a == "--te") cfg.te = need("--te");
            else if (a == "--vae") cfg.vae = need("--vae");
            else if (a == "--tokenizer") cfg.tokenizer = need("--tokenizer");
            else if (a == "--python") cfg.python = need("--python");
            else if (a == "--hf-te") hf_te = need("--hf-te");
            else if (a == "--hf-dit") hf_dit = need("--hf-dit");
            else if (a == "--hf-vae") hf_vae = need("--hf-vae");
            else if (a == "--hf-tokenizer") hf_tok = need("--hf-tokenizer");
            else if (a == "--models-dir") models_dir = need("--models-dir");
            else if (a == "--te-igpu") cfg.te_igpu = true;
            else if (a == "--no-te-igpu") cfg.te_igpu = false;
            else if (a == "--preview") cfg.preview = true;
            else if (a == "--no-preview") cfg.preview = false;
            else {
                std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
                print_usage(argv[0]);
                return 2;
            }
        }

        if (setup_mode) {
            return arcflux::run_setup_wizard(config_path, cfg, models_dir);
        }

        if (!hf_te.empty()) cfg.te = arcflux::hf_resolve_and_download(hf_te, arcflux::HfFileKind::GGUF, models_dir);
        if (!hf_dit.empty()) cfg.dit = arcflux::hf_resolve_and_download(hf_dit, arcflux::HfFileKind::Safetensors, models_dir);
        if (!hf_vae.empty()) cfg.vae = arcflux::hf_resolve_and_download(hf_vae, arcflux::HfFileKind::Safetensors, models_dir);
        if (!hf_tok.empty()) cfg.tokenizer = arcflux::hf_resolve_and_download(hf_tok, arcflux::HfFileKind::Tokenizer, models_dir);

        if (cfg.width % 16 != 0 || cfg.height % 16 != 0 || cfg.width < 64 || cfg.height < 64) {
            std::fprintf(stderr, "Error: width and height must be multiples of 16 (>= 64).\n");
            return 2;
        }
        if (cfg.steps < 1) {
            std::fprintf(stderr, "Error: steps must be >= 1.\n");
            return 2;
        }

        if (save_cfg) {
            std::string save_err;
            if (!arcflux::save_config(config_path, cfg, &save_err)) {
                std::fprintf(stderr, "Error saving config: %s\n", save_err.c_str());
                return 1;
            }
            cfg_loaded = true;
            std::printf("Saved configuration to %s\n", config_path.c_str());
            if (prompt.empty() && !show_cfg && !serve_mode) {
                return 0;
            }
        }

        if (show_cfg) {
            std::printf("%s", arcflux::format_config(cfg, config_path, cfg_loaded).c_str());
            return 0;
        }

        auto require_path = [&](const std::string & val, const char * flag) {
            if (val.empty()) {
                std::fprintf(stderr,
                             "Error: %s is not configured. Run 'arcflux --setup' for interactive setup, or pass %s PATH.\n",
                             flag, flag);
                return false;
            }
            return true;
        };

        // Locate helper script relative to binary
        std::filesystem::path exe_dir = std::filesystem::weakly_canonical(argv[0]).parent_path();
        std::string helper = (exe_dir.parent_path() / "scripts" / "tokenize_prompt.py").string();
        if (!std::filesystem::exists(helper)) {
            helper = (exe_dir / "scripts" / "tokenize_prompt.py").string();
        }
        if (!std::filesystem::exists(helper)) {
            std::fprintf(stderr, "Error: tokenizer helper script not found near %s\n", exe_dir.c_str());
            return 1;
        }

        // Resident HTTP Server / Daemon mode
        if (serve_mode) {
            if (!require_path(cfg.dit, "--dit") ||
                !require_path(cfg.te, "--te") ||
                !require_path(cfg.vae, "--vae") ||
                !require_path(cfg.tokenizer, "--tokenizer")) {
                return 2;
            }
            if (daemon_mode) {
                arcflux::daemonize_process(pid_file, log_file);
            }
            arcflux::ResidentEngine engine(cfg, helper);
            arcflux::ServerOptions sopts;
            sopts.host = cfg.host;
            sopts.port = cfg.port;
            sopts.daemon = daemon_mode;
            sopts.pid_file = pid_file;
            sopts.log_file = log_file;
            sopts.default_width = cfg.width;
            sopts.default_height = cfg.height;
            sopts.default_steps = cfg.steps;
            sopts.default_seed = cfg.seed;
            sopts.default_ref_max_side = cfg.ref_max_side;
            return arcflux::run_http_server(engine, sopts);
        }

        if (prompt.empty()) {
            std::fprintf(stderr, "Error: --prompt is required (or pass --serve / --show-config / --save-config).\n");
            print_usage(argv[0]);
            return 2;
        }

        if (!require_path(cfg.dit, "--dit") ||
            !require_path(cfg.te, "--te") ||
            !require_path(cfg.vae, "--vae") ||
            !require_path(cfg.tokenizer, "--tokenizer")) {
            return 2;
        }

        const auto t_total0 = std::chrono::steady_clock::now();

        std::vector<int32_t> tok_ids;
        std::vector<uint8_t> tok_mask;
        if (!arcflux::tokenize_prompt_via_helper(cfg.python, helper, cfg.tokenizer, prompt, tok_ids, tok_mask)) {
            std::fprintf(stderr, "Error: failed to tokenize prompt via %s\n", helper.c_str());
            return 1;
        }
        const int n_txt = static_cast<int>(tok_ids.size());
        std::printf("[1/4] Tokenized prompt -> %d tokens\n", n_txt);

        sycl::queue q_dit = arcflux::make_dit_queue();
        auto dit_info = arcflux::describe_device(q_dit.get_device());
        std::printf("[Device] DiT/VAE: %s (free %.2f / %.2f GiB)\n",
                    dit_info.name.c_str(), dit_info.free_bytes / 1073741824.0, dit_info.total_bytes / 1073741824.0);

        // Optional Reference Image Encoding (Tier-1 Disk Cache; lazy VAE Encoder load only on miss!)
        std::vector<arcflux::bf16> cond_tokens;
        std::vector<float> cond_ids;
        std::string cond_key;
        if (!ref_paths.empty()) {
            auto t_r0 = std::chrono::steady_clock::now();
            arcflux::RefLatentCache ref_cache;
            std::unique_ptr<arcflux::Flux3VaeEncoder> vae_enc;
            int hits = 0, misses = 0;
            std::vector<const arcflux::CachedRefLatent *> refs;
            auto enc_fn = [&](const uint8_t * rgb, int H, int W) {
                if (!vae_enc) vae_enc = std::make_unique<arcflux::Flux3VaeEncoder>(q_dit, cfg.vae);
                return vae_enc->encode_rgb_to_latents(rgb, H, W);
            };
            for (const auto & rp : ref_paths) {
                bool hit = false;
                refs.push_back(&ref_cache.get_or_encode_file(rp, cfg.ref_max_side, enc_fn, &hit));
                if (hit) ++hits; else ++misses;
            }
            arcflux::pack_ref_latents(refs, cond_tokens, cond_ids, cond_key);
            auto t_r1 = std::chrono::steady_clock::now();
            std::printf("[Ref] %zu reference(s) -> %zu cond tokens (cache hits=%d, misses=%d, %.1f ms)\n",
                        ref_paths.size(), cond_ids.size() / 4, hits, misses,
                        std::chrono::duration<double, std::milli>(t_r1 - t_r0).count());
        }
        const int n_cond = static_cast<int>(cond_ids.size() / 4);

        // Phase 1: Text Encoding (Qwen3-VL-4B GGUF)
        std::vector<arcflux::bf16> txt_cond;
        {
            sycl::queue q_te = (cfg.te_igpu && arcflux::make_igpu_queue().has_value())
                ? arcflux::make_igpu_queue().value()
                : q_dit;
            auto t0 = std::chrono::steady_clock::now();
            arcflux::Qwen3TextEncoder te(q_te, cfg.te);
            auto t1 = std::chrono::steady_clock::now();
            txt_cond = te.encode(tok_ids, &tok_mask);
            auto t2 = std::chrono::steady_clock::now();
            std::printf("[2/4] Qwen3-VL-4B GGUF (%.2f GiB): load %.2fs, encode %.1f ms\n",
                        te.vram_weights_bytes() / 1073741824.0,
                        std::chrono::duration<double>(t1 - t0).count(),
                        std::chrono::duration<double, std::milli>(t2 - t1).count());
        }

        // Phase 2: FLUX.3 INT8-ConvRot DiT Denoising
        const int h_lat = cfg.height / 16;
        const int w_lat = cfg.width / 16;
        const int n_img = h_lat * w_lat;

        std::mt19937_64 rng(cfg.seed);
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

        auto schedule = arcflux::make_flux3_schedule(cfg.steps, 16.0f);
        std::vector<float> latents;
        {
            auto t0 = std::chrono::steady_clock::now();
            arcflux::Flux3DiT dit(q_dit, cfg.dit);
            auto t1 = std::chrono::steady_clock::now();
            latents = dit.denoise(
                noise.data(), img_ids.data(), n_img,
                txt_cond.data(), txt_ids.data(), n_txt,
                n_cond > 0 ? cond_tokens.data() : nullptr,
                n_cond > 0 ? cond_ids.data() : nullptr,
                n_cond, schedule);
            auto t2 = std::chrono::steady_clock::now();
            std::printf("[3/4] FLUX.3 INT8 DiT (%dx%d, %d steps, %d cond): load %.2fs, denoise %.2fs (%.1f ms/step)\n",
                        cfg.width, cfg.height, cfg.steps, n_cond,
                        std::chrono::duration<double>(t1 - t0).count(),
                        std::chrono::duration<double>(t2 - t1).count(),
                        std::chrono::duration<double, std::milli>(t2 - t1).count() / cfg.steps);
        }

        // Phase 3: BF16 VAE Decode + PNG Write
        {
            auto t0 = std::chrono::steady_clock::now();
            arcflux::Flux3VaeDecoder vae(q_dit, cfg.vae);
            auto t1 = std::chrono::steady_clock::now();
            auto rgb = vae.decode_to_rgb(latents.data(), h_lat, w_lat);
            auto t2 = std::chrono::steady_clock::now();
            arcflux::write_png_rgb(cfg.out, cfg.width, cfg.height, rgb.data());
            auto t3 = std::chrono::steady_clock::now();
            std::printf("[4/4] BF16 VAE (%.2f GiB): load %.2fs, decode %.2fs, PNG write %.0f ms -> %s\n",
                        vae.vram_weights_bytes() / 1073741824.0,
                        std::chrono::duration<double>(t1 - t0).count(),
                        std::chrono::duration<double>(t2 - t1).count(),
                        std::chrono::duration<double, std::milli>(t3 - t2).count(),
                        cfg.out.c_str());
            if (cfg.preview) {
                arcflux::display_terminal_preview(cfg.out, rgb.data(), cfg.width, cfg.height);
            }
        }

        const auto t_total1 = std::chrono::steady_clock::now();
        std::printf("Total end-to-end time: %.2f s\n", std::chrono::duration<double>(t_total1 - t_total0).count());
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }
}
