// End-to-end FLUX.3 INT8-ConvRot DiT benchmark & numerical verification test.
#include "device.h"
#include "flux3_dit.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using arcflux::bf16;

int main(int argc, char ** argv) {
    const std::string model_path = (argc > 1)
        ? argv[1]
        : "/mnt/testowy/Models/FLUX.3-image-klein-int8/flux3-image-klein-int8-convrot.safetensors";
    const int H_lat = (argc > 2) ? std::atoi(argv[2]) : 64;   // 64x64 = 4096 tokens = 1024x1024 image!
    const int W_lat = (argc > 3) ? std::atoi(argv[3]) : 64;
    const int n_txt = (argc > 4) ? std::atoi(argv[4]) : 80;
    const int steps = (argc > 5) ? std::atoi(argv[5]) : 16;

    auto q = arcflux::make_dit_queue();
    auto info = arcflux::describe_device(q.get_device());
    std::printf("Device: %s (free %.2f / %.2f GiB)\n",
                info.name.c_str(), info.free_bytes / 1073741824.0, info.total_bytes / 1073741824.0);

    auto t_load0 = std::chrono::steady_clock::now();
    arcflux::Flux3DiT dit(q, model_path);
    auto t_load1 = std::chrono::steady_clock::now();
    std::printf("Loaded FLUX.3 INT8-ConvRot DiT (%.2f GiB VRAM) in %.2f s\n",
                dit.vram_weights_bytes() / 1073741824.0,
                std::chrono::duration<double>(t_load1 - t_load0).count());

    const int n_img = H_lat * W_lat;
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> noise(static_cast<size_t>(n_img) * 128);
    for (auto & v : noise) v = nd(rng);

    std::vector<float> img_ids(static_cast<size_t>(n_img) * 4, 0.0f);
    for (int y = 0; y < H_lat; ++y) {
        for (int x = 0; x < W_lat; ++x) {
            const int idx = y * W_lat + x;
            img_ids[idx * 4 + 1] = 0.5f * static_cast<float>(y);
            img_ids[idx * 4 + 2] = 0.5f * static_cast<float>(x);
        }
    }

    std::vector<bf16> txt_toks(static_cast<size_t>(n_txt) * 20480);
    for (auto & v : txt_toks) v = static_cast<bf16>(0.1f * nd(rng));
    std::vector<float> txt_ids(static_cast<size_t>(n_txt) * 4, 0.0f);
    for (int i = 0; i < n_txt; ++i) txt_ids[i * 4 + 3] = static_cast<float>(i);

    auto schedule = arcflux::make_flux3_schedule(steps, 16.0f);

    // Optional dump mode for 1:1 PyTorch parity check: ARCFLUX_PARITY_DIR=/tmp/af_parity
    if (const char * pdir = std::getenv("ARCFLUX_PARITY_DIR")) {
        std::string dir(pdir);
        auto write_bin = [](const std::string & fn, const void * p, size_t nbytes) {
            std::ofstream f(fn, std::ios::binary);
            f.write(reinterpret_cast<const char *>(p), nbytes);
        };
        write_bin(dir + "/noise.bin", noise.data(), noise.size() * sizeof(float));
        write_bin(dir + "/img_ids.bin", img_ids.data(), img_ids.size() * sizeof(float));
        write_bin(dir + "/txt_toks.bin", txt_toks.data(), txt_toks.size() * sizeof(bf16));
        write_bin(dir + "/txt_ids.bin", txt_ids.data(), txt_ids.size() * sizeof(float));
    }

    // Warmup 1 step (compiles oneDNN SDPA partitions & allocates scratch, matching PyTorch warmup)
    if (steps > 1 && !std::getenv("ARCFLUX_PARITY_DIR")) {
        auto warm_sched = std::vector<float>{schedule[0], schedule[1]};
        (void) dit.denoise(noise.data(), img_ids.data(), n_img, txt_toks.data(), txt_ids.data(), n_txt, nullptr, nullptr, 0, warm_sched);
    }

    auto t0 = std::chrono::steady_clock::now();
    auto out = dit.denoise(noise.data(), img_ids.data(), n_img, txt_toks.data(), txt_ids.data(), n_txt, nullptr, nullptr, 0, schedule);
    auto t1 = std::chrono::steady_clock::now();
    const double sec = std::chrono::duration<double>(t1 - t0).count();

    int n_nan = 0;
    double mean = 0.0, rms = 0.0;
    for (float v : out) {
        if (!std::isfinite(v)) ++n_nan;
        mean += v;
        rms += static_cast<double>(v) * v;
    }
    mean /= out.size();
    rms = std::sqrt(rms / out.size());
    std::printf("Denoise %dx%d (n_img=%d, n_txt=%d, %d steps): %.3f s (%.1f ms/step) | mean=%.4f rms=%.4f nan=%d\n",
                H_lat * 16, W_lat * 16, n_img, n_txt, steps, sec, sec * 1000.0 / steps, mean, rms, n_nan);

    if (const char * pdir = std::getenv("ARCFLUX_PARITY_DIR")) {
        std::ofstream f(std::string(pdir) + "/arcflux_out.bin", std::ios::binary);
        f.write(reinterpret_cast<const char *>(out.data()), out.size() * sizeof(float));
    }
    return n_nan == 0 ? 0 : 1;
}
