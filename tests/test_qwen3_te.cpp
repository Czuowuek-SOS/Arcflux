// Verification & benchmark for quantized GGUF Qwen3-VL-4B Text Encoder on B580 or iGPU.
#include "device.h"
#include "qwen3_te.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    const std::string gguf_path = (argc > 1)
        ? argv[1]
        : "/mnt/testowy/Models/FLUX.3-image-klein-int8/Qwen3-VL-4B-Instruct-Q8_0.gguf";
    const bool use_igpu = (argc > 2 && std::string(argv[2]) == "--igpu");

    sycl::queue q = use_igpu ? arcflux::make_igpu_queue().value() : arcflux::make_dit_queue();
    auto info = arcflux::describe_device(q.get_device());
    std::printf("Device: %s (%s, free %.2f / %.2f GiB)\n",
                info.name.c_str(), info.is_discrete ? "discrete" : "integrated",
                info.free_bytes / 1073741824.0, info.total_bytes / 1073741824.0);

    auto t0 = std::chrono::steady_clock::now();
    arcflux::Qwen3TextEncoder te(q, gguf_path);
    auto t1 = std::chrono::steady_clock::now();
    std::printf("Loaded Qwen3-VL-4B (32 layers, %.2f GiB VRAM) in %.2f s\n",
                te.vram_weights_bytes() / 1073741824.0,
                std::chrono::duration<double>(t1 - t0).count());

    // Read token_ids + attention_mask from /tmp/af_te/ if present, else synthetic 80-token prompt
    std::vector<int32_t> toks;
    std::vector<uint8_t> mask;
    if (const char * dir = std::getenv("ARCFLUX_TE_DIR")) {
        std::ifstream ft(std::string(dir) + "/tokens.txt");
        int32_t v;
        while (ft >> v) toks.push_back(v);
        std::ifstream fm(std::string(dir) + "/mask.txt");
        int mv;
        while (fm >> mv) mask.push_back(static_cast<uint8_t>(mv));
    }
    if (toks.empty()) {
        toks.assign(80, 151643);
        toks[0] = 151644; toks[1] = 872; toks[2] = 198; toks[3] = 785; toks[4] = 3283;
        mask.assign(80, 0);
        for (int i = 0; i < 12; ++i) mask[i] = 1;
    }

    // Warmup
    auto out = te.encode(toks, &mask);

    auto e0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 3; ++i) out = te.encode(toks, &mask);
    auto e1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(e1 - e0).count() / 3.0;

    int n_nan = 0;
    double rms = 0.0;
    for (auto v : out) {
        float f = static_cast<float>(v);
        if (!std::isfinite(f)) ++n_nan;
        rms += static_cast<double>(f) * f;
    }
    rms = std::sqrt(rms / out.size());
    std::printf("Encoded %zu tokens -> [%zu, 20480] bf16 in %.1f ms | rms=%.4f nan=%d\n",
                toks.size(), toks.size(), ms, rms, n_nan);

    if (const char * dir = std::getenv("ARCFLUX_TE_DIR")) {
        std::ofstream fo(std::string(dir) + "/arcflux_te.bin", std::ios::binary);
        fo.write(reinterpret_cast<const char *>(out.data()), out.size() * sizeof(arcflux::bf16));
    }
    return n_nan == 0 ? 0 : 1;
}
