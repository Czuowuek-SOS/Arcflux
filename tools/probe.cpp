// Diagnostic probe: lists Level Zero GPUs (B580 + iGPU) and inspects safetensors / GGUF model files.
#include "device.h"
#include "gguf_file.h"
#include "safetensors_mmap.h"

#include <cstdio>
#include <string>

int main(int argc, char ** argv) {
    auto gpus = arcflux::level_zero_gpus();
    std::printf("ArcFlux device probe: found %zu Level Zero GPU(s)\n", gpus.size());
    for (size_t i = 0; i < gpus.size(); ++i) {
        auto info = arcflux::describe_device(gpus[i], static_cast<int>(i));
        std::printf("  [%d] %s (%s) | CUs=%u | total=%.2f GiB | free=%.2f GiB | sg=[%s]\n",
                    info.index, info.name.c_str(), info.is_discrete ? "discrete" : "integrated",
                    info.compute_units,
                    info.total_bytes / 1073741824.0,
                    info.free_bytes / 1073741824.0,
                    info.sub_group_sizes.c_str());
    }

    for (int a = 1; a < argc; ++a) {
        std::string path = argv[a];
        if (path.size() >= 12 && path.substr(path.size() - 12) == ".safetensors") {
            arcflux::SafeTensorsFile st(path);
            std::printf("\nSafeTensors: %s (%.2f GiB, %zu tensors)\n",
                        path.c_str(), st.file_size() / 1073741824.0, st.tensors().size());
            size_t shown = 0;
            for (const auto & t : st.tensors()) {
                if (shown++ < 8) {
                    std::printf("  %-58s %-7s [", t.name.c_str(), arcflux::dtype_name(t.dtype));
                    for (size_t d = 0; d < t.shape.size(); ++d) {
                        std::printf("%s%lld", d ? ", " : "", (long long) t.shape[d]);
                    }
                    std::printf("] (%.2f MiB)\n", t.n_bytes / 1048576.0);
                }
            }
            if (st.tensors().size() > 8) {
                std::printf("  ... (%zu more tensors)\n", st.tensors().size() - 8);
            }
        } else if (path.size() >= 5 && path.substr(path.size() - 5) == ".gguf") {
            arcflux::GgufFile gf(path);
            std::printf("\nGGUF: %s (%.2f GiB, %zu tensors, %zu meta keys)\n",
                        path.c_str(), gf.file_size() / 1073741824.0, gf.tensors().size(), gf.meta().size());
            if (const auto * arch = gf.find("general.architecture")) {
                std::printf("  general.architecture = %s\n", arch->s.c_str());
            }
            size_t shown = 0;
            for (const auto & t : gf.tensors()) {
                if (shown++ < 8) {
                    const auto * ti = arcflux::type_info(t.type);
                    std::printf("  %-45s %-8s [%lld, %lld] (%.2f MiB)\n",
                                t.name.c_str(), ti ? ti->name : "?",
                                (long long) t.ne[0], (long long) t.ne[1],
                                t.n_bytes / 1048576.0);
                }
            }
            if (gf.tensors().size() > 8) {
                std::printf("  ... (%zu more tensors)\n", gf.tensors().size() - 8);
            }
        }
    }
    return 0;
}
