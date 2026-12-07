// Level Zero / SYCL device management for ArcFlux.
// Adapted from ArcAngel (https://github.com/itstxl/arcangel) by itstxl.
#include "device.h"

#include <algorithm>
#include <cstdlib>
#include <sstream>
#include <stdexcept>

namespace arcflux {

namespace {

void ensure_sysman() {
    static const bool done = [] {
        setenv("ZES_ENABLE_SYSMAN", "1", 0);
        return true;
    }();
    (void) done;
}

bool is_integrated_gpu(const sycl::device & dev) {
    // Discrete Intel Arc cards do not have host unified memory; integrated Xe-LPG GPUs do.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    return dev.get_info<sycl::info::device::host_unified_memory>();
#pragma clang diagnostic pop
}

sycl::property_list make_props(bool profiling) {
    if (profiling) {
        return sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}};
    }
    return sycl::property_list{sycl::property::queue::in_order{}};
}

}  // namespace

std::vector<sycl::device> level_zero_gpus() {
    ensure_sysman();
    std::vector<sycl::device> gpus;
    for (const auto & plat : sycl::platform::get_platforms()) {
        if (plat.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (const auto & dev : plat.get_devices(sycl::info::device_type::gpu)) {
            gpus.push_back(dev);
        }
    }
    // Sort discrete GPUs first (largest VRAM first), then integrated GPUs.
    std::stable_sort(gpus.begin(), gpus.end(), [](const sycl::device & a, const sycl::device & b) {
        const bool ia = is_integrated_gpu(a);
        const bool ib = is_integrated_gpu(b);
        if (ia != ib) return !ia;
        return a.get_info<sycl::info::device::global_mem_size>() >
               b.get_info<sycl::info::device::global_mem_size>();
    });
    return gpus;
}

DeviceInfo describe_device(const sycl::device & dev, int index) {
    ensure_sysman();
    DeviceInfo info;
    info.index = index;
    info.name = dev.get_info<sycl::info::device::name>();
    info.backend = "level_zero";
    info.is_discrete = !is_integrated_gpu(dev);
    info.total_bytes = dev.get_info<sycl::info::device::global_mem_size>();
    info.max_alloc_bytes = dev.get_info<sycl::info::device::max_mem_alloc_size>();
    info.compute_units = dev.get_info<sycl::info::device::max_compute_units>();

    if (dev.has(sycl::aspect::ext_intel_free_memory)) {
        try {
            info.free_bytes = dev.get_info<sycl::ext::intel::info::device::free_memory>();
        } catch (...) {
            info.free_bytes = 0;
        }
    }

    std::ostringstream oss;
    const auto sgs = dev.get_info<sycl::info::device::sub_group_sizes>();
    for (size_t i = 0; i < sgs.size(); ++i) {
        if (i) oss << ",";
        oss << sgs[i];
    }
    info.sub_group_sizes = oss.str();
    return info;
}

sycl::queue make_dit_queue(bool profiling) {
    auto gpus = level_zero_gpus();
    if (gpus.empty()) {
        throw std::runtime_error("arcflux: no Level Zero GPU devices found");
    }
    int pick = 0;
    if (const char * env = std::getenv("ARCFLUX_DEVICE")) {
        pick = std::atoi(env);
        if (pick < 0 || pick >= (int) gpus.size()) {
            throw std::runtime_error("arcflux: ARCFLUX_DEVICE out of range");
        }
    }
    return sycl::queue(gpus[pick], make_props(profiling));
}

std::optional<sycl::queue> make_igpu_queue(bool profiling) {
    auto gpus = level_zero_gpus();
    for (const auto & dev : gpus) {
        if (is_integrated_gpu(dev)) {
            return sycl::queue(dev, make_props(profiling));
        }
    }
    return std::nullopt;
}

}  // namespace arcflux
