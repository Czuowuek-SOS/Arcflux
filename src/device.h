// Level Zero / SYCL device management for ArcFlux (discrete Arc B580 + optional iGPU).
// Inspired by ArcAngel (https://github.com/itstxl/arcangel) by itstxl.
#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace arcflux {

struct DeviceInfo {
    int index = 0;
    std::string name;
    std::string backend;
    bool is_discrete = true;
    uint64_t total_bytes = 0;
    uint64_t free_bytes = 0;
    uint64_t max_alloc_bytes = 0;
    uint32_t compute_units = 0;
    std::string sub_group_sizes;
};

// Enumerate all Level Zero GPUs (discrete first, then integrated).
std::vector<sycl::device> level_zero_gpus();

// Describe a SYCL GPU device (queries real free VRAM via sysman when available).
DeviceInfo describe_device(const sycl::device & dev, int index = 0);

// Create an in-order SYCL queue for the discrete GPU (or ARCFLUX_DEVICE index).
sycl::queue make_dit_queue(bool profiling = false);

// Optionally create an in-order SYCL queue for the integrated GPU (for async Text Encoder pipelining).
std::optional<sycl::queue> make_igpu_queue(bool profiling = false);

}  // namespace arcflux
