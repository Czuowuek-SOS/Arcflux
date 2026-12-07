#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace arcflux {

struct RgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;  // [height * width * 3]
};

// Load PNG/JPEG/BMP/TGA/etc. from disk into RGB8.
RgbImage load_image_rgb(const std::string & path);

// Load PNG/JPEG/BMP/TGA/etc. from memory buffer into RGB8.
RgbImage load_image_rgb_from_memory(const uint8_t * data, size_t len);

// Resize RGB image preserving aspect ratio so max(w, h) <= max_side and both w, h are multiples of 16 (>= 64).
RgbImage resize_for_flux3_ref(const RgbImage & src, int max_side = 1024);

}  // namespace arcflux
