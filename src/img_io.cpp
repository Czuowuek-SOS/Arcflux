#include "img_io.h"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#include <stb/stb_image.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace arcflux {

RgbImage load_image_rgb(const std::string & path) {
    int w = 0, h = 0, comp = 0;
    uint8_t * raw = stbi_load(path.c_str(), &w, &h, &comp, 3);
    if (!raw) {
        throw std::runtime_error("Failed to decode image file: " + path);
    }
    RgbImage img;
    img.width = w;
    img.height = h;
    img.rgb.assign(raw, raw + static_cast<size_t>(w) * h * 3);
    stbi_image_free(raw);
    return img;
}

RgbImage load_image_rgb_from_memory(const uint8_t * data, size_t len) {
    int w = 0, h = 0, comp = 0;
    uint8_t * raw = stbi_load_from_memory(data, static_cast<int>(len), &w, &h, &comp, 3);
    if (!raw) {
        throw std::runtime_error("Failed to decode image from memory buffer");
    }
    RgbImage img;
    img.width = w;
    img.height = h;
    img.rgb.assign(raw, raw + static_cast<size_t>(w) * h * 3);
    stbi_image_free(raw);
    return img;
}

RgbImage resize_for_flux3_ref(const RgbImage & src, int max_side) {
    if (src.width <= 0 || src.height <= 0) {
        throw std::runtime_error("Cannot resize empty image");
    }
    double scale = 1.0;
    int max_dim = std::max(src.width, src.height);
    if (max_dim > max_side) {
        scale = static_cast<double>(max_side) / static_cast<double>(max_dim);
    }
    int dst_w = std::max(64, static_cast<int>(std::round(src.width * scale / 16.0)) * 16);
    int dst_h = std::max(64, static_cast<int>(std::round(src.height * scale / 16.0)) * 16);

    if (dst_w == src.width && dst_h == src.height) {
        return src;
    }

    RgbImage dst;
    dst.width = dst_w;
    dst.height = dst_h;
    dst.rgb.resize(static_cast<size_t>(dst_w) * dst_h * 3);

    const double sx = static_cast<double>(src.width) / dst_w;
    const double sy = static_cast<double>(src.height) / dst_h;

    for (int y = 0; y < dst_h; ++y) {
        const double fy = (y + 0.5) * sy - 0.5;
        const int y0 = std::clamp(static_cast<int>(std::floor(fy)), 0, src.height - 1);
        const int y1 = std::clamp(y0 + 1, 0, src.height - 1);
        const double wy = std::clamp(fy - y0, 0.0, 1.0);

        for (int x = 0; x < dst_w; ++x) {
            const double fx = (x + 0.5) * sx - 0.5;
            const int x0 = std::clamp(static_cast<int>(std::floor(fx)), 0, src.width - 1);
            const int x1 = std::clamp(x0 + 1, 0, src.width - 1);
            const double wx = std::clamp(fx - x0, 0.0, 1.0);

            const uint8_t * p00 = &src.rgb[(static_cast<size_t>(y0) * src.width + x0) * 3];
            const uint8_t * p01 = &src.rgb[(static_cast<size_t>(y0) * src.width + x1) * 3];
            const uint8_t * p10 = &src.rgb[(static_cast<size_t>(y1) * src.width + x0) * 3];
            const uint8_t * p11 = &src.rgb[(static_cast<size_t>(y1) * src.width + x1) * 3];

            uint8_t * out = &dst.rgb[(static_cast<size_t>(y) * dst_w + x) * 3];
            for (int c = 0; c < 3; ++c) {
                double top = p00[c] * (1.0 - wx) + p01[c] * wx;
                double bot = p10[c] * (1.0 - wx) + p11[c] * wx;
                double val = top * (1.0 - wy) + bot * wy;
                out[c] = static_cast<uint8_t>(std::clamp(std::lround(val), 0L, 255L));
            }
        }
    }
    return dst;
}

}  // namespace arcflux
