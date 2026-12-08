// Minimal RGB PNG writer using system zlib (zero third-party headers).
#pragma once

#include <zlib.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace arcflux {

inline std::vector<uint8_t> encode_png_rgb(int width, int height, const uint8_t * rgb) {
    auto write_be32 = [](std::vector<uint8_t> & buf, uint32_t v) {
        buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
        buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
        buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        buf.push_back(static_cast<uint8_t>(v & 0xFF));
    };

    auto append_chunk = [&](std::vector<uint8_t> & out, const char type[4], const uint8_t * data, size_t len) {
        write_be32(out, static_cast<uint32_t>(len));
        const size_t type_pos = out.size();
        out.insert(out.end(), type, type + 4);
        if (len > 0) out.insert(out.end(), data, data + len);
        uLong crc = crc32(0L, Z_NULL, 0);
        crc = crc32(crc, out.data() + type_pos, static_cast<uInt>(4 + len));
        write_be32(out, static_cast<uint32_t>(crc));
    };

    const size_t row_bytes = static_cast<size_t>(width) * 3;
    std::vector<uint8_t> raw(static_cast<size_t>(height) * (1 + row_bytes));
    for (int y = 0; y < height; ++y) {
        uint8_t * dst = raw.data() + static_cast<size_t>(y) * (1 + row_bytes);
        dst[0] = 0;
        std::copy(rgb + static_cast<size_t>(y) * row_bytes,
                  rgb + static_cast<size_t>(y + 1) * row_bytes,
                  dst + 1);
    }

    uLongf comp_bound = compressBound(static_cast<uLong>(raw.size()));
    std::vector<uint8_t> comp(comp_bound);
    if (compress2(comp.data(), &comp_bound, raw.data(), static_cast<uLong>(raw.size()), 6) != Z_OK) {
        throw std::runtime_error("encode_png_rgb: zlib compress2 failed");
    }
    comp.resize(comp_bound);

    std::vector<uint8_t> png;
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    png.insert(png.end(), sig, sig + 8);

    std::vector<uint8_t> ihdr;
    write_be32(ihdr, static_cast<uint32_t>(width));
    write_be32(ihdr, static_cast<uint32_t>(height));
    ihdr.push_back(8);
    ihdr.push_back(2);
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    append_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    append_chunk(png, "IDAT", comp.data(), comp.size());
    append_chunk(png, "IEND", nullptr, 0);
    return png;
}

inline void write_png_rgb(const std::string & path, int width, int height, const uint8_t * rgb) {
    auto png = encode_png_rgb(width, height, rgb);
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("write_png_rgb: cannot open '" + path + "'");
    if (std::fwrite(png.data(), 1, png.size(), f) != png.size()) {
        std::fclose(f);
        throw std::runtime_error("write_png_rgb: write failed for '" + path + "'");
    }
    std::fclose(f);
}

inline std::vector<uint8_t> encode_png_rgba(int width, int height, const uint8_t * rgba) {
    auto write_be32 = [](std::vector<uint8_t> & buf, uint32_t v) {
        buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
        buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
        buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
        buf.push_back(static_cast<uint8_t>(v & 0xFF));
    };

    auto append_chunk = [&](std::vector<uint8_t> & out, const char type[4], const uint8_t * data, size_t len) {
        write_be32(out, static_cast<uint32_t>(len));
        const size_t type_pos = out.size();
        out.insert(out.end(), type, type + 4);
        if (len > 0) out.insert(out.end(), data, data + len);
        uLong crc = crc32(0L, Z_NULL, 0);
        crc = crc32(crc, out.data() + type_pos, static_cast<uInt>(4 + len));
        write_be32(out, static_cast<uint32_t>(crc));
    };

    const size_t row_bytes = static_cast<size_t>(width) * 4;
    std::vector<uint8_t> raw(static_cast<size_t>(height) * (1 + row_bytes));
    for (int y = 0; y < height; ++y) {
        uint8_t * dst = raw.data() + static_cast<size_t>(y) * (1 + row_bytes);
        dst[0] = 0;
        std::copy(rgba + static_cast<size_t>(y) * row_bytes,
                  rgba + static_cast<size_t>(y + 1) * row_bytes,
                  dst + 1);
    }

    uLongf comp_bound = compressBound(static_cast<uLong>(raw.size()));
    std::vector<uint8_t> comp(comp_bound);
    if (compress2(comp.data(), &comp_bound, raw.data(), static_cast<uLong>(raw.size()), 6) != Z_OK) {
        throw std::runtime_error("encode_png_rgba: zlib compress2 failed");
    }
    comp.resize(comp_bound);

    std::vector<uint8_t> png;
    static const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    png.insert(png.end(), sig, sig + 8);

    std::vector<uint8_t> ihdr;
    write_be32(ihdr, static_cast<uint32_t>(width));
    write_be32(ihdr, static_cast<uint32_t>(height));
    ihdr.push_back(8);  // bit depth
    ihdr.push_back(6);  // color type: RGBA
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    append_chunk(png, "IHDR", ihdr.data(), ihdr.size());
    append_chunk(png, "IDAT", comp.data(), comp.size());
    append_chunk(png, "IEND", nullptr, 0);
    return png;
}

inline void write_png_rgba(const std::string & path, int width, int height, const uint8_t * rgba) {
    auto png = encode_png_rgba(width, height, rgba);
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("write_png_rgba: cannot open '" + path + "'");
    if (std::fwrite(png.data(), 1, png.size(), f) != png.size()) {
        std::fclose(f);
        throw std::runtime_error("write_png_rgba: write failed for '" + path + "'");
    }
    std::fclose(f);
}

}  // namespace arcflux
