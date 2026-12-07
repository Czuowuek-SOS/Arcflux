#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace arcflux {

enum class PreviewProtocol {
    Auto,
    Kitty,
    ITerm2,
    Ansi,
};

// Detect the best inline image protocol for the current terminal environment.
PreviewProtocol detect_preview_protocol();

// Render an inline terminal preview of the generated image.
// Uses png_path for Kitty / iTerm2 protocols and rgb_data (H*W*3 RGB8) for ANSI half-block fallback.
// Returns true if a preview was emitted.
bool display_terminal_preview(
    const std::filesystem::path & png_path,
    const uint8_t * rgb_data,
    int width,
    int height,
    PreviewProtocol proto = PreviewProtocol::Auto);

}  // namespace arcflux
