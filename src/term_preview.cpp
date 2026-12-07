#include "term_preview.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <sys/ioctl.h>
#include <unistd.h>

namespace arcflux {

namespace {

std::string get_env_str(const char * name) {
    const char * v = std::getenv(name);
    return (v && *v) ? std::string(v) : std::string();
}

std::string base64_encode(const uint8_t * data, size_t len) {
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t b0 = data[i];
        uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0;
        uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0;
        uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
        out.push_back(kTable[(triple >> 18) & 0x3F]);
        out.push_back(kTable[(triple >> 12) & 0x3F]);
        out.push_back((i + 1 < len) ? kTable[(triple >> 6) & 0x3F] : '=');
        out.push_back((i + 2 < len) ? kTable[triple & 0x3F] : '=');
    }
    return out;
}

bool read_file_bytes(const std::filesystem::path & path, std::vector<uint8_t> & out) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) return false;
    auto sz = in.tellg();
    if (sz <= 0) return false;
    out.resize(static_cast<size_t>(sz));
    in.seekg(0, std::ios::beg);
    return static_cast<bool>(in.read(reinterpret_cast<char *>(out.data()), sz));
}

void get_term_size(int & cols, int & rows) {
    cols = 80;
    rows = 24;
    struct winsize ws {};
    if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0) {
        if (ws.ws_col > 0) cols = ws.ws_col;
        if (ws.ws_row > 0) rows = ws.ws_row;
    }
}

bool emit_kitty_png(const std::vector<uint8_t> & png_bytes, int max_rows) {
    std::string b64 = base64_encode(png_bytes.data(), png_bytes.size());
    constexpr size_t kChunk = 4096;
    const bool in_tmux = !get_env_str("TMUX").empty();

    std::fwrite("\n", 1, 1, stdout);
    for (size_t off = 0; off < b64.size(); off += kChunk) {
        const size_t n = std::min(kChunk, b64.size() - off);
        const int more = (off + n < b64.size()) ? 1 : 0;
        if (in_tmux) std::fputs("\033Ptmux;\033", stdout);
        if (off == 0) {
            // f=100: PNG format, a=T: transmit & display, r=N: fit height preserving aspect ratio
            std::fprintf(stdout, "\033_Gf=100,a=T,r=%d,m=%d;", max_rows, more);
        } else {
            std::fprintf(stdout, "\033_Gm=%d;", more);
        }
        std::fwrite(b64.data() + off, 1, n, stdout);
        if (in_tmux) {
            std::fputs("\033\033\\\033\\", stdout);
        } else {
            std::fputs("\033\\", stdout);
        }
    }
    std::fwrite("\n", 1, 1, stdout);
    std::fflush(stdout);
    return true;
}

bool emit_iterm2_png(const std::vector<uint8_t> & png_bytes, int max_rows) {
    std::string b64 = base64_encode(png_bytes.data(), png_bytes.size());
    std::fprintf(stdout, "\n\033]1337;File=inline=1;size=%zu;height=%d;preserveAspectRatio=1:",
                 png_bytes.size(), max_rows);
    std::fwrite(b64.data(), 1, b64.size(), stdout);
    std::fputs("\a\n", stdout);
    std::fflush(stdout);
    return true;
}

void sample_box_rgb(
    const uint8_t * rgb, int w, int h,
    double x0, double y0, double x1, double y1,
    int & r, int & g, int & b) {
    int ix0 = std::clamp(static_cast<int>(std::floor(x0)), 0, w - 1);
    int iy0 = std::clamp(static_cast<int>(std::floor(y0)), 0, h - 1);
    int ix1 = std::clamp(static_cast<int>(std::ceil(x1)), ix0 + 1, w);
    int iy1 = std::clamp(static_cast<int>(std::ceil(y1)), iy0 + 1, h);
    uint64_t sr = 0, sg = 0, sb = 0, cnt = 0;
    for (int y = iy0; y < iy1; ++y) {
        const uint8_t * row = rgb + static_cast<size_t>(y) * w * 3;
        for (int x = ix0; x < ix1; ++x) {
            sr += row[x * 3 + 0];
            sg += row[x * 3 + 1];
            sb += row[x * 3 + 2];
            ++cnt;
        }
    }
    if (cnt == 0) cnt = 1;
    r = static_cast<int>(sr / cnt);
    g = static_cast<int>(sg / cnt);
    b = static_cast<int>(sb / cnt);
}

bool emit_ansi_halfblock(const uint8_t * rgb, int width, int height, int term_cols, int max_rows) {
    if (!rgb || width <= 0 || height <= 0) return false;
    // Each character cell is ~1:2 aspect ratio, and holds 2 vertical pixels via upper half-block '▀'
    int out_w = std::min(term_cols, 72);
    int out_h_px = static_cast<int>(std::round(static_cast<double>(out_w) * height / width));
    if (out_h_px > max_rows * 2) {
        out_h_px = max_rows * 2;
        out_w = std::max(8, static_cast<int>(std::round(static_cast<double>(out_h_px) * width / height)));
    }
    if (out_h_px % 2 != 0) ++out_h_px;

    std::string buf;
    buf.reserve(static_cast<size_t>(out_w) * (out_h_px / 2) * 32);
    buf.push_back('\n');
    const double sx = static_cast<double>(width) / out_w;
    const double sy = static_cast<double>(height) / out_h_px;

    for (int y = 0; y < out_h_px; y += 2) {
        for (int x = 0; x < out_w; ++x) {
            int tr, tg, tb, br, bg, bb;
            sample_box_rgb(rgb, width, height, x * sx, y * sy, (x + 1) * sx, (y + 1) * sy, tr, tg, tb);
            sample_box_rgb(rgb, width, height, x * sx, (y + 1) * sy, (x + 1) * sx, (y + 2) * sy, br, bg, bb);
            char cell[64];
            int n = std::snprintf(cell, sizeof(cell),
                                  "\033[38;2;%d;%d;%dm\033[48;2;%d;%d;%dm\xE2\x96\x80",
                                  tr, tg, tb, br, bg, bb);
            buf.append(cell, static_cast<size_t>(n));
        }
        buf.append("\033[0m\n");
    }
    std::fwrite(buf.data(), 1, buf.size(), stdout);
    std::fflush(stdout);
    return true;
}

}  // namespace

PreviewProtocol detect_preview_protocol() {
    auto forced = get_env_str("ARCFLUX_PREVIEW_PROTOCOL");
    if (forced == "kitty") return PreviewProtocol::Kitty;
    if (forced == "iterm2") return PreviewProtocol::ITerm2;
    if (forced == "ansi") return PreviewProtocol::Ansi;

    const auto term = get_env_str("TERM");
    const auto term_prog = get_env_str("TERM_PROGRAM");

    // Kitty Graphics Protocol: Kitty, Ghostty, WezTerm, Konsole
    if (!get_env_str("KITTY_WINDOW_ID").empty() ||
        !get_env_str("GHOSTTY_RESOURCES_DIR").empty() ||
        !get_env_str("KONSOLE_VERSION").empty() ||
        term.find("kitty") != std::string::npos ||
        term.find("ghostty") != std::string::npos ||
        term_prog == "ghostty" ||
        term_prog == "WezTerm") {
        return PreviewProtocol::Kitty;
    }

    // iTerm2 Inline Images Protocol
    if (term_prog == "iTerm.app" || term_prog == "Tabby" || term_prog == "Hyper" || term_prog == "vscode") {
        return PreviewProtocol::ITerm2;
    }

    return PreviewProtocol::Ansi;
}

bool display_terminal_preview(
    const std::filesystem::path & png_path,
    const uint8_t * rgb_data,
    int width,
    int height,
    PreviewProtocol proto) {
    if (!::isatty(STDOUT_FILENO)) {
        return false;
    }
    if (proto == PreviewProtocol::Auto) {
        proto = detect_preview_protocol();
    }

    int cols = 80, rows = 24;
    get_term_size(cols, rows);
    const int max_rows = std::clamp(rows - 6, 12, 32);

    if (proto == PreviewProtocol::Kitty || proto == PreviewProtocol::ITerm2) {
        std::vector<uint8_t> png_bytes;
        if (read_file_bytes(png_path, png_bytes)) {
            if (proto == PreviewProtocol::Kitty) return emit_kitty_png(png_bytes, max_rows);
            return emit_iterm2_png(png_bytes, max_rows);
        }
    }
    return emit_ansi_halfblock(rgb_data, width, height, cols, max_rows);
}

}  // namespace arcflux
