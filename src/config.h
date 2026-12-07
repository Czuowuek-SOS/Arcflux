#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace arcflux {

struct Config {
    // Model paths
    std::string dit;
    std::string te;
    std::string vae;
    std::string tokenizer;
    std::string python;

    // Generation defaults
    std::string out = "out.png";
    int width = 1024;
    int height = 1024;
    int steps = 16;
    uint64_t seed = 42;
    int ref_max_side = 1024;
    bool te_igpu = false;
    bool preview = false;

    // Server defaults
    std::string host = "127.0.0.1";
    int port = 8188;
};

// Resolve default config path:
//   $ARCFLUX_CONFIG -> $XDG_CONFIG_HOME/arcflux/config.toml -> $HOME/.config/arcflux/config.toml
std::filesystem::path default_config_path();

// Load key=value / TOML config file into cfg (only keys present in file overwrite cfg).
// Returns true if the file existed and was parsed without syntax errors; false if missing or error.
// When the file does not exist, *err (if provided) remains empty.
bool load_config(const std::filesystem::path & path, Config & cfg, std::string * err = nullptr);

// Apply ARCFLUX_* environment variable overrides.
void apply_env_overrides(Config & cfg);

// Persist cfg as clean TOML to path (creates parent directories automatically).
bool save_config(const std::filesystem::path & path, const Config & cfg, std::string * err = nullptr);

// Format effective configuration for --show-config.
std::string format_config(const Config & cfg, const std::filesystem::path & path, bool file_exists);

}  // namespace arcflux
