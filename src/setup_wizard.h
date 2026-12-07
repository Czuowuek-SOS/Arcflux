#pragma once

#include "config.h"

#include <filesystem>

namespace arcflux {

// Run the interactive hardware-aware setup wizard (`arcflux --setup`).
// Detects GPU VRAM / iGPU, discovers already downloaded local models,
// downloads missing models from Hugging Face, and persists config_path.
int run_setup_wizard(
    const std::filesystem::path & config_path,
    Config & cfg,
    const std::filesystem::path & models_dir);

}  // namespace arcflux
