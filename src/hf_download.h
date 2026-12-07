#pragma once

#include <filesystem>
#include <string>

namespace arcflux {

enum class HfFileKind {
    GGUF,
    Safetensors,
    Tokenizer,
    Any,
};

// Resolve default models directory:
//   $ARCFLUX_MODELS_DIR -> $XDG_CACHE_HOME/arcflux/models -> $HOME/.cache/arcflux/models
std::filesystem::path default_models_dir();

// Resolve a Hugging Face spec ("org/repo:Q6_K", "org/repo:file.gguf", or "org/repo")
// to a local file path inside models_dir, downloading via curl (with resume) if not already cached.
std::string hf_resolve_and_download(
    const std::string & spec,
    HfFileKind kind,
    const std::filesystem::path & models_dir = default_models_dir());

}  // namespace arcflux
