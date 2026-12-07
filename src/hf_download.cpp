#include "hf_download.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace arcflux {

namespace {

std::string get_env_str(const char * name) {
    const char * v = std::getenv(name);
    return (v && *v) ? std::string(v) : std::string();
}

std::string to_lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return s;
}

std::string trim(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string shell_quote(const std::string & s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

std::string resolve_hf_token() {
    if (auto t = get_env_str("HF_TOKEN"); !t.empty()) return trim(t);
    if (auto t = get_env_str("HUGGING_FACE_HUB_TOKEN"); !t.empty()) return trim(t);
    if (auto home = get_env_str("HOME"); !home.empty()) {
        std::ifstream in(std::filesystem::path(home) / ".cache" / "huggingface" / "token");
        if (in) {
            std::string tok;
            std::getline(in, tok);
            tok = trim(tok);
            if (!tok.empty()) return tok;
        }
    }
    return {};
}

// Write a mode-0600 temporary curl config file for Authorization header so HF_TOKEN never appears in argv/ps.
struct CurlAuthFile {
    std::string path;
    explicit CurlAuthFile(const std::string & token) {
        if (token.empty()) return;
        std::string tmpl = "/tmp/arcflux-hf-auth-XXXXXX";
        std::vector<char> buf(tmpl.begin(), tmpl.end());
        buf.push_back('\0');
        int fd = ::mkstemp(buf.data());
        if (fd < 0) return;
        ::fchmod(fd, 0600);
        std::string line = "header = \"Authorization: Bearer " + token + "\"\n";
        (void)::write(fd, line.data(), line.size());
        ::close(fd);
        path.assign(buf.data());
    }
    ~CurlAuthFile() {
        if (!path.empty()) ::unlink(path.c_str());
    }
    std::string flag() const {
        return path.empty() ? "" : (" -K " + shell_quote(path));
    }
};

std::string curl_fetch_text(const std::string & url, const CurlAuthFile & auth) {
    std::string cmd = "curl -fsSL" + auth.flag() + " " + shell_quote(url);
    FILE * pipe = ::popen(cmd.c_str(), "r");
    if (!pipe) throw std::runtime_error("Failed to run curl for " + url);
    std::string out;
    char buf[4096];
    while (size_t n = std::fread(buf, 1, sizeof(buf), pipe)) out.append(buf, n);
    int rc = ::pclose(pipe);
    if (rc != 0) {
        throw std::runtime_error("Hugging Face API request failed for " + url +
                                 " (check repo name or set HF_TOKEN for gated repos)");
    }
    return out;
}

std::vector<std::string> extract_tree_paths(const std::string & json) {
    std::vector<std::string> paths;
    const std::string key = "\"path\":\"";
    size_t pos = 0;
    while ((pos = json.find(key, pos)) != std::string::npos) {
        pos += key.size();
        size_t end = json.find('"', pos);
        if (end == std::string::npos) break;
        paths.push_back(json.substr(pos, end - pos));
        pos = end + 1;
    }
    return paths;
}

bool ends_with_ci(const std::string & s, const std::string & suffix) {
    if (s.size() < suffix.size()) return false;
    return to_lower(s.substr(s.size() - suffix.size())) == to_lower(suffix);
}

std::string pick_file_from_tree(
    const std::vector<std::string> & paths,
    const std::string & selector,
    HfFileKind kind) {
    std::vector<std::string> cands;
    for (const auto & p : paths) {
        std::string pl = to_lower(p);
        if (kind == HfFileKind::GGUF) {
            if (!ends_with_ci(p, ".gguf")) continue;
            if (pl.find("mmproj") != std::string::npos) continue;
        } else if (kind == HfFileKind::Safetensors) {
            if (!ends_with_ci(p, ".safetensors")) continue;
        } else if (kind == HfFileKind::Tokenizer) {
            if (!ends_with_ci(p, "tokenizer.json")) continue;
        }
        cands.push_back(p);
    }

    if (cands.empty()) {
        throw std::runtime_error("No matching files found in Hugging Face repository");
    }

    if (selector.empty()) {
        if (kind == HfFileKind::GGUF) {
            // Prefer Q8_0 -> Q6_K -> Q4_K_M -> first available
            for (const char * pref : {"q8_0", "q6_k", "q4_k_m", "q4_k"}) {
                for (const auto & c : cands) {
                    if (to_lower(c).find(pref) != std::string::npos) return c;
                }
            }
        } else if (kind == HfFileKind::Tokenizer) {
            for (const auto & c : cands) {
                if (c == "tokenizer.json") return c;
            }
        }
        return cands.front();
    }

    const std::string sel_l = to_lower(selector);
    // 1. Exact path or basename match
    for (const auto & c : cands) {
        if (to_lower(c) == sel_l || to_lower(std::filesystem::path(c).filename().string()) == sel_l) {
            return c;
        }
    }
    // 2. Quantization suffix match (e.g. -Q6_K.gguf or _Q6_K.gguf or .Q6_K.gguf)
    if (kind == HfFileKind::GGUF) {
        for (const auto & c : cands) {
            std::string cl = to_lower(c);
            if (cl.find("-" + sel_l + ".gguf") != std::string::npos ||
                cl.find("_" + sel_l + ".gguf") != std::string::npos ||
                cl.find("." + sel_l + ".gguf") != std::string::npos) {
                return c;
            }
        }
    }
    // 3. Substring match
    for (const auto & c : cands) {
        if (to_lower(c).find(sel_l) != std::string::npos) {
            return c;
        }
    }

    std::string msg = "No file matching '" + selector + "' found. Available candidates:";
    for (size_t i = 0; i < std::min<size_t>(cands.size(), 8); ++i) {
        msg += "\n  - " + cands[i];
    }
    throw std::runtime_error(msg);
}

bool looks_like_concrete_filename(const std::string & sel, HfFileKind kind) {
    if (sel.empty()) return false;
    if (kind == HfFileKind::GGUF) return ends_with_ci(sel, ".gguf");
    if (kind == HfFileKind::Safetensors) return ends_with_ci(sel, ".safetensors");
    if (kind == HfFileKind::Tokenizer) return ends_with_ci(sel, ".json");
    return sel.find('.') != std::string::npos;
}

}  // namespace

std::filesystem::path default_models_dir() {
    if (auto p = get_env_str("ARCFLUX_MODELS_DIR"); !p.empty()) {
        return std::filesystem::path(p);
    }
    if (auto xdg = get_env_str("XDG_CACHE_HOME"); !xdg.empty()) {
        return std::filesystem::path(xdg) / "arcflux" / "models";
    }
    if (auto home = get_env_str("HOME"); !home.empty()) {
        return std::filesystem::path(home) / ".cache" / "arcflux" / "models";
    }
    return std::filesystem::path(".arcflux_models");
}

std::string hf_resolve_and_download(
    const std::string & spec,
    HfFileKind kind,
    const std::filesystem::path & models_dir) {
    std::string repo = spec;
    std::string selector;
    if (auto colon = spec.find(':'); colon != std::string::npos) {
        repo = spec.substr(0, colon);
        selector = spec.substr(colon + 1);
    }
    if (repo.find('/') == std::string::npos) {
        throw std::runtime_error("Invalid Hugging Face spec '" + spec + "' (expected org/repo or org/repo:quant_or_file)");
    }

    CurlAuthFile auth(resolve_hf_token());

    std::string remote_path;
    if (looks_like_concrete_filename(selector, kind)) {
        remote_path = selector;
    } else {
        std::string api_url = "https://huggingface.co/api/models/" + repo + "/tree/main?recursive=true";
        std::printf("[HF] Querying %s ...\n", repo.c_str());
        std::fflush(stdout);
        std::string tree_json = curl_fetch_text(api_url, auth);
        auto paths = extract_tree_paths(tree_json);
        remote_path = pick_file_from_tree(paths, selector, kind);
    }

    // Build local cache path: <models_dir>/<org>--<repo>/<remote_path>
    std::string safe_repo = repo;
    std::replace(safe_repo.begin(), safe_repo.end(), '/', '_');
    std::filesystem::path dst = models_dir / safe_repo / remote_path;
    std::error_code ec;
    if (std::filesystem::exists(dst, ec) && std::filesystem::file_size(dst, ec) > 0) {
        std::printf("[HF] Cached: %s\n", dst.c_str());
        return dst.string();
    }

    std::filesystem::create_directories(dst.parent_path(), ec);
    if (ec) {
        throw std::runtime_error("Failed to create models directory " + dst.parent_path().string() + ": " + ec.message());
    }

    std::filesystem::path part = dst;
    part += ".part";

    std::string url = "https://huggingface.co/" + repo + "/resolve/main/" + remote_path;
    std::printf("[HF] Downloading %s/%s -> %s\n", repo.c_str(), remote_path.c_str(), dst.c_str());
    std::fflush(stdout);

    std::string cmd = "curl -fL -C - --progress-bar" + auth.flag() +
                      " -o " + shell_quote(part.string()) +
                      " " + shell_quote(url);
    int rc = std::system(cmd.c_str());
    if (rc != 0) {
        throw std::runtime_error("Failed to download " + url +
                                 " (set HF_TOKEN if this is a gated repository)");
    }

    std::filesystem::rename(part, dst, ec);
    if (ec) {
        throw std::runtime_error("Failed to finalize downloaded file " + dst.string() + ": " + ec.message());
    }
    return dst.string();
}

}  // namespace arcflux
