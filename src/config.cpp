#include "config.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace arcflux {

namespace {

std::string trim(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

std::string strip_comment(const std::string & line) {
    bool in_double = false;
    bool in_single = false;
    bool escaped = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (escaped) {
            escaped = false;
            continue;
        }
        if (in_double && c == '\\') {
            escaped = true;
            continue;
        }
        if (!in_single && c == '"') {
            in_double = !in_double;
        } else if (!in_double && c == '\'') {
            in_single = !in_single;
        } else if (!in_double && !in_single && c == '#') {
            return line.substr(0, i);
        }
    }
    return line;
}

std::string unquote(const std::string & raw) {
    if (raw.size() >= 2 && raw.front() == '"' && raw.back() == '"') {
        std::string out;
        out.reserve(raw.size() - 2);
        for (size_t i = 1; i + 1 < raw.size(); ++i) {
            if (raw[i] == '\\' && i + 2 < raw.size()) {
                char n = raw[++i];
                switch (n) {
                    case 'n': out.push_back('\n'); break;
                    case 't': out.push_back('\t'); break;
                    case '\\': out.push_back('\\'); break;
                    case '"': out.push_back('"'); break;
                    default: out.push_back(n); break;
                }
            } else {
                out.push_back(raw[i]);
            }
        }
        return out;
    }
    if (raw.size() >= 2 && raw.front() == '\'' && raw.back() == '\'') {
        return raw.substr(1, raw.size() - 2);
    }
    return raw;
}

std::string quote_toml(const std::string & s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (c == '\n') out += "\\n";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    out.push_back('"');
    return out;
}

bool parse_bool(const std::string & v, bool & out) {
    std::string l = v;
    std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (l == "true" || l == "1" || l == "yes" || l == "on") {
        out = true;
        return true;
    }
    if (l == "false" || l == "0" || l == "no" || l == "off") {
        out = false;
        return true;
    }
    return false;
}

std::string get_env_str(const char * name) {
    const char * v = std::getenv(name);
    return (v && *v) ? std::string(v) : std::string();
}

}  // namespace

std::filesystem::path default_config_path() {
    if (auto p = get_env_str("ARCFLUX_CONFIG"); !p.empty()) {
        return std::filesystem::path(p);
    }
    if (auto xdg = get_env_str("XDG_CONFIG_HOME"); !xdg.empty()) {
        return std::filesystem::path(xdg) / "arcflux" / "config.toml";
    }
    if (auto home = get_env_str("HOME"); !home.empty()) {
        return std::filesystem::path(home) / ".config" / "arcflux" / "config.toml";
    }
    return std::filesystem::path("arcflux.toml");
}

bool load_config(const std::filesystem::path & path, Config & cfg, std::string * err) {
    if (err) err->clear();
    std::error_code ec;
    if (!std::filesystem::exists(path, ec)) {
        return false;
    }
    std::ifstream in(path);
    if (!in) {
        if (err) *err = "Failed to open config file: " + path.string();
        return false;
    }

    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        std::string clean = trim(strip_comment(line));
        if (clean.empty()) continue;
        if (clean.front() == '[' && clean.back() == ']') {
            // Optional TOML section header (e.g. [models], [defaults])
            continue;
        }
        size_t eq = clean.find('=');
        if (eq == std::string::npos) {
            if (err) *err = path.string() + ":" + std::to_string(lineno) + ": expected key = value";
            return false;
        }
        std::string key = trim(clean.substr(0, eq));
        std::string val = unquote(trim(clean.substr(eq + 1)));

        try {
            if (key == "dit") cfg.dit = val;
            else if (key == "te") cfg.te = val;
            else if (key == "vae") cfg.vae = val;
            else if (key == "tokenizer") cfg.tokenizer = val;
            else if (key == "python") cfg.python = val;
            else if (key == "out") cfg.out = val;
            else if (key == "width") cfg.width = std::stoi(val);
            else if (key == "height") cfg.height = std::stoi(val);
            else if (key == "steps") cfg.steps = std::stoi(val);
            else if (key == "seed") cfg.seed = std::stoull(val);
            else if (key == "ref_max_side") cfg.ref_max_side = std::stoi(val);
            else if (key == "host") cfg.host = val;
            else if (key == "port") cfg.port = std::stoi(val);
            else if (key == "te_igpu") {
                bool b = false;
                if (!parse_bool(val, b)) {
                    if (err) *err = path.string() + ":" + std::to_string(lineno) + ": invalid boolean for te_igpu";
                    return false;
                }
                cfg.te_igpu = b;
            } else if (key == "preview") {
                bool b = false;
                if (!parse_bool(val, b)) {
                    if (err) *err = path.string() + ":" + std::to_string(lineno) + ": invalid boolean for preview";
                    return false;
                }
                cfg.preview = b;
            }
            // Unknown keys are ignored for forward compatibility
        } catch (const std::exception & e) {
            if (err) *err = path.string() + ":" + std::to_string(lineno) + ": invalid value for " + key + " (" + e.what() + ")";
            return false;
        }
    }
    return true;
}

void apply_env_overrides(Config & cfg) {
    if (auto v = get_env_str("ARCFLUX_DIT"); !v.empty()) cfg.dit = v;
    if (auto v = get_env_str("ARCFLUX_TE"); !v.empty()) cfg.te = v;
    if (auto v = get_env_str("ARCFLUX_VAE"); !v.empty()) cfg.vae = v;
    if (auto v = get_env_str("ARCFLUX_TOKENIZER"); !v.empty()) cfg.tokenizer = v;
    if (auto v = get_env_str("ARCFLUX_PYTHON"); !v.empty()) cfg.python = v;
    if (auto v = get_env_str("ARCFLUX_OUT"); !v.empty()) cfg.out = v;
    if (auto v = get_env_str("ARCFLUX_WIDTH"); !v.empty()) cfg.width = std::stoi(v);
    if (auto v = get_env_str("ARCFLUX_HEIGHT"); !v.empty()) cfg.height = std::stoi(v);
    if (auto v = get_env_str("ARCFLUX_STEPS"); !v.empty()) cfg.steps = std::stoi(v);
    if (auto v = get_env_str("ARCFLUX_SEED"); !v.empty()) cfg.seed = std::stoull(v);
    if (auto v = get_env_str("ARCFLUX_REF_MAX_SIDE"); !v.empty()) cfg.ref_max_side = std::stoi(v);
    if (auto v = get_env_str("ARCFLUX_HOST"); !v.empty()) cfg.host = v;
    if (auto v = get_env_str("ARCFLUX_PORT"); !v.empty()) cfg.port = std::stoi(v);
    if (auto v = get_env_str("ARCFLUX_TE_IGPU"); !v.empty()) {
        bool b = false;
        if (parse_bool(v, b)) cfg.te_igpu = b;
    }
    if (auto v = get_env_str("ARCFLUX_PREVIEW"); !v.empty()) {
        bool b = false;
        if (parse_bool(v, b)) cfg.preview = b;
    }
}

bool save_config(const std::filesystem::path & path, const Config & cfg, std::string * err) {
    if (err) err->clear();
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) {
            if (err) *err = "Failed to create config directory: " + ec.message();
            return false;
        }
    }
    std::ofstream out(path, std::ios::trunc);
    if (!out) {
        if (err) *err = "Failed to write config file: " + path.string();
        return false;
    }
    out << "# ArcFlux persistent configuration\n"
        << "# Precedence: built-in defaults < config.toml < ARCFLUX_* env vars < CLI flags\n\n"
        << "[models]\n"
        << "dit = " << quote_toml(cfg.dit) << "\n"
        << "te = " << quote_toml(cfg.te) << "\n"
        << "vae = " << quote_toml(cfg.vae) << "\n"
        << "tokenizer = " << quote_toml(cfg.tokenizer) << "\n"
        << "python = " << quote_toml(cfg.python) << "\n\n"
        << "[defaults]\n"
        << "out = " << quote_toml(cfg.out) << "\n"
        << "width = " << cfg.width << "\n"
        << "height = " << cfg.height << "\n"
        << "steps = " << cfg.steps << "\n"
        << "seed = " << cfg.seed << "\n"
        << "ref_max_side = " << cfg.ref_max_side << "\n"
        << "te_igpu = " << (cfg.te_igpu ? "true" : "false") << "\n"
        << "preview = " << (cfg.preview ? "true" : "false") << "\n\n"
        << "[server]\n"
        << "host = " << quote_toml(cfg.host) << "\n"
        << "port = " << cfg.port << "\n";
    return out.good();
}

std::string format_config(const Config & cfg, const std::filesystem::path & path, bool file_exists) {
    std::ostringstream os;
    os << "Config file: " << path.string() << (file_exists ? " (loaded)" : " (not created yet)") << "\n\n"
       << "[models]\n"
       << "  dit       = " << (cfg.dit.empty() ? "<unset>" : cfg.dit) << "\n"
       << "  te        = " << (cfg.te.empty() ? "<unset>" : cfg.te) << "\n"
       << "  vae       = " << (cfg.vae.empty() ? "<unset>" : cfg.vae) << "\n"
       << "  tokenizer = " << (cfg.tokenizer.empty() ? "<unset>" : cfg.tokenizer) << "\n"
       << "  python    = " << (cfg.python.empty() ? "<auto>" : cfg.python) << "\n\n"
       << "[defaults]\n"
       << "  out       = " << cfg.out << "\n"
       << "  width     = " << cfg.width << "\n"
       << "  height    = " << cfg.height << "\n"
       << "  steps     = " << cfg.steps << "\n"
       << "  seed         = " << cfg.seed << "\n"
       << "  ref_max_side = " << cfg.ref_max_side << "\n"
       << "  te_igpu      = " << (cfg.te_igpu ? "true" : "false") << "\n"
       << "  preview      = " << (cfg.preview ? "true" : "false") << "\n\n"
       << "[server]\n"
       << "  host         = " << cfg.host << "\n"
       << "  port         = " << cfg.port << "\n";
    return os.str();
}

}  // namespace arcflux
