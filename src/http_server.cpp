#include "http_server.h"

#include <arpa/inet.h>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <netinet/in.h>
#include <sstream>
#include <stdexcept>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <vector>

namespace arcflux {

namespace {

std::atomic<bool> g_stop_requested{false};

void handle_signal(int) {
    g_stop_requested.store(true);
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

std::vector<uint8_t> base64_decode(const std::string & in) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
    };
    std::vector<uint8_t> out;
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int bits = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int d = kDec[c];
        if (d < 0) continue;
        val = (val << 6) + static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<uint8_t>((val >> bits) & 0xFF));
            bits -= 8;
        }
    }
    return out;
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '"') out += "\\\"";
        else if (c == '\\') out += "\\\\";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

// Lightweight JSON helpers for flat request objects + string arrays.
size_t find_json_key(const std::string & body, const std::string & key) {
    std::string needle = "\"" + key + "\"";
    size_t pos = 0;
    while ((pos = body.find(needle, pos)) != std::string::npos) {
        size_t p = pos + needle.size();
        while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
        if (p < body.size() && body[p] == ':') {
            ++p;
            while (p < body.size() && std::isspace(static_cast<unsigned char>(body[p]))) ++p;
            return p;
        }
        pos += needle.size();
    }
    return std::string::npos;
}

bool parse_json_string_at(const std::string & body, size_t pos, std::string & out, size_t * next_pos = nullptr) {
    if (pos >= body.size() || body[pos] != '"') return false;
    ++pos;
    out.clear();
    while (pos < body.size()) {
        char c = body[pos++];
        if (c == '\\' && pos < body.size()) {
            char n = body[pos++];
            switch (n) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                default: out.push_back(n); break;
            }
        } else if (c == '"') {
            if (next_pos) *next_pos = pos;
            return true;
        } else {
            out.push_back(c);
        }
    }
    return false;
}

bool get_json_string(const std::string & body, const std::string & key, std::string & out) {
    size_t p = find_json_key(body, key);
    if (p == std::string::npos) return false;
    return parse_json_string_at(body, p, out);
}

bool get_json_u64(const std::string & body, const std::string & key, uint64_t & out) {
    size_t p = find_json_key(body, key);
    if (p == std::string::npos || p >= body.size()) return false;
    if (!std::isdigit(static_cast<unsigned char>(body[p]))) return false;
    size_t end = p;
    while (end < body.size() && std::isdigit(static_cast<unsigned char>(body[end]))) ++end;
    out = std::stoull(body.substr(p, end - p));
    return true;
}

bool get_json_string_array(const std::string & body, const std::string & key, std::vector<std::string> & out) {
    size_t p = find_json_key(body, key);
    if (p == std::string::npos || p >= body.size() || body[p] != '[') return false;
    ++p;
    out.clear();
    while (p < body.size()) {
        while (p < body.size() && (std::isspace(static_cast<unsigned char>(body[p])) || body[p] == ',')) ++p;
        if (p >= body.size() || body[p] == ']') return true;
        std::string item;
        size_t next = p;
        if (!parse_json_string_at(body, p, item, &next)) return false;
        out.push_back(std::move(item));
        p = next;
    }
    return false;
}

bool send_all(int fd, const void * data, size_t len) {
    const auto * p = static_cast<const uint8_t *>(data);
    while (len > 0) {
        ssize_t n = ::send(fd, p, len, MSG_NOSIGNAL);
        if (n <= 0) return false;
        p += n;
        len -= static_cast<size_t>(n);
    }
    return true;
}

void send_http_response(
    int fd,
    int status_code,
    const char * status_text,
    const char * content_type,
    const void * body,
    size_t body_len,
    const std::string & extra_headers = "") {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body_len << "\r\n"
        << "Connection: close\r\n"
        << extra_headers
        << "\r\n";
    std::string h = hdr.str();
    send_all(fd, h.data(), h.size());
    if (body_len > 0) send_all(fd, body, body_len);
}

void send_json_error(int fd, int status_code, const char * status_text, const std::string & msg) {
    std::string j = "{\"error\":{\"message\":\"" + json_escape(msg) + "\"}}";
    send_http_response(fd, status_code, status_text, "application/json", j.data(), j.size());
}

bool read_http_request(int fd, std::string & method, std::string & path, std::string & body) {
    std::string raw;
    raw.reserve(4096);
    char buf[4096];
    size_t header_end = std::string::npos;
    size_t content_len = 0;

    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (header_end == std::string::npos) {
            header_end = raw.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                std::string hdrs = raw.substr(0, header_end);
                std::string lower = hdrs;
                for (char & c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                size_t cl = lower.find("content-length:");
                if (cl != std::string::npos) {
                    size_t v = cl + 15;
                    while (v < lower.size() && (lower[v] == ' ' || lower[v] == '\t')) ++v;
                    content_len = std::stoull(lower.substr(v));
                }
                if (content_len > 64ULL * 1024 * 1024) return false;  // 64 MiB cap
            }
        }
        if (header_end != std::string::npos && raw.size() >= header_end + 4 + content_len) {
            break;
        }
    }

    if (header_end == std::string::npos) return false;
    size_t line_end = raw.find("\r\n");
    std::istringstream req_line(raw.substr(0, line_end));
    req_line >> method >> path;
    // Strip query string
    if (auto q = path.find('?'); q != std::string::npos) path.resize(q);
    body = raw.substr(header_end + 4, content_len);
    return !method.empty() && !path.empty();
}

void parse_generate_json(
    const std::string & body,
    const ServerOptions & opts,
    GenerateRequest & req,
    std::string & response_format,
    std::string & out_path) {
    req.width = opts.default_width;
    req.height = opts.default_height;
    req.steps = opts.default_steps;
    req.seed = opts.default_seed;
    req.ref_max_side = opts.default_ref_max_side;
    response_format = "b64_json";
    out_path.clear();

    if (!get_json_string(body, "prompt", req.prompt) || req.prompt.empty()) {
        throw std::runtime_error("Missing required JSON field: prompt");
    }

    std::string size_str;
    if (get_json_string(body, "size", size_str)) {
        auto x = size_str.find('x');
        if (x == std::string::npos) x = size_str.find('X');
        if (x != std::string::npos) {
            req.width = std::stoi(size_str.substr(0, x));
            req.height = std::stoi(size_str.substr(x + 1));
        }
    }
    uint64_t v = 0;
    if (get_json_u64(body, "width", v)) req.width = static_cast<int>(v);
    if (get_json_u64(body, "height", v)) req.height = static_cast<int>(v);
    if (get_json_u64(body, "steps", v)) req.steps = static_cast<int>(v);
    if (get_json_u64(body, "seed", v)) req.seed = v;
    if (get_json_u64(body, "ref_max_side", v)) req.ref_max_side = static_cast<int>(v);
    (void)get_json_string(body, "response_format", response_format);
    (void)get_json_string(body, "out", out_path);

    std::vector<std::string> refs;
    if (get_json_string_array(body, "ref_images", refs)) {
        for (const auto & item : refs) {
            if (item.rfind("data:", 0) == 0) {
                auto comma = item.find(',');
                if (comma == std::string::npos) throw std::runtime_error("Invalid data URI in ref_images");
                req.ref_bytes.push_back(base64_decode(item.substr(comma + 1)));
            } else if (std::filesystem::exists(item)) {
                req.ref_paths.push_back(item);
            } else {
                // Assume raw base64-encoded image bytes
                auto bytes = base64_decode(item);
                if (bytes.size() < 16) throw std::runtime_error("Reference image not found and not valid base64: " + item);
                req.ref_bytes.push_back(std::move(bytes));
            }
        }
    }
}

}  // namespace

void daemonize_process(const std::string & pid_file, const std::string & log_file) {
    pid_t pid = ::fork();
    if (pid < 0) throw std::runtime_error("fork() failed while daemonizing");
    if (pid > 0) {
        std::printf("ArcFlux daemon started (PID %d)\n", static_cast<int>(pid));
        std::_Exit(0);
    }
    if (::setsid() < 0) throw std::runtime_error("setsid() failed");

    // Redirect stdin to /dev/null and stdout/stderr to log_file
    int devnull = ::open("/dev/null", O_RDONLY);
    if (devnull >= 0) {
        ::dup2(devnull, STDIN_FILENO);
        ::close(devnull);
    }
    std::string log_path = log_file.empty() ? "/tmp/arcflux-daemon.log" : log_file;
    std::error_code ec;
    if (auto parent = std::filesystem::path(log_path).parent_path(); !parent.empty()) {
        std::filesystem::create_directories(parent, ec);
    }
    int logfd = ::open(log_path.c_str(), O_WRONLY | O_CREAT | O_APPEND, 0644);
    if (logfd >= 0) {
        ::dup2(logfd, STDOUT_FILENO);
        ::dup2(logfd, STDERR_FILENO);
        ::close(logfd);
    }

    if (!pid_file.empty()) {
        if (auto parent = std::filesystem::path(pid_file).parent_path(); !parent.empty()) {
            std::filesystem::create_directories(parent, ec);
        }
        std::ofstream pf(pid_file, std::ios::trunc);
        if (pf) pf << ::getpid() << "\n";
    }
}

int run_http_server(ResidentEngine & engine, const ServerOptions & opts) {
    g_stop_requested.store(false);
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGPIPE, SIG_IGN);

    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) throw std::runtime_error("Failed to create TCP socket");

    int yes = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    sockaddr_in addr {};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(opts.port));
    if (::inet_pton(AF_INET, opts.host.c_str(), &addr.sin_addr) != 1) {
        ::close(srv);
        throw std::runtime_error("Invalid bind host: " + opts.host);
    }
    if (::bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
        ::close(srv);
        throw std::runtime_error("Failed to bind " + opts.host + ":" + std::to_string(opts.port));
    }
    if (::listen(srv, 16) < 0) {
        ::close(srv);
        throw std::runtime_error("Failed to listen on socket");
    }

    std::printf("[Server] Listening on http://%s:%d\n", opts.host.c_str(), opts.port);
    std::printf("[Server] Endpoints: GET /health, POST /v1/images/generations, POST /v1/generate, DELETE /v1/cache/refs\n");
    std::fflush(stdout);

    while (!g_stop_requested.load()) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv, &rfds);
        timeval tv {0, 500000};  // 500 ms poll for graceful shutdown
        int sel = ::select(srv + 1, &rfds, nullptr, nullptr, &tv);
        if (sel <= 0) continue;

        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;

        std::string method, path, body;
        if (!read_http_request(cli, method, path, body)) {
            send_json_error(cli, 400, "Bad Request", "Malformed HTTP request");
            ::close(cli);
            continue;
        }

        try {
            if (method == "GET" && path == "/health") {
                auto st = engine.status();
                std::ostringstream os;
                os << "{\"status\":\"ok\","
                   << "\"dit_device\":\"" << json_escape(st.dit_device) << "\","
                   << "\"te_device\":\"" << json_escape(st.te_device) << "\","
                   << "\"vram_weights_gib\":" << st.vram_weights_gib << ","
                   << "\"dit_free_gib\":" << st.dit_free_gib << ","
                   << "\"dit_total_gib\":" << st.dit_total_gib << ","
                   << "\"ref_latent_cache_entries\":" << st.ref_latent_cache_entries << ","
                   << "\"cond_block_cache_entries\":" << st.cond_block_cache_entries << ","
                   << "\"uptime_sec\":" << st.uptime_sec << ","
                   << "\"total_requests\":" << st.total_requests << "}";
                std::string j = os.str();
                send_http_response(cli, 200, "OK", "application/json", j.data(), j.size());
            } else if (method == "DELETE" && path == "/v1/cache/refs") {
                engine.clear_caches();
                std::string j = "{\"status\":\"cleared\"}";
                send_http_response(cli, 200, "OK", "application/json", j.data(), j.size());
            } else if (method == "POST" && (path == "/v1/images/generations" || path == "/v1/generate")) {
                GenerateRequest req;
                std::string resp_fmt, out_path;
                parse_generate_json(body, opts, req, resp_fmt, out_path);
                auto res = engine.generate(req);

                std::printf("[Server] %s %dx%d (%d steps, %zu refs) -> total %.0f ms (te=%.0f, ref=%.0f[hit=%d], dit=%.0f[cond_hit=%d], vae=%.0f)\n",
                            path.c_str(), res.width, res.height, req.steps,
                            req.ref_paths.size() + req.ref_bytes.size(),
                            res.total_ms, res.te_ms, res.ref_ms, res.ref_latent_hits,
                            res.dit_ms, res.cond_block_cache_hit ? 1 : 0, res.vae_ms);
                std::fflush(stdout);

                std::ostringstream hdrs;
                hdrs << "X-ArcFlux-TE-Ms: " << res.te_ms << "\r\n"
                     << "X-ArcFlux-Ref-Ms: " << res.ref_ms << "\r\n"
                     << "X-ArcFlux-DiT-Ms: " << res.dit_ms << "\r\n"
                     << "X-ArcFlux-VAE-Ms: " << res.vae_ms << "\r\n"
                     << "X-ArcFlux-Total-Ms: " << res.total_ms << "\r\n"
                     << "X-ArcFlux-Ref-Hits: " << res.ref_latent_hits << "\r\n"
                     << "X-ArcFlux-Cond-Cache-Hit: " << (res.cond_block_cache_hit ? 1 : 0) << "\r\n";

                if (path == "/v1/generate") {
                    send_http_response(cli, 200, "OK", "image/png", res.png.data(), res.png.size(), hdrs.str());
                } else {
                    std::ostringstream os;
                    os << "{\"created\":" << std::time(nullptr) << ",\"data\":[{";
                    if (resp_fmt == "path" && !out_path.empty()) {
                        std::ofstream f(out_path, std::ios::binary | std::ios::trunc);
                        if (!f) throw std::runtime_error("Cannot write output PNG: " + out_path);
                        f.write(reinterpret_cast<const char *>(res.png.data()), static_cast<std::streamsize>(res.png.size()));
                        os << "\"path\":\"" << json_escape(out_path) << "\"";
                    } else {
                        os << "\"b64_json\":\"" << base64_encode(res.png.data(), res.png.size()) << "\"";
                    }
                    os << "}],\"timings_ms\":{\"te\":" << res.te_ms
                       << ",\"ref\":" << res.ref_ms
                       << ",\"dit\":" << res.dit_ms
                       << ",\"vae\":" << res.vae_ms
                       << ",\"total\":" << res.total_ms << "},"
                       << "\"cache\":{\"ref_latent_hits\":" << res.ref_latent_hits
                       << ",\"cond_block_cache_hit\":" << (res.cond_block_cache_hit ? "true" : "false") << "}}";
                    std::string j = os.str();
                    send_http_response(cli, 200, "OK", "application/json", j.data(), j.size(), hdrs.str());
                }
            } else {
                send_json_error(cli, 404, "Not Found", "Unknown endpoint: " + method + " " + path);
            }
        } catch (const std::exception & e) {
            send_json_error(cli, 400, "Bad Request", e.what());
        }
        ::close(cli);
    }

    ::close(srv);
    if (!opts.pid_file.empty()) {
        std::error_code ec;
        std::filesystem::remove(opts.pid_file, ec);
    }
    std::printf("[Server] Shut down cleanly.\n");
    return 0;
}

}  // namespace arcflux
