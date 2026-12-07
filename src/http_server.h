#pragma once

#include "engine.h"

#include <string>

namespace arcflux {

struct ServerOptions {
    std::string host = "127.0.0.1";
    int port = 8188;
    bool daemon = false;
    std::string pid_file;
    std::string log_file;
    int default_width = 1024;
    int default_height = 1024;
    int default_steps = 16;
    uint64_t default_seed = 42;
    int default_ref_max_side = 1024;
};

// Fork into a background daemon, redirect stdio to log_file, and write pid_file.
// Throws on failure.
void daemonize_process(const std::string & pid_file, const std::string & log_file);

// Run blocking HTTP/1.1 server until SIGINT/SIGTERM is received.
int run_http_server(ResidentEngine & engine, const ServerOptions & opts);

}  // namespace arcflux
