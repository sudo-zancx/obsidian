#pragma once

#include "obsidian/engine.hpp"

#include <atomic>
#include <cstddef>
#include <string>

namespace obsidian {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8089;
    std::string served_model = "qwen4-35b-a3b";
    bool enable_thinking = true;
    int max_connections = 32;
    size_t max_body_bytes = 32u << 20; // 32 MiB
    std::string sys_cache_file;
};

struct ParsedHttpHeader {
    std::string method;
    std::string path;
    std::string session_id;
    std::string content_type;
    size_t content_length = 0;
    bool has_content_length = false;
    bool chunked = false;
};

// Pure HTTP request header parser (unit & fuzz-testable without sockets)
bool parse_http_header_block(const std::string& hdr_block, ParsedHttpHeader& out, std::string& err);

// Request graceful shutdown from signal handler or test harness
void request_http_server_shutdown();

// Blocking HTTP/1.1 + SSE server exposing vendor-neutral inference endpoints:
//   POST /v1/chat/completions        (OpenAI Chat Completions API, SSE streaming)
//   POST /v1/messages                (Anthropic Messages API, SSE streaming)
//   POST /v1/messages/count_tokens   (Messages token counter)
//   GET  /v1/models
//   GET  /health, /status, /metrics
bool run_http_server(ObsidianEngine& engine, const ServerConfig& cfg, std::string& err);

} // namespace obsidian
