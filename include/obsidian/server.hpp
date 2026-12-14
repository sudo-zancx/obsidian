#pragma once

#include "obsidian/engine.hpp"

#include <string>

namespace obsidian {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8089;
    std::string served_model = "qwen4-35b-a3b";
    bool enable_thinking = true;
};

// Blocking HTTP/1.1 + SSE server exposing vendor-neutral inference endpoints:
//   POST /v1/chat/completions        (OpenAI Chat Completions API, SSE streaming)
//   POST /v1/messages                (Anthropic Messages API, SSE streaming)
//   POST /v1/messages/count_tokens   (Messages token counter)
//   GET  /v1/models
//   GET  /health, /status
bool run_http_server(ObsidianEngine& engine, const ServerConfig& cfg, std::string& err);

} // namespace obsidian
