#include "obsidian/server.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
using sock_t = SOCKET;
static constexpr sock_t kInvalidSock = INVALID_SOCKET;
inline void close_sock(sock_t s) { closesocket(s); }
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using sock_t = int;
static constexpr sock_t kInvalidSock = -1;
inline void close_sock(sock_t s) { ::close(s); }
#endif

namespace obsidian {

namespace {

bool send_all(sock_t fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = send(fd, data + sent, static_cast<int>(len - sent), 0);
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_str(sock_t fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

void send_json_resp(sock_t fd, int status, const char* reason, const std::string& body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

void send_sse_headers(sock_t fd) {
    const std::string hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    send_str(fd, hdr);
}

// Flatten structured message content blocks cleanly into text
std::string flatten_content(const JsonValue& c) {
    if (c.is_string()) return c.as_str();
    if (!c.is_array()) return {};
    std::string out;
    for (const auto& blk : c.as_array()) {
        if (blk.is_string()) { out += blk.as_str(); continue; }
        if (!blk.is_object()) continue;
        const std::string type = blk.get("type") ? blk.get("type")->as_str() : "";
        if (type == "text") {
            if (auto* t = blk.get("text")) out += t->as_str();
        } else if (type == "tool_result") {
            if (auto* inner = blk.get("content")) out += flatten_content(*inner);
        } else if (type == "tool_use") {
            const std::string nm = blk.get("name") ? blk.get("name")->as_str() : "tool";
            out += "[tool_use: " + nm + "]";
        } else if (auto* t = blk.get("text")) {
            out += t->as_str();
        }
    }
    return out;
}

bool read_http_request(sock_t fd, std::string& method, std::string& path, std::string& body) {
    std::string raw;
    char buf[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        int n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (raw.size() > (16u << 20)) return false;
    }
    std::string hdrs = raw.substr(0, hdr_end);
    body = raw.substr(hdr_end + 4);

    std::istringstream iss(hdrs);
    std::string line;
    if (!std::getline(iss, line)) return false;
    std::istringstream rl(line);
    rl >> method >> path;

    size_t content_length = 0;
    while (std::getline(iss, line)) {
        std::string low = line;
        std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        if (low.rfind("content-length:", 0) == 0) {
            content_length = static_cast<size_t>(std::strtoull(low.c_str() + 15, nullptr, 10));
        }
    }
    while (body.size() < content_length) {
        int n = recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        body.append(buf, static_cast<size_t>(n));
    }
    if (body.size() > content_length && content_length > 0) body.resize(content_length);
    return true;
}

} // namespace

bool run_http_server(ObsidianEngine& engine, const ServerConfig& cfg, std::string& err) {
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        err = "WSAStartup failed";
        return false;
    }
#endif
    sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == kInvalidSock) { err = "socket() failed"; return false; }

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr);

    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_sock(srv);
        err = "bind() failed on " + cfg.host + ":" + std::to_string(cfg.port);
        return false;
    }
    if (listen(srv, 16) != 0) {
        close_sock(srv);
        err = "listen() failed";
        return false;
    }

    std::printf("[obsidian] Listening on http://%s:%d  (backend=%s, model=%s, dflash2=%s)\n",
                cfg.host.c_str(), cfg.port, engine.backend().name().c_str(),
                cfg.served_model.c_str(), engine.dflash2_active() ? "on" : "off");
    std::fflush(stdout);

    while (true) {
        sock_t cli = accept(srv, nullptr, nullptr);
        if (cli == kInvalidSock) continue;

        std::string method, full_path, body;
        if (!read_http_request(cli, method, full_path, body)) {
            close_sock(cli);
            continue;
        }
        const std::string path = full_path.substr(0, full_path.find('?'));

        if (method == "OPTIONS") {
            send_str(cli,
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
            close_sock(cli);
            continue;
        }

        if (path == "/health" || path == "/status") {
            const auto m = engine.metrics();
            const std::string j = "{\"status\":\"ok\",\"ready\":true,\"engine\":\"obsidian\",\"backend\":\""
                + json_escape(engine.backend().name()) + "\",\"dflash2\":" + (engine.dflash2_active() ? "true" : "false")
                + ",\"dflash2_gpu\":" + (engine.dflash2_on_gpu() ? "true" : "false")
                + ",\"slots\":" + std::to_string(m.num_slots)
                + ",\"plan\":\"" + json_escape(engine.plan().summary()) + "\"}";
            send_json_resp(cli, 200, "OK", j);
            close_sock(cli);
            continue;
        }

        if (path == "/metrics") {
            const auto m = engine.metrics();
            const double pps = m.total_prefill_ms > 0.0 ? (m.total_prompt_tokens * 1000.0 / m.total_prefill_ms) : 0.0;
            const double tps = m.total_decode_ms > 0.0 ? (m.total_generated_tokens * 1000.0 / m.total_decode_ms) : 0.0;
            const double spec = m.total_spec_rounds > 0 ? (static_cast<double>(m.total_spec_accepted) / static_cast<double>(m.total_spec_rounds)) : 0.0;
            const uint64_t ph = engine.model().ple_reader().hits();
            const uint64_t pm = engine.model().ple_reader().misses();
            const double phr = (ph + pm) > 0 ? (static_cast<double>(ph) / static_cast<double>(ph + pm)) : 0.0;
            std::ostringstream o;
            o << "{\"engine\":\"obsidian\",\"backend\":\"" << json_escape(engine.backend().name())
              << "\",\"dflash2\":" << (engine.dflash2_active() ? "true" : "false")
              << ",\"dflash2_gpu\":" << (engine.dflash2_on_gpu() ? "true" : "false")
              << ",\"slots\":" << m.num_slots
              << ",\"slot_cached_tokens\":[";
            for (size_t i = 0; i < m.slot_cached_tokens.size(); ++i) {
                if (i > 0) o << ",";
                o << m.slot_cached_tokens[i];
            }
            o << "],\"kv_mib\":" << (static_cast<double>(m.kv_bytes_used) / double(1ull << 20))
              << ",\"total_requests\":" << m.total_requests
              << ",\"total_prompt_tokens\":" << m.total_prompt_tokens
              << ",\"total_cached_tokens\":" << m.total_cached_tokens
              << ",\"total_generated_tokens\":" << m.total_generated_tokens
              << ",\"avg_prefill_tps\":" << pps
              << ",\"avg_decode_tps\":" << tps
              << ",\"avg_spec_accepted\":" << spec
              << ",\"ple_hit_rate\":" << phr << "}";
            send_json_resp(cli, 200, "OK", o.str());
            close_sock(cli);
            continue;
        }

        if (path == "/v1/models") {
            const std::string j = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(cfg.served_model)
                + "\",\"object\":\"model\",\"owned_by\":\"obsidian\"}]}";
            send_json_resp(cli, 200, "OK", j);
            close_sock(cli);
            continue;
        }

        if (method == "POST" && path == "/v1/messages/count_tokens") {
            JsonValue req;
            std::string jerr;
            if (!parse_json(body, req, jerr)) {
                send_json_resp(cli, 400, "Bad Request", "{\"error\":{\"message\":\"invalid json\"}}");
                close_sock(cli);
                continue;
            }
            std::string sys = req.get("system") ? flatten_content(*req.get("system")) : "";
            std::vector<std::pair<std::string, std::string>> msgs;
            if (auto* ma = req.get("messages")) {
                for (const auto& m : ma->as_array()) {
                    std::string role = m.get("role") ? m.get("role")->as_str() : "user";
                    std::string text = m.get("content") ? flatten_content(*m.get("content")) : "";
                    msgs.push_back({role, text});
                }
            }
            const std::string prompt = engine.tokenizer().format_chat(sys, msgs, true, cfg.enable_thinking);
            const auto ids = engine.tokenizer().encode(prompt, true);
            send_json_resp(cli, 200, "OK", "{\"input_tokens\":" + std::to_string(ids.size()) + "}");
            close_sock(cli);
            continue;
        }

        if (method == "POST" && (path == "/v1/messages" || path == "/v1/chat/completions")) {
            const bool is_anthropic = (path == "/v1/messages");
            JsonValue req;
            std::string jerr;
            if (!parse_json(body, req, jerr)) {
                send_json_resp(cli, 400, "Bad Request", "{\"error\":{\"message\":\"invalid json\"}}");
                close_sock(cli);
                continue;
            }

            std::string sys = req.get("system") ? flatten_content(*req.get("system")) : "";
            std::vector<std::pair<std::string, std::string>> msgs;
            if (auto* ma = req.get("messages")) {
                for (const auto& m : ma->as_array()) {
                    std::string role = m.get("role") ? m.get("role")->as_str() : "user";
                    std::string text = m.get("content") ? flatten_content(*m.get("content")) : "";
                    if (role == "system") {
                        if (!sys.empty()) sys += "\n";
                        sys += text;
                    } else {
                        msgs.push_back({role, text});
                    }
                }
            }

            SamplingParams sp;
            if (auto* mt = req.get("max_tokens")) sp.max_tokens = static_cast<int>(mt->as_i64(2048));
            if (auto* tp = req.get("temperature")) {
                sp.temperature = static_cast<float>(tp->as_f64(0.7));
                if (sp.temperature <= 0.0f) sp.greedy = true;
            }
            if (auto* tk = req.get("top_k")) sp.top_k = static_cast<int>(tk->as_i64(20));
            if (auto* pp = req.get("top_p")) sp.top_p = static_cast<float>(pp->as_f64(0.95));

            bool think = cfg.enable_thinking;
            if (auto* et = req.get("enable_thinking")) think = et->as_bool(think);
            if (auto* re = req.get("reasoning_effort")) {
                if (re->as_str() == "none") think = false;
                else think = true;
            }
            const bool stream = req.get("stream") && req.get("stream")->as_bool(false);

            const std::string prompt = engine.tokenizer().format_chat(sys, msgs, true, think);
            const auto ids = engine.tokenizer().encode(prompt, true);

            GenerateResult res;
            std::string gerr;

            if (stream) {
                send_sse_headers(cli);
                int block_idx = 0;
                bool block_open = false;
                bool in_think = false;
                if (is_anthropic) {
                    send_str(cli,
                        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_obsidian\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
                        + json_escape(cfg.served_model) + "\",\"content\":[],\"usage\":{\"input_tokens\":"
                        + std::to_string(ids.size()) + ",\"output_tokens\":0}}}\n\n");
                }
                auto ensure_block = [&](const char* kind) {
                    if (!is_anthropic || block_open) return;
                    if (std::strcmp(kind, "thinking") == 0) {
                        send_str(cli,
                            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":"
                            + std::to_string(block_idx) + ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n");
                    } else {
                        send_str(cli,
                            "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":"
                            + std::to_string(block_idx) + ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n");
                    }
                    block_open = true;
                };
                auto close_block = [&]() {
                    if (!is_anthropic || !block_open) return;
                    send_str(cli,
                        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":"
                        + std::to_string(block_idx) + "}\n\n");
                    block_open = false;
                    block_idx++;
                };

                engine.generate(ids, sp, [&](int32_t, const std::string& piece) -> bool {
                    if (piece == "<think>") {
                        in_think = true;
                        ensure_block("thinking");
                        return true;
                    }
                    if (piece == "</think>") {
                        in_think = false;
                        close_block();
                        return true;
                    }
                    if (in_think) {
                        if (is_anthropic) {
                            ensure_block("thinking");
                            return send_str(cli,
                                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":"
                                + std::to_string(block_idx) + ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\""
                                + json_escape(piece) + "\"}}\n\n");
                        }
                        return send_str(cli,
                            "data: {\"id\":\"chatcmpl-obsidian\",\"object\":\"chat.completion.chunk\",\"model\":\""
                            + json_escape(cfg.served_model) + "\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\""
                            + json_escape(piece) + "\"},\"finish_reason\":null}]}\n\n");
                    }
                    if (is_anthropic) {
                        ensure_block("text");
                        return send_str(cli,
                            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":"
                            + std::to_string(block_idx) + ",\"delta\":{\"type\":\"text_delta\",\"text\":\""
                            + json_escape(piece) + "\"}}\n\n");
                    }
                    return send_str(cli,
                        "data: {\"id\":\"chatcmpl-obsidian\",\"object\":\"chat.completion.chunk\",\"model\":\""
                        + json_escape(cfg.served_model) + "\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\""
                        + json_escape(piece) + "\"},\"finish_reason\":null}]}\n\n");
                }, res, gerr);

                if (is_anthropic) {
                    close_block();
                    send_str(cli, "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\""
                        + res.stop_reason + "\"},\"usage\":{\"output_tokens\":" + std::to_string(res.generated_tokens) + "}}\n\n");
                    send_str(cli, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
                } else {
                    send_str(cli, "data: [DONE]\n\n");
                }
                close_sock(cli);
                continue;
            }

            if (!engine.generate(ids, sp, nullptr, res, gerr)) {
                send_json_resp(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}");
                close_sock(cli);
                continue;
            }
            if (is_anthropic) {
                std::ostringstream o;
                o << "{\"id\":\"msg_obsidian\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
                  << json_escape(cfg.served_model) << "\",\"content\":[";
                bool need_comma = false;
                if (!res.thinking.empty()) {
                    o << "{\"type\":\"thinking\",\"thinking\":\"" << json_escape(res.thinking) << "\",\"signature\":\"\"}";
                    need_comma = true;
                }
                if (!res.text.empty() || !need_comma) {
                    if (need_comma) o << ",";
                    o << "{\"type\":\"text\",\"text\":\"" << json_escape(res.text) << "\"}";
                }
                o << "],\"stop_reason\":\"" << res.stop_reason
                  << "\",\"usage\":{\"input_tokens\":" << res.prompt_tokens
                  << ",\"output_tokens\":" << res.generated_tokens << "}}";
                send_json_resp(cli, 200, "OK", o.str());
            } else {
                const double tps = res.decode_ms > 0.0 ? (res.generated_tokens * 1000.0 / res.decode_ms) : 0.0;
                const double pps = res.prefill_ms > 0.0 ? (res.prompt_tokens * 1000.0 / res.prefill_ms) : 0.0;
                std::ostringstream o;
                o << "{\"id\":\"chatcmpl-obsidian\",\"object\":\"chat.completion\",\"model\":\""
                  << json_escape(cfg.served_model) << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                  << json_escape(res.text) << "\"";
                if (!res.thinking.empty()) {
                    o << ",\"reasoning_content\":\"" << json_escape(res.thinking) << "\"";
                }
                o << "},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":"
                  << res.prompt_tokens << ",\"completion_tokens\":" << res.generated_tokens
                  << "},\"timings\":{\"prompt_per_second\":" << pps << ",\"predicted_per_second\":" << tps
                  << ",\"spec_accepted_per_round\":" << res.spec_avg_accepted << "}}";
                send_json_resp(cli, 200, "OK", o.str());
            }
            close_sock(cli);
            continue;
        }

        send_json_resp(cli, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}");
        close_sock(cli);
    }

    close_sock(srv);
    return true;
}

} // namespace obsidian
