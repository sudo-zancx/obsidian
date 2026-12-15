#include "obsidian/server.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using sock_t = int;
static constexpr sock_t kInvalidSock = -1;
inline void close_sock(sock_t s) { ::close(s); }
#endif

namespace obsidian {

namespace {

std::atomic<bool> g_shutdown_requested{false};
std::atomic<int>  g_active_conns{0};

void on_signal(int) {
    g_shutdown_requested.store(true, std::memory_order_relaxed);
}

void set_socket_timeouts(sock_t fd, int rcv_sec, int snd_sec) {
#ifdef _WIN32
    DWORD rcv_ms = static_cast<DWORD>(rcv_sec) * 1000u;
    DWORD snd_ms = static_cast<DWORD>(snd_sec) * 1000u;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_ms), sizeof(rcv_ms));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&snd_ms), sizeof(snd_ms));
#else
    timeval rtv{rcv_sec, 0};
    timeval stv{snd_sec, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv));
#ifdef SO_NOSIGPIPE
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
#endif
}

bool send_all(sock_t fd, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        const size_t chunk = std::min<size_t>(len - sent, 65536u);
#if defined(__linux__) && defined(MSG_NOSIGNAL)
        int flags = MSG_NOSIGNAL;
#else
        int flags = 0;
#endif
        int n = static_cast<int>(send(fd, data + sent, static_cast<int>(chunk), flags));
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
        << "X-Content-Type-Options: nosniff\r\n"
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
        "X-Accel-Buffering: no\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    send_str(fd, hdr);
}

std::string map_openai_finish_reason(const std::string& stop_reason) {
    if (stop_reason == "max_tokens") return "length";
    return "stop";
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
        } else if (type == "image" || type == "image_url") {
            out += "[image]";
        } else if (auto* t = blk.get("text")) {
            out += t->as_str();
        }
    }
    return out;
}

enum class ReadStatus { OK, BAD_REQUEST, HEADERS_TOO_LARGE, PAYLOAD_TOO_LARGE, CLOSED };

ReadStatus read_http_request(
    sock_t fd,
    size_t max_body_bytes,
    ParsedHttpHeader& hdr,
    std::string& body,
    std::string& err)
{
    static constexpr size_t kMaxHeaderBytes = 64u * 1024u;
    std::string raw;
    char buf[8192];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        int n = static_cast<int>(recv(fd, buf, sizeof(buf), 0));
        if (n <= 0) return ReadStatus::CLOSED;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos && raw.size() > kMaxHeaderBytes) {
            err = "HTTP headers exceed 64 KiB limit";
            return ReadStatus::HEADERS_TOO_LARGE;
        }
    }
    if (hdr_end > kMaxHeaderBytes) {
        err = "HTTP headers exceed 64 KiB limit";
        return ReadStatus::HEADERS_TOO_LARGE;
    }

    if (!parse_http_header_block(raw.substr(0, hdr_end), hdr, err)) {
        return ReadStatus::BAD_REQUEST;
    }
    if (hdr.has_content_length && hdr.content_length > max_body_bytes) {
        err = "request body exceeds max_body_bytes (" + std::to_string(max_body_bytes) + ")";
        return ReadStatus::PAYLOAD_TOO_LARGE;
    }

    body = raw.substr(hdr_end + 4);
    if (hdr.has_content_length) {
        while (body.size() < hdr.content_length) {
            int n = static_cast<int>(recv(fd, buf, sizeof(buf), 0));
            if (n <= 0) {
                err = "client disconnected before full request body was received";
                return ReadStatus::BAD_REQUEST;
            }
            body.append(buf, static_cast<size_t>(n));
            if (body.size() > max_body_bytes) {
                err = "request body exceeds max_body_bytes";
                return ReadStatus::PAYLOAD_TOO_LARGE;
            }
        }
        if (body.size() > hdr.content_length) body.resize(hdr.content_length);
    }
    return ReadStatus::OK;
}

void handle_client(sock_t cli, ObsidianEngine& engine, const ServerConfig& cfg) {
    struct ConnGuard {
        sock_t s;
        ~ConnGuard() {
            close_sock(s);
            g_active_conns.fetch_sub(1, std::memory_order_relaxed);
        }
    } guard{cli};

    set_socket_timeouts(cli, 30, 60);

    ParsedHttpHeader hdr;
    std::string body, rerr;
    const ReadStatus rs = read_http_request(cli, cfg.max_body_bytes, hdr, body, rerr);
    if (rs == ReadStatus::CLOSED) return;
    if (rs == ReadStatus::HEADERS_TOO_LARGE) {
        send_json_resp(cli, 431, "Request Header Fields Too Large",
                       "{\"error\":{\"message\":\"" + json_escape(rerr) + "\"}}");
        return;
    }
    if (rs == ReadStatus::PAYLOAD_TOO_LARGE) {
        send_json_resp(cli, 413, "Payload Too Large",
                       "{\"error\":{\"message\":\"" + json_escape(rerr) + "\"}}");
        return;
    }
    if (rs != ReadStatus::OK) {
        send_json_resp(cli, 400, "Bad Request",
                       "{\"error\":{\"message\":\"" + json_escape(rerr) + "\"}}");
        return;
    }

    const std::string& method = hdr.method;
    const std::string path = hdr.path.substr(0, hdr.path.find('?'));

    if (method == "OPTIONS") {
        send_str(cli,
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
        return;
    }

    if (path == "/health" || path == "/status") {
        const auto m = engine.metrics();
        const std::string j = "{\"status\":\"ok\",\"ready\":true,\"engine\":\"obsidian\",\"backend\":\""
            + json_escape(engine.backend().name()) + "\",\"dflash2\":" + (engine.dflash2_active() ? "true" : "false")
            + ",\"dflash2_gpu\":" + (engine.dflash2_on_gpu() ? "true" : "false")
            + ",\"slots\":" + std::to_string(m.num_slots)
            + ",\"active_requests\":" + std::to_string(m.active_requests)
            + ",\"plan\":\"" + json_escape(engine.plan().summary()) + "\"}";
        send_json_resp(cli, 200, "OK", j);
        return;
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
          << ",\"active_requests\":" << m.active_requests
          << ",\"failed_requests\":" << m.failed_requests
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
        return;
    }

    if (path == "/v1/models") {
        const std::string j = "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(cfg.served_model)
            + "\",\"object\":\"model\",\"owned_by\":\"obsidian\"}]}";
        send_json_resp(cli, 200, "OK", j);
        return;
    }

    if (method == "POST" && path == "/v1/messages/count_tokens") {
        JsonValue req;
        std::string jerr;
        if (!parse_json(body, req, jerr) || !req.is_object()) {
            send_json_resp(cli, 400, "Bad Request", "{\"error\":{\"message\":\"invalid json: " + json_escape(jerr) + "\"}}");
            return;
        }
        std::string sys = req.get("system") ? flatten_content(*req.get("system")) : "";
        std::vector<std::pair<std::string, std::string>> msgs;
        if (auto* ma = req.get("messages")) {
            for (const auto& m : ma->as_array()) {
                if (!m.is_object()) continue;
                std::string role = m.get("role") ? m.get("role")->as_str() : "user";
                std::string text = m.get("content") ? flatten_content(*m.get("content")) : "";
                msgs.push_back({role, text});
            }
        }
        const std::string prompt = engine.tokenizer().format_chat(sys, msgs, true, cfg.enable_thinking);
        const auto ids = engine.tokenizer().encode(prompt, true);
        send_json_resp(cli, 200, "OK", "{\"input_tokens\":" + std::to_string(ids.size()) + "}");
        return;
    }

    if (method == "POST" && (path == "/v1/messages" || path == "/v1/chat/completions")) {
        const bool is_anthropic = (path == "/v1/messages");
        JsonValue req;
        std::string jerr;
        if (!parse_json(body, req, jerr) || !req.is_object()) {
            send_json_resp(cli, 400, "Bad Request", "{\"error\":{\"message\":\"invalid json: " + json_escape(jerr) + "\"}}");
            return;
        }

        std::string sys = req.get("system") ? flatten_content(*req.get("system")) : "";
        std::vector<std::pair<std::string, std::string>> msgs;
        if (auto* ma = req.get("messages")) {
            for (const auto& m : ma->as_array()) {
                if (!m.is_object()) continue;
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
        else if (auto* mct = req.get("max_completion_tokens")) sp.max_tokens = static_cast<int>(mct->as_i64(2048));
        if (auto* tp = req.get("temperature")) {
            sp.temperature = static_cast<float>(tp->as_f64(0.7));
            if (sp.temperature <= 0.0f) sp.greedy = true;
        }
        if (auto* tk = req.get("top_k")) sp.top_k = static_cast<int>(tk->as_i64(20));
        if (auto* pp = req.get("top_p")) sp.top_p = static_cast<float>(pp->as_f64(0.95));
        if (auto* sd = req.get("seed")) sp.seed = sd->as_u64(42);
        auto parse_stops = [&](const JsonValue* sv) {
            if (!sv) return;
            if (sv->is_string() && !sv->as_str().empty()) sp.stop.push_back(sv->as_str());
            else if (sv->is_array()) {
                for (const auto& item : sv->as_array()) {
                    if (item.is_string() && !item.as_str().empty()) sp.stop.push_back(item.as_str());
                }
            }
        };
        parse_stops(req.get("stop"));
        parse_stops(req.get("stop_sequences"));

        bool think = cfg.enable_thinking;
        if (auto* et = req.get("enable_thinking")) think = et->as_bool(think);
        if (auto* re = req.get("reasoning_effort")) {
            if (re->as_str() == "none") think = false;
            else think = true;
        }
        const bool stream = req.get("stream") && req.get("stream")->as_bool(false);

        const std::string prompt = engine.tokenizer().format_chat(sys, msgs, true, think);
        const auto ids = engine.tokenizer().encode(prompt, true);

        if (static_cast<int>(ids.size()) >= engine.plan().max_ctx) {
            send_json_resp(cli, 400, "Bad Request",
                           "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"prompt (" + std::to_string(ids.size())
                           + " tokens) exceeds context window (" + std::to_string(engine.plan().max_ctx) + ")\"}}");
            return;
        }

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

            const bool ok = engine.generate(ids, sp, [&](int32_t, const std::string& piece) -> bool {
                if (g_shutdown_requested.load(std::memory_order_relaxed)) return false;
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

            if (!ok) {
                if (is_anthropic) {
                    send_str(cli, "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\""
                        + json_escape(gerr) + "\"}}\n\n");
                } else {
                    send_str(cli, "data: {\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}\n\ndata: [DONE]\n\n");
                }
                return;
            }

            if (is_anthropic) {
                close_block();
                send_str(cli, "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\""
                    + res.stop_reason + "\"},\"usage\":{\"output_tokens\":" + std::to_string(res.generated_tokens) + "}}\n\n");
                send_str(cli, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
            } else {
                send_str(cli,
                    "data: {\"id\":\"chatcmpl-obsidian\",\"object\":\"chat.completion.chunk\",\"model\":\""
                    + json_escape(cfg.served_model) + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
                    + map_openai_finish_reason(res.stop_reason) + "\"}]}\n\ndata: [DONE]\n\n");
            }
            return;
        }

        if (!engine.generate(ids, sp, nullptr, res, gerr)) {
            send_json_resp(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}");
            return;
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
            o << "},\"finish_reason\":\"" << map_openai_finish_reason(res.stop_reason) << "\"}],\"usage\":{\"prompt_tokens\":"
              << res.prompt_tokens << ",\"completion_tokens\":" << res.generated_tokens
              << "},\"timings\":{\"prompt_per_second\":" << pps << ",\"predicted_per_second\":" << tps
              << ",\"spec_accepted_per_round\":" << res.spec_avg_accepted << "}}";
            send_json_resp(cli, 200, "OK", o.str());
        }
        return;
    }

    send_json_resp(cli, 404, "Not Found", "{\"error\":{\"message\":\"not found\"}}");
}

} // namespace

bool parse_http_header_block(const std::string& hdr_block, ParsedHttpHeader& out, std::string& err) {
    out = ParsedHttpHeader{};
    if (hdr_block.empty()) { err = "empty HTTP header"; return false; }

    std::istringstream iss(hdr_block);
    std::string line;
    if (!std::getline(iss, line)) { err = "missing request line"; return false; }
    if (!line.empty() && line.back() == '\r') line.pop_back();

    std::istringstream rl(line);
    std::string version;
    if (!(rl >> out.method >> out.path >> version)) {
        err = "malformed HTTP request line";
        return false;
    }
    if (out.method.empty() || out.method.size() > 16 || out.path.empty() || out.path[0] != '/') {
        err = "invalid HTTP method or target path";
        return false;
    }
    if (version.rfind("HTTP/1.", 0) != 0) {
        err = "unsupported HTTP version";
        return false;
    }

    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const size_t colon = line.find(':');
        if (colon == std::string::npos || colon == 0) {
            err = "malformed HTTP header line";
            return false;
        }
        std::string key = line.substr(0, colon);
        std::transform(key.begin(), key.end(), key.begin(),
                       [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        std::string val = line.substr(colon + 1);
        size_t s = 0;
        while (s < val.size() && (val[s] == ' ' || val[s] == '\t')) ++s;
        val = val.substr(s);

        if (key == "content-length") {
            if (val.empty()) { err = "empty Content-Length"; return false; }
            for (char c : val) {
                if (c < '0' || c > '9') { err = "invalid Content-Length"; return false; }
            }
            errno = 0;
            char* ep = nullptr;
            unsigned long long cl = std::strtoull(val.c_str(), &ep, 10);
            if (errno == ERANGE || ep == val.c_str()) {
                err = "Content-Length overflow";
                return false;
            }
            out.content_length = static_cast<size_t>(cl);
            out.has_content_length = true;
        } else if (key == "transfer-encoding") {
            std::string vlow = val;
            std::transform(vlow.begin(), vlow.end(), vlow.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (vlow.find("chunked") != std::string::npos) out.chunked = true;
        }
    }
    return true;
}

void request_http_server_shutdown() {
    g_shutdown_requested.store(true, std::memory_order_relaxed);
}

bool run_http_server(ObsidianEngine& engine, const ServerConfig& cfg, std::string& err) {
    g_shutdown_requested.store(false, std::memory_order_relaxed);

#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        err = "WSAStartup failed";
        return false;
    }
#else
    std::signal(SIGPIPE, SIG_IGN);
#endif
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);

    sock_t srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv == kInvalidSock) { err = "socket() failed"; return false; }

    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&opt), sizeof(opt));

    const std::string bind_ip = (cfg.host == "localhost") ? "127.0.0.1" : cfg.host;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(cfg.port));
    if (inet_pton(AF_INET, bind_ip.c_str(), &addr.sin_addr) != 1) {
        close_sock(srv);
        err = "invalid bind host IPv4 address: " + cfg.host;
        return false;
    }

    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_sock(srv);
        err = "bind() failed on " + bind_ip + ":" + std::to_string(cfg.port);
        return false;
    }
    if (listen(srv, 32) != 0) {
        close_sock(srv);
        err = "listen() failed";
        return false;
    }

    std::printf("[obsidian] Listening on http://%s:%d  (backend=%s, model=%s, dflash2=%s, slots=%d)\n",
                bind_ip.c_str(), cfg.port, engine.backend().name().c_str(),
                cfg.served_model.c_str(), engine.dflash2_active() ? "on" : "off",
                engine.metrics().num_slots);
    std::fflush(stdout);

    const int max_conns = std::max(4, cfg.max_connections);

    while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv, &rfds);
        timeval tv{0, 250000}; // 250ms poll for prompt SIGINT/SIGTERM exit
#ifdef _WIN32
        int ready = select(0, &rfds, nullptr, nullptr, &tv);
#else
        int ready = select(srv + 1, &rfds, nullptr, nullptr, &tv);
#endif
        if (ready <= 0) continue;

        sock_t cli = accept(srv, nullptr, nullptr);
        if (cli == kInvalidSock) continue;

        if (g_active_conns.fetch_add(1, std::memory_order_relaxed) >= max_conns) {
            g_active_conns.fetch_sub(1, std::memory_order_relaxed);
            send_json_resp(cli, 503, "Service Unavailable",
                           "{\"error\":{\"message\":\"server busy: max concurrent connections reached\"}}");
            close_sock(cli);
            continue;
        }

        std::thread([cli, &engine, cfg]() {
            handle_client(cli, engine, cfg);
        }).detach();
    }

    std::printf("\n[obsidian] Shutting down gracefully...\n");
    std::fflush(stdout);
    close_sock(srv);

    // Wait briefly for in-flight requests to finish cleanly
    for (int i = 0; i < 40 && g_active_conns.load(std::memory_order_relaxed) > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return true;
}

} // namespace obsidian
