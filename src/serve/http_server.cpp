#include "obsidian/server.hpp"
#include "obsidian/vision.hpp"
#include "obsidian/audio.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <fstream>
#include <deque>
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
#include <netinet/tcp.h>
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
std::atomic<uint64_t> g_call_seq{1};

// Returns the byte length of the longest prefix of `s` that does not end in an
// incomplete trailing UTF-8 multi-byte sequence (1..3 bytes of a 2..4 byte char).
size_t utf8_complete_prefix_len(const std::string& s) {
    const size_t n = s.size();
    if (n == 0) return 0;
    // Scan back at most 3 bytes to locate the start byte of the trailing sequence.
    size_t back = 0;
    while (back < 3 && back < n && (static_cast<unsigned char>(s[n - 1 - back]) & 0xC0u) == 0x80u) {
        ++back;
    }
    if (back == n) return n;  // all continuation bytes (orphan), let sanitize_utf8 handle
    const size_t lead_idx = n - 1 - back;
    const unsigned char lead = static_cast<unsigned char>(s[lead_idx]);
    size_t expected = 1;
    if ((lead & 0x80u) == 0x00u) expected = 1;
    else if ((lead & 0xE0u) == 0xC0u) expected = 2;
    else if ((lead & 0xF0u) == 0xE0u) expected = 3;
    else if ((lead & 0xF8u) == 0xF0u) expected = 4;
    else return n;  // invalid lead byte, do not stall
    const size_t have = n - lead_idx;
    return (have < expected) ? lead_idx : n;
}

// Ensure valid UTF-8 output (replaces any genuinely malformed/truncated byte with U+FFFD).
std::string sanitize_utf8(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80u) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }
        size_t len = 0;
        if ((c & 0xE0u) == 0xC0u && c >= 0xC2u) len = 2;
        else if ((c & 0xF0u) == 0xE0u) len = 3;
        else if ((c & 0xF8u) == 0xF0u && c <= 0xF4u) len = 4;
        bool valid = (len >= 2 && i + len <= n);
        if (valid) {
            for (size_t k = 1; k < len; ++k) {
                if ((static_cast<unsigned char>(s[i + k]) & 0xC0u) != 0x80u) {
                    valid = false;
                    break;
                }
            }
        }
        if (valid) {
            out.append(s, i, len);
            i += len;
        } else {
            out.append("\xEF\xBF\xBD");
            ++i;
        }
    }
    return out;
}

void on_signal(int) {
    g_shutdown_requested.store(true, std::memory_order_relaxed);
}

void set_socket_timeouts(sock_t fd, int rcv_sec, int snd_sec) {
    int nodelay = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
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

bool peer_socket_closed(sock_t fd) {
#ifdef _WIN32
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(fd, &rfds);
    timeval tv{0, 0};
    int r = select(0, &rfds, nullptr, nullptr, &tv);
    if (r > 0) {
        char b = 0;
        int n = recv(fd, &b, 1, MSG_PEEK);
        if (n == 0) return true;
        if (n < 0) {
            int e = WSAGetLastError();
            if (e != WSAEWOULDBLOCK && e != WSAEINTR) return true;
        }
    }
    return false;
#else
    char peek_b = 0;
    ssize_t pr = ::recv(fd, &peek_b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (pr == 0) return true;
    if (pr < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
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

std::string map_openai_finish_reason(const std::string& stop_reason, bool has_tool_calls = false) {
    if (has_tool_calls) return "tool_calls";
    if (stop_reason == "max_tokens") return "length";
    return "stop";
}

uint64_t fnv1a_64(const uint8_t* data, size_t n) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ull;
    }
    return h ? h : 1ull;
}

bool base64_decode(const std::string& in, std::vector<uint8_t>& out) {
    static const int8_t kDec[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((in.size() * 3) / 4);
    uint32_t val = 0;
    int bits = -8;
    for (unsigned char c : in) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') break;
        int8_t d = kDec[c];
        if (d < 0) return false;
        val = (val << 6) | static_cast<uint32_t>(d);
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<uint8_t>((val >> bits) & 0xFFu));
            bits -= 8;
        }
    }
    return !out.empty();
}

bool decode_data_uri(const std::string& uri, std::vector<uint8_t>& out, std::string& err) {
    const size_t comma = uri.find(',');
    if (uri.rfind("data:", 0) == 0 && comma != std::string::npos) {
        const std::string hdr = uri.substr(0, comma);
        if (hdr.find(";base64") != std::string::npos) {
            if (!base64_decode(uri.substr(comma + 1), out)) {
                err = "invalid base64 payload in data URI";
                return false;
            }
            return true;
        }
    }
    // Also accept raw base64 directly if passed without data: prefix
    if (base64_decode(uri, out)) return true;
    err = "unsupported media URL (expected base64 data URI)";
    return false;
}

std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

// ============================================================================
// Local Audio Transcription Bridge (input_audio / audio_url / /v1/audio/transcriptions)
// ============================================================================
int local_audio_port() {
    static int cached_port = -1;
    if (cached_port < 0) {
        const char* env = std::getenv("OBSIDIAN_AUDIO_PORT");
        cached_port = (env && *env) ? std::atoi(env) : 8091;
    }
    return cached_port;
}

bool local_audio_available() {
    const int port = local_audio_port();
    if (port <= 0) return false;
    static std::mutex mu;
    static std::chrono::steady_clock::time_point last_check{};
    static bool last_ok = false;
    std::lock_guard<std::mutex> lk(mu);
    const auto now = std::chrono::steady_clock::now();
    if (last_check.time_since_epoch().count() != 0 &&
        std::chrono::duration_cast<std::chrono::seconds>(now - last_check).count() < 5) {
        return last_ok;
    }
    last_check = now;
    sock_t s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s == kInvalidSock) { last_ok = false; return false; }
#ifndef _WIN32
    struct timeval tv{};
    tv.tv_sec = 0;
    tv.tv_usec = 80000;
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    const bool ok = (::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    close_sock(s);
    last_ok = ok;
    return ok;
}

std::vector<uint8_t> wrap_pcm16_as_wav(const std::vector<uint8_t>& pcm, uint32_t sample_rate = 16000) {
    const uint32_t data_len = static_cast<uint32_t>(pcm.size());
    const uint32_t riff_len = 36u + data_len;
    const uint32_t byte_rate = sample_rate * 2u;
    std::vector<uint8_t> out(44u + pcm.size());
    auto w32 = [&](size_t off, uint32_t v) {
        out[off] = static_cast<uint8_t>(v & 0xFFu);
        out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
        out[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
        out[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    };
    auto w16 = [&](size_t off, uint16_t v) {
        out[off] = static_cast<uint8_t>(v & 0xFFu);
        out[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    };
    std::memcpy(out.data() + 0, "RIFF", 4);
    w32(4, riff_len);
    std::memcpy(out.data() + 8, "WAVE", 4);
    std::memcpy(out.data() + 12, "fmt ", 4);
    w32(16, 16u);
    w16(20, 1u);
    w16(22, 1u);
    w32(24, sample_rate);
    w32(28, byte_rate);
    w16(32, 2u);
    w16(34, 16u);
    std::memcpy(out.data() + 36, "data", 4);
    w32(40, data_len);
    if (!pcm.empty()) std::memcpy(out.data() + 44, pcm.data(), pcm.size());
    return out;
}

bool proxy_http_post_local(
    int port,
    const std::string& path,
    const std::string& content_type,
    const char* body_ptr,
    size_t body_len,
    int& out_status,
    std::string& out_resp_body,
    std::string& err)
{
    out_status = 502;
    out_resp_body.clear();
    sock_t s = ::socket(AF_INET, SOCK_STREAM, 0);
    if (s == kInvalidSock) { err = "audio bridge: socket failed"; return false; }
#ifndef _WIN32
    struct timeval tv{};
    tv.tv_sec = 15;
    tv.tv_usec = 0;
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
#endif
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close_sock(s);
        err = "local audio engine unavailable on 127.0.0.1:" + std::to_string(port);
        return false;
    }

    std::ostringstream hdr;
    hdr << "POST " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1:" << port << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body_len << "\r\n"
        << "Connection: close\r\n\r\n";
    const std::string hs = hdr.str();

    auto send_buf = [&](const char* p, size_t n) -> bool {
        size_t sent = 0;
        while (sent < n) {
            const auto r = ::send(s, p + sent, n - sent, 0);
            if (r <= 0) return false;
            sent += static_cast<size_t>(r);
        }
        return true;
    };

    if (!send_buf(hs.data(), hs.size()) || (body_len > 0 && !send_buf(body_ptr, body_len))) {
        close_sock(s);
        err = "audio bridge: send failed";
        return false;
    }

    std::string raw_resp;
    char buf[4096];
    for (;;) {
        const auto r = ::recv(s, buf, sizeof(buf), 0);
        if (r <= 0) break;
        raw_resp.append(buf, static_cast<size_t>(r));
        if (raw_resp.size() > 4u * 1024u * 1024u) break;
    }
    close_sock(s);

    const size_t sep = raw_resp.find("\r\n\r\n");
    if (sep == std::string::npos) {
        err = "audio bridge: malformed HTTP response";
        return false;
    }
    const std::string status_line = raw_resp.substr(0, raw_resp.find("\r\n"));
    const size_t sp1 = status_line.find(' ');
    if (sp1 != std::string::npos) out_status = std::atoi(status_line.c_str() + sp1 + 1);
    out_resp_body = raw_resp.substr(sep + 4);
    return true;
}

bool transcribe_audio_local(
    const std::vector<uint8_t>& audio_bytes,
    const std::string& fmt_in,
    std::string& out_text,
    double& out_ms,
    std::string& err)
{
    out_text.clear();
    out_ms = 0.0;
    if (audio_bytes.empty()) return true;

    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t h1 = fnv1a_64(audio_bytes.data(), audio_bytes.size());
    const uint64_t key = h1 ^ (static_cast<uint64_t>(audio_bytes.size()) * 0x9E3779B97F4A7C15ULL);

    struct AudioCacheEntry { uint64_t key; std::string text; };
    static std::mutex cache_mu;
    static std::deque<AudioCacheEntry> cache;
    {
        std::lock_guard<std::mutex> lk(cache_mu);
        for (const auto& e : cache) {
            if (e.key == key) {
                out_text = e.text;
                out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return true;
            }
        }
    }

    const int port = local_audio_port();
    if (port <= 0) {
        err = "local audio engine disabled";
        return false;
    }

    std::string fmt;
    for (char c : fmt_in) {
        if (std::isalnum(static_cast<unsigned char>(c))) fmt.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
    }
    if (fmt.empty()) fmt = "wav";

    std::vector<uint8_t> wav_storage;
    const std::vector<uint8_t>* send_bytes = &audio_bytes;
    const bool is_riff = (audio_bytes.size() >= 4 && std::memcmp(audio_bytes.data(), "RIFF", 4) == 0);
    if ((fmt == "pcm" || fmt == "pcm16" || fmt == "raw") && !is_riff) {
        wav_storage = wrap_pcm16_as_wav(audio_bytes, 16000u);
        send_bytes = &wav_storage;
        fmt = "wav";
    }

    const std::string boundary = "----ObsidianAudioBridge987654321";
    std::string mp;
    mp.reserve(send_bytes->size() + 384);
    mp += "--" + boundary + "\r\n";
    mp += "Content-Disposition: form-data; name=\"file\"; filename=\"audio." + fmt + "\"\r\n";
    mp += "Content-Type: application/octet-stream\r\n\r\n";
    mp.append(reinterpret_cast<const char*>(send_bytes->data()), send_bytes->size());
    mp += "\r\n--" + boundary + "\r\n";
    mp += "Content-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n";
    mp += "--" + boundary + "--\r\n";

    int status = 0;
    std::string resp_body;
    if (!proxy_http_post_local(port, "/v1/audio/transcriptions", "multipart/form-data; boundary=" + boundary,
                               mp.data(), mp.size(), status, resp_body, err)) {
        return false;
    }
    if (status != 200) {
        err = "local audio engine returned HTTP " + std::to_string(status);
        return false;
    }

    JsonValue jv;
    std::string jerr;
    if (parse_json(resp_body, jv, jerr) && jv.is_object()) {
        if (auto* t = jv.get("text")) out_text = trim_ws(t->as_str());
    } else {
        out_text = trim_ws(resp_body);
    }

    std::string up = out_text;
    for (char& c : up) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    if (up == "[BLANK_AUDIO]" || up == "(SILENCE)" || up == "[SILENCE]") {
        out_text.clear();
    }

    {
        std::lock_guard<std::mutex> lk(cache_mu);
        cache.push_back({key, out_text});
        while (cache.size() > 128) cache.pop_front();
    }
    out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}


// ============================================================================
// Tool Definitions Formatting & Tool Call Parsing (JSON + Qwen XML)
// ============================================================================
struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json; // Valid JSON object string
};

std::string format_tools_system_block(const JsonValue& tools_val, const JsonValue* tool_choice) {
    if (!tools_val.is_array() || tools_val.as_array().empty()) return {};
    if (tool_choice && tool_choice->is_string() && tool_choice->as_str() == "none") return {};

    std::ostringstream oss;
    oss << "\n\n# Tools\n\n"
        << "You may call one or more functions (including multiple parallel <tool_call> blocks in a single response) to assist with the user query.\n\n"
        << "You are provided with function signatures within <tools></tools> XML tags:\n"
        << "<tools>\n";
    for (const auto& t : tools_val.as_array()) {
        if (!t.is_object()) continue;
        // Convert Anthropic-style {name, description, input_schema} into OpenAI function envelope cleanly
        if (t.has("input_schema") && !t.has("function")) {
            oss << "{\"type\":\"function\",\"function\":{\"name\":"
                << json_stringify(*t.get("name"));
            if (auto* d = t.get("description")) oss << ",\"description\":" << json_stringify(*d);
            if (auto* p = t.get("input_schema")) oss << ",\"parameters\":" << json_stringify(*p);
            oss << "}}\n";
        } else {
            oss << json_stringify(t) << "\n";
        }
    }
    oss << "</tools>\n\n"
        << "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
        << "<tool_call>\n"
        << "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
        << "</tool_call>";

    if (tool_choice && tool_choice->is_string() && tool_choice->as_str() == "required") {
        oss << "\nYou MUST invoke at least one tool using <tool_call>...</tool_call>.";
    } else if (tool_choice && tool_choice->is_object()) {
        std::string forced;
        if (auto* fn = tool_choice->get("function"); fn && fn->is_object()) {
            if (auto* nm = fn->get("name")) forced = nm->as_str();
        } else if (auto* nm = tool_choice->get("name")) {
            forced = nm->as_str();
        }
        if (!forced.empty()) {
            oss << "\nYou MUST call the function \"" << forced << "\" using <tool_call>...</tool_call>.";
        }
    }
    return oss.str();
}

bool parse_single_tool_call_body(const std::string& raw_body, ParsedToolCall& out) {
    std::string body = trim_ws(raw_body);
    if (body.empty()) return false;

    // Strip optional markdown code fences inside <tool_call>
    if (body.rfind("```", 0) == 0) {
        size_t nl = body.find('\n');
        if (nl != std::string::npos) body = body.substr(nl + 1);
        size_t end_f = body.rfind("```");
        if (end_f != std::string::npos) body = body.substr(0, end_f);
        body = trim_ws(body);
    }

    // Format A: Standard JSON {"name": "...", "arguments": {...}}
    if (!body.empty() && body[0] == '{') {
        JsonValue j;
        std::string jerr;
        if (parse_json(body, j, jerr) && j.is_object()) {
            const JsonValue* nm = j.get("name");
            if (nm && nm->is_string() && !nm->as_str().empty()) {
                out.name = nm->as_str();
                const JsonValue* args = j.get("arguments");
                if (!args) args = j.get("parameters");
                if (!args || args->is_null()) {
                    out.arguments_json = "{}";
                } else if (args->is_string()) {
                    // Already JSON-encoded string? Verify it parses as JSON, else wrap
                    JsonValue chk;
                    std::string cerr;
                    if (parse_json(args->as_str(), chk, cerr)) {
                        out.arguments_json = args->as_str();
                    } else {
                        out.arguments_json = "{}";
                    }
                } else {
                    out.arguments_json = json_stringify(*args);
                }
                out.id = "call_obs_" + std::to_string(g_call_seq.fetch_add(1, std::memory_order_relaxed));
                return true;
            }
        }
    }

    // Format B: Qwen3/Qwen4 XML <function=NAME><parameter=KEY>VAL</parameter>...</function>
    const size_t fn_pos = body.find("<function=");
    if (fn_pos != std::string::npos) {
        const size_t fn_gt = body.find('>', fn_pos + 10);
        if (fn_gt != std::string::npos) {
            out.name = trim_ws(body.substr(fn_pos + 10, fn_gt - (fn_pos + 10)));
            std::ostringstream args_oss;
            args_oss << "{";
            bool first = true;
            size_t cur = fn_gt + 1;
            while (true) {
                const size_t p_start = body.find("<parameter=", cur);
                if (p_start == std::string::npos) break;
                const size_t p_gt = body.find('>', p_start + 11);
                if (p_gt == std::string::npos) break;
                const std::string key = trim_ws(body.substr(p_start + 11, p_gt - (p_start + 11)));
                const size_t p_end = body.find("</parameter>", p_gt + 1);
                const std::string val_raw = (p_end == std::string::npos)
                    ? body.substr(p_gt + 1)
                    : body.substr(p_gt + 1, p_end - (p_gt + 1));
                std::string val = val_raw;
                if (!val.empty() && val.front() == '\n') val.erase(val.begin());
                if (!val.empty() && val.back() == '\n') val.pop_back();
                if (!first) args_oss << ",";
                first = false;
                args_oss << "\"" << json_escape(key) << "\":";
                // Preserve valid JSON numbers/booleans/objects/arrays, otherwise encode as string
                JsonValue pv;
                std::string perr;
                const std::string vt = trim_ws(val);
                if (!vt.empty() && (vt[0] == '{' || vt[0] == '[' || vt == "true" || vt == "false" || vt == "null") &&
                    parse_json(vt, pv, perr)) {
                    args_oss << json_stringify(pv);
                } else {
                    args_oss << "\"" << json_escape(val) << "\"";
                }
                if (p_end == std::string::npos) break;
                cur = p_end + 12;
            }
            args_oss << "}";
            if (!out.name.empty()) {
                out.arguments_json = args_oss.str();
                out.id = "call_obs_" + std::to_string(g_call_seq.fetch_add(1, std::memory_order_relaxed));
                return true;
            }
        }
    }
    return false;
}

void extract_tool_calls(const std::string& raw_text, std::string& clean_text, std::vector<ParsedToolCall>& calls) {
    clean_text.clear();
    calls.clear();
    static const std::string kOpen = "<tool_call>";
    static const std::string kClose = "</tool_call>";

    size_t pos = 0;
    while (pos < raw_text.size()) {
        const size_t open = raw_text.find(kOpen, pos);
        if (open == std::string::npos) {
            clean_text.append(raw_text, pos, std::string::npos);
            break;
        }
        clean_text.append(raw_text, pos, open - pos);
        const size_t body_start = open + kOpen.size();
        const size_t close = raw_text.find(kClose, body_start);
        const std::string body = (close == std::string::npos)
            ? raw_text.substr(body_start)
            : raw_text.substr(body_start, close - body_start);
        ParsedToolCall tc;
        if (parse_single_tool_call_body(body, tc)) {
            calls.push_back(std::move(tc));
        } else {
            // Keep unparseable text intact
            clean_text.append(raw_text, open, (close == std::string::npos) ? std::string::npos : (close + kClose.size() - open));
        }
        if (close == std::string::npos) break;
        pos = close + kClose.size();
    }
    if (!calls.empty()) {
        clean_text = trim_ws(clean_text);
    }
}

// ============================================================================
// Multimodal Prompt Builder (exact token-ID alignment for images & videos)
// ============================================================================
struct PromptPiece {
    bool is_image = false;
    bool is_video = false;
    bool is_audio = false;
    std::string text;
    EncodedImage encoded;
    uint64_t media_hash = 0;
};

// Flatten structured message content into text (used for system prompt & count_tokens)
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
            if (auto* inner = blk.get("content")) {
                out += "<tool_response>\n" + flatten_content(*inner) + "\n</tool_response>";
            }
        } else if (type == "tool_use") {
            const std::string nm = blk.get("name") ? blk.get("name")->as_str() : "tool";
            const std::string args = blk.get("input") ? json_stringify(*blk.get("input")) : "{}";
            out += "<tool_call>\n{\"name\":\"" + json_escape(nm) + "\",\"arguments\":" + args + "}\n</tool_call>";
        } else if (type == "image" || type == "image_url") {
            out += "[image]";
        } else if (type == "video_url") {
            out += "[video]";
        } else if (type == "input_audio" || type == "audio_url" || type == "audio") {
            out += "[audio]";
        } else if (auto* t = blk.get("text")) {
            out += t->as_str();
        }
    }
    return out;
}

bool append_content_pieces(
    const JsonValue& c,
    ObsidianEngine& engine,
    std::vector<PromptPiece>& out_pieces,
    double& total_media_ms,
    std::string& err,
    const std::atomic<bool>* cancel_flag = nullptr,
    bool no_stt_bridge = false)
{
    auto push_text = [&](const std::string& t) {
        if (t.empty()) return;
        if (!out_pieces.empty() && !out_pieces.back().is_image) {
            out_pieces.back().text += t;
        } else {
            PromptPiece pp;
            pp.is_image = false;
            pp.text = t;
            out_pieces.push_back(std::move(pp));
        }
    };

    if (c.is_string()) { push_text(c.as_str()); return true; }
    if (!c.is_array()) return true;

    for (const auto& blk : c.as_array()) {
        if (blk.is_string()) { push_text(blk.as_str()); continue; }
        if (!blk.is_object()) continue;
        const std::string type = blk.get("type") ? blk.get("type")->as_str() : "";
        if (type == "text") {
            if (auto* t = blk.get("text")) push_text(t->as_str());
        } else if (type == "tool_result") {
            if (auto* inner = blk.get("content")) {
                push_text("<tool_response>\n" + flatten_content(*inner) + "\n</tool_response>");
            }
        } else if (type == "tool_use") {
            const std::string nm = blk.get("name") ? blk.get("name")->as_str() : "tool";
            const std::string args = blk.get("input") ? json_stringify(*blk.get("input")) : "{}";
            push_text("<tool_call>\n{\"name\":\"" + json_escape(nm) + "\",\"arguments\":" + args + "}\n</tool_call>");
        } else if (type == "image_url" || type == "image") {
            std::string url;
            int max_pixels = 1048576; // ~1024 visual tokens (sharp 1344x768 on 16:9 screenshots!)
            if (auto* iu = blk.get("image_url")) {
                if (iu->is_string()) url = iu->as_str();
                else if (iu->is_object()) {
                    if (auto* u = iu->get("url")) url = u->as_str();
                    if (auto* d = iu->get("detail")) {
                        if (d->as_str() == "low") max_pixels = 262144;
                        else if (d->as_str() == "high") max_pixels = 2097152;
                    }
                }
            } else if (auto* src = blk.get("source"); src && src->is_object()) {
                if (auto* d = src->get("data")) url = d->as_str();
            }
            if (url.empty()) { push_text("[image]"); continue; }
            if (!engine.vision_active()) { push_text("[image]"); continue; }

            const uint64_t uhash = fnv1a_64(reinterpret_cast<const uint8_t*>(url.data()), url.size()) ^ (static_cast<uint64_t>(max_pixels) << 32);
            EncodedImage enc;
            if (engine.lookup_media_cache(uhash, enc)) {
                PromptPiece pp;
                pp.is_image = true;
                pp.encoded = std::move(enc);
                pp.media_hash = uhash;
                out_pieces.push_back(std::move(pp));
                continue;
            }
            std::vector<uint8_t> raw;
            if (!decode_data_uri(url, raw, err)) return false;
            RgbImage rgb;
            if (!decode_image_memory(raw.data(), raw.size(), rgb, err)) return false;
            double mms = 0.0;
            if (!engine.encode_image_rgb(rgb, uhash, enc, mms, err, max_pixels, cancel_flag)) return false;
            total_media_ms += mms;
            PromptPiece pp;
            pp.is_image = true;
            pp.encoded = std::move(enc);
            pp.media_hash = uhash;
            out_pieces.push_back(std::move(pp));
        } else if (type == "video_url" || type == "input_video" || type == "video") {
            std::string url;
            int max_frames = 4;
            float fps = 2.0f;
            const JsonValue* vu = blk.get("video_url");
            if (!vu) vu = blk.get("input_video");
            if (!vu) vu = blk.get("video");
            if (vu) {
                if (vu->is_string()) url = vu->as_str();
                else if (vu->is_object()) {
                    if (auto* u = vu->get("url")) url = u->as_str();
                    else if (auto* d = vu->get("data")) url = d->as_str();
                    if (auto* mf = vu->get("max_frames")) max_frames = static_cast<int>(mf->as_i64(4));
                    if (auto* fp = vu->get("fps")) fps = static_cast<float>(fp->as_f64(2.0));
                }
            }
            if (auto* mf = blk.get("max_frames")) max_frames = static_cast<int>(mf->as_i64(max_frames));
            if (auto* fp = blk.get("fps")) fps = static_cast<float>(fp->as_f64(fps));
            if (url.empty() || !engine.vision_active()) { push_text("[video]"); continue; }

            const uint64_t vhash = fnv1a_64(reinterpret_cast<const uint8_t*>(url.data()), url.size())
                                 ^ (static_cast<uint64_t>(max_frames) << 40)
                                 ^ (static_cast<uint64_t>(static_cast<int>(fps * 10.0f)) << 24)
                                 ^ 0x564944454FULL;
            EncodedImage enc;
            if (engine.lookup_media_cache(vhash, enc)) {
                PromptPiece pp;
                pp.is_image = true;
                pp.is_video = true;
                pp.encoded = std::move(enc);
                pp.media_hash = vhash;
                out_pieces.push_back(std::move(pp));
                continue;
            }
            std::vector<uint8_t> raw;
            if (!decode_data_uri(url, raw, err)) return false;
            std::vector<RgbImage> frames;
            if (!decode_video_frames_memory(raw.data(), raw.size(), max_frames, fps, frames, err)) return false;
            // Native temporal pair resolution: 2 pairs = 4 frames in 2 ViT passes (half tokens, 2x faster!)
            const int per_pair_max_pixels = (frames.size() >= 6) ? 262144 : 393216;
            double mms = 0.0;
            if (!engine.encode_video_frames(frames, vhash, enc, mms, err, per_pair_max_pixels, cancel_flag)) return false;
            total_media_ms += mms;
            PromptPiece pp;
            pp.is_image = true;
            pp.is_video = true;
            pp.encoded = std::move(enc);
            pp.media_hash = vhash;
            out_pieces.push_back(std::move(pp));
        } else if (type == "input_audio" || type == "audio_url" || type == "audio") {
            std::string raw_val;
            std::string fmt = "wav";
            if (type == "input_audio") {
                if (auto* ia = blk.get("input_audio")) {
                    if (ia->is_object()) {
                        if (auto* d = ia->get("data")) raw_val = d->as_str();
                        else if (auto* u = ia->get("url")) raw_val = u->as_str();
                        if (auto* f = ia->get("format")) fmt = f->as_str();
                    } else if (ia->is_string()) {
                        raw_val = ia->as_str();
                    }
                }
                if (raw_val.empty()) {
                    if (auto* d = blk.get("data")) raw_val = d->as_str();
                    if (auto* f = blk.get("format")) fmt = f->as_str();
                }
            } else {
                const JsonValue* au = blk.get("audio_url");
                if (!au) au = blk.get("audio");
                if (au) {
                    if (au->is_string()) raw_val = au->as_str();
                    else if (au->is_object()) {
                        if (auto* u = au->get("url")) raw_val = u->as_str();
                        else if (auto* d = au->get("data")) raw_val = d->as_str();
                        if (auto* f = au->get("format")) fmt = f->as_str();
                    }
                }
            }
            if (!raw_val.empty()) {
                if (raw_val.rfind("data:", 0) == 0) {
                    const size_t comma = raw_val.find(',');
                    if (comma != std::string::npos) {
                        std::string hl = raw_val.substr(0, comma);
                        for (char& c : hl) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
                        if (hl.find("mp3") != std::string::npos || hl.find("mpeg") != std::string::npos) fmt = "mp3";
                        else if (hl.find("m4a") != std::string::npos || hl.find("mp4") != std::string::npos) fmt = "m4a";
                        else if (hl.find("ogg") != std::string::npos) fmt = "ogg";
                        else if (hl.find("webm") != std::string::npos) fmt = "webm";
                        else if (hl.find("flac") != std::string::npos) fmt = "flac";
                        else if (hl.find("pcm") != std::string::npos) fmt = "pcm16";
                    }
                }
                if (engine.audio_active()) {
                    // Native GPU Audio Embeddings (Whisper-Large-V3-Turbo + Ultravox 0.6 -> Qwen4-35B-A3B-v3.1!)
                    const uint64_t ahash = fnv1a_64(reinterpret_cast<const uint8_t*>(raw_val.data()), raw_val.size()) ^ 0x415544494FULL;
                    EncodedImage enc;
                    if (engine.lookup_media_cache(ahash, enc)) {
                        PromptPiece pp;
                        pp.is_image = true;
                        pp.is_audio = true;
                        pp.encoded = std::move(enc);
                        pp.media_hash = ahash;
                        out_pieces.push_back(std::move(pp));
                        continue;
                    }
                    std::vector<uint8_t> ab;
                    std::string derr;
                    if (!decode_data_uri(raw_val, ab, derr)) {
                        err = "audio decode failed: " + derr;
                        return false;
                    }
                    std::vector<float> pcm16k;
                    if (!decode_audio_memory(ab.data(), ab.size(), fmt, pcm16k, derr)) {
                        err = "audio PCM decode failed: " + derr;
                        return false;
                    }
                    double ams = 0.0;
                    if (!engine.encode_audio(pcm16k, ahash, enc, ams, err, cancel_flag)) return false;
                    total_media_ms += ams;
                    PromptPiece pp;
                    pp.is_image = true;
                    pp.is_audio = true;
                    pp.encoded = std::move(enc);
                    pp.media_hash = ahash;
                    out_pieces.push_back(std::move(pp));
                } else {
                    if (no_stt_bridge) {
                        err = "native audio encoder not loaded (x_router_passthrough disables STT bridge)";
                        return false;
                    }
                    std::vector<uint8_t> ab;
                    std::string derr;
                    if (!decode_data_uri(raw_val, ab, derr)) {
                        err = "audio decode failed: " + derr;
                        return false;
                    }
                    std::string transcript;
                    double ams = 0.0;
                    std::string aerr;
                    if (!transcribe_audio_local(ab, fmt, transcript, ams, aerr)) {
                        err = aerr;
                        return false;
                    }
                    total_media_ms += ams;
                    push_text(transcript.empty() ? "\n[Audio transcript]: [silence]\n" : ("\n[Audio transcript]: " + transcript + "\n"));
                }
            }
        } else if (auto* t = blk.get("text")) {
            push_text(t->as_str());
        }
    }
    return true;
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

    std::string rem = raw.substr(hdr_end + 4);
    if (hdr.chunked) {
        body.clear();
        size_t cur = 0;
        auto ensure_bytes = [&](size_t need) -> bool {
            while (rem.size() < need) {
                int n = static_cast<int>(recv(fd, buf, sizeof(buf), 0));
                if (n <= 0) return false;
                rem.append(buf, static_cast<size_t>(n));
                if (rem.size() > max_body_bytes + 65536u) return false;
            }
            return true;
        };
        while (true) {
            size_t line_end = rem.find("\r\n", cur);
            while (line_end == std::string::npos) {
                int n = static_cast<int>(recv(fd, buf, sizeof(buf), 0));
                if (n <= 0) { err = "truncated chunked request"; return ReadStatus::BAD_REQUEST; }
                rem.append(buf, static_cast<size_t>(n));
                if (rem.size() > max_body_bytes + 65536u) { err = "chunked request too large"; return ReadStatus::PAYLOAD_TOO_LARGE; }
                line_end = rem.find("\r\n", cur);
            }
            std::string sz_hex = rem.substr(cur, line_end - cur);
            size_t semi = sz_hex.find(';');
            if (semi != std::string::npos) sz_hex.resize(semi);
            size_t chunk_len = static_cast<size_t>(std::strtoull(sz_hex.c_str(), nullptr, 16));
            cur = line_end + 2;
            if (chunk_len == 0) break;
            if (body.size() + chunk_len > max_body_bytes) {
                err = "chunked request body exceeds max_body_bytes";
                return ReadStatus::PAYLOAD_TOO_LARGE;
            }
            if (!ensure_bytes(cur + chunk_len + 2)) {
                err = "truncated chunked body";
                return ReadStatus::BAD_REQUEST;
            }
            body.append(rem, cur, chunk_len);
            cur += chunk_len + 2;
        }
        return ReadStatus::OK;
    }

    body = std::move(rem);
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


struct TextTokCacheEntry {
    uint64_t hash = 0;
    size_t len = 0;
    std::string text;
    std::vector<int32_t> ids;
};

static std::vector<int32_t> cached_encode_text(const BpeTokenizer& tok, const std::string& text) {
    if (text.size() < 64) {
        return tok.encode(text, true);
    }
    static std::mutex g_tok_mu;
    static std::deque<TextTokCacheEntry> g_tok_cache;
    const uint64_t h = fnv1a_64(reinterpret_cast<const uint8_t*>(text.data()), text.size());
    {
        std::lock_guard<std::mutex> lk(g_tok_mu);
        for (const auto& e : g_tok_cache) {
            if (e.hash == h && e.len == text.size() && e.text == text) {
                return e.ids;
            }
        }
    }
    auto ids = tok.encode(text, true);
    {
        std::lock_guard<std::mutex> lk(g_tok_mu);
        if (g_tok_cache.size() >= 128) g_tok_cache.pop_front();
        g_tok_cache.push_back({h, text.size(), text, ids});
    }
    return ids;
}

static void maybe_persist_sys_prompt(const std::string& path, const std::string& sys) {
    if (path.empty() || sys.size() < 4096) return;
    static std::mutex g_sys_mu;
    static uint64_t g_last_hash = 0;
    const uint64_t h = fnv1a_64(reinterpret_cast<const uint8_t*>(sys.data()), sys.size());
    {
        std::lock_guard<std::mutex> lk(g_sys_mu);
        if (h == g_last_hash) return;
        g_last_hash = h;
    }
    std::string tmp = path + ".tmp";
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (ofs) {
        ofs.write(sys.data(), static_cast<std::streamsize>(sys.size()));
        ofs.close();
        std::rename(tmp.c_str(), path.c_str());
    }
}

void handle_client(sock_t cli, ObsidianEngine& engine, const ServerConfig& cfg) {
    struct ConnGuard {
        sock_t s;
        ~ConnGuard() {
            close_sock(s);
            g_active_conns.fetch_sub(1, std::memory_order_relaxed);
        }
    } guard{cli};

    set_socket_timeouts(cli, 60, 600);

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
        const std::string j = "{\"status\":\"ok\",\"ready\":true,\"engine\":\"obsidian\",\"version\":\"0.13.0\",\"backend\":\""
            + json_escape(engine.backend().name()) + "\",\"dflash2\":" + (engine.dflash2_active() ? "true" : "false")
            + ",\"dflash2_gpu\":" + (engine.dflash2_on_gpu() ? "true" : "false")
            + ",\"vision\":" + (engine.vision_active() ? "true" : "false")
            + ",\"vision_gpu\":" + (engine.vision_on_gpu() ? "true" : "false")
            + ",\"audio\":" + (engine.audio_active() ? "true" : "false") + ",\"audio_gpu\":" + (engine.audio_on_gpu() ? "true" : "false")
            + ",\"tools\":true"
            + ",\"slots\":" + std::to_string(m.num_slots)
            + ",\"active_requests\":" + std::to_string(m.active_requests)
            + ",\"plan\":\"" + json_escape(engine.plan().summary()) + "\"}";
        send_json_resp(cli, 200, "OK", j);
        return;
    }

    if (path == "/props") {
        const auto m = engine.metrics();
        std::ostringstream o;
        o << "{\"model_alias\":\"" << json_escape(cfg.served_model)
          << "\",\"default_generation_settings\":{\"n_ctx\":" << engine.plan().max_ctx
          << "},\"total_slots\":" << m.num_slots
          << ",\"modalities\":{\"vision\":" << (engine.vision_active() ? "true" : "false")
          << ",\"video\":" << (engine.vision_active() ? "true" : "false")
          << ",\"audio\":" << (engine.audio_active() ? "true" : "false")
          << "}}";
        send_json_resp(cli, 200, "OK", o.str());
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
        o << "{\"engine\":\"obsidian\",\"version\":\"0.13.0\",\"backend\":\"" << json_escape(engine.backend().name())
          << "\",\"dflash2\":" << (engine.dflash2_active() ? "true" : "false")
          << ",\"dflash2_gpu\":" << (engine.dflash2_on_gpu() ? "true" : "false")
          << ",\"vision\":" << (engine.vision_active() ? "true" : "false")
          << ",\"vision_gpu\":" << (engine.vision_on_gpu() ? "true" : "false")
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
        std::ostringstream o;
        o << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(cfg.served_model)
          << "\",\"object\":\"model\",\"owned_by\":\"obsidian\",\"context_length\":" << engine.plan().max_ctx
          << ",\"capabilities\":{\"tools\":true,\"vision\":" << (engine.vision_active() ? "true" : "false")
          << ",\"video\":" << (engine.vision_active() ? "true" : "false")
          << ",\"audio\":" << (engine.audio_active() ? "true" : "false") << "}}]}";
        send_json_resp(cli, 200, "OK", o.str());
        return;
    }

    if (method == "POST" && path == "/v1/audio/transcriptions") {
        const int aport = local_audio_port();
        if (aport <= 0) {
            send_json_resp(cli, 503, "Service Unavailable", "{\"error\":{\"message\":\"local audio engine disabled\"}}");
            return;
        }
        int status = 502;
        std::string resp_body, aerr;
        const std::string ctype = hdr.content_type.empty() ? "multipart/form-data" : hdr.content_type;
        if (!proxy_http_post_local(aport, "/v1/audio/transcriptions", ctype, body.data(), body.size(), status, resp_body, aerr)) {
            send_json_resp(cli, 502, "Bad Gateway", "{\"error\":{\"message\":\"" + json_escape(aerr) + "\"}}");
            return;
        }
        send_json_resp(cli, status, status == 200 ? "OK" : "Error", resp_body);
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
        if (auto* tools = req.get("tools")) sys += format_tools_system_block(*tools, req.get("tool_choice"));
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

        const bool has_tools = (req.get("tools") && req.get("tools")->is_array() && !req.get("tools")->as_array().empty());
        std::string sys = req.get("system") ? flatten_content(*req.get("system")) : "";

        // 20 ms peer-close detector across image encoding, prefill, and decode so cancelled partials free slots immediately
        std::atomic<bool> req_active{true};
        std::atomic<bool> prefill_hb_enabled{false};
        std::atomic<bool> client_disconnected{false};
        std::mutex sock_mu;
        auto safe_send = [&](const std::string& s) -> bool {
            std::lock_guard<std::mutex> slk(sock_mu);
            return send_str(cli, s);
        };
        std::thread disconnect_watcher([&]() {
            int hb_ticks = 0;
            while (req_active.load(std::memory_order_relaxed) &&
                   !g_shutdown_requested.load(std::memory_order_relaxed)) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                if (!req_active.load(std::memory_order_relaxed)) break;
                if (peer_socket_closed(cli)) {
                    client_disconnected.store(true, std::memory_order_relaxed);
                    break;
                }
                if (prefill_hb_enabled.load(std::memory_order_relaxed)) {
                    if (++hb_ticks >= 100) { // every 2.0s during long prefills
                        hb_ticks = 0;
                        if (!safe_send(": keepalive\n\n")) {
                            client_disconnected.store(true, std::memory_order_relaxed);
                            break;
                        }
                    }
                } else {
                    hb_ticks = 0;
                }
            }
        });
        struct WatcherGuard {
            std::atomic<bool>& active;
            std::atomic<bool>& hb;
            std::thread& th;
            ~WatcherGuard() {
                hb.store(false, std::memory_order_relaxed);
                active.store(false, std::memory_order_relaxed);
                if (th.joinable()) th.join();
            }
        } watcher_guard{req_active, prefill_hb_enabled, disconnect_watcher};

        // Build structured turns preserving exact multimodal media positions + OpenAI tool calls/responses
        struct Turn {
            std::string role;
            std::vector<PromptPiece> pieces;
        };
        std::vector<Turn> turns;
        double total_media_ms = 0.0;
        std::string merr;

        if (auto* ma = req.get("messages")) {
            for (const auto& m : ma->as_array()) {
                if (!m.is_object()) continue;
                std::string role = m.get("role") ? m.get("role")->as_str() : "user";
                if (role == "system" || role == "developer") {
                    std::string stext = m.get("content") ? flatten_content(*m.get("content")) : "";
                    if (!stext.empty()) {
                        if (!sys.empty()) sys += "\n";
                        sys += stext;
                    }
                    continue;
                }

                if (role == "tool") {
                    // Qwen native tool response format: grouped under user turn in <tool_response> tags
                    std::string tcontent = m.get("content") ? flatten_content(*m.get("content")) : "";
                    std::string wrapped = "<tool_response>\n" + tcontent + "\n</tool_response>";
                    if (!turns.empty() && turns.back().role == "user" && !turns.back().pieces.empty() &&
                        !turns.back().pieces.back().is_image &&
                        turns.back().pieces.back().text.find("<tool_response>") != std::string::npos) {
                        turns.back().pieces.back().text += "\n" + wrapped;
                    } else {
                        Turn tr;
                        tr.role = "user";
                        PromptPiece pp;
                        pp.is_image = false;
                        pp.text = std::move(wrapped);
                        tr.pieces.push_back(std::move(pp));
                        turns.push_back(std::move(tr));
                    }
                    continue;
                }

                Turn tr;
                tr.role = role;
                if (auto* c = m.get("content")) {
                    const bool no_stt = (req.get("x_router_passthrough") && req.get("x_router_passthrough")->as_bool(false));
                    if (!append_content_pieces(*c, engine, tr.pieces, total_media_ms, merr, &client_disconnected, no_stt)) {
                        if (client_disconnected.load(std::memory_order_relaxed)) return;
                        send_json_resp(cli, 400, "Bad Request", "{\"error\":{\"message\":\"" + json_escape(merr) + "\"}}");
                        return;
                    }
                }
                // Reconstruct OpenAI assistant tool_calls into exact Qwen <tool_call> tags for multi-turn prefix reuse
                if (role == "assistant") {
                    if (auto* tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
                        std::string tc_text;
                        for (const auto& tc : tcs->as_array()) {
                            if (!tc.is_object()) continue;
                            const JsonValue* fn = tc.get("function");
                            if (!fn || !fn->is_object()) continue;
                            const std::string fname = fn->get("name") ? fn->get("name")->as_str() : "";
                            std::string fargs = "{}";
                            if (auto* fa = fn->get("arguments")) {
                                if (fa->is_string() && !fa->as_str().empty()) fargs = fa->as_str();
                                else if (!fa->is_null()) fargs = json_stringify(*fa);
                            }
                            if (!tc_text.empty()) tc_text += "\n";
                            tc_text += "<tool_call>\n{\"name\":\"" + json_escape(fname) + "\",\"arguments\":" + fargs + "}\n</tool_call>";
                        }
                        if (!tc_text.empty()) {
                            if (!tr.pieces.empty() && !tr.pieces.back().is_image) {
                                if (!tr.pieces.back().text.empty()) tr.pieces.back().text += "\n";
                                tr.pieces.back().text += tc_text;
                            } else {
                                PromptPiece pp;
                                pp.is_image = false;
                                pp.text = std::move(tc_text);
                                tr.pieces.push_back(std::move(pp));
                            }
                        }
                    }
                }
                turns.push_back(std::move(tr));
            }
        }

        if (has_tools) {
            sys += format_tools_system_block(*req.get("tools"), req.get("tool_choice"));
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

        bool has_native_audio = false;
        for (const auto& tr : turns) {
            for (const auto& p : tr.pieces) {
                if (p.is_audio) { has_native_audio = true; break; }
            }
            if (has_native_audio) break;
        }
        bool think = has_native_audio ? false : cfg.enable_thinking;
        if (auto* et = req.get("enable_thinking")) think = et->as_bool(think);
        if (auto* re = req.get("reasoning_effort")) {
            const std::string eff = re->as_str();
            if (eff == "none") { think = false; sp.thinking_budget = 0; }
            else if (eff == "low") { think = true; sp.thinking_budget = 256; }
            else if (eff == "medium") { think = true; sp.thinking_budget = 512; }
            else if (eff == "high") { think = true; sp.thinking_budget = 2048; }
            else { think = true; }
        }
        if (auto* ctk = req.get("chat_template_kwargs"); ctk && ctk->is_object()) {
            if (auto* et = ctk->get("enable_thinking")) think = et->as_bool(think);
        }
        const bool stream = req.get("stream") && req.get("stream")->as_bool(false);
        bool include_usage = false;
        if (auto* so = req.get("stream_options"); so && so->is_object()) {
            if (auto* iu = so->get("include_usage")) include_usage = iu->as_bool(false);
        }

        // Tokenize prompt with exact token-position alignment for any visual spans
        const auto& tok = engine.tokenizer();
        const auto vis_start_ids = tok.encode("<|vision_start|>", true);
        const auto vis_end_ids   = tok.encode("<|vision_end|>", true);
        const auto img_pad_ids   = tok.encode("<|image_pad|>", true);
        const auto vid_pad_ids   = tok.encode("<|video_pad|>", true);
        const int32_t vis_start_id = vis_start_ids.empty() ? 248053 : vis_start_ids[0];
        const int32_t vis_end_id   = vis_end_ids.empty()   ? 248054 : vis_end_ids[0];
        const int32_t img_pad_id   = img_pad_ids.empty()   ? 248056 : img_pad_ids[0];
        const int32_t vid_pad_id   = vid_pad_ids.empty()   ? 248057 : vid_pad_ids[0];

        std::vector<int32_t> ids;
        std::vector<VisualEmbedSpan> visual_spans;
        auto append_text_tokens = [&](const std::string& s) {
            if (s.empty()) return;
            auto seg = cached_encode_text(tok, s);
            ids.insert(ids.end(), seg.begin(), seg.end());
        };

        if (!sys.empty()) {
            maybe_persist_sys_prompt(cfg.sys_cache_file, sys);
            append_text_tokens("<|im_start|>system\n" + sys + "<|im_end|>\n");
        }
        for (const auto& tr : turns) {
            append_text_tokens("<|im_start|>" + tr.role + "\n");
            for (const auto& p : tr.pieces) {
                if (!p.is_image) {
                    append_text_tokens(p.text);
                } else if (p.is_audio) {
                    VisualEmbedSpan span;
                    span.token_pos  = static_cast<int>(ids.size());
                    span.n_tokens   = p.encoded.n_tokens;
                    span.merge_w    = 0;
                    span.merge_h    = 0;
                    span.n_temporal = 1;
                    span.embeddings = p.encoded.embeddings.data();
                    span.media_hash = p.media_hash;
                    visual_spans.push_back(span);
                    ids.insert(ids.end(), static_cast<size_t>(p.encoded.n_tokens), engine.audio_ple_id());
                } else {
                    ids.push_back(vis_start_id);
                    VisualEmbedSpan span;
                    span.token_pos  = static_cast<int>(ids.size());
                    span.n_tokens   = p.encoded.n_tokens;
                    span.merge_w    = p.encoded.merge_w;
                    span.merge_h    = p.encoded.merge_h;
                    span.n_temporal = std::max(1, p.encoded.n_temporal);
                    span.embeddings = p.encoded.embeddings.data();
                    span.media_hash = p.media_hash;
                    visual_spans.push_back(span);
                    ids.insert(ids.end(), static_cast<size_t>(p.encoded.n_tokens), p.is_video ? vid_pad_id : img_pad_id);
                    ids.push_back(vis_end_id);
                }
            }
            append_text_tokens("<|im_end|>\n");
        }
        append_text_tokens(think ? "<|im_start|>assistant\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n");

        if (static_cast<int>(ids.size()) >= engine.plan().max_ctx) {
            send_json_resp(cli, 400, "Bad Request",
                           "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"prompt (" + std::to_string(ids.size())
                           + " tokens) exceeds context window (" + std::to_string(engine.plan().max_ctx) + ")\"}}");
            return;
        }

        const int64_t created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const std::string cmpl_id = "chatcmpl-obs-" + std::to_string(g_call_seq.fetch_add(1, std::memory_order_relaxed));

        const auto ends_with = [](const std::string& s, const std::string& suf) -> bool {
            return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
        };
        const bool is_aside = ends_with(hdr.session_id, "-aside") || (sp.max_tokens <= 8 && visual_spans.empty() && ids.size() < 1024);
        if (client_disconnected.load(std::memory_order_relaxed)) return;

        GenerateResult res;
        std::string gerr;

        if (stream) {
            send_sse_headers(cli);
            // Side-lane and short requests send zero SSE comment overhead so token 1 hits the wire immediately;
            // long prefills still emit 2s keepalives via disconnect_watcher once prefill_hb_enabled is true.
            if (!is_aside) {
                prefill_hb_enabled.store(true, std::memory_order_relaxed);
            }

            int block_idx = 0;
            bool block_open = false;
            bool in_think = false;
            bool sent_role = false;
            bool in_tool_call = false;
            std::string pending_buf;
            std::string tool_buf;
            int emitted_tool_calls = 0;

            if (is_anthropic) {
                safe_send(
                    "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_obsidian\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
                    + json_escape(cfg.served_model) + "\",\"content\":[],\"usage\":{\"input_tokens\":"
                    + std::to_string(ids.size()) + ",\"output_tokens\":0}}}\n\n");
            }
            auto ensure_block = [&](const char* kind) {
                if (!is_anthropic || block_open) return;
                if (std::strcmp(kind, "thinking") == 0) {
                    safe_send(
                        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":"
                        + std::to_string(block_idx) + ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n");
                } else {
                    safe_send(
                        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":"
                        + std::to_string(block_idx) + ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n");
                }
                block_open = true;
            };
            auto close_block = [&]() {
                if (!is_anthropic || !block_open) return;
                safe_send(
                    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":"
                    + std::to_string(block_idx) + "}\n\n");
                block_open = false;
                block_idx++;
            };
            auto send_openai_delta = [&](const std::string& delta_fields) -> bool {
                std::ostringstream o;
                o << "data: {\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                  << created_ts << ",\"model\":\"" << json_escape(cfg.served_model)
                  << "\",\"choices\":[{\"index\":0,\"delta\":{";
                if (!sent_role) {
                    o << "\"role\":\"assistant\"";
                    if (!delta_fields.empty()) o << ",";
                    sent_role = true;
                }
                o << delta_fields << "},\"finish_reason\":null}]}\n\n";
                return safe_send(o.str());
            };
            auto emit_visible_text = [&](const std::string& txt) -> bool {
                if (txt.empty()) return true;
                if (is_anthropic) {
                    ensure_block("text");
                    return safe_send(
                        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":"
                        + std::to_string(block_idx) + ",\"delta\":{\"type\":\"text_delta\",\"text\":\""
                        + json_escape(txt) + "\"}}\n\n");
                }
                return send_openai_delta("\"content\":\"" + json_escape(txt) + "\"");
            };
            auto emit_tool_call_sse = [&](const ParsedToolCall& tc) -> bool {
                if (is_anthropic) {
                    close_block();
                    std::ostringstream o;
                    o << "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":"
                      << block_idx << ",\"content_block\":{\"type\":\"tool_use\",\"id\":\""
                      << json_escape(tc.id) << "\",\"name\":\"" << json_escape(tc.name) << "\",\"input\":{}}}\n\n"
                      << "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":"
                      << block_idx << ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\""
                      << json_escape(tc.arguments_json) << "\"}}\n\n"
                      << "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":"
                      << block_idx << "}\n\n";
                    block_idx++;
                    emitted_tool_calls++;
                    return safe_send(o.str());
                }
                const int idx = emitted_tool_calls++;
                std::ostringstream d;
                d << "\"tool_calls\":[{\"index\":" << idx << ",\"id\":\"" << json_escape(tc.id)
                  << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_escape(tc.name)
                  << "\",\"arguments\":\"" << json_escape(tc.arguments_json) << "\"}}]";
                return send_openai_delta(d.str());
            };

            static const std::string kOpenTag = "<tool_call>";
            static const std::string kCloseTag = "</tool_call>";
            std::string think_utf8_buf;

            auto emit_think_text = [&](const std::string& t) -> bool {
                if (t.empty()) return true;
                const std::string clean = sanitize_utf8(t);
                if (is_anthropic) {
                    ensure_block("thinking");
                    return safe_send(
                        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":"
                        + std::to_string(block_idx) + ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\""
                        + json_escape(clean) + "\"}}\n\n");
                }
                return send_openai_delta("\"reasoning_content\":\"" + json_escape(clean) + "\"");
            };

            const bool ok = engine.generate_multimodal(ids, visual_spans, sp, [&](int32_t, const std::string& piece) -> bool {
                prefill_hb_enabled.store(false, std::memory_order_relaxed);
                if (g_shutdown_requested.load(std::memory_order_relaxed) ||
                    client_disconnected.load(std::memory_order_relaxed)) return false;
                if (piece == "<think>") {
                    in_think = true;
                    ensure_block("thinking");
                    return true;
                }
                if (piece == "</think>") {
                    if (!think_utf8_buf.empty()) {
                        if (!emit_think_text(think_utf8_buf)) return false;
                        think_utf8_buf.clear();
                    }
                    in_think = false;
                    close_block();
                    return true;
                }
                if (in_think) {
                    think_utf8_buf += piece;
                    const size_t safe_n = utf8_complete_prefix_len(think_utf8_buf);
                    if (safe_n > 0) {
                        if (!emit_think_text(think_utf8_buf.substr(0, safe_n))) return false;
                        think_utf8_buf.erase(0, safe_n);
                    }
                    return true;
                }

                // Zero-buffer fast path when no tools are defined: stream every complete UTF-8 token immediately!
                if (!has_tools) {
                    pending_buf += piece;
                    const size_t safe_n = utf8_complete_prefix_len(pending_buf);
                    if (safe_n > 0) {
                        if (!emit_visible_text(sanitize_utf8(pending_buf.substr(0, safe_n)))) return false;
                        pending_buf.erase(0, safe_n);
                    }
                    return true;
                }

                // Intercept <tool_call>...</tool_call> cleanly even if split across tokens
                if (!in_tool_call) {
                    pending_buf += piece;
                    while (true) {
                        const size_t open = pending_buf.find(kOpenTag);
                        if (open != std::string::npos) {
                            if (open > 0) {
                                if (!emit_visible_text(sanitize_utf8(pending_buf.substr(0, open)))) return false;
                            }
                            tool_buf = pending_buf.substr(open + kOpenTag.size());
                            pending_buf.clear();
                            in_tool_call = true;
                            const size_t close = tool_buf.find(kCloseTag);
                            if (close != std::string::npos) {
                                ParsedToolCall tc;
                                if (parse_single_tool_call_body(tool_buf.substr(0, close), tc)) {
                                    if (!emit_tool_call_sse(tc)) return false;
                                }
                                pending_buf = tool_buf.substr(close + kCloseTag.size());
                                tool_buf.clear();
                                in_tool_call = false;
                                continue;
                            }
                            break;
                        }
                        // Hold back any trailing prefix that could start "<tool_call>" OR incomplete UTF-8 char
                        size_t hold = 0;
                        const size_t max_check = std::min(pending_buf.size(), kOpenTag.size() - 1);
                        for (size_t k = max_check; k >= 1; --k) {
                            if (pending_buf.compare(pending_buf.size() - k, k, kOpenTag, 0, k) == 0) {
                                hold = k;
                                break;
                            }
                        }
                        size_t flush_n = pending_buf.size() - hold;
                        if (flush_n > 0 && hold == 0) {
                            flush_n = utf8_complete_prefix_len(pending_buf);
                        }
                        if (flush_n > 0) {
                            if (!emit_visible_text(sanitize_utf8(pending_buf.substr(0, flush_n)))) return false;
                            pending_buf.erase(0, flush_n);
                        }
                        break;
                    }
                    return true;
                } else {
                    tool_buf += piece;
                    while (in_tool_call) {
                        const size_t close = tool_buf.find(kCloseTag);
                        if (close == std::string::npos) break;
                        ParsedToolCall tc;
                        if (parse_single_tool_call_body(tool_buf.substr(0, close), tc)) {
                            if (!emit_tool_call_sse(tc)) return false;
                        }
                        std::string rest = tool_buf.substr(close + kCloseTag.size());
                        tool_buf.clear();
                        in_tool_call = false;
                        if (!rest.empty()) {
                            pending_buf += rest;
                            const size_t next_open = pending_buf.find(kOpenTag);
                            if (next_open != std::string::npos) {
                                if (next_open > 0) {
                                    if (!emit_visible_text(sanitize_utf8(pending_buf.substr(0, next_open)))) return false;
                                }
                                tool_buf = pending_buf.substr(next_open + kOpenTag.size());
                                pending_buf.clear();
                                in_tool_call = true;
                            }
                        }
                    }
                    return true;
                }
            }, res, gerr, &client_disconnected, hdr.session_id, is_aside);

            prefill_hb_enabled.store(false, std::memory_order_relaxed);
            req_active.store(false, std::memory_order_relaxed);
            if (disconnect_watcher.joinable()) disconnect_watcher.join();

            if (client_disconnected.load(std::memory_order_relaxed)) {
                return;
            }

            if (!ok) {
                if (is_anthropic) {
                    safe_send("event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"api_error\",\"message\":\""
                        + json_escape(gerr) + "\"}}\n\n");
                } else {
                    safe_send("data: {\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}\n\ndata: [DONE]\n\n");
                }
                return;
            }

            // Flush any held partial text, thinking carry buffer, or unclosed trailing tool_call
            if (!think_utf8_buf.empty()) {
                emit_think_text(think_utf8_buf);
                think_utf8_buf.clear();
            }
            if (in_tool_call && !tool_buf.empty()) {
                ParsedToolCall tc;
                if (parse_single_tool_call_body(tool_buf, tc)) {
                    emit_tool_call_sse(tc);
                } else {
                    emit_visible_text(sanitize_utf8(kOpenTag + tool_buf));
                }
            } else if (!pending_buf.empty()) {
                emit_visible_text(sanitize_utf8(pending_buf));
            }

            if (is_anthropic) {
                close_block();
                const std::string a_stop = (emitted_tool_calls > 0) ? "tool_use" : res.stop_reason;
                send_str(cli, "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\""
                    + a_stop + "\"},\"usage\":{\"output_tokens\":" + std::to_string(res.generated_tokens) + "}}\n\n");
                send_str(cli, "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
            } else {
                const std::string fin = map_openai_finish_reason(res.stop_reason, emitted_tool_calls > 0);
                std::ostringstream end_chunk;
                end_chunk << "data: {\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                          << created_ts << ",\"model\":\"" << json_escape(cfg.served_model)
                          << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << fin << "\"}]}\n\n";
                if (include_usage) {
                    end_chunk << "data: {\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                              << created_ts << ",\"model\":\"" << json_escape(cfg.served_model)
                              << "\",\"choices\":[],\"usage\":{\"prompt_tokens\":" << res.prompt_tokens
                              << ",\"completion_tokens\":" << res.generated_tokens
                              << ",\"total_tokens\":" << (res.prompt_tokens + res.generated_tokens)
                              << ",\"prompt_tokens_details\":{\"cached_tokens\":" << res.cached_tokens << "}}}\n\n";
                }
                end_chunk << "data: [DONE]\n\n";
                send_str(cli, end_chunk.str());
            }
            return;
        }

        if (!engine.generate_multimodal(ids, visual_spans, sp, nullptr, res, gerr, &client_disconnected, hdr.session_id, is_aside)) {
            if (client_disconnected.load(std::memory_order_relaxed)) return;
            send_json_resp(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(gerr) + "\"}}");
            return;
        }
        req_active.store(false, std::memory_order_relaxed);
        if (disconnect_watcher.joinable()) disconnect_watcher.join();

        std::string clean_text;
        std::vector<ParsedToolCall> tool_calls;
        extract_tool_calls(res.text, clean_text, tool_calls);

        if (is_anthropic) {
            std::ostringstream o;
            o << "{\"id\":\"msg_obsidian\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
              << json_escape(cfg.served_model) << "\",\"content\":[";
            bool need_comma = false;
            if (!res.thinking.empty()) {
                o << "{\"type\":\"thinking\",\"thinking\":\"" << json_escape(res.thinking) << "\",\"signature\":\"\"}";
                need_comma = true;
            }
            if (!clean_text.empty() || (tool_calls.empty() && !need_comma)) {
                if (need_comma) o << ",";
                o << "{\"type\":\"text\",\"text\":\"" << json_escape(clean_text) << "\"}";
                need_comma = true;
            }
            for (const auto& tc : tool_calls) {
                if (need_comma) o << ",";
                o << "{\"type\":\"tool_use\",\"id\":\"" << json_escape(tc.id)
                  << "\",\"name\":\"" << json_escape(tc.name)
                  << "\",\"input\":" << tc.arguments_json << "}";
                need_comma = true;
            }
            const std::string a_stop = !tool_calls.empty() ? "tool_use" : res.stop_reason;
            o << "],\"stop_reason\":\"" << a_stop
              << "\",\"usage\":{\"input_tokens\":" << res.prompt_tokens
              << ",\"output_tokens\":" << res.generated_tokens << "}}";
            send_json_resp(cli, 200, "OK", o.str());
        } else {
            const double tps = res.decode_ms > 0.0 ? (res.generated_tokens * 1000.0 / res.decode_ms) : 0.0;
            const double pps = res.prefill_ms > 0.0 ? (res.prompt_tokens * 1000.0 / res.prefill_ms) : 0.0;
            std::ostringstream o;
            o << "{\"id\":\"" << cmpl_id << "\",\"object\":\"chat.completion\",\"created\":" << created_ts
              << ",\"model\":\"" << json_escape(cfg.served_model)
              << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":";
            if (!tool_calls.empty() && clean_text.empty()) {
                o << "null";
            } else {
                o << "\"" << json_escape(clean_text) << "\"";
            }
            if (!res.thinking.empty()) {
                o << ",\"reasoning_content\":\"" << json_escape(res.thinking) << "\"";
            }
            if (!tool_calls.empty()) {
                o << ",\"tool_calls\":[";
                for (size_t i = 0; i < tool_calls.size(); ++i) {
                    if (i > 0) o << ",";
                    o << "{\"id\":\"" << json_escape(tool_calls[i].id)
                      << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_escape(tool_calls[i].name)
                      << "\",\"arguments\":\"" << json_escape(tool_calls[i].arguments_json) << "\"}}";
                }
                o << "]";
            }
            o << "},\"finish_reason\":\"" << map_openai_finish_reason(res.stop_reason, !tool_calls.empty())
              << "\"}],\"usage\":{\"prompt_tokens\":" << res.prompt_tokens
              << ",\"completion_tokens\":" << res.generated_tokens
              << ",\"total_tokens\":" << (res.prompt_tokens + res.generated_tokens)
              << ",\"prompt_tokens_details\":{\"cached_tokens\":" << res.cached_tokens << "}}"
              << ",\"timings\":{\"prompt_n\":" << (res.prompt_tokens - res.cached_tokens)
              << ",\"prompt_ms\":" << res.prefill_ms
              << ",\"prompt_per_second\":" << pps
              << ",\"predicted_n\":" << res.generated_tokens
              << ",\"predicted_ms\":" << res.decode_ms
              << ",\"predicted_per_second\":" << tps
              << ",\"media_ms\":" << total_media_ms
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
        } else if (key == "content-type") {
            out.content_type = trim_ws(val);
        } else if (key == "x-session-id") {
            out.session_id = trim_ws(val);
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

    std::printf("[obsidian] Listening on http://%s:%d  (backend=%s, model=%s, dflash2=%s, vision=%s, tools=on, slots=%d)\n",
                bind_ip.c_str(), cfg.port, engine.backend().name().c_str(),
                cfg.served_model.c_str(), engine.dflash2_active() ? "on" : "off",
                engine.vision_active() ? (engine.vision_on_gpu() ? "gpu" : "cpu") : "off",
                engine.metrics().num_slots);
    std::fflush(stdout);

    const int max_conns = std::max(4, cfg.max_connections);

    while (!g_shutdown_requested.load(std::memory_order_relaxed)) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv, &rfds);
        timeval tv{0, 250000};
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

    for (int i = 0; i < 40 && g_active_conns.load(std::memory_order_relaxed) > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return true;
}

} // namespace obsidian
