#include "obsidian/basalt_format.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace obsidian {

// ============================================================================
// Minimal zero-dependency JSON parser
// ============================================================================
namespace {

const std::string kEmptyStr;
const JsonValue::Array kEmptyArr;
const JsonValue::Object kEmptyObj;

struct JsonParser {
    const char* p;
    const char* end;
    std::string err;
    int depth = 0;
    static constexpr int kMaxDepth = 64;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_val(JsonValue& out) {
        if (depth >= kMaxDepth) { err = "json nesting depth exceeded"; return false; }
        skip_ws();
        if (p >= end) { err = "unexpected EOF"; return false; }
        char c = *p;
        if (c == '{') { ++depth; bool ok = parse_obj(out); --depth; return ok; }
        if (c == '[') { ++depth; bool ok = parse_arr(out); --depth; return ok; }
        if (c == '"') {
            std::string s;
            if (!parse_str(s)) return false;
            out.data = std::move(s);
            return true;
        }
        if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4; out.data = true; return true;
        }
        if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5; out.data = false; return true;
        }
        if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4; out.data = nullptr; return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_num(out);
        err = std::string("unexpected char '") + c + "'";
        return false;
    }

    static void append_utf8(std::string& s, uint32_t cp) {
        if (cp <= 0x7Fu) {
            s.push_back(static_cast<char>(cp));
        } else if (cp <= 0x7FFu) {
            s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0xFFFFu) {
            s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            s.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (end - p < 4) { err = "truncated \\u escape"; return false; }
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char h = *p++;
            v <<= 4;
            if (h >= '0' && h <= '9') v |= static_cast<uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') v |= static_cast<uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') v |= static_cast<uint32_t>(h - 'A' + 10);
            else { err = "bad hex digit"; return false; }
        }
        out = v;
        return true;
    }

    bool parse_str(std::string& s) {
        if (p >= end || *p != '"') { err = "expected '\"'"; return false; }
        ++p;
        s.clear();
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) { err = "truncated escape"; return false; }
                char e = *p++;
                switch (e) {
                    case '"':  s.push_back('"');  break;
                    case '\\': s.push_back('\\'); break;
                    case '/':  s.push_back('/');  break;
                    case 'b':  s.push_back('\b'); break;
                    case 'f':  s.push_back('\f'); break;
                    case 'n':  s.push_back('\n'); break;
                    case 'r':  s.push_back('\r'); break;
                    case 't':  s.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xD800u && cp <= 0xDBFFu && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                            p += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) return false;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                        append_utf8(s, cp);
                        break;
                    }
                    default: err = "invalid escape"; return false;
                }
            } else {
                s.push_back(c);
            }
        }
        err = "unterminated string";
        return false;
    }

    bool parse_num(JsonValue& out) {
        const char* start = p;
        bool is_float = false;
        if (*p == '-') ++p;
        while (p < end && *p >= '0' && *p <= '9') ++p;
        if (p < end && *p == '.') {
            is_float = true;
            ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        if (p < end && (*p == 'e' || *p == 'E')) {
            is_float = true;
            ++p;
            if (p < end && (*p == '+' || *p == '-')) ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
        }
        std::string tmp(start, static_cast<size_t>(p - start));
        if (is_float) {
            out.data = std::strtod(tmp.c_str(), nullptr);
        } else {
            char* ep = nullptr;
            long long v = std::strtoll(tmp.c_str(), &ep, 10);
            out.data = static_cast<int64_t>(v);
        }
        return true;
    }

    bool parse_arr(JsonValue& out) {
        ++p; // '['
        JsonValue::Array arr;
        skip_ws();
        if (p < end && *p == ']') { ++p; out.data = std::move(arr); return true; }
        while (p < end) {
            JsonValue elem;
            if (!parse_val(elem)) return false;
            arr.push_back(std::move(elem));
            skip_ws();
            if (p < end && *p == ',') { ++p; continue; }
            if (p < end && *p == ']') { ++p; out.data = std::move(arr); return true; }
            err = "expected ',' or ']'";
            return false;
        }
        err = "unterminated array";
        return false;
    }

    bool parse_obj(JsonValue& out) {
        ++p; // '{'
        JsonValue::Object obj;
        skip_ws();
        if (p < end && *p == '}') { ++p; out.data = std::move(obj); return true; }
        while (p < end) {
            skip_ws();
            std::string key;
            if (!parse_str(key)) return false;
            skip_ws();
            if (p >= end || *p != ':') { err = "expected ':'"; return false; }
            ++p;
            JsonValue val;
            if (!parse_val(val)) return false;
            obj.emplace(std::move(key), std::move(val));
            skip_ws();
            if (p < end && *p == ',') { ++p; continue; }
            if (p < end && *p == '}') { ++p; out.data = std::move(obj); return true; }
            err = "expected ',' or '}'";
            return false;
        }
        err = "unterminated object";
        return false;
    }
};

} // namespace

int64_t JsonValue::as_i64(int64_t def) const {
    if (auto* v = std::get_if<int64_t>(&data)) return *v;
    if (auto* d = std::get_if<double>(&data))  return static_cast<int64_t>(*d);
    return def;
}
uint64_t JsonValue::as_u64(uint64_t def) const {
    if (auto* v = std::get_if<int64_t>(&data)) return static_cast<uint64_t>(*v);
    if (auto* d = std::get_if<double>(&data))  return static_cast<uint64_t>(*d);
    return def;
}
double JsonValue::as_f64(double def) const {
    if (auto* d = std::get_if<double>(&data))  return *d;
    if (auto* v = std::get_if<int64_t>(&data)) return static_cast<double>(*v);
    return def;
}
bool JsonValue::as_bool(bool def) const {
    if (auto* b = std::get_if<bool>(&data)) return *b;
    return def;
}
const std::string& JsonValue::as_str() const {
    if (auto* s = std::get_if<std::string>(&data)) return *s;
    return kEmptyStr;
}
const JsonValue::Array& JsonValue::as_array() const {
    if (auto* a = std::get_if<Array>(&data)) return *a;
    return kEmptyArr;
}
const JsonValue::Object& JsonValue::as_object() const {
    if (auto* o = std::get_if<Object>(&data)) return *o;
    return kEmptyObj;
}
const JsonValue* JsonValue::get(const std::string& key) const {
    auto* o = std::get_if<Object>(&data);
    if (!o) return nullptr;
    auto it = o->find(key);
    return it == o->end() ? nullptr : &it->second;
}

bool parse_json(const std::string& text, JsonValue& out, std::string& err) {
    JsonParser jp{text.data(), text.data() + text.size(), {}};
    if (!jp.parse_val(out)) {
        err = jp.err;
        return false;
    }
    return true;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

std::string json_stringify(const JsonValue& v) {
    if (v.is_null()) return "null";
    if (v.is_bool()) return v.as_bool() ? "true" : "false";
    if (v.is_int())  return std::to_string(v.as_i64());
    if (v.is_double()) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.15g", v.as_f64());
        return buf;
    }
    if (v.is_string()) {
        return "\"" + json_escape(v.as_str()) + "\"";
    }
    if (v.is_array()) {
        std::string out = "[";
        const auto& arr = v.as_array();
        for (size_t i = 0; i < arr.size(); ++i) {
            if (i > 0) out.push_back(',');
            out += json_stringify(arr[i]);
        }
        out.push_back(']');
        return out;
    }
    if (v.is_object()) {
        std::string out = "{";
        bool first = true;
        for (const auto& [k, val] : v.as_object()) {
            if (!first) out.push_back(',');
            first = false;
            out.push_back('"');
            out += json_escape(k);
            out += "\":";
            out += json_stringify(val);
        }
        out.push_back('}');
        return out;
    }
    return "null";
}

// ============================================================================
// BasaltFile implementation
// ============================================================================
#pragma pack(push, 1)
struct RawBasaltHeader {
    char magic[8];
    uint32_t version;
    uint32_t count;
    uint64_t total_bytes;
    uint8_t reserved[40];
};
struct RawBasaltEntry {
    char name[64];
    uint64_t offset;
    uint64_t size;
    uint8_t sha256[32];
    uint8_t reserved[16];
};
#pragma pack(pop)
static_assert(sizeof(RawBasaltHeader) == 64);
static_assert(sizeof(RawBasaltEntry) == 128);

BasaltFile::~BasaltFile() { close(); }

void BasaltFile::close() {
#ifdef _WIN32
    if (mmap_base_) { UnmapViewOfFile(mmap_base_); mmap_base_ = nullptr; }
    if (win_map_)   { CloseHandle(static_cast<HANDLE>(win_map_)); win_map_ = nullptr; }
    if (win_handle_) { CloseHandle(static_cast<HANDLE>(win_handle_)); win_handle_ = nullptr; }
#else
    if (mmap_base_) { munmap(const_cast<uint8_t*>(mmap_base_), static_cast<size_t>(file_size_)); mmap_base_ = nullptr; }
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
#endif
    sections_.clear();
    section_map_.clear();
    dense_index_.clear();
    dense_i8_.clear();
    hc_fp8_.clear();
    expert_layers_.clear();
    gguf_tensors_.clear();
    file_size_ = 0;
}

bool BasaltFile::open(const std::string& path, std::string& err) {
    close();
    path_ = path;

#ifdef _WIN32
    HANDLE h = CreateFileA(
        path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        err = "cannot open file: " + path;
        return false;
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(h, &li)) {
        CloseHandle(h);
        err = "GetFileSizeEx failed: " + path;
        return false;
    }
    win_handle_ = h;
    file_size_ = static_cast<uint64_t>(li.QuadPart);
#else
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        err = "cannot open file: " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd_, &st) != 0) {
        ::close(fd_);
        fd_ = -1;
        err = "fstat failed: " + path;
        return false;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);
#endif

    if (file_size_ < 65536) {
        err = "file too small to be a .basalt container";
        close();
        return false;
    }

    std::vector<uint8_t> hdr_buf(65536);
    if (!read_at(0, hdr_buf.data(), hdr_buf.size(), err)) {
        close();
        return false;
    }

    RawBasaltHeader hdr{};
    std::memcpy(&hdr, hdr_buf.data(), sizeof(hdr));
    if (std::memcmp(hdr.magic, "BASALTMF", 8) != 0) {
        err = "invalid .basalt magic (expected BASALTMF)";
        close();
        return false;
    }
    if (hdr.version != 2) {
        err = "unsupported .basalt version " + std::to_string(hdr.version) + " (expected 2)";
        close();
        return false;
    }
    const uint32_t max_entries = (65536u - 64u) / 128u;
    if (hdr.count > max_entries) {
        err = "corrupt .basalt section count";
        close();
        return false;
    }

    sections_.reserve(hdr.count);
    for (uint32_t i = 0; i < hdr.count; ++i) {
        RawBasaltEntry re{};
        std::memcpy(&re, hdr_buf.data() + 64 + static_cast<size_t>(i) * 128, sizeof(re));
        BasaltSection s;
        size_t nlen = 0;
        while (nlen < 64 && re.name[nlen] != '\0') ++nlen;
        s.name.assign(re.name, nlen);
        s.offset = re.offset;
        s.size   = re.size;
        if (s.offset > file_size_ || s.size > file_size_ - s.offset) {
            err = "corrupt or truncated .basalt file: section '" + s.name + "' extends past EOF";
            close();
            return false;
        }
        std::memcpy(s.sha256, re.sha256, 32);
        section_map_[s.name] = sections_.size();
        sections_.push_back(std::move(s));
    }

    return parse_metadata(err);
}

bool BasaltFile::map_readonly(std::string& err) {
    if (mmap_base_) return true;
#ifdef _WIN32
    HANDLE hm = CreateFileMappingA(static_cast<HANDLE>(win_handle_), nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) { err = "CreateFileMappingA failed"; return false; }
    void* view = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!view) { CloseHandle(hm); err = "MapViewOfFile failed"; return false; }
    win_map_ = hm;
    mmap_base_ = static_cast<const uint8_t*>(view);
    return true;
#else
    void* p = ::mmap(nullptr, static_cast<size_t>(file_size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (p == MAP_FAILED) { err = "mmap failed"; return false; }
    mmap_base_ = static_cast<const uint8_t*>(p);
    return true;
#endif
}

const BasaltSection* BasaltFile::find_section(const std::string& name) const {
    auto it = section_map_.find(name);
    if (it == section_map_.end()) return nullptr;
    return &sections_[it->second];
}

bool BasaltFile::pread_at(uint64_t file_offset, void* dst, uint64_t bytes) const {
    if (file_offset > file_size_ || bytes > file_size_ - file_offset) return false;
    if (bytes == 0) return true;
#ifdef _WIN32
    if (mmap_base_) {
        std::memcpy(dst, mmap_base_ + file_offset, static_cast<size_t>(bytes));
        return true;
    }
    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < bytes) {
        OVERLAPPED ov{};
        const uint64_t pos = file_offset + done;
        ov.Offset     = static_cast<DWORD>(pos & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        DWORD got = 0;
        const DWORD want = static_cast<DWORD>(std::min<uint64_t>(bytes - done, 64ull << 20));
        if (!ReadFile(static_cast<HANDLE>(win_handle_), out + done, want, &got, &ov) || got == 0) return false;
        done += got;
    }
    return true;
#else
    if (fd_ < 0) {
        if (mmap_base_) {
            std::memcpy(dst, mmap_base_ + file_offset, static_cast<size_t>(bytes));
            return true;
        }
        return false;
    }
    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < bytes) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(bytes - done, 64ull << 20));
        ssize_t got = ::pread(fd_, out + done, want, static_cast<off_t>(file_offset + done));
        if (got <= 0) return false;
        done += static_cast<uint64_t>(got);
    }
    return true;
#endif
}

bool BasaltFile::read_at(uint64_t file_offset, void* dst, uint64_t bytes, std::string& err) const {
    if (file_offset > file_size_ || bytes > file_size_ - file_offset) {
        err = "read_at out of range";
        return false;
    }
    if (bytes == 0) return true;
    if (mmap_base_) {
        std::memcpy(dst, mmap_base_ + file_offset, static_cast<size_t>(bytes));
        return true;
    }
    uint8_t* out = static_cast<uint8_t*>(dst);
    uint64_t done = 0;
    while (done < bytes) {
        const uint64_t want = std::min<uint64_t>(bytes - done, 64ull << 20);
#ifdef _WIN32
        OVERLAPPED ov{};
        const uint64_t pos = file_offset + done;
        ov.Offset     = static_cast<DWORD>(pos & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        DWORD got = 0;
        if (!ReadFile(static_cast<HANDLE>(win_handle_), out + done, static_cast<DWORD>(want), &got, &ov) || got == 0) {
            err = "ReadFile failed at offset " + std::to_string(pos);
            return false;
        }
        done += got;
#else
        ssize_t got = ::pread(fd_, out + done, static_cast<size_t>(want), static_cast<off_t>(file_offset + done));
        if (got <= 0) {
            err = "pread failed at offset " + std::to_string(file_offset + done);
            return false;
        }
        done += static_cast<uint64_t>(got);
#endif
    }
    return true;
}

bool BasaltFile::read_section(const std::string& name, std::vector<uint8_t>& out, std::string& err) const {
    const BasaltSection* s = find_section(name);
    if (!s) { err = "missing section: " + name; return false; }
    out.resize(static_cast<size_t>(s->size));
    return read_at(s->offset, out.data(), s->size, err);
}

bool BasaltFile::read_section_str(const std::string& name, std::string& out, std::string& err) const {
    const BasaltSection* s = find_section(name);
    if (!s) { err = "missing section: " + name; return false; }
    out.resize(static_cast<size_t>(s->size));
    return read_at(s->offset, out.data(), s->size, err);
}

bool BasaltFile::parse_metadata(std::string& err) {
    // 1. Parse meta JSON
    std::string meta_str;
    if (!read_section_str("meta", meta_str, err)) return false;
    if (!parse_json(meta_str, meta_, err)) {
        err = "meta JSON parse error: " + err;
        return false;
    }

    // 2. Parse dense.index
    std::string didx;
    if (read_section_str("dense.index", didx, err)) {
        std::istringstream iss(didx);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream ls(line);
            DenseIndexEntry e;
            uint64_t dummy_off = 0, dummy_sz = 0;
            if (ls >> e.name >> e.src_type >> e.kind >> e.offset >> e.bytes >> dummy_off >> dummy_sz >> e.ne0 >> e.ne1) {
                dense_index_[e.name] = std::move(e);
            }
        }
    }

    // 3. Parse dense_i8 table from meta
    if (const JsonValue* di8 = meta_.get("dense_i8")) {
        if (const JsonValue* ts = di8->get("tensors")) {
            for (const auto& [tname, tval] : ts->as_object()) {
                DenseI8Entry e;
                e.codes_offset  = tval.get("offset") ? tval.get("offset")->as_u64() : 0;
                e.scales_offset = tval.get("scales_offset") ? tval.get("scales_offset")->as_u64() : 0;
                e.n_in  = tval.get("in")  ? tval.get("in")->as_i64()  : 0;
                e.n_out = tval.get("out") ? tval.get("out")->as_i64() : 0;
                dense_i8_[tname] = e;
            }
        }
    }

    // 4. Parse hc_fp8 table from meta
    if (const JsonValue* hcf = meta_.get("hc_fp8")) {
        if (const JsonValue* ts = hcf->get("tensors")) {
            for (const auto& [tname, tval] : ts->as_object()) {
                HcFp8Entry e;
                e.codes_offset  = tval.get("codes")  ? tval.get("codes")->as_u64()  : 0;
                e.scales_offset = tval.get("scales") ? tval.get("scales")->as_u64() : 0;
                e.rows = tval.get("rows") ? tval.get("rows")->as_i64() : 0;
                e.cols = tval.get("cols") ? tval.get("cols")->as_i64() : 0;
                hc_fp8_[tname] = e;
            }
        }
    }

    // 5. Parse experts.layout
    std::string elay;
    if (read_section_str("experts.layout", elay, err)) {
        std::istringstream iss(elay);
        std::string line;
        while (std::getline(iss, line)) {
            if (line.empty()) continue;
            if (line[0] == '#') {
                auto pos = line.find("n_expert ");
                if (pos != std::string::npos) {
                    n_experts_ = std::atoi(line.c_str() + pos + 9);
                }
                continue;
            }
            std::istringstream ls(line);
            ExpertLayerLayout el;
            if (ls >> el.layer >> el.gu_type >> el.d_type >> el.offset >> el.blob_bytes) {
                expert_layers_.push_back(el);
            }
        }
    }

    // 6. Parse gguf section tensor spans (token_embd.weight + per_layer_token_embd.weight)
    if (const BasaltSection* gsec = find_section("gguf")) {
        if (const JsonValue* ts = meta_.get("tensors")) {
            for (const auto& [tname, tval] : ts->as_object()) {
                GgufTensorSpan sp;
                sp.name = tname;
                if (auto* tn = tval.get("type")) sp.type_name = tn->as_str();
                if (auto* ti = tval.get("type_id")) sp.type_id = static_cast<int>(ti->as_i64());
                if (auto* b  = tval.get("bytes")) sp.bytes = b->as_u64();
                if (auto* o  = tval.get("offset")) sp.file_offset = gsec->offset + o->as_u64();
                if (auto* sh = tval.get("shape")) {
                    for (const auto& d : sh->as_array()) sp.shape.push_back(d.as_i64());
                }
                gguf_tensors_[tname] = std::move(sp);
            }
        }
    }

    return true;
}

} // namespace obsidian
