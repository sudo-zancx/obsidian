#include "obsidian/tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <sstream>

namespace obsidian {

namespace {

std::string cp_to_utf8(uint32_t cp) {
    std::string s;
    if (cp <= 0x7Fu) {
        s.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        s.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        s.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
    return s;
}

} // namespace

void BpeTokenizer::init_byte_tables() {
    bool direct[256] = {};
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;

    int next_cp = 256;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? static_cast<uint32_t>(b) : static_cast<uint32_t>(next_cp++);
        byte_to_utf8_[b] = cp_to_utf8(cp);
        utf8_to_byte_[byte_to_utf8_[b]] = static_cast<uint8_t>(b);
    }
}

bool BpeTokenizer::load_from_basalt(const BasaltFile& file, std::string& err) {
    init_byte_tables();

    std::string tok_cfg_s, vocab_s, merges_s, types_s;
    if (!file.read_section_str("tokenizer/tokenizer.json", tok_cfg_s, err)) return false;
    if (!file.read_section_str("tokenizer/vocab.json", vocab_s, err)) return false;
    if (!file.read_section_str("tokenizer/merges.txt", merges_s, err)) return false;
    file.read_section_str("tokenizer/token_type.json", types_s, err);

    JsonValue cfg_j;
    if (parse_json(tok_cfg_s, cfg_j, err)) {
        if (auto* sp = cfg_j.get("special_ids")) {
            if (auto* v = sp->get("tokenizer.ggml.eos_token_id")) eos_id_ = static_cast<int32_t>(v->as_i64(248046));
            if (auto* v = sp->get("tokenizer.ggml.bos_token_id")) bos_id_ = static_cast<int32_t>(v->as_i64(248044));
        }
    }

    JsonValue vocab_j;
    if (!parse_json(vocab_s, vocab_j, err)) {
        err = "vocab.json parse failed: " + err;
        return false;
    }

    int max_id = 0;
    for (const auto& [piece, val] : vocab_j.as_object()) {
        int id = static_cast<int>(val.as_i64());
        if (id > max_id) max_id = id;
    }
    id_to_piece_.assign(static_cast<size_t>(max_id + 1), {});
    piece_to_id_.reserve(vocab_j.as_object().size() * 2);
    for (const auto& [piece, val] : vocab_j.as_object()) {
        int32_t id = static_cast<int32_t>(val.as_i64());
        if (id >= 0 && id < static_cast<int32_t>(id_to_piece_.size())) {
            id_to_piece_[id] = piece;
            piece_to_id_[piece] = id;
        }
    }

    // Special tokens from token_type.json (type == 3 = control/special)
    if (!types_s.empty()) {
        JsonValue types_j;
        std::string terr;
        if (parse_json(types_s, types_j, terr) && types_j.is_array()) {
            const auto& arr = types_j.as_array();
            for (size_t i = 0; i < arr.size() && i < id_to_piece_.size(); ++i) {
                if (arr[i].as_i64() == 3 && !id_to_piece_[i].empty()) {
                    special_tokens_.push_back({id_to_piece_[i], static_cast<int32_t>(i)});
                }
            }
        }
    }
    // Sort longest special token first for greedy match
    std::sort(special_tokens_.begin(), special_tokens_.end(),
        [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    if (auto it = piece_to_id_.find("<|im_start|>"); it != piece_to_id_.end()) im_start_id_ = it->second;
    if (auto it = piece_to_id_.find("<|im_end|>");   it != piece_to_id_.end()) im_end_id_   = it->second;

    // Parse merges.txt
    std::istringstream iss(merges_s);
    std::string line;
    int rank = 0;
    merge_ranks_.reserve(600000);
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty() || line[0] == '#') continue;
        merge_ranks_.emplace(std::move(line), rank++);
    }
    return true;
}

bool BpeTokenizer::is_stop_token(int32_t id) const {
    return id == eos_id_ || id == bos_id_ || (im_end_id_ >= 0 && id == im_end_id_);
}

void BpeTokenizer::encode_bpe_chunk(const std::string& chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;
    // Map raw bytes to GPT-2 unicode symbols
    std::vector<std::string> syms;
    syms.reserve(chunk.size());
    for (unsigned char b : chunk) syms.push_back(byte_to_utf8_[b]);

    while (syms.size() > 1) {
        int best_rank = std::numeric_limits<int>::max();
        size_t best_pos = std::string::npos;
        std::string pair;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            pair.clear();
            pair.append(syms[i]);
            pair.push_back(' ');
            pair.append(syms[i + 1]);
            auto it = merge_ranks_.find(pair);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_pos = i;
            }
        }
        if (best_pos == std::string::npos) break;
        syms[best_pos] += syms[best_pos + 1];
        syms.erase(syms.begin() + static_cast<ptrdiff_t>(best_pos + 1));
    }

    for (const auto& sym : syms) {
        auto it = piece_to_id_.find(sym);
        if (it != piece_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

std::vector<int32_t> BpeTokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> ids;
    size_t pos = 0;
    const size_t n = text.size();

    auto pretokenize_and_encode = [&](const std::string& seg) {
        // Lightweight Qwen/GPT-2 pre-tokenizer: splits words with optional leading space, single digits, newlines, punctuation
        size_t i = 0;
        const size_t m = seg.size();
        while (i < m) {
            size_t start = i;
            unsigned char c = static_cast<unsigned char>(seg[i]);
            if (c == '\r' || c == '\n') {
                while (i < m && (seg[i] == '\r' || seg[i] == '\n')) ++i;
            } else if (std::isdigit(c)) {
                ++i; // Qwen splits individual digits!
            } else if (c == ' ') {
                ++i;
                if (i < m && (std::isalpha(static_cast<unsigned char>(seg[i])) || static_cast<unsigned char>(seg[i]) >= 0x80)) {
                    while (i < m && (std::isalpha(static_cast<unsigned char>(seg[i])) || static_cast<unsigned char>(seg[i]) >= 0x80)) ++i;
                } else if (i < m && seg[i] == ' ') {
                    while (i < m && seg[i] == ' ') ++i;
                } else if (i < m && !std::isdigit(static_cast<unsigned char>(seg[i])) && seg[i] != '\n' && seg[i] != '\r') {
                    ++i;
                }
            } else if (std::isalpha(c) || c >= 0x80) {
                while (i < m && (std::isalpha(static_cast<unsigned char>(seg[i])) || static_cast<unsigned char>(seg[i]) >= 0x80)) ++i;
            } else {
                ++i;
            }
            encode_bpe_chunk(seg.substr(start, i - start), ids);
        }
    };

    while (pos < n) {
        if (parse_special && text[pos] == '<') {
            bool matched = false;
            for (const auto& [tok, tid] : special_tokens_) {
                if (pos + tok.size() <= n && text.compare(pos, tok.size(), tok) == 0) {
                    ids.push_back(tid);
                    pos += tok.size();
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }
        // Scan until next potential special token '<'
        size_t next = parse_special ? text.find('<', pos + 1) : std::string::npos;
        if (next == std::string::npos) next = n;
        pretokenize_and_encode(text.substr(pos, next - pos));
        pos = next;
    }
    return ids;
}

std::string BpeTokenizer::decode_token(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(id_to_piece_.size())) return {};
    const std::string& p = id_to_piece_[id];
    // Return special tokens literally
    if (p.size() >= 4 && p[0] == '<' && p[1] == '|') return p;
    std::string out;
    out.reserve(p.size());
    size_t i = 0;
    while (i < p.size()) {
        unsigned char c = static_cast<unsigned char>(p[i]);
        size_t len = 1;
        if ((c & 0xE0u) == 0xC0u) len = 2;
        else if ((c & 0xF0u) == 0xE0u) len = 3;
        else if ((c & 0xF8u) == 0xF0u) len = 4;
        if (i + len > p.size()) len = 1;
        std::string sym = p.substr(i, len);
        auto it = utf8_to_byte_.find(sym);
        if (it != utf8_to_byte_.end()) out.push_back(static_cast<char>(it->second));
        else out.append(sym);
        i += len;
    }
    return out;
}

std::string BpeTokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

std::string BpeTokenizer::format_chat(
    const std::string& system_prompt,
    const std::vector<std::pair<std::string, std::string>>& messages,
    bool add_generation_prompt,
    bool enable_thinking) const
{
    std::string s;
    if (!system_prompt.empty()) {
        s += "<|im_start|>system\n" + system_prompt + "<|im_end|>\n";
    }
    for (const auto& [role, content] : messages) {
        s += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
    }
    if (add_generation_prompt) {
        s += "<|im_start|>assistant\n";
        if (!enable_thinking) s += "<think>\n\n</think>\n\n";
    }
    return s;
}

} // namespace obsidian
