#pragma once

#include "obsidian/basalt_format.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace obsidian {

class BpeTokenizer {
public:
    bool load_from_basalt(const BasaltFile& file, std::string& err);

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string decode_token(int32_t id) const;

    int32_t eos_id() const { return eos_id_; }
    int32_t bos_id() const { return bos_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int vocab_size() const { return static_cast<int>(id_to_piece_.size()); }
    bool is_stop_token(int32_t id) const;

    // Build Qwen4 chat prompt from role/content pairs
    std::string format_chat(
        const std::string& system_prompt,
        const std::vector<std::pair<std::string, std::string>>& messages,
        bool add_generation_prompt = true,
        bool enable_thinking = true) const;

private:
    std::vector<std::string> id_to_piece_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;

    // GPT-2 byte-to-unicode / unicode-to-byte tables
    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    int32_t eos_id_ = 248046;
    int32_t bos_id_ = 248044;
    int32_t im_start_id_ = -1;
    int32_t im_end_id_ = -1;

    void init_byte_tables();
    void encode_bpe_chunk(const std::string& chunk, std::vector<int32_t>& out) const;
};

} // namespace obsidian
