#pragma once

#include "obsidian/backend.hpp"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace obsidian {

struct SessionSlot {
    int id = 0;
    std::unique_ptr<SessionHandle> handle;
    std::vector<int32_t> cached_tokens;
    std::vector<std::pair<int, uint64_t>> cached_media; // (token_pos, media_hash)
    uint64_t last_used_seq = 0;
};

struct SlotMatch {
    int slot_id = 0;
    size_t matched_prefix = 0;
    bool needed_reset = false;
};

// Pure prefix-matching & LRU slot selection helper (unit-testable without a loaded model)
inline SlotMatch select_best_slot(
    const std::vector<std::vector<int32_t>>& slot_tokens,
    const std::vector<uint64_t>& slot_lru,
    const std::vector<int32_t>& prompt_tokens)
{
    const int n = static_cast<int>(slot_tokens.size());
    if (n <= 0) return {0, 0, true};

    // 1. Find the slot whose cached_tokens is the LONGEST full prefix of prompt_tokens
    int best_slot = -1;
    size_t best_prefix = 0;
    for (int i = 0; i < n; ++i) {
        const auto& ct = slot_tokens[static_cast<size_t>(i)];
        if (ct.empty() || ct.size() >= prompt_tokens.size()) continue;
        bool match = true;
        for (size_t j = 0; j < ct.size(); ++j) {
            if (ct[j] != prompt_tokens[j]) { match = false; break; }
        }
        if (match && ct.size() > best_prefix) {
            best_prefix = ct.size();
            best_slot = i;
        }
    }
    if (best_slot >= 0) {
        return {best_slot, best_prefix, false};
    }

    // 2. Otherwise pick an empty slot first
    for (int i = 0; i < n; ++i) {
        if (slot_tokens[static_cast<size_t>(i)].empty()) {
            return {i, 0, false};
        }
    }

    // 3. Otherwise evict the Least-Recently-Used (smallest last_used_seq) slot
    int lru_slot = 0;
    uint64_t min_seq = slot_lru[0];
    for (int i = 1; i < n; ++i) {
        if (slot_lru[static_cast<size_t>(i)] < min_seq) {
            min_seq = slot_lru[static_cast<size_t>(i)];
            lru_slot = i;
        }
    }
    return {lru_slot, 0, true};
}

// Multi-slot KV session manager for concurrent workflows & prefix reuse
class SessionPool {
public:
    bool init(ComputeBackend& backend, int n_slots, int max_ctx, KvFormat kv_fmt, std::string& err) {
        slots_.clear();
        const int count = std::clamp(n_slots, 1, 8);
        slots_.reserve(static_cast<size_t>(count));
        for (int i = 0; i < count; ++i) {
            SessionSlot sl;
            sl.id = i;
            sl.handle = backend.create_session(max_ctx, kv_fmt, err);
            if (!sl.handle) return false;
            slots_.push_back(std::move(sl));
        }
        seq_counter_ = 0;
        return true;
    }

    int num_slots() const { return static_cast<int>(slots_.size()); }
    SessionSlot& slot(int id) { return slots_[static_cast<size_t>(id)]; }
    const SessionSlot& slot(int id) const { return slots_[static_cast<size_t>(id)]; }

    SlotMatch acquire_for_prompt(
        const std::vector<int32_t>& prompt_tokens,
        const std::vector<std::pair<int, uint64_t>>& media_tags = {})
    {
        std::vector<std::vector<int32_t>> toks;
        std::vector<uint64_t> lru;
        toks.reserve(slots_.size());
        lru.reserve(slots_.size());
        for (const auto& s : slots_) {
            // Only allow prefix reuse if every cached media tag in the slot matches the incoming request
            bool media_ok = true;
            for (const auto& cm : s.cached_media) {
                bool found = false;
                for (const auto& nm : media_tags) {
                    if (nm.first == cm.first && nm.second == cm.second) { found = true; break; }
                }
                if (!found) { media_ok = false; break; }
            }
            if (media_ok) {
                // Also reject if incoming request places a new image inside the slot's cached token range
                for (const auto& nm : media_tags) {
                    if (static_cast<size_t>(nm.first) < s.cached_tokens.size()) {
                        bool found = false;
                        for (const auto& cm : s.cached_media) {
                            if (cm.first == nm.first && cm.second == nm.second) { found = true; break; }
                        }
                        if (!found) { media_ok = false; break; }
                    }
                }
            }
            if (media_ok) toks.push_back(s.cached_tokens);
            else toks.emplace_back();
            lru.push_back(s.last_used_seq);
        }
        SlotMatch m = select_best_slot(toks, lru, prompt_tokens);
        auto& sl = slots_[static_cast<size_t>(m.slot_id)];
        if (m.needed_reset || (m.matched_prefix == 0 && !sl.cached_tokens.empty())) {
            sl.handle->reset();
            sl.cached_tokens.clear();
            sl.cached_media.clear();
            m.needed_reset = true;
        }
        sl.last_used_seq = ++seq_counter_;
        return m;
    }

    void reset_all() {
        for (auto& sl : slots_) {
            if (sl.handle) sl.handle->reset();
            sl.cached_tokens.clear();
            sl.cached_media.clear();
            sl.last_used_seq = 0;
        }
    }

    uint64_t total_kv_bytes() const {
        uint64_t tot = 0;
        for (const auto& sl : slots_) {
            if (sl.handle) tot += sl.handle->kv_bytes_used();
        }
        return tot;
    }

private:
    std::vector<SessionSlot> slots_;
    uint64_t seq_counter_ = 0;
};

} // namespace obsidian
