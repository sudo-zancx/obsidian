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
    // Prefix checkpoints: [0] = sys end, [1] = prev turn end, [2] = last vision_end, [3] = last im_end
    static constexpr int kMaxCkpts = 4;
    std::vector<int32_t> ckpt_tokens[kMaxCkpts];
    std::vector<std::pair<int, uint64_t>> ckpt_media[kMaxCkpts];
    std::string session_id;
    bool pinned = false;
    uint64_t last_used_seq = 0;
};

struct SlotMatch {
    int slot_id = 0;
    size_t matched_prefix = 0;
    bool needed_reset = false;
    bool used_checkpoint = false;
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
    uint64_t bump_seq() { return ++seq_counter_; }

    SlotMatch acquire_for_prompt(
        const std::vector<int32_t>& prompt_tokens,
        const std::vector<std::pair<int, uint64_t>>& media_tags = {},
        const std::string& session_id = {},
        bool is_aside = false)
    {
        auto media_compatible = [&](const std::vector<std::pair<int, uint64_t>>& cached_m, size_t cached_len) -> bool {
            for (const auto& cm : cached_m) {
                bool found = false;
                for (const auto& nm : media_tags) {
                    if (nm.first == cm.first && nm.second == cm.second) { found = true; break; }
                }
                if (!found) return false;
            }
            for (const auto& nm : media_tags) {
                if (static_cast<size_t>(nm.first) < cached_len) {
                    bool found = false;
                    for (const auto& cm : cached_m) {
                        if (cm.first == nm.first && cm.second == nm.second) { found = true; break; }
                    }
                    if (!found) return false;
                }
            }
            return true;
        };

        auto is_full_prefix = [&](const std::vector<int32_t>& ct) -> bool {
            if (ct.empty() || ct.size() >= prompt_tokens.size()) return false;
            for (size_t j = 0; j < ct.size(); ++j) {
                if (ct[j] != prompt_tokens[j]) return false;
            }
            return true;
        };

        auto best_match_in_slot = [&](int i, size_t& out_prefix, int& out_ckpt) {
            out_prefix = 0;
            out_ckpt = -2;
            const auto& s = slots_[static_cast<size_t>(i)];
            if (media_compatible(s.cached_media, s.cached_tokens.size()) && is_full_prefix(s.cached_tokens)) {
                out_prefix = s.cached_tokens.size();
                out_ckpt = -1;
            }
            for (int k = 0; k < SessionSlot::kMaxCkpts; ++k) {
                if (media_compatible(s.ckpt_media[k], s.ckpt_tokens[k].size()) && is_full_prefix(s.ckpt_tokens[k])) {
                    if (s.ckpt_tokens[k].size() > out_prefix) {
                        out_prefix = s.ckpt_tokens[k].size();
                        out_ckpt = k;
                    }
                }
            }
        };

        // 0. Exact x-session-id affinity: keeps main ("...") and side ("...-aside") lanes cleanly isolated!
        if (!session_id.empty()) {
            int sid_slot = -1;
            for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
                if (!slots_[static_cast<size_t>(i)].pinned &&
                    slots_[static_cast<size_t>(i)].session_id == session_id) {
                    sid_slot = i;
                    break;
                }
            }
            if (sid_slot >= 0) {
                auto& sl = slots_[static_cast<size_t>(sid_slot)];
                size_t bp = 0;
                int bc = -2;
                best_match_in_slot(sid_slot, bp, bc);
                if (bc >= -1 && bp > 0) {
                    bool restored = false;
                    if (bc >= 0) {
                        if (sl.handle->restore_checkpoint(bc, static_cast<int>(bp))) {
                            sl.cached_tokens = sl.ckpt_tokens[bc];
                            sl.cached_media  = sl.ckpt_media[bc];
                            restored = true;
                        } else {
                            bp = 0;
                        }
                    }
                    if (bp > 0) {
                        sl.last_used_seq = ++seq_counter_;
                        sl.pinned = true;
                        return {sid_slot, bp, false, restored};
                    }
                }
                // Same session_id but prompt diverged completely: reset only this session's slot
                sl.handle->reset();
                sl.cached_tokens.clear();
                sl.cached_media.clear();
                for (int k = 0; k < SessionSlot::kMaxCkpts; ++k) {
                    sl.ckpt_tokens[k].clear();
                    sl.ckpt_media[k].clear();
                }
                sl.last_used_seq = ++seq_counter_;
                sl.pinned = true;
                return {sid_slot, 0, true, false};
            }
        }

        // 1. Search across ALL unpinned slots for the longest exact prefix: live state OR saved checkpoints [0, 1]
        int best_slot = -1;
        int best_ckpt = -1; // -1 = live, 0 = system ckpt, 1 = turn ckpt
        size_t best_prefix = 0;
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            if (slots_[static_cast<size_t>(i)].pinned) continue;
            // Don't hijack another active x-session-id's slot when we have our own distinct x-session-id
            if (!session_id.empty() && !slots_[static_cast<size_t>(i)].session_id.empty() &&
                slots_[static_cast<size_t>(i)].session_id != session_id) continue;
            size_t bp = 0;
            int bc = -2;
            best_match_in_slot(i, bp, bc);
            if (bc >= -1 && bp > best_prefix) {
                best_prefix = bp;
                best_slot = i;
                best_ckpt = bc;
            }
        }

        if (best_slot >= 0) {
            auto& sl = slots_[static_cast<size_t>(best_slot)];
            bool restored = false;
            if (best_ckpt >= 0) {
                if (sl.handle->restore_checkpoint(best_ckpt, static_cast<int>(best_prefix))) {
                    sl.cached_tokens = sl.ckpt_tokens[best_ckpt];
                    sl.cached_media  = sl.ckpt_media[best_ckpt];
                    restored = true;
                } else {
                    best_slot = -1;
                }
            }
            if (best_slot >= 0) {
                if (!session_id.empty()) sl.session_id = session_id;
                sl.last_used_seq = ++seq_counter_;
                sl.pinned = true;
                return {best_slot, best_prefix, false, restored};
            }
        }

        // 2. Otherwise fall back to unpinned empty slot or unpinned LRU eviction
        auto is_aside_sid = [](const std::string& s) -> bool {
            return s.size() >= 6 && s.compare(s.size() - 6, 6, "-aside") == 0;
        };
        int pick = -1;
        for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
            if (!slots_[static_cast<size_t>(i)].pinned &&
                slots_[static_cast<size_t>(i)].cached_tokens.empty() &&
                slots_[static_cast<size_t>(i)].ckpt_tokens[0].empty()) {
                pick = i;
                break;
            }
        }
        bool need_reset = false;
        if (pick < 0) {
            // Protect slots holding a warm >=1K-token system checkpoint from being wiped by tiny probes/aside calls!
            // Pass 0: same lane & no big sys ckpt | Pass 1: any lane & no big sys ckpt
            // Pass 2: same lane (any)             | Pass 3: any unpinned slot (LRU)
            const bool req_is_small = (prompt_tokens.size() < 1024);
            for (int pass = 0; pass < 4 && pick < 0; ++pass) {
                uint64_t min_seq = UINT64_MAX;
                for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
                    const auto& cand = slots_[static_cast<size_t>(i)];
                    if (cand.pinned) continue;
                    const bool has_big_sys = (cand.ckpt_tokens[0].size() >= 1024);
                    if (pass < 2 && has_big_sys && (req_is_small || slots_.size() >= 2)) continue;
                    if ((pass == 0 || pass == 2) && slots_.size() >= 2) {
                        const bool slot_aside = is_aside_sid(cand.session_id);
                        if (slot_aside != is_aside) continue;
                    }
                    if (cand.last_used_seq < min_seq) {
                        min_seq = cand.last_used_seq;
                        pick = i;
                    }
                }
            }
            if (pick < 0) pick = 0;
            need_reset = true;
        }
        auto try_clone_sys_ckpt = [&](int dst_idx) -> size_t {
            // Instant 0.2ms GPU-blit of a matching pinned system-prompt checkpoint (ckpt[0]) from ANY slot
            // so even a brand-new x-session-id never re-prefills a ~3K-token system prompt cold!
            int best_src = -1;
            size_t best_len = 0;
            for (int i = 0; i < static_cast<int>(slots_.size()); ++i) {
                if (i == dst_idx) continue;
                const auto& src = slots_[static_cast<size_t>(i)];
                if (src.ckpt_tokens[0].size() > best_len &&
                    media_compatible(src.ckpt_media[0], src.ckpt_tokens[0].size()) &&
                    is_full_prefix(src.ckpt_tokens[0])) {
                    best_src = i;
                    best_len = src.ckpt_tokens[0].size();
                }
            }
            if (best_src >= 0 && best_len > 0) {
                auto& dst = slots_[static_cast<size_t>(dst_idx)];
                const auto& src = slots_[static_cast<size_t>(best_src)];
                if (dst.handle->clone_checkpoint_from(*src.handle, 0, static_cast<int>(best_len))) {
                    dst.cached_tokens  = src.ckpt_tokens[0];
                    dst.cached_media   = src.ckpt_media[0];
                    dst.ckpt_tokens[0] = src.ckpt_tokens[0];
                    dst.ckpt_media[0]  = src.ckpt_media[0];
                    for (int k = 1; k < SessionSlot::kMaxCkpts; ++k) {
                        dst.ckpt_tokens[k].clear();
                        dst.ckpt_media[k].clear();
                    }
                    return best_len;
                }
            }
            return 0;
        };

        auto& sl = slots_[static_cast<size_t>(pick)];
        const size_t cloned = try_clone_sys_ckpt(pick);
        if (cloned > 0) {
            sl.session_id = session_id;
            sl.last_used_seq = ++seq_counter_;
            sl.pinned = true;
            return {pick, cloned, false, true};
        }
        if (need_reset || !sl.cached_tokens.empty()) {
            sl.handle->reset();
            sl.cached_tokens.clear();
            sl.cached_media.clear();
            for (int k = 0; k < SessionSlot::kMaxCkpts; ++k) {
                sl.ckpt_tokens[k].clear();
                sl.ckpt_media[k].clear();
            }
            need_reset = true;
        }
        sl.session_id = session_id;
        sl.last_used_seq = ++seq_counter_;
        sl.pinned = true;
        return {pick, 0, need_reset, false};
    }

    void release_slot(int id) {
        if (id >= 0 && id < static_cast<int>(slots_.size())) {
            slots_[static_cast<size_t>(id)].pinned = false;
        }
    }

    void reset_all() {
        for (auto& sl : slots_) {
            if (sl.handle) sl.handle->reset();
            sl.cached_tokens.clear();
            sl.cached_media.clear();
            for (int k = 0; k < SessionSlot::kMaxCkpts; ++k) {
                sl.ckpt_tokens[k].clear();
                sl.ckpt_media[k].clear();
            }
            sl.session_id.clear();
            sl.pinned = false;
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
