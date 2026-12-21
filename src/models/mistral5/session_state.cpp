// src/models/mistral5/session_state.cpp - a Mistral 5 session's memory from the model's KV pool (continuous.md): its cells
// (every cache's of a position side by side in one range) backed as the conversation grows, its state (one fixed region)
// with its first position; and the conversation's running state and cells for checkpoints and swap preemption.
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdio>
#include <mutex>

namespace basalt::models::mistral5 {

namespace {
constexpr int kCellFormat = 0x4d35;   // a conversation image of this model's cells: the range's bytes as they lie
}

bool Session::ensure(int64_t positions, bool& refused, std::string& err) {
    refused = false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    if (m_.tp_sdsa_sharded()) {
        const int N = m_.tp_size();
        const int64_t lpos = (positions + N - 1) / N;
        const int64_t prev_lpos = (backed_ + N - 1) / N;
        for (int r = 0; r < N; ++r) {
            core::SharedKvPool& rpool = m_.tp_kv_pool(r);
            const std::lock_guard<std::mutex> lk(rpool.mu);
            uint64_t need = tp_sdsa_pk_[r].growth(lpos);
            if (r == 0) need += pk_.growth(positions);
            if (need > rpool.pool.free()) {
                refused = true;
                err = "the KV pool on TP rank " + std::to_string(r) + " has no room for " + std::to_string(positions) +
                      " positions (" + std::to_string(rpool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) +
                      " MiB needed)";
                return false;
            }
        }
        core::ExpertTier* const tier = m_.tier();
        bool lent = false;
        for (int attempt = 0;; ++attempt) {
            bool all_ok = true;
            bool pool_short = false;
            std::string e;
            const uint64_t prompt_room = m_.prompt_room();
            int backed_r = 0;
            for (; backed_r < N; ++backed_r) {
                cudaSetDevice(m_.tp_dev(backed_r));
                bool sp = false;
                const uint64_t keep = (backed_r == 0) ? (tier->free_floor() + prompt_room) : (64ull << 20);
                if (!tp_sdsa_pk_[backed_r].back(lpos, m_.tp_kv_pool(backed_r), m_.tp_stream(backed_r), sp, e, keep)) {
                    all_ok = false;
                    break;
                }
            }
            bool main_ok = false;
            if (all_ok) {
                cudaSetDevice(m_.device());
                bool sp = false;
                main_ok = pk_.back(positions, m_.kv_pool(), stream_, sp, e, tier->free_floor() + prompt_room);
                if (!main_ok) {
                    all_ok = false;
                }
            }
            cudaSetDevice(m_.device());
            if (all_ok) break;
            for (int u = 0; u < backed_r; ++u) {
                cudaSetDevice(m_.tp_dev(u));
                tp_sdsa_pk_[u].trim(prev_lpos, m_.tp_kv_pool(u));
            }
            cudaSetDevice(m_.device());
            for (int r = 0; r < N && !pool_short; ++r) {
                core::SharedKvPool& rpool = m_.tp_kv_pool(r);
                const std::lock_guard<std::mutex> lk(rpool.mu);
                uint64_t need = tp_sdsa_pk_[r].growth(lpos);
                if (r == 0) need += pk_.growth(positions);
                if (need > rpool.pool.free()) pool_short = true;
            }
            if (pool_short || !pk_.usable()) {
                refused = pool_short;
                err = "the Split-KV caches cannot grow to " + std::to_string(positions) + " positions: " + e;
                return false;
            }
            if (tier->frozen() || attempt == 3) {
                if (lent && !take_back(err)) return false;
                refused = true;
                err = "the Split-KV caches cannot grow to " + std::to_string(positions) + " positions: " + e;
                return false;
            }
            if (!prompt_end(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
            if (attempt == 0) tier->shrink();
            else if (attempt == 1 && tier->partial_lend() &&
                     tier->lend(tp_sdsa_pk_[0].growth(lpos) + pk_.growth(positions) + prompt_room))
                lent = true;
            else {
                std::string r;
                if (lent && !tier->reclaim(r)) basalt::log::warn("basalt mistral5", "the expert tier: %s", r.c_str());
                tier->lend_all();
                lent = true;
                attempt = 2;
            }
            tier->settle();
            if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        }
        backed_ = positions;
        return !lent || take_back(err);
    }
    core::SharedKvPool& pool = m_.kv_pool();
    {
        const std::lock_guard<std::mutex> lk(pool.mu);
        const uint64_t need = pk_.growth(positions);
        if (need > pool.pool.free()) {
            refused = true;
            err = "the KV pool has no room for " + std::to_string(positions) + " positions in this slot (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    // the card short of room: the tier's grown slots close, then it lends part of its copies, then all of them; what the
    // cells leave it takes back (a prompt's lend stays until the prompt ends)
    core::ExpertTier* const tier = m_.tier();
    bool lent = false;
    for (int attempt = 0;; ++attempt) {
        bool short_pool = false;
        std::string e;
        const uint64_t prompt_room = m_.prompt_room();   // read again each attempt: ending the prompt frees its buffers
        if (pk_.back(positions, pool, stream_, short_pool, e, tier->free_floor() + prompt_room)) break;
        bool pool_short = false;
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            pool_short = pk_.growth(positions) > pool.pool.free();
        }
        if (pool_short || !pk_.usable()) {   // the pool is short (refused), or a map failed for another reason than room
            refused = pool_short;
            err = "the caches cannot grow to " + std::to_string(positions) + " positions: " + e;
            return false;
        }
        if (tier->frozen() || attempt == 3) {
            if (lent && !take_back(err)) return false;
            refused = true;
            size_t fr = 0, tot = 0;
            if (core::gpu_mem_info(&fr, &tot) != cudaSuccess) (void) cudaGetLastError();
            err = "the caches cannot grow to " + std::to_string(positions) + " positions (" + std::to_string(pk_.growth(positions) >> 20) +
                  " MiB, " + std::to_string(fr >> 20) + " MiB free): " + e +
                  "; a smaller --max-context leaves more for the expert tier";
            return false;
        }
        if (!prompt_end(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        if (attempt == 0) {
            tier->shrink();
        } else if (attempt == 1 && tier->partial_lend() && tier->lend(pk_.growth(positions) + prompt_room)) {
            lent = true;
        } else {
            std::string r;
            if (lent && !tier->reclaim(r)) basalt::log::warn("basalt mistral5", "the expert tier: %s", r.c_str());
            tier->lend_all();
            lent = true;
            attempt = 2;
        }
        tier->settle();   // the slots given up are unmapped once their experts' copies landed
        if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    }
    backed_ = positions;
    return !lent || take_back(err);
}

// The tier's copies back where the card has room for them (they refill), its tables rebuilt.
bool Session::take_back(std::string& err) {
    core::ExpertTier* const tier = m_.tier();
    std::string r;
    if (!tier->reclaim(r, true))
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", r.c_str());
    return m_.experts()->prompt_begin(stream_, err) && cudaStreamSynchronize(stream_) == cudaSuccess;
}

model::Result Session::ensured(int64_t positions) {
    bool refused = false;
    std::string err;
    if (ensure(positions, refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
}

model::Result Session::kv_back(int64_t positions) { return ensured(positions); }

void Session::kv_trim(int64_t positions) {
    positions = std::max<int64_t>(positions, 0);
    if (positions >= backed_) return;
    cudaStreamSynchronize(stream_);
    if (m_.tp_sdsa_sharded()) {
        const int N = m_.tp_size();
        const int64_t lpos = (positions + N - 1) / N;
        for (int r = 0; r < N; ++r) {
            cudaSetDevice(m_.tp_dev(r));
            cudaStreamSynchronize(m_.tp_stream(r));
            tp_sdsa_pk_[r].trim(lpos, m_.tp_kv_pool(r));
        }
        cudaSetDevice(m_.device());
    }
    pk_.trim(positions, m_.kv_pool());
    backed_ = positions;
    if (positions == 0) stale_ = false;   // the conversation left the card: the next starts at 0 or is restored
}

std::string Session::kv_pool_line() const {
    char line[200];
    const core::KvPool& p = m_.kv_pool().pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) pk_.backing() / 1048576.0);
    return line;
}

// The running state: the DeltaProduct layers' kept states and convolution histories, and the MTP block's last final state.
// It is the state at the conversation's settled position: a save first moves the kept state on by the last window's
// kept rows.
size_t Session::running_bytes() const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    return gs_floats_ * 4 + conv + (m_.mtp() ? (size_t) g_.n_embd * 4 : 0);
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative checkpoint position"};
    std::string err;
    if (save) {
        if (stale_ || backed_ == 0) return {model::Status::Error, "mistral5: the conversation has no state to save"};
        if (!prompt_end(err) || !settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    } else if (model::Result r = ensured(std::max<int64_t>(backed_, std::max<int64_t>(pos, 1))); !r.ok()) {
        return r;
    }
    if (m_.tp_size() > 1) {
        const GdpShape tg = m_.tp_gdp_shape();
        const size_t tp_gs_bytes = tp_gs_floats_ * 4;
        const size_t tp_conv_bytes = (size_t) g_.gdp_layers() * (tg.conv - 1) * tg.conv_cols() * 4;
        st.regions.push_back({gs_, tp_gs_bytes});
        st.regions.push_back({gconv_, tp_conv_bytes});
        if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
        st.stream = stream_;
        st.peer_regions.push_back({tp_gs_[1], tp_gs_bytes});
        st.peer_regions.push_back({tp_gconv_[1], tp_conv_bytes});
        st.peer_stream = m_.tp_stream(1);
        st.peer_device = m_.tp_dev(1);
        for (int r = 2; r < m_.tp_size(); ++r) {
            core::RunningState::LaterCard lc;
            lc.regions.push_back({tp_gs_[r], tp_gs_bytes});
            lc.regions.push_back({tp_gconv_[r], tp_conv_bytes});
            lc.stream = m_.tp_stream(r);
            lc.device = m_.tp_dev(r);
            st.further.push_back(std::move(lc));
        }
    } else {
        st.regions.push_back({gs_, gs_floats_ * 4});
        st.regions.push_back({gconv_, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4});
        if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
        st.stream = stream_;
    }
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative restored position"};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    win_pos_ = pos;
    win_rows_ = 0;
    mtp_next_ = m_.mtp() && pos > 0 ? pos - 1 : 0;
    head_rows_ = 0;
    stale_ = false;
    return {};
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > backed_) return {model::Status::Error, "mistral5: positions that were never run"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    kv.clear();
    if (m_.tp_sdsa_sharded()) {
        const int N = m_.tp_size();
        const int64_t lpos = (positions + N - 1) / N;
        for (int r = 0; r < N; ++r) {
            cudaSetDevice(m_.tp_dev(r));
            if (cudaStreamSynchronize(m_.tp_stream(r)) != cudaSuccess) {
                cudaSetDevice(m_.device());
                return {model::Status::Error, "mistral5: TP stream failed while saving cells"};
            }
            core::ConversationKv k;
            k.format = kCellFormat;
            k.page_size = 1;
            k.cells = lpos;
            k.head_dim = cs_sdsa_;
            k.k.resize_for_overwrite((size_t) lpos * (size_t) cs_sdsa_);
            if (!k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) {
                    return core::device_copy(p, tp_sdsa_cells_[r] + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
                })) {
                cudaSetDevice(m_.device());
                return {model::Status::Error, "mistral5: reading TP Split-KV cells back failed"};
            }
            kv.push_back(std::move(k));
        }
        cudaSetDevice(m_.device());
        if (m_.mtp() && !m_.tp_mtp_sharded()) {
            core::ConversationKv km;
            km.format = kCellFormat;
            km.page_size = 1;
            km.cells = positions;
            km.head_dim = cs_mtp_;
            km.k.resize_for_overwrite((size_t) positions * (size_t) cs_mtp_);
            if (!km.k.visit(0, km.k.size(), [&](uint8_t* p, size_t n, size_t at) {
                    return core::device_copy(p, mtp_cells_ + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
                }))
                return {model::Status::Error, "mistral5: reading MTP cells back failed"};
            kv.push_back(std::move(km));
        }
        return {};
    }
    core::ConversationKv k;
    k.format = kCellFormat;
    k.page_size = 1;
    k.cells = positions;
    k.head_dim = cs_;
    k.k.resize_for_overwrite((size_t) positions * (size_t) cs_);
    if (!k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) {
            return core::device_copy(p, cells_ + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        }))
        return {model::Status::Error, "mistral5: reading the cells back failed"};
    kv.push_back(std::move(k));
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    if (m_.tp_sdsa_sharded()) {
        const int N = m_.tp_size();
        const int64_t lpos = (positions + N - 1) / N;
        const bool mtp_sep = m_.mtp() && !m_.tp_mtp_sharded();
        const size_t want_n = (size_t) N + (mtp_sep ? 1u : 0u);
        if (kv.size() != want_n) return {model::Status::Error, "mistral5: parked Split-KV conversation count mismatch"};
        for (int r = 0; r < N; ++r) {
            if (kv[(size_t) r].format != kCellFormat || kv[(size_t) r].cells != lpos || kv[(size_t) r].head_dim != cs_sdsa_ ||
                kv[(size_t) r].k.size() < (size_t) lpos * (size_t) cs_sdsa_)
                return {model::Status::Error, "mistral5: parked Split-KV cells mismatch"};
        }
        if (mtp_sep && (kv[(size_t) N].format != kCellFormat || kv[(size_t) N].cells != positions ||
                        kv[(size_t) N].head_dim != cs_mtp_ || kv[(size_t) N].k.size() < (size_t) positions * (size_t) cs_mtp_))
            return {model::Status::Error, "mistral5: parked MTP cells mismatch"};
        if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
        if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
        for (int r = 0; r < N; ++r) {
            cudaSetDevice(m_.tp_dev(r));
            if (cudaStreamSynchronize(m_.tp_stream(r)) != cudaSuccess ||
                !kv[(size_t) r].k.visit(0, (size_t) lpos * (size_t) cs_sdsa_, [&](const uint8_t* p, size_t n, size_t at) {
                    return core::device_copy(tp_sdsa_cells_[r] + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
                })) {
                cudaSetDevice(m_.device());
                return {model::Status::Error, "mistral5: writing TP Split-KV cells back failed"};
            }
        }
        cudaSetDevice(m_.device());
        if (mtp_sep &&
            !kv[(size_t) N].k.visit(0, (size_t) positions * (size_t) cs_mtp_, [&](const uint8_t* p, size_t n, size_t at) {
                return core::device_copy(mtp_cells_ + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
            }))
            return {model::Status::Error, "mistral5: writing MTP cells back failed"};
        return {};
    }
    if (kv.size() != 1 || kv[0].format != kCellFormat || kv[0].cells != positions || kv[0].head_dim != cs_ ||
        kv[0].k.size() < (size_t) positions * (size_t) cs_)
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (!kv[0].k.visit(0, (size_t) positions * (size_t) cs_, [&](const uint8_t* p, size_t n, size_t at) {
            return core::device_copy(cells_ + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
        }))
        return {model::Status::Error, "mistral5: writing the cells back failed"};
    return {};
}

}  // namespace basalt::models::mistral5
