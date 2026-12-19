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
        if (m_.tp_size() > 1) {
            const int N = m_.tp_size(), ng = g_.gdp_layers();
            const GdpShape& fg = g_.gdp;
            const GdpShape tg = m_.tp_gdp_shape();
            const size_t full_sf = (size_t) fg.heads * kGdpV * kGdpK;
            const size_t part_sf = (size_t) tg.heads * kGdpV * kGdpK;
            const size_t full_cc = (size_t) fg.conv_cols(), part_cc = (size_t) tg.conv_cols();
            const size_t q0 = (size_t) fg.q_cols(), k0 = (size_t) fg.k_cols();
            const size_t qh = q0 / N, kh = k0 / N, vh = (size_t) fg.v_cols() / N;
            for (int r = 1; r < N; ++r) {
                cudaSetDevice(m_.tp_dev(r));
                cudaStreamSynchronize(m_.tp_stream(r));
            }
            cudaSetDevice(m_.device());
            cudaStreamSynchronize(stream_);
            // Pack rank 0's shards from index 0 into canonical layout (copy from end backwards or per-layer).
            // Ranks 1..N-1 sit disjointly inside gs_[l * full_sf + r * part_sf].
            for (int l = ng - 1; l >= 0; --l) {
                for (int r = N - 1; r >= 1; --r) {
                    cudaMemcpyPeerAsync(gs_ + (size_t) l * full_sf + (size_t) r * part_sf, m_.tp_dev(0),
                                        tp_gs_[r] + (size_t) l * part_sf, m_.tp_dev(r), part_sf * 4, stream_);
                }
                if (l > 0)
                    cudaMemcpyAsync(gs_ + (size_t) l * full_sf, gs_ + (size_t) l * part_sf, part_sf * 4,
                                    cudaMemcpyDeviceToDevice, stream_);
            }
            const int rows_c = ng * (fg.conv - 1);
            // Save Rank 0's compact [Q_0|K_0|V_0] rows to host first so scattering into canonical full_cc never overlaps.
            std::vector<float> r0_gc((size_t) rows_c * part_cc);
            std::vector<float> canon_gc((size_t) rows_c * full_cc, 0.f);
            cudaMemcpy(r0_gc.data(), gconv_, r0_gc.size() * 4, cudaMemcpyDeviceToHost);
            for (int row = 0; row < rows_c; ++row) {
                const float* s0 = r0_gc.data() + (size_t) row * part_cc;
                float* dc = canon_gc.data() + (size_t) row * full_cc;
                std::copy_n(s0, qh, dc);
                std::copy_n(s0 + qh, kh, dc + q0);
                std::copy_n(s0 + qh + kh, vh, dc + q0 + k0);
            }
            cudaMemcpy(gconv_, canon_gc.data(), canon_gc.size() * 4, cudaMemcpyHostToDevice);
            for (int row = 0; row < rows_c; ++row) {
                float* dst_row = gconv_ + (size_t) row * full_cc;
                for (int r = 1; r < N; ++r) {
                    const float* sr = tp_gconv_[r] + (size_t) row * part_cc;
                    cudaMemcpyPeerAsync(dst_row + (size_t) r * qh, m_.tp_dev(0), sr, m_.tp_dev(r), qh * 4, stream_);
                    cudaMemcpyPeerAsync(dst_row + q0 + (size_t) r * kh, m_.tp_dev(0), sr + qh, m_.tp_dev(r), kh * 4, stream_);
                    cudaMemcpyPeerAsync(dst_row + q0 + k0 + (size_t) r * vh, m_.tp_dev(0), sr + qh + kh, m_.tp_dev(r), vh * 4, stream_);
                }
            }
            cudaStreamSynchronize(stream_);
        }
    } else if (model::Result r = ensured(std::max<int64_t>(backed_, std::max<int64_t>(pos, 1))); !r.ok()) {
        return r;
    }
    st.regions.push_back({gs_, gs_floats_ * 4});
    st.regions.push_back({gconv_, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4});
    if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative restored position"};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    win_pos_ = pos;
    win_rows_ = 0;
    mtp_next_ = m_.mtp() && pos > 0 ? pos - 1 : 0;
    if (m_.tp_size() > 1) {
        const int N = m_.tp_size(), ng = g_.gdp_layers();
        const GdpShape& fg = g_.gdp;
        const GdpShape tg = m_.tp_gdp_shape();
        const size_t full_sf = (size_t) fg.heads * kGdpV * kGdpK;
        const size_t part_sf = (size_t) tg.heads * kGdpV * kGdpK;
        const size_t full_cc = (size_t) fg.conv_cols(), part_cc = (size_t) tg.conv_cols();
        const size_t q0 = (size_t) fg.q_cols(), k0 = (size_t) fg.k_cols();
        const size_t qh = q0 / N, kh = k0 / N, vh = (size_t) fg.v_cols() / N;
        for (int l = 0; l < ng; ++l) {
            for (int r = 1; r < N; ++r)
                cudaMemcpyPeerAsync(tp_gs_[r] + (size_t) l * part_sf, m_.tp_dev(r),
                                    gs_ + (size_t) l * full_sf + (size_t) r * part_sf, m_.tp_dev(0), part_sf * 4, stream_);
            if (l > 0)
                cudaMemcpyAsync(gs_ + (size_t) l * part_sf, gs_ + (size_t) l * full_sf, part_sf * 4,
                                cudaMemcpyDeviceToDevice, stream_);
        }
        const int rows_c = ng * (fg.conv - 1);
        std::vector<float> canon_gc((size_t) rows_c * full_cc);
        std::vector<float> r0_gc((size_t) rows_c * part_cc);
        cudaMemcpy(canon_gc.data(), gconv_, canon_gc.size() * 4, cudaMemcpyDeviceToHost);
        for (int row = 0; row < rows_c; ++row) {
            const float* src_row = gconv_ + (size_t) row * full_cc;
            for (int r = 1; r < N; ++r) {
                float* dr = tp_gconv_[r] + (size_t) row * part_cc;
                cudaMemcpyPeerAsync(dr, m_.tp_dev(r), src_row + (size_t) r * qh, m_.tp_dev(0), qh * 4, stream_);
                cudaMemcpyPeerAsync(dr + qh, m_.tp_dev(r), src_row + q0 + (size_t) r * kh, m_.tp_dev(0), kh * 4, stream_);
                cudaMemcpyPeerAsync(dr + qh + kh, m_.tp_dev(r), src_row + q0 + k0 + (size_t) r * vh, m_.tp_dev(0), vh * 4, stream_);
            }
            const float* sc = canon_gc.data() + (size_t) row * full_cc;
            float* d0 = r0_gc.data() + (size_t) row * part_cc;
            std::copy_n(sc, qh, d0);
            std::copy_n(sc + q0, kh, d0 + qh);
            std::copy_n(sc + q0 + k0, vh, d0 + qh + kh);
        }
        cudaStreamSynchronize(stream_);
        cudaMemcpy(gconv_, r0_gc.data(), r0_gc.size() * 4, cudaMemcpyHostToDevice);
    }
    head_rows_ = 0;
    stale_ = false;
    return {};
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > backed_) return {model::Status::Error, "mistral5: positions that were never run"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    kv.clear();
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
