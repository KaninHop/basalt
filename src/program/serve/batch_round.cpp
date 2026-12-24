// src/program/serve/batch_round.cpp - the batch slots' rounds, for every model (docs/architecture/batching.md): the split pipeline
// across two cards, then each round: the windows, the rows they share, the groups that run as one batch through the model's sessions,
// then each slot's accepted drafts, grammar, logprobs, tokens out and next drafts.
#include "slot_window.hpp"
#include "batch_plan.hpp"
#include "logprobs.hpp"
#include "prompt_parts.hpp"
#include "state.hpp"

#include "basalt/core/diag.hpp"
#include "basalt/core/trace.hpp"
#include "basalt/core/window_clock.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/protocol.hpp"

#include <cstdlib>
#include <iterator>

namespace basalt::program::serve {

// A/B switch while the draft cost model is measured: BASALT_EXP_DRAFT_COST=1 prices a round's draft rows (DraftCost)
static bool draft_cost_on() {
    static const bool on = [] {
        const char* v = std::getenv("BASALT_EXP_DRAFT_COST");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}

namespace {

// One microbatch in flight across a 2-card split pipeline: card 0 has finished decode_batch_stage0, and the
// background worker runs decode_batch_stage1 on card 1 concurrently with the other microbatch's card-0 work.
struct SplitPipeJob {
    std::vector<int> slots;
    std::vector<SlotWin> wins;
    std::vector<basalt::model::ModelSession*> ss;
    std::vector<basalt::model::DecodeRequest> rq;
    Clock::time_point t0{};
    int spec_cap = 0;
    int per_slot_cap = 0;
    int n_act = 0;
    int share = 0;   // the slots that share the job's rows (pipeline_share_slots): its drafts' cap, not n_act
    bool confident = false;
    basalt::model::Result res{};
};

void rebind_win_ptrs(SlotWin& w) {
    w.d.tokens = w.win.data();
    if (w.reading) {
        w.d.row_tokens = nullptr;
        w.d.next_token = w.headless ? nullptr : &w.out[(size_t) w.T - 1];
    } else if (w.T > 1) {
        w.d.row_tokens = w.out.data();
        w.d.next_token = nullptr;
    } else {
        w.d.row_tokens = nullptr;
        w.d.next_token = w.out.data();
    }
    w.d.history = w.history.empty() ? nullptr : w.history.data();
}

}  // namespace

struct Runtime::SplitPipe {
    std::mutex mu;
    std::condition_variable cv;
    std::thread worker;
    bool stop = false;
    bool pending = false;
    bool done = false;
    std::unique_ptr<SplitPipeJob> cur;

    ~SplitPipe() { shutdown(); }

    bool has_inflight() const { return cur != nullptr; }

    bool slot_inflight(int b) const {
        if (!cur) return false;
        return std::find(cur->slots.begin(), cur->slots.end(), b) != cur->slots.end();
    }

    void ensure_worker() {
        if (worker.joinable()) return;
        stop = false;
        worker = std::thread([this] {
            for (;;) {
                SplitPipeJob* job = nullptr;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [this] { return pending || stop; });
                    if (stop && !pending) return;
                    pending = false;
                    job = cur.get();
                }
                job->res = job->ss[0]->decode_batch_stage1(job->ss.data(), job->rq.data(), (int) job->ss.size());
                {
                    std::lock_guard<std::mutex> lk(mu);
                    done = true;
                }
                cv.notify_one();
            }
        });
    }

    void launch(std::unique_ptr<SplitPipeJob> job) {
        ensure_worker();
        {
            std::lock_guard<std::mutex> lk(mu);
            cur = std::move(job);
            done = false;
            pending = true;
        }
        cv.notify_one();
    }

    std::unique_ptr<SplitPipeJob> wait_stage1() {
        std::unique_ptr<SplitPipeJob> out;
        {
            std::unique_lock<std::mutex> lk(mu);
            if (!cur) return nullptr;
            cv.wait(lk, [this] { return done; });
            out = std::move(cur);
            done = false;
        }
        return out;
    }

    void shutdown() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
        }
        cv.notify_one();
        worker.join();
    }
};

void Runtime::SplitPipeDeleter::operator()(SplitPipe* p) const { delete p; }

bool Runtime::pipeline_slot_inflight(int b) const {
    return split_pipe_ && split_pipe_->slot_inflight(b);
}

void Runtime::stop_split_pipeline() {
    if (split_pipe_) {
        split_pipe_->shutdown();
        split_pipe_.reset();
    }
}

namespace {

struct DraftPlan {
    std::vector<basalt::model::ModelSession*> ds;
    std::vector<int32_t> anchors;
    std::vector<int64_t> dpos;
    std::vector<int> dn;
};

}  // namespace

bool Runtime::drain_split_pipeline() {
    if (!split_pipe_ || !split_pipe_->has_inflight()) return true;
    std::unique_ptr<SplitPipeJob> job = split_pipe_->wait_stage1();
    if (!job) return true;
    if (!job->res.ok()) {
        basalt::log::error("basalt serve", "%s", job->res.message.c_str());
        std::printf("ERR %s\n", job->res.message.c_str());
        std::fflush(stdout);
        return false;
    }
    std::vector<int> kept;
    DraftPlan dp;
    kept.reserve(job->slots.size());
    for (size_t k = 0; k < job->slots.size(); ++k) {
        const int b = job->slots[k];
        job->wins[k].round0 = job->t0;
        job->wins[k].solo = job->n_act == 1;
        if (!slot_window_accept(b, job->wins[k])) return false;
        kept.push_back(job->wins[k].kept);
        if (job->confident && job->wins[k].want > 0) job->wins[k].want = kSpecMax;
        else
            job->wins[k].want =
                std::min(job->wins[k].want, std::min(job->per_slot_cap - 1, std::max(0, (job->spec_cap + job->share - 1) / job->share - 1)));
        if (job->wins[k].want > 0) {
            const BSlot& sl = bs[(size_t) b];
            dp.ds.push_back(&slot_session(b));
            dp.anchors.push_back(sl.x);
            dp.dpos.push_back(sl.p);
            dp.dn.push_back(job->wins[k].want);
        }
    }
    if (const basalt::model::Result r = job->ss[0]->decode_kept(job->ss.data(), kept.data(), (int) job->ss.size()); !r.ok()) {
        basalt::log::error("basalt serve", "%s", r.message.c_str());
        std::printf("ERR %s\n", r.message.c_str());
        std::fflush(stdout);
        return false;
    }
    if (!dp.ds.empty()) {
        const basalt::model::Result r =
            dp.ds[0]->draft_batch(dp.ds.data(), dp.anchors.data(), dp.dpos.data(), dp.dn.data(), (int) dp.ds.size());
        if (!r.ok() && r.status != basalt::model::Status::NotImplemented) {
            basalt::log::error("basalt serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            std::fflush(stdout);
            return false;
        }
        for (size_t k = 0; k < job->slots.size(); ++k) job->wins[k].drafting = r.ok() && job->wins[k].want > 0;
    }
    stats_lookups_end();
    for (size_t k = 0; k < job->slots.size(); ++k)
        if (!slot_window_end(job->slots[k], job->wins[k])) return false;
    return true;
}

// One window of every ready active slot.  A model that does not batch decodes them one session at a time: the slot's drafts
// as a solo window takes them, then the drafts of its next window, which run while its tokens go out.  A model that does
// packs the windows into groups of at most batch_rows() rows (first fit); a group of several runs as one batch through the
// weights, a lone window as a solo one; each group's sessions learn the rows they keep, then draft as one pass, and every
// slot then finishes as above.  On a 2-card split model that supports stage0/stage1 pipelining, >= 2 active decoding slots
// split into two balanced microbatches so card 0 (stage 0 + drafting) overlaps card 1 (stage 1) continuously across rounds.
bool Runtime::batch_round() {
    if (o.conversation_cache_prefault_mib > 0) {
        int largest = -1;
        for (int b = 0; b < (int) bs.size(); ++b)
            if (bs[(size_t) b].active && !bs[(size_t) b].swapped &&
                (largest < 0 || bs[(size_t) b].p > bs[(size_t) largest].p)) largest = b;
        if (largest >= 0) set_park_prefault_target(bs[(size_t) largest].p, false, largest);
    }
    // the command thread's work between two rounds (decode_gaps.hpp): the span from the last round's end to here;
    // counted here rather than in dispatch(), so the prompt reads' next_batch_window rounds are counted too
    if (round_end_.time_since_epoch().count() != 0)
        gap_between_ms += std::chrono::duration<double, std::milli>(Clock::now() - round_end_).count();
    struct RoundOut {
        Runtime& rt;
        ~RoundOut() { rt.round_end_ = Clock::now(); }   // the round ends on the way out, at any return point
    } const round_out{*this};
    return batch_round_impl(nullptr);
}

// A decode-only invocation consumes an already admitted set of slots. It never polls commands,
// replans prefill, touches its caller's burst credit or re-enters the split pipeline.
bool Runtime::batch_round_impl(const std::vector<int>* decode_only) {
    const auto failed = [&](const std::string& m) {
        basalt::log::error("basalt serve", "%s", m.c_str());
        std::printf("ERR %s\n", m.c_str());
        std::fflush(stdout);
        return false;
    };
    const auto use_draft_cost = [&](const basalt::model::ModelSession& s, int slots) {
        if (o.reproducible || s.max_window() <= 1 || s.split_pipeline_capable()) return false;
        const int b = s.batch_rows();
        if (slots > (int) basalt::kernels::kWindowSegsMax || (b > 0 && s.round_rows(slots) > b)) return false;
        if (s.full_draft_windows(slots)) return draft_cost_on();
        return s.measured_rounds() && s.routed_experts().first > 0;
    };
    const auto plan_windows = [&](const std::vector<int>& slots_in, int total_act, int cap, std::vector<SlotWin>& wins,
                                  std::vector<int>& rows, int& spec_cap, int& per_slot_cap, bool& confident, int share_slots,
                                  bool use_dcost) {
        constexpr int kShortSpecCap = 16;
        constexpr int kLongSpecCap = 96;
        const int n_local = (int) slots_in.size();
        const int slot_cap_by_n = total_act >= 24 ? 2 : total_act >= 6 ? 3 : total_act >= 2 ? 5 : cap;
        spec_cap = cap;
        per_slot_cap = std::min(cap, slot_cap_by_n);
        wins.resize(slots_in.size());
        rows.resize(slots_in.size());
        confident = false;
        const BSlot& s0 = bs[(size_t) slots_in[0]];
        if (use_dcost && total_act > 1) {
            // the draft rows the windows' cost model prices best, taken in order of their chance
            const basalt::model::ModelSession& sess0 = slot_session(slots_in[0]);
            const int most = std::max(1, sess0.max_window());
            std::vector<std::vector<double>> joint(slots_in.size());
            for (int i = 0; i < n_local; ++i) {
                const int b = slots_in[(size_t) i];
                const BSlot& sl = bs[(size_t) b];
                const int own_lim = slot_session(b).window_limit(sl.p);
                const int lim = (int) std::min<int64_t>(
                    {(int64_t) sl.n_dr, (int64_t) most - 1, std::max<int64_t>(0, slot_context(b) - sl.p - 1),
                     own_lim > 0 ? (int64_t) std::max(0, own_lim - 1) : INT64_MAX});
                double all = 1.0;
                for (int k = 0; k < lim; ++k) joint[(size_t) i].push_back(all *= bpolicy->chance_rate(sl.dprob[k]));
            }
            const auto trim_rows = [&](int r) { return sess0.window_rows_class(r); };
            const std::vector<int> share = dcost.shares(joint, most, cap, trim_rows);
            per_slot_cap = most;
            for (int i = 0; i < n_local; ++i) {
                wins[(size_t) i].confident = true;
                wins[(size_t) i].cost_planned = true;
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], share[(size_t) i]);
                rows[(size_t) i] = wins[(size_t) i].T;
            }
        } else if (slot_session(slots_in[0]).full_draft_windows(total_act)) {   // every slot its whole window, within the round's rows
            per_slot_cap = full_window_rows(cap, share_slots);
            for (int i = 0; i < n_local; ++i) {
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], per_slot_cap);
                rows[(size_t) i] = wins[(size_t) i].T;
            }
            const std::vector<int> share = batch_fair_shares(rows, std::max(n_local, cap * n_local / std::max(1, total_act)));
            for (int i = 0; i < n_local; ++i)
                if (share[(size_t) i] < rows[(size_t) i]) {
                    slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], share[(size_t) i]);
                    rows[(size_t) i] = wins[(size_t) i].T;
                }
        } else if (slot_session(slots_in[0]).own_window(s0.dprob, s0.n_dr) > 0) {
            int64_t max_pos = 0;
            for (int i = 0; i < n_local; ++i) max_pos = std::max(max_pos, bs[(size_t) slots_in[(size_t) i]].p);
            spec_cap = max_pos >= 4096 ? std::min(cap, kLongSpecCap) : std::min(cap, kShortSpecCap);
            const int row_cap = std::min(cap, std::max(n_local, spec_cap));
            per_slot_cap = std::min(row_cap, slot_cap_by_n);
            for (int i = 0; i < n_local; ++i) {
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], per_slot_cap);
                rows[(size_t) i] = wins[(size_t) i].T;
            }
            const std::vector<int> share = batch_fair_shares(rows, row_cap);
            for (int i = 0; i < n_local; ++i)
                if (share[(size_t) i] < rows[(size_t) i]) {
                    slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], share[(size_t) i]);
                    rows[(size_t) i] = wins[(size_t) i].T;
                }
        } else {
            confident = total_act > 1;
            if (confident) per_slot_cap = std::min(cap, kSpecMax + 1);
            std::vector<std::vector<double>> joint(slots_in.size());
            for (int i = 0; i < n_local; ++i) {
                const BSlot& sl = bs[(size_t) slots_in[(size_t) i]];
                double all = 1.0;
                const int max_k = std::min(sl.n_dr, std::max(0, per_slot_cap - 1));
                for (int k = 0; k < max_k; ++k) joint[(size_t) i].push_back(all *= bpolicy->chance_rate(sl.dprob[k]));
            }
            const std::vector<int> share =
                confident ? batch_confident_shares(joint, (int) bs.size(), cap, total_act) : batch_shares(joint, cap);
            for (int i = 0; i < n_local; ++i) {
                wins[(size_t) i].confident = confident;
                slot_window_begin(slots_in[(size_t) i], wins[(size_t) i], std::min(share[(size_t) i], per_slot_cap));
                rows[(size_t) i] = wins[(size_t) i].T;
            }
        }
    };
    const auto make_job = [&](const std::vector<int>& slots_in, std::vector<SlotWin>& wins_in, const std::vector<size_t>& group,
                              int spec_cap, int per_slot_cap, int n_act, bool confident) {
        auto job = std::make_unique<SplitPipeJob>();
        job->t0 = Clock::now();
        job->spec_cap = spec_cap;
        job->per_slot_cap = per_slot_cap;
        job->n_act = n_act;
        job->share = n_act;
        job->confident = confident;
        job->slots.reserve(group.size());
        job->wins.reserve(group.size());
        job->ss.reserve(group.size());
        job->rq.reserve(group.size());
        for (const size_t i : group) {
            job->slots.push_back(slots_in[i]);
            job->wins.push_back(std::move(wins_in[i]));
            job->ss.push_back(&slot_session(slots_in[i]));
        }
        for (size_t k = 0; k < job->wins.size(); ++k) {
            rebind_win_ptrs(job->wins[k]);
            job->rq.push_back(job->wins[k].d);
        }
        return job;
    };
    // Phase A of completing a finished stage-1 job (runs while card 1 is idle, so grammar/logprobs/decode_kept are race-free).
    const auto accept_job = [&](SplitPipeJob& job, DraftPlan& dp) -> bool {
        if (!job.res.ok()) return failed(job.res.message);
        std::vector<int> kept;
        kept.reserve(job.slots.size());
        for (size_t k = 0; k < job.slots.size(); ++k) {
            const int b = job.slots[k];
            job.wins[k].round0 = job.t0;
            job.wins[k].solo = job.n_act == 1;
            if (!slot_window_accept(b, job.wins[k])) return false;
            kept.push_back(job.wins[k].kept);
            if (job.confident && job.wins[k].want > 0) job.wins[k].want = kSpecMax;
            else
                job.wins[k].want =
                    std::min(job.wins[k].want, std::min(job.per_slot_cap - 1, std::max(0, (job.spec_cap + job.share - 1) / job.share - 1)));
            if (job.wins[k].want > 0) {
                const BSlot& sl = bs[(size_t) b];
                dp.ds.push_back(&slot_session(b));
                dp.anchors.push_back(sl.x);
                dp.dpos.push_back(sl.p);
                dp.dn.push_back(job.wins[k].want);
            }
        }
        if (const basalt::model::Result r = job.ss[0]->decode_kept(job.ss.data(), kept.data(), (int) job.ss.size()); !r.ok())
            return failed(r.message);
        stats_lookups_end();
        return true;
    };
    // Phase B of completing a finished stage-1 job (runs on card 0 concurrently with the next microbatch's card-1 stage 1).
    const auto draft_and_end_job = [&](SplitPipeJob& job, DraftPlan& dp, bool card1_busy) -> bool {
        if (!dp.ds.empty()) {
            for (basalt::model::ModelSession* s : dp.ds) s->set_split_pipeline_overlap(card1_busy);
            const basalt::model::Result r =
                dp.ds[0]->draft_batch(dp.ds.data(), dp.anchors.data(), dp.dpos.data(), dp.dn.data(), (int) dp.ds.size());
            for (basalt::model::ModelSession* s : dp.ds) s->set_split_pipeline_overlap(false);
            if (!r.ok() && r.status != basalt::model::Status::NotImplemented) return failed(r.message);
            for (size_t k = 0; k < job.slots.size(); ++k) job.wins[k].drafting = r.ok() && job.wins[k].want > 0;
        }
        for (size_t k = 0; k < job.slots.size(); ++k)
            if (!slot_window_end(job.slots[k], job.wins[k])) return false;
        return true;
    };

    // Steady-state split-pipeline continuation: an earlier microbatch is already running stage 1 on card 1.
    if (!decode_only && split_pipe_ && split_pipe_->has_inflight()) {
        std::vector<int> avail;
        bool any_reading = false;
        for (int b = 0; b < (int) bs.size(); ++b) {
            if (split_pipe_->slot_inflight(b)) continue;
            if (bs[(size_t) b].active && bs[(size_t) b].stop) {
                end_slot(b, "cancel");
                std::fflush(stdout);
                continue;
            }
            if (bs[(size_t) b].active && slot_ready(b)) {
                avail.push_back(b);
                if (!bs[(size_t) b].pend.empty()) any_reading = true;
            }
        }
        const auto all_pipe_ok = [&](const std::vector<int>& ss) {
            return !ss.empty() && std::all_of(ss.begin(), ss.end(), [&](int b) { return slot_session(b).split_pipeline_capable(); });
        };
        const int cap = !avail.empty() ? slot_session(avail[0]).batch_rows() : 0;
        if (!avail.empty() && !any_reading && all_pipe_ok(avail)) {
            if (cap <= 0) {
                // Non-batching split model: pick the next slot round-robin after the in-flight one.
                const int prev_slot = split_pipe_->cur->slots[0];
                int next_b = avail[0];
                for (int b : avail)
                    if (b > prev_slot) {
                        next_b = b;
                        break;
                    }
                std::vector<int> one_slot{next_b};
                std::vector<SlotWin> one_win(1);
                slot_window_begin(next_b, one_win[0], 1 << 20);
                auto next_job = make_job(one_slot, one_win, {0}, 1 << 20, 1 << 20, 1, false);
                const basalt::model::Result r0 =
                    next_job->ss[0]->decode_batch_stage0(next_job->ss.data(), next_job->rq.data(), 1);
                std::unique_ptr<SplitPipeJob> prev = split_pipe_->wait_stage1();
                if (!r0.ok()) return failed(r0.message);
                DraftPlan dp;
                if (!accept_job(*prev, dp)) return false;
                if (prev->ss[0]->split_pipeline_draft_on_stage1()) {
                    if (!draft_and_end_job(*prev, dp, /*card1_busy=*/false)) return false;
                    stats_lookups_begin();
                    split_pipe_->launch(std::move(next_job));
                    return true;
                }
                stats_lookups_begin();
                split_pipe_->launch(std::move(next_job));
                return draft_and_end_job(*prev, dp, /*card1_busy=*/true);
            }
            const int total_act = (int) avail.size() + (int) split_pipe_->cur->slots.size();
            std::vector<SlotWin> wins;
            std::vector<int> rows;
            int spec_cap = 0, per_slot_cap = 0;
            bool confident = false;
            const bool full = slot_session(avail[0]).full_draft_windows(total_act);
            const int micro_cap = pipeline_job_cap(cap, (int) avail.size(), total_act, full);
            const int share = pipeline_share_slots((int) avail.size(), total_act, full);
            plan_windows(avail, total_act, micro_cap, wins, rows, spec_cap, per_slot_cap, confident, share, false);
            const std::vector<std::vector<size_t>> groups = batch_groups(rows, cap);
            if (groups.size() == 1) {
                auto next_job = make_job(avail, wins, groups[0], spec_cap, per_slot_cap, total_act, confident);
                next_job->share = share;
                // Run stage 0 of `avail` on card 0 concurrently with the in-flight stage 1 on card 1.
                const basalt::model::Result r0 =
                    next_job->ss[0]->decode_batch_stage0(next_job->ss.data(), next_job->rq.data(), (int) next_job->ss.size());
                std::unique_ptr<SplitPipeJob> prev = split_pipe_->wait_stage1();
                if (!r0.ok()) return failed(r0.message);
                DraftPlan dp;
                if (!accept_job(*prev, dp)) return false;
                if (prev->ss[0]->split_pipeline_draft_on_stage1()) {
                    if (!draft_and_end_job(*prev, dp, /*card1_busy=*/false)) return false;
                    stats_lookups_begin();
                    split_pipe_->launch(std::move(next_job));
                    return true;
                }
                stats_lookups_begin();
                split_pipe_->launch(std::move(next_job));
                return draft_and_end_job(*prev, dp, /*card1_busy=*/true);
            }
        }
        // Fallback / drain: finish the in-flight microbatch cleanly, then handle remaining slots normally below.
        if (!drain_split_pipeline()) return false;
    }

    std::vector<int> act;
    bool any_reading = false;
    if (decode_only) act = *decode_only;
    else for (int b = 0; b < (int) bs.size(); ++b) {
        // a stopped request ends before another window feeds a token: the solo loop ends at the window boundary the same
        // way, so what the slot keeps is the tokens its client saw (the client continues the conversation from there)
        if (bs[(size_t) b].active && bs[(size_t) b].stop) {
            end_slot(b, "cancel");
            std::fflush(stdout);
            continue;
        }
        if (bs[(size_t) b].active) {
            if (slot_ready(b)) {
                act.push_back(b);
                if (!bs[(size_t) b].pend.empty()) any_reading = true;
            } else {
                bs[(size_t) b].gap_armed = false;   // a KV wait is not a judged gap: its next window starts fresh
            }
        }
    }
    if (act.empty()) return true;
    bool deduct_pp_burst = false;
    if (!decode_only && !any_reading) pp_decode_budget_ms_ = 0.0;
    // Ragged multi-slot concurrent prefill phase (for models exposing prefill_batch_rows() > 0).
    if (any_reading) {
        const int pb_cap = slot_session(act[0]).prefill_batch_rows();
        if (pb_cap > 0) {
            std::vector<int> reading_slots, decoding_slots;
            reading_slots.reserve(act.size());
            decoding_slots.reserve(act.size());
            for (int b : act) {
                if (!bs[(size_t) b].pend.empty()) reading_slots.push_back(b);
                else decoding_slots.push_back(b);
            }
            if (decoding_slots.empty()) pp_decode_budget_ms_ = 0.0;
            std::vector<int> avail(reading_slots.size(), 0);
            int64_t total_avail = 0;
            for (size_t i = 0; i < reading_slots.size(); ++i) {
                const BSlot& sl = bs[(size_t) reading_slots[i]];
                const int64_t stop_at = sl.pend_root > sl.p ? sl.pend_root : (sl.pend_check > sl.p ? sl.pend_check : -1);
                int av = (int) sl.pend.size();
                if (stop_at > sl.p) av = (int) std::min<int64_t>(av, stop_at - sl.p);
                avail[i] = av;
                total_avail += av;
            }
            static const int ragged_min_rows = [] {
                const char* e = std::getenv("MISTRAL5_RAGGED_MIN_ROWS");
                return e && e[0] ? std::max(1, std::atoi(e)) : 32;
            }();
            static const int ragged_decode_budget_env = [] {
                const char* e = std::getenv("MISTRAL5_RAGGED_DECODE_BUDGET");
                return e && e[0] ? std::max(64, std::atoi(e)) : 0;
            }();
            static const double pp_decode_ratio = [] {
                const char* e = std::getenv("MISTRAL5_PP_DECODE_RATIO");
                return e && e[0] ? std::max(0.0, std::atof(e)) : 0.50;
            }();
            static const double pp_decode_min_ms = [] {
                const char* e = std::getenv("MISTRAL5_PP_DECODE_MIN_MS");
                return e && e[0] ? std::max(0.0, std::atof(e)) : 25.0;
            }();
            static const double pp_decode_max_ms = [] {
                const char* e = std::getenv("MISTRAL5_PP_DECODE_MAX_MS");
                return e && e[0] ? std::max(0.0, std::atof(e)) : 100.0;
            }();
            static const int64_t ragged_long_ctx = [] {
                const char* e = std::getenv("MISTRAL5_RAGGED_LONG_CTX");
                return e && e[0] ? std::max<int64_t>(0, std::atoll(e)) : 131072;
            }();
            static const int verdict_mixed_budget = [] {
                const char* e = std::getenv("MISTRAL5_VERDICT_MIXED_BUDGET");
                return e && e[0] ? std::max(64, std::atoi(e)) : 1024;
            }();
            static const double verdict_decode_ratio = [] {
                const char* e = std::getenv("MISTRAL5_VERDICT_DECODE_RATIO");
                return e && e[0] ? std::max(0.0, std::atof(e)) : 0.30;
            }();
            static const double verdict_decode_min_ms = [] {
                const char* e = std::getenv("MISTRAL5_VERDICT_DECODE_MIN_MS");
                return e && e[0] ? std::max(0.0, std::atof(e)) : 20.0;
            }();
            static const double verdict_decode_max_ms = [] {
                const char* e = std::getenv("MISTRAL5_VERDICT_DECODE_MAX_MS");
                return e && e[0] ? std::max(0.0, std::atof(e)) : 50.0;
            }();
            static const int verdict_max_streak = [] {
                const char* e = std::getenv("MISTRAL5_VERDICT_MAX_STREAK");
                return e && e[0] ? std::max(0, std::atoi(e)) : 4;
            }();
            if (total_avail > ragged_min_rows && !decoding_slots.empty() && pp_decode_budget_ms_ > 0.0) {
                // Time-sliced decode burst: strip reading slots so they do not fall through as forced decode rows.
                act = std::move(decoding_slots);
                any_reading = false;
                deduct_pp_burst = true;
            } else if (total_avail > ragged_min_rows) {
                bool any_verdict_reading = false;
                bool has_nv_reading = false;
                bool has_long_nv_reading = false;
                for (size_t i = 0; i < reading_slots.size(); ++i) {
                    if (avail[i] <= 0) continue;
                    const BSlot& sl = bs[(size_t) reading_slots[i]];
                    if (sl.verdict) {
                        any_verdict_reading = true;
                    } else {
                        has_nv_reading = true;
                        if (ragged_long_ctx > 0 && sl.p >= ragged_long_ctx) has_long_nv_reading = true;
                    }
                }
                const bool force_chat_turn =
                    verdict_max_streak > 0 && any_verdict_reading && has_nv_reading &&
                    verdict_prefill_streak_ >= verdict_max_streak;
                std::vector<int> sched_slots = reading_slots;
                std::vector<int> sched_avail = avail;
                int64_t sched_total_avail = total_avail;
                // Under sustained Verdict traffic, guarantee waiting chat slots periodic progress.
                if (decoding_slots.empty() && any_verdict_reading && has_nv_reading && force_chat_turn) {
                    sched_slots.clear();
                    sched_avail.clear();
                    sched_total_avail = 0;
                    for (size_t i = 0; i < reading_slots.size(); ++i) {
                        const BSlot& sl = bs[(size_t) reading_slots[i]];
                        if (sl.verdict || avail[i] <= 0) continue;
                        sched_slots.push_back(reading_slots[i]);
                        sched_avail.push_back(avail[i]);
                        sched_total_avail += avail[i];
                    }
                } else if (decoding_slots.empty() && any_verdict_reading && has_long_nv_reading) {
                    // In pure prefill with Verdict + a long-context (128k+) chat slot, keep this round Verdict-only
                    // so a 200k attention pass on Lane 1 never stalls Verdict items on Lane 0.
                    sched_slots.clear();
                    sched_avail.clear();
                    sched_total_avail = 0;
                    for (size_t i = 0; i < reading_slots.size(); ++i) {
                        const BSlot& sl = bs[(size_t) reading_slots[i]];
                        if (!sl.verdict || avail[i] <= 0) continue;
                        sched_slots.push_back(reading_slots[i]);
                        sched_avail.push_back(avail[i]);
                        sched_total_avail += avail[i];
                    }
                }
                const int pb_lanes = std::max(1, slot_session(act[0]).prefill_batch_lanes());
                const int need_lanes = (int) ((sched_total_avail + pb_cap - 1) / pb_cap);
                const int active_lanes = (decoding_slots.empty() && sched_total_avail > pb_cap)
                                             ? std::min<int>({pb_lanes, (int) sched_slots.size(), need_lanes})
                                             : 1;
                const size_t nr = sched_slots.size();
                std::vector<int> alloc(nr, 0);
                std::vector<int> slot_lane(nr, 0);
                bool chunk_verdict_only = false;
                const bool prioritize_verdict = any_verdict_reading && !force_chat_turn;
                const bool adaptive = !decoding_slots.empty() && !o.reproducible && ragged_decode_budget_env == 0;
                PrefillPacer& chat = has_long_nv_reading ? pp_long_ : pp_chat_;
                int adaptive_cap = pb_cap;
                if (adaptive) {
                    const int initial = has_long_nv_reading ? 256 : 512;
                    const int limit = prioritize_verdict ? pp_verdict_.limit(1024) : chat.limit(initial);
                    adaptive_cap = std::min(pb_cap, limit);
                }
                if (active_lanes == 1) {
                    std::vector<RaggedSlotInfo> infos(nr);
                    for (size_t i = 0; i < nr; ++i) {
                        const BSlot& sl = bs[(size_t) sched_slots[i]];
                        infos[i] = {sched_avail[i], sl.p, sl.verdict};
                    }
                    const RaggedSingleLanePlan plan = plan_ragged_single_lane(
                        infos, !decoding_slots.empty(), adaptive_cap,
                        adaptive && !prioritize_verdict ? adaptive_cap : ragged_decode_budget_env,
                        verdict_mixed_budget, ragged_long_ctx, force_chat_turn);
                    alloc = plan.alloc;
                    chunk_verdict_only = plan.verdict_only;
                } else {
                    static uint64_t ragged_rot = 0;
                    const size_t rot = (size_t) (ragged_rot++ % nr);
                    std::vector<size_t> order(nr);
                    for (size_t k = 0; k < nr; ++k) order[k] = (k + rot) % nr;
                    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b_idx) {
                        const bool va = bs[(size_t) sched_slots[a]].verdict;
                        const bool vb = bs[(size_t) sched_slots[b_idx]].verdict;
                        if (va != vb) return va;
                        return std::min(sched_avail[a], pb_cap) > std::min(sched_avail[b_idx], pb_cap);
                    });
                    std::vector<std::vector<size_t>> bins((size_t) active_lanes);
                    std::vector<int64_t> bin_avail((size_t) active_lanes, 0);
                    for (size_t idx : order) {
                        const int cap_i = std::min(sched_avail[idx], pb_cap);
                        if (cap_i <= 0) continue;
                        int best = 0;
                        for (int p = 1; p < active_lanes; ++p)
                            if (bin_avail[(size_t) p] < bin_avail[(size_t) best]) best = p;
                        bins[(size_t) best].push_back(idx);
                        bin_avail[(size_t) best] += cap_i;
                        slot_lane[idx] = best;
                    }
                    for (int p = 0; p < active_lanes; ++p) {
                        int rem = pb_cap;
                        while (rem > 0) {
                            int active_r = 0;
                            for (size_t i : bins[(size_t) p])
                                if (alloc[i] < std::min(sched_avail[i], pb_cap)) ++active_r;
                            if (active_r == 0) break;
                            const int share = std::max(1, rem / active_r);
                            for (size_t i : bins[(size_t) p]) {
                                if (rem <= 0) break;
                                const int cap_i = std::min(sched_avail[i], pb_cap);
                                if (alloc[i] >= cap_i) continue;
                                const int add = std::min({share, cap_i - alloc[i], rem});
                                alloc[i] += add;
                                rem -= add;
                            }
                        }
                    }
                }
                std::vector<std::vector<int32_t>> tok_bufs;
                std::vector<basalt::model::ModelSession*> ss;
                std::vector<basalt::model::PrefillRequest> preqs;
                std::vector<int> run_slots;
                tok_bufs.reserve(nr);
                ss.reserve(nr);
                preqs.reserve(nr);
                run_slots.reserve(nr);
                for (size_t i = 0; i < nr; ++i) {
                    if (alloc[i] <= 0) continue;
                    const int b = sched_slots[i];
                    BSlot& sl = bs[(size_t) b];
                    const int T = alloc[i];
                    std::vector<int32_t> tb((size_t) T);
                    tb[0] = sl.x;
                    std::copy(sl.pend.begin(), sl.pend.begin() + (T - 1), tb.begin() + 1);
                    tok_bufs.push_back(std::move(tb));
                    ss.push_back(&slot_session(b));
                    basalt::model::PrefillRequest req;
                    req.tokens = tok_bufs.back().data();
                    req.n_tokens = T;
                    req.pos = sl.p;
                    req.prefill_lane = slot_lane[i];
                    preqs.push_back(req);
                    run_slots.push_back(b);
                }
                if (!run_slots.empty()) {
                    chunk_verdict_only = true;
                    for (int b : run_slots) {
                        slot_session(b).set_verdict(bs[(size_t) b].verdict);
                        if (!bs[(size_t) b].verdict) chunk_verdict_only = false;
                    }
                    double beside_ms = 0, standalone_ms = 0;
                    bool decode_ok = true;
                    bool overlapped = false;
                    if (pb_lanes > 1 && !decoding_slots.empty() && !o.reproducible) {
                        preqs.front().decode_beside = [&] {
                            if (!decode_ok || decoding_slots.empty() || beside_ms >= 100.0) return false;
                            for (int b : decoding_slots)
                                if (!slot_session(b).can_decode_beside(bs[(size_t) b].p)) return false;
                            const auto start = Clock::now();
                            overlapped = true;
                            if (decoding_slots.size() < decode_window_ms_.size())
                                standalone_ms += decode_window_ms_[decoding_slots.size()];
                            decode_ok = batch_round_impl(&decoding_slots);
                            beside_ms += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                            std::erase_if(decoding_slots, [&](int b) { return !bs[(size_t) b].active; });
                            return decode_ok && !decoding_slots.empty();
                        };
                    }
                    const Clock::time_point pt0 = Clock::now();
                    const basalt::model::Result pr = ss[0]->prefill_batch(ss.data(), preqs.data(), (int) run_slots.size());
                    const Clock::time_point pt1 = Clock::now();
                    const double batch_ms = std::chrono::duration<double, std::milli>(pt1 - pt0).count();
                    gap_work_ms += std::max(0.0, batch_ms - beside_ms);
                    if (!decode_ok) return false;
                    if (pr.status == basalt::model::Status::Refused) {
                        basalt::log::warn("basalt serve",
                                          "ragged prefill refused (%s); falling back to decode windows for this round",
                                          pr.message.c_str());
                    } else if (!pr.ok()) {
                        return failed(pr.message);
                    } else {
                        int64_t batch_toks = 0;
                        for (size_t i = 0; i < run_slots.size(); ++i) batch_toks += preqs[i].n_tokens;
                        const double batch_tok_s = batch_ms > 0.0 ? 1000.0 * (double) batch_toks / batch_ms : 0.0;
                        bool emitted_bpl = false;
                        for (size_t i = 0; i < run_slots.size(); ++i) {
                            const int b = run_slots[i];
                            BSlot& sl = bs[(size_t) b];
                            const int T = preqs[i].n_tokens;
                            sl.ids.insert(sl.ids.end(), tok_bufs[i].begin(), tok_bufs[i].end());
                            if (sl.sfx)
                                for (int j = 0; j < T; ++j) sl.sfx->append(sl.pend[(size_t) j]);
                            sl.p += T;
                            sl.x = sl.pend[(size_t) T - 1];
                            sl.pend.erase(sl.pend.begin(), sl.pend.begin() + T);
                            sl.pend_read_n += T;
                            sl.pend_read_ms += batch_ms;
                            sl.pend_prompt_ms += batch_ms;
                            sl.gap_armed = false;
                            if (auto& first = sl.first_token_timing; first && !first->emitted) {
                                if (pt0 >= first->last) first->mark(FirstTokenTiming::Other, pt0);
                                first->mark(FirstTokenTiming::Read, pt1);
                            }
                            if (sl.p == sl.pend_root) {
                                const Clock::time_point ckpt0 = Clock::now();
                                if (!slot_turn_checkpoint(b, /*is_root=*/true)) {
                                    basalt::log::error("basalt serve", "saving a conversation checkpoint failed: %s", err.c_str());
                                    std::printf("ERR saving a conversation checkpoint failed: %s\n", err.c_str());
                                    std::fflush(stdout);
                                    return false;
                                }
                                if (!sl.pend.empty() || sl.verdict) ckd_finish();
                                if (sl.verdict) {
                                    std::printf("BCK %d %lld\n", b, (long long) sl.p);
                                    std::fflush(stdout);
                                }
                                sl.pend_prompt_ms += std::chrono::duration<double, std::milli>(Clock::now() - ckpt0).count();
                                sl.pend_root = -1;
                                if (auto& first = sl.first_token_timing; first && !first->emitted)
                                    first->mark(FirstTokenTiming::Checkpoint, Clock::now());
                            }
                            if (sl.p == sl.pend_check) {
                                const Clock::time_point ckpt0 = Clock::now();
                                if (!slot_turn_checkpoint(b, /*is_root=*/false)) {
                                    basalt::log::error("basalt serve", "saving a conversation checkpoint failed: %s", err.c_str());
                                    std::printf("ERR saving a conversation checkpoint failed: %s\n", err.c_str());
                                    std::fflush(stdout);
                                    return false;
                                }
                                if (!sl.pend.empty()) ckd_finish();
                                sl.pend_prompt_ms += std::chrono::duration<double, std::milli>(Clock::now() - ckpt0).count();
                                sl.pend_check = -1;
                                if (auto& first = sl.first_token_timing; first && !first->emitted)
                                    first->mark(FirstTokenTiming::Checkpoint, Clock::now());
                            }
                            if (sl.pend.empty()) {
                                sl.t0 = Clock::now();
                                if (sl.pend_deferred) ++sl.pend_read_n;
                                decoding_slots.push_back(b);
                            }
                            const Clock::time_point now_pl = Clock::now();
                            if (sl.pend_deferred &&
                                (sl.pend.empty() || std::chrono::duration<double, std::milli>(now_pl - sl.pend_pl_at).count() >= 250.0)) {
                                sl.pend_pl_at = now_pl;
                                std::printf("BPL %d %lld %lld %.0f %.1f\n", b, (long long) sl.p, (long long) sl.pend_prompt_n,
                                            sl.pend_pre_prompt_ms + sl.pend_prompt_ms, batch_tok_s);
                                emitted_bpl = true;
                            }
                        }
                        if (emitted_bpl) std::fflush(stdout);
                        bool still_reading = false;
                        for (int b : reading_slots)
                            if (!bs[(size_t) b].pend.empty()) {
                                still_reading = true;
                                break;
                            }
                        if (!decoding_slots.empty() && still_reading) {
                            if (adaptive)
                                (chunk_verdict_only ? pp_verdict_ : chat).observe((int) batch_toks, batch_ms, overlapped);
                            pp_decode_budget_ms_ = chunk_verdict_only
                                                       ? mixed_decode_burst_ms(batch_ms, verdict_decode_ratio,
                                                                               verdict_decode_min_ms, verdict_decode_max_ms)
                                                       : mixed_decode_burst_ms(batch_ms, pp_decode_ratio, pp_decode_min_ms,
                                                                               pp_decode_max_ms);
                            deduct_pp_burst = (pp_decode_budget_ms_ > 0.0);
                        } else {
                            pp_decode_budget_ms_ = 0.0;
                        }
                        int chat_rows = 0;
                        for (size_t i = 0; i < nr; ++i)
                            if (!bs[(size_t) sched_slots[i]].verdict) chat_rows += alloc[i];
                        if (any_verdict_reading && has_nv_reading && chat_rows < 64 && !force_chat_turn)
                            ++verdict_prefill_streak_;
                        else verdict_prefill_streak_ = 0;
                        if (overlapped) {
                            if (!pp_overlap_logged_[chunk_verdict_only]) {
                                basalt::log::info("basalt batch", "%s prefill (%lld rows, %.1f ms) ran alongside %.1f ms of decode",
                                                  chunk_verdict_only ? "Verdict" : "chat", (long long) batch_toks, batch_ms, beside_ms);
                                pp_overlap_logged_[chunk_verdict_only] = true;
                            }
                            pp_decode_budget_ms_ = remaining_decode_credit(pp_decode_budget_ms_, batch_ms, beside_ms, standalone_ms);
                            return true;   // re-admit decoders after advancing them beside this chunk
                        }
                        if (decoding_slots.empty()) return true;
                        act = std::move(decoding_slots);
                        any_reading = false;
                    }
                }
            }
        }
    }
    struct PpBurstDeduct {
        double& budget;
        bool active;
        Clock::time_point t0;
        ~PpBurstDeduct() {
            if (!active) return;
            const double spent_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            budget = std::max(0.0, budget - spent_ms);
        }
    } pp_burst_deduct{pp_decode_budget_ms_, deduct_pp_burst, Clock::now()};
    lone_round = act.size() == 1;
    const auto all_act_pipe_ok = [&] {
        return std::all_of(act.begin(), act.end(), [&](int b) { return slot_session(b).split_pipeline_capable(); });
    };
    const auto ms_since = [](const Clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };
    const int batch_cap = slot_session(act[0]).batch_rows();
    if (batch_cap <= 0) {
        if (act.size() >= 2 && !any_reading && all_act_pipe_ok()) {
            if (!split_pipe_) split_pipe_.reset(new SplitPipe());
            std::vector<int> sa{act[0]}, sb{act[1]};
            std::vector<SlotWin> wa(1), wb(1);
            slot_window_begin(act[0], wa[0], 1 << 20);
            slot_window_begin(act[1], wb[0], 1 << 20);
            auto job_a = make_job(sa, wa, {0}, 1 << 20, 1 << 20, 1, false);
            auto job_b = make_job(sb, wb, {0}, 1 << 20, 1 << 20, 1, false);
            stats_lookups_begin();
            if (const basalt::model::Result r0 = job_a->ss[0]->decode_batch_stage0(job_a->ss.data(), job_a->rq.data(), 1); !r0.ok())
                return failed(r0.message);
            split_pipe_->launch(std::move(job_a));
            const basalt::model::Result r0b = job_b->ss[0]->decode_batch_stage0(job_b->ss.data(), job_b->rq.data(), 1);
            std::unique_ptr<SplitPipeJob> done_a = split_pipe_->wait_stage1();
            if (!r0b.ok()) return failed(r0b.message);
            DraftPlan dp;
            if (!accept_job(*done_a, dp)) return false;
            if (done_a->ss[0]->split_pipeline_draft_on_stage1()) {
                if (!draft_and_end_job(*done_a, dp, /*card1_busy=*/false)) return false;
                stats_lookups_begin();
                split_pipe_->launch(std::move(job_b));
                return true;
            }
            stats_lookups_begin();
            split_pipe_->launch(std::move(job_b));
            return draft_and_end_job(*done_a, dp, /*card1_busy=*/true);
        }
        // the model's work between rounds (an adaptive tier follows what the slots route), as before a batch round's windows
        if (const basalt::model::Result r = slot_session(act[0]).round_begin((int) act.size()); !r.ok()) {
            basalt::log::error("basalt serve", "%s", r.message.c_str());
            std::printf("ERR %s\n", r.message.c_str());
            std::fflush(stdout);
            return false;
        }
        for (const int b : act) {
            SlotWin w;   // each slot's own record: a window's marks (its emit, its reading) are not the next slot's
            w.round0 = Clock::now();
            slot_window_begin(b, w, 1 << 20);
            stats_lookups_begin();
            basalt::core::WindowParts wp0{}, wp1{};
            w.have_parts = slot_session(b).window_parts(wp0);
            double win_ms = 0;
            w.tw0 = Clock::now();
            {
                const basalt::core::window_clock::Owner owner;   // this thread owns the window: its timers fill the parts
                {
                    const basalt::core::trace::Scope ws(basalt::core::trace::Site::batch_window, &win_ms);
                    if (const basalt::model::Result r = slot_session(b).decode_window(w.d); !r.ok()) return failed(r.message);
                }
                w.tw1 = Clock::now();
                if (w.have_parts) slot_session(b).window_parts(wp1);   // while the window is still owned: the parts are this thread's own
            }
            if (!w.reading) decode_busy_s += win_ms / 1000;
            gap_work_ms += win_ms;   // once per decode_window call
            w.win_ms = win_ms;
            if (w.have_parts) {
                w.parts = parts_diff(wp1, wp0);
                gap_offload_ms += std::min(win_ms, std::max(0.0, w.parts.cpu_offload_ms));   // the offload inside gap_work_ms
            }
            if (!slot_window_finish(b, w)) return false;
            stats_lookups_end();
        }
        return true;
    }
    const int n_act = (int) act.size();
    if (const basalt::model::Result r = slot_session(act[0]).round_begin(n_act); !r.ok()) {
        basalt::log::error("basalt serve", "%s", r.message.c_str());
        std::printf("ERR %s\n", r.message.c_str());
        std::fflush(stdout);
        return false;
    }
    const Clock::time_point round0 = Clock::now();
    // `cap`: the drafts' rows (round_rows, past batch_cap when the round runs several full windows), or one row a slot when
    // the rounds measured more without drafts; the groups take up to batch_cap rows, so a slot reading its prompt's forced
    // rows is not held to a draft share
    const bool measured = slot_session(act[0]).measured_rounds() && !o.reproducible;   // --reproducible: the fixed rules
    const bool dcost_on = !any_reading && use_draft_cost(slot_session(act[0]), n_act);
    if (dcost_on) {
        const std::pair<int, int> ex = slot_session(act[0]).routed_experts();
        dcost.set_experts(ex.first, ex.second);
    }
    // DraftCost prices each draft row against a single-window t(R) = a + b R + c U(R) model (pruning down to 1 row/slot
    // whenever drafts do not pay), so it supersedes both the coarse SpecPolicy on/off switch and GroupPolicy splitting.
    const bool bandits = measured && !dcost_on;
    const bool spec = !bandits || slot_session(act[0]).full_draft_windows(n_act) || spolicy.draft(n_act);
    const int cap = spec ? slot_session(act[0]).round_rows(n_act) : std::min(batch_cap, n_act);
    std::vector<SlotWin> wins;
    std::vector<int> rows;
    int spec_cap = 0, per_slot_cap = 0;
    bool confident = false;
    plan_windows(act, n_act, cap, wins, rows, spec_cap, per_slot_cap, confident, n_act, dcost_on);

    // Prime the 2-card split pipeline when >= 2 decoding slots can split into two balanced microbatches.
    if (n_act >= 2 && !any_reading && all_act_pipe_ok()) {
        const std::vector<std::vector<size_t>> pgroups = split_pipeline_groups(rows, batch_cap);
        if (pgroups.size() == 2) {
            if (!split_pipe_) split_pipe_.reset(new SplitPipe());
            auto job_a = make_job(act, wins, pgroups[0], spec_cap, per_slot_cap, n_act, confident);
            auto job_b = make_job(act, wins, pgroups[1], spec_cap, per_slot_cap, n_act, confident);
            stats_lookups_begin();
            if (const basalt::model::Result r0 =
                    job_a->ss[0]->decode_batch_stage0(job_a->ss.data(), job_a->rq.data(), (int) job_a->ss.size());
                !r0.ok())
                return failed(r0.message);
            split_pipe_->launch(std::move(job_a));
            const basalt::model::Result r0b =
                job_b->ss[0]->decode_batch_stage0(job_b->ss.data(), job_b->rq.data(), (int) job_b->ss.size());
            std::unique_ptr<SplitPipeJob> done_a = split_pipe_->wait_stage1();
            if (!r0b.ok()) return failed(r0b.message);
            DraftPlan dp;
            if (!accept_job(*done_a, dp)) return false;
            if (done_a->ss[0]->split_pipeline_draft_on_stage1()) {
                if (!draft_and_end_job(*done_a, dp, /*card1_busy=*/false)) return false;
                stats_lookups_begin();
                split_pipe_->launch(std::move(job_b));
                return true;
            }
            stats_lookups_begin();
            split_pipe_->launch(std::move(job_b));
            return draft_and_end_job(*done_a, dp, /*card1_busy=*/true);
        }
    }

    std::vector<std::vector<size_t>> groups =
        bandits ? gpolicy.groups(rows, batch_cap, basalt::kernels::kWindowSegsMax) : batch_groups(rows, batch_cap);
    if (any_reading) {
        // Forced rows ignore draft shares. Above the model's preferred width the expert plan can change.
        const int prefix_cap = slot_session(act[0]).round_rows(1);
        if (prefix_cap < batch_cap)
            limit_folded_groups(groups, rows, prefix_cap, [&](size_t i) {
                const BSlot& sl = bs[(size_t) act[i]];
                return (!sl.pend.empty() && sl.pend_limit) ||
                       (sl.pend_check > sl.p && sl.pend_check - sl.p < (int64_t) sl.pend.size());
            });
    }
    std::vector<bool> adapted;
    for (const int b : act) adapted.push_back(bs[(size_t) b].active_adapter() != 0);
    part_adapted_groups(groups, adapted);
    // each group's rows down to a count whose graphs the model captured ahead: the longest decoding windows give up their
    // last draft rows first (a slot keeps its row; a slot reading its prompt is not trimmed)
    for (const std::vector<size_t>& group : groups) {
        int total = 0;
        for (const size_t i : group) total += rows[i];
        const int target = slot_session(act[0]).window_rows_class(total);
        if (target >= total) continue;
        std::vector<int> want(rows);
        for (int over = total - target; over > 0; --over) {
            size_t best = SIZE_MAX;
            for (const size_t i : group)
                if (want[i] > 1 && bs[(size_t) act[i]].pend.empty() && (best == SIZE_MAX || want[i] >= want[best])) best = i;
            if (best == SIZE_MAX) break;
            --want[best];
        }
        for (const size_t i : group)
            if (want[i] < rows[i]) {
                slot_window_begin(act[i], wins[i], want[i]);
                rows[i] = wins[i].T;
            }
    }
    last_round_rows = 0;
    for (const int r : rows) last_round_rows += r;
    if (bandits && n_act > 1 && ++gp_rounds_ % 256 == 0)
        basalt::log::info("basalt batch", "round groups: %s; tokens a ms by slot class with drafts and without:%s",
                          gpolicy.describe().c_str(), spolicy.describe().c_str());
    if (dcost_on && n_act > 1 && ++dc_rounds_ % 256 == 0)
        basalt::log::info("basalt batch", "draft cost: %s", dcost.describe().c_str());
    int round_tokens = 0, round_fin = 0;
    const bool full_windows = slot_session(act[0]).full_draft_windows(n_act);
    double round_win_ms = 0.0, round_draft_ms = 0.0;
    int round_win_rows = 0;
    const auto group_busy_reading = [&](const std::vector<size_t>& group) {
        for (const size_t i : group)
            if (wins[i].reading) return true;
        return false;
    };
    for (const std::vector<size_t>& group : groups) {
        const Clock::time_point t0 = Clock::now();
        stats_lookups_begin();
        std::vector<basalt::model::ModelSession*> ss;
        for (const size_t i : group) ss.push_back(&slot_session(act[i]));
        basalt::core::WindowParts wp0{}, wp1{};
        const bool have_parts = ss[0]->window_parts(wp0);
        double win_ms = 0;
        int group_rows = 0;
        for (const size_t i : group) group_rows += rows[i];
        const Clock::time_point tw0 = Clock::now();
        Clock::time_point tw1;   // set inside the Owner block below: the per-slot loop after it reads it
        {
            const basalt::core::window_clock::Owner owner;   // this thread owns the group's window: its timers fill the parts
            {
                if (group.size() == 1) {
                    const basalt::core::trace::Scope ws(basalt::core::trace::Site::batch_window, &win_ms);
                    if (const basalt::model::Result r = ss[0]->decode_window(wins[group[0]].d); !r.ok()) return failed(r.message);
                } else {
                    std::vector<basalt::model::DecodeRequest> rq;
                    for (const size_t i : group) rq.push_back(wins[i].d);
                    const basalt::core::trace::Scope ws(basalt::core::trace::Site::batch_window, &win_ms);
                    if (const basalt::model::Result r = ss[0]->decode_batch(ss.data(), rq.data(), (int) group.size()); !r.ok()) return failed(r.message);
                }
            }
            tw1 = Clock::now();
            if (have_parts) ss[0]->window_parts(wp1);   // while the window is still owned: the parts are this thread's own
        }
        bool group_busy = false;
        for (const size_t i : group) group_busy = group_busy || !wins[i].reading;
        if (group_busy) decode_busy_s += win_ms / 1000;
        gap_work_ms += win_ms;   // once per call: a group counts once, not once per slot
        basalt::core::WindowParts gp{};   // the group's parts: one difference for all of its slots
        if (have_parts) gp = parts_diff(wp1, wp0);
        for (const size_t i : group) {
            wins[i].win_ms = win_ms;
            wins[i].have_parts = have_parts;
            if (have_parts) wins[i].parts = gp;
        }
        // the group's offload, clamped to its window as pick_cause clamps it: it sits inside gap_work_ms too
        if (have_parts) gap_offload_ms += std::min(win_ms, std::max(0.0, gp.cpu_offload_ms));
        round_win_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        round_win_rows += group_rows;
        if (!decode_only && dcost_on && n_act > 1 && group.size() > 1 && !group_busy_reading(group) && !ss[0]->window_cold()) {
            const double obs_ms = win_ms - ss[0]->window_capture_ms();
            if (obs_ms > 0.0) dcost.observe(group_rows, obs_ms);
        }
        // every slot's tokens and the rows each keeps, then the group's drafts as one pass, then each slot's tokens out
        // and drafts read
        std::vector<int> kept;
        std::vector<basalt::model::ModelSession*> ds;
        std::vector<int32_t> anchors;
        std::vector<int64_t> dpos;
        std::vector<int> dn;
        for (const size_t i : group) {
            wins[i].round0 = t0;
            wins[i].tw0 = tw0;
            wins[i].tw1 = tw1;
            wins[i].solo = group.size() == 1;
            if (!slot_window_accept(act[i], wins[i])) return false;
            kept.push_back(wins[i].kept);
            if (!wins[i].reading) round_tokens += wins[i].kept;
            if (wins[i].fin != nullptr) ++round_fin;
        }
        // full draft windows: a slot that drafts asks for the drafts the next round's window can take, its share at the
        // slots that did not finish (a ceiling: admissions and the round's split can leave it less)
        const int n_next = std::max(1, n_act - round_fin);
        const int next_most = std::min(full_window_rows(slot_session(act[0]).round_rows(n_next), n_next),
                                       slot_session(act[0]).max_window()) - 1;
        for (const size_t i : group) {
            // bound drafted tokens to what a slot's share of the batch window can verify next round; a confident round's
            // slots draft the most the rule may take, or, when every slot's least drafts pass the cap, the even share
            // batch_confident_shares leaves each
            if (confident && wins[i].want > 0)
                wins[i].want = n_act * (kSpecMin + 1) > cap ? std::max(0, (cap + n_act - 1) / n_act - 1) : kSpecMax;
            else wins[i].want = std::min(wins[i].want, std::min(per_slot_cap - 1, std::max(0, (spec_cap + n_act - 1) / n_act - 1)));
            // (with no draft row next round the slot keeps this round's ask: its chain still advances its draft K/V)
            if (wins[i].want > 0 && full_windows && !dcost_on && next_most > 0) wins[i].want = next_most;
            if (wins[i].want > 0) {
                const BSlot& sl = bs[(size_t) act[i]];
                ds.push_back(&slot_session(act[i]));
                anchors.push_back(sl.x);
                dpos.push_back(sl.p);
                // the drafts its chain may make: the ask, or under the cost planner (which can give one slot its whole
                // window) the most a window takes
                dn.push_back(full_windows && dcost_on ? slot_session(act[i]).max_window() - 1 : wins[i].want);
            }
        }
        const Clock::time_point kept0 = Clock::now();
        if (const basalt::model::Result r = ss[0]->decode_kept(ss.data(), kept.data(), (int) ss.size()); !r.ok()) return failed(r.message);
        gap_work_ms += ms_since(kept0);
        // the drafts and their reads are many short launches: a prompt chunk reading beside holds its next layers meanwhile
        basalt::model::beside_yield().store(true, std::memory_order_release);
        struct Resume {
            ~Resume() { basalt::model::beside_yield().store(false, std::memory_order_release); }
        } resume;
        // the tokens go out while the drafter runs (a model whose drafts are read lazily leaves it running to here)
        for (const size_t i : group) slot_window_emit(act[i], wins[i]);
        if (!ds.empty()) {
            const Clock::time_point draft0 = Clock::now();
            const basalt::model::Result r = ds[0]->draft_batch(ds.data(), anchors.data(), dpos.data(), dn.data(), (int) ds.size());
            const double draft_ms = ms_since(draft0);
            gap_work_ms += draft_ms;
            round_draft_ms += draft_ms;
            if (!r.ok() && r.status != basalt::model::Status::NotImplemented) return failed(r.message);
            for (const size_t i : group) wins[i].drafting = r.ok() && wins[i].want > 0;
        }
        stats_lookups_end();
        for (const size_t i : group)
            if (!slot_window_end(act[i], wins[i])) return false;
        basalt::model::beside_yield().store(false, std::memory_order_release);
    }
    // (a round that reads prompt rows is not the steady state the group means follow: they stay out of them)
    if (decode_only) return true;
    if (bandits && n_act > 1 && !any_reading) gpolicy.observe_round(round_win_rows, round_win_ms);
    const double round_ms = std::chrono::duration<double, std::milli>(Clock::now() - round0).count();
    if (!any_reading && !o.reproducible && slot_session(act[0]).prefill_batch_lanes() > 1) {
        if (decode_window_ms_.size() <= act.size()) decode_window_ms_.resize(act.size() + 1);
        double& cost = decode_window_ms_[act.size()];
        cost = cost > 0 ? 0.875 * cost + 0.125 * round_ms : round_ms;
    }
    if (bandits && !any_reading) spolicy.observe(round_tokens, round_ms);
    if (dcost_on && n_act > 1 && round_draft_ms > 0.0) dcost.observe_draft(round_draft_ms);
    return true;
}

}  // namespace basalt::program::serve
