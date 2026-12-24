// src/program/serve/request_prefill.cpp - request read_prompt operations.
#include "prompt_parts.hpp"
#include "request.hpp"

#include <cstdlib>

namespace basalt::program::serve {

Flow Request::read_prompt() {
    yielded_at = -1;   // BYIELD: the read stopped here and its slot holds it
    yielded_slot = -1;

    if (!prompt_begin()) {
        std::printf("ERR an adaptive refill failed\n");
        return Flow::error;
    }

    req_sp.greedy = req_temperature <= 0.0f;
    req_sp.temperature = req_temperature;
    // Per-phase sampling: the serve API's thinking_temperature applies until the `</think>` tag, then
    // `temperature`.  The serve sends the tag's token, or its ordinary spelling, with the temperature.
    req_sp.think_temperature = req_think_close >= 0 ? req_think_temperature : -1.0f;
    req_sp.think_close_id = req_think_close;
    req_sp.think_close_seq_n = req_think_close_seq_n;
    for (int i = 0; i < 4; ++i) req_sp.think_close_seq[i] = req_think_close_seq[i];
    req_sp.top_p = req_top_p;
    req_sp.top_k = req_top_k;
    req_sp.seed = req_seed_given ? req_seed
                                 : (unsigned long long) std::chrono::steady_clock::now().time_since_epoch().count();
    req_sp.draw_drafts = !req_seed_given;   // a given seed fixes the reply at any window (sampler.hpp)
    req_sp.min_p = req_min_p;
    req_sp.penalty_last_n = req_penalty_last_n;   // 0..kPenaltyWindowCap: request_parse refuses a wider window
    req_sp.penalty_repeat = req_penalty_repeat;
    req_sp.penalty_freq = req_penalty_freq;
    req_sp.penalty_present = req_penalty_present;
    req_sp.tfs_z = req_tfs;
    req_sp.typical_p = req_typical;
    req_sp.top_a = req_top_a;
    req_sp.xtc_prob = req_xtc_prob;
    req_sp.xtc_thresh = req_xtc_thresh;
    req_sp.dyna_low = req_dyna_low;
    req_sp.dyna_high = req_dyna_high;
    req_sp.dyna_exp = req_dyna_exp;
    req_sp.smooth_factor = req_smooth_factor;
    req_sp.smooth_curve = req_smooth_curve;
    req_sp.counter = 0;
    if (const Flow flow = set_sampling(); flow != Flow::proceed) return flow;
    cancelled = false;
    // The prompt is read in two parts when it has a turn boundary past `resume` (turn_boundary): up to the conversation
    // so far, a checkpoint there, then the rest - the new turn's header (the last <|im_start|>), or a session model's last
    // token where the template writes no header.  The next request of the same chat renders the same history - but not
    // always the same header or the thinking of this reply - so that checkpoint is the one it reuses.
    // The ids past `reply=N` are the reply this request continues (a thinking budget closed, the reply goes on): no turn
    // begins in them, and a checkpoint there would push out the turn boundary the next turn of the chat needs.
    const auto is_pad = [&](int64_t id) {
        return id == runtime_.o.image_pad_id || (runtime_.o.video_pad_id >= 0 && id == runtime_.o.video_pad_id);
    };
    const int64_t turn_end = req_reply > 0 && req_reply < n ? req_reply : n;
    if (req_verdict != 0) {
        turn_at = -1;
        document_at = -1;
        media_at = -1;
        media_prefix_at = -1;
        prompt_end_at = -1;
        shared_at.clear();
        root_at = (runtime_.o.prompt_cache > 0 && req_prefix_ck > resume && req_prefix_ck < n - 1) ? req_prefix_ck : -1;
        limit_parts();
        at = read_from;
        stride_at.clear();
    } else {
        turn_at = runtime_.o.prompt_cache > 0 ? turn_boundary(ids, turn_end, resume, runtime_.o.turn_token, runtime_.o.reply_role_token,
                                                              turn_checkpoint_at_last_token())
                                              : -1;
        turn_at = tail_role_boundary(ids, turn_at, resume, runtime_.o.turn_token, runtime_.o.reply_role_token,
                                     runtime_.o.tail_role_token);
        const auto system_root = [&](int64_t below) {
            return root_boundary(ids, below, runtime_.o.turn_token, runtime_.o.reply_role_token, runtime_.o.prompt_cache_root,
                                 runtime_.o.system_role_token);
        };
        root_at = runtime_.o.prompt_cache > 0 && (read_from == 0 || resumed_from0) ? system_root(turn_at) : -1;
        const auto& held = runtime_.checks;
        const bool resumed_stride = resume > 0 && std::any_of(held.begin(), held.end(), [&](const ConvCheckpoint& c) {
            return is_stride(c) && (int64_t) c.ids.size() == resume;
        });
        if (resumed_stride) {
            const int64_t root = system_root(turn_at > 0 ? turn_at : resume + 1);
            if (root > resume) root_at = root;
            if (root == resume) runtime_.touch_check(resume, ConvCheckpoint::kRoot);
            else if (turn_boundary(ids, turn_end, resume - 1, runtime_.o.turn_token, runtime_.o.reply_role_token,
                                   turn_checkpoint_at_last_token()) == resume)
                runtime_.touch_check(resume, ConvCheckpoint::kTurnEnd);
        }
        document_at = -1;
        if (!from_live && !resumed_partial && !resumed_from0 && runtime_.o.batch == 1 &&
            runtime_.o.prompt_cache >= 4 && runtime_.check_pool >= 4 &&
            runtime_.o.prompt_cache_root > 0 && runtime_.o.prompt_cache_root <= 256 &&
            !runtime_.o.reproducible && !geni && !ppl && req_score < 0 && !reply_drawn() && !req_bias_present &&
            runtime_.req_imgs.empty() && runtime_.live_imgs.empty() && runtime_.slot_session(0).document_checkpoints()) {
            const bool edited = runtime_.o.late_edit_checkpoint && resumed_stride && read_from == resume;
            if ((read_from == 0 || edited) && runtime_.o.reply_role_token < 0)
                document_at = document_question(ids32, turn_at, runtime_.o.turn_token,
                                                [this](int32_t id) { return runtime_.token_bytes(id); }, read_from);
            else if (read_from >= 256 && read_from == system_root(turn_at))
                document_at = repeated_document_boundary(runtime_.live, ids32, read_from, turn_at);
        }
        media_at = -1;
        media_prefix_at = -1;
        if (runtime_.o.prompt_cache > 0 && !runtime_.req_imgs.empty()) {
            int64_t end = runtime_.req_imgs.back().start;
            while (end < n && is_pad(ids[(size_t) end])) ++end;
            const int64_t last = turn_at > 0 ? turn_at : n - 1;
            media_prefix_at = media_prefix_boundary(runtime_.req_imgs, std::max(resume, root_at), last);
            if (end > std::max(resume, root_at) && end < last) media_at = end;
        }
        static const int64_t prompt_end_min = []() -> int64_t {
            if (const char* e = std::getenv("BASALT_PROMPT_END_CHECKPOINT_MIN")) return std::atoll(e);
            return 16384;
        }();
        prompt_end_at = -1;
        if (runtime_.o.prompt_cache > 0 && prompt_end_min > 0 && n - 1 >= prompt_end_min && n - 1 > resume && turn_at != n - 1)
            prompt_end_at = n - 1;
        limit_parts();
        shared_at = runtime_.shared_prompt_cuts(ids32);
        for (int64_t& cut : shared_at) {
            for (const auto& image : runtime_.req_imgs) {
                int64_t end = image.start;
                while (end < n && is_pad(ids[(size_t) end])) ++end;
                if (cut > image.start && cut < end) cut = image.start;
            }
        }
        std::sort(shared_at.begin(), shared_at.end());
        shared_at.erase(std::unique(shared_at.begin(), shared_at.end()), shared_at.end());
        at = read_from;
        stride_at.clear();
        if (runtime_.o.prompt_cache > 0 && ppl == nullptr) {
            const int64_t last = turn_at > 0 ? turn_at : n - 1;
            const int64_t pictures = media_end_boundary(runtime_.req_imgs, ids, runtime_.o.image_pad_id, runtime_.o.video_pad_id);
            const int64_t from = std::max(at, pictures);
            stride_at = stride_stops(from, last, root_at, prompt_checkpoint_rows(), basalt::program::conv_cache::kStrides);
        }
    }
    std::vector<int64_t> stops{root_at, document_at, media_prefix_at, media_at, turn_at, n - 1};
    stops.insert(stops.end(), stride_at.begin(), stride_at.end());
    stops.insert(stops.end(), shared_at.begin(), shared_at.end());
    std::sort(stops.begin(), stops.end());
    stops.erase(std::unique(stops.begin(), stops.end()), stops.end());
    // the last window of the last windowed part carries the last prompt token too: the first generated
    // token is sampled from it, and the draft layer takes its rows like any accepted window
    fold_p0 = n - 1;
    defer_read = -1;
    prompt_parts_begin();
    for (const int64_t to : stops) {
        if (to <= at) continue;
        if (!stride_checkpoint(at)) {
            part_from = at;
            part_end = *std::find_if(stops.begin(), stops.end(), [&](int64_t s) { return s > at && !stride_checkpoint(s); });
        }
        const bool time_media = first_token_timing && !runtime_.req_imgs.empty();
        const auto start = time_media ? Clock::now() : Clock::time_point{};
        const int64_t begin = at;
        const Flow flow = read_to(to);
        if (time_media && flow == Flow::proceed && at > begin) {
            const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
            const auto pads = std::count_if(ids.begin() + begin, ids.begin() + at, is_pad);
            if (pads) basalt::log::info("basalt serve", "prompt part: %lld media rows in %lld tokens, read %.1f ms",
                                       (long long) pads, (long long) (at - begin), ms);
        }
        if (flow == Flow::quit) break;   // stopped while reading: the rest of the request runs, and ends as cancelled
        if (flow != Flow::proceed) return flow;
    }
    mark_first_phase(FirstTokenTiming::Other);
    if (defer_read < 0)
        if (const Flow flow = prompt_end(); flow != Flow::proceed) return flow;
    mark_first_phase(FirstTokenTiming::PromptEnd);
    if (!cancelled && req_decode_only) {
        if (runtime_.o.prompt_cache > 0 && n > 1) {
            runtime_.ckd_finish();
            const ConvCheckpoint* existing = nullptr;
            for (const ConvCheckpoint& c : runtime_.checks)
                if ((int64_t) c.ids.size() == n - 1 && starts_with(c.ids, c.imgs)) { existing = &c; break; }
            if (existing != nullptr) {
                neutral_snap = *existing;
            } else {
                ConvCheckpoint snap;
                if (capture_neutral_snap(n - 1, snap)) neutral_snap = std::move(snap);
            }
        }
        set_adapter(req_adapter);
        decode_adapter_on = true;
    }
    const auto t_end = Clock::now();
    prompt_ms = std::chrono::duration<double, std::milli>(t_end - r0).count();
    read_ms = std::chrono::duration<double, std::milli>(t_end - read_t0).count();   // the net read: RESUME to here
    std::printf("REUSED %lld\n", (long long) resume);   // the prompt is read; the first window comes next
    std::fflush(stdout);

    return Flow::proceed;
}

}  // namespace basalt::program::serve
