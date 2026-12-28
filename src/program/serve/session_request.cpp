// src/program/serve/session_request.cpp - a session server request's decode: a window's drafts, its run, the accepts and
// the commit, and the request flow's hooks.
#include "err_line.hpp"
#include "basalt/core/diag_names.hpp"
#include "session_runtime.hpp"
#include "park_mount.hpp"
#include "basalt/platform/compiler.hpp"

namespace basalt::program::serve {

void SessionRequest::decode_state_begin() {
    draws_ = (uint64_t) reply_drawn();
    forced_ = 0;
    n_draft_ = 0;
    n_draft_neural_ = 0;
    hybrid_drafts_ = false;
    drafter_before_ = drafter_after_ = false;
    // the first window takes a draft for each row after its first (fill_drafts), also for the prompt rows of a tail it reads
    drafts_.assign((size_t) std::max<int64_t>(max_window(), n - fold_p0), 0);
    conf_.assign((size_t) max_window(), 0.0f);
    sbuf_.assign((size_t) max_lookup_window(), 0);
    nbuf_.assign((size_t) max_lookup_window(), 0);
    ng_used_ = false;
    wide_copy_ = basalt::spec::WideCopy();
    if (rt_.sfx && (!in_slot || solo_req) && !sfx_sync_.consume_synced(ids32.size()))
        rt_.sfx->sync(ids32.data(), ids32.size());
    if (rt_.ng && (!in_slot || solo_req)) rt_.ng->sync(ids32.data(), ids32.size());
}

void SessionRequest::decode_stats_begin() {
    if (basalt::core::DecodeHostTiming::current != nullptr)
        adapt0_ = rt_.session().decode_adapt_stats();
    // the request begins: the baseline its expert counts are read against
    counts0_ = rt_.session().expert_counts();
    draft_log_ = basalt::core::diagnostic_names().draft_log.empty() ? nullptr : rt_.draft_log();
    if (draft_log_ != nullptr) {
        std::fprintf(draft_log_, "R temp=%g S=%d\n", (double) req_temperature, max_window());
        std::fflush(draft_log_);
    }
}

int SessionRequest::draft_window() {
    if (n_draft_ > 0 && conf_[0] > 1.5f)
        return (int) std::max<int64_t>(1, std::min<int64_t>(n_draft_ + 1, most_rows()));
    const bool sampled_req = !(req_sp.greedy || req_temperature <= 0.0f);
    const int T = sampled_req ? rt_.policy->window_with_tail(conf_.data(), n_draft_neural_, n_draft_)
                              : rt_.policy->window(conf_.data(), n_draft_);
    return (int) std::max<int64_t>(1, std::min<int64_t>(T, most_rows()));
}

// the context's end, or a position the session changes state at (window_limit)
int64_t SessionRequest::most_rows() const {
    const int limit = rt_.session().window_limit(p);
    const int64_t room = runtime_.o.max_context - p;
    return limit > 0 ? std::min<int64_t>(room, limit) : room;
}

// a lookup proposal takes the window when its first token is the drafter's (or the drafter has none) and the policy
// expects more tokens per ms from it
void SessionRequest::lookup_window(int& T, bool& from_sfx, int& sfx_match) {
    ng_used_ = false;
    if (!rt_.lookup_on() || first_window || (ppl != nullptr && req_ppl_force == 0)) return;
    const int64_t room = most_rows();
    const int neural = (int) std::min<int64_t>(max_window(), room), widest = max_lookup_window();
    const int64_t available = std::min<int64_t>(room, max_new - produced_n);
    const bool constrained = ppl != nullptr || (gguard && gguard->on());
    // sampled or constrained: as wide as this request's own copies have earned (a replay keeps its verifier's width)
    int copy_cap = 0, series_cap = 0;
    if ((!req_sp.greedy || constrained) && ppl == nullptr && widest > neural && available > neural) {
        int32_t next = 0;   // propose() names the match behind the tail, and answers the same when asked for more
        if (rt_.sfx && rt_.sfx->propose(1, &next) > 0) copy_cap = wide_copy_.cap(max_window(), widest, rt_.sfx->last_match());
        series_cap = wide_copy_.series_cap(max_window(), widest);
    }
    const auto rows = [&](int cap) {
        return basalt::spec::SuffixDrafter::lookup_rows(neural, widest, available, req_sp.greedy, constrained, cap);
    };
    const int most = rows(copy_cap), series_rows = rows(series_cap);
    if (most < 2) return;
    const bool greedy = req_sp.greedy || req_temperature <= 0.0f;
    const bool sampled_req = !greedy;
    const bool is_tree = n_draft_ > 0 && conf_[0] > 1.5f;
    if (rt_.sfx && series_rows > neural) {
        const bool fields = runtime_.req_imgs.empty() && req_logprobs < 0 && !script_guard.on && !req_bias_present;
        const int series = runtime_.series_window(*rt_.sfx, (size_t) produced_n, series_rows, sbuf_.data(),
                                                  sampled_req ? nullptr : drafts_.data(), sampled_req ? 0 : n_draft_, fields,
                                                  is_tree ? 0 : T - 1);
        if (series > 0) {
            T = series + 1;
            from_sfx = true;
            return;
        }
    }
    const bool sampled = sampled_copies();
    const int neural_n = sampled_req ? std::min(n_draft_neural_, n_draft_) : n_draft_;
    const auto pick = [&](int ck, int cmatch, const std::vector<int32_t>& cand) {
        const bool parts = !sampled_req && is_tree && ck > 0 &&
                           !std::equal(cand.begin(), cand.begin() + std::min(ck, n_draft_), drafts_.begin());
        return is_tree ? rt_.policy->choose(T, ck, cmatch, sampled, parts)
                       : rt_.policy->choose_window(conf_.data(), neural_n, ck, cmatch, sampled, sampled_req);
    };
    int win_t = 0;
    if (rt_.sfx) {
        const int k = rt_.sfx->propose(most - 1, sbuf_.data());
        sfx_match = rt_.sfx->last_match();
        const bool allow_override = sfx_match >= basalt::spec::SuffixDrafter::LONG_ORDER &&
                                    (is_tree || n_draft_ == 0 || conf_[0] < 0.85f);
        if (k > 0 && basalt::spec::SuffixDrafter::lookup_adopt_allowed(
                         n_draft_, sbuf_[0], n_draft_ > 0 ? drafts_[0] : -1, allow_override, sampled_req)) {
            const basalt::spec::DraftPolicy::Pick pk = pick(k, sfx_match, sbuf_);
            if (pk.lookup) win_t = pk.t;
        }
    }
    // the n-gram pool competes as a second lookup source: its proposal takes the window when the policy prefers it
    if (rt_.ng) {
        const int nk = rt_.ng->propose(most - 1, nbuf_.data());
        const int nmatch = rt_.ng->last_match();
        const bool ng_override = nmatch >= basalt::spec::SuffixDrafter::LONG_ORDER &&
                                 (is_tree || n_draft_ == 0 || conf_[0] < 0.85f);
        if (nk > 0 && basalt::spec::SuffixDrafter::lookup_adopt_allowed(
                          n_draft_, nbuf_[0], n_draft_ > 0 ? drafts_[0] : -1, ng_override, sampled_req)) {
            const basalt::spec::DraftPolicy::Pick pk = pick(nk, nmatch, nbuf_);
            if (pk.lookup && pk.t > win_t) {
                std::copy_n(nbuf_.data(), nk, sbuf_.data());
                sfx_match = nmatch;
                win_t = pk.t;
                ng_used_ = true;
            }
        }
    }
    if (win_t > 0) {
        T = std::min(win_t, most);
        from_sfx = true;
    }
}

void SessionRequest::fill_drafts(int T, bool from_sfx) {
    for (int i = 1; i < T; ++i) window[(size_t) i] = from_sfx ? sbuf_[(size_t) i - 1] : drafts_[(size_t) i - 1];
    own_drafts_ = !from_sfx;
    grammar_mutated_ = false;
}

int SessionRequest::grammar_extend_limit(int n_in, bool from_sfx, int sfx_match) const {
    int lim = 0;
    double joint = 1.0;
    for (; lim < n_in; ++lim) {
        joint *= from_sfx ? rt_.policy->lookup_rate(sfx_match, sampled_copies()) : rt_.policy->chance_rate(conf_[(size_t) lim]);
        if (joint < 0.60) break;
    }
    return lim;
}

void SessionRequest::note_grammar_draft(bool pruned, bool added) {
    if (added) own_drafts_ = false;
    if (pruned || added) grammar_mutated_ = true;
}

// the window's positions backed from the KV pool; a pool that stays short ends the reply on kv_stop
// ---- --exp while_decode=B: the K0 device-driven chunk (decode_loop.hpp).  A bare greedy solo reply's one-row
// windows run inside one parent-graph launch; the request thread busy-polls the mapped ring and emits the picks
// as they arrive.  Everything that needs host work per window (a drafter's commits, penalties, logprobs, a
// grammar, sampling) keeps the ordinary window, unchanged.
bool SessionRequest::while_decode_eligible() const {
    const auto note = [this](const char* why) {
        static std::string once;
        if (once == why) return false;
        once = why;
        basalt::log::info("basalt serve", "while_decode: a reply takes the ordinary path: %s", why);
        return false;
    };
    if (basalt::core::exp_flag("while_decode", 0) < 2) return note("the while_decode flag is off");
    if (ppl != nullptr) return note("a quality gate");
    if (hist_n > 0) return note("penalties");
    if (req_logprobs >= 0) return note("logprobs");
    if (gguard != nullptr && gguard->on()) return note("a grammar");
    if (script_guard.on) return note("a script filter");
    if (req_bias_present && !req_bias.empty()) return note("a logit bias");
    if (req_sp.think_temperature >= 0.0f) return note("a think phase");
    if (!(req_sp.greedy || req_temperature <= 0.0f)) return note("sampling");
    if (runtime_.o.batch != 1 || in_slot) return note("slots mode");   // a plain solo GEN is slot 0
    if (max_new - produced_n < 2) return note("max_new < 2");   // the last pick runs the ordinary window
    if (!rt_.session().while_decode_supported()) return note("the engine's while path is off");
    return true;
}

Request::WhileChunk SessionRequest::while_decode_chunk(const std::vector<int64_t>& eos_ids,
                                                       Clock::time_point& gap_prev, bool& gap_armed,
                                                       double& gap_idle0) {
    WhileChunk wc;
    const int B = (int) basalt::core::exp_flag("while_decode", 0);
    constexpr int64_t kWhileCtxCap = 32768;   // M0: the resident tier; a longer context takes the ordinary path
    const int64_t remaining = max_new - produced_n;
    const int64_t room = std::min<int64_t>(runtime_.o.max_context - p, kWhileCtxCap - p);
    int cap = (int) std::min<int64_t>({(int64_t) B, remaining, room, most_rows()});
    if (cap < 2) return wc;   // the ordinary window takes the round (it owns the room-out semantics too)
    forced_ = 0;
    if (before_window(cap, p) != 0) return wc;   // the pool could not back the room: the ordinary window says how
    basalt::model::ModelSession::WhileMapped mapped{};
    const basalt::model::Result rs = rt_.session().while_decode_start(cap, p, x, (int) remaining, eos_ids.data(),
                                                                      (int) eos_ids.size(), &mapped);
    if (rs.status == basalt::model::Status::Refused) {
        static std::string once_refused;
        if (once_refused != rs.message) {
            once_refused = rs.message;
            basalt::log::info("basalt serve", "while_decode: the chunk is refused: %s", rs.message.c_str());
        }
        return wc;   // the ordinary window takes the chunk
    }
    if (!rs.ok()) { wc.fatal = true; error_ = rs.message; return wc; }
    wc.ran = true;
    // the picks arrive on the mapped ring; this thread busy-polls it (no sleep: an emit can lag a timer's
    // granularity), flushing the driver when nothing moves for 2ms - the window rings' own pattern
    const Clock::time_point chunk0 = Clock::now();
    Clock::time_point last_progress = chunk0;
    Clock::time_point last_flush = chunk0;
    Clock::time_point last_arrival = chunk0;
    int emitted_count = 0;
    bool eos = false, halted = false;
    Clock::time_point arrived = chunk0;
    for (;;) {
        const uint64_t done = *mapped.done_seq;   // acquire; the ring's picks below are read after it
        while (emitted_count < (int) done && emitted_count < cap) {
            const int32_t fed = emitted_count == 0 ? x : outv[(size_t) emitted_count - 1];
            const int32_t tok = mapped.ring[(size_t) (emitted_count & 255)];
            arrived = Clock::now();
            if (!rt_.session().while_decode_commit(fed).ok()) {
                wc.fatal = true;
                error_ = "the while chunk's commit failed";
                return wc;
            }
            outv[(size_t) emitted_count] = tok;
            consumed.push_back(fed);
            ++windows;
            draft_offered += 0;
            draft_accepted += 0;
            std::printf("T %d\n", (int) tok);
            basalt::core::progress_beat();
            ++produced_n;
            on_token(tok);
            eos = std::find(eos_ids.begin(), eos_ids.end(), (int64_t) tok) != eos_ids.end();
            // the gap warning's per-window record, from the ring's arrival: the ordinary path's window_ms is
            // the trace's window span, here the span between arrivals (the loop is device-driven)
            WindowRecord rec;
            rec.slot = slot_b < 0 ? 0 : slot_b;
            rec.site = "decode_window";
            rec.emitted = arrived;
            rec.emit_ms = 0;
            rec.gap_ms = gap_armed ? std::chrono::duration<double, std::milli>(arrived - gap_prev).count() : -1;
            rec.kv_ms = 0;
            rec.idle_ms = runtime_.gap_idle_ms - gap_idle0;
            rec.command_ms = 0;
            rec.excluded = emitted_count == 0;
            if (runtime_.gaps.on_window(rec)) basalt::core::trace::mark(basalt::core::trace::Site::gap_over_bar, (int64_t) rec.gap_ms);
            runtime_.trace_on_gap(rec);
            gap_prev = arrived;
            gap_armed = true;
            gap_idle0 = runtime_.gap_idle_ms;
            const double ms = std::chrono::duration<double, std::milli>(arrived - (emitted_count == 0 ? chunk0 : last_arrival)).count();
            last_arrival = arrived;
            rt_.policy->observe_window(nullptr, 1, 0, ms);
            ++emitted_count;
        }
        if (emitted_count >= cap || eos) break;
        if (cancelled || runtime_.halted()) {
            halted = true;
            *mapped.abort = 1;   // the device leaves the loop within one iteration; its pick still lands
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        const Clock::time_point now = Clock::now();
        if (now - last_progress > std::chrono::milliseconds(2)) {
            last_progress = now;
            rt_.session().while_decode_flush();
        }
        if (now - last_flush > std::chrono::seconds(20)) {
            // the stall watchdog's shape (serve_poll): raise abort, release the waits, end the reply
            wc.fatal = true;
            runtime_.err = rt_.session().while_decode_stall();
            return wc;
        }
        basalt::platform::cpu_relax();
    }
    const Clock::time_point chunk1 = Clock::now();
    int64_t pos_end = -1;
    const basalt::model::Result rf = rt_.session().while_decode_finish(&pos_end);
    if (!rf.ok()) { wc.fatal = true; error_ = rf.message; return wc; }
    const int n = emitted_count;
    if (n > 0) {
        x = outv[(size_t) (n - 1)];
        p += n;
        draws_ += n;
        const double chunk_ms = std::chrono::duration<double, std::milli>(chunk1 - chunk0).count();
        runtime_.stats_window(slot_b < 0 ? 0 : slot_b, 0, n, n);
        runtime_.decode_busy_s += chunk_ms / 1000.0;
        runtime_.decode_tokens += n;
        runtime_.stats_tick();
        rt_.prefault_during_decode((int64_t) consumed.size(), rt_.active_slot());
        rt_.shed_if_low();
    }
    wc.emitted = n;
    wc.eos = eos;
    wc.cancelled = halted;
    return wc;
}

int SessionRequest::before_window(int T, int64_t at) {
    const int b = rt_.active_slot();
    const int64_t want = std::min<int64_t>(at + T, runtime_.o.max_context);
    const basalt::model::Result r = rt_.pool_back(b, want, b != 0);
    if (r.ok()) return 0;
    if (r.status != basalt::model::Status::Refused) {
        runtime_.err = r.message;
        return 2;
    }
    kv_stop = "the KV pool has no room for this conversation to reach " + std::to_string(want) + " positions (" + r.message + ")";
    return 1;
}

int32_t* SessionRequest::history_stage() {
    // A wide lookup can feed more rows than a neural window. Each input row needs its own penalty history.
    history_.resize(window.size() * hist_n);
    return history_.data();
}

bool SessionRequest::run_window(int T, int e0, int&) {
    if (!round_.ok()) {   // the round before the window failed: the window does not run
        refused_ = round_.status == basalt::model::Status::Refused;
        error_ = round_.message;
        return false;
    }
    basalt::model::DecodeRequest d;
    d.tokens = window.data();
    d.n_tokens = T;
    d.pos = p;
    d.output_remaining = max_new - produced_n;
    d.first_continuation = !first_window && produced_n == 1 && reply_drawn() == 0 && ppl == nullptr;
    if (!deferred_.empty()) d.post_launch = [fns = std::move(deferred_)] { for (auto& f : fns) f(); };
    const bool tail_only = e0 == T - 1 && T > 1 && req_logprobs < 0 && (gguard == nullptr || !gguard->on()) &&
                           !script_guard.on && ppl == nullptr;
    d.drawn_drafts = own_drafts_ && e0 == 0 && ppl == nullptr && T > 1;
    if (tail_only) d.next_token = &outv[(size_t) e0];
    else (T > 1 ? d.row_tokens : d.next_token) = outv.data();
    d.sampling = &req_sp;
    d.history = hist_n > 0 ? history_.data() : nullptr;
    d.history_len = hist_n;
    forced_ = e0;
    req_sp.counter = window_counter(draws_, e0);
    tree_acc_ = -1;
    if (T > 1 && e0 == 0 && own_drafts_ && !grammar_mutated_ && ppl == nullptr) d.tree_accepted = &tree_acc_;
    const basalt::model::Result r = rt_.session().decode_window(d);
    if (r.ok() && tree_acc_ >= 0)
        for (int i = 1; i <= tree_acc_; ++i) window[(size_t) i] = outv[(size_t) i - 1];
    refused_ = r.status == basalt::model::Status::Refused;
    if (refused_) basalt::log::warn("basalt serve", "%s", r.message.c_str());
    if (!r.ok()) error_ = r.message;
    return r.ok();
}

int SessionRequest::accept_drafts(int T) {
    if (tree_acc_ >= 0) return tree_acc_;
    int a = 0;
    while (a < T - 1 && window[(size_t) a + 1] == outv[(size_t) a]) ++a;
    return a;
}

bool SessionRequest::resample_row(int row, int64_t, const uint32_t* allow_mask, size_t, const float* bias, int32_t& tok, std::string& e) {
    const basalt::model::Result r = rt_.session().resample_row(row, allow_mask, bias, tok);
    if (!r.ok()) e = r.message;
    return r.ok();
}

bool SessionRequest::after_accept(int, int&, int, bool, bool, bool, bool, bool& hold) {
    hold = false;
    return true;
}

void SessionRequest::note_draft_probs(bool from_sfx, int n_neural) {
    if (from_sfx || n_neural <= 0) window_conf_.clear();
    else window_conf_.assign(conf_.begin(), conf_.begin() + std::min(n_neural, n_draft_));
}

// each row's pick is the draw of its own index, whatever the width of the window
bool SessionRequest::commit(int keep, std::string& e, int phase) {
    if (phase != 2) return true;
    draws_ += (uint64_t) (keep - forced_);
    basalt::model::ModelSession* s = &rt_.session();
    const basalt::model::Result r = s->decode_kept(&s, &keep, 1);
    if (!r.ok()) e = r.message;
    return r.ok();
}

void SessionRequest::window_timing(int T, int a, bool from_sfx, Clock::time_point round0, Clock::time_point tw0, Clock::time_point tw1, Clock::time_point tw2) {
    const auto msd = [](Clock::time_point x, Clock::time_point y) { return std::chrono::duration<double, std::milli>(y - x).count(); };
    if (basalt::core::DecodeHostTiming::current != nullptr) {
        timing_rows_ += T;
        timing_verify_ += msd(tw0, tw1);
        timing_commit_ += msd(tw1, tw2);
        timing_commit_draft_emit_ += msd(tw1, Clock::now());
    }
    if (draft_log_ == nullptr) return;
    std::fprintf(draft_log_, "W %d %d %d %.3f %.3f %.3f", T, a, from_sfx ? 1 : 0, msd(round0, tw0), msd(tw0, tw1), msd(tw1, Clock::now()));
    for (float c : window_conf_) std::fprintf(draft_log_, " %.4f", (double) c);
    std::fputc('\n', draft_log_);
}

void SessionRequest::observe_policy(bool from_sfx, bool from_grammar, int n_neural, int T, int a, int sfx_match, Clock::time_point round0) {
    if (ppl != nullptr) return;   // a quality gate's windows are forced, not drafted
    if (!req_sp.greedy || (gguard && gguard->on()))
        wide_copy_.observe(max_window(), max_lookup_window(), from_sfx, sfx_match, T, a);
    const basalt::model::ModelSession& s = rt_.session();
    const double ms = s.window_cold() ? 0.0 : std::chrono::duration<double, std::milli>(Clock::now() - round0).count() - s.window_capture_ms();
    if (runtime_.o.batch == 1 && basalt::core::exp_flag("early_launch", 1) != 0) {
        // the observation's inputs are captured now: the next window's draft_next (ahead of the launch that runs this)
        // has already turned drafter_before_/drafter_after_ over to its own round by then
        deferred_.push_back([this, from_sfx, from_grammar, n_neural, T, a, sfx_match, ms, before = drafter_before_,
                             after = drafter_after_] {
            observe_policy_now(from_sfx, from_grammar, n_neural, T, a, sfx_match, ms, before, after);
        });
        return;
    }
    observe_policy_now(from_sfx, from_grammar, n_neural, T, a, sfx_match, ms, drafter_before_, drafter_after_);
}

void SessionRequest::observe_policy_now(bool from_sfx, bool from_grammar, int n_neural, int T, int a, int sfx_match, double ms,
                                        bool drafter_before, bool drafter_after) {
    if (ppl != nullptr) return;   // a quality gate's windows are forced, not drafted
    const basalt::model::ModelSession& s = rt_.session();
    if (!from_grammar) rt_.policy->observe_round(drafter_before && !from_sfx, drafter_after, T, a + 1, ms);
    if (!from_grammar) {
        if (from_sfx) rt_.policy->observe(true, T, a, sfx_match, ms, sampled_copies());
        else rt_.policy->observe_window(window_conf_.data(), T, a, ms);
        if (from_sfx && ng_used_ && rt_.ng) rt_.ng->note_acceptance(T - 1, a);   // the drafts the window verified
    } else {
        if (T <= basalt::spec::DraftPolicy::kMaxT) rt_.policy->observe_cost(T, ms);   // a longer series says nothing about its cost
        if (!from_sfx && n_neural > 0 && (int) window_conf_.size() >= n_neural)
            rt_.policy->observe_chances(window_conf_.data(), n_neural + 1, std::min(a, n_neural));
    }
}

Flow SessionRequest::decode() {
    using Host = basalt::core::DecodeHostTiming;
    const Host::Scope scope(basalt::core::diagnostics().decode_timing ? &host_timing_ : nullptr);
    const Flow flow = decode_loop(*this);
    for (auto& f : deferred_) f();   // the last window's deferral: no next window runs it
    deferred_.clear();
    rt_.finish_park_prefault(true);
    return flow;
}

Flow SessionRequest::make_room() {
    const int64_t kv_need = std::max<int64_t>(n, incoming ? (int64_t) incoming->live.ids.size() : 0);
    runtime_.park_keep = slot_source;
    rt_.park_idle_for(rt_.active_slot(), kv_need);
    return Flow::proceed;
}

bool SessionRequest::release_room() {
    if (rt_.session().trim_kv(n + 4096) > 0) rt_.kv_ceiling_note();
    // a pooled session's cells past this request's prompt and first window go back to the pool, and the experts
    // take the room they leave
    rt_.session().kv_trim(std::min<int64_t>(n + max_window(), runtime_.o.max_context));
    rt_.session().kv_room_take();
    return true;
}

bool SessionRequest::capture_neutral_snap(int64_t to, ConvCheckpoint& out) {
    if (to < 1) return false;
    runtime_.ckd_finish();
    out = {};
    out.ids.assign(ids32.begin(), ids32.begin() + to);
    out.imgs = runtime_.imgs_below(runtime_.req_imgs, to);
    const basalt::model::Result r = rt_.save_running_now(out.state_a, to);
    if (!r.ok()) {
        runtime_.note_state_refused("a decode-only prompt snapshot", r.message);
        out = {};
        return false;
    }
    return true;
}

bool SessionRequest::checkpoint_mount(const ConvCheckpoint& c) {
    basalt::model::Result r = rt_.restore_running_from(c.state_a, (int64_t) c.ids.size(), &c);
    if (r.ok()) r = rt_.session().set_history(c.ids.data(), (int64_t) c.ids.size());
    if (!r.ok()) runtime_.err = r.message;
    return r.ok();
}

Flow SessionRequest::set_sampling() {
    hist_n = req_sp.penalty_last_n;
    const basalt::model::Result r = rt_.session().set_logit_bias(req_bias_present ? req_bias.data() : nullptr);
    if (!r.ok()) {
        emit_err("%s", r.message.c_str());
        return Flow::next;
    }
    return Flow::proceed;
}

void SessionRequest::slot_init(BSlot& sl) {
    if (!batch_first && n_draft_ > 0) {
        sl.n_dr = std::min(n_draft_, (int) std::size(sl.dr));
        sl.n_dr_neural = std::min(n_draft_neural_, sl.n_dr);
        std::copy_n(drafts_.data(), sl.n_dr, sl.dr);
        std::copy_n(conf_.data(), sl.n_dr, sl.dprob);
    }
    // The slot's lookup history is the conversation followed by the first token.
    if (!rt_.lookup_on()) return;
    if (rt_.suffix_on() && !sl.sfx)
        sl.sfx = std::make_unique<basalt::spec::SuffixDrafter>(std::max(1, runtime_.o.suffix_draft), 64,
                                                               (size_t) runtime_.o.max_context + 4096,
                                                               rt_.lookup_fill_cap());
    sl.sbuf = std::move(sbuf_);
    sl.wide_copy = wide_copy_;
    const auto* prepared = runtime_.admit_slot == 0 && rt_.o.batch == 1 && rt_.sfx ? &*rt_.sfx : nullptr;
    if (sl.sfx) sl.sfx->sync_and_append(runtime_.live.data(), runtime_.live.size(), x, prepared);
    if (rt_.ngram_on()) {
        if (!sl.ng) sl.ng = std::make_unique<basalt::spec::NgramPool>(rt_.ngram_table, runtime_.o.ngram_draft);
        sl.nbuf = std::move(nbuf_);
        sl.ng->sync(runtime_.live.data(), runtime_.live.size());
        sl.ng->append(x);
    }
}

Flow SessionRequest::restore_image() {
    const int64_t positions = (int64_t) incoming->live.ids.size();
    // a conversation stored by a build whose running state had another layout is read again, not mounted.
    // an unmeasurable size (the KV pool refused the probe) says nothing about the layout: it mounts and
    // the restore below reports the pool's own refusal.
    // The parked branch can extend past the admitted prompt. Only restore_cells backs the slot that far.
    const size_t fixed = rt_.session().fixed_running_bytes();
    const auto fits = [&](const ConvCheckpoint& c) {
        return fixed ? c.state_a.size() == fixed : rt_.running_state_fits((int64_t) c.ids.size(), c.state_a.size());
    };
    bool sized = fits(incoming->live);
    for (const ConvCheckpoint& c : incoming->checkpoints) sized = sized && fits(c);
    basalt::model::Result r = !sized ? basalt::model::Result{basalt::model::Status::Error, "its running state has another size"}
                              : incoming_kv ? rt_.session().restore_cells_read(incoming->kv, *incoming_kv, positions)
                                            : rt_.session().restore_cells(incoming->kv, positions);
    if (r.ok()) r = rt_.restore_running_from(incoming->live.state_a, positions, &incoming->live);
    if (r.ok()) r = rt_.session().set_history(incoming->live.ids.data(), positions);
    rt_.conversations->limit_reuse(0);   // a restore replaced this session's former positional state
    if (!r.ok()) {
        basalt::log::warn("basalt serve", "conversation cache: restoring a parked conversation failed (%s); reading the prompt from the start", r.message.c_str());
        if (sized && incoming_lent) {
            return_incoming();
            drop_incoming();
        } else if (r.status == basalt::model::Status::Refused && incoming && !incoming_kv) {
            // a refusal is the pool's, not the image's: nothing of it was moved into the session, so it goes
            // back to the cache for a later turn instead of being lost.
            repark_refused(*rt_.conversations, incoming, rt_.bs.size());
        } else {
            drop_incoming();
        }
        runtime_.live.clear();
        runtime_.live_imgs.clear();
        runtime_.checks.clear();
        resume = 0;
        from_live = false;
    }
    return Flow::proceed;
}

void SessionRequest::retain_image() {
    if (rt_.session().reuses_restored_cells()) {
        // Physically restored buffers take priority over the optional fresh-allocation reserve.
        if (rt_.o.conversation_cache_prefault_mib > 0) rt_.shed_park_pool();
        rt_.conversations->retain(std::move(incoming->kv), (int64_t) runtime_.live.size(), {}, &rt_.session());
    }
}

void SessionRequest::prompt_sfx_begin() {
    const bool eligible = rt_.sfx && (!in_slot || solo_req) && !req_decode_only && max_new > 0 &&
                          n - read_from >= 1024 && !ids32.empty();
    const int32_t* const data = ids32.data();
    const size_t count = ids32.size();
    sfx_sync_.start(eligible, [this, data, count]() {
        rt_.sfx->sync(data, count);
    });
}

void SessionRequest::prompt_sfx_end() {
    sfx_sync_.finish(ids32.size());
}

Flow SessionRequest::prompt_end() {
    rt_.session().admissions_follow(runtime_.admit_hold);
    rt_.session().end_prompt();
    rt_.session().admissions_follow(false);
    return Flow::proceed;
}

SessionRequest::DoneCounts SessionRequest::done_counts() {
    const basalt::model::ModelSession::ExpertCounts c = rt_.session().expert_counts();
    DoneCounts dc;
    dc.hits = c.hits - counts0_.hits;
    dc.lookups = c.lookups - counts0_.lookups;
    dc.offloaded = c.offloaded - counts0_.offloaded;
    dc.file_blobs = c.files - counts0_.files;
    return dc;
}

void SessionRequest::progress_line(const char* tag, int64_t at_pos) {
    // A line is emitted only after work has landed (a chunk or an image), so it counts as progress for the
    // stall watchdog: a run of adjacent pictures beats here even when the model reports no progress itself.
    basalt::core::progress_beat();
    const double ms = std::chrono::duration<double, std::milli>(Clock::now() - r0).count();
    basalt::protocol::emit("%s %lld %lld %.0f %.1f\n", tag, (long long) at_pos, (long long) n, ms,
                           ms > 0.0 ? 1000.0 * (double) (at_pos - resume) / ms : 0.0);
}

Flow SessionRuntime::run_request() {
    SessionRequest request(*this);
    return request.execute();
}

}  // namespace basalt::program::serve
