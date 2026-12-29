// src/models/qwen4exp/decode/verify/while.cpp - the K0 device-driven one-row windows (--exp while_decode=B).
//
// The parent graph is one WHILE conditional node whose body holds the solo window's kernels, captured INLINE
// into the conditional's body graph (cudaStreamBeginCaptureToGraph): the body whitelist applies recursively to
// child graphs and the window carries event nodes, so the window cannot be a child node, and a graph launch
// during capture is not permitted either.  A staging kernel ahead of the window fills the mapped inputs from
// the control block (what stage_inputs plus ar_handoff do on the host); accept_and_step behind it reads the
// pick, advances the state the next window stages from, publishes the pick to the host's ring and sets the
// condition.  One launch runs the whole chunk; the host busy-polls done_seq and emits the picks.
//
// Bits: the body's window is the same record_window(1) the ordinary solo graph is captured from, with the same
// mapped staging semantics - only its source moves from the host's stage_inputs to the device's staging kernel,
// whose four step derivations are qsa_step_fill's own formulas.  A request the flag does not fit takes the
// ordinary synchronous path, unchanged.
#include "common.hpp"
#include "diagnostics.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/while_kernels.hpp"
#include "basalt/models/qwen4exp/kernels/loop_adapter.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <string>

namespace basalt::core {
using namespace verify_detail;
using basalt::kernels::WhileCtrl;

bool Verifier::solo_inplace() const {
#if BASALT_CUDA_CC < 90
    return inplace_commit_ && gdn_in_place_ && !batch_rec_ && lb_ == 0 && g_ != nullptr && next_ == nullptr &&
           le_ >= g_->n_layers && tp_peer_ == nullptr && tp_sync_ == nullptr && !prof_on_;
#else
    return false;
#endif
}

bool Verifier::while_supported() const {
    // the while body runs the full-model solo window: a split's stages, a TP peer and the batch recorder do not
    if (g_ == nullptr || ss_ == nullptr || h_ctrl_ == nullptr) return false;
    if (lb_ != 0 || le_ < g_->n_layers || next_ != nullptr || tp_peer_ != nullptr || tp_sync_ != nullptr) return false;
    return true;
}

// The parent graph: one WHILE conditional node; the body is the staging kernel, the window's kernels, the
// window-end stamp and accept_and_step.  The same PDL retry as capture(): if the body will not instantiate with
// programmatic dependent launch edges, both are captured again without them.
bool Verifier::capture_while(std::string& err) {
    if (exec_while_ != nullptr && while_gen_ == win_gen_) return true;
    if (exec_while_ != nullptr) {
        cudaGraphExecDestroy(exec_while_);
        exec_while_ = nullptr;
    }
    const OnDevice on_device(device_);
    if (!capture(1, err)) return false;   // the plain solo graph first: it settles PDL and refreshes the session's state
    // the body's PLE rows gather on the device from the control block's staging (the host's rows would be one
    // window stale behind the device loop); restored after the capture: the ordinary graph keeps its own rows
    const bool ple_forced = ple_dev_ == nullptr && ss_ != nullptr && ss_->ple.ready() && ple_stage();
    if (ple_forced) {
        std::string why;
        ple_dev_ = basalt::kernels::ple_dev_get(*ss_->ple.table, ss_->ple.consts, why);
        if (ple_dev_ == nullptr) {
            err = "verify: while: the PLE table cannot gather on the device (" + why + ")";
            return false;
        }
    }
    struct RestorePle {
        const basalt::kernels::PleDev*& slot;
        bool on;
        ~RestorePle() { if (on) slot = nullptr; }
    } restore_ple{ple_dev_, ple_forced};
    WhileCtrl* const c = m_ctrl_;
    int32_t* const m_pick = m_out_;
    const bool pdl_try = basalt::kernels::pdl_requested() && !pdl_off_;
    std::string rerr;
    bool ok = false;
    for (int attempt = 0; attempt < 2 && !ok; ++attempt) {
        pdl_rec_ = attempt == 0 ? pdl_try : false;
        basalt::kernels::pdl_count() = 0;
        cudaGraph_t par = nullptr;
        if (cudaGraphCreate(&par, 0) != cudaSuccess) { err = "verify: while: the parent graph"; return false; }
        cudaGraphConditionalHandle h = 0;
        cudaGraphNode_t node = nullptr;
        cudaGraph_t body = nullptr;
        cudaGraphNodeParams P{};
        const bool built = cudaGraphConditionalHandleCreate(&h, par, 1, cudaGraphCondAssignDefault) == cudaSuccess &&
                           (P.type = cudaGraphNodeTypeConditional, P.conditional.handle = h,
                            P.conditional.type = cudaGraphCondTypeWhile, P.conditional.size = 1,
                            P.conditional.phGraph_out = &body, true) &&
                           cudaGraphAddNode(&node, par, nullptr, nullptr, 0, &P) == cudaSuccess &&
                           cudaStreamBeginCaptureToGraph(cs_, P.conditional.phGraph_out[0], nullptr, nullptr, 0,
                                                         cudaStreamCaptureModeThreadLocal) == cudaSuccess;
        if (built) {
            const ModelGeometry& g = *g_;
            const basalt::kernels::QsaShapes s = shapes_of(g);
            basalt::kernels::while_stage_launch(c, m_tok_, m_step_, m_pos_, m_pprev_, m_seq_, m_flag_, m_flagA_,
                                                m_flagB_, max_t_, g.n_head, g.n_head_kv, g.idx_q_heads,
                                                (int32_t) s.idx_block,
                                                (int32_t) (s.idx_top_k + s.idx_block - 1), m_commit_,
                                                (int32_t) n_gdn_virt_, cs_);
            ok = record_window(1, cs_, rerr);
            // the window's last node echoes the host's epoch into the mapped stamp, as capture() does
            if (ok && basalt::core::exp_flag("early_launch", 1) != 0)
                basalt::kernels::win_stamp(m_win_ + 1, m_win_, cs_);
            // the window's commit, as the ordinary window's own graph launches right behind it (one-row bucket 0):
            // the window wrote its rows, the commit replays the GDN layers the mid chain did not write in place
            // and appends the indexer and PLE history, before the next window of the body runs.  With the in-place
            // commit (--exp inplace_commit) the window itself wrote the state and the conv history: nothing to add.
            if (ok && !solo_inplace()) ok = record_commit_nodes(cs_, 0, rerr);
            basalt::kernels::while_accept_launch(c, m_pick, h, cs_);
            if (cudaStreamEndCapture(cs_, nullptr) != cudaSuccess) {
                (void) cudaGetLastError();
                ok = false;
                if (rerr.empty()) rerr = cudaGetErrorString(cudaGetLastError());
            }
        } else {
            (void) cudaStreamEndCapture(cs_, nullptr);
            (void) cudaGetLastError();
            rerr = "verify: while: the conditional node or the body capture failed";
        }
        pdl_rec_ = false;
        cudaGraphExec_t exec = nullptr;
        if (ok) ok = cudaGraphInstantiateWithFlags(&exec, par, cudaGraphInstantiateFlagUseNodePriority) == cudaSuccess;
        cudaGraphDestroy(par);
        if (!ok) {
            (void) cudaGetLastError();
            if (exec != nullptr) cudaGraphExecDestroy(exec);
            if (attempt == 0 && pdl_try) {
                basalt::log::warn("basalt verify", "the while graph failed with programmatic dependent launch (%s): "
                                                   "capturing it without", rerr.c_str());
                pdl_off_ = true;
                continue;
            }
            err = rerr.empty() ? std::string("verify: while: the parent graph failed") : rerr;
            return false;
        }
        exec_while_ = exec;
        if (cudaGraphUpload(exec_while_, cs_) != cudaSuccess) (void) cudaGetLastError();
        if (cudaStreamSynchronize(cs_) != cudaSuccess) {
            err = "verify: while: the parent graph's upload";
            return false;
        }
        while_gen_ = win_gen_;
    }
    basalt::log::info("basalt verify", "captured the while parent graph (1-row windows, %d bound, PLE %s)",
                 while_windows_ > 0 ? while_windows_ : 0, ple_forced || (ple_dev_ != nullptr) ? "device" : "off");
    return true;
}

bool Verifier::while_begin(int windows, int64_t pos, int32_t tok, int remaining, const int64_t* stop_ids, int n_stop,
                           WhileMapped* mapped, std::string& err) {
    const OnDevice on_device(device_);
    if (!while_supported()) { err = "verify: while: the verifier does not hold the while path"; return false; }
    if (!all_resident_ || ar_off_) {
        err = "verify: while: the windows are not the resident solo graphs";
        return false;   // the caller takes the ordinary path (a refusal, not an engine error)
    }
    if (windows < 1 || windows > 1024 || remaining < 1) { err = "verify: while: the chunk is out of range"; return false; }
    if (n_gdn_virt_ < 1 || n_gdn_virt_ > 64) { err = "verify: while: the GDN layer table is out of range"; return false; }
    WhileCtrl* const c = h_ctrl_;
    c->pos = pos;
    c->kv_len = pos + 1;
    c->n_keep = 1;
    c->total = 0;
    c->max_new = remaining;
    c->B = windows;
    c->abort = 0;
    c->tok_next = tok;
    c->done_seq = 0;
    c->n_stop = std::min(n_stop, 16);
    for (int i = 0; i < c->n_stop; ++i) c->stop_ids[i] = (int32_t) stop_ids[i];
    c->rope_off = solo_rope_off_;
    c->prev0 = ss_->ple_prev[0];
    c->prev1 = ss_->ple_prev[1];
    for (int64_t gi = 0; gi < n_gdn_virt_; ++gi)
        c->in_place[gi] = gi < (int64_t) in_place_[ar_off_ ? 1 : 0].size() ? in_place_[ar_off_ ? 1 : 0][(size_t) gi] : 0;
    c->pad0 = 0;
    while_windows_ = windows;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!capture_while(err)) return false;
    // the last ordinary window's deferred commit goes out ahead of the chunk (its commit graph on cm_), and the
    // parent follows it on cs_: the ordinary next window's own order_after_commit, before the chunk's first window
    if (!commit_flush(err)) return false;
    order_after_commit(false);
    // the host-side window state the commit bookkeeping and the error paths read, as run_begin leaves it for
    // a one-row window (the mapped staging itself is the device staging kernel's job)
    last_batch_ = false;
    last_t_ = 1;
    last_pos0_ = pos;
    last_tokens_[0] = tok;
    staged_ = false;
    fl_.T = 1;
    fl_.pos0 = pos;
    fl_.k = 0;
    fl_.waiting = false;
    fl_.do_ple = false;
    fl_.ple_early = false;
    fl_.sampled = false;
    fl_.biased = false;
    fl_.early_sample = false;
    fl_.probe = false;
    in_place_run_ = ar_off_ ? 1 : 0;
    graph_stamp_ = false;
    top_valid_ = false;
    head_from_ = 0;
    *(volatile int32_t*) h_head_from_ = head_sampling_ ? 0 : 1;
    if (ar_on() && h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (basalt::core::exp_flag("early_launch", 1) != 0) {
        win_epoch_ += 1;
        *(volatile int32_t*) h_win_ = (int32_t) win_epoch_;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    const cudaError_t le = cudaGraphLaunch(exec_while_, cs_);
    if (le != cudaSuccess) {
        err = std::string("verify: while launch: ") + cudaGetErrorString(le);
        return false;
    }
    lz_pending_ = false;
    (void) cudaStreamQuery(cs_);   // one flush: the driver submits the graph now
    *mapped = WhileMapped{(const volatile unsigned long long*) &c->done_seq, c->ring, &c->abort};
    return true;
}

bool Verifier::while_commit_tick(int32_t fed, std::string& err) {
    // the window wrote its own commit (a one-row window): what remains is what commit(1, err, 2) does for an
    // ordinary one, with the fed row's token in place for the PLE predecessors
    if (while_windows_ <= 0 || last_t_ != 1) { err = "verify: while: no chunk is in flight"; return false; }
    while_fed(fed);
    return commit(1, err, 2);
}

bool Verifier::while_end(std::string& err) {
    const OnDevice on_device(device_);
    const cudaError_t se = cudaStreamSynchronize(cs_);
    if (se != cudaSuccess) { err = std::string("verify: while: ") + cudaGetErrorString(se); return false; }
    if (!window_intact(err)) return false;
    if (!basalt::core::cuda_drain_error("the while chunk's end")) {
        err = "verify: an error latched at the while chunk's end";
        return false;
    }
    if (!ar_plan_intact(err)) return false;
    windows += h_ctrl_ != nullptr ? (int) h_ctrl_->total : 0;
    return true;
}

int64_t Verifier::while_pos() const { return h_ctrl_ != nullptr ? h_ctrl_->pos : -1; }

bool Verifier::while_release(int timeout_ms, std::string& err) {
    (void) err;
    if (h_ctrl_ != nullptr) {
        h_ctrl_->abort = 1;
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    const cudaError_t release_status = release_gpu_waits(timeout_ms);
    basalt::log::warn("basalt verify", "the while chunk stalled (%s)%s", released_note(release_status).c_str(),
                 peer_released().c_str());
    return true;
}

}  // namespace basalt::core
