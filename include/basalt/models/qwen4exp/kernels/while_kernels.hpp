// basalt/models/qwen4exp/kernels/while_kernels.hpp - the K0 device-driven decode loop's two kernels.
//
// `--exp while_decode=B` runs B one-row windows inside one parent graph: a WHILE conditional node whose body
// is the captured solo window with a staging kernel ahead of it and `accept_and_step` behind it.  The staging
// kernel fills the window's mapped inputs (token, QSA step, RoPE positions, PLE predecessors) from the control
// block and raises the hand-off flags, exactly what `Verifier::stage_inputs` plus `ar_handoff` do on the host
// for an ordinary window.  `accept_and_step` reads the window's pick, advances the position and the PLE
// predecessors, publishes the pick to the host's mapped ring (`done_seq` with release semantics), checks the
// stop conditions (max_new, the chunk bound, a stop id, the host's abort) and sets the WHILE's condition.
//
// The mapped control block's layout is fixed (the host holds it at one address for the engine's lifetime).
#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace basalt::kernels {

struct WhileCtrl {
    int64_t pos;           ///< the row position the next window consumes
    int32_t kv_len;        ///< reserved: pos + 1 (not consumed in M0; the QSA step derives it from pos)
    int32_t n_keep;        ///< rows kept per window (M0: 1)
    int32_t total;         ///< windows completed in this parent launch
    int32_t max_new;       ///< stop once total reaches it
    int32_t B;             ///< this parent launch's iteration bound
    uint32_t abort;        ///< host -> device: finish within one iteration (ld.acquire.sys)
    int32_t tok_next;      ///< the row the next window consumes (the previous window's pick)
    uint32_t pad0;
    uint64_t done_seq;     ///< device -> host (st.release.sys): windows completed; ring[i] is window i+1's pick
    int32_t stop_ids[16];  ///< the model's EOS ids (and a request's stop ids, none in M0); n_stop entries
    int32_t n_stop;
    int32_t rope_off;      ///< the request's vision rope offset (0: text)
    int32_t prev0;         ///< the PLE gather's two predecessors, advanced per window by accept_and_step
    int32_t prev1;
    int32_t ring[256];
    int32_t in_place[64];  ///< the one-row window's GDN layers written in place (the commit's staging words)
};
static_assert(offsetof(WhileCtrl, done_seq) % 8 == 0, "the done_seq word is read with a 64-bit release store");

/// Body head: the mapped staging from the control block, then the hand-off.  One block of `min(NH, 128)+` threads.
void while_stage_launch(WhileCtrl* ctrl, int32_t* m_tok, int32_t* m_step, int32_t* m_pos, int32_t* m_pprev,
                        uint32_t* m_seq, uint32_t* m_flag, uint32_t* m_flagA, uint32_t* m_flagB,
                        int64_t max_t, int64_t n_head, int64_t n_head_kv, int64_t idx_q_heads,
                        int32_t idx_block, int32_t width_cap, int32_t* m_commit, int32_t n_gdn, void* stream);

/// Body tail: the pick, the advance, the ring, the stop check and the WHILE condition.  One warp.
void while_accept_launch(WhileCtrl* ctrl, int32_t* m_pick, cudaGraphConditionalHandle handle, void* stream);

}  // namespace basalt::kernels
