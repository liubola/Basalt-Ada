// src/models/qwen4exp/kernels/while_kernels.cu - see include/basalt/models/qwen4exp/kernels/while_kernels.hpp.
#include "basalt/models/qwen4exp/kernels/while_kernels.hpp"

#include <algorithm>
#include <cstddef>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void st_release_sys_u64(unsigned long long* p, unsigned long long v) {
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned ld_acquire_sys_u32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

// The mapped staging an ordinary window's host fills in stage_inputs, from the control block instead: the
// token, the QSA step (pos, n_kv, n_bid, width - the same four derivations as qsa_step_fill), the three RoPE
// position sections, the PLE predecessors, then the flags reset and the hand-off raised (ar_handoff).
__global__ void while_stage_kernel(WhileCtrl* c, int32_t* m_tok, int32_t* m_step, int32_t* m_pos, int32_t* m_pprev,
                                   uint32_t* m_seq, uint32_t* m_flag, uint32_t* m_flagA, uint32_t* m_flagB,
                                   const int64_t max_t, const int64_t n_head, const int64_t n_head_kv,
                                   const int64_t idx_q_heads, const int32_t idx_block, const int32_t width_cap) {
    const int64_t pos = c->pos;
    const int32_t rope = (int32_t) pos + c->rope_off;
    for (int64_t i = threadIdx.x; i < n_head; i += blockDim.x) m_pos[i] = rope;
    for (int64_t i = threadIdx.x; i < n_head_kv; i += blockDim.x) m_pos[max_t * n_head + i] = rope;
    for (int64_t i = threadIdx.x; i < idx_q_heads; i += blockDim.x) m_pos[max_t * (n_head + n_head_kv) + i] = rope;
    if (threadIdx.x == 0) {
        *m_tok = c->tok_next;
        m_pprev[0] = c->prev0;
        m_pprev[1] = c->prev1;
        const int32_t n_kv = (int32_t) pos + 1;
        m_step[0] = (int32_t) pos;           // kStepPos
        m_step[1] = n_kv;                    // kStepNKv
        m_step[2] = n_kv / idx_block;        // kStepNBid
        m_step[3] = n_kv < width_cap ? n_kv : width_cap;   // kStepWidth: qsa_selection_width(n_kv, s)
        *m_seq = 0;
        *m_flagA = 0;
        *m_flagB = 0;
        m_flag[0] = 0;
        m_flag[8] = 0;
        __threadfence_system();
        m_flag[0] = 1;   // the hand-off: the zero-doorbell graph's wait kernels read these
        m_flag[8] = 1;
    }
}

// The window's pick: the position, the PLE predecessors and the chunk's counters advance; the pick lands in
// the host's ring; the stop conditions gate the WHILE.
__global__ void while_accept_kernel(WhileCtrl* c, int32_t* m_pick, const cudaGraphConditionalHandle handle) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const int32_t tok = *m_pick;
    const unsigned long long seq = c->done_seq;
    c->ring[seq & 255] = tok;
    c->tok_next = tok;
    c->prev0 = c->prev1;
    c->prev1 = tok;
    c->pos += 1;
    const int32_t total = c->total + 1;
    c->total = total;
    bool stop = total >= c->max_new || (int64_t) (seq + 1) >= (int64_t) c->B;
    if (!stop)
        for (int i = 0; i < c->n_stop; ++i)
            if (tok == c->stop_ids[i]) { stop = true; break; }
    stop = stop || ld_acquire_sys_u32(&c->abort) != 0;
    __threadfence_system();
    st_release_sys_u64(&c->done_seq, seq + 1);
    // the body must write the condition on every iteration: leaving it is a hang until the watchdog
    if (handle) cudaGraphSetConditional(handle, stop ? 0 : 1);
}

}  // namespace

void while_stage_launch(WhileCtrl* ctrl, int32_t* m_tok, int32_t* m_step, int32_t* m_pos, int32_t* m_pprev,
                        uint32_t* m_seq, uint32_t* m_flag, uint32_t* m_flagA, uint32_t* m_flagB,
                        int64_t max_t, int64_t n_head, int64_t n_head_kv, int64_t idx_q_heads,
                        int32_t idx_block, int32_t width_cap, void* stream) {
    const int threads = (int) std::max<int64_t>(32, std::min<int64_t>(n_head, 128));
    while_stage_kernel<<<1, threads, 0, (cudaStream_t) stream>>>(ctrl, m_tok, m_step, m_pos, m_pprev, m_seq, m_flag,
                                                                 m_flagA, m_flagB, max_t, n_head, n_head_kv,
                                                                 idx_q_heads, idx_block, width_cap);
}

void while_accept_launch(WhileCtrl* ctrl, int32_t* m_pick, cudaGraphConditionalHandle handle, void* stream) {
    while_accept_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ctrl, m_pick, handle);
}

}  // namespace basalt::kernels
