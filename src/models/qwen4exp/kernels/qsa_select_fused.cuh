// src/models/qwen4exp/kernels/qsa_select_fused.cuh - one query's block scores and top-k in a single block: the
// scores are block_scores_rg_kernel<1,0>'s arithmetic per key row (all 32 lanes of a warp on the row), staged in
// shared memory; the selection is block_topk_reg_kernel's over the staged scores, a thread its consecutive blocks -
// the same scores and the same ids as the two-kernel path, bitwise.
#pragma once

#include "qsa_select_common.cuh"
#include "qsa_select_seg.cuh"
#include "qsa_select_topk.cuh"

#include "basalt/core/progress.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "smem_opt_in.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <mutex>

namespace basalt::kernels {
namespace {

// The gate is the register kernel's reach (a capacity past it keeps the two-kernel path) and the staged scores'
// shared memory: a capacity of 16,384 blocks stages 64 KiB, which with the selection's 32 KiB of histograms fits
// an SM's opt-in shared memory.
constexpr int64_t kFusedMaxBlocks = 16384;
constexpr size_t kFusedSmem = 64 * 1024;

template <int PER>
__global__ void __launch_bounds__(TK_T) block_scores_topk_kernel(const float* __restrict__ pooled, int64_t ps,
                                                                 const float* __restrict__ dead,
                                                                 const float* __restrict__ q_idx,
                                                                 const int32_t* __restrict__ steps, int64_t max_blocks,
                                                                 int64_t cap, float* __restrict__ scores,
                                                                 int32_t* __restrict__ ids) {
    extern __shared__ __align__(16) float sc_shared[];
    __shared__ int hist[TK_T / 32][256];
    __shared__ int s_warp[33];
    __shared__ int s_digit, s_above;
    pdl_launch_dependents();
    pdl_wait();
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    float* out = scores + qi * max_blocks;
    int32_t* out_ids = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;       // <= PER (the entry checks the capacity)
    // ---- the scores: warp w takes blocks [w * 32 * per, ...), the whole warp on one key row at a time, the
    // rg kernel's arithmetic and tail, one row read ahead
    {
        const float4* qp = reinterpret_cast<const float4*>(q_idx + qi * IDX_HEADS * IDX_DIM) + lane;
        float4 qr[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) qr[h] = qp[h * (IDX_DIM / 4)];
        const bool tail_cells = n_kv % R != 0;
        const int64_t lim = n_bid < max_blocks - 1 ? n_bid : max_blocks - 1;
        const int64_t b0 = (int64_t) warp * 32 * per;
        const int64_t b1 = b0 + 32 * per < lim + 1 ? b0 + 32 * per : lim + 1;
        const auto key_row = [&](int64_t b) {
            return b == n_bid ? reinterpret_cast<const float4*>(dead + lane * 4)[0]
                              : reinterpret_cast<const float4*>(pooled + b * ps + lane * 4)[0];
        };
        const auto score_one = [&](const float4 k4, int64_t b) {
            float x[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[h];
                x[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
            }
            XorTree<IDX_HEADS, 16>::run(x, lane);
            const float r = x[0] > 0.0f ? x[0] : 0.0f;
            const float g1 = __shfl_down_sync(0xffffffffu, r, 8), g2 = __shfl_down_sync(0xffffffffu, r, 16),
                        g3 = __shfl_down_sync(0xffffffffu, r, 24);
            float sc = ((r + g1) + g2) + g3;
            if (b == n_bid && tail_cells) sc += 1e9f;
            if (lane == 0) {
                sc_shared[b] = sc;
                out[b] = sc;
            }
        };
        int64_t b = b0;
        if (b < b1) {
            float4 k4 = key_row(b);
            for (; b + 1 < b1; ++b) {
                const float4 nxt = key_row(b + 1);
                score_one(k4, b);
                k4 = nxt;
            }
            score_one(k4, b);
        }
    }
    __syncthreads();
    // ---- the selection: block_topk_reg_kernel over the staged scores
    const float* sc = sc_shared;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out_ids[j] = (int32_t) j;
        return;
    }
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) key[j] = (b0 + j < b1) ? order_key(sc[b0 + j]) : 0u;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += 32) hist[warp][i] = 0;
        __syncwarp();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int64_t b = b0 + j;
            if (b >= b1) break;
            const int w = weight(b);
            if (w == 0) continue;
            if ((key[j] & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {                                // fold the warps' histograms into warp 0's
            int s = 0;
#pragma unroll
            for (int w2 = 0; w2 < TK_T / 32; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        __syncthreads();
        if (warp == 0) choose_topk_digit(hist[0], width, above, s_digit, s_above);
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] == thr) eq += w;
    }
    int tot;
    const int eq_before = block_excl_scan(eq, s_warp, tot);
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    int64_t wpos = block_excl_scan(sel, s_warp, tot);
    int64_t eq_left = my_eq;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > thr) {
            for (int c = 0; c < w; ++c) out_ids[wpos++] = (int32_t) (b * R + c);
        } else if (key[j] == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out_ids[wpos++] = (int32_t) (b * R + c);
        }
    }
}

}  // namespace

// The decode window's scores and top-k in one launch, for one query, while the capacity fits the register kernel
// and the staged scores fit the block; false for any other call, and the caller runs qsa_block_scores plus
// qsa_block_topk as before. The scores are the rg kernel's and the ids the register kernel's - bitwise.
bool qsa_block_scores_topk(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx,
                           const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s,
                           float* scores, int32_t* ids, void* stream) {
    if (nq != 1) return false;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || pooled_stride < IDX_DIM ||
        cap < qsa_selection_width(kTopkMaxCells, s) || max_blocks <= 0 || max_blocks > kFusedMaxBlocks ||
        pooled == nullptr || dead == nullptr || q_idx == nullptr || steps == nullptr || scores == nullptr ||
        ids == nullptr || stream == nullptr)
        return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<bool> ready[64];   // the shared-memory opt-in is per device
    if (!ready[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(opt_in_mutex());
        if (!ready[dev].load(std::memory_order_relaxed)) {
            if (cudaFuncSetAttribute(block_scores_topk_kernel<TK_PER>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int) kFusedSmem) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            ready[dev].store(true, std::memory_order_release);
        }
    }
    launch_pdl(block_scores_topk_kernel<TK_PER>, dim3(1), dim3(TK_T), (size_t) max_blocks * sizeof(float),
               (cudaStream_t) stream, pooled, pooled_stride, dead, q_idx, steps, max_blocks, cap, scores, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_topk: %s", cudaGetErrorString(e)); core::end_engine(1); }
    return true;
}

}  // namespace basalt::kernels
