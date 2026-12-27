// src/models/qwen4exp/kernels/qsa_select_wide.cu - the QSA indexer's block scores for a 256-wide indexer head (Qwen4-MoE).
//
// The scores of qsa_select.cu's warp kernels (one warp per (query, block): relu of the head's dot product, summed over the
// four heads, +1e9 for a tail block that has cells), with a lane holding eight dimensions (two float4) where the 128-wide
// kernels hold four.  The tensor-core and two-pass scorers and the register kernels are built for 128 and decline this
// geometry; this is the one that runs it.
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_pool_fp8.hpp"
#include "qsa_select_common.cuh"
#include "basalt/core/progress.hpp"
#include "basalt/log.hpp"

#include <cuda_runtime.h>


namespace basalt::kernels {
namespace {

constexpr int W = 256, HEADS = 4, WARPS = 8;   // R: qsa_select_common.cuh's

// the four heads' relu-summed dot products of a lane's eight dimensions of the key with the query rows `q` (head stride W)
template <bool FP8>
__device__ __forceinline__ float score_block(const void* key, const float* q, int lane) {
    const float4 k0 = pooled_load4<FP8>(key, lane * 4);
    const float4 k1 = pooled_load4<FP8>(key, 128 + lane * 4);
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < HEADS; ++h) {
        const float4 q0 = *reinterpret_cast<const float4*>(q + h * W + lane * 4);
        const float4 q1 = *reinterpret_cast<const float4*>(q + h * W + 128 + lane * 4);
        float d = k0.x * q0.x + k0.y * q0.y + k0.z * q0.z + k0.w * q0.w;
        d += k1.x * q1.x + k1.y * q1.y + k1.z * q1.z + k1.w * q1.w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
        score += d > 0.0f ? d : 0.0f;
    }
    return score;
}

template <bool FP8>
__global__ void __launch_bounds__(WARPS * 32) block_scores_wide_kernel(const void* __restrict__ pooled, int64_t ps,
                                                                       const float* __restrict__ dead,
                                                                       const float* __restrict__ q_idx,
                                                                       const int32_t* __restrict__ steps,
                                                                       int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int64_t b = (int64_t) blockIdx.x * WARPS + (threadIdx.x >> 5);
    if (b > n_bid || b >= max_blocks) return;
    const int lane = threadIdx.x & 31;
    const void* key = b == n_bid ? static_cast<const void*>(dead) : static_cast<const uint8_t*>(pooled) + b * ps * (FP8 ? 1 : 4);
    float score = score_block<FP8>(key, q_idx + qi * HEADS * W, lane);
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

// rows of different sequences: row qi reads its slot's pooled and dead keys
template <bool FP8>
__global__ void __launch_bounds__(WARPS * 32) block_scores_seg_wide_kernel(QsaSegTable tab,
                                                                           const float* __restrict__ q_idx,
                                                                           const int32_t* __restrict__ steps, int nq,
                                                                           int64_t max_blocks, float* __restrict__ out) {
    const int qi = blockIdx.y;
    if (qi >= nq) return;
    const int slot = tab.rows[qi].slot;
    if (slot < 0) return;
    const QsaSegSlot& sl = tab.slots[slot];
    const int32_t* st = steps + (size_t) qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int lane = threadIdx.x & 31;
    const int64_t stride = (int64_t) gridDim.x * WARPS;
    for (int64_t b = (int64_t) blockIdx.x * WARPS + (threadIdx.x >> 5); b <= n_bid && b < max_blocks; b += stride) {
        const void* key = b == n_bid ? static_cast<const void*>(sl.dead)
                                     : static_cast<const void*>(static_cast<const uint8_t*>(static_cast<const void*>(sl.pooled)) + b * sl.pooled_stride * (FP8 ? 1 : 4));
        float score = score_block<FP8>(key, q_idx + (size_t) qi * HEADS * W, lane);
        if (lane == 0) {
            if (b == n_bid && n_kv % R != 0) score += 1e9f;
            out[(size_t) qi * max_blocks + b] = score;
        }
    }
}

}  // namespace

void qsa_block_scores_wide(const float* pooled, int64_t pooled_stride, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (s.idx_dim != W || s.idx_n_head != HEADS || s.idx_block != R || nq > 65535) {
        basalt::log::error("basalt", "qsa_block_scores_wide: unsupported indexer geometry");
        core::end_engine(1);
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const dim3 grid((unsigned) ((reach + WARPS - 1) / WARPS), (unsigned) nq);
    if (qsa_pool_fp8())
        block_scores_wide_kernel<true><<<grid, WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, pooled_stride, dead, q_idx, steps, max_blocks, scores);
    else
        block_scores_wide_kernel<false><<<grid, WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, pooled_stride, dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_wide: %s", cudaGetErrorString(e)); core::end_engine(1); }
}

void qsa_block_scores_seg_wide(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq,
                               int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != W || s.idx_n_head != HEADS || s.idx_block != R || nq > 65535 || t.n_rows < nq) {
        basalt::log::error("basalt", "qsa_block_scores_seg_wide: unsupported indexer geometry or row count");
        core::end_engine(1);
    }
    // 256 CTAs wide like the 128-wide kernel: each strides over the query's blocks
    if (qsa_pool_fp8())
        block_scores_seg_wide_kernel<true><<<dim3(256, (unsigned) nq), WARPS * 32, 0, (cudaStream_t) stream>>>(t, q_idx, steps, (int) nq,
                                                                                                        max_blocks, scores);
    else
        block_scores_seg_wide_kernel<false><<<dim3(256, (unsigned) nq), WARPS * 32, 0, (cudaStream_t) stream>>>(t, q_idx, steps, (int) nq,
                                                                                                         max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "qsa_block_scores_seg_wide: %s", cudaGetErrorString(e)); core::end_engine(1); }
}

}  // namespace basalt::kernels
