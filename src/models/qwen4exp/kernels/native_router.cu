// Adapted from topk-moe.cu/common.cuh in llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; finite F32, 512-expert/10-output path.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/throw.hpp"
#include "resident_plan.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace basalt::kernels {
namespace {
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value += __shfl_xor_sync(0xffffffffu, value, mask, 32);
    return value;
}
__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, mask, 32));
    return value;
}
// a float's bits as an unsigned key in the floats' order
__device__ __forceinline__ uint32_t ordered_bits(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) != 0 ? ~b : (b | 0x80000000u);
}
// the float of ordered_bits' key
__device__ __forceinline__ float ordered_float(uint32_t k) { return __uint_as_float((k & 0x80000000u) != 0 ? k ^ 0x80000000u : ~k); }
// REG = experts / 32 (16: 512 experts, 8: 256), KT = experts picked, CG: read the logits back from L2 (__ldcg) after a
// device counter said every block of the same grid is done - an L1 line of an earlier launch would route stale bits
// one token's selection by one warp (`lane` its lane)
template <int REG, int KT, bool NORM, bool CG = false>
__device__ __forceinline__ int route_row(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                         float* __restrict__ weights, int lane) {
    float values[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        if constexpr (CG) values[i] = __ldcg(logits + lane + i * 32);
        else values[i] = logits[lane + i * 32];
    }
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) maximum = max(maximum, values[i]);
    // the warp's largest logit as one integer reduction over the ordered bits (a lane's maximum is never a NaN; +0 and -0
    // subtract alike below)
    maximum = ordered_float(__reduce_max_sync(0xffffffffu, ordered_bits(maximum)));
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
    // the lane's experts sorted once, largest probability first and the lower expert first on a tie: a key holds the
    // value's ordered bits over the expert's complement, so the picks below only pop the winning lane's head
    unsigned long long key[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
        key[i] = (unsigned long long) ordered_bits(values[i]) << 32 | (uint32_t) ~(lane + i * 32);
    }
#pragma unroll
    for (int k = 2; k <= REG; k <<= 1) {
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
            for (int i = 0; i < REG; ++i) {
                const int l = i ^ j;
                if (l > i) {
                    const unsigned long long a = key[i], b = key[l];
                    const bool swap = (i & k) == 0 ? a < b : a > b;
                    key[i] = swap ? b : a;
                    key[l] = swap ? a : b;
                }
            }
        }
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int mine = 0;   // lane < KT: the expert of rank `lane`
    for (int rank = 0; rank < KT; ++rank) {
        // the warp's largest value, the lowest expert on a tie: two integer reductions on the heads' ordered bits (a value
        // here is a softmax probability or -FLT_MAX, never a NaN or a denormal, so the bits order as the floats)
        const uint32_t head = (uint32_t) (key[0] >> 32);
        const uint32_t top = __reduce_max_sync(0xffffffffu, head);
        const int expert = (int) __reduce_min_sync(0xffffffffu, head == top ? ~(uint32_t) key[0] : 0xffffffffu);
        const float best = ordered_float(top);
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i + 1 < REG; ++i) key[i] = key[i + 1];
            key[REG - 1] = 0ull;   // below every value: a drained lane never wins
            ids[rank] = expert;
            // Deliberately accumulate by WINNING EXPERT lane, not output rank.
            // Multiple selected experts in one lane add in selection order.
            selected_sum += best;
        }
        if (rank == lane) { selected = best; mine = expert; }
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < KT) weights[lane] = NORM ? selected * inverse_selected_sum : selected;   // !NORM: the softmax probabilities as they are
    return mine;
}
template <int REG, int KT, bool NORM>
__launch_bounds__(256, 1)
__global__ void route(const float* __restrict__ logits, int32_t* __restrict__ ids,
                      float* __restrict__ weights) {
    pdl_wait();
    // Preserve the pinned 32x8 block geometry; only row zero is active here.
    // blockIdx.x = the token (a multi-token launch; 0 for the single one)
    if (threadIdx.y != 0) return;
    route_row<REG, KT, NORM>(logits + (size_t) blockIdx.x * (REG * 32), ids + (size_t) blockIdx.x * KT,
                             weights + (size_t) blockIdx.x * KT, threadIdx.x);
}
template <int P>
__device__ __forceinline__ float mmvf_reduce_scatter(float (&v)[P], int lane) {
    static_assert(P >= 1 && P <= 32 && (P & (P - 1)) == 0, "a power of two up to 32");
    int o = 16;
#pragma unroll
    for (int m = P; m > 1; m >>= 1, o >>= 1) {
        const bool upper = (lane & o) != 0;
#pragma unroll
        for (int i = 0; i < m / 2; ++i) {
            const float send = upper ? v[i] : v[i + m / 2];
            const float keep = upper ? v[i + m / 2] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    float x = v[0];
#pragma unroll
    for (; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
// Register-light bit-identical variant of route_row: replaces the 64-bit key sort with an alive bitmask and
// __reduce_max_sync / __reduce_min_sync, keeping exact tie-break (lowest expert id) and winning-lane sum order.
template <int REG, int KT, bool NORM, bool L2_LOAD = false>
__device__ __forceinline__ int route_row_fast(const float* logits, int32_t* __restrict__ ids,
                                              float* __restrict__ weights, int lane, int32_t* s_ids_row = nullptr) {
    static_assert(REG <= 31, "alive bitmask fits in uint32_t");
    float values[REG];
#pragma unroll
    for (int i = 0; i < REG; ++i)
        values[i] = L2_LOAD ? __ldcg(&logits[lane + i * 32]) : logits[lane + i * 32];
    __syncwarp();
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < REG; ++i) maximum = max(maximum, values[i]);
    maximum = ordered_float(__reduce_max_sync(0xffffffffu, ordered_bits(maximum)));
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
#pragma unroll
    for (int i = 0; i < REG; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
    }
    uint32_t alive = (1u << REG) - 1u;
    float selected = 0.0f, selected_sum = 0.0f;
    int mine = 0;
    for (int rank = 0; rank < KT; ++rank) {
        uint32_t lbest = 0u;
        int lidx = REG;
#pragma unroll
        for (int i = 0; i < REG; ++i) {
            if ((alive >> i) & 1u) {
                const uint32_t k = ordered_bits(values[i]);
                if (k > lbest) { lbest = k; lidx = i; }
            }
        }
        const uint32_t top = __reduce_max_sync(0xffffffffu, lbest);
        const int expert = (int) __reduce_min_sync(0xffffffffu,
                                                   (lbest == top && lidx < REG) ? (lane + lidx * 32) : 0x7fffffff);
        const float best = ordered_float(top);
        if ((expert & 31) == lane) {
            alive &= ~(1u << (expert >> 5));
            ids[rank] = expert;
            selected_sum += best;
            if (s_ids_row != nullptr) s_ids_row[rank] = expert;
        }
        if (rank == lane) { selected = best; mine = expert; }
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < KT) weights[lane] = NORM ? selected * inverse_selected_sum : selected;
    return mine;
}
template <int NE_MAX>
struct Plan64Smem {
    int32_t ids[64];
    uint8_t cnt[NE_MAX];
    uint8_t first[NE_MAX];
    uint8_t rank[64];
    int32_t ent[NE_MAX];
    int32_t wg[2], we[2];
    unsigned bad_w[2];
};
// Two-warp resident plan for n_tok <= kGroupMaxEntries and n_tok * KT <= 64 (every active expert has one group).
// Called only by threads tid in [0, 64) after all s_plan.ids[0..n-1] and s_plan.cnt[0..NE_MAX-1]==0 are visible.
template <int KT, int BITS, int NE_MAX>
__device__ __forceinline__ void plan_64(int tid, int n_tok, const ResidentPlanArgs& p, Plan64Smem<NE_MAX>& s) {
    const int n = n_tok * KT;
    const int x = tid < n ? s.ids[tid] : -1;
    const int32_t slot = tid < n && x >= 0 && x < p.n_expert ? p.res[x] : -1;
    if (p.tally != nullptr && slot >= 0) atomicAdd(&p.tally[x], 1u);
    const unsigned bad_ballot = __ballot_sync(0xffffffffu, tid < n && slot < 0);
    if ((tid & 31) == 0) s.bad_w[tid >> 5] = bad_ballot;
    asm volatile("barrier.sync 1, 64;" ::: "memory");
    if ((s.bad_w[0] | s.bad_w[1]) != 0u) {
        if (tid == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    if (tid < 32) {
        for (int c = 0; c < n; c += 32) {
            const int j = c + tid;
            const int ex = j < n ? s.ids[j] : -1;
            unsigned same = __ballot_sync(0xffffffffu, j < n);
#pragma unroll
            for (int bit = 0; bit < BITS; ++bit) {
                const unsigned set = __ballot_sync(0xffffffffu, (ex >> bit) & 1);
                same &= (ex >> bit) & 1 ? set : ~set;
            }
            if (j < n) {
                const int base = (int) s.cnt[ex];
                const int r = base + __popc(same & ((1u << tid) - 1u));
                s.rank[j] = (uint8_t) r;
                if (r == 0) s.first[ex] = (uint8_t) j;
                __syncwarp(same);
                if (tid == __ffs(same) - 1) s.cnt[ex] = (uint8_t) (base + __popc(same));
            }
            __syncwarp();
        }
    }
    asm volatile("barrier.sync 1, 64;" ::: "memory");
    const int lane = tid & 31, w = tid >> 5;
    const bool is_first = tid < n && (int) s.first[x] == tid;
    const int wg_mine = is_first ? 1 : 0;
    const int we_mine = is_first ? (int) s.cnt[x] : 0;
    int ig = wg_mine, ie = we_mine;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int vg = __shfl_up_sync(0xffffffffu, ig, o);
        const int ve = __shfl_up_sync(0xffffffffu, ie, o);
        if (lane >= o) { ig += vg; ie += ve; }
    }
    if (lane == 31) { s.wg[w] = ig; s.we[w] = ie; }
    asm volatile("barrier.sync 1, 64;" ::: "memory");
    const int base_g = (w == 1 ? s.wg[0] : 0) + ig - wg_mine;
    const int base_e = (w == 1 ? s.we[0] : 0) + ie - we_mine;
    const int groups = s.wg[0] + s.wg[1];
    const long long capx = p.capx;
    int32_t* counts = p.plan;
    int32_t* start = p.plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
    int32_t* start2 = p.plan + ptr_off + 4 * capx;
    if (is_first) {
        s.ent[x] = base_e;
        ptr[base_g] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
        start[base_g] = base_e;
    }
    asm volatile("barrier.sync 1, 64;" ::: "memory");
    if (tid < n) {
        const int at = s.ent[x] + (int) s.rank[tid];
        dst[at] = tid;
        tok[at] = tid / KT;
    }
    if (tid == 0) {
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
    }
}
// The window's rows routed by the warps of one block (warp w takes rows w, w + 32, ...), then the block plans them
// (resident_plan's kernel, the same plan): one launch where there were two
template <int REG, int KT, bool NORM>
__launch_bounds__(kResidentPlanMax, 1)
__global__ void route_plan(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                           int n_tok, ResidentPlanArgs p) {
    pdl_wait();
    pdl_launch_dependents();
    for (int t = (int) threadIdx.y; t < n_tok; t += (int) blockDim.y)
        route_row<REG, KT, NORM>(logits + (size_t) t * (REG * 32), ids + (size_t) t * KT, weights + (size_t) t * KT,
                                 threadIdx.x);
    __syncthreads();   // the ids the block wrote, read back by other threads of the block
    resident_plan_block((int) (threadIdx.y * blockDim.x + threadIdx.x), ids, n_tok * KT, KT, p.res, p.n_expert,
                        p.cache_base, p.slot_off, p.blob, p.plan, p.capx, nullptr, 0, p.plan_err, p.tally);
}
// Medium windows (n_tok in [2, kGroupMaxEntries] and n_tok * KT <= 64): one warp per token routing via route_row_fast,
// then two warps building the resident plan with plan_64.
template <int REG, int KT, bool NORM>
__launch_bounds__(256, 1)
__global__ void route_plan_med(const float* logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                               int n_tok, ResidentPlanArgs p) {
    constexpr int NE_MAX = REG * 32;
    constexpr int BITS = NE_MAX <= 256 ? 8 : 9;
    __shared__ Plan64Smem<NE_MAX> s_plan;
    pdl_wait();
    pdl_launch_dependents();
    const int lane = (int) threadIdx.x, w = (int) threadIdx.y;
    const int tid = w * 32 + lane;
    const int n_threads = (int) blockDim.y * 32;
    for (int e = tid; e < NE_MAX; e += n_threads) s_plan.cnt[e] = 0;
    route_row_fast<REG, KT, NORM, false>(logits + (size_t) w * NE_MAX, ids + (size_t) w * KT,
                                         weights + (size_t) w * KT, lane, s_plan.ids + w * KT);
    __syncthreads();
    if (tid < 64) plan_64<KT, BITS, NE_MAX>(tid, n_tok, p, s_plan);
}
// Fused BF16xFP32 router+shared-gate GEMV (n_in=2048, n_expert=256, k=8, n_tok<=NT), top-8 routing, and resident plan.
// x is the launch before's output: no __restrict__, so its loads stay below pdl_wait.
template <int R, int NT, bool NORM, int MIN_BLOCKS>
__launch_bounds__(256, MIN_BLOCKS)
__global__ void router_pair_plan_2048_kernel(const float* x, int64_t ldx,
                                             const uint16_t* __restrict__ w_router,
                                             float* __restrict__ logits,
                                             const uint16_t* __restrict__ w_sh,
                                             float* __restrict__ sh_g,
                                             int32_t* __restrict__ ids,
                                             float* __restrict__ weights,
                                             int n_tok, ResidentPlanArgs p,
                                             uint32_t* done_ctr) {
    constexpr int N_IN = 2048, NE = 256, KT = 8;
    constexpr int P = R * NT;
    constexpr int SHIFT = (P == 32) ? 0 : (P == 16) ? 1 : (P == 8) ? 2 : (P == 4) ? 3 : 4;
    static_assert(R == 4, "256 router rows in 64 blocks plus 1 shared-gate block");
    static_assert(NT == 1 || NT == 4 || NT == 8, "instantiated for NT in {1, 4, 8}");
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const bool is_sh = (int) blockIdx.x == NE / R;
    const uint32_t* wb = reinterpret_cast<const uint32_t*>(is_sh ? w_sh : w_router + (size_t) blockIdx.x * R * N_IN);
    const size_t rstride = is_sh ? 0u : (size_t) (N_IN / 2);
    uint32_t wd[R][4];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    // Preload weights as non-.nc global loads so ptxas keeps them strictly before griddepcontrol.wait.
    auto preload = [](const uint32_t* ptr) -> uint32_t {
        uint32_t v;
        asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
        return v;
    };
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!is_sh || r == 0) {
            const uint32_t* rowp = wb + (size_t) r * rstride + t;
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) wd[r][ii] = preload(rowp + ii * 256);
        } else {
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) wd[r][ii] = 0u;
        }
    }
    pdl_wait();
#else
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (!is_sh || r == 0) {
            const uint32_t* rowp = wb + (size_t) r * rstride + t;
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) wd[r][ii] = rowp[ii * 256];
        } else {
#pragma unroll
            for (int ii = 0; ii < 4; ++ii) wd[r][ii] = 0u;
        }
    }
    pdl_wait();
#endif
    float acc[P];
#pragma unroll
    for (int i = 0; i < P; ++i) acc[i] = 0.0f;
#pragma unroll
    for (int ii = 0; ii < 4; ++ii) {
        float2 in[NT];
#pragma unroll
        for (int k = 0; k < NT; ++k)
            in[k] = (NT == 1 || k < n_tok) ? reinterpret_cast<const float2*>(x + (size_t) k * ldx)[t + ii * 256]
                                           : make_float2(0.f, 0.f);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (is_sh && r > 0) break;
            const float a = f32_from_bf16((uint16_t) wd[r][ii]);
            const float b = f32_from_bf16((uint16_t) (wd[r][ii] >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                acc[r * NT + k] = __fmaf_rn(a, in[k].x, acc[r * NT + k]);
                acc[r * NT + k] = __fmaf_rn(b, in[k].y, acc[r * NT + k]);
            }
        }
    }
    __shared__ float partials[P][9];
    __shared__ bool is_last;
    const float rs = mmvf_reduce_scatter<P>(acc, lane);
    if ((lane & ((1 << SHIFT) - 1)) == 0) partials[lane >> SHIFT][warp] = rs;
    __syncthreads();
    if (warp == 0) {
        if (lane < P) {
            float q[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) q[i] = partials[lane][i] + 0.0f;
            const float e = ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
            const int r = lane / NT, k = lane % NT;
            if (NT == 1 || k < n_tok) {
                if (!is_sh) logits[(size_t) k * NE + (size_t) blockIdx.x * R + r] = e;
                else if (r == 0) sh_g[k] = e;
            }
        }
        __threadfence();
        __syncwarp();
        if (lane == 0) {
            uint32_t prior;
            asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(prior) : "l"(done_ctr) : "memory");
            is_last = (prior == gridDim.x - 1u);
        }
    }
    __syncthreads();
    if (!is_last) return;
    if (t == 0) *done_ctr = 0u;
    pdl_launch_dependents();
    if constexpr (NT == 1) {
        if (warp == 0) {
            const int expert = route_row_fast<8, KT, NORM, true>(logits, ids, weights, lane, nullptr);
            const int32_t slot = lane < KT && expert >= 0 && expert < p.n_expert ? p.res[expert] : -1;
            if (p.tally != nullptr && slot >= 0) atomicAdd(&p.tally[expert], 1u);
            if (__ballot_sync(0xffffffffu, lane < KT && slot < 0) != 0u) {
                if (lane == 0) {
                    p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
                    if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
                }
                return;
            }
            const long long capx = p.capx;
            int32_t* counts = p.plan;
            int32_t* start = p.plan + 4;
            int32_t* dst = start + capx + 1;
            int32_t* tok = dst + capx;
            const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
            unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
            int32_t* start2 = p.plan + ptr_off + 4 * capx;
            if (lane < KT) {
                ptr[lane] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
                start[lane] = lane;
                dst[lane] = lane;
                tok[lane] = 0;
            }
            if (lane == 0) {
                start[KT] = KT;
                start2[0] = KT;
                counts[0] = KT;
                counts[1] = KT;
                counts[2] = 0;
            }
        }
    } else if constexpr (NT == 4) {
        __shared__ int32_t s_ids[32];
        if (warp < n_tok) {
            route_row_fast<8, KT, NORM, true>(logits + (size_t) warp * NE,
                                              ids + (size_t) warp * KT,
                                              weights + (size_t) warp * KT,
                                              lane, s_ids + warp * KT);
        }
        __syncthreads();
        if (warp == 0) {
            const int n = n_tok * KT;
            const int x_id = lane < n ? s_ids[lane] : -1;
            const int32_t slot = lane < n && x_id >= 0 && x_id < p.n_expert ? p.res[x_id] : -1;
            if (p.tally != nullptr && slot >= 0) atomicAdd(&p.tally[x_id], 1u);
            if (__ballot_sync(0xffffffffu, lane < n && slot < 0) != 0u) {
                if (lane == 0) {
                    p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
                    if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
                }
                return;
            }
            unsigned same = __ballot_sync(0xffffffffu, lane < n);
#pragma unroll
            for (int bit = 0; bit < 8; ++bit) {
                const unsigned set = __ballot_sync(0xffffffffu, (x_id >> bit) & 1);
                same &= (x_id >> bit) & 1 ? set : ~set;
            }
            const int first = lane < n ? __ffs(same) - 1 : 32;
            const bool is_first = lane < n && first == lane;
            const unsigned firsts = __ballot_sync(0xffffffffu, is_first);
            int ent = 0;
            for (int i = 0; i < 32; ++i) {
                const int fi = __shfl_sync(0xffffffffu, first, i);
                ent += i < n && fi < first ? 1 : 0;
            }
            const long long capx = p.capx;
            int32_t* counts = p.plan;
            int32_t* start = p.plan + 4;
            int32_t* dst = start + capx + 1;
            int32_t* tok = dst + capx;
            const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
            unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
            int32_t* start2 = p.plan + ptr_off + 4 * capx;
            if (is_first) {
                const int grp = __popc(firsts & ((1u << lane) - 1u));
                ptr[grp] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
                start[grp] = ent;
            }
            if (lane < n) {
                const int at = ent + __popc(same & ((1u << lane) - 1u));
                dst[at] = lane;
                tok[at] = lane / KT;
            }
            if (lane == 0) {
                const int groups = __popc(firsts);
                start[groups] = n;
                start2[0] = n;
                counts[0] = groups;
                counts[1] = n;
                counts[2] = 0;
            }
        }
    } else {
        __shared__ Plan64Smem<NE> s_plan;
        s_plan.cnt[t] = 0;
        if (warp < n_tok) {
            route_row_fast<8, KT, NORM, true>(logits + (size_t) warp * NE,
                                              ids + (size_t) warp * KT,
                                              weights + (size_t) warp * KT,
                                              lane, s_plan.ids + warp * KT);
        }
        __syncthreads();
        if (t < 64) plan_64<KT, 8, NE>(t, n_tok, p, s_plan);
    }
}
// One token: route_plan's output for n_tok == 1 from one warp. The picks are distinct experts, so every expert has one entry
// and one group: entry j is group j (pointer of its slot, start j), dst j, token 0; the same bits as resident_plan_block's
// plan, with no block barrier and no shared memory
template <int REG, int KT, bool NORM>
__device__ __forceinline__ void route_plan1_body(const float* __restrict__ logits, int32_t* __restrict__ ids,
                                                 float* __restrict__ weights, ResidentPlanArgs p, int lane) {
    const int expert = route_row<REG, KT, NORM, true>(logits, ids, weights, lane);
    const int32_t slot = lane < KT && expert >= 0 && expert < p.n_expert ? p.res[expert] : -1;
    if (p.tally != nullptr && slot >= 0) atomicAdd(&p.tally[expert], 1u);   // the expert map's routed counts
    if (__ballot_sync(0xffffffffu, lane < KT && slot < 0) != 0u) {   // an expert not in VRAM: the empty plan, and the host is told
        if (lane == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    const long long capx = p.capx;
    int32_t* counts = p.plan;
    int32_t* start = p.plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
    int32_t* start2 = p.plan + ptr_off + 4 * capx;
    if (lane < KT) {
        ptr[lane] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
        start[lane] = lane;
        dst[lane] = lane;
        tok[lane] = 0;
    }
    if (lane == 0) {
        start[KT] = KT;
        start2[0] = KT;
        counts[0] = KT;
        counts[1] = KT;
        counts[2] = 0;
    }
}
template <int REG, int KT, bool NORM>
__launch_bounds__(32, 1)
__global__ void route_plan1(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                            ResidentPlanArgs p) {
    pdl_wait();
    // the dependent launch is released here, not at this kernel's exit: the expert gate/up's blocks are resident and wait
    // for this plan in their own pdl_wait (which also waits for this grid's memory), instead of launching a few us late
    pdl_launch_dependents();
    route_plan1_body<REG, KT, NORM>(logits, ids, weights, p, (int) threadIdx.x);
}
// A few tokens (every entry in one warp's lanes): route_plan's output with a warp a token routing, then warp 0 planning.
// Fewer entries than a group holds, so each expert has one group; groups follow their experts' first entries and an
// expert's entries keep their order: the same plan as resident_plan_block's, with one block barrier
template <int REG, int KT, bool NORM>
__launch_bounds__(128, 1)
__global__ void route_plan_few(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights,
                               int n_tok, ResidentPlanArgs p) {
    pdl_wait();
    pdl_launch_dependents();   // as route_plan1: the experts' blocks wait for this grid in their own pdl_wait
    const int lane = (int) threadIdx.x, w = (int) threadIdx.y;
    route_row<REG, KT, NORM>(logits + (size_t) w * (REG * 32), ids + (size_t) w * KT, weights + (size_t) w * KT, lane);
    __syncthreads();   // the ids the warps wrote, read back by warp 0
    if (w != 0) return;
    const int n = n_tok * KT;
    const int x = lane < n ? ids[lane] : -1;
    const int32_t slot = lane < n && x >= 0 && x < p.n_expert ? p.res[x] : -1;
    if (p.tally != nullptr && slot >= 0) atomicAdd(&p.tally[x], 1u);   // the expert map's routed counts
    if (__ballot_sync(0xffffffffu, lane < n && slot < 0) != 0u) {   // an expert not in VRAM: the empty plan, and the host is told
        if (lane == 0) {
            p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
            if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
        }
        return;
    }
    unsigned same = __ballot_sync(0xffffffffu, lane < n);   // the lanes of x (resident_plan_block's ballots)
#pragma unroll
    for (int bit = 0; bit < 10; ++bit) {
        const unsigned set = __ballot_sync(0xffffffffu, (x >> bit) & 1);
        same &= (x >> bit) & 1 ? set : ~set;
    }
    const int first = lane < n ? __ffs(same) - 1 : 32;
    const bool is_first = lane < n && first == lane;
    const unsigned firsts = __ballot_sync(0xffffffffu, is_first);
    int ent = 0;   // the entries of the experts whose first entry comes earlier
    for (int i = 0; i < 32; ++i) {
        const int fi = __shfl_sync(0xffffffffu, first, i);
        ent += i < n && fi < first ? 1 : 0;
    }
    const long long capx = p.capx;
    int32_t* counts = p.plan;
    int32_t* start = p.plan + 4;
    int32_t* dst = start + capx + 1;
    int32_t* tok = dst + capx;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
    int32_t* start2 = p.plan + ptr_off + 4 * capx;
    if (is_first) {
        const int grp = __popc(firsts & ((1u << lane) - 1u));
        ptr[grp] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
        start[grp] = ent;
    }
    if (lane < n) {
        const int at = ent + __popc(same & ((1u << lane) - 1u));
        dst[at] = lane;
        tok[at] = lane / KT;
    }
    if (lane == 0) {
        const int groups = __popc(firsts);
        start[groups] = n;
        start2[0] = n;
        counts[0] = groups;
        counts[1] = n;
        counts[2] = 0;
    }
}
// The residency-biased router: the weights are `route`'s, the selection ranks the resident experts' probabilities times
// `boost`. One warp a token.  `logits` (the router kernel's output) is not __restrict__: nvcc may hoist a restrict
// const pointer's loads (ld.global.nc) above pdl_wait.
__launch_bounds__(32, 1)
__global__ void route_prior(const float* logits, ResidentTabs held, float boost, int32_t* __restrict__ ids,
                            float* __restrict__ weights, unsigned long long* counts) {
    pdl_wait();
    logits += (size_t) blockIdx.x * 512; ids += (size_t) blockIdx.x * 10; weights += (size_t) blockIdx.x * 10;
    const int lane = threadIdx.x;
    float values[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) values[i] = logits[lane + i * 32];
    float maximum = -INFINITY;
#pragma unroll
    for (int i = 0; i < 16; ++i) maximum = max(maximum, values[i]);
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] = expf(values[i] - maximum);
        sum += values[i];
    }
    const float reciprocal = 1.0f / warp_sum(sum);
    float score[16];
    uint32_t resident = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        values[i] *= reciprocal;
        if (__isnanf(values[i])) values[i] = -FLT_MAX;
        const bool in = held.held(lane + i * 32);
        resident |= (uint32_t) in << i;
        score[i] = in ? values[i] * boost : values[i];
    }
    // the tenth largest probability of the unbiased router, to count the picks the bias changed
    float tenth = 0.0f;
    if (counts != nullptr) {
        float u[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) u[i] = values[i];
        for (int rank = 0; rank < 10; ++rank) {
            float best = u[0];
#pragma unroll
            for (int i = 1; i < 16; ++i) best = max(best, u[i]);
            best = warp_max(best);
            tenth = best;
            int hit = 16;
#pragma unroll
            for (int i = 15; i >= 0; --i) if (u[i] == best) hit = i;
            const unsigned lanes = __ballot_sync(0xffffffffu, hit < 16);
            if (lane == __ffs(lanes) - 1) {
#pragma unroll
                for (int i = 0; i < 16; ++i) if (i == hit) u[i] = -INFINITY;
            }
        }
    }
    float selected = 0.0f, selected_sum = 0.0f;
    int selected_res = 0;
    for (int rank = 0; rank < 10; ++rank) {
        float best = score[0], prob = values[0];
        int expert = lane, in = (int) (resident & 1u);
#pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (score[i] > best) { best = score[i]; prob = values[i]; expert = lane + i * 32; in = (int) (resident >> i & 1u); }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const float other_prob = __shfl_xor_sync(0xffffffffu, prob, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            const int other_in = __shfl_xor_sync(0xffffffffu, in, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; prob = other_prob; expert = other_id; in = other_in; }
        }
        if ((expert & 31) == lane) {
            score[expert / 32] = -INFINITY;
            ids[rank] = expert;
            selected_sum += prob;
        }
        if (rank == lane) { selected = prob; selected_res = in; }
    }
    selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
    const float inverse_selected_sum = 1.0f / selected_sum;
    if (lane < 10) weights[lane] = selected * inverse_selected_sum;
    if (counts != nullptr) {
        const unsigned changed = __ballot_sync(0xffffffffu, lane < 10 && selected < tenth);
        const unsigned outside = __ballot_sync(0xffffffffu, lane < 10 && selected_res == 0);
        if (lane == 0) {
            atomicAdd(&counts[3], 10ull);
            atomicAdd(&counts[4], (unsigned long long) __popc(changed));
            atomicAdd(&counts[5], (unsigned long long) __popc(outside));
        }
    }
}
// ---- the router's GEMV, its routing and its plan in one launch ----

// the single-row MMVF's reductions (native_bf16.cu's mmvf_warp_scatter<8> and mmvf_block_scatter's second tree),
// so a logit carries the two-launch path's bits
template <int BS>
__device__ __forceinline__ float gemv8_warp_total(float (&a)[8]) {
    const int lane = (int) threadIdx.x & 31;
#pragma unroll
    for (int off = 16; off >= 8; off >>= 1)
#pragma unroll
        for (int i = 0; i < 8; ++i) a[i] += __shfl_xor_sync(0xffffffffu, a[i], off, 32);
#pragma unroll
    for (int half = 4; half >= 1; half >>= 1) {
        const bool up = (lane & half) != 0;
#pragma unroll
        for (int i = 0; i < half; ++i) {
            const float mine = up ? a[i + half] : a[i];
            const float other = up ? a[i] : a[i + half];
            a[i] = mine + __shfl_xor_sync(0xffffffffu, other, half, 32);
        }
    }
    return a[0];
}
// lanes 0..7 end with the eight items' totals over the block's eight warps, the original's second tree
__device__ __forceinline__ float gemv8_block_total(float (&a)[8]) {
    __shared__ float partial[8][9];
    const int t = (int) threadIdx.x, lane = t & 31;
    const float warp_total = gemv8_warp_total<256>(a);
    if (lane < 8) partial[lane][t >> 5] = warp_total;
    __syncthreads();
    if (t >= 8) return 0.0f;
    float q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) q[i] = partial[t][i] + 0.0f;
    return ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
}

// Grid (n_out + 1 extra-row block when w1 is set) x tiles of 8 tokens, BS = 256 threads.  Blocks [0, n_out) walk
// their weight row's pairs in the single-row MMVF's order and, beside the logits, turn their tile's activation rows
// into the f16 words the NVFP4 tile kernels read (rows_kernel's layout and rounding; a shuffle a word); the extra
// row's block lands it in y1 per token.  Every block takes a ticket on the device counter when its work is out
// (fenced); the block whose ticket is the last routes the window's rows with route_row and plans them with
// resident_plan_block - no block ever waits for another to be scheduled, so resident spinners on other streams
// cannot starve the grid.  The kernel leaves the counter zero.  Every logit, pick and plan byte is the two-launch
// path's (bf16_gemv_fp32_mmvf + native_router_multi/plan).  x is the launch before's output: no __restrict__, its
// loads stay below pdl_wait.
template <int REG, int KT, bool NORM>
__launch_bounds__(256, 1)
__global__ void router_gemv_route(const float* x, int64_t ldx, const uint16_t* __restrict__ w, float* __restrict__ logits,
                                  int64_t ldy, const uint16_t* __restrict__ w1, float* __restrict__ y1,
                                  int32_t* __restrict__ ids, float* __restrict__ weights, uint16_t* __restrict__ xh,
                                  int n_tok, int n1, ResidentPlanArgs p, unsigned* ctr) {
    pdl_wait();
    constexpr int BS = 256, NT = 8, NPAIRS = 1024, NOUT = REG * 32, WORDS = NT * 1024;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r = (int) blockIdx.x, k0 = (int) blockIdx.y * NT;
    const int rows = min(n_tok - k0, NT);
    const bool extra = r == NOUT;
    const uint16_t* __restrict__ wr = extra ? w1 : w + (size_t) r * (NPAIRS * 2);
    // the weights are constant data: the row's first pair is staged and the rest pulled into L2 while they arrive
    const uint32_t first_weight = t < NPAIRS ? reinterpret_cast<const uint32_t*>(wr)[t] : 0u;
    for (int pair = t + BS; pair < NPAIRS; pair += BS)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(reinterpret_cast<const uint32_t*>(wr) + pair));
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    for (int pair = t; pair < NPAIRS; pair += BS) {
        const uint32_t weight = pair == t ? first_weight : reinterpret_cast<const uint32_t*>(wr)[pair];
        const float w0 = f32_from_bf16((uint16_t) weight), wh = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const float2 in = k < rows ? reinterpret_cast<const float2*>(x + (size_t) (k0 + k) * ldx)[pair]
                                       : make_float2(0.f, 0.f);
            acc[k] = __fmaf_rn(w0, in.x, acc[k]);
            acc[k] = __fmaf_rn(wh, in.y, acc[k]);
        }
    }
    const float sum = gemv8_block_total(acc);
    if (t < NT && t < rows) {
        if (extra) y1[k0 + t] = sum;
        else logits[(size_t) (k0 + t) * ldy + r] = sum;
    }
    if (xh != nullptr && !extra) {   // the tile's rows to f16, this block's words (row k's word (g, j) with 8g + j = r;
        // rows_kernel's words: uint32 at 8g + j, a half2 of x[16g + j] and x[16g + j + 8])
        for (int wl = r; wl < WORDS; wl += NOUT) {
            const int k = wl >> 10;
            if (k >= rows) break;
            const int rem = wl & 1023, g2 = rem >> 3, j2 = rem & 7;
            const int A = 16 * g2 + j2, p2 = A >> 1;   // the float2 holding element A (its +4 partner holds A + 8,
            // the same low or high half); A is odd for odd j, so the pair's low half is not always it
            const float2 in2 = reinterpret_cast<const float2*>(x + (size_t) (k0 + k) * ldx)[(size_t) ((t & 255) + ((p2 >> 8) << 8))];
            const float myv = (A & 1) ? in2.y : in2.x;
            const float otherv = __shfl_xor_sync(0xffffffffu, myv, 4);
            if (t == (p2 & 255)) {
                const __half2 h = __floats2half2_rn(myv, otherv);
                reinterpret_cast<uint32_t*>(xh)[(size_t) (k0 + k) * 1024 + rem] = *reinterpret_cast<const uint32_t*>(&h);
            }
        }
    }
    __threadfence();
    __syncthreads();
    __shared__ int elected;
    if (t == 0) {
        const unsigned done = atomicAdd(ctr, 1u);
        elected = done == (unsigned) ((NOUT + (n1 > 0 ? 1 : 0)) * (int) gridDim.y) - 1;
        if (elected) *ctr = 0;
    }
    __syncthreads();
    if (!elected) return;
    pdl_launch_dependents();
    if (n_tok == 1) {
        if (p.plan != nullptr) { if (warp == 0) route_plan1_body<REG, KT, NORM>(logits, ids, weights, p, lane); }
        else if (warp == 0) route_row<REG, KT, NORM, true>(logits, ids, weights, lane);
    } else {
        for (int row = warp; row < n_tok; row += BS / 32)
            route_row<REG, KT, NORM, true>(logits + (size_t) row * NOUT, ids + (size_t) row * KT,
                                           weights + (size_t) row * KT, lane);
        __syncthreads();
        if (p.plan != nullptr)
            resident_plan_block(t, ids, n_tok * KT, KT, p.res, p.n_expert, p.cache_base, p.slot_off, p.blob,
                                p.plan, p.capx, nullptr, 0, p.plan_err, p.tally, BS);
    }
}

// fire-and-forget global tally add (same value and relaxed semantics as atomicAdd with its result unused)
__device__ __forceinline__ void red_add_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("red.relaxed.gpu.global.add.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}
// --exp router_v3 (n_expert == 256, k == 8, n_tok == 1): the single-row router with the GEMV's four weight pairs
// loaded together, the block reduction tree specialized to one item, the softmax expf / sum / scale / threshold
// spread over the block's eight warps, and - after the top-k ranking - a warp-specialized tail: warp 0 tallies and
// checks the plan, warp 1 writes the picks' weights, warp 2 writes the pick ids and the plan's static fields and
// pointers.  Every logit, pick, weight, plan byte and tally is router_gemv_route's n_tok == 1 branch's.
template <int REG, int KT, bool NORM>
__launch_bounds__(256, 1)
__global__ void router_gemv_route1(const float* x, int64_t ldx, const uint16_t* __restrict__ w,
                                   float* __restrict__ logits, int64_t ldy, const uint16_t* __restrict__ w1,
                                   float* __restrict__ y1, int32_t* __restrict__ ids, float* __restrict__ weights,
                                   uint16_t* __restrict__ xh, int n_tok, int n1, ResidentPlanArgs p, unsigned* ctr) {
    static_assert(REG == 8, "router_v3 single row is built for 256 experts");
    constexpr int BS = 256, NPAIRS = 1024, NOUT = REG * 32;
    pdl_wait();
    if (p.plan != nullptr && blockIdx.x == 0 && threadIdx.x < 8) {
        const long long capx0 = p.capx;
        const long long ptr_off0 = ((4 + (capx0 + 1) + 2 * capx0) + 1) & ~1ll;
        long long woff = 0;
        switch (threadIdx.x) {
            case 0: woff = 0; break;
            case 1: woff = 4; break;
            case 2: woff = 4 + capx0 + 1; break;
            case 3: woff = 4 + 2 * capx0 + 1; break;
            case 4: woff = ptr_off0; break;
            case 5: woff = ptr_off0 + 4 * capx0; break;
            case 6: woff = 4 + capx0; break;
            default: woff = ptr_off0 + 2 * capx0; break;
        }
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p.plan + woff));
    } else if (p.plan != nullptr && p.res != nullptr && p.n_expert == NOUT && blockIdx.x == 0 && threadIdx.x < 16) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(p.res + (threadIdx.x - 8) * 32));
    }
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int r = (int) blockIdx.x;
    const bool extra = r == NOUT;
    const uint32_t* __restrict__ wr = reinterpret_cast<const uint32_t*>(extra ? w1 : w + (size_t) r * (NPAIRS * 2));
    const uint32_t wv0 = wr[t], wv1 = wr[t + BS], wv2 = wr[t + 2 * BS], wv3 = wr[t + 3 * BS];
    const float2* xp = reinterpret_cast<const float2*>(x);
    const float2 xv0 = __ldg(&xp[t]), xv1 = __ldg(&xp[t + BS]), xv2 = __ldg(&xp[t + 2 * BS]), xv3 = __ldg(&xp[t + 3 * BS]);
    float acc = 0.0f;
    acc = __fmaf_rn(f32_from_bf16((uint16_t) wv0), xv0.x, acc);
    acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv0 >> 16)), xv0.y, acc);
    acc = __fmaf_rn(f32_from_bf16((uint16_t) wv1), xv1.x, acc);
    acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv1 >> 16)), xv1.y, acc);
    acc = __fmaf_rn(f32_from_bf16((uint16_t) wv2), xv2.x, acc);
    acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv2 >> 16)), xv2.y, acc);
    acc = __fmaf_rn(f32_from_bf16((uint16_t) wv3), xv3.x, acc);
    acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv3 >> 16)), xv3.y, acc);
    float v = acc;
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    __shared__ float s_wsum[8];
    __shared__ int32_t s_res[NOUT];
    __align__(16) __shared__ float s_val[NOUT];
    __shared__ uint32_t s_wmax[8];
    __align__(16) __shared__ uint32_t s_emax[8];
    __shared__ uint32_t s_ch[NOUT];
    __shared__ int32_t s_ce[NOUT];
    __align__(16) __shared__ uint32_t s_th[KT];
    __align__(16) __shared__ int32_t s_te[KT];
    __shared__ int s_n;
    __shared__ int s_elected;
    if (lane == 0) s_wsum[warp] = v;
    if (xh != nullptr && !extra && t < 4) {
        const int rem = r + 256 * t;
        const int A = 16 * (rem >> 3) + (rem & 7);
        const __half2 h = __floats2half2_rn(__ldg(&x[A]), __ldg(&x[A + 8]));
        reinterpret_cast<uint32_t*>(xh)[rem] = *reinterpret_cast<const uint32_t*>(&h);
    }
    __syncthreads();
    if (t == 0) {
        const float* q = s_wsum;
        const float total = ((q[0] + q[4]) + (q[2] + q[6])) + ((q[1] + q[5]) + (q[3] + q[7]));
        if (extra) y1[0] = total;
        else logits[r] = total;
    }
    if (t == 0) {
        unsigned done;
        asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(done) : "l"(ctr) : "memory");
        const bool elected = done == (unsigned) ((NOUT + (n1 > 0 ? 1 : 0)) * (int) gridDim.y) - 1;
        s_elected = elected ? 1 : 0;
        if (elected) *ctr = 0;
    }
    __syncthreads();
    if (!s_elected) return;
    pdl_launch_dependents();
    const bool with_plan = p.plan != nullptr;
    const bool preload = with_plan && p.res != nullptr && p.n_expert == NOUT;
    if (preload && warp == 0) {
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int c4 = lane + 32 * q;
            const unsigned sa = (unsigned) __cvta_generic_to_shared(s_res + 4 * c4);
            asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "r"(sa), "l"(p.res + 4 * c4) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    const float lg = __ldcg(&logits[t]);
    const uint32_t lk = __isnanf(lg) ? 0x007fffffu : ordered_bits(lg);
    const uint32_t lwm = __reduce_max_sync(0xffffffffu, lk);
    if (lane == 0) s_wmax[warp] = lwm;
    __syncthreads();
    const uint4 mm0 = *reinterpret_cast<const uint4*>(&s_wmax[0]);
    const uint4 mm1 = *reinterpret_cast<const uint4*>(&s_wmax[4]);
    const uint32_t mb = max(max(max(mm0.x, mm0.y), max(mm0.z, mm0.w)), max(max(mm1.x, mm1.y), max(mm1.z, mm1.w)));
    const float maximum = ordered_float(mb);
    const float my_exp = expf(lg - maximum);
    s_val[t] = my_exp;
    const uint32_t eh = __isnanf(my_exp) ? 0u : ordered_bits(my_exp);
    const uint32_t wm = __reduce_max_sync(0xffffffffu, eh);
    if (lane == 0) s_emax[warp] = wm;
    if (t == 0) s_n = 0;
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < REG; ++i) sum += s_val[lane + i * 32];
    const float reciprocal = 1.0f / warp_sum(sum);
    float val = my_exp * reciprocal;
    if (__isnanf(val)) val = -FLT_MAX;
    const uint32_t head = ordered_bits(val);
    const uint4 m0 = *reinterpret_cast<const uint4*>(&s_emax[0]);
    const uint4 m1 = *reinterpret_cast<const uint4*>(&s_emax[4]);
    const uint32_t te = min(min(min(m0.x, m0.y), min(m0.z, m0.w)), min(min(m1.x, m1.y), min(m1.z, m1.w)));
    const uint32_t theta = te == 0u ? 0u : ordered_bits(ordered_float(te) * reciprocal);
    const bool cand = head >= theta;
    const unsigned cm = __ballot_sync(0xffffffffu, cand);
    int base = 0;
    if (lane == 0 && cm) base = atomicAdd(&s_n, __popc(cm));
    base = __shfl_sync(0xffffffffu, base, 0);
    if (cand) {
        const int at = base + __popc(cm & ((1u << lane) - 1u));
        s_ch[at] = head;
        s_ce[at] = t;
    }
    __syncthreads();
    const int total = s_n;
    if (total <= 32) {
        if (warp >= 3) return;
        if (warp == 0) {
            const bool has = lane < total;
            const uint32_t my_h = has ? s_ch[lane] : 0u;
            const int my_e = has ? s_ce[lane] : 0x7fffffff;
            const unsigned long long myk = has ? (((unsigned long long) my_h << 32) | (uint32_t) ~(uint32_t) my_e) : 0ull;
            int rank = 0;
            if (total <= 16) {
#pragma unroll
                for (int d = 0; d < 16; ++d) {
                    const unsigned long long ok = __shfl_sync(0xffffffffu, myk, d);
                    rank += ok > myk;
                }
            } else {
#pragma unroll
                for (int d = 0; d < 32; ++d) {
                    const unsigned long long ok = __shfl_sync(0xffffffffu, myk, d);
                    rank += ok > myk;
                }
            }
            if (has && rank < KT) { s_th[rank] = my_h; s_te[rank] = my_e; }
            __syncwarp();
        }
        asm volatile("barrier.sync 1, 96;" ::: "memory");
    } else {
        if (t < total) {
            const uint32_t h = s_ch[t];
            const int e = s_ce[t];
            int rank = 0;
            for (int d = 0; d < total; ++d) {
                const uint32_t oh = s_ch[d];
                const int oe = s_ce[d];
                rank += (oh > h) || (oh == h && oe < e);
            }
            if (rank < KT) { s_th[rank] = h; s_te[rank] = e; }
        }
        __syncthreads();
        if (warp >= 3) return;
    }
    if (warp == 1) {
        const float selected = lane < KT ? ordered_float(s_th[lane]) : 0.0f;
        float selected_sum = 0.0f;
        if constexpr (KT == 8) {
            const uint4 th0 = *reinterpret_cast<const uint4*>(&s_th[0]);
            const uint4 th1 = *reinterpret_cast<const uint4*>(&s_th[4]);
            const int4 te0 = *reinterpret_cast<const int4*>(&s_te[0]);
            const int4 te1 = *reinterpret_cast<const int4*>(&s_te[4]);
            const uint32_t th[8] = {th0.x, th0.y, th0.z, th0.w, th1.x, th1.y, th1.z, th1.w};
            const int te8[8] = {te0.x, te0.y, te0.z, te0.w, te1.x, te1.y, te1.z, te1.w};
#pragma unroll
            for (int rr = 0; rr < 8; ++rr)
                if ((te8[rr] & 31) == lane) selected_sum += ordered_float(th[rr]);
        } else {
#pragma unroll
            for (int rr = 0; rr < KT; ++rr)
                if ((s_te[rr] & 31) == lane) selected_sum += ordered_float(s_th[rr]);
        }
        selected_sum = max(warp_sum(selected_sum), 6.103515625e-5f);
        const float inverse_selected_sum = 1.0f / selected_sum;
        if (lane < KT) weights[lane] = NORM ? selected * inverse_selected_sum : selected;
        return;
    }
    if (warp == 2) {
        if (with_plan) {
            const int expert = lane < KT ? s_te[lane] : 0;
            const int32_t slot = lane < KT && expert >= 0 && expert < p.n_expert
                                     ? p.res[expert] : -1;
            const bool bad = __ballot_sync(0xffffffffu, lane < KT && slot < 0) != 0u;
            if (!bad) {
                const long long capx = p.capx;
                int32_t* counts = p.plan;
                int32_t* start = p.plan + 4;
                int32_t* dst = start + capx + 1;
                int32_t* tok = dst + capx;
                const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
                unsigned long long* ptr = (unsigned long long*) (p.plan + ptr_off);
                int32_t* start2 = p.plan + ptr_off + 4 * capx;
                if (lane < KT) {
                    ids[lane] = expert;
                    ptr[lane] = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
                    start[lane] = lane; dst[lane] = lane; tok[lane] = 0;
                }
                if (lane == 0) {
                    start[KT] = KT;
                    start2[0] = KT;
                    counts[0] = KT;
                    counts[1] = KT;
                    counts[2] = 0;
                }
            }
        }
        return;
    }
    const int mine = lane < KT ? s_te[lane] : 0;
    if (preload) {
        asm volatile("cp.async.wait_all;" ::: "memory");
        __syncwarp();
    }
    if (with_plan) {
        const int expert = mine;
        const int32_t slot = lane < KT && expert >= 0 && expert < p.n_expert
                                 ? (preload ? s_res[expert] : p.res[expert]) : -1;
        if (p.tally != nullptr && slot >= 0) red_add_u32(&p.tally[expert], 1u);
        const bool bad = __ballot_sync(0xffffffffu, lane < KT && slot < 0) != 0u;
        if (bad) {
            if (lane == 0) {
                p.plan[0] = 0; p.plan[1] = 0; p.plan[2] = 0;
                if (p.plan_err != nullptr) { *p.plan_err = 1; __threadfence_system(); }
            }
        }
    }
}
using GemvRouteFn = void (*)(const float*, int64_t, const uint16_t*, float*, int64_t, const uint16_t*, float*,
                             int32_t*, float*, uint16_t*, int, int, ResidentPlanArgs, unsigned*);
GemvRouteFn gemv_route_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? router_gemv_route<16, 10, true> : router_gemv_route<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? router_gemv_route<8, 8, true> : router_gemv_route<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? router_gemv_route<16, 8, true> : router_gemv_route<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? router_gemv_route<8, 10, true> : router_gemv_route<8, 10, false>;
    return nullptr;
}
GemvRouteFn gemv_route1_fn(int n_expert, int k, bool norm) {
    if (n_expert == 256 && k == 8) return norm ? router_gemv_route1<8, 8, true> : router_gemv_route1<8, 8, false>;
    return nullptr;
}

bool valid(const void* p, size_t bytes) {
    const auto address = reinterpret_cast<uintptr_t>(p);
    return p && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, size_t an, const void* b, size_t bn) {
    const auto ap = reinterpret_cast<uintptr_t>(a), bp = reinterpret_cast<uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
// the kernel for (experts, picks, normalised); null when it is not built
using RouteFn = void (*)(const float*, int32_t*, float*);
RouteFn route_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route<16, 10, true> : route<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route<8, 8, true> : route<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route<16, 8, true> : route<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route<8, 10, true> : route<8, 10, false>;
    return nullptr;
}
using RoutePlanFn = void (*)(const float*, int32_t*, float*, int, ResidentPlanArgs);
RoutePlanFn route_plan_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan<16, 10, true> : route_plan<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan<8, 8, true> : route_plan<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan<16, 8, true> : route_plan<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan<8, 10, true> : route_plan<8, 10, false>;
    return nullptr;
}
RoutePlanFn route_plan_few_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan_few<16, 10, true> : route_plan_few<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan_few<8, 8, true> : route_plan_few<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan_few<16, 8, true> : route_plan_few<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan_few<8, 10, true> : route_plan_few<8, 10, false>;
    return nullptr;
}
RoutePlanFn route_plan_med_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan_med<16, 10, true> : route_plan_med<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan_med<8, 8, true> : route_plan_med<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan_med<16, 8, true> : route_plan_med<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan_med<8, 10, true> : route_plan_med<8, 10, false>;
    return nullptr;
}
using RoutePlan1Fn = void (*)(const float*, int32_t*, float*, ResidentPlanArgs);
RoutePlan1Fn route_plan1_fn(int n_expert, int k, bool norm) {
    if (n_expert == 512 && k == 10) return norm ? route_plan1<16, 10, true> : route_plan1<16, 10, false>;
    if (n_expert == 256 && k == 8) return norm ? route_plan1<8, 8, true> : route_plan1<8, 8, false>;
    if (n_expert == 512 && k == 8) return norm ? route_plan1<16, 8, true> : route_plan1<16, 8, false>;
    if (n_expert == 256 && k == 10) return norm ? route_plan1<8, 10, true> : route_plan1<8, 10, false>;
    return nullptr;
}
}
bool native_router_supported(int64_t n_expert, int64_t k) { return route_fn((int) n_expert, (int) k, true) != nullptr; }
void native_router(const float* logits, int32_t* ids, float* weights, int n_expert, int k, void* stream) {
    const size_t lb = (size_t) n_expert * 4, kb = (size_t) k * 4;
    const RouteFn fn = route_fn(n_expert, k, true);
    if (fn == nullptr) basalt::throw_invalid("native router: not built for these experts and picks");
    if (!stream || !valid(logits, lb) || !valid(ids, kb) || !valid(weights, kb)
        || overlap(logits, lb, ids, kb) || overlap(logits, lb, weights, kb)
        || overlap(ids, kb, weights, kb))
        basalt::throw_invalid("native router requires a stream, aligned spans, and disjoint outputs");
    fn<<<1, dim3(32, 8), 0, static_cast<cudaStream_t>(stream)>>>(logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) basalt::throw_runtime("%s", cudaGetErrorString(error));
}
void native_router_multi(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, void* stream, bool norm) {
    const RouteFn fn = route_fn(n_expert, k, norm);
    if (fn == nullptr) basalt::throw_invalid("native router (multi): not built for these experts and picks");
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * n_expert * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4))
        basalt::throw_invalid("native router (multi) requires a stream and aligned [n,experts]/[n,k] buffers");
    launch_pdl(fn, dim3((unsigned) n_tok), dim3(32, 8), 0, static_cast<cudaStream_t>(stream), logits, ids, weights);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) basalt::throw_runtime("%s", cudaGetErrorString(error));
}
void native_router_plan(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, bool norm,
                        const ResidentPlanArgs& plan, void* stream) {
    const RoutePlanFn fn = route_plan_fn(n_expert, k, norm);
    if (fn == nullptr) basalt::throw_invalid("native router (plan): not built for these experts and picks");
    if (!stream || n_tok < 1 || n_tok * k > kResidentPlanMax || !valid(logits, (size_t) n_tok * n_expert * 4) ||
        !valid(ids, (size_t) n_tok * k * 4) || !valid(weights, (size_t) n_tok * k * 4) || plan.plan == nullptr ||
        plan.res == nullptr)
        basalt::throw_invalid("native router (plan) requires a stream, aligned buffers, a plan and at most 1024 entries");
    if (n_tok == 1) {   // one warp, no block barrier: the same plan
        launch_pdl(route_plan1_fn(n_expert, k, norm), dim3(1), dim3(32), 0, static_cast<cudaStream_t>(stream), logits, ids,
                   weights, plan);
    } else if (n_tok * k <= 32) {   // every entry in one warp: one block barrier, the same plan
        launch_pdl(route_plan_few_fn(n_expert, k, norm), dim3(1), dim3(32, (unsigned) n_tok), 0,
                   static_cast<cudaStream_t>(stream), logits, ids, weights, n_tok, plan);
    } else if (n_tok >= 2 && n_tok <= kGroupMaxEntries && n_tok * k <= 64) {   // every active expert has one group: 2-warp plan
        launch_pdl(route_plan_med_fn(n_expert, k, norm), dim3(1), dim3(32, (unsigned) n_tok), 0,
                   static_cast<cudaStream_t>(stream), logits, ids, weights, n_tok, plan);
    } else {
        launch_pdl(fn, dim3(1), dim3(32, kResidentPlanMax / 32), 0, static_cast<cudaStream_t>(stream), logits, ids, weights,
                   n_tok, plan);
    }
    static_assert(kRoutePlanMax == kResidentPlanMax, "the router's plan is resident_plan's block");
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) basalt::throw_runtime("%s", cudaGetErrorString(error));
}
void native_router_pair_plan_2048(const float* x, int64_t ldx, const uint16_t* w_router, float* logits,
                                  const uint16_t* w_sh, float* sh_g, int32_t* ids, float* weights,
                                  int n_tok, bool norm, const ResidentPlanArgs& plan,
                                  uint32_t* done_ctr, void* stream) {
    if (!stream || n_tok < 1 || n_tok > 8 || (ldx & 1) != 0 || !x || !w_router || !w_sh || !logits || !sh_g ||
        !ids || !weights || !plan.plan || !plan.res || !done_ctr || plan.n_expert != 256 ||
        (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w_router) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w_sh) & 3u) != 0)
        basalt::throw_invalid("native_router_pair_plan_2048: invalid geometry, pointer, or alignment");
    auto fn = (n_tok == 1)
                  ? (norm ? router_pair_plan_2048_kernel<4, 1, true, 4> : router_pair_plan_2048_kernel<4, 1, false, 4>)
              : (n_tok <= 4)
                  ? (norm ? router_pair_plan_2048_kernel<4, 4, true, 4> : router_pair_plan_2048_kernel<4, 4, false, 4>)
                  : (norm ? router_pair_plan_2048_kernel<4, 8, true, 2> : router_pair_plan_2048_kernel<4, 8, false, 2>);
    launch_pdl(fn, dim3(65), dim3(256), 0, static_cast<cudaStream_t>(stream), x, ldx, w_router, logits, w_sh, sh_g,
               ids, weights, n_tok, plan, done_ctr);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) basalt::throw_runtime("%s", cudaGetErrorString(error));
}
void route_prior_top10(const float* logits, const ResidentTabs& held, float lambda, int32_t* ids, float* weights, int n_tok,
                       unsigned long long* counts, void* stream) {
    if (!stream || n_tok < 1 || !valid(logits, (size_t) n_tok * 512 * 4) || !valid(ids, (size_t) n_tok * 10 * 4) ||
        !valid(weights, (size_t) n_tok * 10 * 4))
        basalt::throw_invalid("route prior requires a stream and aligned [n,512]/[n,10] buffers");
    launch_pdl(route_prior, dim3((unsigned) n_tok), dim3(32), 0, static_cast<cudaStream_t>(stream), logits, held,
               std::exp(lambda), ids, weights, counts);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) basalt::throw_runtime("%s", cudaGetErrorString(error));
}

bool native_router_gemv_supported(int64_t n_in, int64_t n_expert, int64_t k) {
    return n_in == 2048 && gemv_route_fn((int) n_expert, (int) k, true) != nullptr;
}

void native_router_gemv(const float* x, int64_t ldx, const uint16_t* w, float* logits, int64_t ldy,
                        const uint16_t* w1, float* y1, int32_t* ids, float* weights, uint16_t* xh,
                        int n_tok, int64_t n_in, int n_expert, int k, bool norm, const ResidentPlanArgs* plan,
                        unsigned* ctr, void* stream, bool v3) {
    const GemvRouteFn fn = gemv_route_fn(n_expert, k, norm);
    if (fn == nullptr || n_in != 2048)
        throw std::invalid_argument("native router gemv: not built for these experts, picks and width");
    const int n1 = w1 != nullptr ? 1 : 0;
    if (!stream || n_tok < 1 || (ldx & 1) != 0 || ldx < n_in || ldy < n_expert || ctr == nullptr ||
        (w1 != nullptr && (y1 == nullptr || !valid(w1, (size_t) n_in * 2))) ||
        !valid(x, (size_t) n_tok * ldx * 4) || !valid(w, (size_t) n_expert * n_in * 2) ||
        !valid(logits, (size_t) n_tok * ldy * 4) || !valid(ids, (size_t) n_tok * k * 4) ||
        !valid(weights, (size_t) n_tok * k * 4) || (xh != nullptr && !valid(xh, (size_t) n_tok * n_in * 2)) ||
        overlap(x, (size_t) n_tok * ldx * 4, logits, (size_t) n_tok * ldy * 4) ||
        overlap(x, (size_t) n_tok * ldx * 4, ids, (size_t) n_tok * k * 4) ||
        overlap(logits, (size_t) n_tok * ldy * 4, ids, (size_t) n_tok * k * 4) ||
        overlap(logits, (size_t) n_tok * ldy * 4, weights, (size_t) n_tok * k * 4))
        throw std::invalid_argument("native router gemv requires a stream, aligned disjoint buffers and a counter");
    if (plan != nullptr) {
        if (plan->plan == nullptr || plan->res == nullptr || n_tok * k > kRouterGemvPlanMax)
            throw std::invalid_argument("native router gemv (plan): a plan, a residency table, at most 512 entries");
    }
    ResidentPlanArgs p;
    if (plan != nullptr) p = *plan;
    const unsigned tiles = (unsigned) ((n_tok + 7) / 8);
    const GemvRouteFn fn1 = (v3 && n_tok == 1) ? gemv_route1_fn(n_expert, k, norm) : nullptr;
    if (fn1 != nullptr)
        launch_pdl(fn1, dim3((unsigned) (n_expert + n1), 1), dim3(256), 0, static_cast<cudaStream_t>(stream),
                   x, ldx, w, logits, ldy, w1, y1, ids, weights, xh, n_tok, n1, p, ctr);
    else
        launch_pdl(fn, dim3((unsigned) (n_expert + n1), tiles), dim3(256), 0, static_cast<cudaStream_t>(stream),
                   x, ldx, w, logits, ldy, w1, y1, ids, weights, xh, n_tok, n1, p, ctr);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
}
