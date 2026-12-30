// src/models/qwen4exp/kernels/pruned_head.cu - see include/basalt/models/qwen4exp/kernels/pruned_head.hpp.
//
// Ported from seppia 0.7.0, src/kernels/head/pruned_unembed.cu, adapted for basalt's int8 head:
//   Seppia, Copyright (c) 2026 ScrapeGraphAI Inc. Licensed under the Business Source License 1.1
//   (third_party/seppia/LICENSE). Modifications: the index is built from the pack's int8 head rows and
//   FP32 row scales (before i8p_pack); the query screens against basalt's W8A8 int8 activation codes and
//   scale (the 8-bit offset-binary bit planes of the activation); surviving rows are recomputed exactly
//   from the i8p bit-plane rows with i8p_head's exact epilogue; the top-k threshold comes from the exact
//   seed pool; the survivor lists and the dense fallback live in device scratch so the chain is graph-safe.
//
// Filtering math (per column m, all in float):
//   h_hat = sx * xq (the exact W8A8 activation the dense head reads), hhn = 1.0002 * ||h_hat||
//   d_j = <s_j, h_hat> = sx * <s_j, xq> (int32 dot of the ±1 plane with xq, computed with b1 MMA or dp4a)
//   e_k = a0 d0 + ... + a_{k-1} d_{k-1}   (the seppia plane estimate of (w - mu) . h_hat)
//   bound_k = e_k + c * r_k * hhn         (heuristic scaled Cauchy-Schwarz bound; c = --exp pruned_head)
//   survive = bound_k >= thr,  thr = floor_k - 2e-3 ||h_hat|| - 1e-4 |mu . h_hat| - mu . h_hat
//   where floor_k is the k-th largest exact logit among the exact seed pool (k = the request's keep).
//
// Memory layout: the persistent index holds only the sign plane (plane0, read for every row by the screening
// pass) and the per-row metadata; the sparse refine passes rebuild the plane1 / plane2 / plane3 masks (and the
// residual norms a3 / r4 of the last plane) on the fly from the packed i8p rows, mu, the OLS coefficients and
// the stored quantization step, so no other plane bit maps are kept. The per-window estimates live in
// the caller's logits buffer `y` while a query runs; a final sweep puts the placeholder back under every row
// the exact passes did not write, so the sampler's top-k still sees the exact head's values.
#include "basalt/models/qwen4exp/kernels/pruned_head.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/kernels/i8p.cuh"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/log.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kH = 2048;
constexpr int kHtiles = kH / 256;     // 8 k-tiles of 256 values
constexpr int kMaxM = 8;
constexpr int kPass1Ctas = 128;
constexpr int kRefineCtas = 1024;      // sparse filter/refine/finalize grids: enough warps to hide the i8p row loads
constexpr int kSlotsPerCta = 4;
constexpr int kNumCand = kPass1Ctas * kSlotsPerCta;   // 512
constexpr int kSeedPool = 128;
constexpr int kSeedWarps = 16;        // 512 threads
constexpr int kSeedPerWarp = kSeedPool / kSeedWarps;  // 8
// The surviving-row lists (1/3/4-plane) share one capacity: a row enters a list at most once, so a capacity
// equal to the vocabulary cannot overflow on a normal window; the dense fallback is entered on keep == 0, on an
// invalid activation or when c >= 1 (the Cauchy-safe setting scores every row exactly).
constexpr uint32_t kMaxSurvivors = 248320;
constexpr float kPlaceholder = -1e30f;

struct PrunedIndexView {
    uint4* plane0;       // uint4 tiles: tile16 * kHtiles * 32 uint4, the sign plane alone
    float2* meta01;      // (a0, a1) a row
    float* meta2;        // a2 a row
    uint32_t* r1w;       // f16x2 (r1, w_norm), round up
    uint32_t* r2w;       // f16x2 (r2, w_norm), round up
    uint32_t* r3w;       // f16x2 (r3, w_norm), round up
    uint32_t* asum01;    // plane 0 sign-bit popcount (lo16)
    float* inv_step;     // 1 / step used by the ±1 plane quantizer (for the sparse plane rebuilds)
    float* mu;           // kH
    double* mu_acc;      // kH
};

struct alignas(256) PrunedHdr {
    uint2 bpl[kMaxM][kHtiles][32];       // 8-bit offset-binary activation planes, B-fragment layout
    float hn[kMaxM];
    float hhn[kMaxM];
    float mu_dot[kMaxM];
    float sx[kMaxM];
    float thr[kMaxM];
    float cta_est[kMaxM][kNumCand];
    int32_t cta_row[kMaxM][kNumCand];
    uint32_t cnt2, cnt3, cnt4, done_refine, dense;
    int32_t keep;
    int32_t seed_n[kMaxM];
    int32_t seed_sel[kMaxM][kSeedPool];
    uint32_t cnt1;
};

struct PrunedWsView {
    PrunedHdr* hdr;
    int32_t* surv1_rows;
    int32_t* surv3_rows;
    int32_t* surv4_rows;
    uint8_t* surv1_masks;
    uint8_t* surv3_masks;
    uint8_t* surv4_masks;
    uint32_t* exact_bits;   // [kMaxM][ceil(rows/32)] bit set: y[m][r] holds the exact logit
};

constexpr size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

size_t index_total(int rows, int n_in) {
    if (!pruned_head_supported(n_in, rows)) return 0;
    size_t off = 0;
    off = align256(off) + (size_t) (rows / 16) * kHtiles * 32 * sizeof(uint4);
    off = align256(off) + (size_t) rows * sizeof(float2);
    off = align256(off) + (size_t) rows * sizeof(float);
    off = align256(off) + (size_t) rows * sizeof(uint32_t);
    off = align256(off) + (size_t) rows * sizeof(uint32_t);
    off = align256(off) + (size_t) rows * sizeof(uint32_t);
    off = align256(off) + (size_t) rows * sizeof(uint32_t);
    off = align256(off) + (size_t) rows * sizeof(float);
    off = align256(off) + (size_t) kH * sizeof(float);
    off = align256(off) + (size_t) kH * sizeof(double);
    return align256(off);
}

PrunedIndexView bind_index(void* base, int rows, int n_in) {
    PrunedIndexView v{};
    uint8_t* p = static_cast<uint8_t*>(base);
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        off = align256(off);
        void* r = p + off;
        off += bytes;
        return r;
    };
    v.plane0 = static_cast<uint4*>(take((size_t) (rows / 16) * kHtiles * 32 * sizeof(uint4)));
    v.meta01 = static_cast<float2*>(take((size_t) rows * sizeof(float2)));
    v.meta2 = static_cast<float*>(take((size_t) rows * sizeof(float)));
    v.r1w = static_cast<uint32_t*>(take((size_t) rows * sizeof(uint32_t)));
    v.r2w = static_cast<uint32_t*>(take((size_t) rows * sizeof(uint32_t)));
    v.r3w = static_cast<uint32_t*>(take((size_t) rows * sizeof(uint32_t)));
    v.asum01 = static_cast<uint32_t*>(take((size_t) rows * sizeof(uint32_t)));
    v.inv_step = static_cast<float*>(take((size_t) rows * sizeof(float)));
    v.mu = static_cast<float*>(take((size_t) kH * sizeof(float)));
    v.mu_acc = static_cast<double*>(take((size_t) kH * sizeof(double)));
    (void) n_in;
    return v;
}

PrunedWsView bind_ws(void* base, int rows) {
    PrunedWsView v{};
    uint8_t* p = static_cast<uint8_t*>(base);
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        off = align256(off);
        void* r = p + off;
        off += bytes;
        return r;
    };
    const size_t words = (size_t) ((rows + 31) / 32);
    v.hdr = static_cast<PrunedHdr*>(take(sizeof(PrunedHdr)));
    v.surv1_rows = static_cast<int32_t*>(take((size_t) kMaxSurvivors * sizeof(int32_t)));
    v.surv3_rows = static_cast<int32_t*>(take((size_t) kMaxSurvivors * sizeof(int32_t)));
    v.surv4_rows = static_cast<int32_t*>(take((size_t) kMaxSurvivors * sizeof(int32_t)));
    v.surv1_masks = static_cast<uint8_t*>(take((size_t) kMaxSurvivors));
    v.surv3_masks = static_cast<uint8_t*>(take((size_t) kMaxSurvivors));
    v.surv4_masks = static_cast<uint8_t*>(take((size_t) kMaxSurvivors));
    v.exact_bits = static_cast<uint32_t*>(take((size_t) kMaxM * words * sizeof(uint32_t)));
    return v;
}

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ int warp_sum_i(int v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ int tsum4(int v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ void warp_reduce_best(float& be, int32_t& br) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, be, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, br, off);
        if (ov > be || (ov == be && oi >= 0 && (br < 0 || oi < br))) {
            be = ov;
            br = oi;
        }
    }
}

__device__ __forceinline__ void emit_warp_survivors(bool keep, int32_t row, uint8_t mask, int lane, uint32_t* cnt_ptr,
                                                    int32_t* out_rows, uint8_t* out_masks, uint32_t* dense_ptr) {
    const uint32_t active = __ballot_sync(0xffffffffu, keep);
    if (active == 0u) return;
    uint32_t warp_off = 0u;
    if (lane == 0) warp_off = atomicAdd(cnt_ptr, static_cast<uint32_t>(__popc(active)));
    warp_off = __shfl_sync(0xffffffffu, warp_off, 0);
    if (keep) {
        const uint32_t pos = warp_off + static_cast<uint32_t>(__popc(active & ((1u << lane) - 1u)));
        if (pos < kMaxSurvivors) {
            out_rows[pos] = row;
            out_masks[pos] = mask;
        } else {
            atomicOr(dense_ptr, 1u);
        }
    }
}

// prefill/i8_gemm's epilogue: the int32 sum, the token's scale, then the row's
__device__ __forceinline__ float i8_value(int acc, float sa, float sw) {
    return __fmul_rn(__fmul_rn((float) acc, sa), sw);
}

__device__ __forceinline__ int dot_block(const uint32_t (&w)[8], int4 a, int4 e, int s) {
    s = __dp4a((int) w[0], a.x, s);
    s = __dp4a((int) w[1], a.y, s);
    s = __dp4a((int) w[2], a.z, s);
    s = __dp4a((int) w[3], a.w, s);
    s = __dp4a((int) w[4], e.x, s);
    s = __dp4a((int) w[5], e.y, s);
    s = __dp4a((int) w[6], e.z, s);
    return __dp4a((int) w[7], e.w, s);
}

__device__ __forceinline__ void load_block(const uint8_t* w, int row, int b, i8p::Block& blk) {
    blk.nib = *reinterpret_cast<const uint4*>(w + i8p::nib_at(row, b));
    blk.top = *reinterpret_cast<const uint2*>(w + i8p::top_at(row, b));
    blk.low = *reinterpret_cast<const uint2*>(w + i8p::low_at(row, b));
}

// The int8 value `lane` (0..31) of block b of a row, decoded from its packed i8p block. Each lane loads only
// its quarter's nib word and the top/low words it needs, and forms only its selected v0/v1 word (bits 2..7 from
// nib/top, bits 0..1 from low), skipping the other word's work.
__device__ __forceinline__ int8_t block_lane_code(const uint8_t* __restrict__ w, int row, int b, int lane) {
    const int p = lane >> 3;
    const uint32_t nib = *reinterpret_cast<const uint32_t*>(w + i8p::nib_at(row, b) + 4 * p);
    const uint32_t top = *reinterpret_cast<const uint32_t*>(w + i8p::top_at(row, b) + 4 * (p >> 1));
    const uint32_t low = *reinterpret_cast<const uint32_t*>(w + i8p::low_at(row, b) + 4 * (p >> 1));
    const uint32_t vsel = static_cast<uint32_t>((lane >> 2) & 1);
    const uint32_t s = 4u * static_cast<uint32_t>(p & 1) + 2u * vsel;
    const uint32_t nsel = vsel ? (nib >> 4) : nib;
    const uint32_t h = (nsel & 0x0f0f0f0fu) | (((top >> s) & 0x03030303u) << 4);
    const uint32_t qw = (((h << 2) | ((low >> s) & 0x03030303u)) ^ 0x80808080u);
    return static_cast<int8_t>(static_cast<uint8_t>(qw >> (8 * (lane & 3))));
}

__device__ __forceinline__ void mma_b1(int32_t (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 1000
    asm volatile("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void) d;
    (void) a;
    (void) b0;
    (void) b1;
#endif
}

__device__ __forceinline__ uint32_t pack_f16x2_ru(float a, float b) {
    const uint16_t ha = (a > 65504.0f) ? 0x7C00u : __half_as_ushort(__float2half_ru(a));
    const uint16_t hb = (b > 65504.0f) ? 0x7C00u : __half_as_ushort(__float2half_ru(b));
    return static_cast<uint32_t>(ha) | (static_cast<uint32_t>(hb) << 16);
}

__device__ __forceinline__ float f16_lo(uint32_t v) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(v & 0xffffu)));
}

__device__ __forceinline__ void solve_ols2(int cols, double g01, double rhs0, double rhs1, float& a0, float& a1) {
    const double nd = static_cast<double>(cols);
    const double det = nd * nd - g01 * g01;
    if (det > 1e-3 * nd * nd) {
        const double inv = 1.0 / det;
        a0 = static_cast<float>((nd * rhs0 - g01 * rhs1) * inv);
        a1 = static_cast<float>((nd * rhs1 - g01 * rhs0) * inv);
    } else {
        a0 = static_cast<float>(rhs0 / nd);
        a1 = 0.0f;
    }
}

__device__ __forceinline__ void solve_ols3(int cols, double g01, double g02, double g12, double rhs0, double rhs1,
                                           double rhs2, float& a0, float& a1, float& a2) {
    const double nd = static_cast<double>(cols);
    const double c00 = nd * nd - g12 * g12;
    const double c01 = g02 * g12 - g01 * nd;
    const double c02 = g01 * g12 - g02 * nd;
    const double det = nd * c00 + g01 * c01 + g02 * c02;
    if (fabs(det) > 1e-3 * nd * nd * nd) {
        const double inv = 1.0 / det;
        const double c11 = nd * nd - g02 * g02;
        const double c12 = g01 * g02 - g12 * nd;
        const double c22 = nd * nd - g01 * g01;
        a0 = static_cast<float>((c00 * rhs0 + c01 * rhs1 + c02 * rhs2) * inv);
        a1 = static_cast<float>((c01 * rhs0 + c11 * rhs1 + c12 * rhs2) * inv);
        a2 = static_cast<float>((c02 * rhs0 + c12 * rhs1 + c22 * rhs2) * inv);
    } else {
        solve_ols2(cols, g01, rhs0, rhs1, a0, a1);
        a2 = 0.0f;
    }
}

// ================================ BUILD (load time) ================================

__global__ void __launch_bounds__(256) pruned_accum_mean_kernel(const int8_t* __restrict__ codes,
                                                                const float* __restrict__ scales, int rows,
                                                                double* __restrict__ mu_acc) {
    __shared__ double blk_sum[kH];
    const int tid = threadIdx.x;
    for (int j = tid; j < kH; j += 256) blk_sum[j] = 0.0;
    __syncthreads();
    const int64_t r0 = (int64_t) rows * blockIdx.x / gridDim.x;
    const int64_t r1 = (int64_t) rows * (blockIdx.x + 1) / gridDim.x;
    const int c0 = tid * 8;
    for (int64_t r = r0; r < r1; ++r) {
        const float sc = scales[r];
        const uint2 v = *reinterpret_cast<const uint2*>(codes + r * kH + c0);
        const uint32_t words[2] = {v.x, v.y};
#pragma unroll
        for (int w = 0; w < 2; ++w) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int8_t c = static_cast<int8_t>(static_cast<uint8_t>(words[w] >> (8 * k)));
                const float wf = static_cast<float>(c) * sc;
                blk_sum[c0 + w * 4 + k] += static_cast<double>(wf);
            }
        }
    }
    __syncthreads();
    for (int j = tid; j < kH; j += 256) atomicAdd(&mu_acc[j], blk_sum[j]);
}

__global__ void __launch_bounds__(256) pruned_finalize_mean_kernel(const double* __restrict__ mu_acc, int rows,
                                                                   float* __restrict__ mu) {
    for (int j = threadIdx.x; j < kH; j += 256) mu[j] = static_cast<float>(mu_acc[j] / static_cast<double>(rows));
}

__global__ void __launch_bounds__(128) pruned_build_index_kernel(
    const int8_t* __restrict__ codes, const float* __restrict__ scales, const PrunedIndexView ix, int rows) {
    __shared__ float mu_smem[kH];
    __shared__ float row_w[4][kH];
    const int tid = threadIdx.x;
    for (int j = tid; j < kH; j += 128) mu_smem[j] = __ldg(ix.mu + j);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile_idx = static_cast<int>(blockIdx.x);
    const int r_base = tile_idx * 16;
    float* rw = row_w[warp];

    for (int sub = 0; sub < 4; ++sub) {
        const int local_r = sub * 4 + warp;
        const int r = r_base + local_r;
        const int g = local_r & 7;
        const int is_rb = local_r >> 3;
        uint32_t* tile_p0 = reinterpret_cast<uint32_t*>(ix.plane0) + static_cast<size_t>(tile_idx) * (kHtiles * 128);

        if (r >= rows) {
            if (lane == 0) {
                for (int k = 0; k < kH / 32; ++k) {
                    const int kt = k >> 3;
                    const int w_in = k & 7;
                    const int t = w_in & 3;
                    const int is_hi = w_in >> 2;
                    const int comp = is_hi * 2 + is_rb;
                    const int m_lane = g * 4 + t;
                    tile_p0[kt * 128 + m_lane * 4 + comp] = 0u;
                }
            }
        } else {
            const float scale = scales[r];
            const int8_t* row_codes = codes + (size_t) r * kH;
            float sum_sq = 0.0f;
            for (int q = lane; q < kH / 8; q += 32) {
                const uint2 v = *reinterpret_cast<const uint2*>(row_codes + q * 8);
                const uint32_t words[2] = {v.x, v.y};
#pragma unroll
                for (int w = 0; w < 2; ++w) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int8_t c = static_cast<int8_t>(static_cast<uint8_t>(words[w] >> (8 * j)));
                        const float vv = static_cast<float>(c) * scale - mu_smem[q * 8 + w * 4 + j];
                        rw[q * 8 + w * 4 + j] = vv;
                        sum_sq = fmaf(vv, vv, sum_sq);
                    }
                }
            }
            __syncwarp();

            const float w_sq = warp_sum_f(sum_sq);
            const float w_norm = sqrtf(w_sq);
            const float rms = w_norm * (1.0f / sqrtf(static_cast<float>(kH)));
            const float step = 0.586f * rms;
            const float inv_step = (step > 1e-12f) ? (1.0f / step) : 0.0f;

            float g01_f = 0.0f, g02_f = 0.0f, g12_f = 0.0f;
            float rhs0_f = 0.0f, rhs1_f = 0.0f, rhs2_f = 0.0f;
            uint32_t psum0 = 0;
            auto quant_u = [&](float v) {
                int q = static_cast<int>(fabsf(v) * inv_step);
                if (q > 3) q = 3;
                return (v < 0.0f) ? (3 - q) : (4 + q);
            };
            auto emit_p0 = [&](int kw, uint32_t& m0) {
                const float v = rw[kw * 32 + lane];
                const int u = quant_u(v);
                const bool b0 = (u & 4) != 0, b1 = (u & 2) != 0, b2 = (u & 1) != 0;
                const float s0 = b0 ? 1.0f : -1.0f, s1 = b1 ? 1.0f : -1.0f, s2 = b2 ? 1.0f : -1.0f;
                g01_f = fmaf(s0, s1, g01_f);
                g02_f = fmaf(s0, s2, g02_f);
                g12_f = fmaf(s1, s2, g12_f);
                rhs0_f = fmaf(v, s0, rhs0_f);
                rhs1_f = fmaf(v, s1, rhs1_f);
                rhs2_f = fmaf(v, s2, rhs2_f);
                m0 = __ballot_sync(0xffffffffu, b0);
            };
            for (int kt = 0; kt < kHtiles; ++kt) {
                for (int t = 0; t < 4; ++t) {
                    uint32_t m0_lo, m0_hi;
                    emit_p0(kt * 8 + t, m0_lo);
                    emit_p0(kt * 8 + 4 + t, m0_hi);
                    if (lane == 0) {
                        const int m_lane = g * 4 + t;
                        tile_p0[kt * 128 + m_lane * 4 + is_rb] = m0_lo;
                        tile_p0[kt * 128 + m_lane * 4 + 2 + is_rb] = m0_hi;
                        psum0 += __popc(m0_lo) + __popc(m0_hi);
                    }
                }
            }

            const double g01 = static_cast<double>(warp_sum_f(g01_f));
            const double g02 = static_cast<double>(warp_sum_f(g02_f));
            const double g12 = static_cast<double>(warp_sum_f(g12_f));
            const double rhs0 = static_cast<double>(warp_sum_f(rhs0_f));
            const double rhs1 = static_cast<double>(warp_sum_f(rhs1_f));
            const double rhs2 = static_cast<double>(warp_sum_f(rhs2_f));

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
            if (step > 1e-12f) solve_ols3(kH, g01, g02, g12, rhs0, rhs1, rhs2, a0, a1, a2);

            float r1_sq = 0.0f;
            float r2_sq = 0.0f;
            float r3_sq = 0.0f;
            auto emit_r = [&](int kw) {
                const float v = rw[kw * 32 + lane];
                const int u = quant_u(v);
                const float t0 = (u & 4) ? a0 : -a0;
                const float t1 = (u & 2) ? a1 : -a1;
                const float t2 = (u & 1) ? a2 : -a2;
                const float res1 = v - t0;
                const float res2 = v - (t0 + t1);
                const float res = v - ((t0 + t1) + t2);
                r1_sq = fmaf(res1, res1, r1_sq);
                r2_sq = fmaf(res2, res2, r2_sq);
                r3_sq = fmaf(res, res, r3_sq);
            };
            for (int kt = 0; kt < kHtiles; ++kt) {
                for (int t = 0; t < 4; ++t) {
                    emit_r(kt * 8 + t);
                    emit_r(kt * 8 + 4 + t);
                }
            }
            const float r1 = sqrtf(warp_sum_f(r1_sq)) * 1.0002f;
            const float r2 = sqrtf(warp_sum_f(r2_sq)) * 1.0002f;
            const float r3 = sqrtf(warp_sum_f(r3_sq)) * 1.0002f;

            if (lane == 0) {
                ix.meta01[r] = make_float2(a0, a1);
                ix.meta2[r] = a2;
                ix.r1w[r] = pack_f16x2_ru(r1, w_norm);
                ix.r2w[r] = pack_f16x2_ru(r2, w_norm);
                ix.r3w[r] = pack_f16x2_ru(r3, w_norm);
                ix.asum01[r] = psum0;
                ix.inv_step[r] = inv_step;
            }
        }
        __syncthreads();
    }
}

// ================================ QUERY ================================

__device__ __forceinline__ void init_lut(uint2* lut, int tid, int nthreads) {
    for (int v = tid; v < 256; v += nthreads) {
        uint32_t lo = 0, hi = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            lo |= (uint32_t) (((v >> k) & 1) ? 1 : 0xFF) << (8 * k);
            hi |= (uint32_t) (((v >> (4 + k)) & 1) ? 1 : 0xFF) << (8 * k);
        }
        lut[v] = make_uint2(lo, hi);
    }
}

__device__ __forceinline__ int dot_mask_block(uint32_t masks, const int8_t* xq32, const uint2* lut) {
    const int4 a = *reinterpret_cast<const int4*>(xq32);
    const int4 e = *reinterpret_cast<const int4*>(xq32 + 16);
    const uint2 l0 = lut[masks & 0xffu];
    const uint2 l1 = lut[(masks >> 8) & 0xffu];
    const uint2 l2 = lut[(masks >> 16) & 0xffu];
    const uint2 l3 = lut[(masks >> 24) & 0xffu];
    int s = 0;
    s = __dp4a((int) l0.x, a.x, s);
    s = __dp4a((int) l0.y, a.y, s);
    s = __dp4a((int) l1.x, a.z, s);
    s = __dp4a((int) l1.y, a.w, s);
    s = __dp4a((int) l2.x, e.x, s);
    s = __dp4a((int) l2.y, e.y, s);
    s = __dp4a((int) l3.x, e.z, s);
    s = __dp4a((int) l3.y, e.w, s);
    return s;
}

__global__ void __launch_bounds__(256) pruned_prep_kernel(PrunedHdr* __restrict__ hdr,
                                                          const float* __restrict__ mu,
                                                          const int8_t* __restrict__ codes,
                                                          const float* __restrict__ xs, int n_in, int ncols,
                                                          float c, const int* __restrict__ keep) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ double sh_a[8], sh_b[8];
    __shared__ int s_stop;
    const int k = __ldg(keep);
    const bool dense0 = (k <= 0) || (c >= 1.0f);
    if (tid == 0) {
        hdr->cnt1 = 0;
        hdr->cnt2 = 0;
        hdr->cnt3 = 0;
        hdr->cnt4 = 0;
        hdr->done_refine = 0;
        hdr->keep = k < 0 ? 0 : (k > 64 ? 64 : k);
        hdr->dense = dense0 ? 1u : 0u;
        s_stop = dense0 ? 1 : 0;
    }
    __syncthreads();
    if (s_stop != 0) return;
    for (int m = 0; m < ncols; ++m) {
        const int8_t* xr = codes + (size_t) m * n_in;
        const float sx = xs[m];
        double sq2 = 0.0, mdot = 0.0;
        for (int j = tid; j < n_in; j += 256) {
            const int q = (int) xr[j];
            sq2 += (double) q * (double) q;
            mdot += (double) mu[j] * (double) q;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq2 += __shfl_xor_sync(0xffffffffu, sq2, off);
            mdot += __shfl_xor_sync(0xffffffffu, mdot, off);
        }
        if (lane == 0) {
            sh_a[warp] = sq2;
            sh_b[warp] = mdot;
        }
        __syncwarp();
        {
            const int kt = warp;
            for (int w_in = 0; w_in < 8; ++w_in) {
                const int v = (int) xr[kt * 256 + w_in * 32 + lane];
                const unsigned u = (unsigned) (v + 128);
                const int tblk = w_in & 3, is_hi = w_in >> 2;
                unsigned masks[8];
#pragma unroll
                for (int p = 0; p < 8; ++p) masks[p] = __ballot_sync(0xffffffffu, (u >> p) & 1u);
                if (lane == 0) {
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        uint2* dst = &hdr->bpl[m][kt][p * 4 + tblk];
                        if (is_hi) dst->y = masks[p];
                        else dst->x = masks[p];
                    }
                }
                __syncwarp();
            }
        }
        __syncthreads();
        if (tid == 0) {
            double tsq = 0.0, tmd = 0.0;
            for (int w = 0; w < 8; ++w) {
                tsq += sh_a[w];
                tmd += sh_b[w];
            }
            const float hn = static_cast<float>((double) sx * sqrt(tsq));
            hdr->hn[m] = hn;
            hdr->hhn[m] = hn * 1.0002f;
            hdr->mu_dot[m] = static_cast<float>((double) sx * tmd);
            hdr->sx[m] = sx;
            if (!(hn > 0.0f) || !(sx > 0.0f)) {
                hdr->dense = 1u;
                s_stop = 1;
            }
        }
        __syncthreads();
        if (s_stop != 0) return;
    }
}

// Screening pass: the 1-plane (sign) estimate e1 for every row and column; estimates are staged in y ([m][rows])
// and the exact-bit marks are cleared for this query.
template <int NC>
__global__ void __launch_bounds__(256) pruned_pass1_kernel(
    const uint4* __restrict__ plane0, const float2* __restrict__ meta01, const uint32_t* __restrict__ asum01,
    PrunedHdr* __restrict__ hdr, float* __restrict__ y, uint32_t* __restrict__ exact_bits, int rows) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (hdr->dense) return;
    const int words_per_col = (rows + 31) >> 5;
    const int total_words = NC * words_per_col;
    for (int i = (int) blockIdx.x * 256 + tid; i < total_words; i += (int) gridDim.x * 256) exact_bits[i] = 0u;
    __shared__ uint2 bs[NC][kHtiles][32];
    __shared__ float warp_e[NC][8];
    __shared__ int32_t warp_r[NC][8];
    for (int i = tid; i < NC * kHtiles * 32; i += 256) {
        const int m = i / (kHtiles * 32);
        const int rr = i - m * kHtiles * 32;
        bs[m][rr >> 5][rr & 31] = hdr->bpl[m][rr >> 5][rr & 31];
    }
    __syncthreads();
    const int g = lane >> 2, t = lane & 3;
    float best_e[NC];
    int32_t best_r[NC];
#pragma unroll
    for (int m = 0; m < NC; ++m) {
        best_e[m] = -INFINITY;
        best_r[m] = -1;
    }
    const int n_tiles = rows >> 4;
    const int step = (int) gridDim.x * 8;
    for (int ti = (int) blockIdx.x * 8 + warp; ti < n_tiles; ti += step) {
        const uint4* tile = plane0 + static_cast<size_t>(ti) * (kHtiles * 32);
        const int r0 = ti << 4;
        const int ra = r0 + g, rb = ra + 8;
        const bool la = ra < rows, lb = rb < rows;
        int32_t a0a[NC], a0b[NC];
#pragma unroll
        for (int m = 0; m < NC; ++m) a0a[m] = a0b[m] = 0;
        for (int kt = 0; kt < kHtiles; ++kt) {
            const uint4 w0 = tile[kt * 32 + lane];
            const uint32_t va0[4] = {w0.x, w0.y, w0.z, w0.w};
#pragma unroll
            for (int m = 0; m < NC; ++m) {
                const uint2 bp = bs[m][kt][lane];
                int32_t c[4];
                c[0] = c[1] = c[2] = c[3] = 0;
                mma_b1(c, va0, bp.x, bp.y);
                a0a[m] += (c[0] << (2 * t)) + (c[1] << (2 * t + 1));
                a0b[m] += (c[2] << (2 * t)) + (c[3] << (2 * t + 1));
            }
        }
        const float2 m01a = (t == 0 && la) ? meta01[ra] : make_float2(0.f, 0.f);
        const float2 m01b = (t == 1 && lb) ? meta01[rb] : make_float2(0.f, 0.f);
        const uint32_t asa = (t == 0 && la) ? asum01[ra] : 0u;
        const uint32_t asb = (t == 1 && lb) ? asum01[rb] : 0u;
#pragma unroll
        for (int m = 0; m < NC; ++m) {
            const float sxm = hdr->sx[m];
            const int f0a = tsum4(a0a[m]), f0b = tsum4(a0b[m]);
            if (t == 0 && la) {
                const int A0 = (int) (asa & 0xffffu);
                const float d0 = sxm * (float) (128 * kH - A0 - f0a);
                const float e = m01a.x * d0;
                y[(size_t) m * rows + ra] = e;
                if (e > best_e[m]) {
                    best_e[m] = e;
                    best_r[m] = ra;
                }
            }
            if (t == 1 && lb) {
                const int A0 = (int) (asb & 0xffffu);
                const float d0 = sxm * (float) (128 * kH - A0 - f0b);
                const float e = m01b.x * d0;
                y[(size_t) m * rows + rb] = e;
                if (e > best_e[m]) {
                    best_e[m] = e;
                    best_r[m] = rb;
                }
            }
            __syncwarp();
        }
        __syncwarp();
    }
#pragma unroll
    for (int m = 0; m < NC; ++m) {
        float be = best_e[m];
        int32_t br = best_r[m];
        warp_reduce_best(be, br);
        if (lane == 0) {
            warp_e[m][warp] = be;
            warp_r[m][warp] = br;
        }
    }
    __syncthreads();
    if (warp == 0 && lane < NC) {
        const int m = lane;
        uint32_t used = 0u;
        for (int s = 0; s < kSlotsPerCta; ++s) {
            float be = -INFINITY;
            int32_t br = -1;
            int bw = -1;
            for (int w = 0; w < 8; ++w) {
                if ((used & (1u << w)) != 0u) continue;
                const float v = warp_e[m][w];
                const int32_t r = warp_r[m][w];
                if (v > be || (v == be && r >= 0 && (br < 0 || r < br))) {
                    be = v;
                    br = r;
                    bw = w;
                }
            }
            if (bw >= 0) used |= (1u << bw);
            hdr->cta_est[m][blockIdx.x * kSlotsPerCta + s] = be;
            hdr->cta_row[m][blockIdx.x * kSlotsPerCta + s] = br;
        }
    }
}

__global__ void __launch_bounds__(512) pruned_seed_kernel(PrunedHdr* __restrict__ hdr,
                                                          const uint8_t* __restrict__ w8p,
                                                          const float* __restrict__ sw,
                                                          const int8_t* __restrict__ codes,
                                                          const float* __restrict__ xs, int n_in, int rows) {
    const int m = (int) blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (hdr->dense) return;
    if (!(hdr->hn[m] > 0.0f)) {
        if (tid == 0) {
            hdr->thr[m] = -1e30f;
            hdr->dense = 1u;
        }
        return;
    }
    int keep = hdr->keep;
    if (keep < 1) keep = 1;
    if (keep > 64) keep = 64;
    __shared__ int32_t sel[kSeedPool];
    __shared__ float poolv[kSeedPool];
    __shared__ float srt[kSeedPool];
    __shared__ __align__(16) int8_t xqs[kH];
    __shared__ int n_sel_s;

    float est = (tid < kNumCand) ? hdr->cta_est[m][tid] : -INFINITY;
    int32_t row = (tid < kNumCand) ? hdr->cta_row[m][tid] : -1;
    if (row < 0) {
        est = -INFINITY;
        row = -1;
    }
    for (int k = 0; k < kSeedPerWarp; ++k) {
        float be = est;
        int32_t br = row;
        warp_reduce_best(be, br);
        if (lane == 0) sel[warp * kSeedPerWarp + k] = br;
        if (row == br) {
            est = -INFINITY;
            row = -1;
        }
        __syncwarp();
    }
    __syncthreads();
    if (tid == 0) {
        int n = 0;
        for (int i = 0; i < kSeedPool; ++i)
            if (sel[i] >= 0) sel[n++] = sel[i];
        int fill = 0;
        while (n < keep && fill < rows) {
            bool dup = false;
            for (int q = 0; q < n; ++q)
                if (sel[q] == fill) {
                    dup = true;
                    break;
                }
            if (!dup) sel[n++] = fill;
            ++fill;
        }
        for (int i = n; i < kSeedPool; ++i) sel[i] = -1;
        n_sel_s = n;
        hdr->seed_n[m] = n;
        for (int i = 0; i < n; ++i) hdr->seed_sel[m][i] = sel[i];
    }
    __syncthreads();
    const int n_sel = n_sel_s;
    const int8_t* xm = codes + static_cast<size_t>(m) * n_in;
    for (int i = tid; i < n_in; i += 512) xqs[i] = xm[i];
    __syncthreads();
    const int g16 = tid >> 4, gl = tid & 15;
    for (int s = g16; s < n_sel; s += 32) {
        const int r = sel[s];
        int acc = 0;
        for (int b = gl; b < kH / 32; b += 16) {
            i8p::Block blk;
            load_block(w8p, r, b, blk);
            uint32_t q[8];
            i8p::codes(blk, q);
            const int4 a = *reinterpret_cast<const int4*>(xqs + 32 * b);
            const int4 e = *reinterpret_cast<const int4*>(xqs + 32 * b + 16);
            acc = dot_block(q, a, e, acc);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 8);
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (gl == 0) {
            const float v = i8_value(acc, xs[m], sw[r]);
            poolv[s] = v;
        }
        __syncwarp();
    }
    __syncthreads();
    if (tid < kSeedPool) srt[tid] = (tid < n_sel) ? poolv[tid] : -INFINITY;
    __syncthreads();
    for (int k = 2; k <= kSeedPool; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < kSeedPool) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const bool asc = ((tid & k) == 0);
                    const float a = srt[tid], b = srt[ixj];
                    if ((a > b) == asc) {
                        srt[tid] = b;
                        srt[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) {
        const float floor_v = srt[kSeedPool - keep];
        const float hn = hdr->hn[m], mu_h = hdr->mu_dot[m];
        hdr->thr[m] = floor_v - 2e-3f * hn - 1e-4f * fabsf(mu_h) - mu_h;
    }
}

template <int NC>
__global__ void __launch_bounds__(256) pruned_filter1_kernel(const uint32_t* __restrict__ r1w,
                                                             const float* __restrict__ y,
                                                             PrunedHdr* __restrict__ hdr, int rows, float c,
                                                             int32_t* __restrict__ out_rows,
                                                             uint8_t* __restrict__ out_masks) {
    if (hdr->dense) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ float s_thr[NC], s_hhn[NC];
    __shared__ uint32_t s_wcnt[8], s_wbase[8], s_gbase;
    if (tid < NC) {
        s_thr[tid] = hdr->thr[tid];
        s_hhn[tid] = hdr->hhn[tid];
    }
    __syncthreads();
    for (int base = (int) blockIdx.x * 256; base < rows; base += (int) gridDim.x * 256) {
        const int r = base + tid;
        uint32_t mask = 0u;
        if (r < rows) {
            const float r1 = f16_lo(r1w[r]);
#pragma unroll
            for (int m = 0; m < NC; ++m) {
                if (y[(size_t) m * rows + r] + c * r1 * s_hhn[m] >= s_thr[m]) mask |= (1u << m);
            }
        }
        const bool keep = mask != 0u;
        const uint32_t active = __ballot_sync(0xffffffffu, keep);
        if (lane == 0) s_wcnt[warp] = __popc(active);
        __syncthreads();
        if (tid == 0) {
            uint32_t tot = 0u, off = 0u;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                s_wbase[w] = off;
                const uint32_t cnt = s_wcnt[w];
                off += cnt;
                tot += cnt;
            }
            s_gbase = 0u;
            if (tot > 0u) {
                s_gbase = atomicAdd(&hdr->cnt1, tot);
                if (s_gbase >= kMaxSurvivors) atomicOr(&hdr->dense, 1u);
            }
        }
        __syncthreads();
        if (keep) {
            const uint32_t pos = s_gbase + s_wbase[warp] + static_cast<uint32_t>(__popc(active & ((1u << lane) - 1u)));
            if (pos < kMaxSurvivors) {
                out_rows[pos] = r;
                out_masks[pos] = (uint8_t) mask;
            } else {
                atomicOr(&hdr->dense, 1u);
            }
        }
        __syncthreads();
    }
}

// Sparse 2/3-plane refine: rebuilds plane1 and plane2 (the second and third quantizer bits) in one pass over the
// packed i8p row, updates the estimate through e3, and filters against r2 then r3.
template <int NC>
__global__ void __launch_bounds__(256) pruned_refine12_kernel(
    const PrunedWsView ws, const uint8_t* __restrict__ w8p, const float* __restrict__ sw,
    const float* __restrict__ mu, const float2* __restrict__ meta01, const float* __restrict__ meta2,
    const float* __restrict__ inv_step, const uint32_t* __restrict__ r2w, const uint32_t* __restrict__ r3w,
    float* __restrict__ y, const int8_t* __restrict__ codes, const float* __restrict__ xs, int rows, float c) {
    __shared__ uint2 lut[256];
    __shared__ float s_sx[NC], s_hhn[NC], s_thr[NC];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    init_lut(lut, tid, 256);
    PrunedHdr* hdr = ws.hdr;
    __syncthreads();
    if (hdr->dense) return;
    if (tid < NC) {
        s_sx[tid] = hdr->sx[tid];
        s_hhn[tid] = hdr->hhn[tid];
        s_thr[tid] = hdr->thr[tid];
    }
    __syncthreads();
    const uint32_t n = hdr->cnt1;
    const uint32_t nw = gridDim.x * 8u;
    const uint32_t gw = blockIdx.x * 8u + warp;
    for (uint32_t i = gw; i < n; i += nw) {
        const int r = ws.surv1_rows[i];
        const uint32_t mask = ws.surv1_masks[i];
        const float scale = sw[r];
        const float invs = inv_step[r];
        const int w = lane & 7, blk4 = lane >> 3;
        const int pp = w >> 1, vsel = w & 1, tsel = pp >> 1;
        const uint32_t sh = 4u * static_cast<uint32_t>(pp & 1) + 2u * static_cast<uint32_t>(vsel);
        const int pos_in_quartet = blk4 * 32 + 4 * w;
        const size_t sbo = static_cast<size_t>(r >> 5) * i8p::kSuperBytes;
        const int rr = r & 31;
        const uint8_t* hi_row = w8p + sbo + (size_t) rr * i8p::kGroupHiBytes;
        const uint8_t* lo_row = w8p + sbo + i8p::kSuperLowOff + (size_t) rr * i8p::kGroupLowBytes;
        int acc1[NC], acc2[NC];
#pragma unroll
        for (int m = 0; m < NC; ++m) acc1[m] = acc2[m] = 0;
        for (int q = 0; q < 16; ++q) {
            const int kg = q >> 2, tile = q & 3;
            const uint8_t* hi = hi_row + (size_t) kg * i8p::kSuperGroupHiBytes + (size_t) tile * i8p::kTileHiBytes;
            const uint8_t* lo = lo_row + (size_t) kg * i8p::kSuperGroupLowBytes + (size_t) tile * 32;
            const uint32_t nib = *reinterpret_cast<const uint32_t*>(hi + (size_t) blk4 * 16 + 4 * pp);
            const uint32_t top = *reinterpret_cast<const uint32_t*>(hi + 64 + (size_t) blk4 * 8 + 4 * tsel);
            const uint32_t low = *reinterpret_cast<const uint32_t*>(lo + (size_t) blk4 * 8 + 4 * tsel);
            const uint32_t nsel = vsel ? (nib >> 4) : nib;
            const uint32_t h = (nsel & 0x0f0f0f0fu) | (((top >> sh) & 0x03030303u) << 4);
            const uint32_t qw = (((h << 2) | ((low >> sh) & 0x03030303u)) ^ 0x80808080u);
            const int pos4 = q * 128 + pos_in_quartet;
            const float4 muv = *reinterpret_cast<const float4*>(mu + pos4);
            const int8_t c0 = static_cast<int8_t>(static_cast<uint8_t>(qw));
            const int8_t c1 = static_cast<int8_t>(static_cast<uint8_t>(qw >> 8));
            const int8_t c2 = static_cast<int8_t>(static_cast<uint8_t>(qw >> 16));
            const int8_t c3 = static_cast<int8_t>(static_cast<uint8_t>(qw >> 24));
            const float v0 = static_cast<float>(c0) * scale - muv.x;
            const float v1 = static_cast<float>(c1) * scale - muv.y;
            const float v2 = static_cast<float>(c2) * scale - muv.z;
            const float v3 = static_cast<float>(c3) * scale - muv.w;
            int q0 = static_cast<int>(fabsf(v0) * invs);
            int q1 = static_cast<int>(fabsf(v1) * invs);
            int q2 = static_cast<int>(fabsf(v2) * invs);
            int q3 = static_cast<int>(fabsf(v3) * invs);
            if (q0 > 3) q0 = 3;
            if (q1 > 3) q1 = 3;
            if (q2 > 3) q2 = 3;
            if (q3 > 3) q3 = 3;
            const int u0 = (v0 < 0.0f) ? (3 - q0) : (4 + q0);
            const int u1 = (v1 < 0.0f) ? (3 - q1) : (4 + q1);
            const int u2 = (v2 < 0.0f) ? (3 - q2) : (4 + q2);
            const int u3 = (v3 < 0.0f) ? (3 - q3) : (4 + q3);
            const uint32_t s1w = ((u0 & 2) ? 0x01u : 0xFFu) | (((u1 & 2) ? 0x01u : 0xFFu) << 8) |
                                 (((u2 & 2) ? 0x01u : 0xFFu) << 16) | (((u3 & 2) ? 0x01u : 0xFFu) << 24);
            const uint32_t s2w = ((u0 & 1) ? 0x01u : 0xFFu) | (((u1 & 1) ? 0x01u : 0xFFu) << 8) |
                                 (((u2 & 1) ? 0x01u : 0xFFu) << 16) | (((u3 & 1) ? 0x01u : 0xFFu) << 24);
#pragma unroll
            for (int m = 0; m < NC; ++m) {
                if ((mask & (1u << m)) == 0u) continue;
                const int xw = *reinterpret_cast<const int32_t*>(codes + (size_t) m * kH + pos4);
                acc1[m] = __dp4a(static_cast<int>(s1w), xw, acc1[m]);
                acc2[m] = __dp4a(static_cast<int>(s2w), xw, acc2[m]);
            }
        }
        const float r2 = f16_lo(r2w[r]);
        const float r3 = f16_lo(r3w[r]);
        const float a1 = meta01[r].y, a2 = meta2[r];
        uint32_t mask3 = 0u;
#pragma unroll
        for (int m = 0; m < NC; ++m) {
            if ((mask & (1u << m)) == 0u) continue;
            const int total1 = warp_sum_i(acc1[m]);
            const float d1 = s_sx[m] * static_cast<float>(total1);
            const size_t idx = (size_t) m * rows + r;
            const float e2 = fmaf(a1, d1, y[idx]);
            if (lane == 0) y[idx] = e2;
            if (e2 + c * r2 * s_hhn[m] >= s_thr[m]) {
                const int total2 = warp_sum_i(acc2[m]);
                const float d2 = s_sx[m] * static_cast<float>(total2);
                const float e3 = fmaf(a2, d2, e2);
                if (lane == 0) y[idx] = e3;
                if (e3 + c * r3 * s_hhn[m] >= s_thr[m]) mask3 |= (1u << m);
            }
        }
        if (mask3 != 0u && lane == 0) {
            const uint32_t pos = atomicAdd(&hdr->cnt3, 1u);
            if (pos < kMaxSurvivors) {
                ws.surv3_rows[pos] = r;
                ws.surv3_masks[pos] = (uint8_t) mask3;
            } else {
                atomicOr(&hdr->dense, 1u);
            }
        }
    }
}

// Sparse 4-plane refine: rebuilds plane3 (the sign of the three-plane residual), its mean |res3| (a3) and the
// last residual norm r4 from the packed i8p row, mu, the OLS coefficients and the quantizer step.
template <int NC>
__global__ void __launch_bounds__(256) pruned_refine3_kernel(
    const PrunedWsView ws, const uint8_t* __restrict__ w8p, const float* __restrict__ sw,
    const float* __restrict__ mu, const float2* __restrict__ meta01, const float* __restrict__ meta2,
    const float* __restrict__ inv_step, float* __restrict__ y, const int8_t* __restrict__ codes,
    const float* __restrict__ xs, int rows, float c) {
    __shared__ uint2 lut[256];
    __shared__ float s_sx[NC], s_hhn[NC], s_thr[NC];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    init_lut(lut, tid, 256);
    PrunedHdr* hdr = ws.hdr;
    __syncthreads();
    if (hdr->dense) return;
    if (tid < NC) {
        s_sx[tid] = hdr->sx[tid];
        s_hhn[tid] = hdr->hhn[tid];
        s_thr[tid] = hdr->thr[tid];
    }
    __syncthreads();
    const uint32_t n = hdr->cnt3;
    const uint32_t nw = gridDim.x * 8u;
    const uint32_t gw = blockIdx.x * 8u + warp;
    for (uint32_t i = gw; i < n; i += nw) {
        const int r = ws.surv3_rows[i];
        const uint32_t mask = ws.surv3_masks[i];
        const float scale = sw[r];
        const float invs = inv_step[r];
        const float2 m01 = meta01[r];
        const float a0 = m01.x, a1 = m01.y, a2 = meta2[r];
        uint32_t m0 = 0u, m1 = 0u;
        float abs_r3 = 0.0f;
        auto block_res3 = [&](int b) {
            const int8_t cc = block_lane_code(w8p, r, b, lane);
            const int idx = b * 32 + lane;
            const float v = static_cast<float>(cc) * scale - __ldg(mu + idx);
            int qq = static_cast<int>(fabsf(v) * invs);
            if (qq > 3) qq = 3;
            const int u = (v < 0.0f) ? (3 - qq) : (4 + qq);
            const float t0 = (u & 4) ? a0 : -a0;
            const float t1 = (u & 2) ? a1 : -a1;
            const float t2 = (u & 1) ? a2 : -a2;
            const float res = v - ((t0 + t1) + t2);
            abs_r3 += fabsf(res);
            const uint32_t bm = __ballot_sync(0xffffffffu, res >= 0.0f);
            if (b == lane) m0 = bm;
            if (b == lane + 32) m1 = bm;
        };
        for (int kt = 0; kt < kHtiles; ++kt) {
            for (int t = 0; t < 4; ++t) {
                block_res3(kt * 8 + t);
                block_res3(kt * 8 + 4 + t);
            }
        }
        const float a3 = warp_sum_f(abs_r3) * (1.0f / static_cast<float>(kH));
        float r4_sq = 0.0f;
        for (int b = 0; b < kHtiles * 8; ++b) {
            const int8_t cc = block_lane_code(w8p, r, b, lane);
            const int idx = b * 32 + lane;
            const float v = static_cast<float>(cc) * scale - __ldg(mu + idx);
            int qq = static_cast<int>(fabsf(v) * invs);
            if (qq > 3) qq = 3;
            const int u = (v < 0.0f) ? (3 - qq) : (4 + qq);
            const float t0 = (u & 4) ? a0 : -a0;
            const float t1 = (u & 2) ? a1 : -a1;
            const float t2 = (u & 1) ? a2 : -a2;
            const float res3 = v - ((t0 + t1) + t2);
            const float res4 = res3 - (res3 >= 0.0f ? a3 : -a3);
            r4_sq = fmaf(res4, res4, r4_sq);
        }
        const float r4 = sqrtf(warp_sum_f(r4_sq)) * 1.0002f;
        uint32_t newmask = 0u;
#pragma unroll
        for (int m = 0; m < NC; ++m) {
            if ((mask & (1u << m)) == 0u) continue;
            const int8_t* xm = codes + (size_t) m * kH;
            const int part = dot_mask_block(m0, xm + lane * 32, lut) +
                             dot_mask_block(m1, xm + (lane + 32) * 32, lut);
            const int total = warp_sum_i(part);
            const float d3 = s_sx[m] * static_cast<float>(total);
            const size_t idx = (size_t) m * rows + r;
            const float e = fmaf(a3, d3, y[idx]);
            if (lane == 0) y[idx] = e;
            if (e + c * r4 * s_hhn[m] >= s_thr[m]) newmask |= (1u << m);
        }
        if (newmask != 0u && lane == 0) {
            const uint32_t pos = atomicAdd(&hdr->cnt4, 1u);
            if (pos < kMaxSurvivors) {
                ws.surv4_rows[pos] = r;
                ws.surv4_masks[pos] = (uint8_t) newmask;
            } else {
                atomicOr(&hdr->dense, 1u);
            }
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned done = atomicAdd(&hdr->done_refine, 1u);
        if (done + 1u == gridDim.x && hdr->cnt4 > kMaxSurvivors) hdr->dense = 1u;
    }
    (void) xs;
}

template <int NC>
__global__ void __launch_bounds__(256) pruned_exact_write_kernel(
    const PrunedWsView ws, const uint8_t* __restrict__ w8p, const float* __restrict__ sw,
    const int8_t* __restrict__ codes, const float* __restrict__ xs, float* __restrict__ y, int rows,
    uint32_t* __restrict__ exact_bits, int words_per_col) {
    __shared__ __align__(16) int8_t xqs[NC][kH];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < NC * kH; i += 256) xqs[i / kH][i % kH] = codes[i];
    PrunedHdr* hdr = ws.hdr;
    __syncthreads();
    const bool dense = hdr->dense != 0u;
    const uint32_t n = dense ? (uint32_t) rows : hdr->cnt4;
    const uint32_t nw = gridDim.x * 8u;
    const uint32_t gw = blockIdx.x * 8u + warp;
    for (uint32_t i = gw; i < n; i += nw) {
        int r;
        uint32_t mask;
        if (dense) {
            r = (int) i;
            mask = (1u << NC) - 1u;
        } else {
            r = ws.surv4_rows[i];
            mask = ws.surv4_masks[i];
        }
        i8p::Block blk[2];
        load_block(w8p, r, lane, blk[0]);
        load_block(w8p, r, lane + 32, blk[1]);
        uint32_t q[2][8];
        i8p::codes(blk[0], q[0]);
        i8p::codes(blk[1], q[1]);
#pragma unroll
        for (int m = 0; m < NC; ++m) {
            if ((mask & (1u << m)) == 0u) continue;
            const int8_t* xm = xqs[m];
            int acc = 0;
            acc = dot_block(q[0], *reinterpret_cast<const int4*>(xm + 32 * lane),
                            *reinterpret_cast<const int4*>(xm + 32 * lane + 16), acc);
            acc = dot_block(q[1], *reinterpret_cast<const int4*>(xm + 32 * (lane + 32)),
                            *reinterpret_cast<const int4*>(xm + 32 * (lane + 32) + 16), acc);
            const int total = warp_sum_i(acc);
            if (lane == 0) {
                y[(size_t) m * (size_t) rows + (size_t) r] = i8_value(total, xs[m], sw[r]);
                if (!dense) atomicOr(&exact_bits[(size_t) m * words_per_col + (r >> 5)], 1u << (r & 31));
            }
            __syncwarp();
        }
    }
}

// Recomputes the exact logits of each column's seed pool rows (they are not guaranteed to survive the bounds)
// and marks them exact.
__global__ void __launch_bounds__(512) pruned_seed_exact_kernel(
    const PrunedWsView ws, const uint8_t* __restrict__ w8p, const float* __restrict__ sw,
    const int8_t* __restrict__ codes, const float* __restrict__ xs, float* __restrict__ y, int n_in, int rows,
    uint32_t* __restrict__ exact_bits, int words_per_col) {
    PrunedHdr* hdr = ws.hdr;
    if (hdr->dense) return;
    const int m = (int) blockIdx.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ __align__(16) int8_t xqs[kH];
    for (int i = tid; i < kH; i += 512) xqs[i] = codes[(size_t) m * n_in + i];
    __syncthreads();
    const int n = hdr->seed_n[m];
    const float sx = xs[m];
    for (int s = warp; s < n; s += 16) {
        const int r = hdr->seed_sel[m][s];
        if (r < 0 || r >= rows) continue;
        i8p::Block blk[2];
        load_block(w8p, r, lane, blk[0]);
        load_block(w8p, r, lane + 32, blk[1]);
        uint32_t q[2][8];
        i8p::codes(blk[0], q[0]);
        i8p::codes(blk[1], q[1]);
        int acc = 0;
        acc = dot_block(q[0], *reinterpret_cast<const int4*>(xqs + 32 * lane),
                        *reinterpret_cast<const int4*>(xqs + 32 * lane + 16), acc);
        acc = dot_block(q[1], *reinterpret_cast<const int4*>(xqs + 32 * (lane + 32)),
                        *reinterpret_cast<const int4*>(xqs + 32 * (lane + 32) + 16), acc);
        const int total = warp_sum_i(acc);
        if (lane == 0) {
            y[(size_t) m * (size_t) rows + (size_t) r] = i8_value(total, sx, sw[r]);
            atomicOr(&exact_bits[(size_t) m * words_per_col + (r >> 5)], 1u << (r & 31));
        }
    }
}

// Puts the placeholder back under every logit the exact passes did not write.
__global__ void __launch_bounds__(256) pruned_finalize_kernel(const PrunedHdr* __restrict__ hdr,
                                                              float* __restrict__ y,
                                                              const uint32_t* __restrict__ exact_bits, int rows,
                                                              int words_per_col, int ncols) {
    if (hdr->dense) return;
    const size_t total = (size_t) ncols * (size_t) rows;
    for (size_t i = (size_t) blockIdx.x * 256 + threadIdx.x; i < total; i += (size_t) gridDim.x * 256) {
        const int m = (int) (i / (size_t) rows);
        const int r = (int) (i - (size_t) m * rows);
        const uint32_t w = exact_bits[(size_t) m * words_per_col + (r >> 5)];
        if (((w >> (r & 31)) & 1u) == 0u) y[i] = kPlaceholder;
    }
}

}  // namespace

bool pruned_head_supported(int n_in, int rows) {
    return n_in == kH && rows > 0 && (rows % 32) == 0 && rows <= (1 << 24);
}

std::size_t pruned_head_index_bytes(int rows, int n_in) { return index_total(rows, n_in); }

std::size_t pruned_head_scratch_bytes(int rows, int n_in) {
    if (!pruned_head_supported(n_in, rows)) return 0;
    const size_t words = (size_t) ((rows + 31) / 32);
    size_t off = 0;
    auto add = [&](size_t bytes) { off = align256(off) + bytes; };
    add(sizeof(PrunedHdr));
    add((size_t) kMaxSurvivors * sizeof(int32_t));
    add((size_t) kMaxSurvivors * sizeof(int32_t));
    add((size_t) kMaxSurvivors * sizeof(int32_t));
    add((size_t) kMaxSurvivors);
    add((size_t) kMaxSurvivors);
    add((size_t) kMaxSurvivors);
    add((size_t) kMaxM * words * sizeof(uint32_t));
    return align256(off);
}

void pruned_head_build(void* index, const void* codes, const float* scales, int rows, int n_in, void* stream) {
    if (!pruned_head_supported(n_in, rows) || index == nullptr) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const PrunedIndexView ix = bind_index(index, rows, n_in);
    if (cudaMemsetAsync(ix.mu_acc, 0, (size_t) kH * sizeof(double), s) != cudaSuccess) {
        basalt::log::error("basalt", "pruned head: memset mu_acc failed");
        std::exit(1);
    }
    pruned_accum_mean_kernel<<<128, 256, 0, s>>>(static_cast<const int8_t*>(codes), scales, rows, ix.mu_acc);
    pruned_finalize_mean_kernel<<<1, 256, 0, s>>>(ix.mu_acc, rows, ix.mu);
    pruned_build_index_kernel<<<(unsigned) (rows / 16), 128, 0, s>>>(static_cast<const int8_t*>(codes), scales, ix, rows);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "pruned head build: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

void pruned_head_query(const void* index, void* scratch, const void* i8_planes, int n_in, int n_out,
                       const void* x_key, int ncols, float* y, const int* keep, float c, void* stream) {
    namespace i8 = basalt::prefill::i8;
    if (index == nullptr || scratch == nullptr || ncols < 1 || ncols > kMaxM || y == nullptr || keep == nullptr) return;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const PrunedIndexView ix = bind_index(const_cast<void*>(index), n_out, n_in);
    const PrunedWsView ws = bind_ws(scratch, n_out);
    const void* act = w8a8_act(x_key, n_in, ncols);
    const int8_t* codes = static_cast<const int8_t*>(act);
    const float* xs = i8::plane_scales(const_cast<void*>(act), ncols, n_in);
    const float* sw = i8::plane_scales(const_cast<void*>(i8_planes), n_out, n_in);
    const uint8_t* w8p = static_cast<const uint8_t*>(i8_planes);
    PrunedHdr* hdr = ws.hdr;
    const int words_per_col = (n_out + 31) >> 5;
    // Stage 1 (sign plane only) screens with a tighter bound: r1 is ~2x r2 on this head, so 0.6*c*r1 keeps
    // the stage-1 recall margin while the stored index carries only plane0.
    const float c1 = 0.58f * c;

    pruned_prep_kernel<<<1, 256, 0, s>>>(hdr, ix.mu, codes, xs, n_in, ncols, c, keep);
#define PR_RUN(NC)                                                                                                     \
    case NC:                                                                                                           \
        pruned_pass1_kernel<NC><<<kPass1Ctas, 256, 0, s>>>(ix.plane0, ix.meta01, ix.asum01, hdr, y, ws.exact_bits,    \
                                                           n_out);                                                     \
        pruned_seed_kernel<<<NC, 512, 0, s>>>(hdr, w8p, sw, codes, xs, n_in, n_out);                                   \
        pruned_filter1_kernel<NC><<<kRefineCtas, 256, 0, s>>>(ix.r1w, y, hdr, n_out, c1, ws.surv1_rows,                 \
                                                              ws.surv1_masks);                                         \
        pruned_refine12_kernel<NC><<<kRefineCtas, 256, 0, s>>>(ws, w8p, sw, ix.mu, ix.meta01, ix.meta2, ix.inv_step,   \
                                                               ix.r2w, ix.r3w, y, codes, xs, n_out, c);                \
        pruned_refine3_kernel<NC><<<kRefineCtas, 256, 0, s>>>(ws, w8p, sw, ix.mu, ix.meta01, ix.meta2, ix.inv_step, y, \
                                                              codes, xs, n_out, c);                                    \
        pruned_exact_write_kernel<NC><<<kRefineCtas, 256, 0, s>>>(ws, w8p, sw, codes, xs, y, n_out, ws.exact_bits,    \
                                                                  words_per_col);                                      \
        pruned_seed_exact_kernel<<<NC, 512, 0, s>>>(ws, w8p, sw, codes, xs, y, n_in, n_out, ws.exact_bits,            \
                                                    words_per_col);                                                    \
        pruned_finalize_kernel<<<kRefineCtas, 256, 0, s>>>(hdr, y, ws.exact_bits, n_out, words_per_col, NC);           \
        break;
    switch (ncols) {
        PR_RUN(1)
        PR_RUN(2)
        PR_RUN(3)
        PR_RUN(4)
        PR_RUN(5)
        PR_RUN(6)
        PR_RUN(7)
        PR_RUN(8)
        default: break;
    }
#undef PR_RUN
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "pruned head query: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
