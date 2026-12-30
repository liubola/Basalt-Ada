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
constexpr int kSlotsPerCta = 4;
constexpr int kNumCand = kPass1Ctas * kSlotsPerCta;   // 512
constexpr int kSeedPool = 128;
constexpr int kSeedWarps = 16;        // 512 threads
constexpr int kSeedPerWarp = kSeedPool / kSeedWarps;  // 8
constexpr uint32_t kMaxSurvivors = 32768;             // beyond this the exact pass runs over every row
constexpr float kPlaceholder = -1e30f;

struct PrunedIndexView {
    uint32_t* plane01;   // uint4 tiles: tile16 * kHtiles * 64 uint4, 2 planes interleaved (0: +0, 1: +32)
    uint2* plane2;       // rows * kHtiles * 4 uint2 (row-major per row: [kt*4 + t])
    uint2* plane3;       // rows * kHtiles * 4 uint2
    float2* meta01;      // (a0, a1) a row
    float* meta2;        // a2 a row
    uint32_t* r2w;       // f16x2 (r2, w_norm), round up
    uint32_t* r3w;       // f16x2 (r3, w_norm), round up
    float4* meta3;       // (a3, r4, w_norm, 0)
    uint32_t* asum01;    // plane 0 / plane 1 sign-bit popcounts (lo16 / hi16)
    uint16_t* asum2;     // plane 2 sign-bit popcount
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
};

struct PrunedWsView {
    PrunedHdr* hdr;
    float* est;             // [rows][kMaxM] (stride NC at run time; NC == 1 is est[r])
    int32_t* surv2_rows;
    int32_t* surv3_rows;
    int32_t* surv4_rows;
    uint8_t* surv2_masks;
    uint8_t* surv3_masks;
    uint8_t* surv4_masks;
};

constexpr size_t align256(size_t v) { return (v + 255u) & ~size_t(255u); }

size_t index_total(int rows, int n_in) {
    if (!pruned_head_supported(n_in, rows)) return 0;
    size_t off = 0;
    off = align256(off) + (size_t) (rows / 16) * kHtiles * 64 * sizeof(uint4);
    off = align256(off) + (size_t) rows * kHtiles * 4 * sizeof(uint2);
    off = align256(off) + (size_t) rows * kHtiles * 4 * sizeof(uint2);
    off = align256(off) + (size_t) rows * sizeof(float2);
    off = align256(off) + (size_t) rows * sizeof(float);
    off = align256(off) + (size_t) rows * sizeof(uint32_t);
    off = align256(off) + (size_t) rows * sizeof(uint32_t);
    off = align256(off) + (size_t) rows * sizeof(float4);
    off = align256(off) + (size_t) rows * sizeof(uint32_t);
    off = align256(off) + (size_t) rows * sizeof(uint16_t);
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
    v.plane01 = static_cast<uint32_t*>(take((size_t) (rows / 16) * kHtiles * 64 * sizeof(uint4)));
    v.plane2 = static_cast<uint2*>(take((size_t) rows * kHtiles * 4 * sizeof(uint2)));
    v.plane3 = static_cast<uint2*>(take((size_t) rows * kHtiles * 4 * sizeof(uint2)));
    v.meta01 = static_cast<float2*>(take((size_t) rows * sizeof(float2)));
    v.meta2 = static_cast<float*>(take((size_t) rows * sizeof(float)));
    v.r2w = static_cast<uint32_t*>(take((size_t) rows * sizeof(uint32_t)));
    v.r3w = static_cast<uint32_t*>(take((size_t) rows * sizeof(uint32_t)));
    v.meta3 = static_cast<float4*>(take((size_t) rows * sizeof(float4)));
    v.asum01 = static_cast<uint32_t*>(take((size_t) rows * sizeof(uint32_t)));
    v.asum2 = static_cast<uint16_t*>(take((size_t) rows * sizeof(uint16_t)));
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
    v.hdr = static_cast<PrunedHdr*>(take(sizeof(PrunedHdr)));
    v.est = static_cast<float*>(take((size_t) kMaxM * (size_t) rows * sizeof(float)));
    v.surv2_rows = static_cast<int32_t*>(take((size_t) rows * sizeof(int32_t)));
    v.surv3_rows = static_cast<int32_t*>(take((size_t) rows * sizeof(int32_t)));
    v.surv4_rows = static_cast<int32_t*>(take((size_t) rows * sizeof(int32_t)));
    v.surv2_masks = static_cast<uint8_t*>(take((size_t) rows));
    v.surv3_masks = static_cast<uint8_t*>(take((size_t) rows));
    v.surv4_masks = static_cast<uint8_t*>(take((size_t) rows));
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
                                                    int32_t* out_rows, uint8_t* out_masks) {
    const uint32_t active = __ballot_sync(0xffffffffu, keep);
    if (active == 0u) return;
    uint32_t warp_off = 0u;
    if (lane == 0) warp_off = atomicAdd(cnt_ptr, static_cast<uint32_t>(__popc(active)));
    warp_off = __shfl_sync(0xffffffffu, warp_off, 0);
    if (keep) {
        const uint32_t pos = warp_off + static_cast<uint32_t>(__popc(active & ((1u << lane) - 1u)));
        out_rows[pos] = row;
        out_masks[pos] = mask;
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
        uint32_t* tile_p01 = ix.plane01 + static_cast<size_t>(tile_idx) * (kHtiles * 256);

        if (r >= rows) {
            if (lane == 0) {
                for (int k = 0; k < kH / 32; ++k) {
                    const int kt = k >> 3;
                    const int w_in = k & 7;
                    const int t = w_in & 3;
                    const int is_hi = w_in >> 2;
                    const int comp = is_hi * 2 + is_rb;
                    const int m_lane = g * 4 + t;
                    tile_p01[kt * 256 + 0 * 128 + m_lane * 4 + comp] = 0u;
                    tile_p01[kt * 256 + 1 * 128 + m_lane * 4 + comp] = 0u;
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
            uint32_t psum0 = 0, psum1 = 0, psum2 = 0;
            uint2* p2_row = ix.plane2 + static_cast<size_t>(r) * (kHtiles * 4);

            auto quant_u = [&](float v) {
                int q = static_cast<int>(fabsf(v) * inv_step);
                if (q > 3) q = 3;
                return (v < 0.0f) ? (3 - q) : (4 + q);
            };
            auto emit_p012 = [&](int kw, uint32_t& m0, uint32_t& m1, uint32_t& m2) {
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
                m1 = __ballot_sync(0xffffffffu, b1);
                m2 = __ballot_sync(0xffffffffu, b2);
            };
            for (int kt = 0; kt < kHtiles; ++kt) {
                for (int t = 0; t < 4; ++t) {
                    uint32_t m0_lo, m1_lo, m2_lo, m0_hi, m1_hi, m2_hi;
                    emit_p012(kt * 8 + t, m0_lo, m1_lo, m2_lo);
                    emit_p012(kt * 8 + 4 + t, m0_hi, m1_hi, m2_hi);
                    if (lane == 0) {
                        const int m_lane = g * 4 + t;
                        tile_p01[kt * 256 + 0 * 128 + m_lane * 4 + is_rb] = m0_lo;
                        tile_p01[kt * 256 + 0 * 128 + m_lane * 4 + 2 + is_rb] = m0_hi;
                        tile_p01[kt * 256 + 1 * 128 + m_lane * 4 + is_rb] = m1_lo;
                        tile_p01[kt * 256 + 1 * 128 + m_lane * 4 + 2 + is_rb] = m1_hi;
                        p2_row[kt * 4 + t] = make_uint2(m2_lo, m2_hi);
                        psum0 += __popc(m0_lo) + __popc(m0_hi);
                        psum1 += __popc(m1_lo) + __popc(m1_hi);
                        psum2 += __popc(m2_lo) + __popc(m2_hi);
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

            float r2_sq = 0.0f;
            float r3_sq = 0.0f;
            float abs_r3 = 0.0f;
            uint2* p3_row = ix.plane3 + static_cast<size_t>(r) * (kHtiles * 4);
            auto emit_p3 = [&](int kw) {
                const float v = rw[kw * 32 + lane];
                const int u = quant_u(v);
                const float res2 = v - (((u & 4) ? a0 : -a0) + ((u & 2) ? a1 : -a1));
                r2_sq = fmaf(res2, res2, r2_sq);
                const float res = v - (((u & 4) ? a0 : -a0) + ((u & 2) ? a1 : -a1) + ((u & 1) ? a2 : -a2));
                rw[kw * 32 + lane] = res;
                r3_sq = fmaf(res, res, r3_sq);
                abs_r3 += fabsf(res);
                return __ballot_sync(0xffffffffu, res >= 0.0f);
            };
            for (int kt = 0; kt < kHtiles; ++kt) {
                for (int t = 0; t < 4; ++t) {
                    const uint32_t m3_lo = emit_p3(kt * 8 + t);
                    const uint32_t m3_hi = emit_p3(kt * 8 + 4 + t);
                    if (lane == 0) p3_row[kt * 4 + t] = make_uint2(m3_lo, m3_hi);
                }
            }

            const float r2 = sqrtf(warp_sum_f(r2_sq)) * 1.0002f;
            const float r3 = sqrtf(warp_sum_f(r3_sq)) * 1.0002f;
            const float a3 = warp_sum_f(abs_r3) * (1.0f / static_cast<float>(kH));

            float r4_sq = 0.0f;
            for (int k = 0; k < kH / 32; ++k) {
                const float res3 = rw[k * 32 + lane];
                const float res4 = res3 - (res3 >= 0.0f ? a3 : -a3);
                r4_sq = fmaf(res4, res4, r4_sq);
            }
            const float r4 = sqrtf(warp_sum_f(r4_sq)) * 1.0002f;

            if (lane == 0) {
                ix.meta01[r] = make_float2(a0, a1);
                ix.meta2[r] = a2;
                ix.r2w[r] = pack_f16x2_ru(r2, w_norm);
                ix.r3w[r] = pack_f16x2_ru(r3, w_norm);
                ix.meta3[r] = make_float4(a3, r4, w_norm, 0.0f);
                ix.asum01[r] = psum0 | (psum1 << 16);
                ix.asum2[r] = static_cast<uint16_t>(psum2);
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
                                                          const int* __restrict__ keep) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    __shared__ double sh_a[8], sh_b[8];
    __shared__ int s_stop;
    const int k = __ldg(keep);
    const bool dense0 = (k <= 0);
    if (tid == 0) {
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

__global__ void __launch_bounds__(256) pruned_pass1_m1_kernel(
    const uint4* __restrict__ plane01, const float2* __restrict__ meta01, const uint32_t* __restrict__ asum01,
    PrunedHdr* __restrict__ hdr, float* __restrict__ est, float* __restrict__ y, int rows) {
    __shared__ uint2 bs[kHtiles][32];
    __shared__ float warp_e[8];
    __shared__ int32_t warp_r[8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < kHtiles * 32; i += 256) bs[i >> 5][i & 31] = hdr->bpl[0][i >> 5][i & 31];
    __syncthreads();
    if (hdr->dense) return;
    const float sx = hdr->sx[0];
    const int g = lane >> 2, t = lane & 3;
    float best_e = -INFINITY;
    int32_t best_r = -1;
    const int n_tiles = rows >> 4;
    const int step = (int) gridDim.x * 8;
    for (int ti = (int) blockIdx.x * 8 + warp; ti < n_tiles; ti += step) {
        const uint4* tile = plane01 + static_cast<size_t>(ti) * (kHtiles * 64);
        const int r0 = ti << 4;
        const int ra = r0 + g, rb = ra + 8;
        int32_t a0a = 0, a0b = 0, a1a = 0, a1b = 0;
        for (int kt = 0; kt < kHtiles; ++kt) {
            const uint4 w0 = tile[kt * 64 + lane];
            const uint4 w1 = tile[kt * 64 + 32 + lane];
            const uint2 bp = bs[kt][lane];
            int32_t c0[4] = {0, 0, 0, 0}, c1[4] = {0, 0, 0, 0};
            const uint32_t a0[4] = {w0.x, w0.y, w0.z, w0.w};
            const uint32_t a1[4] = {w1.x, w1.y, w1.z, w1.w};
            mma_b1(c0, a0, bp.x, bp.y);
            mma_b1(c1, a1, bp.x, bp.y);
            a0a += (c0[0] << (2 * t)) + (c0[1] << (2 * t + 1));
            a0b += (c0[2] << (2 * t)) + (c0[3] << (2 * t + 1));
            a1a += (c1[0] << (2 * t)) + (c1[1] << (2 * t + 1));
            a1b += (c1[2] << (2 * t)) + (c1[3] << (2 * t + 1));
        }
        a0a = tsum4(a0a);
        a0b = tsum4(a0b);
        a1a = tsum4(a1a);
        a1b = tsum4(a1b);
        if (t == 0 && ra < rows) {
            const uint32_t as = asum01[ra];
            const int A0 = (int) (as & 0xffffu), A1 = (int) (as >> 16);
            const float d0 = sx * (float) (128 * kH - A0 - a0a);
            const float d1 = sx * (float) (128 * kH - A1 - a1a);
            const float2 m01 = meta01[ra];
            const float e2 = fmaf(m01.x, d0, m01.y * d1);
            est[ra] = e2;
            y[ra] = kPlaceholder;
            if (e2 > best_e) {
                best_e = e2;
                best_r = ra;
            }
        }
        if (t == 1 && rb < rows) {
            const uint32_t as = asum01[rb];
            const int A0 = (int) (as & 0xffffu), A1 = (int) (as >> 16);
            const float d0 = sx * (float) (128 * kH - A0 - a0b);
            const float d1 = sx * (float) (128 * kH - A1 - a1b);
            const float2 m01 = meta01[rb];
            const float e2 = fmaf(m01.x, d0, m01.y * d1);
            est[rb] = e2;
            y[rb] = kPlaceholder;
            if (e2 > best_e) {
                best_e = e2;
                best_r = rb;
            }
        }
        __syncwarp();
    }
    warp_reduce_best(best_e, best_r);
    if (lane == 0) {
        warp_e[warp] = best_e;
        warp_r[warp] = best_r;
    }
    __syncthreads();
    if (warp == 0 && lane == 0) {
        uint32_t used = 0u;
        for (int s = 0; s < kSlotsPerCta; ++s) {
            float be = -INFINITY;
            int32_t br = -1;
            int bw = -1;
            for (int w = 0; w < 8; ++w) {
                if ((used & (1u << w)) != 0u) continue;
                const float v = warp_e[w];
                const int32_t r = warp_r[w];
                if (v > be || (v == be && r >= 0 && (br < 0 || r < br))) {
                    be = v;
                    br = r;
                    bw = w;
                }
            }
            if (bw >= 0) used |= (1u << bw);
            hdr->cta_est[0][blockIdx.x * kSlotsPerCta + s] = be;
            hdr->cta_row[0][blockIdx.x * kSlotsPerCta + s] = br;
        }
    }
}

template <int NC>
__global__ void __launch_bounds__(256) pruned_pass1_multi_kernel(
    const uint4* __restrict__ plane01, const uint2* __restrict__ plane2, const float2* __restrict__ meta01,
    const float* __restrict__ meta2, const uint32_t* __restrict__ asum01, const uint16_t* __restrict__ asum2,
    PrunedHdr* __restrict__ hdr, float* __restrict__ est, float* __restrict__ y, int rows) {
    __shared__ uint2 bs[NC][kHtiles][32];
    __shared__ float warp_e[NC][8];
    __shared__ int32_t warp_r[NC][8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    for (int i = tid; i < NC * kHtiles * 32; i += 256) {
        const int m = i / (kHtiles * 32);
        const int rr = i - m * kHtiles * 32;
        bs[m][rr >> 5][rr & 31] = hdr->bpl[m][rr >> 5][rr & 31];
    }
    __syncthreads();
    if (hdr->dense) return;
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
        const uint4* tile = plane01 + static_cast<size_t>(ti) * (kHtiles * 64);
        const int r0 = ti << 4;
        const int ra = r0 + g, rb = ra + 8;
        const bool la = ra < rows, lb = rb < rows;
        const uint2* p2a = plane2 + static_cast<size_t>(la ? ra : 0) * (kHtiles * 4);
        const uint2* p2b = plane2 + static_cast<size_t>(lb ? rb : 0) * (kHtiles * 4);
        int32_t a0a[NC], a0b[NC], a1a[NC], a1b[NC], a2a[NC], a2b[NC];
#pragma unroll
        for (int m = 0; m < NC; ++m) {
            a0a[m] = a0b[m] = a1a[m] = a1b[m] = a2a[m] = a2b[m] = 0;
        }
        for (int kt = 0; kt < kHtiles; ++kt) {
            const uint4 w0 = tile[kt * 64 + lane];
            const uint4 w1 = tile[kt * 64 + 32 + lane];
            const uint2 w2a = p2a[kt * 4 + t];
            const uint2 w2b = p2b[kt * 4 + t];
            const uint32_t va0[4] = {w0.x, w0.y, w0.z, w0.w};
            const uint32_t va1[4] = {w1.x, w1.y, w1.z, w1.w};
            const uint32_t va2[4] = {w2a.x, w2b.x, w2a.y, w2b.y};
#pragma unroll
            for (int m = 0; m < NC; ++m) {
                const uint2 bp = bs[m][kt][lane];
                int32_t c[4];
                c[0] = c[1] = c[2] = c[3] = 0;
                mma_b1(c, va0, bp.x, bp.y);
                a0a[m] += (c[0] << (2 * t)) + (c[1] << (2 * t + 1));
                a0b[m] += (c[2] << (2 * t)) + (c[3] << (2 * t + 1));
                c[0] = c[1] = c[2] = c[3] = 0;
                mma_b1(c, va1, bp.x, bp.y);
                a1a[m] += (c[0] << (2 * t)) + (c[1] << (2 * t + 1));
                a1b[m] += (c[2] << (2 * t)) + (c[3] << (2 * t + 1));
                c[0] = c[1] = c[2] = c[3] = 0;
                mma_b1(c, va2, bp.x, bp.y);
                a2a[m] += (c[0] << (2 * t)) + (c[1] << (2 * t + 1));
                a2b[m] += (c[2] << (2 * t)) + (c[3] << (2 * t + 1));
            }
        }
        const float2 m01a = (t == 0 && la) ? meta01[ra] : make_float2(0.f, 0.f);
        const float2 m01b = (t == 1 && lb) ? meta01[rb] : make_float2(0.f, 0.f);
        const float a2ca = (t == 0 && la) ? meta2[ra] : 0.f;
        const float a2cb = (t == 1 && lb) ? meta2[rb] : 0.f;
        const uint32_t asa = (t == 0 && la) ? asum01[ra] : 0u;
        const uint32_t asb = (t == 1 && lb) ? asum01[rb] : 0u;
        const int A2a = (t == 0 && la) ? (int) asum2[ra] : 0;
        const int A2b = (t == 1 && lb) ? (int) asum2[rb] : 0;
#pragma unroll
        for (int m = 0; m < NC; ++m) {
            const float sxm = hdr->sx[m];
            const int f0a = tsum4(a0a[m]), f0b = tsum4(a0b[m]);
            const int f1a = tsum4(a1a[m]), f1b = tsum4(a1b[m]);
            const int f2a = tsum4(a2a[m]), f2b = tsum4(a2b[m]);
            if (t == 0 && la) {
                const int A0 = (int) (asa & 0xffffu), A1 = (int) (asa >> 16);
                const float d0 = sxm * (float) (128 * kH - A0 - f0a);
                const float d1 = sxm * (float) (128 * kH - A1 - f1a);
                const float d2 = sxm * (float) (128 * kH - A2a - f2a);
                const float e = fmaf(a2ca, d2, fmaf(m01a.x, d0, m01a.y * d1));
                est[static_cast<size_t>(ra) * NC + m] = e;
                y[static_cast<size_t>(m) * rows + ra] = kPlaceholder;
                if (e > best_e[m]) {
                    best_e[m] = e;
                    best_r[m] = ra;
                }
            }
            if (t == 1 && lb) {
                const int A0 = (int) (asb & 0xffffu), A1 = (int) (asb >> 16);
                const float d0 = sxm * (float) (128 * kH - A0 - f0b);
                const float d1 = sxm * (float) (128 * kH - A1 - f1b);
                const float d2 = sxm * (float) (128 * kH - A2b - f2b);
                const float e = fmaf(a2cb, d2, fmaf(m01b.x, d0, m01b.y * d1));
                est[static_cast<size_t>(rb) * NC + m] = e;
                y[static_cast<size_t>(m) * rows + rb] = kPlaceholder;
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
                                                          const float* __restrict__ xs, float* __restrict__ y,
                                                          int n_in, int rows) {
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
            y[(size_t) m * (size_t) rows + (size_t) r] = v;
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

__global__ void __launch_bounds__(256) pruned_filter2_kernel(const uint32_t* __restrict__ r2w,
                                                             const float* __restrict__ est,
                                                             PrunedHdr* __restrict__ hdr, int rows, float c,
                                                             int32_t* __restrict__ out_rows,
                                                             uint8_t* __restrict__ out_masks) {
    if (hdr->dense) return;
    const int tid = threadIdx.x, lane = tid & 31;
    const float thr = hdr->thr[0], hhn = hdr->hhn[0];
    for (int base = (int) blockIdx.x * 256; base < rows; base += (int) gridDim.x * 256) {
        const int r = base + tid;
        bool keep = false;
        if (r < rows) {
            const float r2 = f16_lo(r2w[r]);
            const float e = est[r];
            keep = (e + c * r2 * hhn) >= thr;
        }
        emit_warp_survivors(keep, r, 1u, lane, &hdr->cnt2, out_rows, out_masks);
    }
}

template <int NC>
__global__ void __launch_bounds__(256) pruned_filter3_kernel(const uint32_t* __restrict__ r3w,
                                                             const float* __restrict__ est,
                                                             PrunedHdr* __restrict__ hdr, int rows, float c,
                                                             int32_t* __restrict__ out_rows,
                                                             uint8_t* __restrict__ out_masks) {
    if (hdr->dense) return;
    const int tid = threadIdx.x, lane = tid & 31;
    __shared__ float s_thr[NC], s_hhn[NC];
    if (tid < NC) {
        s_thr[tid] = hdr->thr[tid];
        s_hhn[tid] = hdr->hhn[tid];
    }
    __syncthreads();
    for (int base = (int) blockIdx.x * 256; base < rows; base += (int) gridDim.x * 256) {
        const int r = base + tid;
        uint32_t mask = 0u;
        if (r < rows) {
            const float r3 = f16_lo(r3w[r]);
            const float* ep = est + (size_t) r * NC;
#pragma unroll
            for (int m = 0; m < NC; ++m) {
                if (ep[m] + c * r3 * s_hhn[m] >= s_thr[m]) mask |= (1u << m);
            }
        }
        emit_warp_survivors(mask != 0u, r, (uint8_t) mask, lane, &hdr->cnt3, out_rows, out_masks);
    }
}

__global__ void __launch_bounds__(256) pruned_refine2_kernel(
    const PrunedWsView ws, const uint2* __restrict__ plane2, const float* __restrict__ meta2,
    const uint32_t* __restrict__ r3w, const int8_t* __restrict__ codes, const float* __restrict__ xs, float c) {
    __shared__ __align__(16) int8_t xqs[kH];
    __shared__ uint2 lut[256];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    init_lut(lut, tid, 256);
    for (int i = tid; i < kH; i += 256) xqs[i] = codes[i];
    __syncthreads();
    PrunedHdr* hdr = ws.hdr;
    if (hdr->dense) return;
    const float sx = hdr->sx[0], hhn = hdr->hhn[0], thr = hdr->thr[0];
    const uint32_t n = hdr->cnt2;
    const uint32_t nw = gridDim.x * 8u;
    const uint32_t gw = blockIdx.x * 8u + warp;
    const int kt = lane >> 2, t = lane & 3;
    const int b0 = kt * 8 + t;
    for (uint32_t i = gw; i < n; i += nw) {
        const int r = ws.surv2_rows[i];
        const uint2 w = plane2[(size_t) r * (kHtiles * 4) + lane];
        const int part = dot_mask_block(w.x, xqs + b0 * 32, lut) + dot_mask_block(w.y, xqs + (b0 + 4) * 32, lut);
        const int total = warp_sum_i(part);
        const float d2 = sx * (float) total;
        const float e3 = fmaf(meta2[r], d2, ws.est[r]);
        if (lane == 0) ws.est[r] = e3;
        const float r3 = f16_lo(r3w[r]);
        const bool keep = (e3 + c * r3 * hhn) >= thr;
        if (keep && lane == 0) {
            const uint32_t pos = atomicAdd(&hdr->cnt3, 1u);
            ws.surv3_rows[pos] = r;
            ws.surv3_masks[pos] = 1u;
        }
    }
}

template <int NC>
__global__ void __launch_bounds__(256) pruned_refine3_kernel(
    const PrunedWsView ws, const uint2* __restrict__ plane3, const float4* __restrict__ meta3,
    const int8_t* __restrict__ codes, const float* __restrict__ xs, float c) {
    __shared__ __align__(16) int8_t xqs[NC][kH];
    __shared__ uint2 lut[256];
    __shared__ float s_sx[NC], s_hhn[NC], s_thr[NC];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    init_lut(lut, tid, 256);
    for (int i = tid; i < NC * kH; i += 256) xqs[i / kH][i % kH] = codes[i];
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
    const int kt = lane >> 2, t = lane & 3;
    const int b0 = kt * 8 + t;
    for (uint32_t i = gw; i < n; i += nw) {
        const int r = ws.surv3_rows[i];
        uint32_t mask = ws.surv3_masks[i];
        const uint2 w = plane3[(size_t) r * (kHtiles * 4) + lane];
        const float4 m3 = meta3[r];
        uint32_t newmask = 0u;
#pragma unroll
        for (int m = 0; m < NC; ++m) {
            if ((mask & (1u << m)) == 0u) continue;
            const int part = dot_mask_block(w.x, xqs[m] + b0 * 32, lut) + dot_mask_block(w.y, xqs[m] + (b0 + 4) * 32, lut);
            const int total = warp_sum_i(part);
            const float d3 = s_sx[m] * (float) total;
            const float e = fmaf(m3.x, d3, ws.est[(size_t) r * NC + m]);
            if (lane == 0) ws.est[(size_t) r * NC + m] = e;
            if (e + c * m3.y * s_hhn[m] >= s_thr[m]) newmask |= (1u << m);
        }
        if (newmask != 0u && lane == 0) {
            const uint32_t pos = atomicAdd(&hdr->cnt4, 1u);
            ws.surv4_rows[pos] = r;
            ws.surv4_masks[pos] = (uint8_t) newmask;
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
    const int8_t* __restrict__ codes, const float* __restrict__ xs, float* __restrict__ y, int rows) {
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
            if (lane == 0) y[(size_t) m * (size_t) rows + (size_t) r] = i8_value(total, xs[m], sw[r]);
            __syncwarp();
        }
    }
}

}  // namespace

bool pruned_head_supported(int n_in, int rows) {
    return n_in == kH && rows > 0 && (rows % 32) == 0 && rows <= (1 << 24);
}

std::size_t pruned_head_index_bytes(int rows, int n_in) { return index_total(rows, n_in); }

std::size_t pruned_head_scratch_bytes(int rows, int n_in) {
    if (!pruned_head_supported(n_in, rows)) return 0;
    size_t off = 0;
    auto add = [&](size_t bytes) { off = align256(off) + bytes; };
    add(sizeof(PrunedHdr));
    add((size_t) kMaxM * (size_t) rows * sizeof(float));
    add((size_t) rows * sizeof(int32_t));
    add((size_t) rows * sizeof(int32_t));
    add((size_t) rows * sizeof(int32_t));
    add((size_t) rows);
    add((size_t) rows);
    add((size_t) rows);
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

    pruned_prep_kernel<<<1, 256, 0, s>>>(hdr, ix.mu, codes, xs, n_in, ncols, keep);
    if (ncols == 1) {
        pruned_pass1_m1_kernel<<<kPass1Ctas, 256, 0, s>>>(reinterpret_cast<const uint4*>(ix.plane01), ix.meta01,
                                                         ix.asum01, hdr, ws.est, y, n_out);
        pruned_seed_kernel<<<1, 512, 0, s>>>(hdr, w8p, sw, codes, xs, y, n_in, n_out);
        pruned_filter2_kernel<<<kPass1Ctas, 256, 0, s>>>(ix.r2w, ws.est, hdr, n_out, c, ws.surv2_rows, ws.surv2_masks);
        pruned_refine2_kernel<<<kPass1Ctas, 256, 0, s>>>(ws, ix.plane2, ix.meta2, ix.r3w, codes, xs, c);
        pruned_refine3_kernel<1><<<kPass1Ctas, 256, 0, s>>>(ws, ix.plane3, ix.meta3, codes, xs, c);
        pruned_exact_write_kernel<1><<<kPass1Ctas, 256, 0, s>>>(ws, w8p, sw, codes, xs, y, n_out);
    } else {
#define PR_RUN(NC)                                                                                                     \
    case NC:                                                                                                           \
        pruned_pass1_multi_kernel<NC><<<kPass1Ctas, 256, 0, s>>>(                                                     \
            reinterpret_cast<const uint4*>(ix.plane01), ix.plane2, ix.meta01, ix.meta2, ix.asum01, ix.asum2, hdr,     \
            ws.est, y, n_out);                                                                                         \
        pruned_seed_kernel<<<NC, 512, 0, s>>>(hdr, w8p, sw, codes, xs, y, n_in, n_out);                                \
        pruned_filter3_kernel<NC><<<kPass1Ctas, 256, 0, s>>>(ix.r3w, ws.est, hdr, n_out, c, ws.surv3_rows,            \
                                                            ws.surv3_masks);                                           \
        pruned_refine3_kernel<NC><<<kPass1Ctas, 256, 0, s>>>(ws, ix.plane3, ix.meta3, codes, xs, c);                   \
        pruned_exact_write_kernel<NC><<<kPass1Ctas, 256, 0, s>>>(ws, w8p, sw, codes, xs, y, n_out);                    \
        break;
        switch (ncols) {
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
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "pruned head query: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::kernels
