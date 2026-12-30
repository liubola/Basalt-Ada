// src/kernels/cuda/moe_m1_dp4a.cuh - the bare W=1 (M_e = 1) NVFP4 expert path, A16 bit-exact variant: the two
// kernels replay the tile path's arithmetic (expert_tile.cuh's mma.m16n8k16 f16 products and its four fp32 chains)
// with the same fragments and the same accumulation sequence, so every entry's h and y bits are the tile path's
// (MAX_ABS_DIFF == 0).  The tensor core's k16 reduction is not an IEEE scalar sum (probed on sm_89: not exact-rounded,
// not sequential fma, not a pairwise tree), so the only exact replay is the same mma instruction on the same operands;
// the speed comes from the memory pipeline: weights stream through shared in sector-aligned chunks with one warp half
// per chain pair (gate/up: 8-channel row blocks, 8 chunks of 4 k64-blocks per K; down: 16-channel blocks of all k slots).
//
// Numerics (expert_tile.cuh, item_loop):
//   - An NVFP4 weight row is 64-value blocks of 36 bytes: four UE4M3 sub-block scale bytes, then 32 code bytes; code
//     byte j (sub-block s, byte 8 s + j) holds value j in the low nibble and value j + 8 in the high one.  A code byte
//     decodes to an f16x2 pair with e2m1x8_f16x2 (E2M1 face values), multiplied by the sub-block's UE4M3 scale in f16
//     (ue4m3_f16x2 + __hmul2_u, exact).
//   - The activations are f16 pairs at expert_rows.hpp's xh_pos, packed with rows_xh's __floats2half2_rn (or handed in
//     pre-packed, as the router GEMV writes them).
//   - Thread lane (g, c): g = row group (0..7), c = sub-block / k position.  Chain m (0..3) takes pairs 2m and 2m + 1
//     of every sub-block over K in 64-value-block order; A fragment {pa[2m], pb[2m], pa[2m+1], pb[2m+1]}, B fragment
//     the pair words 2m and 2m + 1.  An output's value is ((c0 + c1) + (c2 + c3)) * scale (__fadd_rn / __fmul_rn);
//     SwiGLU is the layout's plain __fmul_rn(g / (1.0f + expf(-g)), u), h stored f16 at xh_pos.
//   - The combine into the parts row is native_moe_combine's / hc's: fmul.rn.ftz (first slot), fma.rn.ftz over the
//     router slots 0..k-1 in slot order (plan dst[start[g]] gives the slot of group g), then add.rn.ftz of the shared
//     expert's row (when given).
//
// Memory-path A/B (m1k3/bench_p5.cu, 40 layers x 8 experts): up kernel ld.global.L1::no_allocate.L2::evict_first
// .v4.u32 into registers 12.2 us/layer vs cp.async 16-byte double buffer 13.9 us/layer -> the load-to-register path
// is kept; down kernel cp.async 16-byte full rows (7.4 us) vs LDG (7.4 us) and 8-channel CTAs (7.4 us) are equal.
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "basalt/kernels/expert_rows.hpp"
#include "kernels/cuda/fp4_cvt.cuh"

namespace basalt::kernels::moe::m1 {

constexpr int kHidden = 2048;
constexpr int kFf = 512;
constexpr int kGuRow = kHidden / 64 * 36;           // 1152 B
constexpr int kDownRow = kFf / 64 * 36;             // 288 B
constexpr size_t kUpOff = (size_t) kFf * kGuRow;    // 589824
constexpr size_t kDownOff = 2 * kUpOff;             // 1179648
constexpr size_t kTailOff = kDownOff + (size_t) kHidden * kDownRow;   // 1769472 (s_down at +8)
constexpr int kGuBlocks = kHidden / 64;             // 32 k64 blocks
constexpr int kDownBlocks = kFf / 64;               // 8 k64 blocks
constexpr int kGuC4Blocks = 4;                      // blocks per gate/up chunk (144 B rows, 16-byte aligned)
constexpr int kGuC4Row = kGuC4Blocks * 36;          // 144 B
constexpr int kGuC4Bytes = 16 * kGuC4Row;           // 16 rows (8 gate + 8 up) = 2304 B
constexpr int kGuC4Chunks = kGuBlocks / kGuC4Blocks;   // 8
constexpr int kGuPairs = 2;                         // 8-channel row blocks per CTA (2 warps per row block)
constexpr int kDownWarps = 8;                       // warps per CTA = one per slot (k <= 8)
constexpr int kDownWarpsBytes = 16 * kDownRow;      // 16 channels x 288 B = 4608 B per slot
constexpr int kGuSmem = kGuPairs * kGuC4Chunks * kGuC4Bytes + 4096 + kGuPairs * 8 * 2 * 4;   // weights + x + parts
constexpr int kDownSmem = kDownWarps * (kDownWarpsBytes + 1024) + kDownWarps * 16 * 4 + 32;   // weights + h rows + y + router w

struct M1Plan {
    const unsigned long long* ptr = nullptr;
    const int32_t* start = nullptr;
    const int32_t* n_groups = nullptr;
    const int32_t* dst = nullptr;
};

struct M1Args {
    M1Plan plan;
    int k = 0;
    const float* x = nullptr;        // [2048] FP32, one row (packed in-kernel unless xh is given)
    const uint16_t* xh = nullptr;    // optional: [2048] f16 pair-permuted row already packed (rows_xh / the router)
    uint16_t* h16 = nullptr;         // [k][512]: pair-permuted f16 h (the tile path's h layout)
    const float* weights = nullptr;  // [k] router weights, indexed by slot (dst)
    float* out = nullptr;            // [2048], row 0 of the parts buffer (the combined weighted sum)
    float* dbg_parts = nullptr;      // optional (tests): [k][2048] per-entry y rows, indexed by slot
    const float* shared = nullptr;   // optional: the shared expert's row, added once after the weighted sum (ftz)
};

__device__ __forceinline__ uint64_t evict_policy() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
}

__device__ __forceinline__ uint4 ldg_ef_v4(const void* p, uint64_t pol) {
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}

__device__ __forceinline__ void cp_async16(void* dst, const void* src, uint64_t pol) {
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src), "l"(pol) : "memory");
}

__device__ __forceinline__ void cp_async16_plain(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }

template<int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

// the tile kernels' mma.m16n8k16 (expert_tile.cuh mma16816<false>)
__device__ __forceinline__ void mma_f16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// The UE4M3 sub-block scale as f16 in both halves (expert_tile.cuh ue4m3_f16x2, verbatim).
__device__ __forceinline__ uint32_t m1_ue4m3_f16x2(uint32_t x) {
    uint32_t d;
    asm("{ .reg .b32 r, z; .reg .b16 t; prmt.b32 r, %1, 0, 0x4400; cvt.u16.u32 t, r; cvt.rn.f16x2.e4m3x2 %0, t;"
        " and.b32 %0, %0, 0x7FFF7FFF; mov.b32 z, 0; max.f16x2 %0, %0, z; }" : "=r"(d) : "r"(x));
    return d;
}

// exact f16x2 multiply (expert_tile.cuh hmul2_u, verbatim)
__device__ __forceinline__ uint32_t m1_hmul2(uint32_t a, uint32_t b) {
    const __half2 r = __hmul2(*reinterpret_cast<const __half2*>(&a), *reinterpret_cast<const __half2*>(&b));
    return *reinterpret_cast<const uint32_t*>(&r);
}

// the half of a sub-block's pairs (half 0: pairs 0..3, half 1: pairs 4..7) of expert_tile.cuh's decode_row, bit-identical
__device__ __forceinline__ void decode_row4(const uint8_t* blk, int c, int half, uint32_t (&p)[4]) {
    const uint32_t s2 = m1_ue4m3_f16x2((uint32_t) blk[c]);
    const uint32_t u = *reinterpret_cast<const uint32_t*>(blk + 4 + 8 * c + (half ? 4 : 0));
    uint32_t d[4];
    e2m1x8_f16x2(u, d);
#pragma unroll
    for (int j = 0; j < 4; ++j) p[j] = m1_hmul2(d[j], s2);
}

// full 8-pair sub-block decode (expert_tile.cuh's decode_row<xt::kNvfp4>, bit-identical)
__device__ __forceinline__ void decode_row8(const uint8_t* blk, int c, uint32_t (&p)[8]) {
    const uint32_t s2 = m1_ue4m3_f16x2((uint32_t) blk[c]);
    const uint32_t u0 = *reinterpret_cast<const uint32_t*>(blk + 4 + 8 * c);
    const uint32_t u1 = *reinterpret_cast<const uint32_t*>(blk + 8 + 8 * c);
    uint32_t d0[4], d1[4];
    e2m1x8_f16x2(u0, d0);
    e2m1x8_f16x2(u1, d1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        p[j] = m1_hmul2(d0[j], s2);
        p[4 + j] = m1_hmul2(d1[j], s2);
    }
}

// the combine's operations as native_moe.cu's fast-math build / hc_fused_prims.cuh's cb_* emit them
__device__ __forceinline__ float cb_mul(float a, float b) {
    float d;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
__device__ __forceinline__ float cb_fma(float a, float b, float c) {
    float d;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
}
__device__ __forceinline__ float cb_add(float a, float b) {
    float d;
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}

// Kernel 1: gate/up + SwiGLU -> f16 h (pair-permuted, the tile layout).  Grid 32 * k CTAs: one CTA is 16 output
// channels of one expert group = two 8-channel row blocks (8 gate + 8 up rows each); 4 warps = 2 per row block, warp
// half 0 the chains 0-1 (sub-block pairs 0..3) and half 1 the chains 2-3 (pairs 4..7).  Weights load through
// ld.global.L1::no_allocate.L2::evict_first.v4.u32 into registers one 4-block chunk ahead (8 chunks per K) and are
// stored to shared; the chain-pair sums meet in shared as (c0 + c1) + (c2 + c3) (the tile path's chains order).
__global__ void __launch_bounds__(128, 2) m1_gu_kernel(const M1Args a) {
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const wbuf = smem;                                              // [2][8 chunks][16 * 144]
    uint32_t* const xbuf = reinterpret_cast<uint32_t*>(smem + kGuPairs * kGuC4Chunks * kGuC4Bytes);   // [1024]
    float* const spart = reinterpret_cast<float*>(smem + kGuPairs * kGuC4Chunks * kGuC4Bytes + 4096);   // [2][8][2]
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int rb = warp >> 1, half = warp & 1;
    const int gl = lane >> 2, c = lane & 3;
    const int ng = *a.plan.n_groups;
    const int grp = (int) blockIdx.x / 32;
    if (grp >= ng) return;
    const int blk16 = (int) blockIdx.x - grp * 32;   // 16-channel block 0..31
    const int i0 = blk16 * 16 + rb * 8;              // this row block's 8 channels
    const uint8_t* const blob = reinterpret_cast<const uint8_t*>(a.plan.ptr[grp]);
    const uint64_t pol = evict_policy();
    uint8_t* const rwbase = wbuf + (size_t) rb * (kGuC4Chunks * kGuC4Bytes);

    // 64 threads per row block load 144 uint4 per chunk (16 rows x 9): idx -> row r (0..7 gate, 8..15 up), piece p.
    const int pair_tid = half * 32 + lane;
    uint32_t woff[3], woff2[3], wdst[3];
    bool wv[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int idx = pair_tid + 64 * j;
        wv[j] = idx < 144;
        const int r = idx / 9, p = idx - r * 9;
        woff[j] = (uint32_t) (p * 16);
        woff2[j] = r < 8 ? (uint32_t) ((size_t) (i0 + r) * kGuRow)
                         : (uint32_t) (kUpOff + (size_t) (i0 + r - 8) * kGuRow);
        wdst[j] = (uint32_t) (r * kGuC4Row + p * 16);
    }
    auto load_chunk_regs = [&](int q, uint4 (&rg)[3]) {
#pragma unroll
        for (int j = 0; j < 3; ++j)
            if (wv[j]) rg[j] = ldg_ef_v4(blob + woff2[j] + (uint32_t) (q * kGuC4Row) + woff[j], pol);
    };
    auto store_chunk = [&](int q, const uint4 (&rg)[3]) {
        uint8_t* const dstb = rwbase + q * kGuC4Bytes;
#pragma unroll
        for (int j = 0; j < 3; ++j)
            if (wv[j]) *reinterpret_cast<uint4*>(dstb + wdst[j]) = rg[j];
    };

    uint4 r[3];
    load_chunk_regs(0, r);
    if (a.xh != nullptr) {
        const uint4* const src = reinterpret_cast<const uint4*>(a.xh);
        uint4* const dstp = reinterpret_cast<uint4*>(xbuf);
        dstp[tid] = src[tid];
        dstp[tid + 128] = src[tid + 128];
    } else {
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int i = tid + it * 128;
            const int g16 = i >> 3, j = i & 7;
            const __half2 h = __floats2half2_rn(a.x[(size_t) g16 * 16 + j], a.x[(size_t) g16 * 16 + j + 8]);
            xbuf[i] = *reinterpret_cast<const uint32_t*>(&h);
        }
    }
    float acc[2][4] = {};
    auto compute_chunk = [&](int q) {
        const uint8_t* const wb = rwbase + q * kGuC4Bytes;
#pragma unroll
        for (int bb = 0; bb < kGuC4Blocks; ++bb) {
            const int b = q * kGuC4Blocks + bb;
            uint32_t pg[4], pu[4];
            decode_row4(wb + (size_t) gl * kGuC4Row + bb * 36, c, half, pg);
            decode_row4(wb + (size_t) (8 + gl) * kGuC4Row + bb * 36, c, half, pu);
#pragma unroll
            for (int lm = 0; lm < 2; ++lm) {
                const int m = half * 2 + lm;
                const uint32_t* const xw = xbuf + b * 32 + 8 * c + 2 * m;
                const uint32_t af[4] = {pg[2 * lm], pu[2 * lm], pg[2 * lm + 1], pu[2 * lm + 1]};
                mma_f16(acc[lm], af, xw[0], xw[1]);
            }
        }
    };
    store_chunk(0, r);
    __syncthreads();
#pragma unroll
    for (int q = 0; q < kGuC4Chunks; ++q) {
        if (q + 1 < kGuC4Chunks) load_chunk_regs(q + 1, r);
        compute_chunk(q);
        if (q + 1 < kGuC4Chunks) {
            store_chunk(q + 1, r);
            __syncthreads();
        }
    }

    float pa_g = 0.0f, pa_u = 0.0f;
    if (c == 0) {
        pa_g = __fadd_rn(acc[0][0], acc[1][0]);
        pa_u = __fadd_rn(acc[0][2], acc[1][2]);
        if (half == 1) {
            spart[(rb * 8 + gl) * 2 + 0] = pa_g;
            spart[(rb * 8 + gl) * 2 + 1] = pa_u;
        }
    }
    __syncthreads();
    if (c == 0 && half == 0) {
        const float gs = __fadd_rn(pa_g, spart[(rb * 8 + gl) * 2 + 0]);
        const float us = __fadd_rn(pa_u, spart[(rb * 8 + gl) * 2 + 1]);
        const float sg = *reinterpret_cast<const float*>(blob + kTailOff);
        const float su = *reinterpret_cast<const float*>(blob + kTailOff + 4);
        const float g = __fmul_rn(gs, sg);
        const float u = __fmul_rn(us, su);
        const float hv = __fmul_rn(g / (1.0f + expf(-g)), u);
        const int entry = a.plan.start[grp];
        const int i = i0 + gl;
        a.h16[(size_t) entry * kFf + xt::xh_pos(i)] = __half_as_ushort(__float2half_rn(hv));
    }
}

// Kernel 2: down + the router's top-k weighted sum into out[n] (row 0 of the parts buffer).  Grid 128 CTAs x 8 warps
// (256 threads): one CTA is a 16-channel block of all k <= 8 groups, warp g the group g (its 16 weight rows and h row
// staged in its own shared slice).  The weights are copied through L2 in 32-byte-sector-aligned block stages (stage 0
// adds sectors 0-1 of every row, stage b adds sector b+1), each stage a cp.async group; the first two stages are issued
// before any plan/h load and the pipeline keeps two stages in flight while each block's chains run (lookahead 2), so
// the decode/MMA work overlaps the stream.  The chain arithmetic and the slot-ordered combine are unchanged.
__device__ __forceinline__ void m1_down_stage(uint8_t* wb, const uint8_t* wsrc, int stage, int lane, uint64_t pol) {
    if (stage == 0) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int idx = lane + 32 * j;
            const int row = idx >> 2, ch = idx & 3;
            const int q = row * 18 + ch;
            cp_async16(wb + q * 16, wsrc + q * 16, pol);
        }
    } else {
        const int base = 4 + 2 * (stage - 1);
        const int row = lane >> 1, ch = lane & 1;
        const int q = row * 18 + base + ch;
        cp_async16(wb + q * 16, wsrc + q * 16, pol);
    }
    cp_commit();
}

// one block's decode + four mma chains; the h words come from the warp's staged row
__device__ __forceinline__ void m1_down_block(const uint8_t* wb, const uint8_t* hb, int b, int gl, int c,
                                              float (&acc)[4][4]) {
    uint32_t pe[8], po[8];
    decode_row8(wb + (size_t) (2 * gl) * kDownRow + b * 36, c, pe);
    decode_row8(wb + (size_t) (2 * gl + 1) * kDownRow + b * 36, c, po);
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const uint32_t* const hw = reinterpret_cast<const uint32_t*>(hb) + b * 32 + 8 * c + 2 * m;
        const uint32_t af[4] = {pe[2 * m], po[2 * m], pe[2 * m + 1], po[2 * m + 1]};
        mma_f16(acc[m], af, hw[0], hw[1]);
    }
}

__global__ void __launch_bounds__(256, 2) m1_down_kernel(const M1Args a) {
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const wbuf = smem;                                        // [8][16 * 288]
    uint8_t* const hbuf = smem + kDownWarps * kDownWarpsBytes;         // [8][1024] h rows
    float* const sy = reinterpret_cast<float*>(hbuf + kDownWarps * 1024);   // [8][16] per-slot y
    float* const sw = sy + kDownWarps * 16;                                 // [8] router weights
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gl = lane >> 2, c = lane & 3;
    const int n0 = (int) blockIdx.x * 16;
    const int kk = a.k;
    const uint64_t pol = evict_policy();
    uint8_t* const wb = wbuf + (size_t) warp * kDownWarpsBytes;
    uint8_t* const hb = hbuf + (size_t) warp * 1024;
    float wreg = 0.0f;
    float shpref = 0.0f;
    if (warp < kk) {
        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(a.plan.ptr[warp]);
        const uint8_t* const wsrc = blob + kDownOff + (size_t) n0 * kDownRow;
        m1_down_stage(wb, wsrc, 0, lane, pol);
        m1_down_stage(wb, wsrc, 1, lane, pol);
        if (tid < kk) wreg = a.weights[tid];
        const int entry = a.plan.start[warp];
        const int slot = a.plan.dst[entry];
        float sd;
        asm volatile("ld.global.f32 %0, [%1];" : "=f"(sd) : "l"(blob + kTailOff + 8));
        const uint8_t* const hsrc = reinterpret_cast<const uint8_t*>(a.h16) + (size_t) entry * 1024;
        const uint4 h0 = *reinterpret_cast<const uint4*>(hsrc + lane * 16);
        const uint4 h1 = *reinterpret_cast<const uint4*>(hsrc + (lane + 32) * 16);
        reinterpret_cast<uint4*>(hb)[lane] = h0;
        reinterpret_cast<uint4*>(hb)[lane + 32] = h1;
        float acc[4][4] = {};
        // lookahead-2 block pipeline: issue stage b+2, wait for stage b, compute block b
        m1_down_stage(wb, wsrc, 2, lane, pol);
        if (a.shared != nullptr && tid < 16)
            asm volatile("ld.global.f32 %0, [%1];" : "=f"(shpref) : "l"(a.shared + n0 + tid));
        cp_wait<2>(); __syncwarp();
        m1_down_block(wb, hb, 0, gl, c, acc);
        m1_down_stage(wb, wsrc, 3, lane, pol);
        cp_wait<2>(); __syncwarp();
        m1_down_block(wb, hb, 1, gl, c, acc);
        m1_down_stage(wb, wsrc, 4, lane, pol);
        cp_wait<2>(); __syncwarp();
        m1_down_block(wb, hb, 2, gl, c, acc);
        m1_down_stage(wb, wsrc, 5, lane, pol);
        cp_wait<2>(); __syncwarp();
        m1_down_block(wb, hb, 3, gl, c, acc);
        m1_down_stage(wb, wsrc, 6, lane, pol);
        cp_wait<2>(); __syncwarp();
        m1_down_block(wb, hb, 4, gl, c, acc);
        m1_down_stage(wb, wsrc, 7, lane, pol);
        cp_wait<2>(); __syncwarp();
        m1_down_block(wb, hb, 5, gl, c, acc);
        cp_wait<1>(); __syncwarp();
        m1_down_block(wb, hb, 6, gl, c, acc);
        cp_wait<0>(); __syncwarp();
        m1_down_block(wb, hb, 7, gl, c, acc);
        if (c == 0) {
            const float ye = __fmul_rn(__fadd_rn(__fadd_rn(acc[0][0], acc[1][0]), __fadd_rn(acc[2][0], acc[3][0])), sd);
            const float yo = __fmul_rn(__fadd_rn(__fadd_rn(acc[0][2], acc[1][2]), __fadd_rn(acc[2][2], acc[3][2])), sd);
            sy[slot * 16 + 2 * gl] = ye;
            sy[slot * 16 + 2 * gl + 1] = yo;
        }
    } else if (tid < kk) {
        wreg = a.weights[tid];
    }
    if (tid < kk) sw[tid] = wreg;
    __syncthreads();
    if (tid < 16) {
        if (kk == 8) {
            float sum = cb_mul(sy[tid], sw[0]);
            sum = cb_fma(sy[16 + tid], sw[1], sum);
            sum = cb_fma(sy[32 + tid], sw[2], sum);
            sum = cb_fma(sy[48 + tid], sw[3], sum);
            sum = cb_fma(sy[64 + tid], sw[4], sum);
            sum = cb_fma(sy[80 + tid], sw[5], sum);
            sum = cb_fma(sy[96 + tid], sw[6], sum);
            sum = cb_fma(sy[112 + tid], sw[7], sum);
            if (a.shared != nullptr) sum = cb_add(sum, shpref);
            if (a.dbg_parts != nullptr)
                for (int s2 = 0; s2 < kk; ++s2) a.dbg_parts[(size_t) s2 * kHidden + n0 + tid] = sy[s2 * 16 + tid];
            a.out[n0 + tid] = sum;
        } else {
            float sum = cb_mul(sy[tid], sw[0]);
            for (int s2 = 1; s2 < kk; ++s2) sum = cb_fma(sy[s2 * 16 + tid], sw[s2], sum);
            if (a.shared != nullptr) sum = cb_add(sum, shpref);
            if (a.dbg_parts != nullptr)
                for (int s2 = 0; s2 < kk; ++s2) a.dbg_parts[(size_t) s2 * kHidden + n0 + tid] = sy[s2 * 16 + tid];
            a.out[n0 + tid] = sum;
        }
    }
}

// The previous down kernel (kept for --exp m1_down_v2=0 A/B): cp.async full rows, one burst per warp.
// Kernel 2: down + the router's top-k weighted sum into out[n] (row 0 of the parts buffer).  Grid 128 CTAs x 8 warps
// (256 threads): one CTA is a 16-channel block of all k <= 8 groups, warp w the slot w (its group's 16 weight rows
// and h row staged in its own shared slice).  Each warp runs the tile path's 4 chains itself over the 16 rows
// (A rows 0..7 = even channels 2g, rows 8..15 = odd channels 2g + 1; B column 0 = the group's h row); the c == 0
// lanes write the entry's 16 y values, then one __syncthreads and threads 0..15 form the weighted sum in slot order
// with the engine combine's fmul.rn.ftz + fma.rn.ftz chain, then add.rn.ftz the shared row when given.
__global__ void __launch_bounds__(256, 1) m1_down_kernel_v1(const M1Args a) {
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const wbuf = smem;                                        // [8][16 * 288]
    uint8_t* const hbuf = smem + kDownWarps * kDownWarpsBytes;         // [8][1024] h rows
    float* const sy = reinterpret_cast<float*>(hbuf + kDownWarps * 1024);   // [8][16] per-slot y
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gl = lane >> 2, c = lane & 3;
    const int n0 = (int) blockIdx.x * 16;
    const int k = a.k;
    const uint64_t pol = evict_policy();

    int grp = -1;
    if (lane == 0 && warp < k) {
        for (int g2 = 0; g2 < k; ++g2)
            if (a.plan.dst[a.plan.start[g2]] == warp) { grp = g2; break; }
    }
    grp = __shfl_sync(0xffffffffu, grp, 0);
    uint8_t* const wb = wbuf + (size_t) warp * kDownWarpsBytes;
    uint8_t* const hb = hbuf + (size_t) warp * 1024;
    if (warp < k && grp >= 0) {
        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(a.plan.ptr[grp]);
        const uint8_t* const wsrc = blob + kDownOff + (size_t) n0 * kDownRow;
        const uint8_t* const hsrc = reinterpret_cast<const uint8_t*>(a.h16) + (size_t) a.plan.start[grp] * 1024;
#pragma unroll
        for (int j = 0; j < 9; ++j) {
            const int idx = lane + 32 * j;
            cp_async16(wb + idx * 16, wsrc + idx * 16, pol);
        }
        cp_async16_plain(hb + lane * 16, hsrc + lane * 16);
        cp_async16_plain(hb + (lane + 32) * 16, hsrc + (lane + 32) * 16);
        cp_commit();
        cp_wait<0>();
        __syncwarp();
        float acc[4][4] = {};
#pragma unroll
        for (int b = 0; b < kDownBlocks; ++b) {
            uint32_t pe[8], po[8];
            decode_row8(wb + (size_t) (2 * gl) * kDownRow + b * 36, c, pe);
            decode_row8(wb + (size_t) (2 * gl + 1) * kDownRow + b * 36, c, po);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t* const hw = reinterpret_cast<const uint32_t*>(hb) + b * 32 + 8 * c + 2 * m;
                const uint32_t af[4] = {pe[2 * m], po[2 * m], pe[2 * m + 1], po[2 * m + 1]};
                mma_f16(acc[m], af, hw[0], hw[1]);
            }
        }
        if (c == 0) {
            const float sd = *reinterpret_cast<const float*>(blob + kTailOff + 8);
            const float ye = __fmul_rn(__fadd_rn(__fadd_rn(acc[0][0], acc[1][0]), __fadd_rn(acc[2][0], acc[3][0])), sd);
            const float yo = __fmul_rn(__fadd_rn(__fadd_rn(acc[0][2], acc[1][2]), __fadd_rn(acc[2][2], acc[3][2])), sd);
            sy[warp * 16 + 2 * gl] = ye;
            sy[warp * 16 + 2 * gl + 1] = yo;
        }
    }
    __syncthreads();
    if (tid < 16) {
        float sum = cb_mul(sy[tid], a.weights[0]);
        for (int s = 1; s < k; ++s) sum = cb_fma(sy[s * 16 + tid], a.weights[s], sum);
        if (a.shared != nullptr) sum = cb_add(sum, a.shared[n0 + tid]);
        if (a.dbg_parts != nullptr)
            for (int s = 0; s < k; ++s) a.dbg_parts[(size_t) s * kHidden + n0 + tid] = sy[s * 16 + tid];
        a.out[n0 + tid] = sum;
    }
}


}  // namespace basalt::kernels::moe::m1
