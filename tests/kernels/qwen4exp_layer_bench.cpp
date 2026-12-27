// tests/kernels/qwen4exp_layer_bench.cpp - one decode layer's MoE pieces at the Qwen4-35B-A3B geometry (hidden 2048,
// expert width 512, 256 NVFP4 experts, 8 used) on synthetic weights, no model: the router, top-8, the f16 rows, the
// tensor-core gate_up and down at 1 and 8 rows, a dense int8-row MMVQ (2048 -> 2048) and the QSA block scores at 8K
// and 1M cells. Each line is the median of individually event-timed reps; GB/s is of the weights the call reads
// (experts: the distinct ones the pairs hit; cold = flushed from L2 first).
//
//     build/qwen4exp_layer_bench [reps (default 200)]
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <vector>

namespace moe = basalt::kernels::moe;
namespace K = basalt::kernels;

namespace {
constexpr int H = 2048, F = 512, E = 256, KU = 8;
constexpr int NVFP4 = 40;
constexpr int64_t kCtx8K = 8192, kCtx1M = 1048576;   // 2049 and 262145 pooled blocks at idx_block 4
std::mt19937 rng(13);

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

template <class T> T* up(const std::vector<T>& h) {
    T* d;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

// the median of `reps` individually timed calls, each optionally behind an L2 flush
double median_us(int reps, char* flush, size_t flush_n, cudaStream_t st, const std::function<void()>& call) {
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    std::vector<float> ms((size_t) reps);
    for (int i = 0; i < reps; ++i) {
        if (flush) CK(cudaMemsetAsync(flush, i, flush_n, st));
        CK(cudaEventRecord(e0, st));
        call();
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&ms[(size_t) i], e0, e1));
    }
    std::nth_element(ms.begin(), ms.begin() + reps / 2, ms.end());
    return 1000.0 * ms[(size_t) (reps / 2)];
}

// the choices: every row's K experts random over the first `spread`
std::vector<int32_t> choices(int rows, int spread) {
    std::vector<int32_t> ids((size_t) rows * KU);
    for (int t = 0; t < rows; ++t) {
        std::vector<int> all((size_t) spread);
        for (int i = 0; i < spread; ++i) all[(size_t) i] = i % E;
        std::shuffle(all.begin(), all.end(), rng);
        for (int k = 0; k < KU; ++k) ids[(size_t) t * KU + k] = all[(size_t) k];
    }
    return ids;
}

int distinct_of(const std::vector<int32_t>& ids) {
    std::vector<int> d(ids.begin(), ids.end());
    std::sort(d.begin(), d.end());
    return (int) (std::unique(d.begin(), d.end()) - d.begin());
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    int dev = 0;
    if (cudaGetDeviceCount(&dev) != cudaSuccess || dev == 0) return 77;
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    const size_t flush_n = 256u << 20;
    char* flush = nullptr;
    CK(cudaMalloc(&flush, flush_n));

    std::normal_distribution<float> nd(0.f, 1.f);
    std::printf("qwen4exp layer bench: hidden %d, expert width %d, %d experts, %d used, NVFP4, %d reps\n", H, F, E, KU, reps);

    // ---- the routed experts' tile pieces (moe_plan not timed; kernels alone, then the layer's chain)
    {
        const size_t blob = moe::blob_bytes(H, F), mat = (size_t) F * (H / 64) * 36, tail_at = moe::tail_offset(H, F);
        std::vector<uint8_t> blobs((size_t) E * blob, 0);
        for (size_t o = 0; o < blobs.size(); o += 36) {
            for (int s = 0; s < 4; ++s) blobs[o + (size_t) s] = (uint8_t) (0x28 + rng() % 12);
            for (size_t i = 4; i < 36; ++i) blobs[o + i] = (uint8_t) rng();
        }
        for (int e = 0; e < E; ++e) {
            const float tail[4] = {0.02f, 0.03f, 0.04f, 0.f};
            std::memcpy(&blobs[(size_t) e * blob + tail_at], tail, 16);
        }
        uint8_t* dblobs = up(blobs);
        const moe::Experts ex{dblobs, blob, E, H, F, NVFP4};
        const int RW = 8;
        std::vector<float> x((size_t) RW * H);
        for (float& v : x) v = nd(rng);
        float* dx = up(x);
        uint16_t *xh, *th;
        float* ty;
        unsigned long long *ptr, *dtb;
        int32_t *start, *ng, *dst, *tok;
        std::vector<unsigned long long> tb((size_t) E);
        for (int e = 0; e < E; ++e) tb[(size_t) e] = (unsigned long long) (uintptr_t) (dblobs + (size_t) e * blob);
        dtb = up(tb);
        CK(cudaMalloc(&xh, (size_t) RW * H * 2));
        CK(cudaMalloc(&th, (size_t) RW * KU * F * 2));
        CK(cudaMalloc(&ty, (size_t) RW * KU * H * 4));
        CK(cudaMalloc(&ptr, (size_t) RW * KU * 8));
        CK(cudaMalloc(&start, (size_t) (RW * KU + 2) * 4));
        CK(cudaMalloc(&ng, 4));
        CK(cudaMalloc(&dst, (size_t) RW * KU * 4));
        CK(cudaMalloc(&tok, (size_t) RW * KU * 4));
        for (const int rows : {1, 8}) {
            const std::vector<int32_t> ids = choices(rows, E);
            int32_t* dids = up(ids);
            K::moe_plan(dids, rows, KU, E, dtb, ptr, start, ng, dst, tok, st);
            CK(cudaStreamSynchronize(st));
            const moe::TilePlan tp{ptr, start, ng, dst, tok, rows * KU};
            const basalt::kernels::NativeExpertLayout Lx = basalt::kernels::native_expert_layout(NVFP4, NVFP4, H, F);
            moe::rows_xh(Lx, dx, rows, xh, nullptr, nullptr, 0, st);   // the f16 rows, packed once (x is fixed)
            const int distinct = distinct_of(ids);
            const double gu_mb = (double) distinct * 2 * mat / 1e6, dn_mb = (double) distinct * mat / 1e6;
            const double gu = median_us(reps, nullptr, 0, st, [&] { moe::gate_up_tile(ex, tp, dx, rows, xh, th, st); });
            const double dn = median_us(reps, nullptr, 0, st, [&] { moe::down_tile(ex, tp, th, ty, st); });
            const double layer_mb = (double) E * blob / 1e6;   // the whole layer's expert weights, resident
            std::printf("tile rows %d (pairs %2d, %3d experts): gate_up %7.2f us (%5.1f MB %6.0f GB/s, whole layer %6.0f GB/s)"
                        "  down %7.2f us (%5.1f MB %6.0f GB/s, whole layer %6.0f GB/s)  both %7.2f us\n",
                        rows, rows * KU, distinct, gu, gu_mb, gu_mb / gu * 1e3, layer_mb / gu * 1e3, dn, dn_mb,
                        dn_mb / dn * 1e3, layer_mb / dn * 1e3, gu + dn);
            // the f16 rows alone (the engine's ar path quantizes them by a launch of their own)
            const basalt::kernels::NativeExpertLayout L = basalt::kernels::native_expert_layout(NVFP4, NVFP4, H, F);
            if (basalt::kernels::moe::tile_layout_ok(L)) {
                const double rx = median_us(reps, nullptr, 0, st, [&] { moe::rows_xh(L, dx, rows, xh, nullptr, nullptr, 0, st); });
                std::printf("tile rows %d: rows_xh %7.2f us (%.1f GB/s of %u MB)\n", rows, rx,
                            (double) rows * H * 6 / rx * 1e-3, (unsigned) ((double) rows * H * 6 / 1e6));
            }
            cudaFree(dids);
        }
        // the layer's chain as the engine launches it: the fused router (the BF16 GEMV, its softmax + top-8 and
        // the resident plan in one launch, the f16 rows beside) -> gate_up -> down
        for (const int rows : {1, 8}) {
            const std::vector<uint16_t> w((size_t) E * H, (uint16_t) 0x3c00);
            uint16_t* dw = up(w);
            float* dlog;
            int32_t *dtk, *dres;
            float* dtw;
            uint32_t* dplan;
            unsigned* dctr;
            CK(cudaMalloc(&dlog, (size_t) rows * E * 4));
            CK(cudaMalloc(&dtk, (size_t) rows * KU * 4));
            CK(cudaMalloc(&dtw, (size_t) rows * KU * 4));
            const long long capx = rows * KU;
            const size_t plan_words = (size_t) (((4 + (capx + 1) + 2 * capx) + 1) & ~1ll) + 4 * capx + 8;
            CK(cudaMalloc(&dplan, plan_words * 4));
            CK(cudaMalloc(&dres, (size_t) E * 4));
            CK(cudaMalloc(&dctr, 4));
            std::vector<int32_t> res((size_t) E);
            for (int e = 0; e < E; ++e) res[(size_t) e] = e;
            CK(cudaMemcpy(dres, res.data(), res.size() * 4, cudaMemcpyHostToDevice));
            CK(cudaMemset(dctr, 0, 4));
            K::ResidentPlanArgs pa;
            pa.res = dres; pa.n_expert = E; pa.cache_base = dblobs; pa.blob = (long long) blob;
            pa.plan = (int32_t*) dplan; pa.capx = capx;
            const int32_t* f_start = (const int32_t*) dplan + 4;
            const int32_t* f_dst = f_start + capx + 1;
            const int32_t* f_tok = f_dst + capx;
            const unsigned long long* f_ptr =
                (const unsigned long long*) ((const int32_t*) dplan + (((4 + (capx + 1) + 2 * capx) + 1) & ~1ll));
            const auto chain = [&] {
                K::native_router_gemv(dx, H, dw, dlog, E, nullptr, nullptr, dtk, dtw, xh, rows, H, E, KU, true,
                                      &pa, dctr, st);
                const moe::TilePlan tp{f_ptr, f_start, (const int32_t*) dplan, f_dst, f_tok, rows * KU};
                moe::gate_up_tile(ex, tp, dx, rows, xh, th, st);
                moe::down_tile(ex, tp, th, ty, st);
            };
            const auto router_alone = [&] {
                K::native_router_gemv(dx, H, dw, dlog, E, nullptr, nullptr, dtk, dtw, xh, rows, H, E, KU, true,
                                      &pa, dctr, st);
            };
            chain();
            CK(cudaStreamSynchronize(st));
            const double us = median_us(reps, nullptr, 0, st, chain);
            const double rg = median_us(reps, nullptr, 0, st, router_alone);
            std::printf("layer chain rows %d (fused router %6.2f us + gate_up + down): %7.2f us/layer, x40 = %7.1f us\n",
                        rows, rg, us, 40 * us);
            cudaFree(dw); cudaFree(dlog); cudaFree(dtk); cudaFree(dtw); cudaFree(dplan); cudaFree(dres); cudaFree(dctr);
        }
        cudaFree(xh); cudaFree(th); cudaFree(ty); cudaFree(ptr); cudaFree(start); cudaFree(ng); cudaFree(dst);
        cudaFree(tok); cudaFree(dtb); cudaFree(dblobs); cudaFree(dx);
    }

    // ---- a dense projection: the int8 rows' MMVQ, 2048 -> 2048, one column
    {
        const size_t codes = (size_t) H * H, scales = (size_t) H * 4;
        std::vector<uint8_t> w(codes + scales);
        for (auto& b : w) b = (uint8_t) rng();
        for (int r = 0; r < H; ++r) {
            const float sc = 0.01f * (1 + rng() % 100);
            std::memcpy(&w[codes + (size_t) r * 4], &sc, 4);
        }
        uint8_t* dw = up(w);
        std::vector<float> x(H);
        for (float& v : x) v = nd(rng);
        float* dx = up(x);
        void* xq;
        CK(cudaMalloc(&xq, K::native_q8_1_bytes(H)));
        float* dy;
        CK(cudaMalloc(&dy, (size_t) H * 4));
        K::native_quantize_q8_1(dx, xq, H, 1, st);
        CK(cudaStreamSynchronize(st));
        for (const char* kind : {"cold", "warm"}) {
            const bool cold = kind[0] == 'c';
            const double us = median_us(reps, cold ? flush : nullptr, flush_n, st,
                                        [&] { K::native_i8row_mmvq(dw, xq, dy, H, H, 1, st); });
            const double mb = (double) (codes + scales) / 1e6;
            std::printf("dense int8-row MMVQ %dx%d, 1 column, keys %s: %7.2f us, %.2f MB = %.0f GB/s\n", H, H, kind, us, mb,
                        mb / us * 1e3);
        }
        cudaFree(dw); cudaFree(dx); cudaFree(xq); cudaFree(dy);
    }

    // ---- the QSA block scores (one warp per query and block) at 8K and 1M cells
    {
        const K::QsaShapes S = K::qsa_real_shapes();
        const int ID = (int) S.idx_dim, R = (int) S.idx_block, IQ = (int) S.idx_n_head;
        const int64_t mb1 = kCtx8K / R + 1, mb2 = kCtx1M / R + 1;
        std::vector<float> pooled((size_t) mb2 * ID), dead(ID);
        for (auto& v : pooled) v = nd(rng);
        for (auto& v : dead) v = nd(rng);
        float *dp = up(pooled), *dd = up(dead), *d_sc;
        int32_t* ds;
        CK(cudaMalloc(&ds, (size_t) 8 * K::kStepCount * 4));
        CK(cudaMalloc(&d_sc, (size_t) 8 * mb2 * 4));
        float* dq;
        CK(cudaMalloc(&dq, (size_t) 8 * IQ * ID * 4));
        std::vector<float> q((size_t) 8 * IQ * ID);
        for (auto& v : q) v = nd(rng);
        CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        for (const auto& [ctx, mb] : {std::pair<int64_t, int64_t>{kCtx8K, mb1}, {kCtx1M, mb2}}) {
            for (const int nq : {1, 8}) {
                std::vector<int32_t> steps((size_t) nq * K::kStepCount, 0);
                for (int i = 0; i < nq; ++i) {
                    const int64_t nkv = ctx - nq + i + 1;
                    steps[(size_t) i * K::kStepCount + K::kStepNKv] = (int32_t) nkv;
                    steps[(size_t) i * K::kStepCount + K::kStepNBid] = (int32_t) (nkv / R);
                    steps[(size_t) i * K::kStepCount + K::kStepWidth] = (int) K::qsa_selection_width(nkv, S);
                }
                CK(cudaMemcpyAsync(ds, steps.data(), steps.size() * 4, cudaMemcpyHostToDevice, st));
                const double bytes = (double) (ctx / R) * ID * 4;
                for (const char* kind : {"cold", "warm"}) {
                    const bool cold = kind[0] == 'c';
                    const double us = median_us(reps, cold ? flush : nullptr, flush_n, st,
                                                [&] { K::qsa_block_scores(dp, ID, dd, dq, ds, nq, mb, S, d_sc, st, -1, true); });
                    std::printf("qsa block scores %d rows, %6lld cells (%lld blocks), keys %s: %7.2f us, %.1f MB = %.0f GB/s\n",
                                nq, (long long) ctx, (long long) mb, kind, us, bytes / 1e6, bytes / us / 1e3);
                }
            }
        }
        cudaFree(dp); cudaFree(dd); cudaFree(ds); cudaFree(d_sc); cudaFree(dq);
    }
    std::printf("qwen4exp_layer_bench: done\n");
    return 0;
}
