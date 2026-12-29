// tests/models/qwen4exp/kernels/router_gemv_parity.cpp - native_router_gemv (the router's GEMV, its softmax + top-k
// and its resident plan in one launch, the f16 rows beside) against the two-launch path.
//
//     build/router_gemv_parity
//
// Random activations and BF16 router weights (plus tie groups: identical weight rows, so the logits tie bit for bit
// and the lower expert must win): the logits, the ids, the weights, the plan and the error word against
// bf16_gemv_fp32_mmvf_multi + native_router_multi / native_router_plan, the f16 rows against rows_xh, the extra row
// against bf16_gemv_fp32_mmvf_pair.  Windows of 1, 2, 8 and (planless) 64 rows; one window in five with an expert
// missing from the residency table.
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

constexpr int NIN = 2048;

struct Case {
    int ne, k;
};

}  // namespace

int main() {
    int nd = 0;
    if (cudaGetDeviceCount(&nd) != cudaSuccess || nd < 1) {
        cudaGetLastError();
        std::printf("router_gemv_parity: no CUDA device, skipped\n");
        return 77;
    }
    std::mt19937 rng(20261227);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    cudaStream_t s;
    cudaStreamCreate(&s);

    constexpr int MAXT = 64, MAXE = 512, MAXK = 10;
    const long long capx_max = (long long) MAXT * MAXK;
    const size_t plan_words = (size_t) (((4 + (capx_max + 1) + 2 * capx_max) + 1) & ~1ll) + 4 * capx_max + 8;
    std::vector<float> x((size_t) MAXT * NIN);
    for (float& v : x) v = ndist(rng);
    std::vector<uint16_t> w((size_t) MAXE * NIN);
    for (auto& b : w) b = (uint16_t) (rng() & 0xffff);
    // the tie groups: rows in fours share their bits, so their logits tie and the picks must come out by index
    for (int e = 0; e + 3 < MAXE; e += 8)
        for (int d = 1; d < 4; ++d)
            std::memcpy(&w[(size_t) (e + d) * NIN], &w[(size_t) e * NIN], NIN * 2);
    float* dx;
    uint16_t* dw;
    int32_t *d_res, *dplan0, *dplan1, *di0, *di1;
    float *dl0, *dl1, *dw0, *dw1, *dsh0, *dsh1;
    uint16_t *dxh0, *dxh1;
    uint32_t *de0, *de1;
    unsigned* dctr;
    cudaMalloc(&dx, x.size() * 4);
    cudaMalloc(&dw, w.size() * 2);
    cudaMalloc(&d_res, MAXE * 4);
    cudaMalloc(&dplan0, plan_words * 4);
    cudaMalloc(&dplan1, plan_words * 4);
    cudaMalloc(&di0, (size_t) MAXT * MAXK * 4);
    cudaMalloc(&di1, (size_t) MAXT * MAXK * 4);
    cudaMalloc(&dl0, (size_t) MAXT * MAXE * 4);
    cudaMalloc(&dl1, (size_t) MAXT * MAXE * 4);
    cudaMalloc(&dw0, (size_t) MAXT * MAXK * 4);
    cudaMalloc(&dw1, (size_t) MAXT * MAXK * 4);
    cudaMalloc(&dsh0, (size_t) MAXT * 4);
    cudaMalloc(&dsh1, (size_t) MAXT * 4);
    cudaMalloc(&dxh0, (size_t) MAXT * NIN * 2);
    cudaMalloc(&dxh1, (size_t) MAXT * NIN * 2);
    cudaMalloc(&de0, 4);
    cudaMalloc(&de1, 4);
    cudaMalloc(&dctr, 4);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemset(dctr, 0, 4);
    const uint8_t* base = (const uint8_t*) (uintptr_t) 0x10000000ull;
    const NativeExpertLayout L = native_expert_layout(40, 40, NIN, 512);

    long bad = 0, windows = 0, ties = 0;
    const Case cases[] = {{256, 8}, {512, 10}, {512, 8}, {256, 10}};
    for (int mode = 0; mode < 2; ++mode)
    for (int it = 0; it < 600; ++it) {
        const Case cs = cases[it % 4];
        const int NE = cs.ne, K = cs.k;
        const bool plan_case = it % 7 != 3;   // every seventh window: the planless (router_multi-shaped) call
        int nt = plan_case ? 1 + (int) (rng() % std::min(MAXT, kRouterGemvPlanMax / K))
                           : 1 + (int) (rng() % (MAXT - 1));
        if (it % 3 == 0) nt = 1;   // the single-row path (--exp router_v3) is the hot one
        const bool with_extra = it % 3 == 0;
        const bool with_xh = it % 2 == 0;
        std::vector<int32_t> res((size_t) NE);
        std::iota(res.begin(), res.end(), 0);
        if (it % 5 == 0) res[rng() % NE] = -1;   // an expert not in VRAM: the empty plan, the host is told
        cudaMemcpy(d_res, res.data(), res.size() * 4, cudaMemcpyHostToDevice);
        cudaMemset(dplan0, 0x5a, plan_words * 4);
        cudaMemset(dplan1, 0x5a, plan_words * 4);
        cudaMemset(de0, 0, 4);
        cudaMemset(de1, 0, 4);

        // the old path: the BF16 GEMV, then the router (with resident_plan for the planned shape)
        bf16_gemv_fp32_mmvf_multi(dx, NIN, dw, dl0, NE, NIN, NE, nt, s);
        if (with_extra) bf16_gemv_fp32_mmvf_pair(dx, NIN, dw, dl0, NE, NE, dw, dsh0, 1, 1, NIN, nt, s);
        if (plan_case) {
            native_router_multi(dl0, di0, dw0, nt, NE, K, s, true);
            resident_plan(di0, nt * K, K, d_res, NE, base, nullptr, 4096, dplan0, capx_max, nullptr, 0, s, de0);
            moe::rows_xh(L, dx, nt, dxh0, nullptr, nullptr, 0, s);
        } else {
            native_router_multi(dl0, di0, dw0, nt, NE, K, s, true);
            moe::rows_xh(L, dx, nt, dxh0, nullptr, nullptr, 0, s);
        }
        // the fused path: one launch
        {
            ResidentPlanArgs pa;
            pa.res = d_res; pa.n_expert = NE; pa.cache_base = base; pa.blob = 4096;
            pa.plan = plan_case ? dplan1 : nullptr; pa.capx = capx_max; pa.plan_err = (uint32_t*) de1;
            native_router_gemv(dx, NIN, dw, dl1, NE, with_extra ? dw : nullptr, with_extra ? dsh1 : nullptr,
                               di1, dw1, with_xh ? dxh1 : nullptr, nt, NIN, NE, K, true,
                               plan_case ? &pa : nullptr, dctr, s, mode != 0);
        }
        if (cudaStreamSynchronize(s) != cudaSuccess) { std::printf("router_gemv_parity: CUDA error\n"); return 1; }
        unsigned ctr_after = 1;
        cudaMemcpy(&ctr_after, dctr, 4, cudaMemcpyDeviceToHost);
        std::vector<float> l0((size_t) nt * NE), l1((size_t) nt * NE), w0((size_t) nt * K), w1((size_t) nt * K);
        std::vector<int32_t> i0((size_t) nt * K), i1((size_t) nt * K), p0(plan_words), p1(plan_words);
        cudaMemcpy(l0.data(), dl0, l0.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(l1.data(), dl1, l1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w0.data(), dw0, w0.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(w1.data(), dw1, w1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(i0.data(), di0, i0.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(i1.data(), di1, i1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(p0.data(), dplan0, p0.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(p1.data(), dplan1, p1.size() * 4, cudaMemcpyDeviceToHost);
        uint32_t e0 = 0, e1 = 0;
        cudaMemcpy(&e0, de0, 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(&e1, de1, 4, cudaMemcpyDeviceToHost);
        ++windows;
        const bool logits_same = std::memcmp(l0.data(), l1.data(), l0.size() * 4) == 0;
        const bool picks_same = i0 == i1 && std::memcmp(w0.data(), w1.data(), w0.size() * 4) == 0;
        bool plan_same = true;
        if (plan_case) plan_same = p0 == p1 && e0 == e1;
        bool extra_same = true;
        if (with_extra) {
            std::vector<float> s0((size_t) nt), s1((size_t) nt);
            cudaMemcpy(s0.data(), dsh0, s0.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(s1.data(), dsh1, s1.size() * 4, cudaMemcpyDeviceToHost);
            extra_same = std::memcmp(s0.data(), s1.data(), s0.size() * 4) == 0;
        }
        bool xh_same = true;
        if (with_xh) {
            std::vector<uint16_t> x0((size_t) nt * NIN), x1((size_t) nt * NIN);
            cudaMemcpy(x0.data(), dxh0, x0.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(x1.data(), dxh1, x1.size() * 2, cudaMemcpyDeviceToHost);
            xh_same = x0 == x1;
        }
        bad += !logits_same || !picks_same || !plan_same || !extra_same || !xh_same || ctr_after != 0;
        if (!logits_same || !picks_same || !plan_same || !extra_same || !xh_same)
            std::printf("window mode %d %d: NE %d K %d nt %d plan %d extra %d xh %d -- logits %d picks %d plan %d extra %d xh %d\n",
                        mode, it, NE, K, nt, (int) plan_case, (int) with_extra, (int) with_xh, (int) !logits_same,
                        (int) !picks_same, (int) !plan_same, (int) !extra_same, (int) !xh_same);
        // the tie groups really tie in the logits (so the index rule is what the picks exercise)
        for (int e = 0; e + 3 < NE; e += 8) ties += std::memcmp(&l0[(size_t) e], &l0[(size_t) e + 1], 4 * 3) == 0;
    }
    std::printf("router_gemv_parity: %ld windows (%ld tie groups), %ld mismatches\n", windows, ties, bad);
    return bad == 0 && ties > 0 ? 0 : 1;
}
