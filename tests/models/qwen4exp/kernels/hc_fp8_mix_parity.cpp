// tests/models/qwen4exp/kernels/hc_fp8_mix_parity.cpp - the FP8 hyper-connection read (hc_fp8_mix_read) at its 2048-wide
// shape on random E4M3 copies: every token's outputs (R_out, mixed, inject_out) have the same bits at every window
// width 1..8 as in a window of its own, with the block output given as a row and as the routed experts' parts.  Prints
// a checksum of all outputs, so two builds compare by it.
//
//     build/hc_fp8_mix_parity
#include "../../../../src/models/qwen4exp/kernels/hc_fp8_mix_internal.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace K = basalt::kernels;

namespace {
constexpr int H = 2048, S = 4, KT = H * S, R = 256, TM = 17, CK = 3;

template <class V>
V* upload(const std::vector<V>& v) {
    V* d = nullptr;
    cudaMalloc(&d, v.size() * sizeof(V));
    cudaMemcpy(d, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice);
    return d;
}

uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

struct Out {
    std::vector<float> r, mixed, inj;
};
}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool hc_split = false;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--hc_split") == 0) hc_split = true;
    K::hc_fp8_mix_internal::set_hc_split(hc_split);
    std::mt19937 rng(7u);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto codes = [&](size_t n) {
        std::vector<uint8_t> c(n);
        for (auto& b : c) b = (uint8_t) (rng() & 0x7f) % 0x78 | ((rng() & 1) << 7);   // finite E4M3 codes
        return c;
    };
    auto scales = [&](size_t n) {
        std::vector<uint16_t> s(n);
        for (auto& v : s) v = bf16(0.002f + 0.001f * (rng() % 8));
        return s;
    };
    auto floats = [&](size_t n, float sd) {
        std::vector<float> v(n);
        for (auto& x : v) x = nd(rng) * sd;
        return v;
    };
    const std::vector<uint8_t> dc = codes((size_t) R * KT), uc = codes((size_t) KT * R);
    const std::vector<uint16_t> ds = scales(R), us = scales(KT);
    uint8_t *d_dc = upload(dc), *d_uc = upload(uc);
    uint16_t *d_ds = upload(ds), *d_us = upload(us);
    // the registry keys copies by the BF16 matrices' addresses: two distinct tokens
    uint16_t *w_down = nullptr, *w_up = nullptr;
    cudaMalloc(&w_down, 256);
    cudaMalloc(&w_up, 256);
    // Regression check: when device VRAM is too full for the reads' scratch, registration must return false cleanly
    // without aborting, leave the matrix unregistered, and clear the CUDA error state so callers can fall back.
    {
        const size_t scratch_b = (size_t) K::hc_fp8_mix_scratch_bytes();
        size_t free_b = 0, total_b = 0;
        std::vector<void*> held;
        if (scratch_b > 0 && cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > scratch_b) {
            size_t rem = free_b - scratch_b / 2;
            size_t step = rem;
            while (rem >= (16ull << 20) && step >= (16ull << 20)) {
                const size_t ask = std::min(step, rem);
                void* p = nullptr;
                if (cudaMalloc(&p, ask) == cudaSuccess) {
                    held.push_back(p);
                    rem -= ask;
                } else {
                    (void) cudaGetLastError();
                    step = ask / 2;
                }
            }
            void* probe = nullptr;
            if (cudaMalloc(&probe, scratch_b) == cudaSuccess) {
                cudaFree(probe);   // WDDM/UMA can spill allocations to host memory; skip OOM assertion there
            } else {
                (void) cudaGetLastError();
                if (K::hc_fp8_mix_register(w_down, d_dc, d_ds) || K::hc_fp8_mix_has(w_down) ||
                    cudaGetLastError() != cudaSuccess) {
                    for (void* p : held) cudaFree(p);
                    std::printf("hc_fp8_mix_parity: OOM registration guard FAILED\n");
                    return 1;
                }
                std::printf("hc_fp8_mix_parity: OOM registration guard ok\n");
            }
            for (void* p : held) cudaFree(p);
        }
    }
    if (!K::hc_fp8_mix_register(w_down, d_dc, d_ds) || !K::hc_fp8_mix_register(w_up, d_uc, d_us)) {
        std::printf("hc_fp8_mix_parity: registration FAILED\n");
        return 1;
    }
    std::vector<uint16_t> wi((size_t) S * KT);
    for (auto& v : wi) v = bf16(nd(rng) * 0.02f);
    const std::vector<float> Rin = floats((size_t) TM * KT, 1.f), bo = floats((size_t) TM * H, 1.f),
                             parts = floats((size_t) TM * CK * H, 1.f), cw = floats((size_t) TM * CK, 0.5f),
                             sh = floats((size_t) TM * H, 1.f), inj = floats((size_t) TM * S, 1.f);
    std::vector<float> gain(KT);
    for (auto& g : gain) g = 1.f + nd(rng) * 0.1f;
    float *d_R = upload(Rin), *d_bo = upload(bo), *d_parts = upload(parts), *d_cw = upload(cw), *d_sh = upload(sh),
          *d_inj = upload(inj), *d_gain = upload(gain);
    uint16_t* d_wi = upload(wi);
    float *d_Ro = nullptr, *d_mixed = nullptr, *d_io = nullptr;
    cudaMalloc(&d_Ro, (size_t) TM * KT * 4);
    cudaMalloc(&d_mixed, (size_t) TM * H * 4);
    cudaMalloc(&d_io, (size_t) TM * S * 4);

    auto run = [&](int T, int mode, bool inject) {
        K::HcFusedArgs a;
        a.T = T;
        a.n_embd = H;
        a.R = d_R;
        a.R_out = d_Ro;
        a.apply = mode != 0;
        a.bo_prev = mode == 1 ? d_bo : nullptr;
        a.c_parts = mode == 2 ? d_parts : nullptr;
        a.c_w = mode == 2 ? d_cw : nullptr;
        a.c_shared = mode == 2 ? d_sh : nullptr;
        a.c_k = mode == 2 ? CK : 0;
        a.inj_prev = mode != 0 ? d_inj : nullptr;
        a.w_norm = d_gain;
        a.w_down = w_down;
        a.w_up = w_up;
        a.w_inject = inject ? d_wi : nullptr;
        a.inject_out = inject ? d_io : nullptr;
        a.mixed = d_mixed;
        cudaMemset(d_Ro, 0, (size_t) TM * KT * 4);
        cudaMemset(d_mixed, 0, (size_t) TM * H * 4);
        cudaMemset(d_io, 0, (size_t) TM * S * 4);
        if (!K::hc_fp8_mix_read(a, nullptr)) {
            std::printf("hc_fp8_mix_parity: no copy\n");
            std::exit(1);
        }
        cudaDeviceSynchronize();
        Out o;
        o.r.resize((size_t) TM * KT);
        o.mixed.resize((size_t) TM * H);
        o.inj.resize((size_t) TM * S);
        cudaMemcpy(o.r.data(), d_Ro, o.r.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(o.mixed.data(), d_mixed, o.mixed.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(o.inj.data(), d_io, o.inj.size() * 4, cudaMemcpyDeviceToHost);
        return o;
    };
    uint64_t sum = 1469598103934665603ull;
    auto mix = [&](const std::vector<float>& v, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t u;
            std::memcpy(&u, &v[i], 4);
            sum = (sum ^ u) * 1099511628211ull;
        }
    };
    int bad = 0;
    for (int mode = 0; mode < 3; ++mode)
        for (int inject = 0; inject < 2; ++inject) {
            const Out wide = run(TM, mode, inject != 0);
            for (int T = 1; T <= TM; ++T) {
                const Out o = run(T, mode, inject != 0);
                mix(o.r, (size_t) T * KT);
                mix(o.mixed, (size_t) T * H);
                if (inject) mix(o.inj, (size_t) T * S);
                for (int t = 0; t < T; ++t) {
                    bad += std::memcmp(&o.r[(size_t) t * KT], &wide.r[(size_t) t * KT], KT * 4) != 0;
                    bad += std::memcmp(&o.mixed[(size_t) t * H], &wide.mixed[(size_t) t * H], H * 4) != 0;
                    if (inject) bad += std::memcmp(&o.inj[(size_t) t * S], &wide.inj[(size_t) t * S], S * 4) != 0;
                }
            }
        }
    std::printf("hc_fp8_mix_parity: %d window/token mismatches (must be 0), checksum %016llx\n", bad,
                (unsigned long long) sum);
    // Wide-window bitwise invariance (T = 81..256 vs T = 1): covers the wide down_small and grouped_up_wide paths.
    {
        constexpr int WM = 256;
        const int widths[] = {81, 110, 128, 160, 161, 224, 256};
        const std::vector<float> wRin = floats((size_t) WM * KT, 1.f), wbo = floats((size_t) WM * H, 1.f),
                                 wparts = floats((size_t) WM * CK * H, 1.f), wcw = floats((size_t) WM * CK, 0.5f),
                                 wsh = floats((size_t) WM * H, 1.f), winj = floats((size_t) WM * S, 1.f);
        float *wR = upload(wRin), *wB = upload(wbo), *wP = upload(wparts), *wC = upload(wcw), *wS = upload(wsh),
              *wI = upload(winj);
        float *wRo = nullptr, *wMix = nullptr, *wIo = nullptr;
        cudaMalloc(&wRo, (size_t) WM * KT * 4);
        cudaMalloc(&wMix, (size_t) WM * H * 4);
        cudaMalloc(&wIo, (size_t) WM * S * 4);
        auto wargs = [&](int T, int off, int mode, bool inject) {
            K::HcFusedArgs a;
            a.T = T; a.n_embd = H;
            a.R = wR + (size_t) off * KT; a.R_out = wRo + (size_t) off * KT;
            a.apply = mode != 0;
            a.bo_prev = mode == 1 ? wB + (size_t) off * H : nullptr;
            a.c_parts = mode == 2 ? wP + (size_t) off * CK * H : nullptr;
            a.c_w = mode == 2 ? wC + (size_t) off * CK : nullptr;
            a.c_shared = mode == 2 ? wS + (size_t) off * H : nullptr;
            a.c_k = mode == 2 ? CK : 0;
            a.inj_prev = mode != 0 ? wI + (size_t) off * S : nullptr;
            a.w_norm = d_gain; a.w_down = w_down; a.w_up = w_up;
            a.w_inject = inject ? d_wi : nullptr; a.inject_out = inject ? wIo + (size_t) off * S : nullptr;
            a.mixed = wMix + (size_t) off * H;
            return a;
        };
        int wbad = 0;
        for (int mode = 0; mode < 3; ++mode) {
            for (int inject = 0; inject < 2; ++inject) {
                cudaMemset(wRo, 0xaa, (size_t) WM * KT * 4);
                cudaMemset(wMix, 0xaa, (size_t) WM * H * 4);
                cudaMemset(wIo, 0xaa, (size_t) WM * S * 4);
                for (int t = 0; t < WM; ++t) {
                    if (!K::hc_fp8_mix_read(wargs(1, t, mode, inject != 0), nullptr)) {
                        std::printf("hc_fp8_mix_parity: wide T=1 refused\n");
                        std::exit(1);
                    }
                }
                cudaDeviceSynchronize();
                std::vector<float> rR((size_t) WM * KT), rM((size_t) WM * H), rI((size_t) WM * S);
                cudaMemcpy(rR.data(), wRo, rR.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(rM.data(), wMix, rM.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(rI.data(), wIo, rI.size() * 4, cudaMemcpyDeviceToHost);
                std::vector<float> tR(rR.size()), tM(rM.size()), tI(rI.size());
                for (int W : widths) {
                    cudaMemset(wRo, 0x55, (size_t) WM * KT * 4);
                    cudaMemset(wMix, 0x55, (size_t) WM * H * 4);
                    cudaMemset(wIo, 0x55, (size_t) WM * S * 4);
                    if (!K::hc_fp8_mix_read(wargs(W, 0, mode, inject != 0), nullptr)) {
                        std::printf("hc_fp8_mix_parity: wide T=%d refused\n", W);
                        std::exit(1);
                    }
                    cudaDeviceSynchronize();
                    cudaMemcpy(tR.data(), wRo, (size_t) W * KT * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tM.data(), wMix, (size_t) W * H * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tI.data(), wIo, (size_t) W * S * 4, cudaMemcpyDeviceToHost);
                    wbad += std::memcmp(tR.data(), rR.data(), (size_t) W * KT * 4) != 0;
                    wbad += std::memcmp(tM.data(), rM.data(), (size_t) W * H * 4) != 0;
                    if (inject) wbad += std::memcmp(tI.data(), rI.data(), (size_t) W * S * 4) != 0;
                }
            }
        }
        std::printf("hc_fp8_mix_parity: wide T=81..256 vs T=1: %d mismatches (must be 0)\n", wbad);
        bad += wbad;
        // Fused q8_1 output parity vs native_quantize_q8_1(mixed, ...) across grouped_up_kernel and grouped_up_wide_kernel.
        {
            constexpr size_t kXqRow = (size_t) (H / 32) * 36;
            const int qwidths[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 80, 81, 160, 256};
            uint8_t *d_xq = nullptr, *d_xq_ref = nullptr;
            cudaMalloc(&d_xq, (size_t) (WM + 1) * kXqRow);
            cudaMalloc(&d_xq_ref, (size_t) WM * kXqRow);
            cudaStream_t st = nullptr;
            cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
            std::vector<uint8_t> got_xq((size_t) (WM + 1) * kXqRow), ref_xq((size_t) WM * kXqRow);
            int qbad = 0;
            for (int W : qwidths) {
                cudaMemsetAsync(d_xq, 0x5a, (size_t) (W + 1) * kXqRow, st);
                cudaMemsetAsync(d_xq_ref, 0xa5, (size_t) W * kXqRow, st);
                K::HcFusedArgs a = wargs(W, 0, 2, true);
                a.xq = d_xq;
                if (!K::hc_fp8_mix_read(a, st)) {
                    std::printf("hc_fp8_mix_parity: xq T=%d refused\n", W);
                    std::exit(1);
                }
                K::native_quantize_q8_1(a.mixed, d_xq_ref, H, W, st);
                cudaStreamSynchronize(st);
                cudaMemcpy(got_xq.data(), d_xq, (size_t) (W + 1) * kXqRow, cudaMemcpyDeviceToHost);
                cudaMemcpy(ref_xq.data(), d_xq_ref, (size_t) W * kXqRow, cudaMemcpyDeviceToHost);
                if (std::memcmp(got_xq.data(), ref_xq.data(), (size_t) W * kXqRow) != 0) ++qbad;
                for (size_t i = (size_t) W * kXqRow; i < (size_t) (W + 1) * kXqRow; ++i)
                    if (got_xq[i] != 0x5a) { ++qbad; break; }
            }
            std::printf("hc_fp8_mix_parity: fused xq T=1..9,15..256 vs native_quantize_q8_1: %d mismatches (must be 0)\n", qbad);
            bad += qbad;
            // Simultaneous fused xq + tap_bf16 output parity across stream, encoded, and wide paths.
            {
                const int64_t tap_ld = 5 * H, tap_slot = 2;
                uint16_t* wTap = nullptr;
                cudaMalloc(&wTap, (size_t) WM * tap_ld * sizeof(uint16_t));
                std::vector<uint16_t> tap_host((size_t) WM * tap_ld);
                std::vector<float> tM((size_t) WM * H);
                int both_bad = 0;
                for (int W : qwidths) {
                    cudaMemsetAsync(d_xq, 0x5a, (size_t) (W + 1) * kXqRow, st);
                    cudaMemsetAsync(d_xq_ref, 0xa5, (size_t) W * kXqRow, st);
                    cudaMemsetAsync(wTap, 0xbe, (size_t) W * tap_ld * sizeof(uint16_t), st);
                    K::HcFusedArgs a = wargs(W, 0, 2, true);
                    a.xq = d_xq;
                    a.tap_bf16 = wTap + tap_slot * H;
                    a.tap_ld = tap_ld;
                    if (!K::hc_fp8_mix_read(a, st)) {
                        std::printf("hc_fp8_mix_parity: xq+tap_bf16 T=%d refused\n", W);
                        std::exit(1);
                    }
                    K::native_quantize_q8_1(a.mixed, d_xq_ref, H, W, st);
                    cudaStreamSynchronize(st);
                    cudaMemcpy(got_xq.data(), d_xq, (size_t) (W + 1) * kXqRow, cudaMemcpyDeviceToHost);
                    cudaMemcpy(ref_xq.data(), d_xq_ref, (size_t) W * kXqRow, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tM.data(), a.mixed, (size_t) W * H * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tap_host.data(), wTap, (size_t) W * tap_ld * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                    if (std::memcmp(got_xq.data(), ref_xq.data(), (size_t) W * kXqRow) != 0) ++both_bad;
                    for (size_t i = (size_t) W * kXqRow; i < (size_t) (W + 1) * kXqRow; ++i)
                        if (got_xq[i] != 0x5a) { ++both_bad; break; }
                    for (int t = 0; t < W; ++t) {
                        const uint16_t* row = tap_host.data() + (size_t) t * tap_ld;
                        for (int d = 0; d < H; ++d)
                            both_bad += row[tap_slot * H + d] != bf16(tM[(size_t) t * H + d]);
                        for (int sl = 0; sl < 5; ++sl) {
                            if (sl == tap_slot) continue;
                            for (int d = 0; d < H; ++d) both_bad += row[sl * H + d] != 0xbebe;
                        }
                    }
                }
                std::printf("hc_fp8_mix_parity: simultaneous xq+tap_bf16: %d mismatches (must be 0)\n", both_bad);
                bad += both_bad;
                cudaFree(wTap);
            }
            cudaStreamDestroy(st);
            cudaFree(d_xq);
            cudaFree(d_xq_ref);
        }
        // Compact and full MMA tiles, including the 8/9 dispatch boundary and BF16 tap epilogue.
        const int mid_widths[] = {2, 7, 8, 9, 15, 16, 17, 32, 64, 80};
        const int64_t tap_ld = 5 * H, tap_slot = 2;
        uint16_t* wTap = nullptr;
        cudaMalloc(&wTap, (size_t) WM * tap_ld * sizeof(uint16_t));
        std::vector<uint16_t> tap_host((size_t) WM * tap_ld);
        int tbad = 0;
        for (int mode = 0; mode < 3; ++mode) {
            for (int inject = 0; inject < 2; ++inject) {
                cudaMemset(wRo, 0xaa, (size_t) WM * KT * 4);
                cudaMemset(wMix, 0xaa, (size_t) WM * H * 4);
                cudaMemset(wIo, 0xaa, (size_t) WM * S * 4);
                for (int t = 0; t < 80; ++t) {
                    if (!K::hc_fp8_mix_read(wargs(1, t, mode, inject != 0), nullptr)) {
                        std::printf("hc_fp8_mix_parity: mid T=1 refused\n");
                        std::exit(1);
                    }
                }
                cudaDeviceSynchronize();
                std::vector<float> rR((size_t) 80 * KT), rM((size_t) 80 * H), rI((size_t) 80 * S);
                cudaMemcpy(rR.data(), wRo, rR.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(rM.data(), wMix, rM.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(rI.data(), wIo, rI.size() * 4, cudaMemcpyDeviceToHost);
                std::vector<float> tR(rR.size()), tM(rM.size()), tI(rI.size());
                for (int W : mid_widths) {
                    cudaMemset(wRo, 0x55, (size_t) WM * KT * 4);
                    cudaMemset(wMix, 0x55, (size_t) WM * H * 4);
                    cudaMemset(wIo, 0x55, (size_t) WM * S * 4);
                    cudaMemset(wTap, 0xbe, (size_t) W * tap_ld * sizeof(uint16_t));
                    K::HcFusedArgs a = wargs(W, 0, mode, inject != 0);
                    a.tap_bf16 = wTap + tap_slot * H;
                    a.tap_ld = tap_ld;
                    if (!K::hc_fp8_mix_read(a, nullptr)) {
                        std::printf("hc_fp8_mix_parity: mid T=%d refused\n", W);
                        std::exit(1);
                    }
                    cudaDeviceSynchronize();
                    cudaMemcpy(tR.data(), wRo, (size_t) W * KT * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tM.data(), wMix, (size_t) W * H * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tI.data(), wIo, (size_t) W * S * 4, cudaMemcpyDeviceToHost);
                    cudaMemcpy(tap_host.data(), wTap, (size_t) W * tap_ld * sizeof(uint16_t), cudaMemcpyDeviceToHost);
                    tbad += std::memcmp(tR.data(), rR.data(), (size_t) W * KT * 4) != 0;
                    tbad += std::memcmp(tM.data(), rM.data(), (size_t) W * H * 4) != 0;
                    if (inject) tbad += std::memcmp(tI.data(), rI.data(), (size_t) W * S * 4) != 0;
                    for (int t = 0; t < W; ++t) {
                        const uint16_t* row = tap_host.data() + (size_t) t * tap_ld;
                        for (int d = 0; d < H; ++d)
                            tbad += row[tap_slot * H + d] != bf16(tM[(size_t) t * H + d]);
                        for (int sl = 0; sl < 5; ++sl) {
                            if (sl == tap_slot) continue;
                            for (int d = 0; d < H; ++d) tbad += row[sl * H + d] != 0xbebe;
                        }
                    }
                }
            }
        }
        std::printf("hc_fp8_mix_parity: mid T=2..80 + tap_bf16: %d mismatches (must be 0)\n", tbad);
        bad += tbad;
        cudaFree(wTap);
        for (float* p : {wR, wB, wP, wC, wS, wI, wRo, wMix, wIo}) cudaFree(p);
    }
    // post_combine_v2: the fused-q8 stream read (T=1) against the current chain, bitwise, and its timing.
    {
        constexpr size_t kXqRow = (size_t) (H / 32) * 36;
        float *pR = nullptr, *pM = nullptr, *pI = nullptr;
        uint8_t *pXq = nullptr, *pXqRef = nullptr;
        uint16_t* pTap = nullptr;
        cudaStream_t pst = nullptr;
        cudaStreamCreateWithFlags(&pst, cudaStreamNonBlocking);
        cudaMalloc(&pR, (size_t) KT * 4);
        cudaMalloc(&pM, (size_t) H * 4);
        cudaMalloc(&pI, (size_t) S * 4);
        cudaMalloc(&pXq, kXqRow);
        cudaMalloc(&pXqRef, kXqRow);
        cudaMalloc(&pTap, (size_t) 5 * H * 2);
        auto make = [&](int mode, bool inject, bool fused, float* Rout) {
            K::HcFusedArgs a;
            a.T = 1; a.n_embd = H;
            a.R = d_R; a.R_out = Rout;
            a.apply = mode != 0;
            a.bo_prev = mode == 1 ? d_bo : nullptr;
            a.c_parts = mode == 2 ? d_parts : nullptr;
            a.c_w = mode == 2 ? d_cw : nullptr;
            a.c_shared = mode == 2 ? d_sh : nullptr;
            a.c_k = mode == 2 ? CK : 0;
            a.inj_prev = mode != 0 ? d_inj : nullptr;
            a.w_norm = d_gain; a.w_down = w_down; a.w_up = w_up;
            a.w_inject = inject ? d_wi : nullptr;
            a.inject_out = inject ? pI : nullptr;
            a.mixed = pM;
            a.xq = pXq;
            a.tap_bf16 = pTap; a.tap_ld = 5 * H;
            a.post_combine_v2 = fused;
            return a;
        };
        int pbad = 0;
        for (int mode = 0; mode < 3; ++mode)
            for (int inject = 0; inject < 2; ++inject) {
                std::vector<float> oR(KT), oM(H), oI(S), nR(KT), nM(H), nI(S);
                std::vector<uint8_t> oXq(kXqRow), nXq(kXqRow), refXq(kXqRow);
                std::vector<uint16_t> oTap((size_t) 5 * H), nTap((size_t) 5 * H);
                cudaMemset(pR, 0, (size_t) KT * 4);
                cudaMemset(pM, 0, (size_t) H * 4);
                cudaMemset(pI, 0, (size_t) S * 4);
                cudaMemset(pXq, 0x5a, kXqRow);
                cudaMemset(pTap, 0xbe, (size_t) 5 * H * 2);
                cudaDeviceSynchronize();
                K::HcFusedArgs a = make(mode, inject != 0, false, pR);
                if (!K::hc_fp8_mix_read(a, pst)) return 1;
                if (cudaStreamSynchronize(pst) != cudaSuccess) return 1;
                cudaMemcpy(oR.data(), pR, oR.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(oM.data(), pM, oM.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(oI.data(), pI, oI.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(oXq.data(), pXq, kXqRow, cudaMemcpyDeviceToHost);
                cudaMemcpy(oTap.data(), pTap, oTap.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemset(pR, 0x11, (size_t) KT * 4);
                cudaMemset(pM, 0x22, (size_t) H * 4);
                cudaMemset(pI, 0x33, (size_t) S * 4);
                cudaMemset(pXq, 0x5a, kXqRow);
                cudaMemset(pTap, 0xbe, (size_t) 5 * H * 2);
                cudaDeviceSynchronize();
                a = make(mode, inject != 0, true, pR);
                if (!K::hc_fp8_mix_read(a, pst)) return 1;
                if (cudaStreamSynchronize(pst) != cudaSuccess) return 1;
                cudaMemcpy(nR.data(), pR, nR.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(nM.data(), pM, nM.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(nI.data(), pI, nI.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(nXq.data(), pXq, kXqRow, cudaMemcpyDeviceToHost);
                cudaMemcpy(nTap.data(), pTap, nTap.size() * 2, cudaMemcpyDeviceToHost);
                cudaMemset(pXqRef, 0xa5, kXqRow);
                K::native_quantize_q8_1(pM, pXqRef, H, 1, pst);
                cudaStreamSynchronize(pst);
                cudaMemcpy(refXq.data(), pXqRef, kXqRow, cudaMemcpyDeviceToHost);
                pbad += std::memcmp(oR.data(), nR.data(), oR.size() * 4) != 0;
                pbad += std::memcmp(oM.data(), nM.data(), oM.size() * 4) != 0;
                if (inject) pbad += std::memcmp(oI.data(), nI.data(), oI.size() * 4) != 0;
                pbad += std::memcmp(oXq.data(), nXq.data(), kXqRow) != 0;
                pbad += std::memcmp(refXq.data(), nXq.data(), kXqRow) != 0;
                pbad += std::memcmp(oTap.data(), nTap.data(), oTap.size() * 2) != 0;
            }
        {
            // in-place R (the engine's decode path)
            std::vector<float> Rin2 = floats((size_t) KT, 1.f), oR(KT), nR(KT);
            cudaMemcpy(d_R, Rin2.data(), Rin2.size() * 4, cudaMemcpyHostToDevice);
            cudaDeviceSynchronize();
            K::HcFusedArgs a = make(1, true, false, d_R);
            if (!K::hc_fp8_mix_read(a, pst)) return 1;
            cudaStreamSynchronize(pst);
            cudaMemcpy(oR.data(), d_R, oR.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(d_R, Rin2.data(), Rin2.size() * 4, cudaMemcpyHostToDevice);
            cudaDeviceSynchronize();
            a = make(1, true, true, d_R);
            if (!K::hc_fp8_mix_read(a, pst)) return 1;
            cudaStreamSynchronize(pst);
            cudaMemcpy(nR.data(), d_R, nR.size() * 4, cudaMemcpyDeviceToHost);
            pbad += std::memcmp(oR.data(), nR.data(), oR.size() * 4) != 0;
        }
        std::printf("hc_fp8_mix_parity: post_combine_v2 T=1 vs current chain: %d mismatches (must be 0)\n", pbad);
        bad += pbad;
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        auto bench = [&](bool fused) {
            K::HcFusedArgs a = make(1, true, fused, pR);
            for (int i = 0; i < 50; ++i) K::hc_fp8_mix_read(a, pst);
            cudaStreamSynchronize(pst);
            float best = 1e9f;
            for (int r = 0; r < 5; ++r) {
                cudaEventRecord(e0, pst);
                for (int i = 0; i < 200; ++i) K::hc_fp8_mix_read(a, pst);
                cudaEventRecord(e1, pst);
                cudaEventSynchronize(e1);
                float ms = 0;
                cudaEventElapsedTime(&ms, e0, e1);
                if (ms < best) best = ms;
            }
            return best * 1000.0f / 200.0f;
        };
        auto graphtime = [&](bool fused, int iters) {
            K::HcFusedArgs a = make(1, true, fused, pR);
            if (iters < 0) a.xq = nullptr;
            cudaGraph_t gr = nullptr;
            cudaStreamBeginCapture(pst, cudaStreamCaptureModeThreadLocal);
            for (int i = 0; i < 50; ++i)
                if (!K::hc_fp8_mix_read(a, pst)) std::exit(1);
            cudaStreamEndCapture(pst, &gr);
            cudaGraphExec_t ge = nullptr;
            if (cudaGraphInstantiate(&ge, gr, 0) != cudaSuccess) {
                cudaGetLastError();
                return -1.0f;
            }
            cudaGraphLaunch(ge, pst);
            cudaStreamSynchronize(pst);
            cudaEventRecord(e0, pst);
            for (int r = 0; r < 20; ++r) cudaGraphLaunch(ge, pst);
            cudaEventRecord(e1, pst);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            cudaGraphDestroy(gr);
            cudaGraphExecDestroy(ge);
            return ms * 1000.0f / (20.0f * 50.0f);
        };
        const float told = bench(false), tnew = bench(true);
        const float gold = graphtime(false, 0), gnew = graphtime(true, 0);
        const float tnoq = graphtime(false, -1);
        std::printf("hc_fp8_mix_parity: post_combine_v2 stream read T=1: old %.2f us, fused %.2f us (%.2fx)\n", told,
                    tnew, told / tnew);
        std::printf("hc_fp8_mix_parity: post_combine_v2 graph T=1: old %.2f us, fused %.2f us (%.2fx), no-xq %.2f us\n",
                    gold, gnew, gold / gnew, tnoq);
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        cudaStreamDestroy(pst);
        for (void* p : {(void*) pR, (void*) pM, (void*) pI, (void*) pXq, (void*) pXqRef, (void*) pTap})
            cudaFree(p);
    }
    // --exp hc_split=1 vs the default chain at T=1: every output, R_out out of place and in place, mixed, inject_out,
    // the q8_1 row and the BF16 tap, full bytes, from different poison on the two sides.
    {
        constexpr size_t kXqRow = (size_t) (H / 32) * 36;
        constexpr int64_t kTapLd = 5 * H, kTapSlot = 2;
        float *pRw = nullptr, *pRo = nullptr, *pM = nullptr, *pI = nullptr;
        uint8_t* pXq = nullptr;
        uint16_t* pTap = nullptr;
        cudaMalloc(&pRw, (size_t) KT * 4);
        cudaMalloc(&pRo, (size_t) KT * 4);
        cudaMalloc(&pM, (size_t) H * 4);
        cudaMalloc(&pI, (size_t) S * 4);
        cudaMalloc(&pXq, kXqRow);
        cudaMalloc(&pTap, (size_t) kTapLd * 2);
        cudaStream_t sst = nullptr;
        cudaStreamCreateWithFlags(&sst, cudaStreamNonBlocking);
        struct SplitOut {
            std::vector<float> r, m, i;
            std::vector<uint8_t> xq;
            std::vector<uint16_t> tap;
        };
        auto split_run = [&](int mode, bool inject, bool in_place, bool fused, bool split) {
            K::hc_fp8_mix_internal::set_hc_split(split);
            const uint8_t poison = split ? 0x3c : 0xc3;
            cudaMemset(pRo, poison, (size_t) KT * 4);
            cudaMemset(pM, poison, (size_t) H * 4);
            cudaMemset(pI, poison, (size_t) S * 4);
            cudaMemset(pXq, poison, kXqRow);
            if (in_place)
                cudaMemcpy(pRw, d_R, (size_t) KT * 4, cudaMemcpyDeviceToDevice);
            else
                cudaMemset(pRw, poison, (size_t) KT * 4);
            cudaMemset(pTap, 0, (size_t) kTapLd * 2);
            cudaMemset(pTap + kTapSlot * H, poison, (size_t) H * 2);
            cudaDeviceSynchronize();
            K::HcFusedArgs a;
            a.T = 1;
            a.n_embd = H;
            a.R = in_place ? pRw : d_R;
            a.R_out = in_place ? pRw : pRo;
            a.apply = mode != 0;
            a.bo_prev = mode == 1 ? d_bo : nullptr;
            a.c_parts = mode == 2 ? d_parts : nullptr;
            a.c_w = mode == 2 ? d_cw : nullptr;
            a.c_shared = mode == 2 ? d_sh : nullptr;
            a.c_k = mode == 2 ? CK : 0;
            a.inj_prev = mode != 0 ? d_inj : nullptr;
            a.w_norm = d_gain;
            a.w_down = w_down;
            a.w_up = w_up;
            a.w_inject = inject ? d_wi : nullptr;
            a.inject_out = inject ? pI : nullptr;
            a.mixed = pM;
            a.xq = pXq;
            a.tap_bf16 = pTap + kTapSlot * H;
            a.tap_ld = kTapLd;
            a.post_combine_v2 = fused;
            if (!K::hc_fp8_mix_read(a, sst)) std::exit(1);
            cudaStreamSynchronize(sst);
            SplitOut o;
            o.r.resize(KT);
            o.m.resize(H);
            o.i.resize(S);
            o.xq.resize(kXqRow);
            o.tap.resize((size_t) kTapLd);
            cudaMemcpy(o.r.data(), in_place ? pRw : pRo, o.r.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(o.m.data(), pM, o.m.size() * 4, cudaMemcpyDeviceToHost);
            if (inject) cudaMemcpy(o.i.data(), pI, o.i.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(o.xq.data(), pXq, o.xq.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(o.tap.data(), pTap, o.tap.size() * 2, cudaMemcpyDeviceToHost);
            return o;
        };
        int sb = 0, combos = 0;
        for (int mode = 0; mode < 3; ++mode)
            for (int inject = 0; inject < 2; ++inject)
                for (int in_place = 0; in_place < 2; ++in_place)
                    for (int fused = 0; fused < 2; ++fused) {
                        ++combos;
                        const SplitOut a = split_run(mode, inject != 0, in_place != 0, fused != 0, false);
                        const SplitOut b = split_run(mode, inject != 0, in_place != 0, fused != 0, true);
                        int bad_combo = 0;
                        bad_combo += std::memcmp(a.r.data(), b.r.data(), a.r.size() * 4) != 0;
                        bad_combo += std::memcmp(a.m.data(), b.m.data(), a.m.size() * 4) != 0;
                        if (inject && std::memcmp(a.i.data(), b.i.data(), a.i.size() * 4) != 0) ++bad_combo;
                        bad_combo += std::memcmp(a.xq.data(), b.xq.data(), a.xq.size()) != 0;
                        bad_combo += std::memcmp(a.tap.data(), b.tap.data(), a.tap.size() * 2) != 0;
                        if (bad_combo != 0) {
                            std::printf("hc_fp8_mix_parity: hc_split mismatch mode %d inject %d in_place %d fused %d\n",
                                        mode, inject, in_place, fused);
                            ++sb;
                        }
                    }
        std::printf("hc_fp8_mix_parity: hc_split on vs off T=1 (%d mode/inject/in-place/fused cases, R_out/mixed/"
                    "inject_out/xq/tap full-byte): %d mismatching cases (must be 0)\n", combos, sb);
        bad += sb;
        cudaStreamDestroy(sst);
        cudaFree(pRw);
        cudaFree(pRo);
        cudaFree(pM);
        cudaFree(pI);
        cudaFree(pXq);
        cudaFree(pTap);
        K::hc_fp8_mix_internal::set_hc_split(hc_split);
    }
    return bad == 0 ? 0 : 1;
}
