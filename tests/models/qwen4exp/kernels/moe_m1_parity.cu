// tests/models/qwen4exp/kernels/moe_m1_parity.cu - the bare M_e=1 NVFP4 expert path (--exp moe_m1_a16, moe_m1_dp4a.cuh)
// must reproduce the production tile path bitwise: per-entry h (f16 words), per-entry y (fp32 rows, indexed by plan
// slot), and the combined row against the engine combine (native_moe_combine: fmul.rn.ftz then fma.rn.ftz chain in
// slot order) over the tile path's per-entry rows.  Synthetic random blobs, several x rows, two slot permutations and
// two router-weight sets (GPU, no model).
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/moe_ffn.hpp"
#include "basalt/models/qwen4exp/kernels/native_moe.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using basalt::kernels::moe::Experts;
using basalt::kernels::moe::TilePlan;
namespace moe = basalt::kernels::moe;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA ERR %d %s\n", __LINE__, cudaGetErrorString(e_)); exit(2); } } while (0)

constexpr int kHidden = 2048, kFf = 512, kExp = 8;
constexpr size_t kBlobBytes = 1769488, kTailOff = 1769472;

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static uint32_t rnd32() {
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return (uint32_t) rng_state;
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    // synthetic blobs: random bytes, sane FP32 tail scales
    std::vector<std::vector<uint8_t>> blob_h(kExp, std::vector<uint8_t>(kBlobBytes));
    for (int e = 0; e < kExp; ++e) {
        uint32_t* w = reinterpret_cast<uint32_t*>(blob_h[(size_t) e].data());
        for (size_t i = 0; i < kTailOff / 4; ++i) w[i] = rnd32();
        // modest UE4M3 sub-block scales (0.25, 0.375, 0.5, 0.75) so the synthetic products stay finite in f16
        for (size_t off = 0; off < kTailOff; off += 36) {
            uint8_t* const b = blob_h[(size_t) e].data() + off;
            b[0] = 0x28; b[1] = 0x2c; b[2] = 0x30; b[3] = 0x34;
        }
        const float tail[4] = {0.0007f * (e + 1), 0.0005f * (e + 1), 0.0011f * (e + 1), 0.0f};
        std::memcpy(blob_h[(size_t) e].data() + kTailOff, tail, sizeof tail);
    }
    std::vector<float*> d_blob(kExp);
    for (int e = 0; e < kExp; ++e) {
        CK(cudaMalloc((void**) &d_blob[(size_t) e], kBlobBytes));
        CK(cudaMemcpy(d_blob[(size_t) e], blob_h[(size_t) e].data(), kBlobBytes, cudaMemcpyHostToDevice));
    }
    const int xrows = 3;
    std::vector<float> x_h((size_t) xrows * kHidden);
    for (size_t i = 0; i < x_h.size(); ++i)
        x_h[i] = (float) ((int32_t) rnd32() % 2001 - 1000) * 0.003f;
    float* d_x; CK(cudaMalloc((void**) &d_x, x_h.size() * 4));
    CK(cudaMemcpy(d_x, x_h.data(), x_h.size() * 4, cudaMemcpyHostToDevice));
    uint16_t *d_xh, *d_h16, *d_hq;
    CK(cudaMalloc((void**) &d_xh, kHidden * 2));
    CK(cudaMalloc((void**) &d_h16, (size_t) kExp * kFf * 2));
    CK(cudaMalloc((void**) &d_hq, (size_t) kExp * kFf * 2));
    float *d_y, *d_dbg, *d_out, *d_w, *d_shared, *d_bo_ref, *d_bo_m1, *d_bo_sh;
    CK(cudaMalloc((void**) &d_y, (size_t) kExp * kHidden * 4));
    CK(cudaMalloc((void**) &d_dbg, (size_t) kExp * kHidden * 4));
    CK(cudaMalloc((void**) &d_out, kHidden * 4));
    CK(cudaMalloc((void**) &d_w, 16 * 4));
    CK(cudaMalloc((void**) &d_shared, kHidden * 4));
    CK(cudaMalloc((void**) &d_bo_ref, kHidden * 4));
    CK(cudaMalloc((void**) &d_bo_m1, kHidden * 4));
    CK(cudaMalloc((void**) &d_bo_sh, kHidden * 4));
    unsigned long long* d_ptr; CK(cudaMalloc((void**) &d_ptr, 16 * 8));
    int32_t *d_start, *d_ng, *d_dst, *d_tok;
    CK(cudaMalloc((void**) &d_start, 16 * 4));
    CK(cudaMalloc((void**) &d_ng, 4));
    CK(cudaMalloc((void**) &d_dst, 16 * 4));
    CK(cudaMalloc((void**) &d_tok, 16 * 4));
    {
        std::vector<float> sh(kHidden);
        for (int i = 0; i < kHidden; ++i) sh[(size_t) i] = (float) ((int32_t) rnd32() % 2001 - 1000) * 0.001f;
        CK(cudaMemcpy(d_shared, sh.data(), kHidden * 4, cudaMemcpyHostToDevice));
    }
    moe::m1_init();
    const float* d_ones = moe::m1_weight_ones();
    cudaStream_t s = nullptr;
    CK(cudaStreamCreate(&s));

    Experts ex{};
    ex.base = nullptr;
    ex.blob = kBlobBytes;
    ex.n_expert = 256;
    ex.hidden = kHidden;
    ex.ff = kFf;
    ex.type = 40;
    basalt::kernels::NativeExpertLayout L{};
    L.gu_type = 40; L.d_type = 40; L.up_type = 40;
    L.n_embd = kHidden; L.n_ff = kFf;
    L.gu_row = L.up_row = (size_t) kHidden / 64 * 36;
    L.d_row = (size_t) kFf / 64 * 36;
    L.up_off = (size_t) kFf * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) kHidden * L.d_row + 16;

    const int32_t dst_perms[2][kExp] = {{0, 1, 2, 3, 4, 5, 6, 7}, {3, 0, 7, 2, 5, 1, 6, 4}};
    const float wsets[2][kExp] = {{0.310f, 0.110f, 0.070f, 0.230f, 0.050f, 0.130f, 0.030f, 0.070f},
                                  {0.05f, 0.20f, 0.10f, 0.15f, 0.08f, 0.12f, 0.19f, 0.11f}};
    std::vector<uint16_t> h16_t((size_t) kExp * kFf), h16_m((size_t) kExp * kFf);
    std::vector<float> y_t((size_t) kExp * kHidden), y_m((size_t) kExp * kHidden), out_m(kHidden), bo_r(kHidden),
        bo_m(kHidden), bo_sh(kHidden), out_a(kHidden);
    long long diffs = 0;
    int cases = 0;
    for (int xr = 0; xr < xrows; ++xr) {
        for (int pi = 0; pi < 2; ++pi) {
            for (int wi = 0; wi < 2; ++wi) {
                std::vector<unsigned long long> ptr(kExp);
                std::vector<int32_t> start(kExp + 1), dst(kExp), tok(kExp);
                for (int g = 0; g < kExp; ++g) {
                    ptr[(size_t) g] = (unsigned long long) d_blob[(size_t) g];
                    start[(size_t) g] = g;
                    dst[(size_t) g] = dst_perms[pi][g];
                    tok[(size_t) g] = 0;
                }
                start[kExp] = kExp;
                const int32_t ng = kExp;
                CK(cudaMemcpy(d_ptr, ptr.data(), 8 * kExp, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_start, start.data(), 4 * (kExp + 1), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_ng, &ng, 4, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_dst, dst.data(), 4 * kExp, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_tok, tok.data(), 4 * kExp, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_w, wsets[wi], sizeof wsets[wi], cudaMemcpyHostToDevice));
                const float* d_xr = d_x + (size_t) xr * kHidden;
                TilePlan tp{d_ptr, d_start, d_ng, d_dst, d_tok, kExp};

                moe::rows_xh(L, d_xr, 1, d_xh, nullptr, nullptr, 0, s);
                moe::gate_up_tile(ex, tp, d_xr, 1, d_xh, d_h16, s);
                moe::down_tile(ex, tp, d_h16, d_y, s);
                CK(cudaStreamSynchronize(s));
                CK(cudaMemsetAsync(d_dbg, 0, (size_t) kExp * kHidden * 4, s));
                // half the cases hand the kernel the already packed xh row (the router's path), half pack from x
                const uint16_t* const xh_arg = (xr & 1) ? d_xh : nullptr;
                moe::gate_up_down_m1_dp4a_dbg(ex, tp, d_xr, d_hq, d_w, d_out, d_dbg, s, xh_arg, nullptr);
                basalt::kernels::native_moe_combine(d_y, d_w, d_shared, d_bo_ref, kHidden, kExp, s);
                // mode A (combine adds shared): out without shared + engine combine k=1 with shared
                basalt::kernels::native_moe_combine(d_out, d_ones, d_shared, d_bo_m1, kHidden, 1, s);
                // mode B (down adds shared): out with shared + engine combine k=1 with shared=nullptr
                // keep mode A's out row for the no-shared check before mode B overwrites d_out
                CK(cudaStreamSynchronize(s));
                CK(cudaMemcpy(out_a.data(), d_out, kHidden * 4, cudaMemcpyDeviceToHost));
                moe::gate_up_down_m1_dp4a_dbg(ex, tp, d_xr, d_hq, d_w, d_out, d_dbg, s, xh_arg, d_shared);
                basalt::kernels::native_moe_combine(d_out, d_ones, nullptr, d_bo_sh, kHidden, 1, s);
                CK(cudaStreamSynchronize(s));

                CK(cudaMemcpy(h16_t.data(), d_h16, h16_t.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h16_m.data(), d_hq, h16_m.size() * 2, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(y_t.data(), d_y, y_t.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(y_m.data(), d_dbg, y_m.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(out_m.data(), d_out, kHidden * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(bo_r.data(), d_bo_ref, kHidden * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(bo_m.data(), d_bo_m1, kHidden * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(bo_sh.data(), d_bo_sh, kHidden * 4, cudaMemcpyDeviceToHost));

                int hd = 0, yd = 0;
                for (size_t i = 0; i < h16_t.size(); ++i) if (h16_t[i] != h16_m[i]) ++hd;
                for (int g = 0; g < kExp; ++g) {
                    const int slot = dst[(size_t) g];
                    for (int n = 0; n < kHidden; ++n) {
                        uint32_t a, b;
                        std::memcpy(&a, &y_t[(size_t) slot * kHidden + n], 4);
                        std::memcpy(&b, &y_m[(size_t) slot * kHidden + n], 4);
                        if (a != b) ++yd;
                    }
                }
                // m1's row 0 must equal the engine combine over the tile rows without shared, and with shared (k=1+ones)
                float* d_bo_nosh; CK(cudaMalloc((void**) &d_bo_nosh, kHidden * 4));
                basalt::kernels::native_moe_combine(d_y, d_w, nullptr, d_bo_nosh, kHidden, kExp, s);
                CK(cudaStreamSynchronize(s));
                std::vector<float> nosh(kHidden);
                CK(cudaMemcpy(nosh.data(), d_bo_nosh, kHidden * 4, cudaMemcpyDeviceToHost));
                CK(cudaFree(d_bo_nosh));
                int od2 = 0, bdd = 0, bsh = 0;
                for (int n = 0; n < kHidden; ++n) {
                    uint32_t a, b;
                    std::memcpy(&a, &out_a[(size_t) n], 4);
                    std::memcpy(&b, &nosh[(size_t) n], 4);
                    if (a != b) ++od2;
                    std::memcpy(&a, &bo_m[(size_t) n], 4);
                    std::memcpy(&b, &bo_r[(size_t) n], 4);
                    if (a != b) ++bdd;
                    std::memcpy(&a, &bo_sh[(size_t) n], 4);
                    if (a != b) ++bsh;
                }
                if (cases == 0 && !(std::isfinite(out_m[0]) && std::isfinite(y_m[0]) && std::isfinite(nosh[0]))) {
                    printf("FAIL: non-finite outputs on case 0\n");
                    ++diffs;
                }
                ++cases;
                if (hd || yd || od2 || bdd || bsh) {
                    printf("FAIL case xr=%d perm=%d wset=%d: h16 %d, y %d, combine(no shared) %d, combine(shared) %d, down-shared %d\n",
                           xr, pi, wi, hd, yd, od2, bdd, bsh);
                    diffs += hd + yd + od2 + bdd + bsh;
                }
            }
        }
    }
    printf("moe_m1_parity: %d cases, total differing elements %lld -> %s\n", cases, diffs, diffs == 0 ? "PASS" : "FAIL");
    return diffs == 0 ? 0 : 1;
}
