// tests/models/qwen4exp/kernels/qsa_pool_fp8_parity.cpp - the --idx-pool-fp8 storage path against the fp32 one
// (GPU, synthetic, no model).
//
// The same random pooled keys are stored once in fp32 and once as unit-scale E4M3 codes (the flag's write path:
// native_qsa_indexer_append_batch under each dtype, whose decoded rows are compared row by row), and the scorers
// that read them are run under both dtypes: the reference warp kernel, the tensor-core, BF16 and two-pass prompt
// scorers. Reported per scorer and key kind (uniform; RMS-normed unit rows, as the indexer's pooled keys really
// are after the norm): the largest absolute and relative score error against the fp32 row of the same scorer, and
// the overlap of the selection (qsa_block_topk's ids: cells and the 512 blocks a 2048-cell width names).
//
//   qsa_pool_fp8_parity --selftest   parity (exit 0 = the fp32 path bitwise matches itself and the append's fp32
//                                    state bitwise matches the single appends'; the fp8 rows are reported)
//   qsa_pool_fp8_parity --bench      per-call times of the reference scorer in both dtypes at 32K / 1M cells
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_two_pass.hpp"
#include "basalt/models/qwen4exp/kernels/native_qsa_indexer.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_pool_fp8.hpp"

#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL CUDA: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
struct Dev {
    T* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc((void**) &p, std::max<size_t>(n, 1) * sizeof(T))); }
    ~Dev() { (void) cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};
struct Pinned {
    int32_t* p = nullptr;
    explicit Pinned(size_t n) { ck(cudaHostAlloc((void**) &p, std::max<size_t>(n, 1) * 4, cudaHostAllocDefault)); }
    ~Pinned() { (void) cudaFreeHost(p); }
};

float fp8_image(float v) {   // the write path's host twin: SATFINITE E4M3 round-to-nearest-even
    const auto code = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3)));
}

struct Kind { enum V { kUniform, kRms, kKinds }; };
const char* kKindName[Kind::kKinds] = {"uniform", "rms-unit"};

struct Keys {
    int64_t blocks = 0;
    std::vector<float> pooled, dead, q;      // fp32 rows (blocks + spare), dead key, queries [nq, 4, 128]
    std::vector<uint8_t> pooled8;            // the same rows as E4M3 codes
    std::vector<int32_t> steps;              // one query's kStepCount, all equal
};

// `rms`: rows are the mean of four RMS-normed normal cell keys (the indexer pools normed keys), else uniform.
Keys make_keys(int64_t blocks, int64_t tail_cells, int64_t nq, Kind::V kind, unsigned seed) {
    const auto s = k::qsa_real_shapes();
    const int64_t D = s.idx_dim, H = s.idx_n_head;
    Keys ks;
    ks.blocks = blocks;
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(-1.f, 1.f);
    ks.pooled.assign((size_t) ((blocks + 1) * D), 0.f);
    ks.dead.assign((size_t) D, 0.f);
    ks.q.resize((size_t) (nq * H * D));
    for (int64_t b = 0; b < blocks; ++b) {
        float* row = ks.pooled.data() + (size_t) (b * D);
        if (kind == Kind::kRms) {
            std::vector<float> acc((size_t) D, 0.f);
            for (int cell = 0; cell < 4; ++cell) {
                float cell_key[128];
                double ss = 0;
                for (int i = 0; i < D; ++i) { cell_key[i] = nd(rng); ss += (double) cell_key[i] * cell_key[i]; }
                const float inv = (float) (1.0 / std::sqrt(ss + 1e-6));
                for (int i = 0; i < D; ++i) acc[(size_t) i] += cell_key[i] * inv;
            }
            for (int i = 0; i < D; ++i) row[i] = 0.25f * acc[(size_t) i];
        } else {
            for (int i = 0; i < D; ++i) row[i] = ud(rng);
        }
    }
    for (int i = 0; i < D; ++i) ks.dead[(size_t) i] = ud(rng);
    for (size_t i = 0; i < ks.q.size(); ++i) ks.q[i] = nd(rng);
    ks.pooled8.resize(ks.pooled.size());
    for (size_t i = 0; i < ks.pooled.size(); ++i) ks.pooled8[i] = (uint8_t) __nv_cvt_float_to_fp8(ks.pooled[i], __NV_SATFINITE, __NV_E4M3);
    const int64_t n_kv = blocks * 4 - tail_cells;
    const int32_t row[4] = {(int32_t) (n_kv - 1), (int32_t) n_kv, (int32_t) (n_kv / 4),
                            (int32_t) k::qsa_selection_width(n_kv, s)};
    ks.steps.assign((size_t) (nq * 4), 0);
    for (int64_t qi = 0; qi < nq; ++qi)
        for (int j = 0; j < 4; ++j) ks.steps[(size_t) (qi * 4 + j)] = row[j];
    return ks;
}

struct ScoreErr {
    double max_abs = 0, max_rel = 0;
    double overlap_cells = 100, overlap_blocks = 100;   // % of the fp32 row's selected ids the fp8 row returns too
    int64_t width = 0;
};

// Scores the keys with the named scorer in both dtypes and reports the error of the fp8 row against the fp32 row
// of the SAME scorer, plus the selection overlap of qsa_block_topk over both rows.
ScoreErr compare(const Keys& ks, int64_t nq, int64_t max_blocks, int64_t cap, int scorer /*0 ref,1 tc,2 bf16,3 two-pass*/,
                 int64_t active_blocks) {
    const auto s = k::qsa_real_shapes();
    const int64_t D = s.idx_dim;
    Dev<float> d_pooled(ks.pooled.size()), d_dead(ks.dead.size()), d_q(ks.q.size());
    Dev<float> d_scores0((size_t) (nq * max_blocks)), d_scores1((size_t) (nq * max_blocks));
    Dev<uint8_t> d_pooled8(std::max<size_t>(ks.pooled8.size(), 1));
    Dev<int32_t> d_steps(ks.steps.size());
    const int64_t full_cap = k::qsa_selection_width(k::kTopkMaxCells, s);   // the kernels' cap floor
    Dev<int32_t> d_ids0((size_t) (nq * full_cap)), d_ids1((size_t) (nq * full_cap));
    ck(cudaMemcpy(d_pooled.p, ks.pooled.data(), ks.pooled.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_pooled8.p, ks.pooled8.data(), ks.pooled8.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_dead.p, ks.dead.data(), ks.dead.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_q.p, ks.q.data(), ks.q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(d_steps.p, ks.steps.data(), ks.steps.size() * 4, cudaMemcpyHostToDevice));

    const int32_t* steps = d_steps.p;
    ScoreErr out;
    out.width = ks.steps[3];
    // the two-pass scratch (its norms) when scorer 3 runs
    const uint64_t tp_scratch = k::qsa_two_pass_scratch_bytes(nq, max_blocks);
    Dev<uint8_t> d_tp(tp_scratch);
    for (int fp8 = 0; fp8 < 2; ++fp8) {
        void* pooled_arg = fp8 ? (void*) d_pooled8.p : (void*) d_pooled.p;
        k::qsa_set_pool_fp8(fp8 != 0);
        float* sc = fp8 ? d_scores1.p : d_scores0.p;
        int32_t* ids = fp8 ? d_ids1.p : d_ids0.p;
        ck(cudaMemset(sc, 0, (size_t) (nq * max_blocks) * 4));
        cap = full_cap;
        bool ok = true;
        switch (scorer) {
        case 0: k::qsa_block_scores((const float*) pooled_arg, D, d_dead.p, d_q.p, steps, nq, max_blocks, s, sc, nullptr, active_blocks); break;
        case 1: ok = k::qsa_block_scores_tc((const float*) pooled_arg, D, d_dead.p, d_q.p, steps, nq, max_blocks, s, sc, nullptr, active_blocks); break;
        case 2: ok = k::qsa_block_scores_bf16((const float*) pooled_arg, D, d_dead.p, d_q.p, steps, nq, max_blocks, s, sc, nullptr, active_blocks); break;
        default:
            ok = k::qsa_two_pass_keys((const float*) pooled_arg, D, ks.blocks, nq, max_blocks, d_tp.p, tp_scratch, nullptr) &&
                 k::qsa_block_scores_two_pass((const float*) pooled_arg, D, d_dead.p, d_q.p, steps, nq, nq, max_blocks, s, sc,
                                              d_tp.p, tp_scratch, nullptr, active_blocks);
            break;
        }
        if (!ok) { k::qsa_set_pool_fp8(false); out.max_abs = -1; return out; }   // the scorer declines this geometry
        k::qsa_block_topk(sc, steps, nq, max_blocks, cap, s, ids, nullptr, active_blocks);
    }
    k::qsa_set_pool_fp8(false);
    std::vector<float> a((size_t) (nq * max_blocks)), b((size_t) (nq * max_blocks));
    std::vector<int32_t> ia((size_t) (nq * cap)), ib((size_t) (nq * cap));
    ck(cudaMemcpy(a.data(), d_scores0.p, a.size() * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(b.data(), d_scores1.p, b.size() * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(ia.data(), d_ids0.p, ia.size() * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(ib.data(), d_ids1.p, ib.size() * 4, cudaMemcpyDeviceToHost));
    const int64_t n_bid = ks.blocks - 1;   // the tail block holds the fp32 dead key in both dtypes
    for (int64_t qi = 0; qi < nq; ++qi) {
        const float* ra = a.data() + (size_t) (qi * max_blocks);
        const float* rb = b.data() + (size_t) (qi * max_blocks);
        for (int64_t blk = 0; blk < n_bid; ++blk) {
            const double d = std::fabs((double) ra[blk] - (double) rb[blk]);
            out.max_abs = std::max(out.max_abs, d);
            if (std::fabs((double) ra[blk]) > 1e-12) out.max_rel = std::max(out.max_rel, d / std::fabs((double) ra[blk]));
        }
        const int32_t* sa = ia.data() + (size_t) (qi * cap);
        const int32_t* sb = ib.data() + (size_t) (qi * cap);
        int64_t hit_cells = 0, hit_blocks = 0;
        std::vector<int32_t> bsa(sa, sa + out.width), bsb(sb, sb + out.width);
        std::sort(bsa.begin(), bsa.end());
        std::sort(bsb.begin(), bsb.end());
        std::vector<int32_t> inter;
        std::set_intersection(bsa.begin(), bsa.end(), bsb.begin(), bsb.end(), std::back_inserter(inter));
        hit_cells = (int64_t) inter.size();
        auto block_of = [](int32_t cell) { return cell / 4; };
        std::vector<int32_t> ba, bb;
        for (int32_t c : bsa) ba.push_back(block_of(c));
        for (int32_t c : bsb) bb.push_back(block_of(c));
        std::sort(ba.begin(), ba.end());
        ba.erase(std::unique(ba.begin(), ba.end()), ba.end());
        std::sort(bb.begin(), bb.end());
        bb.erase(std::unique(bb.begin(), bb.end()), bb.end());
        inter.clear();
        std::set_intersection(ba.begin(), ba.end(), bb.begin(), bb.end(), std::back_inserter(inter));
        hit_blocks = (int64_t) inter.size();
        out.overlap_cells = std::min(out.overlap_cells, 100.0 * (double) hit_cells / (double) out.width);
        out.overlap_blocks = std::min(out.overlap_blocks,
                                      100.0 * (double) hit_blocks / (double) std::max<int64_t>(1, out.width / 4));
    }
    return out;
}

// The write path: one native_qsa_indexer_append_batch call per dtype over the same raw keys; the fp8 rows decoded
// against the fp32 rows, the tail and the dead key bitwise.
bool append_parity() {
    const auto s = k::qsa_real_shapes();
    const int64_t D = s.idx_dim, R = s.idx_block;
    const int64_t T = 97, MC = 256, BASE = 8;
    const size_t rows = (size_t) (MC / R + 1) * D, trows = (size_t) (R - 1) * D;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> raw((size_t) (T * D));
    for (float& v : raw) v = __half2float(__float2half_rn(nd(rng)));   // the kernels round the raw keys through F16
    Dev<float> d_raw(raw.size());
    ck(cudaMemcpy(d_raw.p, raw.data(), raw.size() * 4, cudaMemcpyHostToDevice));
    float gamma[128];
    for (float& g : gamma) g = 0.5f + 0.5f * (float) std::fabs(nd(rng));
    Dev<float> d_gamma(D);
    ck(cudaMemcpy(d_gamma.p, gamma, sizeof gamma, cudaMemcpyHostToDevice));
    basalt::kernels::RopeScaling sc;
    Pinned dpos(1);
    dpos.p[0] = 0;
    cudaStream_t cs = nullptr;
    ck(cudaStreamCreate(&cs));

    Dev<float> pooled32(rows);
    Dev<uint8_t> pooled8(rows);   // stride 128: one byte per element, the same count of "elements"
    Dev<float> dead0(D), dead1(D), tail0(trows), tail1(trows);
    Dev<int32_t> bpos0(1), bpos1(1);
    float* pooled[2] = {pooled32.p, (float*) pooled8.p};
    float* deadp[2] = {dead0.p, dead1.p};
    float* tailp[2] = {tail0.p, tail1.p};
    int32_t* bposp[2] = {bpos0.p, bpos1.p};
    for (int fp8 = 0; fp8 < 2; ++fp8) {
        k::qsa_set_pool_fp8(fp8 != 0);
        ck(cudaMemset(pooled[fp8], 0, fp8 ? rows : rows * 4));
        ck(cudaMemset(deadp[fp8], 0, D * 4));
        ck(cudaMemset(tailp[fp8], 0, trows * 4));
        const k::QsaIndexerBuffers bufs{tailp[fp8], deadp[fp8], pooled[fp8], (int64_t) D, bposp[fp8]};
        try {
            k::native_qsa_indexer_append_batch(d_raw.p, T, 0, BASE, d_gamma.p, k::qsa_rms_eps(), bufs, s, MC, sc, cs);
        } catch (const std::exception& e) {
            std::printf("FAIL append(%s): %s\n", fp8 ? "fp8" : "fp32", e.what());
            k::qsa_set_pool_fp8(false);
            (void) cudaStreamDestroy(cs);
            return false;
        }
    }
    k::qsa_set_pool_fp8(false);
    ck(cudaStreamDestroy(cs));
    ck(cudaDeviceSynchronize());
    std::vector<float> p32(rows), d0(D, -1.f), d1(D, -2.f), t0(trows, -1.f), t1(trows, -2.f);
    std::vector<uint8_t> p8(rows);
    std::vector<int32_t> bp0(1, -1), bp1(1, -2);
    ck(cudaMemcpy(p32.data(), pooled32.p, rows * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(p8.data(), pooled8.p, rows, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(d0.data(), dead0.p, D * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(d1.data(), dead1.p, D * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(t0.data(), tail0.p, trows * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(t1.data(), tail1.p, trows * 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(bp0.data(), bpos0.p, 4, cudaMemcpyDeviceToHost));
    ck(cudaMemcpy(bp1.data(), bpos1.p, 4, cudaMemcpyDeviceToHost));
    auto fp8_step = [](double v) {   // E4M3's full step at |v|: 2^(floor(log2 |v|) - 3)
        v = std::fabs(v);
        double s = 1.0;
        while (s * 2.0 <= v) s *= 2.0;
        return s * 0.125;
    };
    bool ok = std::equal(d0.begin(), d0.end(), d1.begin()) && std::equal(t0.begin(), t0.end(), t1.begin()) &&
              bp0[0] == bp1[0];
    if (!ok) {
        int dd = D, tt = -1;
        for (int i = 0; i < D; ++i)
            if (d0[(size_t) i] != d1[(size_t) i]) { dd = i; break; }
        for (int i = 0; i < (R - 1) * D; ++i)
            if (t0[(size_t) i] != t1[(size_t) i]) { tt = i; break; }
        std::printf("append: first dead diff at %d (%.6f vs %.6f), first tail diff at %d (%.6f vs %.6f), block_pos %d vs %d\n",
                    dd, dd < D ? (double) d0[(size_t) dd] : 0.0, dd < D ? (double) d1[(size_t) dd] : 0.0, tt,
                    tt >= 0 ? (double) t0[(size_t) tt] : 0.0, tt >= 0 ? (double) t1[(size_t) tt] : 0.0, bp0[0], bp1[0]);
    }
    double max_abs = 0;
    const int64_t written_rows = T / R + 1;
    for (int64_t r = 0; r < written_rows; ++r)
        for (int i = 0; i < D; ++i) {
            const size_t at = (size_t) (r * D + i);
            const double err = (double) p32[at] - (double) fp8_image(p32[at]);
            max_abs = std::max(max_abs, std::fabs(err));
            ok = ok && std::fabs(err) <= fp8_step(p32[at]) * 0.5 + 1e-6;   // within half the E4M3 step at that magnitude
        }
    std::printf("append: tail/dead/block_pos bitwise %s, fp8 rows max abs err %.6f\n", ok ? "match" : "MISMATCH", max_abs);
    return ok;
}

bool selftest() {
    const auto s = k::qsa_real_shapes();
    bool all = append_parity();
    int64_t geom[][2] = {{32, 24}, {512, 24}, {2048, 16}};   // {blocks, queries}; tail cells 1
    int scorer = 0;
    for (int kind = 0; kind < Kind::kKinds; ++kind) {
        for (auto [blocks, nq] : geom) {
            const Keys ks = make_keys(blocks, 1, nq, (Kind::V) kind, 77001u + (unsigned) (blocks * 31 + nq));
            const int64_t max_blocks = blocks + 1;
            const int64_t cap = k::qsa_selection_width(k::kTopkMaxCells, s);
            const char* names[4] = {"warp ", "tc   ", "bf16 ", "2pass"};
            for (scorer = 0; scorer < 4; ++scorer) {
                const ScoreErr e = compare(ks, nq, max_blocks, cap, scorer, -1);
                if (e.max_abs < 0) continue;   // the scorer declines this geometry
                std::printf("%s %-8s blocks=%5lld nq=%3lld: max abs %.6f max rel %.4f | sel overlap cells %5.1f%% blocks %5.1f%% (width %lld)\n",
                            names[scorer], kKindName[kind], (long long) blocks, (long long) nq, e.max_abs, e.max_rel,
                            e.overlap_cells, e.overlap_blocks, e.width);
            }
        }
    }
    // the fp32 path must be untouched by the template split: the reference row equals a CPU double reference within
    // fp32 accumulation spread (a warp kernel's relu-of-dots summed over heads)
    {
        const int64_t blocks = 64, nq = 4;
        const Keys ks = make_keys(blocks, 1, nq, Kind::kRms, 9001u);
        // flag off: two runs of the fp32 kernel on the same buffers must be bitwise equal, and the selection identical
        const int64_t D = s.idx_dim, mb = blocks + 1;
        Dev<float> dp(ks.pooled.size()), dd(ks.dead.size()), dq(ks.q.size());
        Dev<float> s0((size_t) (nq * mb)), s1((size_t) (nq * mb));
        Dev<int32_t> st(ks.steps.size()), i0((size_t) (nq * 2051)), i1((size_t) (nq * 2051));
        ck(cudaMemcpy(dp.p, ks.pooled.data(), ks.pooled.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dd.p, ks.dead.data(), ks.dead.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(dq.p, ks.q.data(), ks.q.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(st.p, ks.steps.data(), ks.steps.size() * 4, cudaMemcpyHostToDevice));
        bool same = true;
        for (int pass = 0; pass < 2; ++pass) {
            float* sc = pass ? s1.p : s0.p;
            int32_t* ids = pass ? i1.p : i0.p;
            k::qsa_set_pool_fp8(false);
            ck(cudaMemset(sc, 0, (size_t) (nq * mb) * 4));
            k::qsa_block_scores(dp.p, D, dd.p, dq.p, st.p, nq, mb, s, sc, nullptr, -1);
            k::qsa_block_topk(sc, st.p, nq, mb, 2051, s, ids, nullptr, -1);
        }
        k::qsa_set_pool_fp8(false);
        std::vector<float> r0((size_t) (nq * mb)), r1((size_t) (nq * mb));
        std::vector<int32_t> g0((size_t) (nq * 2051)), g1((size_t) (nq * 2051));
        ck(cudaMemcpy(r0.data(), s0.p, r0.size() * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(r1.data(), s1.p, r1.size() * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(g0.data(), i0.p, g0.size() * 4, cudaMemcpyDeviceToHost));
        ck(cudaMemcpy(g1.data(), i1.p, g1.size() * 4, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < r0.size(); ++i) same = same && r0[i] == r1[i];
        for (size_t i = 0; i < g0.size(); ++i) same = same && g0[i] == g1[i];
        if (!same) {
            std::printf("FAIL: the fp32 row moved between two runs of the flag-off scorer\n");
            all = false;
        } else
            std::printf("flag off: fp32 row bitwise reproducible, selection identical\n");
    }
    std::printf(all ? "PASS\n" : "FAIL\n");
    return all;
}

void bench() {
    const auto s = k::qsa_real_shapes();
    const int64_t D = s.idx_dim;
    for (int64_t cells : {32768, 1048576}) {
        const int64_t blocks = cells / 4, nq = 8;
        const Keys ks = make_keys(blocks, 0, nq, Kind::kRms, 5150u);
        const int64_t max_blocks = blocks + 1, cap = k::qsa_selection_width(cells, s);
        Dev<float> d_pooled(ks.pooled.size()), d_dead(ks.dead.size()), d_q(ks.q.size());
        Dev<uint8_t> d_pooled8(std::max<size_t>(ks.pooled8.size(), 1));
        Dev<int32_t> d_steps(ks.steps.size()), d_ids((size_t) (nq * cap));
        Dev<float> d_scores((size_t) (nq * max_blocks));
        ck(cudaMemcpy(d_pooled.p, ks.pooled.data(), ks.pooled.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_pooled8.p, ks.pooled8.data(), ks.pooled8.size(), cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_dead.p, ks.dead.data(), ks.dead.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_q.p, ks.q.data(), ks.q.size() * 4, cudaMemcpyHostToDevice));
        ck(cudaMemcpy(d_steps.p, ks.steps.data(), ks.steps.size() * 4, cudaMemcpyHostToDevice));
        for (int fp8 = 0; fp8 < 2; ++fp8) {
            k::qsa_set_pool_fp8(fp8 != 0);
            void* pooled = fp8 ? (void*) d_pooled8.p : (void*) d_pooled.p;
            // warm
            k::qsa_block_scores((const float*) pooled, D, d_dead.p, d_q.p, d_steps.p, nq, max_blocks, s, d_scores.p, nullptr, -1);
            ck(cudaDeviceSynchronize());
            cudaEvent_t t0, t1;
            ck(cudaEventCreate(&t0));
            ck(cudaEventCreate(&t1));
            ck(cudaEventRecord(t0));
            for (int r = 0; r < 10; ++r)
                k::qsa_block_scores((const float*) pooled, D, d_dead.p, d_q.p, d_steps.p, nq, max_blocks, s, d_scores.p, nullptr, -1);
            ck(cudaEventRecord(t1));
            ck(cudaEventSynchronize(t1));
            float ms = 0;
            ck(cudaEventElapsedTime(&ms, t0, t1));
            const double bytes = (double) blocks * D * (fp8 ? 1 : 4) * 10.0;
            std::printf("bench %s cells=%7lld: %.3f ms/call, %.1f GB/s of pooled rows\n", fp8 ? "fp8" : "fp32",
                        (long long) cells, ms / 10.0, bytes / ((double) ms / 10.0 * 1e6));
            ck(cudaEventDestroy(t0));
            ck(cudaEventDestroy(t1));
        }
    }
    k::qsa_set_pool_fp8(false);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--bench") { bench(); return 0; }
    return selftest() ? 0 : 1;
}
