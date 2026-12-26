// tests/models/qwen4exp/kernels/qsa_scores_topk_parity.cpp - the fused scores+top-k of a decode window's one query
// (qsa_block_scores_topk) against the two-kernel path it replaces (qsa_block_scores, then qsa_block_topk_ex without a
// block count): the scores and the selected cells must be bitwise identical (GPU, synthetic, no model).
//
// A case is a context under a capacity (max_blocks = capacity / 4 + 2, the dispatch's input): the fused kernel takes
// the call while the capacity fits its block (16,384) and refuses past it - both sides are compared either way, the
// refusal itself checked against the expectation. Five key sets: every pooled row its own (continuous), rows cycled
// from 64 distinct keys (duplicate rows score identically: ties at many levels), every row the same key (all scores
// equal, the rule's ties to the lowest index), rows scaled by their block (rising), and one raised partition of
// 4,096 same-key blocks. The selected cells are also held to the CPU reference on the tie sets.
//
// Usage: qsa_scores_topk_parity --selftest
#include "basalt/models/qwen4exp/kernels/qsa.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}

// The CPU selection: rank blocks by score, prefer the lower ID on ties, cells ascending.
std::vector<int32_t> cpu_cells(const float* scores, int64_t n_kv, int64_t width, int64_t block_size) {
    const int64_t n_blocks = (n_kv + block_size - 1) / block_size;
    std::vector<int32_t> blocks((size_t) n_blocks);
    for (int64_t i = 0; i < n_blocks; ++i) blocks[(size_t) i] = (int32_t) i;
    if (n_kv > width) {
        std::sort(blocks.begin(), blocks.end(), [&](int32_t a, int32_t b) {
            if (scores[a] == scores[b]) return a < b;
            return scores[a] > scores[b];
        });
    }
    std::vector<int32_t> selected;
    selected.reserve((size_t) width);
    for (const int32_t block : blocks) {
        const int64_t first = (int64_t) block * block_size;
        for (int64_t at = first; at < std::min<int64_t>(n_kv, first + block_size) && selected.size() < (size_t) width; ++at)
            selected.push_back((int32_t) at);
        if (selected.size() == (size_t) width) break;
    }
    std::sort(selected.begin(), selected.end());
    return selected;
}

constexpr int kSets = 5;
const char* const set_names[kSets] = {"continuous", "64 keys cycled (ties)", "one key (all equal)", "rising",
                                      "one raised partition"};
constexpr int64_t kFusedGate = 16384;   // qsa_select_fused.cuh's capacity gate, mirrored here for the expectation

bool run_case(int64_t ctx, int64_t capacity) {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = capacity / s.idx_block + 2, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    const int64_t n_kv = ctx, n_bid = n_kv / s.idx_block, width = k::qsa_selection_width(n_kv, s);
    const bool fused_expected = max_blocks <= kFusedGate;
    int32_t step[k::kStepCount] = {(int32_t) (ctx - 1), (int32_t) n_kv, (int32_t) n_bid, (int32_t) width};
    std::mt19937 rng((uint32_t) (ctx * 31 + capacity * 7));
    std::normal_distribution<float> nd(0.f, 1.f);
    // the query and the distinct keys the sets draw from
    std::vector<float> q((size_t) (s.idx_n_head * s.idx_dim));
    for (float& v : q) v = nd(rng);
    const int64_t distinct = 64;
    std::vector<float> keys((size_t) (distinct * s.idx_dim));
    for (float& v : keys) v = nd(rng);
    const std::vector<float> dead_key = [&] {
        std::vector<float> d((size_t) s.idx_dim);
        for (float& v : d) v = nd(rng);
        return d;
    }();
    auto key_set = [&](int set, std::vector<float>& pooled) {
        pooled.assign((size_t) (n_bid * s.idx_dim), 0.f);
        const int64_t mid = n_bid / 2 / 4096 * 4096;   // the raised partition's first block
        for (int64_t b = 0; b < n_bid; ++b) {
            float* row = pooled.data() + (size_t) (b * s.idx_dim);
            switch (set) {
                case 0:
                    for (int j = 0; j < s.idx_dim; ++j) row[j] = nd(rng);
                    break;
                case 1:
                    for (int j = 0; j < s.idx_dim; ++j) row[j] = keys[(size_t) ((b % distinct) * s.idx_dim + j)];
                    break;
                case 2:
                    for (int j = 0; j < s.idx_dim; ++j) row[j] = keys[j];
                    break;
                case 3: {
                    const float g = 1.0f + (float) b / 32.0f;
                    for (int j = 0; j < s.idx_dim; ++j) row[j] = keys[(size_t) ((b % distinct) * s.idx_dim + j)] * g;
                    break;
                }
                default: {
                    const bool raised = b >= mid && b < mid + 4096;
                    for (int j = 0; j < s.idx_dim; ++j)
                        row[j] = keys[(size_t) ((raised ? 3 : (b % distinct)) * s.idx_dim + j)] * (raised ? 8.0f : 1.0f);
                    break;
                }
            }
        }
    };
    float *d_pooled = nullptr, *d_dead = nullptr, *d_q = nullptr, *d_scores_ref = nullptr, *d_scores_new = nullptr;
    int32_t *d_steps = nullptr, *d_ids_ref = nullptr, *d_ids_new = nullptr;
    void* d_part = nullptr;
    ck(cudaMalloc(&d_pooled, (size_t) (n_bid * s.idx_dim) * 4), "malloc pooled");
    ck(cudaMalloc(&d_dead, (size_t) s.idx_dim * 4), "malloc dead");
    ck(cudaMalloc(&d_q, q.size() * 4), "malloc q");
    ck(cudaMalloc(&d_scores_ref, (size_t) max_blocks * 4), "malloc scores ref");
    ck(cudaMalloc(&d_scores_new, (size_t) max_blocks * 4), "malloc scores new");
    ck(cudaMalloc(&d_steps, sizeof(step)), "malloc steps");
    ck(cudaMalloc(&d_ids_ref, (size_t) cap * 4), "malloc ids ref");
    ck(cudaMalloc(&d_ids_new, (size_t) cap * 4), "malloc ids new");
    const uint64_t part_bytes = k::qsa_block_topk_part_scratch_bytes(1, max_blocks);
    if (part_bytes > 0) ck(cudaMalloc(&d_part, part_bytes), "malloc part");
    ck(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice), "upload q");
    ck(cudaMemcpy(d_dead, dead_key.data(), dead_key.size() * 4, cudaMemcpyHostToDevice), "upload dead");
    ck(cudaMemcpy(d_steps, step, sizeof(step), cudaMemcpyHostToDevice), "upload steps");
    std::vector<float> pooled, sc_ref((size_t) max_blocks), sc_new((size_t) max_blocks);
    std::vector<int32_t> ids_ref((size_t) cap, -1), ids_new((size_t) cap, -1);
    bool failed = false;
    for (int set = 0; set < kSets && !failed; ++set) {
        key_set(set, pooled);
        ck(cudaMemcpy(d_pooled, pooled.data(), pooled.size() * 4, cudaMemcpyHostToDevice), "upload pooled");
        ck(cudaMemset(d_ids_ref, 0xff, (size_t) cap * 4), "memset");
        ck(cudaMemset(d_ids_new, 0xff, (size_t) cap * 4), "memset");
        k::qsa_block_scores(d_pooled, s.idx_dim, d_dead, d_q, d_steps, 1, max_blocks, s, d_scores_ref, nullptr);
        k::qsa_block_topk_ex(d_scores_ref, d_steps, 1, max_blocks, cap, s, d_ids_ref, nullptr, -1, d_part, part_bytes);
        const bool took = k::qsa_block_scores_topk(d_pooled, s.idx_dim, d_dead, d_q, d_steps, 1, max_blocks, cap, s,
                                                   d_scores_new, d_ids_new, nullptr);
        if (took != fused_expected) {
            std::fprintf(stderr, "fused took=%d expected=%d: context %lld, capacity %lld (%s)\n", (int) took,
                         (int) fused_expected, (long long) ctx, (long long) capacity, set_names[set]);
            failed = true;
            break;
        }
        if (!took) continue;   // the refusal ran the fallback: the two kernels above are the whole path
        ck(cudaDeviceSynchronize(), "sync");
        ck(cudaMemcpy(sc_ref.data(), d_scores_ref, (size_t) max_blocks * 4, cudaMemcpyDeviceToHost), "down ref scores");
        ck(cudaMemcpy(sc_new.data(), d_scores_new, (size_t) max_blocks * 4, cudaMemcpyDeviceToHost), "down new scores");
        ck(cudaMemcpy(ids_ref.data(), d_ids_ref, (size_t) cap * 4, cudaMemcpyDeviceToHost), "down ref ids");
        ck(cudaMemcpy(ids_new.data(), d_ids_new, (size_t) cap * 4, cudaMemcpyDeviceToHost), "down new ids");
        const bool sc_same = std::memcmp(sc_ref.data(), sc_new.data(), (size_t) (n_bid + 1) * 4) == 0;
        const bool ids_same = std::memcmp(ids_ref.data(), ids_new.data(), (size_t) width * 4) == 0;
        if (!sc_same || !ids_same) {
            std::fprintf(stderr, "MISMATCH (%s): context %lld, capacity %lld: scores %s, ids %s\n", set_names[set],
                         (long long) ctx, (long long) capacity, sc_same ? "same" : "DIFFER",
                         ids_same ? "same" : "DIFFER");
            failed = true;
            break;
        }
        if (set == 0 || set == 1 || set == 2) {   // the CPU rule on the tie sets
            const auto expected = cpu_cells(sc_ref.data(), n_kv, width, s.idx_block);
            if (expected.size() != (size_t) width || !std::equal(expected.begin(), expected.end(), ids_new.begin())) {
                std::fprintf(stderr, "CPU Top-k mismatch (%s): context %lld, capacity %lld\n", set_names[set],
                             (long long) ctx, (long long) capacity);
                failed = true;
                break;
            }
        }
    }
    cudaFree(d_pooled); cudaFree(d_dead); cudaFree(d_q); cudaFree(d_scores_ref); cudaFree(d_scores_new);
    cudaFree(d_steps); cudaFree(d_ids_ref); cudaFree(d_ids_new); cudaFree(d_part);
    if (!failed)
        std::printf("  context %lld under a capacity of %lld (%lld blocks, %lld live): %s\n", (long long) ctx,
                    (long long) capacity, (long long) max_blocks, (long long) (n_bid + 1),
                    fused_expected ? "fused, bitwise identical" : "refused, the two-kernel path");
    return !failed;
}

// nq = 2 is refused outright (the fused kernel is a decode window's single query)
bool refuses_batch() {
    const k::QsaShapes s = k::qsa_real_shapes();
    const int64_t max_blocks = 514, cap = k::qsa_selection_width(k::kTopkMaxCells, s);
    std::vector<float> buf((size_t) (2 * max_blocks), 1.f);
    std::vector<int32_t> steps((size_t) (2 * k::kStepCount), 1);
    float* df = nullptr;
    int32_t* di = nullptr;
    ck(cudaMalloc(&df, buf.size() * 4), "malloc");
    ck(cudaMalloc(&di, (size_t) (2 * cap) * 4), "malloc");
    const bool took = k::qsa_block_scores_topk(df, s.idx_dim, df, df, di, 2, max_blocks, cap, s, df, di, nullptr);
    cudaFree(df); cudaFree(di);
    if (took) std::fprintf(stderr, "the fused kernel took a two-query call\n");
    return !took;
}
}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--selftest") == 0) {
        // {context, capacity}: the context's own capacity at a few sizes (the tail block holding 0..3 cells), a
        // short context under a long capacity on both sides of the fused kernel's gate, and the gate itself
        const int64_t cases[][2] = {{2051, 2051},   {2051, 65528},   {8196, 8196},     {16384, 16384},
                                    {9000, 9000},   {9000, 262144},  {65528, 65528},   {65532, 65532},
                                    {2052, 2052},   {2053, 2053}};
        bool ok = refuses_batch();
        for (const auto& c : cases) ok = run_case(c[0], c[1]) && ok;
        std::printf("%s\n", ok ? "qsa_scores_topk_parity: PASS" : "qsa_scores_topk_parity: FAIL");
        return ok ? 0 : 1;
    }
    std::fprintf(stderr, "usage: qsa_scores_topk_parity --selftest\n");
    return 2;
}
