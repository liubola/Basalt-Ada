// include/basalt/models/qwen4exp/kernels/pruned_head.hpp - the pruned int8 output head (seppia PrunedHead port).
//
// Ported from seppia 0.7.0, src/kernels/head/pruned_unembed.cu, adapted for basalt:
//   Seppia, Copyright (c) 2026 ScrapeGraphAI Inc. Licensed under the Business Source License 1.1
//   (third_party/seppia/LICENSE). Modifications: the index is built from the pack's int8 head rows and
//   scales; the query reads basalt's W8A8 int8 activation plane (w8a8_quantize); exact row recomputation
//   runs over basalt's i8p bit-plane rows with the same epilogue as i8p_head; the threshold, the seed
//   pool, the survivor lists and the dense fallback are decided on the device so the kernel chain can be
//   captured in a verify-window graph.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {

/// The supported geometry: the pack's int8 head (2048 values a row, whole 32-row superblocks).
bool pruned_head_supported(int n_in, int rows);
/// Device bytes of the pruned index (planes + metadata + mu); 0 when unsupported.
std::size_t pruned_head_index_bytes(int rows, int n_in);
/// Device bytes of the query scratch (per-window state, estimates, survivor lists).
std::size_t pruned_head_scratch_bytes(int rows, int n_in);
/// Builds the index in `index` (already allocated) from the raw int8 head rows `codes` [rows][n_in] and
/// their FP32 row scales `scales` [rows], as loaded from head_i8, before i8p_pack rewrites the rows.
/// Launches on `stream`; the caller synchronizes before i8p_pack.
void pruned_head_build(void* index, const void* codes, const float* scales, int rows, int n_in, void* stream);
/// One verify-window head query: filters the vocabulary by the seppia 4-plane bound scaled by `c` and
/// recomputes the surviving rows exactly with the int8 rows. Writes `y` [ncols][n_out] so the sampler's
/// top-k (the request's keep length, read from *keep on the device) is the exact head's; all other entries
/// hold a placeholder strictly below every exact value. *keep == 0 recomputes every row exactly (dense).
/// `index`/`scratch` come from pruned_head_build / pruned_head_scratch_bytes; `i8_planes` is the packed
/// i8p head (i8p_head's layout) and `x_key` the w8a8 quantized activation key.
void pruned_head_query(const void* index, void* scratch, const void* i8_planes, int n_in, int n_out,
                       const void* x_key, int ncols, float* y, const int* keep, float c, void* stream);

}  // namespace basalt::kernels
