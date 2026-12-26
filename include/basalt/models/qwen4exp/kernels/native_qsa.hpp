#pragma once

#include "basalt/kernels/rope_scaling.hpp"

namespace basalt::kernels {

// Pinned single-token CUDA F32 arithmetic from llama.cpp
// 3cf03257f219afbe7334045ff7c6a06ac68c627d. No allocation or synchronization;
// both functions require a nonnull caller-owned stream and four-byte alignment.
// Positive dimensions with n_cols*n_rows (or head_dim*n_head) <= INT_MAX.
// Finite inputs and finite intermediate sums/products are caller preconditions.

// Contiguous input/output [n_cols,n_rows], gamma[n_cols] broadcast over rows.
// Each row has independent RMS statistics. Exact output==input is supported;
// otherwise all three spans must be disjoint. Epsilon must be finite and >= 0;
// epsilon==0 additionally requires a nonzero sum of squares in every row.
// Pinned 256-thread (width<1024) or 1024-thread XOR reduction, (scale*x)*gamma.
void native_qsa_rms_norm_weighted(const float* input, const float* gamma, float* output,
                                  int n_cols, int n_rows, float epsilon, void* stream);

// The same RMS norm and RoPE in one launch: norm<BlockSize>'s per-row reduction and native_rope_apply's
// rotation on each row, the same expressions and the same order of operations. Width 128/256, rotation 64,
// at most 65535 rows; exact output==input is supported; positions stay outside the row buffers.
void native_qsa_rms_norm_rope(const float* input, const float* gamma, float* output,
                              int n_cols, int n_rows, float epsilon, int n_rot,
                              const RopeScaling& scaling, const int* positions, void* stream);

// attn/output [head_dim,n_head]; q_full [2*head_dim,n_head], each row is
// [query channels, gate channels]. Output is attn*sigmoid(second-half gate).
// Exact output==attn is supported; all other spans must be disjoint.
void native_qsa_gate_apply(const float* attn, const float* q_full, float* output,
                           int n_head, int head_dim, void* stream);

// The same gate, and the gated values quantized to the caller's q8_1 scratch in the same launch: the bytes of
// `native_quantize_q8_1` over the gated row (n_head*head_dim floats, one column), so the projection's own
// quantize pass is skipped (its `x_q8_1_ready`).  q8_1 holds n_head*head_dim/32 `Q81Block`s.
void native_qsa_gate_apply_q8_1(const float* attn, const float* q_full, float* output, void* q8_1,
                                int n_head, int head_dim, void* stream);

} // namespace basalt::kernels
