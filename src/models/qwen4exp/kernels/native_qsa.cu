// Adapted from llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d:
// ggml/src/ggml-cuda/{norm.cu,common.cuh,unary.cu}.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "basalt/models/qwen4exp/kernels/native_qsa.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/throw.hpp"
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <limits>

namespace basalt::kernels {
namespace {
__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    return value;
}
template<int BlockSize>
__global__ void norm(const float* input, const float* __restrict__ gamma, float* output,
                     int n_cols, float epsilon) {
    const int tid = threadIdx.x;
    const std::size_t row_offset = std::size_t(blockIdx.x) * n_cols;
    input += row_offset; output += row_offset;
    float partial = 0.0f;
    for (std::size_t col = tid; col < std::size_t(n_cols); col += BlockSize) {
        const float x = input[col];
        partial += x * x;
    }
    __shared__ float sums[32];
    partial = warp_sum(partial);
    const int lane = tid % 32;
    if (lane == 0) sums[tid / 32] = partial;
    // All reads of input for the reduction precede this barrier. Afterwards,
    // each thread reads/writes only its own elements, allowing exact in-place use.
    __syncthreads();
    partial = lane < BlockSize / 32 ? sums[lane] : 0.0f;
    partial = warp_sum(partial);
    const float mean = partial / n_cols;
    const float scale = rsqrtf(mean + epsilon);
    for (std::size_t col = tid; col < std::size_t(n_cols); col += BlockSize)
        output[col] = scale * input[col] * gamma[col];
}
// qsa_dec_fused_body.inc's norm_scale256 and rope_row, the same expressions: norm<BlockSize>'s reduction (a
// thread holds column d, x = 0 past n_cols, the same warp tree) and native_rope.cu's apply on the row in shared
// memory (pairs below n_rot/2 rotate in place). One block per row; every read of input precedes every write
// of output, so exact in-place use stays exact.
struct NormRopeArgs {
    float theta_scale, freq_scale, corr_low, corr_high, ext_factor, mscale;
    const int32_t* mtab;
    RopeTab rt;
};
__device__ __forceinline__ float norm_scale256(float x, int d, int n_cols, float epsilon, float* sums) {
    float partial = 0.0f;
    if (d < n_cols) partial += x * x;
    partial = warp_sum(partial);
    const int lane = d % 32;
    if (lane == 0) sums[d / 32] = partial;
    __syncthreads();
    partial = lane < 256 / 32 ? sums[lane] : 0.0f;
    partial = warp_sum(partial);
    const float mean = partial / n_cols;
    return rsqrtf(mean + epsilon);
}
template <bool TAB>
__device__ __forceinline__ void rope_row(float* row, int pos, int d, const NormRopeArgs& ra) {
    float r0 = 0.0f, r1 = 0.0f;
    const int pair = d;
    if (pair < 32) {   // n_rot / 2: 64 is the one rotation width here
        float c, s;
        if (!(TAB && rope_tab_cs(ra.rt, mrope_pos(ra.mtab, pos, pair), pair, c, s))) {
            const float theta_extrap = mrope_pos(ra.mtab, pos, pair) * powf(ra.theta_scale, float(pair));
            rope_scaled_angle(theta_extrap, ra.freq_scale, ra.corr_low, ra.corr_high, ra.ext_factor, ra.mscale, pair, c, s);
        }
        const float a = row[pair], b = row[pair + 32];
        r0 = a * c - b * s;
        r1 = a * s + b * c;
    }
    __syncthreads();
    if (pair < 32) {
        row[pair] = r0;
        row[pair + 32] = r1;
    }
    __syncthreads();
}
template <bool TAB>
__global__ void norm_rope(const float* input, const float* gamma, float* output, int n_cols, float epsilon,
                          const int* positions, NormRopeArgs ra) {
    __shared__ float row[256];
    __shared__ float sums[32];
    const int d = threadIdx.x;
    const int r = blockIdx.x;
    const float x = d < n_cols ? input[(std::size_t) r * n_cols + d] : 0.0f;
    const float scale = norm_scale256(x, d, n_cols, epsilon, sums);
    if (d < n_cols) row[d] = scale * x * gamma[d];
    __syncthreads();
    rope_row<TAB>(row, positions[r], d, ra);
    if (d < n_cols) output[(std::size_t) r * n_cols + d] = row[d];
}
__global__ void gate(const float* attn, const float* __restrict__ q_full, float* output,
                     int n_head, int head_dim) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(n_head) * head_dim) return;
    const std::size_t head = i / head_dim, channel = i % head_dim;
    const float raw = q_full[head * 2 * head_dim + head_dim + channel];
    const float sigmoid = 1.0f / (1.0f + expf(-raw));
    output[i] = attn[i] * sigmoid;
}
// The gate's arithmetic with native_quantize_q8_1_kernel's block epilogue: the q8_1 block is this warp's 32
// values (the same element-to-thread mapping, the same shfl trees), and the gated value is written once and
// quantized from the register it lives in.  Q81Out is native_mmvq's Q81Block layout.
__device__ __forceinline__ float warp_max32(float value) {
#pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset, 32));
    return value;
}
struct Q81Out {
    half2 ds;
    int8_t qs[32];
};
__global__ void gate_q8_1(const float* attn, const float* __restrict__ q_full, float* output, Q81Out* q8,
                          int n_head, int head_dim) {
    const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::size_t(n_head) * head_dim) return;   // a multiple of 32: only whole warps return
    const std::size_t head = i / head_dim, channel = i % head_dim;
    const float raw = q_full[head * 2 * head_dim + head_dim + channel];
    const float sigmoid = 1.0f / (1.0f + expf(-raw));
    const float xi = attn[i] * sigmoid;
    output[i] = xi;
    const float amax = warp_max32(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    q8[i / 32].qs[i % 32] = q;
    if (i % 32 == 0) q8[i / 32].ds = q8_1_ds(d, sum);
}
std::size_t elements(int cols, int rows) {
    if (cols <= 0 || rows <= 0 || std::uint64_t(cols) * rows > std::uint64_t(std::numeric_limits<int>::max()))
        basalt::throw_invalid("native QSA requires positive bounded dimensions");
    return std::size_t(cols) * rows;
}
bool valid(const void* ptr, std::size_t bytes) {
    const auto address = reinterpret_cast<std::uintptr_t>(ptr);
    return ptr && address % 4 == 0 && bytes <= UINTPTR_MAX - address;
}
bool overlap(const void* a, std::size_t an, const void* b, std::size_t bn) {
    const auto ap = reinterpret_cast<std::uintptr_t>(a), bp = reinterpret_cast<std::uintptr_t>(b);
    return ap < bp + bn && bp < ap + an;
}
void buffers(const float* input, std::size_t in_bytes, const float* weight, std::size_t weight_bytes,
             float* output, void* stream) {
    if (!stream || !valid(input, in_bytes) || !valid(weight, weight_bytes) || !valid(output, in_bytes) ||
        overlap(input, in_bytes, weight, weight_bytes) || overlap(output, in_bytes, weight, weight_bytes) ||
        (input != output && overlap(input, in_bytes, output, in_bytes)))
        basalt::throw_invalid("native QSA requires a stream, aligned spans, and disjoint buffers or exact input/output alias");
}
void check_launch() {
    const auto result = cudaGetLastError();
    if (result != cudaSuccess)
        basalt::throw_runtime("native QSA launch: %s", cudaGetErrorString(result));
}
} // namespace


void native_qsa_rms_norm_weighted(const float* input, const float* gamma, float* output,
                                  int n_cols, int n_rows, float epsilon, void* stream) {
    const auto count = elements(n_cols, n_rows);
    if (!std::isfinite(epsilon) || epsilon < 0.0f)
        basalt::throw_invalid("native QSA requires finite nonnegative epsilon");
    buffers(input, count * 4, gamma, std::size_t(n_cols) * 4, output, stream);
    if (n_cols < 1024)
        norm<256><<<unsigned(n_rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(input, gamma, output, n_cols, epsilon);
    else
        norm<1024><<<unsigned(n_rows), 1024, 0, static_cast<cudaStream_t>(stream)>>>(input, gamma, output, n_cols, epsilon);
    check_launch();
}
void native_qsa_rms_norm_rope(const float* input, const float* gamma, float* output,
                              int n_cols, int n_rows, float epsilon, int n_rot,
                              const RopeScaling& scaling, const int* positions, void* stream) {
    const auto count = elements(n_cols, n_rows);
    if (!std::isfinite(epsilon) || epsilon < 0.0f)
        throw std::invalid_argument("native QSA requires finite nonnegative epsilon");
    if (!positions || n_rot != 64 || (n_cols != 128 && n_cols != 256) || n_rows < 1 || n_rows > 65535 ||
        rope_scaling_invalid(scaling) != nullptr ||
        reinterpret_cast<std::uintptr_t>(positions) % 4)
        throw std::invalid_argument("native QSA norm+rope requires width 128/256, rotation 64, at most 65535 rows, valid scaling and aligned positions");
    buffers(input, count * 4, gamma, std::size_t(n_cols) * 4, output, stream);
    if (overlap(positions, std::size_t(n_rows) * 4, output, count * 4) ||
        overlap(positions, std::size_t(n_rows) * 4, input, count * 4))
        throw std::invalid_argument("native QSA norm+rope requires positions outside the row buffers");
    const float theta_scale = powf(static_cast<float>(scaling.freq_base), -2.0f / n_rot);
    const RopeKernelArgs k = scaling.kernel_args(n_rot);   // none: the identity constants
    NormRopeArgs ra;
    ra.theta_scale = theta_scale;
    ra.freq_scale = k.freq_scale;
    ra.corr_low = k.corr_low;
    ra.corr_high = k.corr_high;
    ra.ext_factor = k.ext_factor;
    ra.mscale = k.attn_factor;
    ra.mtab = mrope_table();
    ra.rt = rope_table_for(scaling);
    if (ra.rt.cos != nullptr)
        norm_rope<true><<<unsigned(n_rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(input, gamma, output, n_cols, epsilon, positions, ra);
    else
        norm_rope<false><<<unsigned(n_rows), 256, 0, static_cast<cudaStream_t>(stream)>>>(input, gamma, output, n_cols, epsilon, positions, ra);
    check_launch();
}
void native_qsa_gate_apply(const float* attn, const float* q_full, float* output,
                           int n_head, int head_dim, void* stream) {
    const auto count = elements(head_dim, n_head);
    buffers(attn, count * 4, q_full, count * 8, output, stream);
    gate<<<unsigned((count + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(attn, q_full, output, n_head, head_dim);
    check_launch();
}
void native_qsa_gate_apply_q8_1(const float* attn, const float* q_full, float* output, void* q8_1,
                                int n_head, int head_dim, void* stream) {
    const auto count = elements(head_dim, n_head);
    if (!q8_1 || reinterpret_cast<std::uintptr_t>(q8_1) % 4)
        throw std::invalid_argument("native QSA requires a four-byte-aligned q8_1 scratch");
    buffers(attn, count * 4, q_full, count * 8, output, stream);
    gate_q8_1<<<unsigned((count + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(attn, q_full, output,
                                                                                           static_cast<Q81Out*>(q8_1), n_head, head_dim);
    check_launch();
}
} // namespace basalt::kernels
