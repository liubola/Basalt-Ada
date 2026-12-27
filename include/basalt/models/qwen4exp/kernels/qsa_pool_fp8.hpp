// include/basalt/models/qwen4exp/kernels/qsa_pool_fp8.hpp - the QSA indexer's pooled-key storage dtype.
//
// `--idx-pool-fp8` stores the pooled keys (one row per idx_block cells per QSA layer) as unit-scale fp8 E4M3 instead
// of fp32: each key element is one byte, `__nv_cvt_float_to_fp8` of the RMS-normed, rotated fp32 value, and the
// scorers decode it back to fp32 before their arithmetic. The spare (`dead`) key and the raw tail stay fp32, so the
// tail block's score and its +1e9 bias are unchanged bit for bit. A process-wide, start-time switch: set it before
// any QSA state is created or any graph captured, never flip it while a run is live. Wherever a pooled row stride is
// named (QsaIndexerBuffers::pooled_stride, QsaState::idx_pooled_stride and the commit structs'), it counts ELEMENTS:
// floats when fp8 is off, bytes (the fp8 codes) when it is on - callers multiply by `qsa_pool_elem_size()`.
#pragma once

#include <cstdint>

#ifdef __CUDACC__
#include <cuda_fp8.h>
#endif

namespace basalt::kernels {

/// The switch. One process-wide definition (qsa_select.cu): set once at startup, before any state or graph.
void qsa_set_pool_fp8(bool on);
bool qsa_pool_fp8();

/// Bytes one pooled key element takes: 1 (E4M3 code) with the flag on, 4 (fp32) off.
inline uint64_t qsa_pool_elem_size() { return qsa_pool_fp8() ? 1u : 4u; }

#ifdef __CUDACC__

/// One fp8 E4M3 code to the fp32 value it names (the raw half bits through __half_raw: an unsigned short would
/// reach __half's numeric constructors).
__device__ __forceinline__ float qsa_fp8_load(uint8_t code) {
    __half_raw hr;
    hr.x = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t) code, __NV_E4M3).x;
    return __half2float(__half(hr));
}

/// Four consecutive E4M3 codes (least significant byte first) to their fp32 values.
__device__ __forceinline__ float4 qsa_fp8_load4(uint32_t codes) {
    const __half2_raw l = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (codes & 0xffffu), __NV_E4M3);
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (codes >> 16), __NV_E4M3);
    __half_raw r[4];
    r[0].x = l.x;
    r[1].x = l.y;
    r[2].x = h.x;
    r[3].x = h.y;
    return make_float4(__half2float(__half(r[0])), __half2float(__half(r[1])), __half2float(__half(r[2])),
                       __half2float(__half(r[3])));
}

/// Stores one pooled value: fp32, or the E4M3 code of its round-to-nearest-even (saturating) fp8 image.
template <bool FP8>
__device__ __forceinline__ void qsa_pool_store(void* pooled, uint64_t index, float value) {
    if constexpr (FP8)
        static_cast<uint8_t*>(pooled)[index] = (uint8_t) __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
    else
        static_cast<float*>(pooled)[index] = value;
}

#endif  // __CUDACC__

}  // namespace basalt::kernels
