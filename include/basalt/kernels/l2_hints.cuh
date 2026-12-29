// include/basalt/kernels/l2_hints.cuh - the --exp l2hints gate (0 off, 1 state evict_last, 2 state + weights
// evict_first) and the device-side PTX cache-policy helpers shared by the decode kernels.
#pragma once

#include <cstdint>

namespace basalt::kernels {

// Host-side gate, set once from the --exp parser and the engine's lifecycle init.  Kernel launches read it and pass
// the level to their kernels, so a kernel never needs a cross-TU device symbol.
inline int l2hints_host_level = 0;
inline void l2_hints_set(int level) noexcept { l2hints_host_level = level; }
inline int l2_hints_get() noexcept { return l2hints_host_level; }

}  // namespace basalt::kernels

#if defined(__CUDACC__)
#include <vector_types.h>
namespace basalt::kernels {

// GDN state: primary evict_last, secondary evict_first (fraction 1.0: every access gets evict_last).
__device__ __forceinline__ uint64_t l2_state_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_last.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

// Read-once large weights / pooled keys: evict_first.
__device__ __forceinline__ uint64_t l2_first_policy() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
    return p;
#else
    return 0ull;
#endif
}

__device__ __forceinline__ float l2_ld_f32(const float* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float v;
    asm volatile("ld.global.L2::cache_hint.f32 %0, [%1], %2;" : "=f"(v) : "l"(p), "l"(pol));
    return v;
#else
    (void) pol;
    return *p;
#endif
}

__device__ __forceinline__ void l2_st_f32(float* p, float v, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(p), "f"(v), "l"(pol) : "memory");
#else
    (void) pol;
    *p = v;
#endif
}

__device__ __forceinline__ void l2_ld_f32x2(const float* p, float& a, float& b, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("ld.global.L2::cache_hint.v2.f32 {%0,%1}, [%2], %3;" : "=f"(a), "=f"(b) : "l"(p), "l"(pol));
#else
    (void) pol;
    a = p[0];
    b = p[1];
#endif
}

__device__ __forceinline__ void l2_st_f32x2(float* p, float a, float b, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;" ::"l"(p), "f"(a), "f"(b), "l"(pol) : "memory");
#else
    (void) pol;
    p[0] = a;
    p[1] = b;
#endif
}

// 16-byte read-once load (L1 bypass + L2 evict_first policy).
__device__ __forceinline__ uint4 l2_ld_u4_first(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
#else
    (void) pol;
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ uint4 l2_ld_nc_u4_first(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
#else
    (void) pol;
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ float4 l2_ld_f4_first(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    float4 v;
    asm volatile("ld.global.L2::cache_hint.v4.f32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p), "l"(pol));
    return v;
#else
    (void) pol;
    return *reinterpret_cast<const float4*>(p);
#endif
}

__device__ __forceinline__ uint2 l2_ld_u2_first(const void* p, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint2 v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(p), "l"(pol));
    return v;
#else
    (void) pol;
    return *reinterpret_cast<const uint2*>(p);
#endif
}

__device__ __forceinline__ void l2_cp_async16(unsigned smem_addr, const void* gmem, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                 ::"r"(smem_addr), "l"(gmem), "l"(pol) : "memory");
#else
    (void) pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(smem_addr), "l"(gmem) : "memory");
#endif
}

}  // namespace basalt::kernels
#endif  // __CUDACC__
