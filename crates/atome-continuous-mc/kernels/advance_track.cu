// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernel: advance_track.cu.
// Hybrid macro-surface (zone 0) and Woodcock delta-tracking (zone 1) track
// advancement using exact SplitMix64 counter-based streams, coalesced SoA
// access, and zero atomics (--fmad=false --ftz=false --prec-div=true).


// - types section                                                         - //

#ifndef ATOME_MC_CUDA_TYPES_DEFINED
#define ATOME_MC_CUDA_TYPES_DEFINED
namespace atome_mc {

using int8_t   = signed char;
using uint8_t  = unsigned char;
using int16_t  = short;
using uint16_t = unsigned short;
using int32_t  = int;
using uint32_t = unsigned int;
using int64_t  = long long;
using uint64_t = unsigned long long;
using f32      = float;
using f64      = double;

static_assert(sizeof(int8_t) == 1U && sizeof(uint8_t) == 1U);
static_assert(sizeof(int16_t) == 2U && sizeof(uint16_t) == 2U);
static_assert(sizeof(int32_t) == 4U && sizeof(uint32_t) == 4U);
static_assert(sizeof(int64_t) == 8U && sizeof(uint64_t) == 8U);
static_assert(sizeof(f32) == 4U && sizeof(f64) == 8U);

}  // namespace atome_mc
#endif


// - host shims section                                                    - //

#ifndef __CUDACC__
#ifndef ATOME_MC_CUDA_SHIMS_DEFINED
#define ATOME_MC_CUDA_SHIMS_DEFINED
#define __global__
#define __device__
#define __forceinline__ inline
#define __shared__ static
#define __launch_bounds__(...)
namespace atome_mc_shim {

struct Dim3 {
    unsigned x;
    unsigned y;
    unsigned z;
};

}  // namespace atome_mc_shim
inline thread_local atome_mc_shim::Dim3 threadIdx{0U, 0U, 0U};
inline thread_local atome_mc_shim::Dim3 blockIdx{0U, 0U, 0U};
inline atome_mc_shim::Dim3              blockDim{1U, 1U, 1U};
inline atome_mc_shim::Dim3              gridDim{1U, 1U, 1U};
inline void                             __syncthreads() {}
#endif
#endif


// - math helpers section                                                  - //

#ifndef ATOME_MC_CUDA_MATH_DEFINED
#define ATOME_MC_CUDA_MATH_DEFINED
namespace atome_mc {

template <class T>
[[nodiscard]] __device__ __forceinline__ T ro_load(const T* ptr)
{
#ifdef __CUDACC__
    return __ldg(ptr);
#else
    return *ptr;
#endif
}

[[nodiscard]] __device__ __forceinline__ bool mc_isfinite(const f64 x)
{
#ifdef __CUDACC__
    return isfinite(x);
#else
    return __builtin_isfinite(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 mc_fabs(const f64 x)
{
#ifdef __CUDACC__
    return fabs(x);
#else
    return __builtin_fabs(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 mc_log(const f64 x)
{
#ifdef __CUDACC__
    return log(x);
#else
    return __builtin_log(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 mc_sqrt(const f64 x)
{
#ifdef __CUDACC__
    return sqrt(x);
#else
    return __builtin_sqrt(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 mc_sin(const f64 x)
{
#ifdef __CUDACC__
    return sin(x);
#else
    return __builtin_sin(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64 mc_cos(const f64 x)
{
#ifdef __CUDACC__
    return cos(x);
#else
    return __builtin_cos(x);
#endif
}

[[nodiscard]] __device__ __forceinline__ f64
mc_bits_to_f64(const uint64_t bits)
{
#ifdef __CUDACC__
    return __longlong_as_double(static_cast<long long>(bits));
#else
    return __builtin_bit_cast(f64, bits);
#endif
}

}  // namespace atome_mc
#endif


// - status constants section                                              - //

#ifndef ATOME_MC_CUDA_CONSTANTS_DEFINED
#define ATOME_MC_CUDA_CONSTANTS_DEFINED
namespace atome_mc {

inline constexpr uint32_t k_ok                      = 0U;
inline constexpr uint32_t k_err_xs_grid             = 1U;
inline constexpr uint32_t k_err_xs_material         = 2U;
inline constexpr uint32_t k_err_xs_energy           = 3U;
inline constexpr uint32_t k_err_xs_values           = 4U;
inline constexpr uint32_t k_err_rng_exhausted       = 5U;
inline constexpr uint32_t k_err_majorant            = 6U;
inline constexpr uint32_t k_err_invalid_zone        = 7U;
inline constexpr uint32_t k_err_crossing_budget     = 8U;
inline constexpr uint32_t k_err_invalid_hit         = 9U;
inline constexpr uint32_t k_err_collision_budget    = 10U;
inline constexpr uint32_t k_err_invalid_xs          = 11U;
inline constexpr uint32_t k_err_invalid_nu          = 12U;
inline constexpr uint32_t k_err_fission_unsupported = 13U;
inline constexpr uint32_t k_err_bad_flag            = 14U;
inline constexpr uint32_t k_err_overflow            = 15U;
inline constexpr uint32_t k_err_nonfinite_input     = 16U;
inline constexpr uint32_t k_err_nonfinite_output    = 17U;
inline constexpr uint32_t k_err_empty_reduction     = 18U;

inline constexpr uint32_t k_route_terminated    = 0U;
inline constexpr uint32_t k_route_surface_cross = 1U;
inline constexpr uint32_t k_route_collision     = 2U;
inline constexpr uint32_t k_route_xs_lookup     = 3U;
inline constexpr uint32_t k_route_fission_bank  = 4U;

inline constexpr uint32_t k_block_size = 256U;

}  // namespace atome_mc
#endif


// - rng helpers section                                                   - //

#ifndef ATOME_MC_CUDA_RNG_DEFINED
#define ATOME_MC_CUDA_RNG_DEFINED
namespace atome_mc {

constexpr uint64_t k_splitmix_golden = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t k_splitmix_mix1   = 0xBF58476D1CE4E5B9ULL;
constexpr uint64_t k_splitmix_mix2   = 0x94D049BB133111EBULL;
constexpr uint64_t k_f64_one_bits    = 0x3FF0000000000000ULL;

// Exact SplitMix64 finalizer (matches atome_mc_kernel::rng::SplitMix64).
[[nodiscard]] __device__ __forceinline__ uint64_t splitmix64_mix(uint64_t z)
{
    z = (z ^ (z >> 30U)) * k_splitmix_mix1;
    z = (z ^ (z >> 27U)) * k_splitmix_mix2;
    return z ^ (z >> 31U);
}

// Precomputes per-lane stream origin (hoisted across multi-draw lanes).
[[nodiscard]] __device__ __forceinline__ uint64_t
splitmix64_origin(const uint64_t seed, const uint64_t base)
{
    return seed + base * k_splitmix_golden;
}

// Draws one uniform f64 in [0, 1) from a precomputed stream origin.
[[nodiscard]] __device__ __forceinline__ f64 splitmix64_next_f64_origin(
    const uint64_t origin, const uint64_t stride, uint64_t& ctr, bool& ok)
{
    if (ctr >= stride) {
        ok = false;
        return 0.0;
    }
    const uint64_t next_ctr = ctr + 1ULL;
    const uint64_t state    = origin + next_ctr * k_splitmix_golden;
    const uint64_t word     = splitmix64_mix(state);
    ctr                     = next_ctr;
    ok                      = true;
    return mc_bits_to_f64((word >> 12U) | k_f64_one_bits) - 1.0;
}

// Draws one uniform f64 in [0, 1) from a bounded (base, stride, ctr) stream.
[[nodiscard]] __device__ __forceinline__ f64
splitmix64_next_f64(const uint64_t seed,
                    const uint64_t base,
                    const uint64_t stride,
                    uint64_t&      ctr,
                    bool&          ok)
{
    return splitmix64_next_f64_origin(splitmix64_origin(seed, base),
                                      stride,
                                      ctr,
                                      ok);
}

}  // namespace atome_mc
#endif


// - kernels section                                                       - //

/*@
  context_everywhere n > 0 && bank_cap > 0;
  requires \pointer(queue_in, n, read)
        && \pointer(bank_x, bank_cap, write)
        && \pointer(bank_y, bank_cap, write)
        && \pointer(bank_z, bank_cap, write)
        && \pointer(bank_u, bank_cap, read)
        && \pointer(bank_v, bank_cap, read)
        && \pointer(bank_w, bank_cap, read)
        && \pointer(bank_rng_base, bank_cap, read)
        && \pointer(bank_rng_stride, bank_cap, read)
        && \pointer(bank_rng_ctr, bank_cap, write)
        && \pointer(lane_zone, bank_cap, read)
        && \pointer(lane_sigma_t, bank_cap, read)
        && \pointer(lane_sigma_maj, bank_cap, read)
        && \pointer(lane_dist_boundary, bank_cap, read)
        && \pointer(out_flight_dist, bank_cap, write)
        && \pointer(out_route, bank_cap, write)
        && \pointer(status, bank_cap, write)
        && (\forall int i, j; 0 <= i && i < j && j < n;
            queue_in[i] != queue_in[j]);
  ensures each thread tid mutates strictly disjoint lane = queue_in[tid]
          slots with zero atomics and deterministic RNG counter consumption;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void advance_track(
    const atome_mc::uint32_t* __restrict__ queue_in,
    atome_mc::f64* __restrict__ bank_x,
    atome_mc::f64* __restrict__ bank_y,
    atome_mc::f64* __restrict__ bank_z,
    const atome_mc::f64* __restrict__ bank_u,
    const atome_mc::f64* __restrict__ bank_v,
    const atome_mc::f64* __restrict__ bank_w,
    const atome_mc::uint64_t* __restrict__ bank_rng_base,
    const atome_mc::uint64_t* __restrict__ bank_rng_stride,
    atome_mc::uint64_t* __restrict__ bank_rng_ctr,
    const atome_mc::uint8_t* __restrict__ lane_zone,
    const atome_mc::f64* __restrict__ lane_sigma_t,
    const atome_mc::f64* __restrict__ lane_sigma_maj,
    const atome_mc::f64* __restrict__ lane_dist_boundary,
    atome_mc::f64* __restrict__ out_flight_dist,
    atome_mc::uint32_t* __restrict__ out_route,
    atome_mc::uint32_t* __restrict__ status,
    const atome_mc::uint64_t seed,
    const atome_mc::uint32_t bank_cap,
    const atome_mc::uint32_t n)
{
    const atome_mc::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) {
        return;
    }

    const atome_mc::uint32_t lane = atome_mc::ro_load(queue_in + tid);
    if (lane >= bank_cap) {
        return;
    }

    const atome_mc::uint8_t zone    = atome_mc::ro_load(lane_zone + lane);
    const atome_mc::f64     sigma_t = atome_mc::ro_load(lane_sigma_t + lane);
    if (!atome_mc::mc_isfinite(sigma_t) || sigma_t < 0.0) {
        status[lane] = atome_mc::k_err_invalid_xs;
        return;
    }

    const atome_mc::f64 dist_b = atome_mc::ro_load(lane_dist_boundary + lane);

    // Zone 0: macro-surface tracking (CsTracker semantics).
    if (zone == 0U) {
        if (sigma_t <= 0.0) {
            if (atome_mc::mc_isfinite(dist_b) && dist_b > 0.0) {
                out_flight_dist[lane] = dist_b;
                out_route[lane]       = atome_mc::k_route_surface_cross;
            } else {
                out_flight_dist[lane] = 0.0;
                out_route[lane]       = atome_mc::k_route_terminated;
            }
            status[lane] = atome_mc::k_ok;
            return;
        }

        const atome_mc::uint64_t origin = atome_mc::splitmix64_origin(
            seed, atome_mc::ro_load(bank_rng_base + lane));
        const atome_mc::uint64_t stride = atome_mc::ro_load(bank_rng_stride
                                                            + lane);
        atome_mc::uint64_t       ctr    = bank_rng_ctr[lane];

        bool                ok = false;
        const atome_mc::f64 r  = atome_mc::splitmix64_next_f64_origin(origin,
                                                                      stride,
                                                                      ctr,
                                                                      ok);
        if (!ok) {
            status[lane] = atome_mc::k_err_rng_exhausted;
            return;
        }
        const atome_mc::f64 dist_c = -atome_mc::mc_log(1.0 - r) / sigma_t;
        bank_rng_ctr[lane]         = ctr;

        if (atome_mc::mc_isfinite(dist_b) && dist_b > 0.0 && dist_b < dist_c) {
            // Boundary won: position stays unchanged for surface_cross.
            out_flight_dist[lane] = dist_b;
            out_route[lane]       = atome_mc::k_route_surface_cross;
        } else {
            const atome_mc::f64 u = atome_mc::ro_load(bank_u + lane);
            const atome_mc::f64 v = atome_mc::ro_load(bank_v + lane);
            const atome_mc::f64 w = atome_mc::ro_load(bank_w + lane);
            bank_x[lane]          = bank_x[lane] + dist_c * u;
            bank_y[lane]          = bank_y[lane] + dist_c * v;
            bank_z[lane]          = bank_z[lane] + dist_c * w;
            out_flight_dist[lane] = dist_c;
            out_route[lane]       = atome_mc::k_route_collision;
        }
        status[lane] = atome_mc::k_ok;
        return;
    }

    // Zone 1: Woodcock delta-tracking (DeltaTracker semantics).
    if (zone == 1U) {
        const atome_mc::f64 sigma_maj = atome_mc::ro_load(lane_sigma_maj
                                                          + lane);
        if (!atome_mc::mc_isfinite(sigma_maj) || !(sigma_maj > 0.0)
            || sigma_t > sigma_maj) {
            status[lane] = atome_mc::k_err_majorant;
            return;
        }

        const atome_mc::uint64_t origin = atome_mc::splitmix64_origin(
            seed, atome_mc::ro_load(bank_rng_base + lane));
        const atome_mc::uint64_t stride = atome_mc::ro_load(bank_rng_stride
                                                            + lane);
        atome_mc::uint64_t       ctr    = bank_rng_ctr[lane];

        bool                ok1 = false;
        const atome_mc::f64 r1  = atome_mc::splitmix64_next_f64_origin(origin,
                                                                       stride,
                                                                       ctr,
                                                                       ok1);
        if (!ok1) {
            status[lane] = atome_mc::k_err_rng_exhausted;
            return;
        }
        const atome_mc::f64 dist = -atome_mc::mc_log(1.0 - r1) / sigma_maj;

        if (atome_mc::mc_isfinite(dist_b) && dist_b >= 0.0 && dist_b <= dist) {
            // DeltaStep::Boundary leaves position unchanged.
            bank_rng_ctr[lane]    = ctr;
            out_flight_dist[lane] = dist_b;
            out_route[lane]       = atome_mc::k_route_surface_cross;
            status[lane]          = atome_mc::k_ok;
            return;
        }

        bool                ok2 = false;
        const atome_mc::f64 r2  = atome_mc::splitmix64_next_f64_origin(origin,
                                                                       stride,
                                                                       ctr,
                                                                       ok2);
        if (!ok2) {
            status[lane] = atome_mc::k_err_rng_exhausted;
            return;
        }
        bank_rng_ctr[lane] = ctr;

        const atome_mc::f64 u = atome_mc::ro_load(bank_u + lane);
        const atome_mc::f64 v = atome_mc::ro_load(bank_v + lane);
        const atome_mc::f64 w = atome_mc::ro_load(bank_w + lane);
        bank_x[lane]          = bank_x[lane] + dist * u;
        bank_y[lane]          = bank_y[lane] + dist * v;
        bank_z[lane]          = bank_z[lane] + dist * w;
        out_flight_dist[lane] = dist;

        const bool accepted = (r2 < (sigma_t / sigma_maj));
        out_route[lane]     = accepted ? atome_mc::k_route_collision
                                       : atome_mc::k_route_xs_lookup;
        status[lane]        = atome_mc::k_ok;
        return;
    }

    status[lane] = atome_mc::k_err_invalid_zone;
}
