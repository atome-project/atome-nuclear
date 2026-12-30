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

// - hex pin-lattice helper section                                        - //

#ifndef ATOME_MC_CUDA_HEX_DEFINED
#define ATOME_MC_CUDA_HEX_DEFINED
namespace atome_mc {

inline constexpr f64 k_half_sqrt_3 = 0.86602540378443864676372317075293618;
inline constexpr f64 k_sqrt_3_inv  = 0.57735026918962576450914878050195746;

// Floor-to-nearest integer for signed `x` without libm `floor` so Real64 works.
[[nodiscard]] __device__ __forceinline__ int64_t mc_round_i64(const f64 x)
{
    if (x >= 0.0) {
        return static_cast<int64_t>(static_cast<uint32_t>(x + 0.5));
    }
    return -static_cast<int64_t>(static_cast<uint32_t>(-x + 0.5));
}

// Pointy-top hex pin-lattice material lookup (matches SpxWoodcockPinZone).
// hex_params: [pitch_cm, rings, fuel_r_cm, clad_r_cm, fuel_mat, clad_mat,
//              cool_mat]
[[nodiscard]] __device__ __forceinline__ bool locate_hex_pin_material(
    const f64 px,
    const f64 py,
    const f64* __restrict__ hex_params,
    uint32_t& out_mat)
{
    const f64 pitch   = ro_load(hex_params + 0);
    const f64 rings_f = ro_load(hex_params + 1);
    const f64 fuel_r  = ro_load(hex_params + 2);
    const f64 clad_r  = ro_load(hex_params + 3);
    if (!(pitch > 0.0) || !mc_isfinite(px) || !mc_isfinite(py)) {
        return false;
    }
    const f64     qf = (px - py * k_sqrt_3_inv) / pitch;
    const f64     rf = (py / (k_half_sqrt_3 * pitch));
    const f64     sf = -qf - rf;
    int64_t       rq = mc_round_i64(qf);
    int64_t       rr = mc_round_i64(rf);
    const int64_t rs = mc_round_i64(sf);
    const f64     dq = mc_fabs(static_cast<f64>(static_cast<uint32_t>(
                                   (rq >= 0) ? rq : -rq))
                               * ((rq >= 0) ? 1.0 : -1.0)
                           - qf);
    const f64     dr = mc_fabs(static_cast<f64>(static_cast<uint32_t>(
                                   (rr >= 0) ? rr : -rr))
                               * ((rr >= 0) ? 1.0 : -1.0)
                           - rf);
    const f64     ds = mc_fabs(static_cast<f64>(static_cast<uint32_t>(
                                   (rs >= 0) ? rs : -rs))
                               * ((rs >= 0) ? 1.0 : -1.0)
                           - sf);
    if (dq > dr && dq > ds) {
        rq = -rr - rs;
    } else if (dr > ds) {
        rr = -rq - rs;
    }
    const int64_t rq_abs = (rq >= 0) ? rq : -rq;
    const int64_t rr_abs = (rr >= 0) ? rr : -rr;
    const int64_t sum_ab = ((rq + rr) >= 0) ? (rq + rr) : -(rq + rr);
    int64_t       ring   = rq_abs;
    if (rr_abs > ring) {
        ring = rr_abs;
    }
    if (sum_ab > ring) {
        ring = sum_ab;
    }
    const int64_t max_rings = static_cast<int64_t>(static_cast<uint32_t>(rings_f));
    if (ring > max_rings) {
        out_mat = static_cast<uint32_t>(ro_load(hex_params + 6));
        return true;
    }
    const f64 rqf = static_cast<f64>(static_cast<uint32_t>(rq_abs))
                    * ((rq >= 0) ? 1.0 : -1.0);
    const f64 rrf = static_cast<f64>(static_cast<uint32_t>(rr_abs))
                    * ((rr >= 0) ? 1.0 : -1.0);
    const f64 cx = pitch * (rqf + 0.5 * rrf);
    const f64 cy = pitch * (k_half_sqrt_3 * rrf);
    const f64 dx = px - cx;
    const f64 dy = py - cy;
    const f64 r2 = dx * dx + dy * dy;
    if (r2 <= fuel_r * fuel_r) {
        out_mat = static_cast<uint32_t>(ro_load(hex_params + 4));
    } else if (r2 <= clad_r * clad_r) {
        out_mat = static_cast<uint32_t>(ro_load(hex_params + 5));
    } else {
        out_mat = static_cast<uint32_t>(ro_load(hex_params + 6));
    }
    return true;
}

}  // namespace atome_mc
#endif


// - fused advance and tally kernel section                                - //

/*@
  context_everywhere n > 0 && bank_cap > 0;
  requires \pointer(queue_in, n, read)
        && \pointer(bank_x, bank_cap, write)
        && \pointer(bank_y, bank_cap, write)
        && \pointer(bank_z, bank_cap, write)
        && \pointer(bank_u, bank_cap, read)
        && \pointer(bank_v, bank_cap, read)
        && \pointer(bank_w, bank_cap, read)
        && \pointer(bank_weight, bank_cap, read)
        && \pointer(bank_cell, bank_cap, read)
        && \pointer(bank_material, bank_cap, write)
        && \pointer(bank_rng_base, bank_cap, read)
        && \pointer(bank_rng_stride, bank_cap, read)
        && \pointer(bank_rng_ctr, bank_cap, write)
        && \pointer(lane_history_id, bank_cap, read)
        && \pointer(lane_zone, bank_cap, read)
        && \pointer(lane_sigma_t, bank_cap, write)
        && \pointer(lane_sigma_a, bank_cap, write)
        && \pointer(lane_sigma_f, bank_cap, write)
        && \pointer(lane_sigma_maj, bank_cap, read)
        && \pointer(lane_dist_boundary, bank_cap, read)
        && \pointer(lane_lo, bank_cap, read)
        && \pointer(lane_t, bank_cap, read)
        && \pointer(mat_sigma_t, n_mat_grid, read)
        && \pointer(mat_sigma_a, n_mat_grid, read)
        && \pointer(mat_sigma_f, n_mat_grid, read)
        && \pointer(hex_params, 7, read)
        && \pointer(tally_kind, n_tallies_buf, read)
        && \pointer(tally_cell, n_tallies_buf, read)
        && \pointer(mat_tally_xs, n_tally_xs_buf, read)
        && \pointer(tally_scratch, n_tally_scratch, write)
        && \pointer(out_flight_dist, bank_cap, write)
        && \pointer(out_route, bank_cap, write)
        && \pointer(status, bank_cap, write)
        && (\forall int i, j; 0 <= i && i < j && j < n;
            queue_in[i] != queue_in[j]);
  ensures each thread tid mutates strictly disjoint lane = queue_in[tid]
          and history_id slots with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void advance_track_and_tally(
    const atome_mc::uint32_t* __restrict__ queue_in,
    atome_mc::f64* __restrict__ bank_x,
    atome_mc::f64* __restrict__ bank_y,
    atome_mc::f64* __restrict__ bank_z,
    const atome_mc::f64* __restrict__ bank_u,
    const atome_mc::f64* __restrict__ bank_v,
    const atome_mc::f64* __restrict__ bank_w,
    const atome_mc::f64* __restrict__ bank_weight,
    const atome_mc::uint32_t* __restrict__ bank_cell,
    atome_mc::uint32_t* __restrict__ bank_material,
    const atome_mc::uint64_t* __restrict__ bank_rng_base,
    const atome_mc::uint64_t* __restrict__ bank_rng_stride,
    atome_mc::uint64_t* __restrict__ bank_rng_ctr,
    const atome_mc::uint32_t* __restrict__ lane_history_id,
    const atome_mc::uint8_t* __restrict__ lane_zone,
    atome_mc::f64* __restrict__ lane_sigma_t,
    atome_mc::f64* __restrict__ lane_sigma_a,
    atome_mc::f64* __restrict__ lane_sigma_f,
    const atome_mc::f64* __restrict__ lane_sigma_maj,
    const atome_mc::f64* __restrict__ lane_dist_boundary,
    const atome_mc::uint32_t* __restrict__ lane_lo,
    const atome_mc::f64* __restrict__ lane_t,
    const atome_mc::f64* __restrict__ mat_sigma_t,
    const atome_mc::f64* __restrict__ mat_sigma_a,
    const atome_mc::f64* __restrict__ mat_sigma_f,
    const atome_mc::f64* __restrict__ hex_params,
    const atome_mc::uint32_t* __restrict__ tally_kind,
    const atome_mc::uint32_t* __restrict__ tally_cell,
    const atome_mc::f64* __restrict__ mat_tally_xs,
    atome_mc::f64* __restrict__ tally_scratch,
    atome_mc::f64* __restrict__ out_flight_dist,
    atome_mc::uint32_t* __restrict__ out_route,
    atome_mc::uint32_t* __restrict__ status,
    const atome_mc::uint64_t seed,
    const atome_mc::uint32_t geom_kind,
    const atome_mc::uint32_t n_grid,
    const atome_mc::uint32_t n_mats,
    const atome_mc::uint32_t n_mat_grid,
    const atome_mc::uint32_t n_tallies,
    const atome_mc::uint32_t n_tallies_buf,
    const atome_mc::uint32_t n_tally_xs_buf,
    const atome_mc::uint32_t n_histories,
    const atome_mc::uint32_t n_tally_scratch,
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
    (void)n_mat_grid;
    (void)n_tallies_buf;
    (void)n_tally_xs_buf;
    (void)n_tally_scratch;

    const atome_mc::uint8_t  zone    = atome_mc::ro_load(lane_zone + lane);
    const atome_mc::f64      sigma_t = lane_sigma_t[lane];
    const atome_mc::f64      dist_b  = atome_mc::ro_load(lane_dist_boundary
                                                         + lane);
    const atome_mc::f64      weight  = atome_mc::ro_load(bank_weight + lane);
    const atome_mc::uint32_t cell    = atome_mc::ro_load(bank_cell + lane);
    const atome_mc::uint32_t hid     = atome_mc::ro_load(lane_history_id
                                                         + lane);
    const atome_mc::uint32_t lo      = atome_mc::ro_load(lane_lo + lane);
    const atome_mc::f64      tv      = atome_mc::ro_load(lane_t + lane);
    atome_mc::uint32_t       cur_mat = bank_material[lane];
    atome_mc::f64            st_loc  = sigma_t;

    // Default to terminated so any early error exit leaves the lane inactive.
    out_route[lane] = atome_mc::k_route_terminated;

    if (!atome_mc::mc_isfinite(sigma_t) || sigma_t < 0.0) {
        status[lane] = atome_mc::k_err_invalid_xs;
        return;
    }

    atome_mc::f64      fdist = 0.0;
    atome_mc::uint32_t route = atome_mc::k_route_terminated;
    bool               hit_b = false;

    if (zone == 0U) {
        if (sigma_t <= 0.0) {
            if (atome_mc::mc_isfinite(dist_b) && dist_b > 0.0) {
                fdist = dist_b;
                route = atome_mc::k_route_surface_cross;
                hit_b = true;
            }
        } else {
            const atome_mc::uint64_t origin = atome_mc::splitmix64_origin(
                seed, atome_mc::ro_load(bank_rng_base + lane));
            const atome_mc::uint64_t stride = atome_mc::ro_load(
                bank_rng_stride + lane);
            atome_mc::uint64_t ctr = bank_rng_ctr[lane];
            bool               ok  = false;
            const atome_mc::f64 r  = atome_mc::splitmix64_next_f64_origin(
                origin, stride, ctr, ok);
            if (!ok) {
                status[lane] = atome_mc::k_err_rng_exhausted;
                return;
            }
            const atome_mc::f64 dc = -atome_mc::mc_log(1.0 - r) / sigma_t;
            bank_rng_ctr[lane]     = ctr;
            if (atome_mc::mc_isfinite(dist_b) && dist_b > 0.0
                && dist_b < dc) {
                fdist = dist_b;
                route = atome_mc::k_route_surface_cross;
                hit_b = true;
            } else {
                bank_x[lane] = bank_x[lane]
                               + dc * atome_mc::ro_load(bank_u + lane);
                bank_y[lane] = bank_y[lane]
                               + dc * atome_mc::ro_load(bank_v + lane);
                bank_z[lane] = bank_z[lane]
                               + dc * atome_mc::ro_load(bank_w + lane);
                fdist = dc;
                route = atome_mc::k_route_collision;
            }
        }
    } else if (zone == 1U) {
        const atome_mc::f64 smaj = atome_mc::ro_load(lane_sigma_maj + lane);
        if (!atome_mc::mc_isfinite(smaj) || !(smaj > 0.0) || sigma_t > smaj) {
            status[lane] = atome_mc::k_err_majorant;
            return;
        }
        const atome_mc::uint64_t origin = atome_mc::splitmix64_origin(
            seed, atome_mc::ro_load(bank_rng_base + lane));
        const atome_mc::uint64_t stride = atome_mc::ro_load(bank_rng_stride
                                                            + lane);
        atome_mc::uint64_t  ctr = bank_rng_ctr[lane];
        bool                ok1 = false;
        const atome_mc::f64 r1  = atome_mc::splitmix64_next_f64_origin(
            origin, stride, ctr, ok1);
        if (!ok1) {
            status[lane] = atome_mc::k_err_rng_exhausted;
            return;
        }
        const atome_mc::f64 d = -atome_mc::mc_log(1.0 - r1) / smaj;
        if (atome_mc::mc_isfinite(dist_b) && dist_b >= 0.0 && dist_b <= d) {
            bank_rng_ctr[lane] = ctr;
            fdist              = dist_b;
            route              = atome_mc::k_route_surface_cross;
            hit_b              = true;
        } else {
            bool                ok2 = false;
            const atome_mc::f64 r2  = atome_mc::splitmix64_next_f64_origin(
                origin, stride, ctr, ok2);
            if (!ok2) {
                status[lane] = atome_mc::k_err_rng_exhausted;
                return;
            }
            bank_rng_ctr[lane] = ctr;
            const atome_mc::f64 nx = bank_x[lane]
                                     + d * atome_mc::ro_load(bank_u + lane);
            const atome_mc::f64 ny = bank_y[lane]
                                     + d * atome_mc::ro_load(bank_v + lane);
            const atome_mc::f64 nz = bank_z[lane]
                                     + d * atome_mc::ro_load(bank_w + lane);
            bank_x[lane] = nx;
            bank_y[lane] = ny;
            bank_z[lane] = nz;
            if (geom_kind == 3U) {
                atome_mc::uint32_t new_mat = cur_mat;
                if (atome_mc::locate_hex_pin_material(nx, ny, hex_params,
                                                      new_mat)) {
                    cur_mat = new_mat;
                }
                if (cur_mat < n_mats && lo + 1U < n_grid) {
                    const atome_mc::uint64_t x0 =
                        static_cast<atome_mc::uint64_t>(cur_mat)
                            * static_cast<atome_mc::uint64_t>(n_grid)
                        + static_cast<atome_mc::uint64_t>(lo);
                    const atome_mc::f64 t0 = atome_mc::ro_load(mat_sigma_t
                                                               + x0);
                    const atome_mc::f64 t1 = atome_mc::ro_load(mat_sigma_t
                                                               + x0 + 1ULL);
                    const atome_mc::f64 a0 = atome_mc::ro_load(mat_sigma_a
                                                               + x0);
                    const atome_mc::f64 a1 = atome_mc::ro_load(mat_sigma_a
                                                               + x0 + 1ULL);
                    const atome_mc::f64 f0 = atome_mc::ro_load(mat_sigma_f
                                                               + x0);
                    const atome_mc::f64 f1 = atome_mc::ro_load(mat_sigma_f
                                                               + x0 + 1ULL);
                    st_loc = t0 + tv * (t1 - t0);
                    const atome_mc::f64 sa_loc = a0 + tv * (a1 - a0);
                    const atome_mc::f64 sf_loc = f0 + tv * (f1 - f0);
                    if (!atome_mc::mc_isfinite(st_loc) || st_loc > smaj) {
                        status[lane] = atome_mc::k_err_majorant;
                        return;
                    }
                    bank_material[lane] = cur_mat;
                    lane_sigma_t[lane]  = st_loc;
                    lane_sigma_a[lane]  = sa_loc;
                    lane_sigma_f[lane]  = sf_loc;
                }
            }
            fdist = d;
            route = (r2 < (st_loc / smaj)) ? atome_mc::k_route_collision
                                           : atome_mc::k_route_xs_lookup;
        }
    } else {
        status[lane] = atome_mc::k_err_invalid_zone;
        return;
    }

    // Score track-length (kind == 0) and collision (kind == 1) tallies.
    if (hid < n_histories && cur_mat < n_mats && lo + 1U < n_grid
        && (fdist > 0.0 || route == atome_mc::k_route_collision)) {
        const atome_mc::uint64_t mg = static_cast<atome_mc::uint64_t>(n_mats)
                                      * static_cast<atome_mc::uint64_t>(n_grid);
        for (atome_mc::uint32_t t = 0U; t < n_tallies; ++t) {
            if (atome_mc::ro_load(tally_cell + t) != cell) {
                continue;
            }
            const atome_mc::uint32_t tk = atome_mc::ro_load(tally_kind + t);
            if (tk == 0U && fdist > 0.0) {
                const atome_mc::uint64_t x0 =
                    static_cast<atome_mc::uint64_t>(t) * mg
                    + static_cast<atome_mc::uint64_t>(cur_mat)
                          * static_cast<atome_mc::uint64_t>(n_grid)
                    + static_cast<atome_mc::uint64_t>(lo);
                const atome_mc::f64 v0 = atome_mc::ro_load(mat_tally_xs + x0);
                const atome_mc::f64 v1 = atome_mc::ro_load(mat_tally_xs + x0
                                                           + 1ULL);
                const atome_mc::f64 xs = v0 + tv * (v1 - v0);
                const atome_mc::uint64_t sidx =
                    static_cast<atome_mc::uint64_t>(t)
                        * static_cast<atome_mc::uint64_t>(n_histories)
                    + static_cast<atome_mc::uint64_t>(hid);
                tally_scratch[sidx] = tally_scratch[sidx]
                                      + weight * fdist * xs;
            } else if (tk == 1U && route == atome_mc::k_route_collision
                       && !hit_b && st_loc > 0.0) {
                const atome_mc::uint64_t x0 =
                    static_cast<atome_mc::uint64_t>(t) * mg
                    + static_cast<atome_mc::uint64_t>(cur_mat)
                          * static_cast<atome_mc::uint64_t>(n_grid)
                    + static_cast<atome_mc::uint64_t>(lo);
                const atome_mc::f64 v0 = atome_mc::ro_load(mat_tally_xs + x0);
                const atome_mc::f64 v1 = atome_mc::ro_load(mat_tally_xs + x0
                                                           + 1ULL);
                const atome_mc::f64 xs = v0 + tv * (v1 - v0);
                const atome_mc::uint64_t sidx =
                    static_cast<atome_mc::uint64_t>(t)
                        * static_cast<atome_mc::uint64_t>(n_histories)
                    + static_cast<atome_mc::uint64_t>(hid);
                tally_scratch[sidx] = tally_scratch[sidx]
                                      + weight * xs / st_loc;
            }
        }
    }

    out_flight_dist[lane] = fdist;
    out_route[lane]       = route;
    status[lane]          = atome_mc::k_ok;
}
