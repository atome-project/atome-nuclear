// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernel: surface_cross.cu.
// Advances particles across boundaries with relative SURFACE_EPS, enforces
// MAX_SURFACE_CROSSINGS, locates entered cells, and writes per-lane signed
// surface-current scratch with zero atomics (--fmad=false --ftz=false).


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


// - tracking constants section                                            - //

namespace atome_mc {

constexpr f64      k_surface_eps           = 1.0e-9;
constexpr uint32_t k_max_surface_crossings = 10000U;

}  // namespace atome_mc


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
        && \pointer(bank_weight, bank_cap, read)
        && \pointer(bank_cell, bank_cap, write)
        && \pointer(bank_material, bank_cap, write)
        && \pointer(lane_crossings, bank_cap, write)
        && \pointer(hit_distance, bank_cap, read)
        && \pointer(hit_sense, bank_cap, read)
        && \pointer(cell_xmin, n_cells, read)
        && \pointer(cell_xmax, n_cells, read)
        && \pointer(cell_ymin, n_cells, read)
        && \pointer(cell_ymax, n_cells, read)
        && \pointer(cell_zmin, n_cells, read)
        && \pointer(cell_zmax, n_cells, read)
        && \pointer(cell_mat, n_cells, read)
        && \pointer(out_route, bank_cap, write)
        && \pointer(out_leaked, bank_cap, write)
        && \pointer(out_current, bank_cap, write)
        && \pointer(status, bank_cap, write)
        && (\forall int i, j; 0 <= i && i < j && j < n;
            queue_in[i] != queue_in[j]);
  ensures each thread tid writes strictly disjoint lane = queue_in[tid]
          entries with zero atomics and deterministic cell location;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void surface_cross(
    const atome_mc::uint32_t* __restrict__ queue_in,
    atome_mc::f64* __restrict__ bank_x,
    atome_mc::f64* __restrict__ bank_y,
    atome_mc::f64* __restrict__ bank_z,
    const atome_mc::f64* __restrict__ bank_u,
    const atome_mc::f64* __restrict__ bank_v,
    const atome_mc::f64* __restrict__ bank_w,
    const atome_mc::f64* __restrict__ bank_weight,
    atome_mc::uint32_t* __restrict__ bank_cell,
    atome_mc::uint32_t* __restrict__ bank_material,
    atome_mc::uint32_t* __restrict__ lane_crossings,
    const atome_mc::f64* __restrict__ hit_distance,
    const atome_mc::uint8_t* __restrict__ hit_sense,
    const atome_mc::f64* __restrict__ cell_xmin,
    const atome_mc::f64* __restrict__ cell_xmax,
    const atome_mc::f64* __restrict__ cell_ymin,
    const atome_mc::f64* __restrict__ cell_ymax,
    const atome_mc::f64* __restrict__ cell_zmin,
    const atome_mc::f64* __restrict__ cell_zmax,
    const atome_mc::uint32_t* __restrict__ cell_mat,
    atome_mc::uint32_t* __restrict__ out_route,
    atome_mc::uint8_t* __restrict__ out_leaked,
    atome_mc::f64* __restrict__ out_current,
    atome_mc::uint32_t* __restrict__ status,
    const atome_mc::uint32_t n_cells,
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

    const atome_mc::uint32_t crossings = lane_crossings[lane];
    if (crossings >= atome_mc::k_max_surface_crossings) {
        status[lane] = atome_mc::k_err_crossing_budget;
        return;
    }

    const atome_mc::f64 dist = atome_mc::ro_load(hit_distance + lane);
    if (!atome_mc::mc_isfinite(dist) || !(dist > 0.0)) {
        status[lane] = atome_mc::k_err_invalid_hit;
        return;
    }

    // Push slightly past the crossed surface (matches
    // CsTracker::cross_surface).
    const atome_mc::f64 scale = (dist > 1.0) ? dist : 1.0;
    const atome_mc::f64 eps   = atome_mc::k_surface_eps * scale;
    const atome_mc::f64 step  = dist + eps;

    const atome_mc::f64 u  = atome_mc::ro_load(bank_u + lane);
    const atome_mc::f64 v  = atome_mc::ro_load(bank_v + lane);
    const atome_mc::f64 w  = atome_mc::ro_load(bank_w + lane);
    const atome_mc::f64 nx = bank_x[lane] + step * u;
    const atome_mc::f64 ny = bank_y[lane] + step * v;
    const atome_mc::f64 nz = bank_z[lane] + step * w;

    bank_x[lane]         = nx;
    bank_y[lane]         = ny;
    bank_z[lane]         = nz;
    lane_crossings[lane] = crossings + 1U;

    // Record signed surface current into per-lane scratch (zero atomics).
    {
        const atome_mc::f64     weight = atome_mc::ro_load(bank_weight + lane);
        const atome_mc::uint8_t sense  = atome_mc::ro_load(hit_sense + lane);
        out_current[lane] = (atome_mc::mc_isfinite(weight) && weight > 0.0)
                                ? ((sense != 0U) ? weight : -weight)
                                : 0.0;
    }

    // Deterministic linear cell location in ascending cell index order,
    // short-circuiting X -> Y -> Z to avoid redundant read-only table loads.
    bool               found      = false;
    atome_mc::uint32_t found_cell = 0U;
    for (atome_mc::uint32_t c = 0U; c < n_cells; ++c) {
        if (nx > atome_mc::ro_load(cell_xmin + c)
            && nx < atome_mc::ro_load(cell_xmax + c)
            && ny > atome_mc::ro_load(cell_ymin + c)
            && ny < atome_mc::ro_load(cell_ymax + c)
            && nz > atome_mc::ro_load(cell_zmin + c)
            && nz < atome_mc::ro_load(cell_zmax + c)) {
            found      = true;
            found_cell = c;
            break;
        }
    }

    if (found) {
        bank_cell[lane]     = found_cell;
        bank_material[lane] = atome_mc::ro_load(cell_mat + found_cell);
        out_route[lane]     = atome_mc::k_route_xs_lookup;
        out_leaked[lane]    = 0U;
    } else {
        out_route[lane]  = atome_mc::k_route_terminated;
        out_leaked[lane] = 1U;
    }
    status[lane] = atome_mc::k_ok;
}
