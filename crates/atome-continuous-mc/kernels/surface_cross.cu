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


// - csg geometry helpers section                                          - //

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

namespace atome_mc {

inline constexpr f64 k_parallel_eps = 1.0e-300;
[[nodiscard]] __device__ __forceinline__ bool locate_cell_csg(
    const uint32_t geom_kind,
    const f64      px,
    const f64      py,
    const f64      pz,
    const f64* __restrict__ surf_params,
    const uint32_t* __restrict__ cell_mat,
    const f64* __restrict__ hex_params,
    const uint32_t n_surf,
    uint32_t&      out_cell,
    uint32_t&      out_mat)
{
    if (!mc_isfinite(px) || !mc_isfinite(py) || !mc_isfinite(pz)) {
        return false;
    }
    if (geom_kind == 0U) {
        if (n_surf < 2U) {
            return false;
        }
        const uint32_t n_cells = n_surf - 1U;
        for (uint32_t c = 0U; c < n_cells; ++c) {
            const f64 x0 = ro_load(surf_params + c);
            const f64 x1 = ro_load(surf_params + c + 1U);
            if ((px - x0) > 0.0 && (px - x1) < 0.0) {
                out_cell = c;
                out_mat  = ro_load(cell_mat + c);
                return true;
            }
        }
        return false;
    }
    if (geom_kind == 1U || geom_kind == 3U) {
        const f64 r2 = px * px + py * py + pz * pz;
        if (!mc_isfinite(r2)) {
            return false;
        }
        for (uint32_t c = 0U; c < n_surf; ++c) {
            const f64 rad  = ro_load(surf_params + c);
            const f64 rad2 = rad * rad;
            const bool inside = (c == 0U)
                                    ? ((r2 - rad2) < 0.0)
                                    : (((r2 - ro_load(surf_params + c - 1U)
                                                  * ro_load(surf_params + c - 1U))
                                        > 0.0)
                                       && ((r2 - rad2) < 0.0));
            if (inside) {
                out_cell = c;
                if (geom_kind == 3U && c == 0U) {
                    uint32_t pmat = ro_load(cell_mat + 0U);
                    if (locate_hex_pin_material(px, py, hex_params, pmat)) {
                        out_mat = pmat;
                        return true;
                    }
                }
                out_mat = ro_load(cell_mat + c);
                return true;
            }
        }
        return false;
    }
    if (geom_kind == 2U) {
        for (uint32_t c = 0U; c < n_surf; ++c) {
            const uint32_t b = c * 6U;
            if (px > ro_load(surf_params + b + 0U)
                && px < ro_load(surf_params + b + 1U)
                && py > ro_load(surf_params + b + 2U)
                && py < ro_load(surf_params + b + 3U)
                && pz > ro_load(surf_params + b + 4U)
                && pz < ro_load(surf_params + b + 5U)) {
                out_cell = c;
                out_mat  = ro_load(cell_mat + c);
                return true;
            }
        }
        return false;
    }
    return false;
}

// Computes smallest positive ray-sphere intersection distance for origin-
// centered sphere of radius `rad` (matches Sphere::intersect).
[[nodiscard]] __device__ __forceinline__ bool intersect_sphere_origin(
    const f64 ox,
    const f64 oy,
    const f64 oz,
    const f64 du,
    const f64 dv,
    const f64 dw,
    const f64 rad,
    f64&      out_t)
{
    const f64 b    = ox * du + oy * dv + oz * dw;
    const f64 c    = (ox * ox + oy * oy + oz * oz) - rad * rad;
    const f64 disc = b * b - c;
    if (disc < 0.0) {
        return false;
    }
    const f64 s  = mc_sqrt(disc);
    const f64 t0 = -b - s;
    const f64 t1 = -b + s;
    if (t0 > 0.0) {
        out_t = t0;
        return true;
    }
    if (t1 > 0.0) {
        out_t = t1;
        return true;
    }
    return false;
}

}  // namespace atome_mc


// - csg distance and crossing kernels section                             - //

/*@
  context_everywhere n > 0 && bank_cap > 0;
  requires \pointer(queue_in, n, read)
        && \pointer(bank_x, bank_cap, read)
        && \pointer(bank_y, bank_cap, read)
        && \pointer(bank_z, bank_cap, read)
        && \pointer(bank_u, bank_cap, read)
        && \pointer(bank_v, bank_cap, read)
        && \pointer(bank_w, bank_cap, read)
        && \pointer(bank_cell, bank_cap, read)
        && \pointer(lane_lo, bank_cap, read)
        && \pointer(lane_t, bank_cap, read)
        && \pointer(surf_params, n_surf_buf, read)
        && \pointer(majorant_grid, n_grid, read)
        && \pointer(out_dist_boundary, bank_cap, write)
        && \pointer(out_hit_sense, bank_cap, write)
        && \pointer(out_hit_surface, bank_cap, write)
        && \pointer(out_zone, bank_cap, write)
        && \pointer(out_sigma_maj, bank_cap, write)
        && \pointer(status, bank_cap, write)
        && (\forall int i, j; 0 <= i && i < j && j < n;
            queue_in[i] != queue_in[j]);
  ensures each thread tid writes strictly disjoint lane = queue_in[tid]
          geometry queries with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void geom_distance_csg(
    const atome_mc::uint32_t* __restrict__ queue_in,
    const atome_mc::f64* __restrict__ bank_x,
    const atome_mc::f64* __restrict__ bank_y,
    const atome_mc::f64* __restrict__ bank_z,
    const atome_mc::f64* __restrict__ bank_u,
    const atome_mc::f64* __restrict__ bank_v,
    const atome_mc::f64* __restrict__ bank_w,
    const atome_mc::uint32_t* __restrict__ bank_cell,
    const atome_mc::uint32_t* __restrict__ lane_lo,
    const atome_mc::f64* __restrict__ lane_t,
    const atome_mc::f64* __restrict__ surf_params,
    const atome_mc::f64* __restrict__ majorant_grid,
    atome_mc::f64* __restrict__ out_dist_boundary,
    atome_mc::uint8_t* __restrict__ out_hit_sense,
    atome_mc::uint32_t* __restrict__ out_hit_surface,
    atome_mc::uint8_t* __restrict__ out_zone,
    atome_mc::f64* __restrict__ out_sigma_maj,
    atome_mc::uint32_t* __restrict__ status,
    const atome_mc::uint32_t geom_kind,
    const atome_mc::uint32_t n_surf,
    const atome_mc::uint32_t n_surf_buf,
    const atome_mc::uint32_t n_grid,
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
    (void)n_surf_buf;

    const atome_mc::f64      ox   = atome_mc::ro_load(bank_x + lane);
    const atome_mc::f64      oy   = atome_mc::ro_load(bank_y + lane);
    const atome_mc::f64      oz   = atome_mc::ro_load(bank_z + lane);
    const atome_mc::f64      du   = atome_mc::ro_load(bank_u + lane);
    const atome_mc::f64      dv   = atome_mc::ro_load(bank_v + lane);
    const atome_mc::f64      dw   = atome_mc::ro_load(bank_w + lane);
    const atome_mc::uint32_t cell = atome_mc::ro_load(bank_cell + lane);

    bool               found   = false;
    atome_mc::f64      best_t  = 0.0;
    atome_mc::uint32_t best_s  = 0U;
    atome_mc::uint8_t  sense   = 1U;
    atome_mc::uint8_t  zone    = 0U;
    atome_mc::f64      sig_maj = 0.0;

    if (geom_kind == 0U) {
        if (atome_mc::mc_fabs(du) >= atome_mc::k_parallel_eps) {
            for (atome_mc::uint32_t s = 0U; s < n_surf; ++s) {
                const atome_mc::f64 x_p = atome_mc::ro_load(surf_params + s);
                const atome_mc::f64 t   = (x_p - ox) / du;
                if (t > 0.0 && (!found || t < best_t)) {
                    found  = true;
                    best_t = t;
                    best_s = s;
                    sense  = (du > 0.0) ? 1U : 0U;
                }
            }
        }
    } else if (geom_kind == 1U || geom_kind == 3U) {
        if (geom_kind == 3U && cell == 0U && n_surf > 0U) {
            zone = 1U;
            const atome_mc::uint32_t lo = atome_mc::ro_load(lane_lo + lane);
            const atome_mc::f64      tv = atome_mc::ro_load(lane_t + lane);
            if (lo + 1U < n_grid) {
                const atome_mc::f64 m0 = atome_mc::ro_load(majorant_grid + lo);
                const atome_mc::f64 m1 = atome_mc::ro_load(majorant_grid + lo
                                                           + 1U);
                sig_maj = m0 + tv * (m1 - m0);
            }
            const atome_mc::f64 r0 = atome_mc::ro_load(surf_params + 0U);
            atome_mc::f64       t  = 0.0;
            if (atome_mc::intersect_sphere_origin(ox, oy, oz, du, dv, dw, r0,
                                                  t)) {
                found  = true;
                best_t = t;
                best_s = 0U;
                sense  = 1U;
            }
        } else {
            for (atome_mc::uint32_t s = 0U; s < n_surf; ++s) {
                const atome_mc::f64 rad = atome_mc::ro_load(surf_params + s);
                atome_mc::f64       t   = 0.0;
                if (atome_mc::intersect_sphere_origin(ox, oy, oz, du, dv, dw,
                                                      rad, t)
                    && (!found || t < best_t)) {
                    const atome_mc::f64 sc  = (t > 1.0) ? t : 1.0;
                    const atome_mc::f64 stp = t + atome_mc::k_surface_eps * sc;
                    const atome_mc::f64 px  = ox + stp * du;
                    const atome_mc::f64 py  = oy + stp * dv;
                    const atome_mc::f64 pz  = oz + stp * dw;
                    found                   = true;
                    best_t                  = t;
                    best_s                  = s;
                    sense = ((px * px + py * py + pz * pz - rad * rad) > 0.0)
                                ? 1U
                                : 0U;
                }
            }
        }
    } else if (geom_kind == 2U && cell < n_surf) {
        const atome_mc::uint32_t b    = cell * 6U;
        const atome_mc::f64      lo_v[3] = {
            atome_mc::ro_load(surf_params + b + 0U),
            atome_mc::ro_load(surf_params + b + 2U),
            atome_mc::ro_load(surf_params + b + 4U),
        };
        const atome_mc::f64 hi_v[3] = {
            atome_mc::ro_load(surf_params + b + 1U),
            atome_mc::ro_load(surf_params + b + 3U),
            atome_mc::ro_load(surf_params + b + 5U),
        };
        const atome_mc::f64 pos[3] = {ox, oy, oz};
        const atome_mc::f64 dir[3] = {du, dv, dw};
        for (atome_mc::uint32_t ax = 0U; ax < 3U; ++ax) {
            if (atome_mc::mc_fabs(dir[ax]) < atome_mc::k_parallel_eps) {
                continue;
            }
            const atome_mc::f64      plane = (dir[ax] > 0.0) ? hi_v[ax]
                                                             : lo_v[ax];
            const atome_mc::f64      t     = (plane - pos[ax]) / dir[ax];
            const atome_mc::uint32_t s_id  = ax * 2U + ((dir[ax] > 0.0) ? 1U : 0U);
            if (t > 0.0 && (!found || t < best_t)) {
                found  = true;
                best_t = t;
                best_s = s_id;
                sense  = (dir[ax] > 0.0) ? 1U : 0U;
            }
        }
    }

    out_dist_boundary[lane] = found ? best_t : -1.0;
    out_hit_sense[lane]     = sense;
    out_hit_surface[lane]   = best_s;
    out_zone[lane]          = zone;
    out_sigma_maj[lane]     = sig_maj;
    status[lane]            = atome_mc::k_ok;
}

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
        && \pointer(lane_history_id, bank_cap, read)
        && \pointer(lane_crossings, bank_cap, write)
        && \pointer(lane_route, bank_cap, write)
        && \pointer(hit_distance, bank_cap, read)
        && \pointer(hit_sense, bank_cap, read)
        && \pointer(hit_surface, bank_cap, read)
        && \pointer(surf_params, n_surf_buf, read)
        && \pointer(cell_mat, n_cells, read)
        && \pointer(hex_params, 7, read)
        && \pointer(tally_kind, n_tallies_buf, read)
        && \pointer(tally_cell, n_tallies_buf, read)
        && \pointer(tally_surface, n_tallies_buf, read)
        && \pointer(tally_scratch, n_tally_scratch, write)
        && \pointer(lane_leaked, bank_cap, write)
        && \pointer(status, bank_cap, write)
        && (\forall int i, j; 0 <= i && i < j && j < n;
            queue_in[i] != queue_in[j]);
  ensures each thread tid mutates strictly disjoint lane = queue_in[tid]
          and history_id slots with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void surface_cross_csg(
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
    const atome_mc::uint32_t* __restrict__ lane_history_id,
    atome_mc::uint32_t* __restrict__ lane_crossings,
    atome_mc::uint32_t* __restrict__ lane_route,
    const atome_mc::f64* __restrict__ hit_distance,
    const atome_mc::uint8_t* __restrict__ hit_sense,
    const atome_mc::uint32_t* __restrict__ hit_surface,
    const atome_mc::f64* __restrict__ surf_params,
    const atome_mc::uint32_t* __restrict__ cell_mat,
    const atome_mc::f64* __restrict__ hex_params,
    const atome_mc::uint32_t* __restrict__ tally_kind,
    const atome_mc::uint32_t* __restrict__ tally_cell,
    const atome_mc::uint32_t* __restrict__ tally_surface,
    atome_mc::f64* __restrict__ tally_scratch,
    atome_mc::f64* __restrict__ lane_leaked,
    atome_mc::uint32_t* __restrict__ status,
    const atome_mc::uint32_t geom_kind,
    const atome_mc::uint32_t n_surf,
    const atome_mc::uint32_t n_surf_buf,
    const atome_mc::uint32_t n_cells,
    const atome_mc::uint32_t n_tallies,
    const atome_mc::uint32_t n_tallies_buf,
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
    (void)n_surf_buf;
    (void)n_cells;
    (void)n_tallies_buf;
    (void)n_tally_scratch;

    if (lane_route[lane] != atome_mc::k_route_surface_cross) {
        return;
    }
    const atome_mc::uint32_t crossings = lane_crossings[lane];
    if (crossings >= atome_mc::k_max_surface_crossings) {
        status[lane] = atome_mc::k_err_crossing_budget;
        return;
    }
    const atome_mc::f64 dist = atome_mc::ro_load(hit_distance + lane);
    if (!atome_mc::mc_isfinite(dist) || !(dist > 0.0)) {
        // No boundary ahead: particle escaped to vacuum.
        const atome_mc::uint32_t hid = atome_mc::ro_load(lane_history_id
                                                         + lane);
        if (hid < n_histories) {
            lane_leaked[hid] = 1.0;
        }
        lane_route[lane] = atome_mc::k_route_terminated;
        status[lane]     = atome_mc::k_ok;
        return;
    }

    const atome_mc::uint32_t prev_cell = bank_cell[lane];
    const atome_mc::uint32_t surf_id   = atome_mc::ro_load(hit_surface + lane);
    const atome_mc::uint8_t  sense     = atome_mc::ro_load(hit_sense + lane);
    const atome_mc::f64      weight    = atome_mc::ro_load(bank_weight + lane);
    const atome_mc::uint32_t hid = atome_mc::ro_load(lane_history_id + lane);

    // Score surface-current tallies (kind == 2) on the exited cell before move.
    if (weight > 0.0 && atome_mc::mc_isfinite(weight) && hid < n_histories) {
        const atome_mc::f64 signed_w = (sense != 0U) ? weight : -weight;
        for (atome_mc::uint32_t t = 0U; t < n_tallies; ++t) {
            if (atome_mc::ro_load(tally_kind + t) == 2U
                && atome_mc::ro_load(tally_cell + t) == prev_cell
                && atome_mc::ro_load(tally_surface + t) == surf_id) {
                const atome_mc::uint64_t idx =
                    static_cast<atome_mc::uint64_t>(t)
                        * static_cast<atome_mc::uint64_t>(n_histories)
                    + static_cast<atome_mc::uint64_t>(hid);
                tally_scratch[idx] = tally_scratch[idx] + signed_w;
            }
        }
    }

    const atome_mc::f64 scale = (dist > 1.0) ? dist : 1.0;
    const atome_mc::f64 step  = dist + atome_mc::k_surface_eps * scale;
    const atome_mc::f64 nx    = bank_x[lane]
                             + step * atome_mc::ro_load(bank_u + lane);
    const atome_mc::f64 ny = bank_y[lane]
                             + step * atome_mc::ro_load(bank_v + lane);
    const atome_mc::f64 nz = bank_z[lane]
                             + step * atome_mc::ro_load(bank_w + lane);
    bank_x[lane]         = nx;
    bank_y[lane]         = ny;
    bank_z[lane]         = nz;
    lane_crossings[lane] = crossings + 1U;

    atome_mc::uint32_t new_cell = 0U;
    atome_mc::uint32_t new_mat  = 0U;
    if (atome_mc::locate_cell_csg(geom_kind, nx, ny, nz, surf_params, cell_mat,
                                  hex_params, n_surf, new_cell, new_mat)) {
        bank_cell[lane]     = new_cell;
        bank_material[lane] = new_mat;
        lane_route[lane]    = atome_mc::k_route_xs_lookup;
    } else {
        if (hid < n_histories) {
            lane_leaked[hid] = 1.0;
        }
        lane_route[lane] = atome_mc::k_route_terminated;
    }
    status[lane] = atome_mc::k_ok;
}
