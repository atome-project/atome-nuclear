// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernel: xs_lookup.cu.
// Event-based unionized continuous-energy cross-section lookup with
// branchless binary search, read-only __ldg cache loads, coalesced SoA
// access, and non-contracted IEEE-754 FP64 linear interpolation
// (--fmad=false --ftz=false --prec-div=true --prec-sqrt=true).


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


// - kernels section                                                       - //

/*@
  context_everywhere n > 0 && bank_cap > 0;
  requires \pointer(queue_in, n, read)
        && \pointer(bank_energy, bank_cap, read)
        && \pointer(bank_material, bank_cap, read)
        && \pointer(union_grid, n_grid, read)
        && \pointer(mat_sigma_t, n_materials * n_grid, read)
        && \pointer(mat_sigma_a, n_materials * n_grid, read)
        && \pointer(mat_sigma_f, n_materials * n_grid, read)
        && \pointer(out_sigma_t, bank_cap, write)
        && \pointer(out_sigma_a, bank_cap, write)
        && \pointer(out_sigma_f, bank_cap, write)
        && \pointer(out_lo, bank_cap, write)
        && \pointer(out_t, bank_cap, write)
        && \pointer(queue_out, n, write)
        && \pointer(status, bank_cap, write)
        && (\forall int i, j; 0 <= i && i < j && j < n;
            queue_in[i] != queue_in[j]);
  ensures each thread tid writes strictly disjoint queue_out[tid] and
          per-lane outputs at lane = queue_in[tid] with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void xs_lookup(
    const atome_mc::uint32_t* __restrict__ queue_in,
    const atome_mc::f64* __restrict__ bank_energy,
    const atome_mc::uint32_t* __restrict__ bank_material,
    const atome_mc::f64* __restrict__ union_grid,
    const atome_mc::f64* __restrict__ mat_sigma_t,
    const atome_mc::f64* __restrict__ mat_sigma_a,
    const atome_mc::f64* __restrict__ mat_sigma_f,
    atome_mc::f64* __restrict__ out_sigma_t,
    atome_mc::f64* __restrict__ out_sigma_a,
    atome_mc::f64* __restrict__ out_sigma_f,
    atome_mc::uint32_t* __restrict__ out_lo,
    atome_mc::f64* __restrict__ out_t,
    atome_mc::uint32_t* __restrict__ queue_out,
    atome_mc::uint32_t* __restrict__ status,
    const atome_mc::uint32_t n_grid,
    const atome_mc::uint32_t n_materials,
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

    if (n_grid < 2U) {
        status[lane] = atome_mc::k_err_xs_grid;
        return;
    }

    // Hoisted uniform grid bounds (shared across the entire grid).
    const atome_mc::uint32_t last  = n_grid - 1U;
    const atome_mc::f64      g_min = atome_mc::ro_load(union_grid);
    const atome_mc::f64      g_max = atome_mc::ro_load(union_grid + last);

    const atome_mc::uint32_t mat = atome_mc::ro_load(bank_material + lane);
    if (mat >= n_materials) {
        status[lane] = atome_mc::k_err_xs_material;
        return;
    }

    const atome_mc::f64 energy = atome_mc::ro_load(bank_energy + lane);
    if (!atome_mc::mc_isfinite(g_min) || !atome_mc::mc_isfinite(g_max)
        || !(energy >= g_min && energy <= g_max)) {
        status[lane] = atome_mc::k_err_xs_energy;
        return;
    }

    // Branchless binary search matching atome_mc_kernel::search::GridSearch:
    // invariant union_grid[lo] <= energy <= union_grid[hi], tie rule <=.
    // Terminates with hi == lo + 1U for every valid grid (n_grid >= 2).
    atome_mc::uint32_t lo = 0U;
    atome_mc::f64      t  = 0.0;
    {
        atome_mc::uint32_t hi = last;
        while ((hi - lo) > 1U) {
            const atome_mc::uint32_t mid = lo + ((hi - lo) >> 1U);
            const atome_mc::f64      g   = atome_mc::ro_load(union_grid + mid);
            const bool               le  = (g <= energy);
            lo                           = le ? mid : lo;
            hi                           = le ? hi : mid;
        }
        const atome_mc::f64 g0   = atome_mc::ro_load(union_grid + lo);
        const atome_mc::f64 g1   = atome_mc::ro_load(union_grid + lo + 1U);
        const atome_mc::f64 span = g1 - g0;
        if (!atome_mc::mc_isfinite(span) || !(span > 0.0)) {
            status[lane] = atome_mc::k_err_xs_grid;
            return;
        }
        t = (energy - g0) / span;
        t = (t < 0.0) ? 0.0 : ((t > 1.0) ? 1.0 : t);
    }

    // Single bracket lookup across all 3 reaction channels in one pass:
    // exact unfused linear interpolation v0 + t * (v1 - v0).
    const atome_mc::uint64_t i0 = static_cast<atome_mc::uint64_t>(mat)
                                      * static_cast<atome_mc::uint64_t>(n_grid)
                                  + static_cast<atome_mc::uint64_t>(lo);

    const atome_mc::f64 st0 = atome_mc::ro_load(mat_sigma_t + i0);
    const atome_mc::f64 st1 = atome_mc::ro_load(mat_sigma_t + i0 + 1ULL);
    const atome_mc::f64 st  = st0 + t * (st1 - st0);

    const atome_mc::f64 sa0 = atome_mc::ro_load(mat_sigma_a + i0);
    const atome_mc::f64 sa1 = atome_mc::ro_load(mat_sigma_a + i0 + 1ULL);
    const atome_mc::f64 sa  = sa0 + t * (sa1 - sa0);

    const atome_mc::f64 sf0 = atome_mc::ro_load(mat_sigma_f + i0);
    const atome_mc::f64 sf1 = atome_mc::ro_load(mat_sigma_f + i0 + 1ULL);
    const atome_mc::f64 sf  = sf0 + t * (sf1 - sf0);

    // Finite st + chained 0 <= sf <= sa <= st proves all 3 values finite
    // and physically ordered (IEEE-754 comparisons with NaN evaluate false).
    if (!atome_mc::mc_isfinite(st) || !(0.0 <= sf && sf <= sa && sa <= st)) {
        status[lane] = atome_mc::k_err_xs_values;
        return;
    }

    // Publish complete scratch atomically with respect to lane status.
    out_sigma_t[lane] = st;
    out_sigma_a[lane] = sa;
    out_sigma_f[lane] = sf;
    out_lo[lane]      = lo;
    out_t[lane]       = t;
    queue_out[tid]    = lane;
    status[lane]      = atome_mc::k_ok;
}

/*@
  context_everywhere n > 0 && bank_cap > 0 && n_bins > 0;
  requires \pointer(queue_in, n, read)
        && \pointer(bank_energy, bank_cap, read)
        && \pointer(bank_material, bank_cap, read)
        && \pointer(union_grid, n_grid, read)
        && \pointer(hash_offsets, n_bins + 1, read)
        && \pointer(mat_sigma_t, n_materials * n_grid, read)
        && \pointer(mat_sigma_a, n_materials * n_grid, read)
        && \pointer(mat_sigma_f, n_materials * n_grid, read)
        && \pointer(out_sigma_t, bank_cap, write)
        && \pointer(out_sigma_a, bank_cap, write)
        && \pointer(out_sigma_f, bank_cap, write)
        && \pointer(out_lo, bank_cap, write)
        && \pointer(out_t, bank_cap, write)
        && \pointer(queue_out, n, write)
        && \pointer(status, bank_cap, write)
        && (\forall int i, j; 0 <= i && i < j && j < n;
            queue_in[i] != queue_in[j]);
  ensures each thread tid writes strictly disjoint queue_out[tid] and
          per-lane outputs at lane = queue_in[tid] with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void xs_lookup_hashed(
    const atome_mc::uint32_t* __restrict__ queue_in,
    const atome_mc::f64* __restrict__ bank_energy,
    const atome_mc::uint32_t* __restrict__ bank_material,
    const atome_mc::f64* __restrict__ union_grid,
    const atome_mc::uint32_t* __restrict__ hash_offsets,
    const atome_mc::f64* __restrict__ mat_sigma_t,
    const atome_mc::f64* __restrict__ mat_sigma_a,
    const atome_mc::f64* __restrict__ mat_sigma_f,
    atome_mc::f64* __restrict__ out_sigma_t,
    atome_mc::f64* __restrict__ out_sigma_a,
    atome_mc::f64* __restrict__ out_sigma_f,
    atome_mc::uint32_t* __restrict__ out_lo,
    atome_mc::f64* __restrict__ out_t,
    atome_mc::uint32_t* __restrict__ queue_out,
    atome_mc::uint32_t* __restrict__ status,
    const atome_mc::f64 ln_e_min,
    const atome_mc::f64 inv_dln,
    const atome_mc::uint32_t n_bins,
    const atome_mc::uint32_t n_grid,
    const atome_mc::uint32_t n_materials,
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

    if (n_grid < 2U || n_bins == 0U || !atome_mc::mc_isfinite(ln_e_min)
        || !atome_mc::mc_isfinite(inv_dln) || !(inv_dln > 0.0)) {
        status[lane] = atome_mc::k_err_xs_grid;
        return;
    }

    const atome_mc::uint32_t last  = n_grid - 1U;
    const atome_mc::f64      g_min = atome_mc::ro_load(union_grid);
    const atome_mc::f64      g_max = atome_mc::ro_load(union_grid + last);
    if (!atome_mc::mc_isfinite(g_min) || !atome_mc::mc_isfinite(g_max)
        || !(g_min > 0.0)) {
        status[lane] = atome_mc::k_err_xs_grid;
        return;
    }

    const atome_mc::uint32_t mat = atome_mc::ro_load(bank_material + lane);
    if (mat >= n_materials) {
        status[lane] = atome_mc::k_err_xs_material;
        return;
    }

    const atome_mc::f64 energy = atome_mc::ro_load(bank_energy + lane);
    if (!(energy >= g_min && energy <= g_max)) {
        status[lane] = atome_mc::k_err_xs_energy;
        return;
    }

    // Equal-lethargy hash bin lookup with 1-ULP boundary guard matching
    // atome_mc_kernel::search::LogHashGrid::bracket (0 ULP vs xs_lookup).
    const atome_mc::f64 raw = (atome_mc::mc_log(energy) - ln_e_min) * inv_dln;
    atome_mc::uint32_t  bin = 0U;
    if (raw > 0.0) {
        const atome_mc::f64 max_b = static_cast<atome_mc::f64>(n_bins - 1U);
        const atome_mc::f64 clamp = (raw >= max_b) ? max_b : raw;
        bin                       = static_cast<atome_mc::uint32_t>(clamp);
    }

    atome_mc::uint32_t       lo  = atome_mc::ro_load(hash_offsets + bin);
    const atome_mc::uint32_t h1  = atome_mc::ro_load(hash_offsets + bin + 1U);
    atome_mc::uint32_t       hi  = (h1 < last) ? (h1 + 1U) : last;
    if (lo > last || atome_mc::ro_load(union_grid + lo) > energy) {
        lo = 0U;
    }
    if (hi > last || atome_mc::ro_load(union_grid + hi) < energy) {
        hi = last;
    } else if (hi < last && atome_mc::ro_load(union_grid + hi) <= energy) {
        hi = hi + 1U;
    }
    if (lo >= hi) {
        if (lo == last && hi == last) {
            lo = last - 1U;
        } else {
            lo = 0U;
            hi = last;
        }
    }

    atome_mc::f64 t = 0.0;
    {
        while ((hi - lo) > 1U) {
            const atome_mc::uint32_t mid = lo + ((hi - lo) >> 1U);
            const atome_mc::f64      g   = atome_mc::ro_load(union_grid + mid);
            const bool               le  = (g <= energy);
            lo                           = le ? mid : lo;
            hi                           = le ? hi : mid;
        }
        const atome_mc::f64 g0   = atome_mc::ro_load(union_grid + lo);
        const atome_mc::f64 g1   = atome_mc::ro_load(union_grid + lo + 1U);
        const atome_mc::f64 span = g1 - g0;
        if (!atome_mc::mc_isfinite(span) || !(span > 0.0)) {
            status[lane] = atome_mc::k_err_xs_grid;
            return;
        }
        t = (energy - g0) / span;
        t = (t < 0.0) ? 0.0 : ((t > 1.0) ? 1.0 : t);
    }

    const atome_mc::uint64_t i0 = static_cast<atome_mc::uint64_t>(mat)
                                      * static_cast<atome_mc::uint64_t>(n_grid)
                                  + static_cast<atome_mc::uint64_t>(lo);

    const atome_mc::f64 st0 = atome_mc::ro_load(mat_sigma_t + i0);
    const atome_mc::f64 st1 = atome_mc::ro_load(mat_sigma_t + i0 + 1ULL);
    const atome_mc::f64 st  = st0 + t * (st1 - st0);

    const atome_mc::f64 sa0 = atome_mc::ro_load(mat_sigma_a + i0);
    const atome_mc::f64 sa1 = atome_mc::ro_load(mat_sigma_a + i0 + 1ULL);
    const atome_mc::f64 sa  = sa0 + t * (sa1 - sa0);

    const atome_mc::f64 sf0 = atome_mc::ro_load(mat_sigma_f + i0);
    const atome_mc::f64 sf1 = atome_mc::ro_load(mat_sigma_f + i0 + 1ULL);
    const atome_mc::f64 sf  = sf0 + t * (sf1 - sf0);

    if (!atome_mc::mc_isfinite(st) || !(0.0 <= sf && sf <= sa && sa <= st)) {
        status[lane] = atome_mc::k_err_xs_values;
        return;
    }

    out_sigma_t[lane] = st;
    out_sigma_a[lane] = sa;
    out_sigma_f[lane] = sf;
    out_lo[lane]      = lo;
    out_t[lane]       = t;
    queue_out[tid]    = lane;
    status[lane]      = atome_mc::k_ok;
}

// - energy bucket key kernel section                                      - //

/*@
  context_everywhere n > 0 && bank_cap > 0;
  requires \pointer(queue_in, n, read)
        && \pointer(bank_energy, bank_cap, read)
        && \pointer(out_keys, n, write);
  ensures each thread tid writes strictly disjoint out_keys[tid] with zero
          atomics for on-device energy-sorting ablations;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void energy_bucket_keys(
    const atome_mc::uint32_t* __restrict__ queue_in,
    const atome_mc::f64* __restrict__ bank_energy,
    atome_mc::uint32_t* __restrict__ out_keys,
    const atome_mc::f64      ln_e_min,
    const atome_mc::f64      inv_dln,
    const atome_mc::uint32_t n_bins,
    const atome_mc::uint32_t bank_cap,
    const atome_mc::uint32_t n)
{
    const atome_mc::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) {
        return;
    }
    const atome_mc::uint32_t lane = atome_mc::ro_load(queue_in + tid);
    if (lane >= bank_cap || n_bins == 0U) {
        out_keys[tid] = 0U;
        return;
    }
    const atome_mc::f64 e = atome_mc::ro_load(bank_energy + lane);
    if (!(e > 0.0) || !atome_mc::mc_isfinite(e)) {
        out_keys[tid] = 0U;
        return;
    }
    const atome_mc::f64 raw   = (atome_mc::mc_log(e) - ln_e_min) * inv_dln;
    const atome_mc::f64 max_b = static_cast<atome_mc::f64>(n_bins - 1U);
    if (raw <= 0.0) {
        out_keys[tid] = 0U;
    } else if (raw >= max_b) {
        out_keys[tid] = n_bins - 1U;
    } else {
        out_keys[tid] = static_cast<atome_mc::uint32_t>(raw);
    }
}

/*@
  context_everywhere n > 0;
  requires \pointer(keys, n, read)
        && \pointer(out_flags, n, write);
  ensures each thread tid writes strictly disjoint out_flags[tid] = (bit==0)
          with zero atomics for on-device stable radix energy sorting;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void energy_bit_flag(
    const atome_mc::uint32_t* __restrict__ keys,
    atome_mc::uint8_t* __restrict__ out_flags,
    const atome_mc::uint32_t bit,
    const atome_mc::uint32_t n)
{
    const atome_mc::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) {
        return;
    }
    const atome_mc::uint32_t k = atome_mc::ro_load(keys + tid);
    out_flags[tid]             = (((k >> bit) & 1U) == 0U) ? 1U : 0U;
}

/*@
  context_everywhere n > 0;
  requires \pointer(q_in, n, read)
        && \pointer(keys_in, n, read)
        && \pointer(zero_flags, n, read)
        && \pointer(zero_offsets, n + 1, read)
        && \pointer(q_out, n, write)
        && \pointer(keys_out, n, write);
  ensures each thread tid scatters to a unique deterministic permutation index
          with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void energy_bit_scatter(
    const atome_mc::uint32_t* __restrict__ q_in,
    const atome_mc::uint32_t* __restrict__ keys_in,
    const atome_mc::uint8_t* __restrict__ zero_flags,
    const atome_mc::uint32_t* __restrict__ zero_offsets,
    atome_mc::uint32_t* __restrict__ q_out,
    atome_mc::uint32_t* __restrict__ keys_out,
    const atome_mc::uint32_t n_zeros,
    const atome_mc::uint32_t n)
{
    const atome_mc::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) {
        return;
    }
    const atome_mc::uint8_t  is_zero = atome_mc::ro_load(zero_flags + tid);
    const atome_mc::uint32_t z_off   = atome_mc::ro_load(zero_offsets + tid);
    const atome_mc::uint32_t pos =
        (is_zero != 0U) ? z_off : (n_zeros + (tid - z_off));
    if (pos < n) {
        q_out[pos]    = atome_mc::ro_load(q_in + tid);
        keys_out[pos] = atome_mc::ro_load(keys_in + tid);
    }
}
