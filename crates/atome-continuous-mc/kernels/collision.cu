// SPDX-License-Identifier: MIT
// Self-contained header-free CUDA C++20 kernel: collision.cu.
// Samples analog capture, fission multiplicity, and infinite-mass isotropic
// elastic scatter in exact transport::collision draw order (outcome, mu, phi)
// with per-lane tally scratch and zero atomics (--fmad=false --ftz=false).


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
    return (x - x) == 0.0;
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

[[nodiscard]] __device__ __forceinline__ uint64_t splitmix64_mix(uint64_t z)
{
    z = (z ^ (z >> 30U)) * k_splitmix_mix1;
    z = (z ^ (z >> 27U)) * k_splitmix_mix2;
    return z ^ (z >> 31U);
}

[[nodiscard]] __device__ __forceinline__ uint64_t
splitmix64_origin(const uint64_t seed, const uint64_t base)
{
    return seed + base * k_splitmix_golden;
}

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


// - collision constants section                                           - //

namespace atome_mc {

inline constexpr f64      k_pi     = 3.14159265358979323846264338327950288;
inline constexpr f64      k_two_pi = 6.28318530717958647692528676655900576;
inline constexpr f64      k_sqrt_3 = 1.73205080756887729352744634150587237;
inline constexpr f64      k_max_fission_nu = 16.0;
inline constexpr uint32_t k_max_collisions = 10000U;

[[nodiscard]] __device__ __forceinline__ f64 clamp_unit(const f64 x)
{
    return (x < 0.0) ? 0.0 : ((x > 1.0) ? 1.0 : x);
}

}  // namespace atome_mc


// - kernels section                                                       - //

/*@
  context_everywhere n > 0 && bank_cap > 0;
  requires \pointer(queue_in, n, read)
        && \pointer(bank_u, bank_cap, write)
        && \pointer(bank_v, bank_cap, write)
        && \pointer(bank_w, bank_cap, write)
        && \pointer(bank_weight, bank_cap, read)
        && \pointer(bank_rng_base, bank_cap, read)
        && \pointer(bank_rng_stride, bank_cap, read)
        && \pointer(bank_rng_ctr, bank_cap, write)
        && \pointer(lane_collisions, bank_cap, write)
        && \pointer(lane_sigma_t, bank_cap, read)
        && \pointer(lane_sigma_a, bank_cap, read)
        && \pointer(lane_sigma_f, bank_cap, read)
        && \pointer(lane_sigma_rx, bank_cap, read)
        && \pointer(out_route, bank_cap, write)
        && \pointer(out_secondaries, bank_cap, write)
        && \pointer(out_tally_contrib, bank_cap, write)
        && \pointer(status, bank_cap, write)
        && (\forall int i, j; 0 <= i && i < j && j < n;
            queue_in[i] != queue_in[j]);
  ensures each thread tid writes strictly disjoint lane = queue_in[tid]
          entries with zero atomics and exact outcome/mu/phi RNG draw order;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void collision(
    const atome_mc::uint32_t* __restrict__ queue_in,
    atome_mc::f64* __restrict__ bank_u,
    atome_mc::f64* __restrict__ bank_v,
    atome_mc::f64* __restrict__ bank_w,
    const atome_mc::f64* __restrict__ bank_weight,
    const atome_mc::uint64_t* __restrict__ bank_rng_base,
    const atome_mc::uint64_t* __restrict__ bank_rng_stride,
    atome_mc::uint64_t* __restrict__ bank_rng_ctr,
    atome_mc::uint32_t* __restrict__ lane_collisions,
    const atome_mc::f64* __restrict__ lane_sigma_t,
    const atome_mc::f64* __restrict__ lane_sigma_a,
    const atome_mc::f64* __restrict__ lane_sigma_f,
    const atome_mc::f64* __restrict__ lane_sigma_rx,
    atome_mc::uint32_t* __restrict__ out_route,
    atome_mc::uint32_t* __restrict__ out_secondaries,
    atome_mc::f64* __restrict__ out_tally_contrib,
    atome_mc::uint32_t* __restrict__ status,
    const atome_mc::f64      fission_nu,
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

    const atome_mc::f64 st = atome_mc::ro_load(lane_sigma_t + lane);
    const atome_mc::f64 sa = atome_mc::ro_load(lane_sigma_a + lane);
    const atome_mc::f64 sf = atome_mc::ro_load(lane_sigma_f + lane);
    const atome_mc::f64 rx = atome_mc::ro_load(lane_sigma_rx + lane);

    if (!atome_mc::mc_isfinite(st) || !atome_mc::mc_isfinite(rx) || !(st > 0.0)
        || !(0.0 <= sf && sf <= sa && sa <= st) || !(rx >= 0.0)) {
        status[lane] = atome_mc::k_err_invalid_xs;
        return;
    }

    if (!atome_mc::mc_isfinite(fission_nu)
        || fission_nu > atome_mc::k_max_fission_nu) {
        status[lane] = atome_mc::k_err_invalid_nu;
        return;
    }

    const atome_mc::uint32_t next_coll = lane_collisions[lane] + 1U;
    if (next_coll >= atome_mc::k_max_collisions) {
        status[lane] = atome_mc::k_err_collision_budget;
        return;
    }

    const atome_mc::uint64_t origin = atome_mc::splitmix64_origin(
        seed, atome_mc::ro_load(bank_rng_base + lane));
    const atome_mc::uint64_t stride = atome_mc::ro_load(bank_rng_stride
                                                        + lane);
    atome_mc::uint64_t       ctr    = bank_rng_ctr[lane];

    // Validated invariant 0 <= sf <= sa <= st and st > 0 eliminates redundant
    // intermediate clamps while keeping exact bit-identical probabilities.
    const atome_mc::f64 p_fission = atome_mc::clamp_unit(sf / st);
    const atome_mc::f64 p_capture = atome_mc::clamp_unit((sa - sf) / st);
    const atome_mc::f64 p_sum     = p_fission + p_capture;
    const atome_mc::f64 p_absorb  = (p_sum < 1.0) ? p_sum : 1.0;

    bool                ok_out = false;
    const atome_mc::f64 draw   = atome_mc::splitmix64_next_f64_origin(origin,
                                                                      stride,
                                                                      ctr,
                                                                      ok_out);
    if (!ok_out) {
        status[lane] = atome_mc::k_err_rng_exhausted;
        return;
    }

    // Collision estimator contribution: exact left-to-right (weight * rx) /
    // st.
    const atome_mc::f64 contrib = (atome_mc::ro_load(bank_weight + lane) * rx)
                                  / st;

    if (draw < p_fission) {
        if (fission_nu < 0.0) {
            // Explicit fail-closed mode when fission is unsupported.
            status[lane] = atome_mc::k_err_fission_unsupported;
            return;
        }
        if (fission_nu == 0.0) {
            // Fixed-source mode: fission channel degrades to capture.
            lane_collisions[lane]   = next_coll;
            bank_rng_ctr[lane]      = ctr;
            out_tally_contrib[lane] = contrib;
            out_secondaries[lane]   = 0U;
            out_route[lane]         = atome_mc::k_route_terminated;
            status[lane]            = atome_mc::k_ok;
            return;
        }

        // Eigenvalue mode: floor(nu) + Bernoulli(nu - floor(nu)).
        const atome_mc::uint32_t base_u = static_cast<atome_mc::uint32_t>(
            fission_nu);
        const atome_mc::f64 frac  = fission_nu
                                    - static_cast<atome_mc::f64>(base_u);
        bool                ok_nu = false;
        const atome_mc::f64 r_nu = atome_mc::splitmix64_next_f64_origin(origin,
                                                                        stride,
                                                                        ctr,
                                                                        ok_nu);
        if (!ok_nu) {
            status[lane] = atome_mc::k_err_rng_exhausted;
            return;
        }
        const atome_mc::uint32_t extra = (r_nu < frac) ? 1U : 0U;
        lane_collisions[lane]          = next_coll;
        bank_rng_ctr[lane]             = ctr;
        out_tally_contrib[lane]        = contrib;
        out_secondaries[lane]          = base_u + extra;
        out_route[lane]                = atome_mc::k_route_fission_bank;
        status[lane]                   = atome_mc::k_ok;
        return;
    }

    if (draw < p_absorb) {
        lane_collisions[lane]   = next_coll;
        bank_rng_ctr[lane]      = ctr;
        out_tally_contrib[lane] = contrib;
        out_secondaries[lane]   = 0U;
        out_route[lane]         = atome_mc::k_route_terminated;
        status[lane]            = atome_mc::k_ok;
        return;
    }

    // Elastic scatter: draw mu, then phi (exact transport::collision order).
    bool                ok_mu = false;
    const atome_mc::f64 r_mu  = atome_mc::splitmix64_next_f64_origin(origin,
                                                                     stride,
                                                                     ctr,
                                                                     ok_mu);
    if (!ok_mu) {
        status[lane] = atome_mc::k_err_rng_exhausted;
        return;
    }
    bool                ok_phi = false;
    const atome_mc::f64 r_phi  = atome_mc::splitmix64_next_f64_origin(origin,
                                                                      stride,
                                                                      ctr,
                                                                      ok_phi);
    if (!ok_phi) {
        status[lane] = atome_mc::k_err_rng_exhausted;
        return;
    }

    const atome_mc::f64 mu        = 2.0 * r_mu - 1.0;
    const atome_mc::f64 phi       = atome_mc::k_two_pi * r_phi;
    const atome_mc::f64 sin_theta = atome_mc::mc_sqrt(1.0 - mu * mu);
    const atome_mc::f64 raw_u     = sin_theta * atome_mc::mc_cos(phi);
    const atome_mc::f64 raw_v     = sin_theta * atome_mc::mc_sin(phi);
    const atome_mc::f64 raw_w     = mu;
    const atome_mc::f64 norm = atome_mc::mc_sqrt(raw_u * raw_u + raw_v * raw_v
                                                 + raw_w * raw_w);

    bank_u[lane]            = raw_u / norm;
    bank_v[lane]            = raw_v / norm;
    bank_w[lane]            = raw_w / norm;
    lane_collisions[lane]   = next_coll;
    bank_rng_ctr[lane]      = ctr;
    out_tally_contrib[lane] = contrib;
    out_secondaries[lane]   = 0U;
    out_route[lane]         = atome_mc::k_route_xs_lookup;
    status[lane]            = atome_mc::k_ok;
}


// - device-resident transport helpers section                             - //

namespace atome_mc {

inline constexpr f64 k_mev_to_ev        = 1.0e6;
inline constexpr f64 k_gamma_squeeze_e  = 2.718281828462;
inline constexpr f64 k_euler_e          = 2.71828182845904523536028747135266250;
inline constexpr f64 k_min_positive_f64 = 2.2250738585072014e-308;

// Branchless pole-safe orthonormal rotation (Duff et al. 2017), matching
// transport::collision::rotate_direction_with_sin bit-for-bit.
__device__ __forceinline__ void rotate_dir_pole_safe(
    const f64 iu,
    const f64 iv,
    const f64 iw,
    const f64 mu_lab,
    const f64 sin_theta,
    const f64 phi,
    f64&      out_u,
    f64&      out_v,
    f64&      out_w)
{
    const f64 c1   = sin_theta * mc_cos(phi);
    const f64 c2   = sin_theta * mc_sin(phi);
    const f64 sign = (iw < 0.0) ? -1.0 : 1.0;
    const f64 a    = -1.0 / (sign + iw);
    const f64 b    = iu * iv * a;
    const f64 ru   = mu_lab * iu + c1 * (1.0 + sign * iu * iu * a) + c2 * b;
    const f64 rv   = mu_lab * iv + c1 * (sign * b)
                     + c2 * (sign + iv * iv * a);
    const f64 rw   = mu_lab * iw - c1 * (sign * iu) - c2 * iv;
    const f64 n2   = ru * ru + rv * rv + rw * rw;
    const f64 inv  = (mc_fabs(n2 - 1.0) < 1.0e-7) ? (0.5 * (3.0 - n2))
                                                  : (1.0 / mc_sqrt(n2));
    out_u          = ru * inv;
    out_v          = rv * inv;
    out_w          = rw * inv;
}

// Trig-free Gamma(3/2, 1) rejection sampler matching sample_gamma_3_2.
[[nodiscard]] __device__ __forceinline__ f64 sample_watt_e_ev(
    const uint64_t origin,
    const uint64_t stride,
    uint64_t&      ctr,
    const f64      a_mev,
    const f64      b_inv_mev,
    bool&          ok)
{
    f64 g = 1.5;
    ok    = false;
    for (uint32_t iter = 0U; iter < 10000U; ++iter) {
        bool      ok1 = false;
        const f64 u1  = splitmix64_next_f64_origin(origin, stride, ctr, ok1);
        if (!ok1) {
            return 0.0;
        }
        bool      ok2 = false;
        const f64 u2  = splitmix64_next_f64_origin(origin, stride, ctr, ok2);
        if (!ok2) {
            return 0.0;
        }
        const f64 u2_sq = u2 * u2;
        if (u2_sq > k_gamma_squeeze_e * u1) {
            continue;
        }
        const f64 v = 1.0 - u1;
        const f64 y = (-mc_log(v) > 0.0) ? -mc_log(v) : 0.0;
        if (u2_sq <= k_euler_e * y * v) {
            g  = 1.5 * y;
            ok = true;
            break;
        }
    }
    if (!ok) {
        return 0.0;
    }
    bool      ok_m = false;
    const f64 um   = splitmix64_next_f64_origin(origin, stride, ctr, ok_m);
    if (!ok_m) {
        ok = false;
        return 0.0;
    }
    const f64 w     = a_mev * g;
    const f64 mu    = 2.0 * um - 1.0;
    const f64 ef    = 0.25 * a_mev * a_mev * b_inv_mev;
    const f64 cross = 2.0 * mc_sqrt(w * ef);
    const f64 e_mev = w + ef + cross * mu;
    return ((e_mev > k_min_positive_f64) ? e_mev : k_min_positive_f64)
           * k_mev_to_ev;
}

// Inline cell locator for seeding and fission resampling (matches
// surface_cross.cu locate_cell_csg).
[[nodiscard]] __device__ __forceinline__ bool locate_cell_simple(
    const uint32_t geom_kind,
    const f64      px,
    const f64      py,
    const f64      pz,
    const f64* __restrict__ surf_params,
    const uint32_t* __restrict__ cell_mat,
    const uint32_t n_surf,
    uint32_t&      out_cell,
    uint32_t&      out_mat)
{
    if (geom_kind == 0U && n_surf >= 2U) {
        for (uint32_t c = 0U; c + 1U < n_surf; ++c) {
            if ((px - ro_load(surf_params + c)) > 0.0
                && (px - ro_load(surf_params + c + 1U)) < 0.0) {
                out_cell = c;
                out_mat  = ro_load(cell_mat + c);
                return true;
            }
        }
        return false;
    }
    if (geom_kind == 1U || geom_kind == 3U) {
        const f64 r2 = px * px + py * py + pz * pz;
        for (uint32_t c = 0U; c < n_surf; ++c) {
            const f64 rad  = ro_load(surf_params + c);
            const f64 rad2 = rad * rad;
            const bool inside =
                (c == 0U)
                    ? ((r2 - rad2) < 0.0)
                    : (((r2 - ro_load(surf_params + c - 1U)
                                  * ro_load(surf_params + c - 1U))
                        > 0.0)
                       && ((r2 - rad2) < 0.0));
            if (inside) {
                out_cell = c;
                out_mat  = ro_load(cell_mat + c);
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
    }
    return false;
}

}  // namespace atome_mc


// - device-resident loop kernels section                                  - //

/*@
  context_everywhere n > 0 && bank_cap > 0;
  requires \pointer(queue_in, n, read)
        && \pointer(bank_u, bank_cap, write)
        && \pointer(bank_v, bank_cap, write)
        && \pointer(bank_w, bank_cap, write)
        && \pointer(bank_energy, bank_cap, write)
        && \pointer(bank_material, bank_cap, read)
        && \pointer(bank_rng_base, bank_cap, read)
        && \pointer(bank_rng_stride, bank_cap, read)
        && \pointer(bank_rng_ctr, bank_cap, write)
        && \pointer(lane_history_id, bank_cap, read)
        && \pointer(lane_collisions, bank_cap, write)
        && \pointer(lane_route, bank_cap, write)
        && \pointer(lane_sigma_t, bank_cap, read)
        && \pointer(lane_sigma_a, bank_cap, read)
        && \pointer(lane_sigma_f, bank_cap, read)
        && \pointer(lane_lo, bank_cap, read)
        && \pointer(lane_t, bank_cap, read)
        && \pointer(mat_awr, n_mats, read)
        && \pointer(mat_watt_a, n_mats, read)
        && \pointer(mat_watt_b, n_mats, read)
        && \pointer(mat_nu, n_mat_grid, read)
        && \pointer(out_secondaries, n_histories, write)
        && \pointer(out_fission_e, n_histories, write)
        && \pointer(out_fission_f64, n_histories, write)
        && \pointer(out_absorbed_f64, n_histories, write)
        && \pointer(status, bank_cap, write)
        && (\forall int i, j; 0 <= i && i < j && j < n;
            queue_in[i] != queue_in[j]);
  ensures each thread tid mutates strictly disjoint lane = queue_in[tid]
          and history_id slots with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void collision_ce(
    const atome_mc::uint32_t* __restrict__ queue_in,
    atome_mc::f64* __restrict__ bank_u,
    atome_mc::f64* __restrict__ bank_v,
    atome_mc::f64* __restrict__ bank_w,
    atome_mc::f64* __restrict__ bank_energy,
    const atome_mc::uint32_t* __restrict__ bank_material,
    const atome_mc::uint64_t* __restrict__ bank_rng_base,
    const atome_mc::uint64_t* __restrict__ bank_rng_stride,
    atome_mc::uint64_t* __restrict__ bank_rng_ctr,
    const atome_mc::uint32_t* __restrict__ lane_history_id,
    atome_mc::uint32_t* __restrict__ lane_collisions,
    atome_mc::uint32_t* __restrict__ lane_route,
    const atome_mc::f64* __restrict__ lane_sigma_t,
    const atome_mc::f64* __restrict__ lane_sigma_a,
    const atome_mc::f64* __restrict__ lane_sigma_f,
    const atome_mc::uint32_t* __restrict__ lane_lo,
    const atome_mc::f64* __restrict__ lane_t,
    const atome_mc::f64* __restrict__ mat_awr,
    const atome_mc::f64* __restrict__ mat_watt_a,
    const atome_mc::f64* __restrict__ mat_watt_b,
    const atome_mc::f64* __restrict__ mat_nu,
    atome_mc::uint32_t* __restrict__ out_secondaries,
    atome_mc::f64* __restrict__ out_fission_e,
    atome_mc::f64* __restrict__ out_fission_f64,
    atome_mc::f64* __restrict__ out_absorbed_f64,
    atome_mc::uint32_t* __restrict__ status,
    const atome_mc::f64      fission_nu,
    const atome_mc::f64      e_min_ev,
    const atome_mc::f64      e_max_ev,
    const atome_mc::uint64_t seed,
    const atome_mc::uint32_t physics_mode,
    const atome_mc::uint32_t n_grid,
    const atome_mc::uint32_t n_mats,
    const atome_mc::uint32_t n_mat_grid,
    const atome_mc::uint32_t n_histories,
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
    if (lane_route[lane] != atome_mc::k_route_collision) {
        return;
    }

    const atome_mc::f64      st  = atome_mc::ro_load(lane_sigma_t + lane);
    const atome_mc::f64      sa  = atome_mc::ro_load(lane_sigma_a + lane);
    const atome_mc::f64      sf  = atome_mc::ro_load(lane_sigma_f + lane);
    const atome_mc::uint32_t mat = atome_mc::ro_load(bank_material + lane);
    const atome_mc::uint32_t hid = atome_mc::ro_load(lane_history_id + lane);
    if (!(st > 0.0) || !atome_mc::mc_isfinite(st) || mat >= n_mats) {
        status[lane] = atome_mc::k_err_invalid_xs;
        return;
    }
    const atome_mc::uint32_t next_coll = lane_collisions[lane] + 1U;
    if (next_coll >= atome_mc::k_max_collisions) {
        status[lane] = atome_mc::k_err_collision_budget;
        return;
    }
    const atome_mc::uint64_t origin = atome_mc::splitmix64_origin(
        seed, atome_mc::ro_load(bank_rng_base + lane));
    const atome_mc::uint64_t stride = atome_mc::ro_load(bank_rng_stride
                                                        + lane);
    atome_mc::uint64_t ctr = bank_rng_ctr[lane];

    const atome_mc::f64 p_fis = atome_mc::clamp_unit(sf / st);
    const atome_mc::f64 p_cap = atome_mc::clamp_unit((sa - sf) / st);
    const atome_mc::f64 p_sum = p_fis + p_cap;
    const atome_mc::f64 p_abs = (p_sum < 1.0) ? p_sum : 1.0;

    bool                ok_d = false;
    const atome_mc::f64 draw = atome_mc::splitmix64_next_f64_origin(
        origin, stride, ctr, ok_d);
    if (!ok_d) {
        status[lane] = atome_mc::k_err_rng_exhausted;
        return;
    }

    if (draw < p_fis) {
        if (fission_nu == 0.0) {
            if (hid < n_histories) {
                out_absorbed_f64[hid] = 1.0;
            }
            lane_collisions[lane] = next_coll;
            bank_rng_ctr[lane]    = ctr;
            lane_route[lane]      = atome_mc::k_route_terminated;
            status[lane]          = atome_mc::k_ok;
            return;
        }
        atome_mc::f64 nu_eff = fission_nu;
        if (physics_mode == 1U) {
            const atome_mc::uint32_t lo = atome_mc::ro_load(lane_lo + lane);
            const atome_mc::f64      tv = atome_mc::ro_load(lane_t + lane);
            if (lo + 1U < n_grid) {
                const atome_mc::uint64_t idx =
                    static_cast<atome_mc::uint64_t>(mat)
                        * static_cast<atome_mc::uint64_t>(n_grid)
                    + static_cast<atome_mc::uint64_t>(lo);
                const atome_mc::f64 n0     = atome_mc::ro_load(mat_nu + idx);
                const atome_mc::f64 n1     = atome_mc::ro_load(mat_nu + idx
                                                               + 1ULL);
                const atome_mc::f64 nu_tbl = n0 + tv * (n1 - n0);
                if (nu_tbl > 0.0) {
                    nu_eff = nu_tbl;
                }
            }
        }
        if (!atome_mc::mc_isfinite(nu_eff) || nu_eff < 0.0
            || nu_eff > atome_mc::k_max_fission_nu) {
            status[lane] = atome_mc::k_err_invalid_nu;
            return;
        }
        const atome_mc::uint32_t base_u = static_cast<atome_mc::uint32_t>(
            nu_eff);
        const atome_mc::f64 frac  = nu_eff
                                    - static_cast<atome_mc::f64>(base_u);
        bool                ok_nu = false;
        const atome_mc::f64 r_nu  = atome_mc::splitmix64_next_f64_origin(
            origin, stride, ctr, ok_nu);
        if (!ok_nu) {
            status[lane] = atome_mc::k_err_rng_exhausted;
            return;
        }
        const atome_mc::uint32_t sec = base_u + ((r_nu < frac) ? 1U : 0U);
        atome_mc::f64            ef  = bank_energy[lane];
        if (physics_mode == 1U) {
            bool ok_w = false;
            ef        = atome_mc::sample_watt_e_ev(
                origin, stride, ctr, atome_mc::ro_load(mat_watt_a + mat),
                atome_mc::ro_load(mat_watt_b + mat), ok_w);
            if (!ok_w) {
                status[lane] = atome_mc::k_err_rng_exhausted;
                return;
            }
            ef = (ef < e_min_ev) ? e_min_ev : ((ef > e_max_ev) ? e_max_ev : ef);
        }
        if (hid < n_histories) {
            out_secondaries[hid]  = sec;
            out_fission_e[hid]    = ef;
            out_fission_f64[hid]  = static_cast<atome_mc::f64>(sec);
            out_absorbed_f64[hid] = 1.0;
        }
        lane_collisions[lane] = next_coll;
        bank_rng_ctr[lane]    = ctr;
        lane_route[lane]      = atome_mc::k_route_fission_bank;
        status[lane]          = atome_mc::k_ok;
        return;
    }

    if (draw < p_abs) {
        if (hid < n_histories) {
            out_absorbed_f64[hid] = 1.0;
        }
        lane_collisions[lane] = next_coll;
        bank_rng_ctr[lane]    = ctr;
        lane_route[lane]      = atome_mc::k_route_terminated;
        status[lane]          = atome_mc::k_ok;
        return;
    }

    bool                ok_mu = false;
    const atome_mc::f64 r_mu  = atome_mc::splitmix64_next_f64_origin(
        origin, stride, ctr, ok_mu);
    if (!ok_mu) {
        status[lane] = atome_mc::k_err_rng_exhausted;
        return;
    }
    bool                ok_ph = false;
    const atome_mc::f64 r_ph  = atome_mc::splitmix64_next_f64_origin(
        origin, stride, ctr, ok_ph);
    if (!ok_ph) {
        status[lane] = atome_mc::k_err_rng_exhausted;
        return;
    }

    const atome_mc::f64 mu  = 2.0 * r_mu - 1.0;
    const atome_mc::f64 phi = atome_mc::k_two_pi * r_ph;
    if (physics_mode == 0U) {
        const atome_mc::f64 s_th = atome_mc::mc_sqrt(1.0 - mu * mu);
        const atome_mc::f64 ru   = s_th * atome_mc::mc_cos(phi);
        const atome_mc::f64 rv   = s_th * atome_mc::mc_sin(phi);
        const atome_mc::f64 rw   = mu;
        const atome_mc::f64 norm = atome_mc::mc_sqrt(ru * ru + rv * rv
                                                     + rw * rw);
        bank_u[lane]             = ru / norm;
        bank_v[lane]             = rv / norm;
        bank_w[lane]             = rw / norm;
    } else {
        const atome_mc::f64 awr   = atome_mc::ro_load(mat_awr + mat);
        const atome_mc::f64 e_in  = bank_energy[lane];
        const atome_mc::f64 diff  = awr - 1.0;
        const atome_mc::f64 invp  = 1.0 / (awr + 1.0);
        const atome_mc::f64 alpha = (diff * invp) * (diff * invp);
        const atome_mc::f64 s_kin = diff * diff + 2.0 * awr * (1.0 + mu);
        atome_mc::f64       e_out = e_in * s_kin * (invp * invp);
        const atome_mc::f64 e_lo  = alpha * e_in;
        e_out = (e_out < e_lo) ? e_lo : ((e_out > e_in) ? e_in : e_out);
        e_out = (e_out < e_min_ev) ? e_min_ev
                                   : ((e_out > e_max_ev) ? e_max_ev : e_out);
        const atome_mc::f64 denom = atome_mc::mc_sqrt(s_kin);
        const atome_mc::f64 s_cm  = atome_mc::mc_sqrt((1.0 - mu * mu) > 0.0
                                                          ? (1.0 - mu * mu)
                                                          : 0.0);
        atome_mc::f64 mu_lab = 0.0;
        atome_mc::f64 s_lab  = 1.0;
        if (denom > 1.0e-300) {
            mu_lab = (1.0 + awr * mu) / denom;
            mu_lab = (mu_lab < -1.0) ? -1.0 : ((mu_lab > 1.0) ? 1.0 : mu_lab);
            s_lab  = (awr * s_cm) / denom;
            s_lab  = (s_lab < 0.0) ? 0.0 : ((s_lab > 1.0) ? 1.0 : s_lab);
        }
        atome_mc::f64 nu = 0.0;
        atome_mc::f64 nv = 0.0;
        atome_mc::f64 nw = 0.0;
        atome_mc::rotate_dir_pole_safe(bank_u[lane], bank_v[lane], bank_w[lane],
                                       mu_lab, s_lab, phi, nu, nv, nw);
        bank_u[lane]      = nu;
        bank_v[lane]      = nv;
        bank_w[lane]      = nw;
        bank_energy[lane] = e_out;
    }

    lane_collisions[lane] = next_coll;
    bank_rng_ctr[lane]    = ctr;
    lane_route[lane]      = atome_mc::k_route_xs_lookup;
    status[lane]          = atome_mc::k_ok;
}

/*@
  context_everywhere n > 0 && bank_cap > 0;
  requires \pointer(queue_in, n, read)
        && \pointer(lane_route, bank_cap, read)
        && \pointer(out_keep_flags, n, write);
  ensures each thread tid writes strictly disjoint out_keep_flags[tid];
@*/
extern "C" __global__ __launch_bounds__(256, 2) void build_round_flags(
    const atome_mc::uint32_t* __restrict__ queue_in,
    const atome_mc::uint32_t* __restrict__ lane_route,
    atome_mc::uint8_t* __restrict__ out_keep_flags,
    const atome_mc::uint32_t bank_cap,
    const atome_mc::uint32_t n)
{
    const atome_mc::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) {
        return;
    }
    const atome_mc::uint32_t lane = atome_mc::ro_load(queue_in + tid);
    if (lane >= bank_cap) {
        out_keep_flags[tid] = 0U;
        return;
    }
    out_keep_flags[tid] =
        (atome_mc::ro_load(lane_route + lane) == atome_mc::k_route_xs_lookup)
            ? 1U
            : 0U;
}

/*@
  context_everywhere n > 0 && bank_cap > 0;
  requires \pointer(queue_in, n, read)
        && \pointer(lane_route, bank_cap, read)
        && \pointer(out_keep_flags, n, write);
  ensures each thread tid writes strictly disjoint out_keep_flags[tid];
@*/
extern "C" __global__ __launch_bounds__(256, 2) void build_collision_flags(
    const atome_mc::uint32_t* __restrict__ queue_in,
    const atome_mc::uint32_t* __restrict__ lane_route,
    atome_mc::uint8_t* __restrict__ out_keep_flags,
    const atome_mc::uint32_t bank_cap,
    const atome_mc::uint32_t n)
{
    const atome_mc::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) {
        return;
    }
    const atome_mc::uint32_t lane = atome_mc::ro_load(queue_in + tid);
    if (lane >= bank_cap) {
        out_keep_flags[tid] = 0U;
        return;
    }
    out_keep_flags[tid] =
        (atome_mc::ro_load(lane_route + lane) == atome_mc::k_route_collision)
            ? 1U
            : 0U;
}

/*@
  context_everywhere n > 0;
  requires \pointer(bank_x, n, write)
        && \pointer(bank_y, n, write)
        && \pointer(bank_z, n, write)
        && \pointer(bank_u, n, write)
        && \pointer(bank_v, n, write)
        && \pointer(bank_w, n, write)
        && \pointer(bank_energy, n, write)
        && \pointer(bank_weight, n, write)
        && \pointer(bank_cell, n, write)
        && \pointer(bank_material, n, write)
        && \pointer(bank_rng_base, n, write)
        && \pointer(bank_rng_stride, n, write)
        && \pointer(bank_rng_ctr, n, write)
        && \pointer(lane_history_id, n, write)
        && \pointer(lane_crossings, n, write)
        && \pointer(lane_collisions, n, write)
        && \pointer(lane_route, n, write)
        && \pointer(queue_out, n, write)
        && \pointer(surf_params, n_surf_buf, read)
        && \pointer(cell_mat, n_cells, read)
        && \pointer(status, n, write);
  ensures each thread tid initializes strictly disjoint slot tid with zero
          atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void seed_source_bank(
    atome_mc::f64* __restrict__ bank_x,
    atome_mc::f64* __restrict__ bank_y,
    atome_mc::f64* __restrict__ bank_z,
    atome_mc::f64* __restrict__ bank_u,
    atome_mc::f64* __restrict__ bank_v,
    atome_mc::f64* __restrict__ bank_w,
    atome_mc::f64* __restrict__ bank_energy,
    atome_mc::f64* __restrict__ bank_weight,
    atome_mc::uint32_t* __restrict__ bank_cell,
    atome_mc::uint32_t* __restrict__ bank_material,
    atome_mc::uint64_t* __restrict__ bank_rng_base,
    atome_mc::uint64_t* __restrict__ bank_rng_stride,
    atome_mc::uint64_t* __restrict__ bank_rng_ctr,
    atome_mc::uint32_t* __restrict__ lane_history_id,
    atome_mc::uint32_t* __restrict__ lane_crossings,
    atome_mc::uint32_t* __restrict__ lane_collisions,
    atome_mc::uint32_t* __restrict__ lane_route,
    atome_mc::uint32_t* __restrict__ queue_out,
    const atome_mc::f64* __restrict__ surf_params,
    const atome_mc::uint32_t* __restrict__ cell_mat,
    atome_mc::uint32_t* __restrict__ status,
    const atome_mc::f64      src_x,
    const atome_mc::f64      src_y,
    const atome_mc::f64      src_z,
    const atome_mc::f64      src_u,
    const atome_mc::f64      src_v,
    const atome_mc::f64      src_w,
    const atome_mc::f64      src_energy,
    const atome_mc::uint64_t seed,
    const atome_mc::uint64_t batch_base,
    const atome_mc::uint64_t rng_stride,
    const atome_mc::uint32_t src_kind,
    const atome_mc::uint32_t geom_kind,
    const atome_mc::uint32_t n_surf,
    const atome_mc::uint32_t n_surf_buf,
    const atome_mc::uint32_t n_cells,
    const atome_mc::uint32_t n)
{
    const atome_mc::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) {
        return;
    }
    (void)n_surf_buf;
    (void)n_cells;

    const atome_mc::uint64_t base = batch_base
                                    + static_cast<atome_mc::uint64_t>(tid)
                                          * rng_stride;
    atome_mc::uint64_t ctr = 0ULL;
    atome_mc::f64      du  = src_u;
    atome_mc::f64      dv  = src_v;
    atome_mc::f64      dw  = src_w;
    if (src_kind == 0U) {
        const atome_mc::uint64_t origin = atome_mc::splitmix64_origin(seed,
                                                                      base);
        bool                     ok1    = false;
        bool                     ok2    = false;
        const atome_mc::f64      r1     = atome_mc::splitmix64_next_f64_origin(
            origin, rng_stride, ctr, ok1);
        const atome_mc::f64 r2 = atome_mc::splitmix64_next_f64_origin(
            origin, rng_stride, ctr, ok2);
        if (!ok1 || !ok2) {
            status[tid] = atome_mc::k_err_rng_exhausted;
            return;
        }
        const atome_mc::f64 mu   = 2.0 * r1 - 1.0;
        const atome_mc::f64 phi  = atome_mc::k_two_pi * r2;
        const atome_mc::f64 s_th = atome_mc::mc_sqrt(1.0 - mu * mu);
        du                       = s_th * atome_mc::mc_cos(phi);
        dv                       = s_th * atome_mc::mc_sin(phi);
        dw                       = mu;
        const atome_mc::f64 norm = atome_mc::mc_sqrt(du * du + dv * dv
                                                     + dw * dw);
        du                       = du / norm;
        dv                       = dv / norm;
        dw                       = dw / norm;
    }

    atome_mc::uint32_t cell = 0U;
    atome_mc::uint32_t mat  = 0U;
    if (!atome_mc::locate_cell_simple(geom_kind, src_x, src_y, src_z,
                                      surf_params, cell_mat, n_surf, cell,
                                      mat)) {
        status[tid] = atome_mc::k_err_invalid_zone;
        return;
    }

    bank_x[tid]          = src_x;
    bank_y[tid]          = src_y;
    bank_z[tid]          = src_z;
    bank_u[tid]          = du;
    bank_v[tid]          = dv;
    bank_w[tid]          = dw;
    bank_energy[tid]     = src_energy;
    bank_weight[tid]     = 1.0;
    bank_cell[tid]       = cell;
    bank_material[tid]   = mat;
    bank_rng_base[tid]   = base;
    bank_rng_stride[tid] = rng_stride;
    bank_rng_ctr[tid]    = ctr;
    lane_history_id[tid] = tid;
    lane_crossings[tid]  = 0U;
    lane_collisions[tid] = 0U;
    lane_route[tid]      = atome_mc::k_route_xs_lookup;
    queue_out[tid]       = tid;
    status[tid]          = atome_mc::k_ok;
}

/*@
  context_everywhere n > 0 && n_blocks > 0;
  requires \pointer(in_vals, n, read)
        && \pointer(out_prefix, n + 1, write)
        && \pointer(block_sums, n_blocks, write);
  ensures intra-block exclusive scan in shared memory with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void scan_u32_blocks(
    const atome_mc::uint32_t* __restrict__ in_vals,
    atome_mc::uint32_t* __restrict__ out_prefix,
    atome_mc::uint32_t* __restrict__ block_sums,
    const atome_mc::uint32_t n,
    const atome_mc::uint32_t n_blocks)
{
    __shared__ atome_mc::uint32_t s_data[256];
    const atome_mc::uint32_t      bid = blockIdx.x;
    const atome_mc::uint32_t      lid = threadIdx.x;
    const atome_mc::uint32_t      idx = bid * blockDim.x + lid;
    const atome_mc::uint32_t      val = (idx < n) ? in_vals[idx] : 0U;
    s_data[lid]                       = val;
    __syncthreads();
    for (atome_mc::uint32_t stride = 1U; stride < blockDim.x; stride <<= 1U) {
        atome_mc::uint32_t add_v = 0U;
        if (lid >= stride) {
            add_v = s_data[lid - stride];
        }
        __syncthreads();
        if (lid >= stride) {
            s_data[lid] = s_data[lid] + add_v;
        }
        __syncthreads();
    }
    const atome_mc::uint32_t incl = s_data[lid];
    if (idx < n) {
        out_prefix[idx] = incl - val;
    }
    if (lid == blockDim.x - 1U && bid < n_blocks) {
        block_sums[bid] = incl;
    }
}

/*@
  context_everywhere n_blocks > 0;
  requires \pointer(block_sums, n_blocks, read)
        && \pointer(block_offsets, n_blocks, write)
        && \pointer(out_total, 1, write);
  ensures single-thread deterministic scan of block_sums with zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void scan_u32_top(
    const atome_mc::uint32_t* __restrict__ block_sums,
    atome_mc::uint32_t* __restrict__ block_offsets,
    atome_mc::uint32_t* __restrict__ out_total,
    const atome_mc::uint32_t n_blocks)
{
    if (blockIdx.x == 0U && threadIdx.x == 0U) {
        atome_mc::uint32_t acc = 0U;
        for (atome_mc::uint32_t b = 0U; b < n_blocks; ++b) {
            block_offsets[b] = acc;
            acc              = acc + block_sums[b];
        }
        out_total[0] = acc;
    }
}

/*@
  context_everywhere n > 0 && n_blocks > 0;
  requires \pointer(block_offsets, n_blocks, read)
        && \pointer(out_total, 1, read)
        && \pointer(out_prefix, n + 1, write);
  ensures each thread tid adds its block offset to out_prefix[tid];
@*/
extern "C" __global__ __launch_bounds__(256, 2) void scan_u32_add(
    const atome_mc::uint32_t* __restrict__ block_offsets,
    const atome_mc::uint32_t* __restrict__ out_total,
    atome_mc::uint32_t* __restrict__ out_prefix,
    const atome_mc::uint32_t n,
    const atome_mc::uint32_t n_blocks)
{
    const atome_mc::uint32_t bid = blockIdx.x;
    const atome_mc::uint32_t idx = bid * blockDim.x + threadIdx.x;
    if (idx < n && bid < n_blocks) {
        out_prefix[idx] = out_prefix[idx] + block_offsets[bid];
    }
    if (idx == 0U) {
        out_prefix[n] = out_total[0];
    }
}

/*@
  context_everywhere n > 0;
  requires \pointer(src_x, n, read)
        && \pointer(src_y, n, read)
        && \pointer(src_z, n, read)
        && \pointer(src_fission_e, n, read)
        && \pointer(fis_prefix, n + 1, read)
        && \pointer(dst_x, n, write)
        && \pointer(dst_y, n, write)
        && \pointer(dst_z, n, write)
        && \pointer(dst_u, n, write)
        && \pointer(dst_v, n, write)
        && \pointer(dst_w, n, write)
        && \pointer(dst_energy, n, write)
        && \pointer(dst_weight, n, write)
        && \pointer(dst_cell, n, write)
        && \pointer(dst_material, n, write)
        && \pointer(dst_rng_base, n, write)
        && \pointer(dst_rng_stride, n, write)
        && \pointer(dst_rng_ctr, n, write)
        && \pointer(lane_history_id, n, write)
        && \pointer(lane_crossings, n, write)
        && \pointer(lane_collisions, n, write)
        && \pointer(lane_route, n, write)
        && \pointer(queue_out, n, write)
        && \pointer(surf_params, n_surf_buf, read)
        && \pointer(cell_mat, n_cells, read)
        && \pointer(status, n, write);
  ensures each thread tid writes strictly disjoint destination slot tid with
          zero atomics;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void resample_fission_bank(
    const atome_mc::f64* __restrict__ src_x,
    const atome_mc::f64* __restrict__ src_y,
    const atome_mc::f64* __restrict__ src_z,
    const atome_mc::f64* __restrict__ src_fission_e,
    const atome_mc::uint32_t* __restrict__ fis_prefix,
    atome_mc::f64* __restrict__ dst_x,
    atome_mc::f64* __restrict__ dst_y,
    atome_mc::f64* __restrict__ dst_z,
    atome_mc::f64* __restrict__ dst_u,
    atome_mc::f64* __restrict__ dst_v,
    atome_mc::f64* __restrict__ dst_w,
    atome_mc::f64* __restrict__ dst_energy,
    atome_mc::f64* __restrict__ dst_weight,
    atome_mc::uint32_t* __restrict__ dst_cell,
    atome_mc::uint32_t* __restrict__ dst_material,
    atome_mc::uint64_t* __restrict__ dst_rng_base,
    atome_mc::uint64_t* __restrict__ dst_rng_stride,
    atome_mc::uint64_t* __restrict__ dst_rng_ctr,
    atome_mc::uint32_t* __restrict__ lane_history_id,
    atome_mc::uint32_t* __restrict__ lane_crossings,
    atome_mc::uint32_t* __restrict__ lane_collisions,
    atome_mc::uint32_t* __restrict__ lane_route,
    atome_mc::uint32_t* __restrict__ queue_out,
    const atome_mc::f64* __restrict__ surf_params,
    const atome_mc::uint32_t* __restrict__ cell_mat,
    atome_mc::uint32_t* __restrict__ status,
    const atome_mc::uint64_t seed,
    const atome_mc::uint64_t bank_rng_base,
    const atome_mc::uint64_t next_batch_base,
    const atome_mc::uint64_t rng_stride,
    const atome_mc::uint32_t geom_kind,
    const atome_mc::uint32_t n_surf,
    const atome_mc::uint32_t n_surf_buf,
    const atome_mc::uint32_t n_cells,
    const atome_mc::uint32_t n)
{
    const atome_mc::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n) {
        return;
    }
    (void)n_surf_buf;
    (void)n_cells;

    const atome_mc::uint32_t total = fis_prefix[n];
    if (total == 0U) {
        status[tid] = atome_mc::k_err_empty_reduction;
        return;
    }

    const atome_mc::uint64_t s_base = bank_rng_base
                                      + static_cast<atome_mc::uint64_t>(tid)
                                            * 3ULL;
    const atome_mc::uint64_t origin = atome_mc::splitmix64_origin(seed, s_base);
    atome_mc::uint64_t       ctr    = 0ULL;
    bool                     ok0    = false;
    bool                     ok1    = false;
    bool                     ok2    = false;
    const atome_mc::f64      u_sel  = atome_mc::splitmix64_next_f64_origin(
        origin, 4ULL, ctr, ok0);
    const atome_mc::f64 u_mu = atome_mc::splitmix64_next_f64_origin(
        origin, 4ULL, ctr, ok1);
    const atome_mc::f64 u_phi = atome_mc::splitmix64_next_f64_origin(
        origin, 4ULL, ctr, ok2);
    if (!ok0 || !ok1 || !ok2) {
        status[tid] = atome_mc::k_err_rng_exhausted;
        return;
    }

    // Binary search exclusive prefix sums for parent history owning `slot`.
    atome_mc::uint32_t slot = static_cast<atome_mc::uint32_t>(
        u_sel * static_cast<atome_mc::f64>(total));
    if (slot >= total) {
        slot = total - 1U;
    }
    atome_mc::uint32_t lo = 0U;
    atome_mc::uint32_t hi = n;
    while ((hi - lo) > 1U) {
        const atome_mc::uint32_t mid = lo + ((hi - lo) >> 1U);
        const bool               le  = (fis_prefix[mid] <= slot);
        lo                           = le ? mid : lo;
        hi                           = le ? hi : mid;
    }

    const atome_mc::f64 px   = src_x[lo];
    const atome_mc::f64 py   = src_y[lo];
    const atome_mc::f64 pz   = src_z[lo];
    const atome_mc::f64 mu   = 2.0 * u_mu - 1.0;
    const atome_mc::f64 phi  = atome_mc::k_two_pi * u_phi;
    const atome_mc::f64 s_th = atome_mc::mc_sqrt(1.0 - mu * mu);
    atome_mc::f64       du   = s_th * atome_mc::mc_cos(phi);
    atome_mc::f64       dv   = s_th * atome_mc::mc_sin(phi);
    atome_mc::f64       dw   = mu;
    const atome_mc::f64 norm = atome_mc::mc_sqrt(du * du + dv * dv + dw * dw);
    du                       = du / norm;
    dv                       = dv / norm;
    dw                       = dw / norm;

    atome_mc::uint32_t cell = 0U;
    atome_mc::uint32_t mat  = 0U;
    if (!atome_mc::locate_cell_simple(geom_kind, px, py, pz, surf_params,
                                      cell_mat, n_surf, cell, mat)) {
        status[tid] = atome_mc::k_err_invalid_zone;
        return;
    }

    dst_x[tid]           = px;
    dst_y[tid]           = py;
    dst_z[tid]           = pz;
    dst_u[tid]           = du;
    dst_v[tid]           = dv;
    dst_w[tid]           = dw;
    dst_energy[tid]      = src_fission_e[lo];
    dst_weight[tid]      = 1.0;
    dst_cell[tid]        = cell;
    dst_material[tid]    = mat;
    dst_rng_base[tid]    = next_batch_base
                           + static_cast<atome_mc::uint64_t>(tid) * rng_stride;
    dst_rng_stride[tid]  = rng_stride;
    dst_rng_ctr[tid]     = 0ULL;
    lane_history_id[tid] = tid;
    lane_crossings[tid]  = 0U;
    lane_collisions[tid] = 0U;
    lane_route[tid]      = atome_mc::k_route_xs_lookup;
    queue_out[tid]       = tid;
    status[tid]          = atome_mc::k_ok;
}
