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
