// SPDX-License-Identifier: MIT
// Symbolic ExprDag harness compiling all 6 live atome-mc CUDA C++20 kernels
// (`xs_lookup.cu`, `advance_track.cu`, `surface_cross.cu`, `collision.cu`,
// `compact_queue.cu`, `reduce_tallies.cu`) with `atome_mc::f64 = opgraph::Real64`.
//
// Each subcommand resets the global arena, injects symbolic input leaves,
// runs the unmodified CUDA kernel under host-side CTA emulation (including
// permuted CTA arrival schedules), and emits canonical `OUT`, `META`, `MUT`,
// and `TRACE` lines verified by `opgraph/tests/opgraph_equiv.rs`.

#include "cuda_host_shim.h"
#include "expr_dag.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>


// - types and math overrides section                                      - //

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
using f64      = opgraph::Real64;

}  // namespace atome_mc

#define ATOME_MC_CUDA_MATH_DEFINED
namespace atome_mc {

template <class T>
[[nodiscard]] __device__ __forceinline__ T ro_load(const T* ptr)
{
    return *ptr;
}

[[nodiscard]] __device__ __forceinline__ bool mc_isfinite(const f64 x)
{
    return opgraph::isfinite(x);
}

[[nodiscard]] __device__ __forceinline__ f64 mc_fabs(const f64 x)
{
    return opgraph::fabs(x);
}

[[nodiscard]] __device__ __forceinline__ f64 mc_log(const f64 x)
{
    return opgraph::log(x);
}

[[nodiscard]] __device__ __forceinline__ f64 mc_sqrt(const f64 x)
{
    return opgraph::sqrt(x);
}

[[nodiscard]] __device__ __forceinline__ f64 mc_sin(const f64 x)
{
    return opgraph::sin(x);
}

[[nodiscard]] __device__ __forceinline__ f64 mc_cos(const f64 x)
{
    return opgraph::cos(x);
}

[[nodiscard]] __device__ __forceinline__ f64
mc_bits_to_f64(const uint64_t bits)
{
    return opgraph::Real64::from_bits(bits);
}

}  // namespace atome_mc

// Include all 6 live unmodified CUDA C++20 kernel sources.
#define __restrict__
#include "xs_lookup.cu"
#include "advance_track.cu"
#include "surface_cross.cu"
#include "collision.cu"
#include "compact_queue.cu"
#include "reduce_tallies.cu"
#undef __restrict__


// - subcommands section                                                   - //

static void run_xs_lookup()
{
    opgraph::arena().reset();
    constexpr atome_mc::uint32_t kGrid = 6U;
    constexpr atome_mc::uint32_t kMats = 2U;
    constexpr atome_mc::uint32_t kCap  = 4U;
    constexpr atome_mc::uint32_t kN    = 4U;

    const std::vector<atome_mc::uint32_t> queue_in = {0U, 1U, 2U, 3U};
    const double grid_vals[kGrid] = {1.0e-5, 1.0e-2, 1.0, 1.0e2, 1.0e4, 2.0e7};
    std::vector<atome_mc::f64> union_grid(kGrid);
    for (atome_mc::uint32_t i = 0U; i < kGrid; ++i) {
        union_grid[i] = opgraph::Real64::input("g_" + std::to_string(i),
                                               grid_vals[i]);
    }

    std::vector<atome_mc::f64> mat_st(kMats * kGrid);
    std::vector<atome_mc::f64> mat_sa(kMats * kGrid);
    std::vector<atome_mc::f64> mat_sf(kMats * kGrid);
    for (atome_mc::uint32_t m = 0U; m < kMats; ++m) {
        for (atome_mc::uint32_t g = 0U; g < kGrid; ++g) {
            const std::size_t idx = static_cast<std::size_t>(m * kGrid + g);
            const double      base = (m == 0U ? 1.5 : 2.2) + 0.1 * g;
            mat_st[idx] = opgraph::Real64::input(
                "st_" + std::to_string(m) + "_" + std::to_string(g), base);
            mat_sa[idx] = opgraph::Real64::input(
                "sa_" + std::to_string(m) + "_" + std::to_string(g),
                base * 0.45);
            mat_sf[idx] = opgraph::Real64::input(
                "sf_" + std::to_string(m) + "_" + std::to_string(g),
                base * 0.25);
        }
    }

    const double energies[kCap] = {1.0e-5, 0.35, 350.0, 2.0e7};
    std::vector<atome_mc::f64> bank_energy(kCap);
    for (atome_mc::uint32_t i = 0U; i < kCap; ++i) {
        bank_energy[i] = opgraph::Real64::input("e_" + std::to_string(i),
                                                energies[i]);
    }
    const std::vector<atome_mc::uint32_t> bank_material = {0U, 1U, 0U, 1U};

    std::vector<atome_mc::f64>      out_st(kCap);
    std::vector<atome_mc::f64>      out_sa(kCap);
    std::vector<atome_mc::f64>      out_sf(kCap);
    std::vector<atome_mc::uint32_t> out_lo(kCap, 0U);
    std::vector<atome_mc::f64>      out_t(kCap);
    std::vector<atome_mc::uint32_t> queue_out(kN, 0U);
    std::vector<atome_mc::uint32_t> status(kCap, 99U);

    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        xs_lookup(queue_in.data(),
                  bank_energy.data(),
                  bank_material.data(),
                  union_grid.data(),
                  mat_st.data(),
                  mat_sa.data(),
                  mat_sf.data(),
                  out_st.data(),
                  out_sa.data(),
                  out_sf.data(),
                  out_lo.data(),
                  out_t.data(),
                  queue_out.data(),
                  status.data(),
                  kGrid,
                  kMats,
                  kCap,
                  kN);
    });

    for (atome_mc::uint32_t i = 0U; i < kCap; ++i) {
        std::cout << "OUT xs_st_" << i << " " << out_st[i].sexpr() << "\n";
        std::cout << "OUT xs_sa_" << i << " " << out_sa[i].sexpr() << "\n";
        std::cout << "OUT xs_sf_" << i << " " << out_sf[i].sexpr() << "\n";
        std::cout << "OUT xs_t_" << i << " " << out_t[i].sexpr() << "\n";
    }
    std::cout << "META xs_meta ";
    for (atome_mc::uint32_t i = 0U; i < kCap; ++i) {
        std::cout << out_lo[i] << ":" << queue_out[i] << ":" << status[i]
                  << (i + 1U < kCap ? "," : "");
    }
    std::cout << "\n";
    std::cout << "TRACE xs_lookup " << opgraph::arena().branch_trace() << "\n";
}

static void run_xs_lookup_hashed()
{
    opgraph::arena().reset();
    constexpr atome_mc::uint32_t kGrid = 6U;
    constexpr atome_mc::uint32_t kMats = 2U;
    constexpr atome_mc::uint32_t kCap  = 4U;
    constexpr atome_mc::uint32_t kN    = 4U;
    constexpr atome_mc::uint32_t kBins = 4U;

    const std::vector<atome_mc::uint32_t> queue_in = {0U, 1U, 2U, 3U};
    const double grid_vals[kGrid] = {1.0e-5, 1.0e-2, 1.0, 1.0e2, 1.0e4, 2.0e7};
    std::vector<atome_mc::f64> union_grid(kGrid);
    for (atome_mc::uint32_t i = 0U; i < kGrid; ++i) {
        union_grid[i] = opgraph::Real64::input("hg_" + std::to_string(i),
                                               grid_vals[i]);
    }
    const std::vector<atome_mc::uint32_t> hash_offsets = {0U, 1U, 2U, 4U, 5U};
    const double ln_min_v  = std::log(grid_vals[0]);
    const double ln_max_v  = std::log(grid_vals[kGrid - 1U]);
    const double inv_dln_v = static_cast<double>(kBins)
                             / (ln_max_v - ln_min_v);
    const atome_mc::f64 ln_e_min = opgraph::Real64::input("ln_e_min",
                                                          ln_min_v);
    const atome_mc::f64 inv_dln  = opgraph::Real64::input("inv_dln",
                                                          inv_dln_v);

    std::vector<atome_mc::f64> mat_st(kMats * kGrid);
    std::vector<atome_mc::f64> mat_sa(kMats * kGrid);
    std::vector<atome_mc::f64> mat_sf(kMats * kGrid);
    for (atome_mc::uint32_t m = 0U; m < kMats; ++m) {
        for (atome_mc::uint32_t g = 0U; g < kGrid; ++g) {
            const std::size_t idx = static_cast<std::size_t>(m * kGrid + g);
            const double      base = (m == 0U ? 1.5 : 2.2) + 0.1 * g;
            mat_st[idx] = opgraph::Real64::input(
                "hst_" + std::to_string(m) + "_" + std::to_string(g), base);
            mat_sa[idx] = opgraph::Real64::input(
                "hsa_" + std::to_string(m) + "_" + std::to_string(g),
                base * 0.45);
            mat_sf[idx] = opgraph::Real64::input(
                "hsf_" + std::to_string(m) + "_" + std::to_string(g),
                base * 0.25);
        }
    }

    const double energies[kCap] = {1.0e-5, 0.35, 350.0, 2.0e7};
    std::vector<atome_mc::f64> bank_energy(kCap);
    for (atome_mc::uint32_t i = 0U; i < kCap; ++i) {
        bank_energy[i] = opgraph::Real64::input("he_" + std::to_string(i),
                                                energies[i]);
    }
    const std::vector<atome_mc::uint32_t> bank_material = {0U, 1U, 0U, 1U};

    std::vector<atome_mc::f64>      out_st(kCap);
    std::vector<atome_mc::f64>      out_sa(kCap);
    std::vector<atome_mc::f64>      out_sf(kCap);
    std::vector<atome_mc::uint32_t> out_lo(kCap, 0U);
    std::vector<atome_mc::f64>      out_t(kCap);
    std::vector<atome_mc::uint32_t> queue_out(kN, 0U);
    std::vector<atome_mc::uint32_t> status(kCap, 99U);

    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        xs_lookup_hashed(queue_in.data(),
                         bank_energy.data(),
                         bank_material.data(),
                         union_grid.data(),
                         hash_offsets.data(),
                         mat_st.data(),
                         mat_sa.data(),
                         mat_sf.data(),
                         out_st.data(),
                         out_sa.data(),
                         out_sf.data(),
                         out_lo.data(),
                         out_t.data(),
                         queue_out.data(),
                         status.data(),
                         ln_e_min,
                         inv_dln,
                         kBins,
                         kGrid,
                         kMats,
                         kCap,
                         kN);
    });

    for (atome_mc::uint32_t i = 0U; i < kCap; ++i) {
        std::cout << "OUT xsh_st_" << i << " " << out_st[i].sexpr() << "\n";
        std::cout << "OUT xsh_sa_" << i << " " << out_sa[i].sexpr() << "\n";
        std::cout << "OUT xsh_sf_" << i << " " << out_sf[i].sexpr() << "\n";
        std::cout << "OUT xsh_t_" << i << " " << out_t[i].sexpr() << "\n";
    }
    std::cout << "META xsh_meta ";
    for (atome_mc::uint32_t i = 0U; i < kCap; ++i) {
        std::cout << out_lo[i] << ":" << queue_out[i] << ":" << status[i]
                  << (i + 1U < kCap ? "," : "");
    }
    std::cout << "\n";
    std::cout << "TRACE xs_lookup_hashed " << opgraph::arena().branch_trace()
              << "\n";
}

static void run_advance_track()
{
    opgraph::arena().reset();
    // 6 lanes covering all core branches:
    // 0: zone 0 macro collision (dist_c < dist_b)
    // 1: zone 0 macro boundary (dist_b < dist_c)
    // 2: zone 0 vacuum boundary (sigma_t == 0, dist_b > 0)
    // 3: zone 1 Woodcock real collision (sigma_t == sigma_maj)
    // 4: zone 1 Woodcock virtual collision (sigma_t == 0.0)
    // 5: zone 1 Woodcock boundary (small dist_b)
    constexpr atome_mc::uint32_t kN    = 6U;
    constexpr atome_mc::uint64_t kSeed = 0x123456789ABCDEF0ULL;

    const std::vector<atome_mc::uint32_t> queue_in = {0U, 1U, 2U, 3U, 4U, 5U};
    std::vector<atome_mc::f64>            bx(kN), by(kN), bz(kN);
    std::vector<atome_mc::f64>            bu(kN), bv(kN), bw(kN);
    const std::vector<atome_mc::uint64_t> rng_base   = {0ULL, 100ULL, 200ULL,
                                                        300ULL, 400ULL, 500ULL};
    const std::vector<atome_mc::uint64_t> rng_stride = {16ULL, 16ULL, 16ULL,
                                                        16ULL, 16ULL, 16ULL};
    std::vector<atome_mc::uint64_t>       rng_ctr(kN, 0ULL);
    const std::vector<atome_mc::uint8_t>  zone = {0U, 0U, 0U, 1U, 1U, 1U};

    const double st_vals[kN]  = {1.25, 0.25, 0.0, 0.85, 0.0, 0.50};
    const double maj_vals[kN] = {0.0, 0.0, 0.0, 0.85, 1.40, 1.00};
    const double db_vals[kN]  = {50.0, 0.01, 3.25, 50.0, 50.0, 1.0e-5};

    std::vector<atome_mc::f64> st(kN), maj(kN), db(kN);
    for (atome_mc::uint32_t i = 0U; i < kN; ++i) {
        const std::string s = std::to_string(i);
        bx[i]  = opgraph::Real64::input("x_" + s, 0.5 * i);
        by[i]  = opgraph::Real64::input("y_" + s, -0.25 * i);
        bz[i]  = opgraph::Real64::input("z_" + s, 0.1 * i);
        bu[i]  = opgraph::Real64::input("u_" + s, 0.6);
        bv[i]  = opgraph::Real64::input("v_" + s, 0.8);
        bw[i]  = opgraph::Real64::input("w_" + s, 0.0);
        st[i]  = opgraph::Real64::input("st_" + s, st_vals[i]);
        maj[i] = opgraph::Real64::input("maj_" + s, maj_vals[i]);
        db[i]  = opgraph::Real64::input("db_" + s, db_vals[i]);
    }

    std::vector<atome_mc::f64>      out_dist(kN);
    std::vector<atome_mc::uint32_t> out_route(kN, 99U);
    std::vector<atome_mc::uint32_t> status(kN, 99U);

    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        advance_track(queue_in.data(),
                      bx.data(),
                      by.data(),
                      bz.data(),
                      bu.data(),
                      bv.data(),
                      bw.data(),
                      rng_base.data(),
                      rng_stride.data(),
                      rng_ctr.data(),
                      zone.data(),
                      st.data(),
                      maj.data(),
                      db.data(),
                      out_dist.data(),
                      out_route.data(),
                      status.data(),
                      kSeed,
                      kN,
                      kN);
    });

    for (atome_mc::uint32_t i = 0U; i < kN; ++i) {
        std::cout << "OUT adv_x_" << i << " " << bx[i].sexpr() << "\n";
        std::cout << "OUT adv_y_" << i << " " << by[i].sexpr() << "\n";
        std::cout << "OUT adv_z_" << i << " " << bz[i].sexpr() << "\n";
        std::cout << "OUT adv_d_" << i << " " << out_dist[i].sexpr() << "\n";
    }
    std::cout << "META adv_meta ";
    for (atome_mc::uint32_t i = 0U; i < kN; ++i) {
        std::cout << out_route[i] << ":" << rng_ctr[i] << ":" << status[i]
                  << (i + 1U < kN ? "," : "");
    }
    std::cout << "\n";
    std::cout << "TRACE advance_track " << opgraph::arena().branch_trace()
              << "\n";
}

static void run_surface_cross()
{
    opgraph::arena().reset();
    // 3 lanes:
    // 0: dist <= 1.0, sense = 1 -> enters cell 0
    // 1: dist >  1.0, sense = 0 -> enters cell 1
    // 2: dist >  1.0, sense = 1 -> leaks outside all cells
    constexpr atome_mc::uint32_t kN     = 3U;
    constexpr atome_mc::uint32_t kCells = 2U;

    const std::vector<atome_mc::uint32_t> queue_in = {0U, 1U, 2U};
    std::vector<atome_mc::f64>            bx = {
        opgraph::Real64::input("sx_0", 0.0),
        opgraph::Real64::input("sx_1", 0.5),
        opgraph::Real64::input("sx_2", 9.0),
    };
    std::vector<atome_mc::f64> by = {
        opgraph::Real64::input("sy_0", 0.5),
        opgraph::Real64::input("sy_1", 0.5),
        opgraph::Real64::input("sy_2", 0.5),
    };
    std::vector<atome_mc::f64> bz = {
        opgraph::Real64::input("sz_0", 0.5),
        opgraph::Real64::input("sz_1", 0.5),
        opgraph::Real64::input("sz_2", 0.5),
    };
    const std::vector<atome_mc::f64> bu = {
        opgraph::Real64::input("su_0", 1.0),
        opgraph::Real64::input("su_1", 1.0),
        opgraph::Real64::input("su_2", 1.0),
    };
    const std::vector<atome_mc::f64> bv = {
        opgraph::Real64::input("sv_0", 0.0),
        opgraph::Real64::input("sv_1", 0.0),
        opgraph::Real64::input("sv_2", 0.0),
    };
    const std::vector<atome_mc::f64> bw = {
        opgraph::Real64::input("sw_0", 0.0),
        opgraph::Real64::input("sw_1", 0.0),
        opgraph::Real64::input("sw_2", 0.0),
    };
    const std::vector<atome_mc::f64> weight = {
        opgraph::Real64::input("wt_0", 1.0),
        opgraph::Real64::input("wt_1", 0.75),
        opgraph::Real64::input("wt_2", 0.5),
    };
    std::vector<atome_mc::uint32_t>      cell(kN, 99U);
    std::vector<atome_mc::uint32_t>      mat(kN, 99U);
    std::vector<atome_mc::uint32_t>      crossings = {0U, 2U, 1U};
    const std::vector<atome_mc::f64>     hit_dist  = {
        opgraph::Real64::input("hd_0", 0.5),
        opgraph::Real64::input("hd_1", 2.0),
        opgraph::Real64::input("hd_2", 3.0),
    };
    const std::vector<atome_mc::uint8_t> hit_sense = {1U, 0U, 1U};

    const std::vector<atome_mc::f64> cxmin = {
        opgraph::Real64::input("cxmin_0", 0.0),
        opgraph::Real64::input("cxmin_1", 2.0),
    };
    const std::vector<atome_mc::f64> cxmax = {
        opgraph::Real64::input("cxmax_0", 2.0),
        opgraph::Real64::input("cxmax_1", 5.0),
    };
    const std::vector<atome_mc::f64> cymin = {
        opgraph::Real64::input("cymin_0", 0.0),
        opgraph::Real64::input("cymin_1", 0.0),
    };
    const std::vector<atome_mc::f64> cymax = {
        opgraph::Real64::input("cymax_0", 2.0),
        opgraph::Real64::input("cymax_1", 2.0),
    };
    const std::vector<atome_mc::f64> czmin = {
        opgraph::Real64::input("czmin_0", 0.0),
        opgraph::Real64::input("czmin_1", 0.0),
    };
    const std::vector<atome_mc::f64> czmax = {
        opgraph::Real64::input("czmax_0", 2.0),
        opgraph::Real64::input("czmax_1", 2.0),
    };
    const std::vector<atome_mc::uint32_t> cmat = {10U, 20U};

    std::vector<atome_mc::uint32_t> out_route(kN, 99U);
    std::vector<atome_mc::uint8_t>  out_leaked(kN, 99U);
    std::vector<atome_mc::f64>      out_current(kN);
    std::vector<atome_mc::uint32_t> status(kN, 99U);

    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        surface_cross(queue_in.data(),
                      bx.data(),
                      by.data(),
                      bz.data(),
                      bu.data(),
                      bv.data(),
                      bw.data(),
                      weight.data(),
                      cell.data(),
                      mat.data(),
                      crossings.data(),
                      hit_dist.data(),
                      hit_sense.data(),
                      cxmin.data(),
                      cxmax.data(),
                      cymin.data(),
                      cymax.data(),
                      czmin.data(),
                      czmax.data(),
                      cmat.data(),
                      out_route.data(),
                      out_leaked.data(),
                      out_current.data(),
                      status.data(),
                      kCells,
                      kN,
                      kN);
    });

    for (atome_mc::uint32_t i = 0U; i < kN; ++i) {
        std::cout << "OUT sc_x_" << i << " " << bx[i].sexpr() << "\n";
        std::cout << "OUT sc_y_" << i << " " << by[i].sexpr() << "\n";
        std::cout << "OUT sc_z_" << i << " " << bz[i].sexpr() << "\n";
        std::cout << "OUT sc_cur_" << i << " " << out_current[i].sexpr()
                  << "\n";
    }
    std::cout << "META sc_meta ";
    for (atome_mc::uint32_t i = 0U; i < kN; ++i) {
        std::cout << cell[i] << ":" << mat[i] << ":" << crossings[i] << ":"
                  << out_route[i] << ":" << static_cast<unsigned>(out_leaked[i])
                  << ":" << status[i] << (i + 1U < kN ? "," : "");
    }
    std::cout << "\n";
    std::cout << "TRACE surface_cross " << opgraph::arena().branch_trace()
              << "\n";
}

static void run_collision()
{
    opgraph::arena().reset();
    // 3 lanes with fission_nu = 2.45:
    // 0: pure fission (sf == sa == st) -> fission_bank
    // 1: pure capture (sf == 0, sa == st) -> terminated
    // 2: pure scatter (sf == 0, sa == 0) -> xs_lookup with (u, v, w) rotated
    constexpr atome_mc::uint32_t kN    = 3U;
    constexpr atome_mc::uint64_t kSeed = 0xCAFEBABE00000001ULL;

    const std::vector<atome_mc::uint32_t> queue_in = {0U, 1U, 2U};
    std::vector<atome_mc::f64>            bu(kN), bv(kN), bw(kN), wt(kN);
    std::vector<atome_mc::f64>            st(kN), sa(kN), sf(kN), rx(kN);
    const double st_v[kN] = {2.0, 1.5, 3.0};
    const double sa_v[kN] = {2.0, 1.5, 0.0};
    const double sf_v[kN] = {2.0, 0.0, 0.0};
    const double rx_v[kN] = {1.2, 0.9, 0.4};
    for (atome_mc::uint32_t i = 0U; i < kN; ++i) {
        const std::string s = std::to_string(i);
        bu[i] = opgraph::Real64::input("cu_" + s, 1.0);
        bv[i] = opgraph::Real64::input("cv_" + s, 0.0);
        bw[i] = opgraph::Real64::input("cw_" + s, 0.0);
        wt[i] = opgraph::Real64::input("cwt_" + s, 0.8 + 0.1 * i);
        st[i] = opgraph::Real64::input("cst_" + s, st_v[i]);
        sa[i] = opgraph::Real64::input("csa_" + s, sa_v[i]);
        sf[i] = opgraph::Real64::input("csf_" + s, sf_v[i]);
        rx[i] = opgraph::Real64::input("crx_" + s, rx_v[i]);
    }

    const std::vector<atome_mc::uint64_t> rng_base   = {10ULL, 20ULL, 30ULL};
    const std::vector<atome_mc::uint64_t> rng_stride = {16ULL, 16ULL, 16ULL};
    std::vector<atome_mc::uint64_t>       rng_ctr(kN, 0ULL);
    std::vector<atome_mc::uint32_t>       lane_coll(kN, 0U);
    std::vector<atome_mc::uint32_t>       out_route(kN, 99U);
    std::vector<atome_mc::uint32_t>       out_sec(kN, 99U);
    std::vector<atome_mc::f64>            out_contrib(kN);
    std::vector<atome_mc::uint32_t>       status(kN, 99U);
    const atome_mc::f64 fission_nu = opgraph::Real64::input("fission_nu", 2.45);

    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        collision(queue_in.data(),
                  bu.data(),
                  bv.data(),
                  bw.data(),
                  wt.data(),
                  rng_base.data(),
                  rng_stride.data(),
                  rng_ctr.data(),
                  lane_coll.data(),
                  st.data(),
                  sa.data(),
                  sf.data(),
                  rx.data(),
                  out_route.data(),
                  out_sec.data(),
                  out_contrib.data(),
                  status.data(),
                  fission_nu,
                  kSeed,
                  kN,
                  kN);
    });

    for (atome_mc::uint32_t i = 0U; i < kN; ++i) {
        std::cout << "OUT col_u_" << i << " " << bu[i].sexpr() << "\n";
        std::cout << "OUT col_v_" << i << " " << bv[i].sexpr() << "\n";
        std::cout << "OUT col_w_" << i << " " << bw[i].sexpr() << "\n";
        std::cout << "OUT col_c_" << i << " " << out_contrib[i].sexpr() << "\n";
    }
    std::cout << "META col_meta ";
    for (atome_mc::uint32_t i = 0U; i < kN; ++i) {
        std::cout << out_route[i] << ":" << out_sec[i] << ":" << rng_ctr[i]
                  << ":" << lane_coll[i] << ":" << status[i]
                  << (i + 1U < kN ? "," : "");
    }
    std::cout << "\n";
    std::cout << "TRACE collision " << opgraph::arena().branch_trace() << "\n";
}

static void run_compact_queue()
{
    opgraph::arena().reset();
    constexpr atome_mc::uint32_t kN      = 600U;
    constexpr atome_mc::uint32_t kBlocks = (kN + 255U) / 256U;  // 3 blocks

    std::vector<atome_mc::uint32_t> queue_in(kN);
    std::vector<atome_mc::uint8_t>  keep(kN);
    std::vector<atome_mc::f64>      payload(kN);
    for (atome_mc::uint32_t i = 0U; i < kN; ++i) {
        queue_in[i] = i * 3U + 1U;
        keep[i]     = static_cast<atome_mc::uint8_t>(((i * 7U + 3U) % 5U) < 2U
                                                         ? 1U
                                                         : 0U);
        payload[i]  = opgraph::Real64::input("cq_p_" + std::to_string(i),
                                             static_cast<double>(i) * 0.25);
    }

    const std::vector<std::vector<unsigned>> schedules = {
        {0U, 1U, 2U},
        {2U, 1U, 0U},
        {1U, 2U, 0U},
        {2U, 0U, 1U},
        {0U, 2U, 1U},
        {1U, 0U, 2U},
    };

    std::vector<atome_mc::uint32_t> ref_out;
    std::vector<atome_mc::uint32_t> ref_off;
    atome_mc::uint32_t              ref_kept = 0U;

    for (std::size_t s = 0U; s < schedules.size(); ++s) {
        std::vector<atome_mc::uint32_t> local_off(kN, 0U);
        std::vector<atome_mc::uint32_t> blk_tot(kBlocks, 0U);
        std::vector<atome_mc::uint32_t> blk_off(kBlocks, 0U);
        std::vector<atome_mc::uint32_t> status1(kN, 99U);
        atome_mc::uint32_t              total_kept  = 0U;
        atome_mc::uint32_t              scan_status = 99U;
        std::vector<atome_mc::uint32_t> queue_out(kN, 0xFFFFFFFFU);
        std::vector<atome_mc::uint32_t> offsets(kN + 1U, 0xFFFFFFFFU);
        std::vector<atome_mc::uint32_t> status3(kN, 99U);

        atome_mc_shim::launch_permuted_1d(schedules[s], kBlocks, 256U, [&] {
            compact_queue_block_scan(keep.data(),
                                     local_off.data(),
                                     blk_tot.data(),
                                     status1.data(),
                                     kN);
        });
        atome_mc_shim::launch_serial_1d(1U, 1U, [&] {
            compact_queue_scan_blocks(blk_tot.data(),
                                      blk_off.data(),
                                      &total_kept,
                                      &scan_status,
                                      kBlocks);
        });
        atome_mc_shim::launch_permuted_1d(schedules[s], kBlocks, 256U, [&] {
            compact_queue(queue_in.data(),
                          keep.data(),
                          local_off.data(),
                          blk_off.data(),
                          &total_kept,
                          queue_out.data(),
                          offsets.data(),
                          status3.data(),
                          kN);
        });

        if (scan_status != atome_mc::k_ok) {
            std::cerr << "FAIL: compact_queue scan_status != k_ok\n";
            std::exit(2);
        }
        queue_out.resize(total_kept);
        if (s == 0U) {
            ref_out  = queue_out;
            ref_off  = offsets;
            ref_kept = total_kept;
        } else if (queue_out != ref_out || offsets != ref_off
                   || total_kept != ref_kept) {
            std::cerr << "FAIL: compact_queue schedule permutation mismatch\n";
            std::exit(2);
        }
    }

    // Lift compacted order into symbolic Real64 payload sum & sampled leaves.
    atome_mc::f64 acc = 0.0;
    for (atome_mc::uint32_t i = 0U; i < ref_kept; ++i) {
        const atome_mc::uint32_t lane = (ref_out[i] - 1U) / 3U;
        acc = acc + payload[lane];
    }
    std::cout << "OUT cq_sum " << acc.sexpr() << "\n";
    std::cout << "OUT cq_first " << payload[(ref_out[0] - 1U) / 3U].sexpr()
              << "\n";
    std::cout << "OUT cq_last "
              << payload[(ref_out[ref_kept - 1U] - 1U) / 3U].sexpr() << "\n";
    std::cout << "META cq_meta kept=" << ref_kept
              << ",off0=" << ref_off[0]
              << ",off256=" << ref_off[256]
              << ",off512=" << ref_off[512]
              << ",offN=" << ref_off[kN]
              << ",q0=" << ref_out[0]
              << ",qLast=" << ref_out[ref_kept - 1U] << "\n";
}

static void run_reduce_tallies()
{
    opgraph::arena().reset();
    constexpr atome_mc::uint32_t kLanes   = 600U;
    constexpr atome_mc::uint32_t kTallies = 2U;
    constexpr atome_mc::uint32_t kBlocks  = (kLanes + 255U) / 256U;  // 3
    constexpr atome_mc::uint32_t kGrid1   = kTallies * kBlocks;      // 6

    std::vector<atome_mc::f64> scratch(kTallies * kLanes);
    for (atome_mc::uint32_t t = 0U; t < kTallies; ++t) {
        for (atome_mc::uint32_t i = 0U; i < kLanes; ++i) {
            const double v = (t == 0U ? 0.01 : -0.02)
                             * static_cast<double>((i % 19U) + 1U);
            scratch[t * kLanes + i] = opgraph::Real64::input(
                "rt_" + std::to_string(t) + "_" + std::to_string(i), v);
        }
    }

    const std::vector<std::vector<unsigned>> schedules = {
        {0U, 1U, 2U, 3U, 4U, 5U},
        {5U, 4U, 3U, 2U, 1U, 0U},
        {2U, 0U, 4U, 1U, 5U, 3U},
        {3U, 5U, 1U, 4U, 0U, 2U},
        {1U, 3U, 5U, 0U, 2U, 4U},
        {4U, 2U, 0U, 5U, 3U, 1U},
    };

    std::vector<std::string> ref_sexpr(kTallies);
    for (std::size_t s = 0U; s < schedules.size(); ++s) {
        std::vector<atome_mc::f64>      partials(kTallies * kBlocks);
        std::vector<atome_mc::uint32_t> blk_status(kTallies * kBlocks, 99U);
        std::vector<atome_mc::f64>      out(kTallies);
        std::vector<atome_mc::uint32_t> status(kTallies, 99U);

        atome_mc_shim::launch_permuted_1d(schedules[s], kGrid1, 256U, [&] {
            reduce_tallies_pass1(scratch.data(),
                                 partials.data(),
                                 blk_status.data(),
                                 kLanes,
                                 kTallies,
                                 kBlocks);
        });
        const std::vector<unsigned> p2_sched = (s % 2U == 0U)
                                                   ? std::vector<unsigned>{0U,
                                                                           1U}
                                                   : std::vector<unsigned>{1U,
                                                                           0U};
        atome_mc_shim::launch_permuted_1d(p2_sched, kTallies, 256U, [&] {
            reduce_tallies(partials.data(),
                           blk_status.data(),
                           out.data(),
                           status.data(),
                           kLanes,
                           kTallies,
                           kBlocks);
        });

        for (atome_mc::uint32_t t = 0U; t < kTallies; ++t) {
            if (status[t] != atome_mc::k_ok) {
                std::cerr << "FAIL: reduce_tallies status != k_ok\n";
                std::exit(2);
            }
            const std::string sx = out[t].sexpr();
            if (s == 0U) {
                ref_sexpr[t] = sx;
            } else if (sx != ref_sexpr[t]) {
                std::cerr << "FAIL: reduce_tallies CTA permutation DAG drift\n";
                std::exit(2);
            }
        }
    }

    for (atome_mc::uint32_t t = 0U; t < kTallies; ++t) {
        std::cout << "OUT rt_" << t << " " << ref_sexpr[t] << "\n";
    }
    std::cout << "META rt_meta schedules=" << schedules.size()
              << ",blocks=" << kBlocks << ",lanes=" << kLanes << "\n";
}

static void run_csg_and_ce_kernels()
{
    opgraph::arena().reset();
    // 1) Test seed_source_bank -> xs_lookup -> geom_distance_csg ->
    //    advance_track_and_tally -> surface_cross_csg -> collision_ce ->
    //    build_round_flags -> scan_u32_* -> resample_fission_bank on a
    //    4-region concentric-sphere + hex pin-lattice hybrid geometry.
    constexpr atome_mc::uint32_t kN     = 8U;
    constexpr atome_mc::uint32_t kSurf  = 4U;
    constexpr atome_mc::uint32_t kMats  = 6U;
    constexpr atome_mc::uint32_t kGrid  = 3U;
    constexpr atome_mc::uint32_t kTall  = 2U;
    constexpr atome_mc::uint64_t kSeed  = 42ULL;
    constexpr atome_mc::uint64_t kStrd  = 65536ULL;

    const std::vector<atome_mc::f64> surf = {
        opgraph::Real64(129.0), opgraph::Real64(184.0),
        opgraph::Real64(229.0), opgraph::Real64(274.0)};
    const std::vector<atome_mc::uint32_t> cmat = {0U, 1U, 2U, 3U};
    const std::vector<atome_mc::f64> hex = {
        opgraph::Real64(0.98),  opgraph::Real64(9.0),   opgraph::Real64(0.357),
        opgraph::Real64(0.425), opgraph::Real64(0.0),   opgraph::Real64(4.0),
        opgraph::Real64(5.0)};

    const std::vector<atome_mc::f64> grid = {
        opgraph::Real64(1.0e5), opgraph::Real64(2.0e6), opgraph::Real64(2.0e7)};
    std::vector<atome_mc::f64> mst(kMats * kGrid, opgraph::Real64(0.16));
    std::vector<atome_mc::f64> msa(kMats * kGrid, opgraph::Real64(0.05));
    std::vector<atome_mc::f64> msf(kMats * kGrid, opgraph::Real64(0.03));
    std::vector<atome_mc::f64> maj(kGrid, opgraph::Real64(0.25));
    std::vector<atome_mc::f64> awr(kMats, opgraph::Real64(238.0));
    std::vector<atome_mc::f64> wa(kMats, opgraph::Real64(0.966));
    std::vector<atome_mc::f64> wb(kMats, opgraph::Real64(2.842));

    std::vector<atome_mc::f64>      bx(kN), by(kN), bz(kN), bu(kN), bv(kN);
    std::vector<atome_mc::f64>      bw(kN), be(kN), bwt(kN);
    std::vector<atome_mc::uint32_t> bcell(kN), bmat(kN), hid(kN), cr(kN);
    std::vector<atome_mc::uint32_t> co(kN), route(kN), q0(kN), q1(kN), st(kN);
    std::vector<atome_mc::uint64_t> rb(kN), rs(kN), rc(kN);

    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        seed_source_bank(bx.data(), by.data(), bz.data(), bu.data(), bv.data(),
                         bw.data(), be.data(), bwt.data(), bcell.data(),
                         bmat.data(), rb.data(), rs.data(), rc.data(),
                         hid.data(), cr.data(), co.data(), route.data(),
                         q0.data(), surf.data(), cmat.data(), st.data(),
                         opgraph::Real64(0.0), opgraph::Real64(0.0),
                         opgraph::Real64(0.0), opgraph::Real64(1.0),
                         opgraph::Real64(0.0), opgraph::Real64(0.0),
                         opgraph::Real64(2.0e6), kSeed, 0ULL, kStrd, 0U, 3U,
                         kSurf, kSurf, kSurf, kN);
    });

    std::vector<atome_mc::f64>      ost(kN), osa(kN), osf(kN), ot(kN), db(kN);
    std::vector<atome_mc::f64>      smaj(kN), fd(kN), fe(kN), ff(kN), fab(kN);
    std::vector<atome_mc::f64>      flk(kN), tscr(kTall * kN, opgraph::Real64(0.0));
    std::vector<atome_mc::uint32_t> olo(kN), hsurf(kN), sec(kN, 1U), keys(kN);
    std::vector<atome_mc::uint8_t>  hsense(kN), zone(kN), keep(kN);
    std::vector<atome_mc::uint32_t> tkind = {0U, 1U};
    std::vector<atome_mc::uint32_t> tcell = {0U, 0U};
    std::vector<atome_mc::uint32_t> tsf   = {0U, 0U};
    std::vector<atome_mc::f64>      txs(kTall * kMats * kGrid,
                                        opgraph::Real64(0.03));
    std::vector<atome_mc::f64>      mnu(kMats * kGrid, opgraph::Real64(2.93));
    std::vector<atome_mc::uint8_t>  zflag(kN, 0U);
    std::vector<atome_mc::uint32_t> zoff(kN + 1U, 0U), qsort(kN, 0U);
    std::vector<atome_mc::uint32_t> ksort(kN, 0U);

    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        energy_bucket_keys(q0.data(), be.data(), keys.data(),
                           opgraph::Real64(11.51292546497),
                           opgraph::Real64(1.0), 8U, kN, kN);
        energy_bit_flag(keys.data(), zflag.data(), 0U, kN);
        atome_mc::uint32_t n_zeros = 0U;
        for (atome_mc::uint32_t i = 0U; i < kN; ++i) {
            zoff[i] = n_zeros;
            n_zeros += (zflag[i] != 0U) ? 1U : 0U;
        }
        zoff[kN] = n_zeros;
        energy_bit_scatter(q0.data(), keys.data(), zflag.data(), zoff.data(),
                           qsort.data(), ksort.data(), n_zeros, kN);
        xs_lookup(q0.data(), be.data(), bmat.data(), grid.data(), mst.data(),
                  msa.data(), msf.data(), ost.data(), osa.data(), osf.data(),
                  olo.data(), ot.data(), q1.data(), st.data(), kGrid, kMats,
                  kN, kN);
        geom_distance_csg(q1.data(), bx.data(), by.data(), bz.data(),
                          bu.data(), bv.data(), bw.data(), bcell.data(),
                          olo.data(), ot.data(), surf.data(), maj.data(),
                          db.data(), hsense.data(), hsurf.data(), zone.data(),
                          smaj.data(), st.data(), 3U, kSurf, kSurf, kGrid, kN,
                          kN);
        advance_track_and_tally(
            q1.data(), bx.data(), by.data(), bz.data(), bu.data(), bv.data(),
            bw.data(), bwt.data(), bcell.data(), bmat.data(), rb.data(),
            rs.data(), rc.data(), hid.data(), zone.data(), ost.data(),
            osa.data(), osf.data(), smaj.data(), db.data(), olo.data(),
            ot.data(), mst.data(), msa.data(), msf.data(), hex.data(),
            tkind.data(), tcell.data(), txs.data(), tscr.data(), fd.data(),
            route.data(), st.data(), kSeed, 3U, kGrid, kMats, kMats * kGrid,
            kTall, kTall, kTall * kMats * kGrid, kN, kTall * kN, kN, kN);
        surface_cross_csg(
            q1.data(), bx.data(), by.data(), bz.data(), bu.data(), bv.data(),
            bw.data(), bwt.data(), bcell.data(), bmat.data(), hid.data(),
            cr.data(), route.data(), db.data(), hsense.data(), hsurf.data(),
            surf.data(), cmat.data(), hex.data(), tkind.data(), tcell.data(),
            tsf.data(), tscr.data(), flk.data(), st.data(), 3U, kSurf, kSurf,
            kSurf, kTall, kTall, kN, kTall * kN, kN, kN);
        collision_ce(
            q1.data(), bu.data(), bv.data(), bw.data(), be.data(), bmat.data(),
            rb.data(), rs.data(), rc.data(), hid.data(), co.data(),
            route.data(), ost.data(), osa.data(), osf.data(), olo.data(),
            ot.data(), awr.data(), wa.data(), wb.data(), mnu.data(),
            sec.data(), fe.data(), ff.data(), fab.data(), st.data(),
            opgraph::Real64(2.93), opgraph::Real64(1.0e5),
            opgraph::Real64(2.0e7), kSeed, 1U, kGrid, kMats, kMats * kGrid, kN,
            kN, kN);
        build_round_flags(q1.data(), route.data(), keep.data(), kN, kN);
    });

    // Guarantee non-zero fission count to test prefix scan + resampling.
    std::vector<atome_mc::uint32_t> fiss = {2U, 0U, 1U, 3U, 0U, 2U, 1U, 1U};
    std::vector<atome_mc::uint32_t> pref(kN + 1U, 0U), bsum(1U, 0U), boff(1U, 0U);
    std::vector<atome_mc::uint32_t> tot(1U, 0U);
    std::vector<atome_mc::f64>      nx(kN), ny(kN), nz(kN), nu(kN), nv(kN);
    std::vector<atome_mc::f64>      nw(kN), ne(kN), nwt(kN);
    atome_mc_shim::launch_cta_1d(1U, 256U, [&] {
        scan_u32_blocks(fiss.data(), pref.data(), bsum.data(), kN, 1U);
    });
    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        scan_u32_top(bsum.data(), boff.data(), tot.data(), 1U);
        scan_u32_add(boff.data(), tot.data(), pref.data(), kN, 1U);
        resample_fission_bank(
            bx.data(), by.data(), bz.data(), be.data(), pref.data(), nx.data(),
            ny.data(), nz.data(), nu.data(), nv.data(), nw.data(), ne.data(),
            nwt.data(), bcell.data(), bmat.data(), rb.data(), rs.data(),
            rc.data(), hid.data(), cr.data(), co.data(), route.data(),
            q0.data(), surf.data(), cmat.data(), st.data(), kSeed, 999999ULL,
            1000000ULL, kStrd, 3U, kSurf, kSurf, kSurf, kN);
    });

    std::cout << "META csg_ce_ok total_fis=" << tot[0]
              << ",zone0=" << static_cast<unsigned>(zone[0])
              << ",st0=" << st[0] << ",prefix_end=" << pref[kN] << "\n";
}

static void run_neg_mutations()
{
    opgraph::arena().reset();
    const atome_mc::f64 a = opgraph::Real64::input("a", 1.5);
    const atome_mc::f64 b = opgraph::Real64::input("b", 2.25);
    const atome_mc::f64 c = opgraph::Real64::input("c", 0.75);

    const atome_mc::f64 ref_add = (a + b) + c;
    const atome_mc::f64 mut_re  = a + (b + c);
    const atome_mc::f64 ref_mul = a * b + c;
    const atome_mc::f64 mut_sw  = b * a + c;
    const atome_mc::f64 mut_fma = opgraph::fma(a, b, c);
    const atome_mc::f64 pos_z   = opgraph::Real64(0.0);
    const atome_mc::f64 neg_z   = opgraph::Real64(-0.0);

    std::cout << "MUT reassoc_diff="
              << (ref_add.sexpr() != mut_re.sexpr() ? "1" : "0") << "\n";
    std::cout << "MUT mul_swap_diff="
              << (ref_mul.sexpr() != mut_sw.sexpr() ? "1" : "0") << "\n";
    std::cout << "MUT fma_diff="
              << (ref_mul.sexpr() != mut_fma.sexpr() ? "1" : "0") << "\n";
    std::cout << "MUT signed_zero_diff="
              << (pos_z.sexpr() != neg_z.sexpr() ? "1" : "0") << "\n";
}


// - main section                                                          - //

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: opgraph_harness "
                     "<xs_lookup|xs_lookup_hashed|advance_track|surface_cross|"
                     "collision|compact_queue|reduce_tallies|neg_mutations>\n";
        return 1;
    }
    const std::string cmd = argv[1];
    if (cmd == "xs_lookup") {
        run_xs_lookup();
    } else if (cmd == "xs_lookup_hashed") {
        run_xs_lookup_hashed();
    } else if (cmd == "advance_track") {
        run_advance_track();
    } else if (cmd == "surface_cross") {
        run_surface_cross();
    } else if (cmd == "collision") {
        run_collision();
    } else if (cmd == "compact_queue") {
        run_compact_queue();
    } else if (cmd == "reduce_tallies") {
        run_reduce_tallies();
    } else if (cmd == "csg_and_ce_kernels") {
        run_csg_and_ce_kernels();
    } else if (cmd == "neg_mutations") {
        run_neg_mutations();
    } else {
        std::cerr << "unknown command: " << cmd << "\n";
        return 1;
    }
    opgraph::arena().release();
    return 0;
}
