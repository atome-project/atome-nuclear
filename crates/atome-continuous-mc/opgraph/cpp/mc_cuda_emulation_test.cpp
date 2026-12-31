// SPDX-License-Identifier: MIT
// Host C++20 emulation and bit-exact verification harness compiling all 6
// live CUDA C++20 kernels directly from crates/atome-mc-cuda/kernels/*.cu
// under -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror.

#include "cuda_host_shim.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

#include "../../kernels/xs_lookup.cu"
#include "../../kernels/advance_track.cu"
#include "../../kernels/surface_cross.cu"
#include "../../kernels/collision.cu"
#include "../../../../../atome-mc/crates/atome-mc-cuda/kernels/compact_queue.cu"
#include "../../../../../atome-mc/crates/atome-mc-cuda/kernels/reduce_tallies.cu"


// - test utilities section                                                - //

namespace {

using atome_mc::uint32_t;
using atome_mc::uint64_t;

int g_checks = 0;
int g_failed = 0;

uint64_t f64_bits(const double x)
{
    return std::bit_cast<uint64_t>(x);
}

void require(const bool cond, const char* label)
{
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::cerr << "FAIL: " << label << "\n";
    }
}

void require_bits_eq(const double a, const double b, const char* label)
{
    ++g_checks;
    if (f64_bits(a) != f64_bits(b)) {
        ++g_failed;
        std::cerr << "FAIL BITS [" << label << "]: got 0x" << std::hex
                  << f64_bits(a) << " expected 0x" << f64_bits(b) << std::dec
                  << "\n";
    }
}

constexpr unsigned ceil_div(const unsigned n, const unsigned d)
{
    return (n + d - 1U) / d;
}

// Canonical scalar two-pass reduction matching Rocq L1_MC_Reduction.v.
double scalar_canonical_reduce(const std::vector<double>& vals)
{
    const std::size_t   n_blocks = (vals.size() + 255U) / 256U;
    std::vector<double> partials(n_blocks, 0.0);
    for (std::size_t b = 0U; b < n_blocks; ++b) {
        const std::size_t start = b * 256U;
        const std::size_t end   = std::min(start + 256U, vals.size());
        double            acc   = 0.0;
        for (std::size_t i = start; i < end; ++i) {
            acc = acc + vals[i];
        }
        partials[b] = acc;
    }
    double total = 0.0;
    for (const double p : partials) {
        total = total + p;
    }
    return total;
}

// Builds 40 CTA schedules: all 24 S_4 schedules (grid=4) plus 16 deterministic
// schedules for grid=6 (mirroring atome-nuclear/opgraph 40-schedule suite).
std::vector<std::vector<unsigned>> build_s4_schedules()
{
    std::vector<unsigned>              perm{0U, 1U, 2U, 3U};
    std::vector<std::vector<unsigned>> out;
    out.reserve(24U);
    do {
        out.push_back(perm);
    } while (std::next_permutation(perm.begin(), perm.end()));
    return out;
}

std::vector<std::vector<unsigned>> build_grid6_schedules()
{
    return {
        {0U, 1U, 2U, 3U, 4U, 5U},
        {5U, 4U, 3U, 2U, 1U, 0U},
        {1U, 3U, 5U, 0U, 2U, 4U},
        {4U, 2U, 0U, 5U, 3U, 1U},
        {2U, 5U, 0U, 3U, 1U, 4U},
        {3U, 0U, 4U, 1U, 5U, 2U},
        {5U, 0U, 4U, 1U, 3U, 2U},
        {2U, 3U, 1U, 4U, 0U, 5U},
        {0U, 2U, 4U, 5U, 3U, 1U},
        {1U, 0U, 3U, 2U, 5U, 4U},
        {4U, 5U, 2U, 3U, 0U, 1U},
        {3U, 5U, 1U, 4U, 2U, 0U},
        {0U, 5U, 1U, 4U, 2U, 3U},
        {2U, 0U, 5U, 1U, 4U, 3U},
        {4U, 1U, 5U, 2U, 0U, 3U},
        {3U, 2U, 4U, 0U, 5U, 1U},
    };
}


// - kernel 1: xs_lookup tests section                                     - //

void test_xs_lookup()
{
    // Union grid with 4 points and 2 materials.
    const std::vector<double> grid{1.0, 2.0, 4.0, 8.0};
    // Material 0: linear total [10, 20, 40, 80], abs [2, 4, 8, 16], fis 0.
    // Material 1: fissile total [2, 4, 8, 16], abs [1, 2, 4, 8], fis [0.5..4].
    const std::vector<double>
        mat_st{10.0, 20.0, 40.0, 80.0, 2.0, 4.0, 8.0, 16.0};
    const std::vector<double> mat_sa{2.0, 4.0, 8.0, 16.0, 1.0, 2.0, 4.0, 8.0};
    const std::vector<double> mat_sf{0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 2.0, 4.0};

    // 7 lanes: 0=midpoint, 1=lower edge, 2=upper edge, 3=mat1 interior,
    // 4=out-of-range energy, 5=bad material, 6=NaN energy.
    const unsigned              cap = 7U;
    const std::vector<uint32_t> q_in{0U, 1U, 2U, 3U, 4U, 5U, 6U};
    const std::vector<double> energy{3.0,
                                     1.0,
                                     8.0,
                                     6.0,
                                     0.5,
                                     3.0,
                                     std::numeric_limits<double>::quiet_NaN()};
    const std::vector<uint32_t> mat{0U, 0U, 0U, 1U, 0U, 9U, 0U};

    std::vector<double>   out_st(cap, -1.0);
    std::vector<double>   out_sa(cap, -1.0);
    std::vector<double>   out_sf(cap, -1.0);
    std::vector<uint32_t> out_lo(cap, 99U);
    std::vector<double>   out_t(cap, -1.0);
    std::vector<uint32_t> q_out(cap, 99U);
    std::vector<uint32_t> status(cap, 99U);

    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        xs_lookup(q_in.data(),
                  energy.data(),
                  mat.data(),
                  grid.data(),
                  mat_st.data(),
                  mat_sa.data(),
                  mat_sf.data(),
                  out_st.data(),
                  out_sa.data(),
                  out_sf.data(),
                  out_lo.data(),
                  out_t.data(),
                  q_out.data(),
                  status.data(),
                  4U,
                  2U,
                  cap,
                  cap);
    });

    // Lane 0: E=3.0 -> bracket [1, 2], t=0.5, st=30.0, sa=6.0, sf=0.0.
    require(status[0] == atome_mc::k_ok, "xs_lookup lane0 ok");
    require(out_lo[0] == 1U, "xs_lookup lane0 lo=1");
    require_bits_eq(out_t[0], 0.5, "xs_lookup lane0 t");
    require_bits_eq(out_st[0], 30.0, "xs_lookup lane0 st");
    require_bits_eq(out_sa[0], 6.0, "xs_lookup lane0 sa");
    require_bits_eq(out_sf[0], 0.0, "xs_lookup lane0 sf");
    require(q_out[0] == 0U, "xs_lookup lane0 routed");

    // Lane 1: lower edge E=1.0 -> bracket [0, 1], t=0.0, st=10.0.
    require(status[1] == atome_mc::k_ok, "xs_lookup lane1 ok");
    require(out_lo[1] == 0U, "xs_lookup lane1 lo=0");
    require_bits_eq(out_t[1], 0.0, "xs_lookup lane1 t");
    require_bits_eq(out_st[1], 10.0, "xs_lookup lane1 st");

    // Lane 2: upper edge E=8.0 -> bracket [2, 3], t=1.0, st=80.0.
    require(status[2] == atome_mc::k_ok, "xs_lookup lane2 ok");
    require(out_lo[2] == 2U, "xs_lookup lane2 lo=2");
    require_bits_eq(out_t[2], 1.0, "xs_lookup lane2 t");
    require_bits_eq(out_st[2], 80.0, "xs_lookup lane2 st");

    // Lane 3: mat 1 at E=6.0 -> bracket [2, 3], t=0.5, st=12, sa=6, sf=3.
    require(status[3] == atome_mc::k_ok, "xs_lookup lane3 ok");
    require(out_lo[3] == 2U, "xs_lookup lane3 lo=2");
    require_bits_eq(out_st[3], 12.0, "xs_lookup lane3 st");
    require_bits_eq(out_sa[3], 6.0, "xs_lookup lane3 sa");
    require_bits_eq(out_sf[3], 3.0, "xs_lookup lane3 sf");

    // Fail-closed error lanes must not publish partial scratch.
    require(status[4] == atome_mc::k_err_xs_energy, "xs_lookup oob energy");
    require_bits_eq(out_st[4], -1.0, "xs_lookup oob no publish");
    require(status[5] == atome_mc::k_err_xs_material, "xs_lookup bad mat");
    require(status[6] == atome_mc::k_err_xs_energy, "xs_lookup nan energy");
}

void test_xs_lookup_hashed()
{
    constexpr unsigned kGridPts = 2048U;
    constexpr unsigned kMats    = 2U;
    constexpr unsigned kBins    = 512U;
    const double       e_min    = 1.0e-5;
    const double       e_max    = 2.0e7;
    const double       dln = std::log(e_max / e_min)
                             / static_cast<double>(kGridPts - 1U);

    std::vector<double> grid(kGridPts);
    for (unsigned i = 0U; i < kGridPts; ++i) {
        if (i == 0U) {
            grid[i] = e_min;
        } else if (i + 1U == kGridPts) {
            grid[i] = e_max;
        } else {
            const double base = e_min * std::exp(dln * static_cast<double>(i));
            const double jit  = ((i % 9U) == 0U) ? 0.9999 : 1.0;
            const double cand = base * jit;
            grid[i]           = (cand > grid[i - 1U])
                                    ? cand
                                    : std::nextafter(grid[i - 1U], e_max);
        }
    }

    const double          ln_e_min = std::log(grid.front());
    const double          inv_dln  = static_cast<double>(kBins)
                                     / (std::log(grid.back()) - ln_e_min);
    std::vector<uint32_t> offsets;
    offsets.reserve(kBins + 1U);
    offsets.push_back(0U);
    unsigned cursor = 0U;
    for (unsigned b = 1U; b < kBins; ++b) {
        const double edge = static_cast<double>(b);
        while (cursor + 1U < kGridPts - 1U
               && (std::log(grid[cursor + 1U]) - ln_e_min) * inv_dln < edge) {
            ++cursor;
        }
        offsets.push_back(cursor);
    }
    offsets.push_back(kGridPts - 1U);

    std::vector<double> mat_st(kMats * kGridPts);
    std::vector<double> mat_sa(kMats * kGridPts);
    std::vector<double> mat_sf(kMats * kGridPts);
    for (unsigned m = 0U; m < kMats; ++m) {
        for (unsigned i = 0U; i < kGridPts; ++i) {
            const std::size_t idx = static_cast<std::size_t>(m) * kGridPts + i;
            const double      v   = 1.0 + 0.5 * static_cast<double>(m)
                                    + 0.001 * static_cast<double>(i);
            mat_st[idx]           = v;
            mat_sa[idx]           = v * 0.4;
            mat_sf[idx]           = (m == 1U) ? (v * 0.2) : 0.0;
        }
    }

    std::vector<double>   energy;
    std::vector<uint32_t> mat;
    energy.push_back(e_min);
    energy.push_back(std::nextafter(e_min, e_max));
    energy.push_back(e_max);
    energy.push_back(std::nextafter(e_max, e_min));
    for (unsigned k : {1U, 31U, 255U, 512U, 1024U, 1500U, 2046U}) {
        energy.push_back(grid[k]);
        energy.push_back(std::nextafter(grid[k], e_min));
        energy.push_back(std::nextafter(grid[k], e_max));
    }
    uint64_t state = 0xD1B54A32D192ED03ULL;
    auto     next_u01 = [&]() -> double {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z          = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        z          = z ^ (z >> 31U);
        return static_cast<double>(z >> 11U) * (1.0 / 9007199254740992.0);
    };
    const double span_ln = std::log(e_max / e_min);
    for (unsigned i = 0U; i < 512U; ++i) {
        const double e = e_min * std::exp(span_ln * next_u01());
        energy.push_back(std::clamp(e, e_min, e_max));
    }
    // Add error-path lanes: out-of-range, bad material, NaN.
    energy.push_back(1.0e-8);
    energy.push_back(1.0e9);
    energy.push_back(1.0e3);
    energy.push_back(std::numeric_limits<double>::quiet_NaN());

    const unsigned cap = static_cast<unsigned>(energy.size());
    mat.resize(cap);
    std::vector<uint32_t> q_in(cap);
    for (unsigned i = 0U; i < cap; ++i) {
        q_in[i] = i;
        mat[i]  = (i + 2U == cap) ? 9U : (i & 1U);
    }

    std::vector<double>   ref_st(cap, -1.0), ref_sa(cap, -1.0), ref_sf(cap, -1.0);
    std::vector<uint32_t> ref_lo(cap, 99U), ref_qo(cap, 99U), ref_status(cap, 99U);
    std::vector<double>   ref_t(cap, -1.0);

    std::vector<double>   h_st(cap, -1.0), h_sa(cap, -1.0), h_sf(cap, -1.0);
    std::vector<uint32_t> h_lo(cap, 99U), h_qo(cap, 99U), h_status(cap, 99U);
    std::vector<double>   h_t(cap, -1.0);

    const unsigned blocks = ceil_div(cap, 256U);
    atome_mc_shim::launch_serial_1d(blocks, 256U, [&] {
        xs_lookup(q_in.data(),
                  energy.data(),
                  mat.data(),
                  grid.data(),
                  mat_st.data(),
                  mat_sa.data(),
                  mat_sf.data(),
                  ref_st.data(),
                  ref_sa.data(),
                  ref_sf.data(),
                  ref_lo.data(),
                  ref_t.data(),
                  ref_qo.data(),
                  ref_status.data(),
                  kGridPts,
                  kMats,
                  cap,
                  cap);
    });
    atome_mc_shim::launch_serial_1d(blocks, 256U, [&] {
        xs_lookup_hashed(q_in.data(),
                         energy.data(),
                         mat.data(),
                         grid.data(),
                         offsets.data(),
                         mat_st.data(),
                         mat_sa.data(),
                         mat_sf.data(),
                         h_st.data(),
                         h_sa.data(),
                         h_sf.data(),
                         h_lo.data(),
                         h_t.data(),
                         h_qo.data(),
                         h_status.data(),
                         ln_e_min,
                         inv_dln,
                         kBins,
                         kGridPts,
                         kMats,
                         cap,
                         cap);
    });

    for (unsigned i = 0U; i < cap; ++i) {
        require(h_status[i] == ref_status[i], "xs_lookup_hashed status eq");
        if (ref_status[i] == atome_mc::k_ok) {
            require(h_lo[i] == ref_lo[i], "xs_lookup_hashed lo eq");
            require(h_qo[i] == ref_qo[i], "xs_lookup_hashed queue_out eq");
            require_bits_eq(h_t[i], ref_t[i], "xs_lookup_hashed t eq");
            require_bits_eq(h_st[i], ref_st[i], "xs_lookup_hashed st eq");
            require_bits_eq(h_sa[i], ref_sa[i], "xs_lookup_hashed sa eq");
            require_bits_eq(h_sf[i], ref_sf[i], "xs_lookup_hashed sf eq");
        }
    }
}


// - kernel 2: advance_track tests section                                 - //

void test_advance_track()
{
    // Verify SplitMix64 known-answer word 0 from state 0 matches Rust kernel.
    const uint64_t word0 = atome_mc::splitmix64_mix(
        0ULL + 1ULL * atome_mc::k_splitmix_golden);
    require(word0 == 0xE220A8397B1DCDAFULL, "splitmix64 word0 exact");

    // 7 lanes covering surface collision, surface boundary, void leak,
    // Woodcock real, Woodcock virtual, Woodcock boundary, and majorant error.
    const unsigned              cap = 7U;
    const std::vector<uint32_t> q_in{0U, 1U, 2U, 3U, 4U, 5U, 6U};
    std::vector<double>         bx(cap, 0.0);
    std::vector<double>         by(cap, 0.0);
    std::vector<double>         bz(cap, 0.0);
    const std::vector<double>   bu(cap, 1.0);
    const std::vector<double>   bv(cap, 0.0);
    const std::vector<double>   bw(cap, 0.0);
    const std::vector<uint64_t> rbase{0U, 0U, 0U, 0U, 0U, 0U, 0U};
    const std::vector<uint64_t> rstride{16U, 16U, 16U, 16U, 16U, 16U, 16U};
    std::vector<uint64_t>       rctr(cap, 0U);
    const std::vector<uint8_t>  zone{0U, 0U, 0U, 1U, 1U, 1U, 1U};
    const std::vector<double>   st{0.5, 0.5, 0.0, 2.0, 0.0, 1.0, 2.5};
    const std::vector<double>   smaj{0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 2.0};
    const std::vector<double>   db{100.0, 0.01, -1.0, -1.0, -1.0, 0.0, -1.0};

    std::vector<double>   out_dist(cap, -1.0);
    std::vector<uint32_t> out_route(cap, 99U);
    std::vector<uint32_t> status(cap, 99U);

    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        advance_track(q_in.data(),
                      bx.data(),
                      by.data(),
                      bz.data(),
                      bu.data(),
                      bv.data(),
                      bw.data(),
                      rbase.data(),
                      rstride.data(),
                      rctr.data(),
                      zone.data(),
                      st.data(),
                      smaj.data(),
                      db.data(),
                      out_dist.data(),
                      out_route.data(),
                      status.data(),
                      0ULL,
                      cap,
                      cap);
    });

    const double r0 = atome_mc::mc_bits_to_f64((word0 >> 12U)
                                               | atome_mc::k_f64_one_bits)
                      - 1.0;
    const double expected_surf_dist = -std::log(1.0 - r0) / 0.5;
    const double expected_wood_dist = -std::log(1.0 - r0) / 2.0;

    // Lane 0: surface collision -> moved by expected_surf_dist.
    require(status[0] == atome_mc::k_ok, "advance lane0 ok");
    require(out_route[0] == atome_mc::k_route_collision, "advance lane0 coll");
    require_bits_eq(out_dist[0], expected_surf_dist, "advance lane0 dist");
    require_bits_eq(bx[0], expected_surf_dist, "advance lane0 x");
    require(rctr[0] == 1U, "advance lane0 ctr");

    // Lane 1: surface boundary wins -> position stays 0.0.
    require(status[1] == atome_mc::k_ok, "advance lane1 ok");
    require(out_route[1] == atome_mc::k_route_surface_cross,
            "advance lane1 surf");
    require_bits_eq(out_dist[1], 0.01, "advance lane1 dist");
    require_bits_eq(bx[1], 0.0, "advance lane1 x unchanged");

    // Lane 2: void with no boundary -> leaked (terminated).
    require(status[2] == atome_mc::k_ok, "advance lane2 ok");
    require(out_route[2] == atome_mc::k_route_terminated,
            "advance lane2 leak");

    // Lane 3: Woodcock sigma_t == sigma_maj -> always real collision.
    require(status[3] == atome_mc::k_ok, "advance lane3 ok");
    require(out_route[3] == atome_mc::k_route_collision, "advance lane3 real");
    require_bits_eq(bx[3], expected_wood_dist, "advance lane3 x");
    require(rctr[3] == 2U, "advance lane3 ctr=2");

    // Lane 4: Woodcock sigma_t == 0 -> always virtual -> XsLookup.
    require(status[4] == atome_mc::k_ok, "advance lane4 ok");
    require(out_route[4] == atome_mc::k_route_xs_lookup,
            "advance lane4 virtual");
    require_bits_eq(bx[4], expected_wood_dist, "advance lane4 x");

    // Lane 5: Woodcock boundary 0.0 wins -> position unchanged.
    require(status[5] == atome_mc::k_ok, "advance lane5 ok");
    require(out_route[5] == atome_mc::k_route_surface_cross,
            "advance lane5 boundary");
    require_bits_eq(bx[5], 0.0, "advance lane5 x unchanged");

    // Lane 6: majorant violated (2.5 > 2.0) -> fail closed.
    require(status[6] == atome_mc::k_err_majorant, "advance lane6 majorant");
}


// - kernel 3: surface_cross tests section                                 - //

void test_surface_cross()
{
    // Two adjacent slabs along x: cell 0 = (0, 10) mat 0, cell 1 = (10, 20)
    // mat 1.
    const std::vector<double>   cxmin{0.0, 10.0};
    const std::vector<double>   cxmax{10.0, 20.0};
    const std::vector<double>   cymin{-1e100, -1e100};
    const std::vector<double>   cymax{1e100, 1e100};
    const std::vector<double>   czmin{-1e100, -1e100};
    const std::vector<double>   czmax{1e100, 1e100};
    const std::vector<uint32_t> cmat{0U, 1U};

    // 4 lanes: 0=internal cross 0->1, 1=outer leak past x=20, 2=budget hit,
    // 3=invalid zero distance.
    const unsigned              cap = 4U;
    const std::vector<uint32_t> q_in{0U, 1U, 2U, 3U};
    std::vector<double>         bx{5.0, 15.0, 5.0, 5.0};
    std::vector<double>         by(cap, 0.0);
    std::vector<double>         bz(cap, 0.0);
    const std::vector<double>   bu(cap, 1.0);
    const std::vector<double>   bv(cap, 0.0);
    const std::vector<double>   bw(cap, 0.0);
    const std::vector<double>   wt{1.0, 2.0, 1.0, 1.0};
    std::vector<uint32_t>       cell{0U, 1U, 0U, 0U};
    std::vector<uint32_t>       mat{0U, 1U, 0U, 0U};
    std::vector<uint32_t>       crossings{0U, 1U, 10000U, 0U};
    const std::vector<double>   hdist{5.0, 5.0, 5.0, 0.0};
    const std::vector<uint8_t>  hsense{1U, 0U, 1U, 1U};

    std::vector<uint32_t> out_route(cap, 99U);
    std::vector<uint8_t>  out_leaked(cap, 99U);
    std::vector<double>   out_curr(cap, 0.0);
    std::vector<uint32_t> status(cap, 99U);

    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        surface_cross(q_in.data(),
                      bx.data(),
                      by.data(),
                      bz.data(),
                      bu.data(),
                      bv.data(),
                      bw.data(),
                      wt.data(),
                      cell.data(),
                      mat.data(),
                      crossings.data(),
                      hdist.data(),
                      hsense.data(),
                      cxmin.data(),
                      cxmax.data(),
                      cymin.data(),
                      cymax.data(),
                      czmin.data(),
                      czmax.data(),
                      cmat.data(),
                      out_route.data(),
                      out_leaked.data(),
                      out_curr.data(),
                      status.data(),
                      2U,
                      cap,
                      cap);
    });

    const double expected_x0 = 5.0 + (5.0 + 1.0e-9 * 5.0) * 1.0;
    require(status[0] == atome_mc::k_ok, "surface lane0 ok");
    require(cell[0] == 1U && mat[0] == 1U, "surface lane0 entered cell1");
    require(out_route[0] == atome_mc::k_route_xs_lookup,
            "surface lane0 route");
    require(out_leaked[0] == 0U, "surface lane0 not leaked");
    require_bits_eq(bx[0], expected_x0, "surface lane0 x exact");
    require_bits_eq(out_curr[0], 1.0, "surface lane0 +current");

    require(status[1] == atome_mc::k_ok, "surface lane1 ok");
    require(out_route[1] == atome_mc::k_route_terminated,
            "surface lane1 leaked");
    require(out_leaked[1] == 1U, "surface lane1 leaked flag");
    require_bits_eq(out_curr[1], -2.0, "surface lane1 -current");

    require(status[2] == atome_mc::k_err_crossing_budget,
            "surface lane2 budget");
    require(status[3] == atome_mc::k_err_invalid_hit, "surface lane3 bad hit");
}


// - kernel 4: collision tests section                                     - //

void test_collision()
{
    // 5 lanes: 0=pure absorber, 1=pure scatterer, 2=fissile (nu=2.5),
    // 3=invalid xs (sa > st), 4=collision budget exhausted.
    const unsigned              cap = 5U;
    const std::vector<uint32_t> q_in{0U, 1U, 2U, 3U, 4U};
    std::vector<double>         bu(cap, 1.0);
    std::vector<double>         bv(cap, 0.0);
    std::vector<double>         bw(cap, 0.0);
    const std::vector<double>   wt(cap, 1.0);
    const std::vector<uint64_t> rbase{0U, 16U, 32U, 48U, 64U};
    const std::vector<uint64_t> rstride(cap, 16U);
    std::vector<uint64_t>       rctr(cap, 0U);
    std::vector<uint32_t>       colls{0U, 0U, 0U, 0U, 9999U};
    const std::vector<double>   st{0.5, 1.0, 1.0, 0.5, 1.0};
    const std::vector<double>   sa{0.5, 0.0, 1.0, 0.9, 0.5};
    const std::vector<double>   sf{0.0, 0.0, 1.0, 0.0, 0.0};
    const std::vector<double>   rx{0.5, 0.2, 0.3, 0.1, 0.1};

    std::vector<uint32_t> out_route(cap, 99U);
    std::vector<uint32_t> out_sec(cap, 99U);
    std::vector<double>   out_tally(cap, -1.0);
    std::vector<uint32_t> status(cap, 99U);

    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        collision(q_in.data(),
                  bu.data(),
                  bv.data(),
                  bw.data(),
                  wt.data(),
                  rbase.data(),
                  rstride.data(),
                  rctr.data(),
                  colls.data(),
                  st.data(),
                  sa.data(),
                  sf.data(),
                  rx.data(),
                  out_route.data(),
                  out_sec.data(),
                  out_tally.data(),
                  status.data(),
                  2.5,
                  42ULL,
                  cap,
                  cap);
    });

    // Lane 0: pure absorber -> Capture.
    require(status[0] == atome_mc::k_ok, "collision lane0 ok");
    require(out_route[0] == atome_mc::k_route_terminated,
            "collision lane0 capture");
    require_bits_eq(out_tally[0], (1.0 * 0.5) / 0.5, "collision lane0 tally");

    // Lane 1: pure scatterer -> ElasticScatter with unit exit direction.
    require(status[1] == atome_mc::k_ok, "collision lane1 ok");
    require(out_route[1] == atome_mc::k_route_xs_lookup,
            "collision lane1 scatter");
    const double norm = std::sqrt(bu[1] * bu[1] + bv[1] * bv[1]
                                  + bw[1] * bw[1]);
    require(std::fabs(norm - 1.0) < 1e-12, "collision lane1 unit dir");
    require(rctr[1] == 3U, "collision lane1 3 draws (outcome, mu, phi)");

    // Lane 2: pure fissile with nu=2.5 -> FissionBank, 2 or 3 secondaries.
    require(status[2] == atome_mc::k_ok, "collision lane2 ok");
    require(out_route[2] == atome_mc::k_route_fission_bank,
            "collision lane2 fission");
    require(out_sec[2] == 2U || out_sec[2] == 3U, "collision lane2 mult");

    // Lane 3: invalid xs sa > st -> fail closed.
    require(status[3] == atome_mc::k_err_invalid_xs, "collision lane3 bad xs");

    // Lane 4: collision budget exhausted -> fail closed.
    require(status[4] == atome_mc::k_err_collision_budget,
            "collision lane4 budget");

    // Explicit fail-closed unsupported fission mode (fission_nu < 0).
    std::vector<uint32_t> q_fis{2U};
    rctr[2]  = 0U;
    colls[2] = 0U;
    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        collision(q_fis.data(),
                  bu.data(),
                  bv.data(),
                  bw.data(),
                  wt.data(),
                  rbase.data(),
                  rstride.data(),
                  rctr.data(),
                  colls.data(),
                  st.data(),
                  sa.data(),
                  sf.data(),
                  rx.data(),
                  out_route.data(),
                  out_sec.data(),
                  out_tally.data(),
                  status.data(),
                  -1.0,
                  42ULL,
                  cap,
                  1U);
    });
    require(status[2] == atome_mc::k_err_fission_unsupported,
            "collision unsupported fission fail-closed");
}


// - kernel 5: compact_queue tests section                                 - //

void run_compact_with_schedule(const unsigned               n,
                               const std::vector<unsigned>& sched)
{
    const unsigned        n_blocks = ceil_div(n, 256U);
    std::vector<uint32_t> q_in(n);
    std::vector<uint8_t>  keep(n);
    std::vector<uint32_t> expected;
    std::vector<uint32_t> expected_offsets(n + 1U, 0U);
    uint32_t              acc = 0U;

    for (unsigned i = 0U; i < n; ++i) {
        q_in[i]         = 1000U + i * 3U;
        const uint8_t f = static_cast<uint8_t>(((i * 37U + 11U) % 5U) < 2U);
        keep[i]         = f;
        expected_offsets[i] = acc;
        if (f == 1U) {
            expected.push_back(q_in[i]);
            ++acc;
        }
    }
    expected_offsets[n] = acc;

    std::vector<uint32_t> local_off(n, 0U);
    std::vector<uint32_t> blk_tot(n_blocks, 0U);
    std::vector<uint32_t> blk_off(n_blocks, 0U);
    std::vector<uint32_t> out_kept(1U, 0U);
    std::vector<uint32_t> scan_status(1U, 99U);
    std::vector<uint32_t> q_out(n, 0U);
    std::vector<uint32_t> offsets(n + 1U, 0U);
    std::vector<uint32_t> status(n, 99U);

    // Phase 1 under permuted CTA arrival schedule.
    atome_mc_shim::launch_permuted_1d(sched, n_blocks, 256U, [&] {
        compact_queue_block_scan(
            keep.data(), local_off.data(), blk_tot.data(), status.data(), n);
    });
    // Phase 2 ascending block scan.
    atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
        compact_queue_scan_blocks(blk_tot.data(),
                                  blk_off.data(),
                                  out_kept.data(),
                                  scan_status.data(),
                                  n_blocks);
    });
    // Phase 3 under permuted CTA arrival schedule.
    atome_mc_shim::launch_permuted_1d(sched, n_blocks, 256U, [&] {
        compact_queue(q_in.data(),
                      keep.data(),
                      local_off.data(),
                      blk_off.data(),
                      out_kept.data(),
                      q_out.data(),
                      offsets.data(),
                      status.data(),
                      n);
    });

    require(scan_status[0] == atome_mc::k_ok, "compact scan ok");
    require(out_kept[0] == acc, "compact kept count exact");
    require(offsets == expected_offsets, "compact offsets exact");
    q_out.resize(out_kept[0]);
    require(q_out == expected, "compact gathered lanes exact");
}

void test_compact_queue()
{
    // 24 S_4 CTA schedules on 1000 lanes (4 blocks) + 16 grid=6 on 1500 lanes.
    for (const auto& s : build_s4_schedules()) {
        run_compact_with_schedule(1000U, s);
    }
    for (const auto& s : build_grid6_schedules()) {
        run_compact_with_schedule(1500U, s);
    }

    // Fail-closed on invalid flag value 2.
    const std::vector<uint8_t> bad_keep{1U, 2U, 0U};
    std::vector<uint32_t>      local_off(3U, 0U);
    std::vector<uint32_t>      blk_tot(1U, 0U);
    std::vector<uint32_t>      status(3U, 0U);
    atome_mc_shim::launch_cta_1d(1U, 256U, [&] {
        compact_queue_block_scan(bad_keep.data(),
                                 local_off.data(),
                                 blk_tot.data(),
                                 status.data(),
                                 3U);
    });
    require(status[1] == atome_mc::k_err_bad_flag,
            "compact bad flag fail-closed");
}


// - kernel 6: reduce_tallies tests section                                - //

std::vector<double> make_non_associative_lanes(const unsigned n_lanes,
                                               const unsigned tally)
{
    std::vector<double> v(n_lanes);
    for (unsigned i = 0U; i < n_lanes; ++i) {
        // Mix huge and tiny magnitudes with alternating signs so FP64
        // reassociation would noticeably alter the rounded bit pattern.
        if (i == 0U) {
            v[i] = 1.0e16 + static_cast<double>(tally) * 1.0e15;
        } else if (i == 256U) {
            v[i] = -1.0e16 - static_cast<double>(tally) * 1.0e15;
        } else {
            const double sign = ((i % 3U) == 0U) ? -1.0 : 1.0;
            v[i] = sign
                   * (0.125
                      + static_cast<double>((i * 17U + tally * 7U) % 97U)
                            * 1.0e-4);
        }
    }
    return v;
}

void verify_reduce_schedule(const unsigned               n_lanes,
                            const unsigned               n_tallies,
                            const std::vector<unsigned>& block_sched,
                            const std::vector<double>&   scratch,
                            const std::vector<double>&   expected)
{
    const unsigned n_blocks   = ceil_div(n_lanes, 256U);
    const unsigned total_ctas = n_tallies * n_blocks;
    // Expand per-block schedule across all tallies (interleaved arrival).
    std::vector<unsigned> cta_sched;
    cta_sched.reserve(total_ctas);
    for (const unsigned b : block_sched) {
        for (unsigned t = 0U; t < n_tallies; ++t) {
            cta_sched.push_back(t * n_blocks + b);
        }
    }

    std::vector<double>   partials(total_ctas, 0.0);
    std::vector<uint32_t> blk_status(total_ctas, 99U);
    std::vector<double>   out(n_tallies, 0.0);
    std::vector<uint32_t> status(n_tallies, 99U);

    atome_mc_shim::launch_permuted_1d(cta_sched, total_ctas, 256U, [&] {
        reduce_tallies_pass1(scratch.data(),
                             partials.data(),
                             blk_status.data(),
                             n_lanes,
                             n_tallies,
                             n_blocks);
    });
    atome_mc_shim::launch_cta_1d(n_tallies, 256U, [&] {
        reduce_tallies(partials.data(),
                       blk_status.data(),
                       out.data(),
                       status.data(),
                       n_lanes,
                       n_tallies,
                       n_blocks);
    });

    for (unsigned t = 0U; t < n_tallies; ++t) {
        require(status[t] == atome_mc::k_ok, "reduce tally ok");
        require_bits_eq(out[t], expected[t], "reduce tally bit-exact");
    }
}

void test_reduce_tallies()
{
    // 40-schedule CTA permutation verification:
    //   24 S_4 schedules on grid=4 (n_lanes=1000, n_tallies=3)
    //   16 schedules on grid=6     (n_lanes=1500, n_tallies=3)
    const unsigned      n_tallies = 3U;
    std::vector<double> scratch4;
    std::vector<double> exp4;
    for (unsigned t = 0U; t < n_tallies; ++t) {
        const auto lanes = make_non_associative_lanes(1000U, t);
        exp4.push_back(scalar_canonical_reduce(lanes));
        scratch4.insert(scratch4.end(), lanes.begin(), lanes.end());
    }

    // Sanity check: reversed Pass 2 block order DOES change binary64 bits
    // (proving the fixture genuinely tests IEEE-754 non-associativity).
    {
        const auto lanes0 = make_non_associative_lanes(1000U, 0U);
        double     p[4]   = {0.0, 0.0, 0.0, 0.0};
        for (unsigned b = 0U; b < 4U; ++b) {
            const unsigned end = std::min((b + 1U) * 256U, 1000U);
            for (unsigned i = b * 256U; i < end; ++i) {
                p[b] = p[b] + lanes0[i];
            }
        }
        const double fwd = (((0.0 + p[0]) + p[1]) + p[2]) + p[3];
        const double rev = (((0.0 + p[3]) + p[2]) + p[1]) + p[0];
        require(f64_bits(fwd) != f64_bits(rev),
                "reduce fixture is genuinely non-associative in fp64");
    }

    for (const auto& s : build_s4_schedules()) {
        verify_reduce_schedule(1000U, n_tallies, s, scratch4, exp4);
    }

    std::vector<double> scratch6;
    std::vector<double> exp6;
    for (unsigned t = 0U; t < n_tallies; ++t) {
        const auto lanes = make_non_associative_lanes(1500U, t);
        exp6.push_back(scalar_canonical_reduce(lanes));
        scratch6.insert(scratch6.end(), lanes.begin(), lanes.end());
    }
    for (const auto& s : build_grid6_schedules()) {
        verify_reduce_schedule(1500U, n_tallies, s, scratch6, exp6);
    }

    // Fail-closed on NaN input.
    std::vector<double>   nan_scratch{1.0,
                                      std::numeric_limits<double>::quiet_NaN(),
                                      2.0};
    std::vector<double>   partials(1U, 0.0);
    std::vector<uint32_t> blk_st(1U, 0U);
    std::vector<double>   out(1U, -1.0);
    std::vector<uint32_t> st(1U, 0U);
    atome_mc_shim::launch_cta_1d(1U, 256U, [&] {
        reduce_tallies_pass1(
            nan_scratch.data(), partials.data(), blk_st.data(), 3U, 1U, 1U);
    });
    atome_mc_shim::launch_cta_1d(1U, 256U, [&] {
        reduce_tallies(
            partials.data(), blk_st.data(), out.data(), st.data(), 3U, 1U, 1U);
    });
    require(st[0] == atome_mc::k_err_nonfinite_input,
            "reduce NaN input fail-closed");

    // Fail-closed on empty reduction (n_lanes == 0).
    atome_mc_shim::launch_cta_1d(1U, 256U, [&] {
        reduce_tallies(
            partials.data(), blk_st.data(), out.data(), st.data(), 0U, 1U, 0U);
    });
    require(st[0] == atome_mc::k_err_empty_reduction,
            "reduce empty fail-closed");

    // Multi-chunk Pass 2 (> 256 blocks) + single-CTA grid-stride parity check.
    {
        constexpr unsigned  kBigLanes  = 66000U;
        constexpr unsigned  kBigBlocks = ceil_div(kBigLanes, 256U);
        const auto          big0 = make_non_associative_lanes(kBigLanes, 0U);
        const auto          big1 = make_non_associative_lanes(kBigLanes, 1U);
        std::vector<double> big_scratch;
        big_scratch.reserve(2U * kBigLanes);
        big_scratch.insert(big_scratch.end(), big0.begin(), big0.end());
        big_scratch.insert(big_scratch.end(), big1.begin(), big1.end());
        std::vector<double>   big_partials(2U * kBigBlocks, 0.0);
        std::vector<uint32_t> big_bst(2U * kBigBlocks, 99U);
        std::vector<double>   big_out(2U, 0.0);
        std::vector<uint32_t> big_st(2U, 99U);
        atome_mc_shim::launch_cta_1d(2U * kBigBlocks, 256U, [&] {
            reduce_tallies_pass1(big_scratch.data(),
                                 big_partials.data(),
                                 big_bst.data(),
                                 kBigLanes,
                                 2U,
                                 kBigBlocks);
        });
        atome_mc_shim::launch_cta_1d(1U, 256U, [&] {
            reduce_tallies(big_partials.data(),
                           big_bst.data(),
                           big_out.data(),
                           big_st.data(),
                           kBigLanes,
                           2U,
                           kBigBlocks);
        });
        require(big_st[0] == atome_mc::k_ok && big_st[1] == atome_mc::k_ok,
                "reduce multi-chunk pass2 ok");
        require_bits_eq(big_out[0],
                        scalar_canonical_reduce(big0),
                        "reduce multi-chunk t0 bit-exact");
        require_bits_eq(big_out[1],
                        scalar_canonical_reduce(big1),
                        "reduce multi-chunk t1 bit-exact");
    }

    // Print golden reference bit pattern for Rust cross-verification.
    std::cout << "GOLDEN_REDUCE_1000_T0=0x" << std::hex << std::setw(16)
              << std::setfill('0') << f64_bits(exp4[0]) << std::dec << "\n";
}


// - benchmark suite section                                               - //

double median_ms(std::vector<double>& samples)
{
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2U];
}

void print_bench_row(const char*    name,
                     const double   ms,
                     const double   lanes,
                     const uint64_t digest)
{
    const double m_lanes_s = (ms > 0.0) ? ((lanes / (ms * 1.0e-3)) * 1.0e-6)
                                        : 0.0;
    std::cout << "  " << std::left << std::setw(18) << name
              << " | med=" << std::right << std::fixed << std::setprecision(3)
              << std::setw(8) << ms << " ms | " << std::setw(8)
              << std::setprecision(2) << m_lanes_s << " M lanes/s | digest=0x"
              << std::hex << std::setw(16) << std::setfill('0') << digest
              << std::dec << std::setfill(' ') << "\n";
}

uint64_t xor_f64_digest(const std::vector<double>& v)
{
    uint64_t acc = 0ULL;
    for (const double x : v) {
        const uint64_t b = f64_bits(x);
        acc ^= (b << 7U) | (b >> 57U);
    }
    return acc;
}

uint64_t xor_u32_digest(const std::vector<uint32_t>& v)
{
    uint64_t acc = 0ULL;
    for (const uint32_t x : v) {
        acc = (acc * 1315423911ULL) ^ static_cast<uint64_t>(x);
    }
    return acc;
}

void bench_all_kernels()
{
    using Clock                 = std::chrono::steady_clock;
    constexpr unsigned kN       = 65536U;
    constexpr unsigned kBlocks  = kN / 256U;
    constexpr unsigned kGridPts = 4096U;
    constexpr unsigned kMats    = 4U;

    std::cout << "=== C++20 .cu Kernel Benchmarks (n=" << kN
              << " lanes, -O2 -ffp-contract=off) ===\n";

    std::vector<uint32_t> q_in(kN);
    std::iota(q_in.begin(), q_in.end(), 0U);

    // 1. xs_lookup.cu (4096-point energy grid, 4 materials).
    {
        std::vector<double> grid(kGridPts);
        for (unsigned g = 0U; g < kGridPts; ++g) {
            grid[g] = 1.0e-2 + static_cast<double>(g) * 2.5e3;
        }
        std::vector<double> mat_st(kMats * kGridPts);
        std::vector<double> mat_sa(kMats * kGridPts);
        std::vector<double> mat_sf(kMats * kGridPts);
        for (unsigned m = 0U; m < kMats; ++m) {
            for (unsigned g = 0U; g < kGridPts; ++g) {
                const std::size_t idx  = static_cast<std::size_t>(m) * kGridPts
                                         + g;
                const double      base = 1.0 + 0.25 * static_cast<double>(m)
                                         + 1.0e-4 * static_cast<double>(g);
                mat_st[idx]            = base;
                mat_sa[idx]            = base * 0.4;
                mat_sf[idx]            = (m == 1U) ? (base * 0.2) : 0.0;
            }
        }
        std::vector<double>   energy(kN);
        std::vector<uint32_t> mat(kN);
        const double          span = grid.back() - grid.front();
        for (unsigned i = 0U; i < kN; ++i) {
            const double frac = static_cast<double>((i * 2654435761U) & 65535U)
                                / 65536.0;
            energy[i]         = grid.front() + frac * span;
            mat[i]            = i & 3U;
        }
        std::vector<double>   out_st(kN, 0.0);
        std::vector<double>   out_sa(kN, 0.0);
        std::vector<double>   out_sf(kN, 0.0);
        std::vector<uint32_t> out_lo(kN, 0U);
        std::vector<double>   out_t(kN, 0.0);
        std::vector<uint32_t> q_out(kN, 0U);
        std::vector<uint32_t> status(kN, 0U);

        constexpr unsigned  kIters = 25U;
        std::vector<double> times;
        times.reserve(kIters);
        for (unsigned run = 0U; run <= kIters; ++run) {
            const auto t0 = Clock::now();
            atome_mc_shim::launch_serial_1d(kBlocks, 256U, [&] {
                xs_lookup(q_in.data(),
                          energy.data(),
                          mat.data(),
                          grid.data(),
                          mat_st.data(),
                          mat_sa.data(),
                          mat_sf.data(),
                          out_st.data(),
                          out_sa.data(),
                          out_sf.data(),
                          out_lo.data(),
                          out_t.data(),
                          q_out.data(),
                          status.data(),
                          kGridPts,
                          kMats,
                          kN,
                          kN);
            });
            const auto t1 = Clock::now();
            if (run > 0U) {
                times.push_back(std::chrono::duration<double, std::milli>(t1
                                                                          - t0)
                                    .count());
            }
        }
        print_bench_row("xs_lookup.cu",
                        median_ms(times),
                        static_cast<double>(kN),
                        xor_f64_digest(out_st) ^ xor_f64_digest(out_sa)
                            ^ xor_f64_digest(out_sf));
    }

    // 2. advance_track.cu (50% Zone 0 surface, 50% Zone 1 Woodcock).
    {
        std::vector<double>   bx(kN, 0.0);
        std::vector<double>   by(kN, 0.0);
        std::vector<double>   bz(kN, 0.0);
        std::vector<double>   bu(kN, 0.6);
        std::vector<double>   bv(kN, 0.8);
        std::vector<double>   bw(kN, 0.0);
        std::vector<uint64_t> rbase(kN);
        std::vector<uint64_t> rstride(kN, 1024U);
        std::vector<uint64_t> rctr(kN, 0U);
        std::vector<uint8_t>  zone(kN);
        std::vector<double>   st(kN);
        std::vector<double>   smaj(kN, 2.0);
        std::vector<double>   db(kN);
        for (unsigned i = 0U; i < kN; ++i) {
            rbase[i] = static_cast<uint64_t>(i) * 1024ULL;
            zone[i]  = static_cast<uint8_t>(i & 1U);
            st[i]    = 0.25 + 0.001 * static_cast<double>(i & 255U);
            db[i]    = ((i & 3U) == 0U) ? 0.2 : 50.0;
        }
        std::vector<double>   out_dist(kN, 0.0);
        std::vector<uint32_t> out_route(kN, 0U);
        std::vector<uint32_t> status(kN, 0U);

        constexpr unsigned  kIters = 25U;
        std::vector<double> times;
        times.reserve(kIters);
        for (unsigned run = 0U; run <= kIters; ++run) {
            std::fill(bx.begin(), bx.end(), 0.0);
            std::fill(by.begin(), by.end(), 0.0);
            std::fill(rctr.begin(), rctr.end(), 0U);
            const auto t0 = Clock::now();
            atome_mc_shim::launch_serial_1d(kBlocks, 256U, [&] {
                advance_track(q_in.data(),
                              bx.data(),
                              by.data(),
                              bz.data(),
                              bu.data(),
                              bv.data(),
                              bw.data(),
                              rbase.data(),
                              rstride.data(),
                              rctr.data(),
                              zone.data(),
                              st.data(),
                              smaj.data(),
                              db.data(),
                              out_dist.data(),
                              out_route.data(),
                              status.data(),
                              0x2026ULL,
                              kN,
                              kN);
            });
            const auto t1 = Clock::now();
            if (run > 0U) {
                times.push_back(std::chrono::duration<double, std::milli>(t1
                                                                          - t0)
                                    .count());
            }
        }
        print_bench_row("advance_track.cu",
                        median_ms(times),
                        static_cast<double>(kN),
                        xor_f64_digest(out_dist) ^ xor_f64_digest(bx)
                            ^ xor_u32_digest(out_route));
    }

    // 3. surface_cross.cu (8 adjacent slab cells along X).
    {
        constexpr unsigned    kCells = 8U;
        std::vector<double>   cxmin(kCells);
        std::vector<double>   cxmax(kCells);
        std::vector<double>   cymin(kCells, -1.0e100);
        std::vector<double>   cymax(kCells, 1.0e100);
        std::vector<double>   czmin(kCells, -1.0e100);
        std::vector<double>   czmax(kCells, 1.0e100);
        std::vector<uint32_t> cmat(kCells);
        for (unsigned c = 0U; c < kCells; ++c) {
            cxmin[c] = static_cast<double>(c) * 10.0;
            cxmax[c] = static_cast<double>(c + 1U) * 10.0;
            cmat[c]  = c & 3U;
        }
        std::vector<double>   bx(kN);
        std::vector<double>   by(kN, 0.0);
        std::vector<double>   bz(kN, 0.0);
        std::vector<double>   bu(kN, 1.0);
        std::vector<double>   bv(kN, 0.0);
        std::vector<double>   bw(kN, 0.0);
        std::vector<double>   wt(kN, 1.0);
        std::vector<uint32_t> cell(kN);
        std::vector<uint32_t> mat(kN);
        std::vector<uint32_t> crossings(kN, 0U);
        std::vector<double>   hdist(kN, 5.0);
        std::vector<uint8_t>  hsense(kN);
        for (unsigned i = 0U; i < kN; ++i) {
            const unsigned c = i % kCells;
            bx[i]            = static_cast<double>(c) * 10.0 + 5.0;
            cell[i]          = c;
            mat[i]           = c & 3U;
            hsense[i]        = static_cast<uint8_t>(i & 1U);
        }
        std::vector<uint32_t> out_route(kN, 0U);
        std::vector<uint8_t>  out_leaked(kN, 0U);
        std::vector<double>   out_curr(kN, 0.0);
        std::vector<uint32_t> status(kN, 0U);

        constexpr unsigned  kIters = 25U;
        std::vector<double> times;
        times.reserve(kIters);
        for (unsigned run = 0U; run <= kIters; ++run) {
            for (unsigned i = 0U; i < kN; ++i) {
                bx[i]        = static_cast<double>(i % kCells) * 10.0 + 5.0;
                crossings[i] = 0U;
            }
            const auto t0 = Clock::now();
            atome_mc_shim::launch_serial_1d(kBlocks, 256U, [&] {
                surface_cross(q_in.data(),
                              bx.data(),
                              by.data(),
                              bz.data(),
                              bu.data(),
                              bv.data(),
                              bw.data(),
                              wt.data(),
                              cell.data(),
                              mat.data(),
                              crossings.data(),
                              hdist.data(),
                              hsense.data(),
                              cxmin.data(),
                              cxmax.data(),
                              cymin.data(),
                              cymax.data(),
                              czmin.data(),
                              czmax.data(),
                              cmat.data(),
                              out_route.data(),
                              out_leaked.data(),
                              out_curr.data(),
                              status.data(),
                              kCells,
                              kN,
                              kN);
            });
            const auto t1 = Clock::now();
            if (run > 0U) {
                times.push_back(std::chrono::duration<double, std::milli>(t1
                                                                          - t0)
                                    .count());
            }
        }
        print_bench_row("surface_cross.cu",
                        median_ms(times),
                        static_cast<double>(kN),
                        xor_f64_digest(bx) ^ xor_f64_digest(out_curr)
                            ^ xor_u32_digest(out_route));
    }

    // 4. collision.cu (scatter/fission/capture mix).
    {
        std::vector<double>   bu(kN, 1.0);
        std::vector<double>   bv(kN, 0.0);
        std::vector<double>   bw(kN, 0.0);
        std::vector<double>   wt(kN, 1.0);
        std::vector<uint64_t> rbase(kN);
        std::vector<uint64_t> rstride(kN, 1024U);
        std::vector<uint64_t> rctr(kN, 0U);
        std::vector<uint32_t> colls(kN, 0U);
        std::vector<double>   st(kN, 1.0);
        std::vector<double>   sa(kN, 0.4);
        std::vector<double>   sf(kN, 0.25);
        std::vector<double>   rx(kN, 0.15);
        for (unsigned i = 0U; i < kN; ++i) {
            rbase[i] = static_cast<uint64_t>(i) * 1024ULL;
        }
        std::vector<uint32_t> out_route(kN, 0U);
        std::vector<uint32_t> out_sec(kN, 0U);
        std::vector<double>   out_tally(kN, 0.0);
        std::vector<uint32_t> status(kN, 0U);

        constexpr unsigned  kIters = 15U;
        std::vector<double> times;
        times.reserve(kIters);
        for (unsigned run = 0U; run <= kIters; ++run) {
            std::fill(rctr.begin(), rctr.end(), 0U);
            std::fill(colls.begin(), colls.end(), 0U);
            const auto t0 = Clock::now();
            atome_mc_shim::launch_serial_1d(kBlocks, 256U, [&] {
                collision(q_in.data(),
                          bu.data(),
                          bv.data(),
                          bw.data(),
                          wt.data(),
                          rbase.data(),
                          rstride.data(),
                          rctr.data(),
                          colls.data(),
                          st.data(),
                          sa.data(),
                          sf.data(),
                          rx.data(),
                          out_route.data(),
                          out_sec.data(),
                          out_tally.data(),
                          status.data(),
                          2.5,
                          0x2026ULL,
                          kN,
                          kN);
            });
            const auto t1 = Clock::now();
            if (run > 0U) {
                times.push_back(std::chrono::duration<double, std::milli>(t1
                                                                          - t0)
                                    .count());
            }
        }
        print_bench_row("collision.cu",
                        median_ms(times),
                        static_cast<double>(kN),
                        xor_f64_digest(bu) ^ xor_f64_digest(bv)
                            ^ xor_u32_digest(out_route));
    }

    // 5. compact_queue.cu (3-phase multi-block compaction via 256-thread CTA).
    {
        std::vector<uint8_t> keep(kN);
        for (unsigned i = 0U; i < kN; ++i) {
            keep[i] = static_cast<uint8_t>(((i * 37U + 11U) % 5U) < 2U);
        }
        std::vector<uint32_t> local_off(kN, 0U);
        std::vector<uint32_t> blk_tot(kBlocks, 0U);
        std::vector<uint32_t> blk_off(kBlocks, 0U);
        std::vector<uint32_t> out_kept(1U, 0U);
        std::vector<uint32_t> scan_status(1U, 0U);
        std::vector<uint32_t> q_out(kN, 0U);
        std::vector<uint32_t> offsets(kN + 1U, 0U);
        std::vector<uint32_t> status(kN, 0U);

        constexpr unsigned  kIters = 3U;
        std::vector<double> times;
        times.reserve(kIters);
        for (unsigned run = 0U; run <= kIters; ++run) {
            const auto t0 = Clock::now();
            atome_mc_shim::launch_cta_1d(kBlocks, 256U, [&] {
                compact_queue_block_scan(keep.data(),
                                         local_off.data(),
                                         blk_tot.data(),
                                         status.data(),
                                         kN);
            });
            atome_mc_shim::launch_serial_1d(1U, 256U, [&] {
                compact_queue_scan_blocks(blk_tot.data(),
                                          blk_off.data(),
                                          out_kept.data(),
                                          scan_status.data(),
                                          kBlocks);
            });
            atome_mc_shim::launch_serial_1d(kBlocks, 256U, [&] {
                compact_queue(q_in.data(),
                              keep.data(),
                              local_off.data(),
                              blk_off.data(),
                              out_kept.data(),
                              q_out.data(),
                              offsets.data(),
                              status.data(),
                              kN);
            });
            const auto t1 = Clock::now();
            if (run > 0U) {
                times.push_back(std::chrono::duration<double, std::milli>(t1
                                                                          - t0)
                                    .count());
            }
        }
        q_out.resize(out_kept[0]);
        print_bench_row("compact_queue.cu",
                        median_ms(times),
                        static_cast<double>(kN),
                        xor_u32_digest(q_out) ^ out_kept[0]);
    }

    // 6. reduce_tallies.cu (65,536 lanes x 1 tally, Pass 1 CTA + Pass 2).
    {
        constexpr unsigned    kTallies = 1U;
        const auto            scratch  = make_non_associative_lanes(kN, 0U);
        std::vector<double>   partials(kTallies * kBlocks, 0.0);
        std::vector<uint32_t> blk_status(kTallies * kBlocks, 0U);
        std::vector<double>   out(kTallies, 0.0);
        std::vector<uint32_t> status(kTallies, 0U);

        constexpr unsigned  kIters = 5U;
        std::vector<double> times;
        times.reserve(kIters);
        for (unsigned run = 0U; run <= kIters; ++run) {
            const auto t0 = Clock::now();
            atome_mc_shim::launch_cta_1d(kTallies * kBlocks, 256U, [&] {
                reduce_tallies_pass1(scratch.data(),
                                     partials.data(),
                                     blk_status.data(),
                                     kN,
                                     kTallies,
                                     kBlocks);
            });
            atome_mc_shim::launch_cta_1d(kTallies, 256U, [&] {
                reduce_tallies(partials.data(),
                               blk_status.data(),
                               out.data(),
                               status.data(),
                               kN,
                               kTallies,
                               kBlocks);
            });
            const auto t1 = Clock::now();
            if (run > 0U) {
                times.push_back(std::chrono::duration<double, std::milli>(t1
                                                                          - t0)
                                    .count());
            }
        }
        print_bench_row("reduce_tallies.cu",
                        median_ms(times),
                        static_cast<double>(kN),
                        f64_bits(out[0]));
    }
}

}  // namespace


// - main section                                                          - //

int main(const int argc, char** argv)
{
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") {
            bench_all_kernels();
            return 0;
        }
    }

    test_xs_lookup();
    test_xs_lookup_hashed();
    test_advance_track();
    test_surface_cross();
    test_collision();
    test_compact_queue();
    test_reduce_tallies();

    std::cout << "mc_cuda_emulation_test: " << g_checks << " checks, "
              << g_failed << " failed (6/6 kernels, 40+40 CTA schedules)\n";
    return (g_failed == 0) ? 0 : 1;
}
