// SPDX-License-Identifier: MIT
// Symbolic ExprDag harness compiling local CUDA `.cu` kernels
// (`cram16_batched.cu`, `cmfd_resident.cu`, `subchannel_th.cu`) with
// `atome::f64 = opgraph::Real64`.
//
// Each subcommand resets the global arena, injects symbolic input leaves,
// runs the unmodified CUDA kernel under host-side CTA emulation, and emits
// canonical `OUT`, `META`, or `MUT` lines consumed by `opgraph_equiv.rs`.

#include "expr_dag.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>


// - types section                                                         - //

// Override the `.cu` typedef header guard so `atome::f64` resolves to the
// symbolic recording scalar `opgraph::Real64` before including kernel sources.
#define ATOME_CUDA_TYPES_DEFINED
namespace atome {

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

}  // namespace atome

// Minimal CUDA grid/block index vector emulated per host thread.
struct Dim3 {
    unsigned x, y, z;
};

// Host-emulated CUDA built-in indices and synchronization primitives.
thread_local Dim3      threadIdx{0, 0, 0};
thread_local Dim3      blockIdx{0, 0, 0};
static Dim3            blockDim{1, 1, 1};
static Dim3            gridDim{1, 1, 1};
static std::barrier<>* g_bar       = nullptr;  // Full-CTA `__syncthreads`.
static std::barrier<>* g_warp0_bar = nullptr;  // Warp-0 shuffle barrier.
static atome::f64      g_shfl_buf[32];         // Staging slot for warp shfl.


// - device helpers section                                                - //

// Host-compilation shims neutralizing CUDA qualifiers and launch attributes.
#define __global__
#define __restrict__
#define __shared__ static
#define __constant__ static const
#define __launch_bounds__(...)
#define __syncthreads() (g_bar->arrive_and_wait())
#define __device__
#define __forceinline__ inline
#define volatile

// Emulates warp-0 `__shfl_down_sync` using two barriers around `g_shfl_buf`
// so reads complete before any lane overwrites its slot on the next step.
static inline atome::f64
__shfl_down_sync(unsigned /*mask*/, atome::f64 val, unsigned delta)
{
    const unsigned lane = threadIdx.x & 31U;
    g_shfl_buf[lane]    = val;
    g_warp0_bar->arrive_and_wait();
    const atome::f64 out = (lane + delta < 32U) ? g_shfl_buf[lane + delta]
                                                : val;
    g_warp0_bar->arrive_and_wait();
    return out;
}

// Emulates `__threadfence()` as a sequentially consistent host memory fence.
static inline void __threadfence()
{
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

// Emulates integer `atomicAdd` via C++20 `std::atomic_ref::fetch_add`.
static inline int atomicAdd(int* p, int v)
{
    return std::atomic_ref<int>(*p).fetch_add(v);
}

// Emulates global-cache-bypassing load `__ldcg` as a direct host dereference.
template <class T> static inline T __ldcg(const T* p)
{
    return *p;
}

// Dynamic shared memory backing required by `subchannel_th.cu` on host.
atome::f64 atome_subchannel_dyn_shmem[1024];

#include "cmfd_resident.cu"
#include "cram16_batched.cu"
#include "subchannel_th.cu"

// Restore `volatile` after including `.cu` sources so host code is unaffected.
#undef volatile


// - functions section                                                     - //

// Launches `f` sequentially over all `(block, thread)` coordinates.
// Valid for kernels without inter-thread barriers or warp shuffles.
template <class F>
static void launch_serial(const unsigned grid, const unsigned block, F f)
{
    gridDim  = {grid, 1U, 1U};
    blockDim = {block, 1U, 1U};
    for (unsigned b = 0; b < grid; ++b) {
        blockIdx = {b, 0U, 0U};
        for (unsigned t = 0; t < block; ++t) {
            threadIdx = {t, 0U, 0U};
            f();
        }
    }
}

// Runs a persistent pool of `block` worker threads across CTAs ordered by
// `perm`. Start/done barriers isolate each CTA while honoring `__syncthreads`
// and warp-0 shuffles, exposing any CTA arrival-order dependence.
template <class F>
static void launch_pool_permuted(const std::vector<unsigned>& perm,
                                 const unsigned               block,
                                 F                            f)
{
    const unsigned grid = static_cast<unsigned>(perm.size());
    gridDim             = {grid, 1U, 1U};
    blockDim            = {block, 1U, 1U};
    std::barrier<> bar(static_cast<std::ptrdiff_t>(block));
    std::barrier<> warp0_bar(static_cast<std::ptrdiff_t>(block < 32U ? block
                                                                     : 32U));
    std::barrier<> start(static_cast<std::ptrdiff_t>(block) + 1);
    std::barrier<> done(static_cast<std::ptrdiff_t>(block) + 1);
    g_bar                         = &bar;
    g_warp0_bar                   = &warp0_bar;
    unsigned                 cur  = 0;
    bool                     quit = false;
    std::vector<std::thread> ts;
    ts.reserve(block);
    for (unsigned t = 0; t < block; ++t) {
        ts.emplace_back([&, t] {
            threadIdx = {t, 0U, 0U};
            for (;;) {
                start.arrive_and_wait();
                if (quit) {
                    return;
                }
                blockIdx = {cur, 0U, 0U};
                f();
                done.arrive_and_wait();
            }
        });
    }
    for (const unsigned b : perm) {
        cur = b;
        start.arrive_and_wait();
        done.arrive_and_wait();
    }
    quit = true;
    start.arrive_and_wait();
    for (auto& th : ts) {
        th.join();
    }
}

// Records symbolic outputs of `cram16_batched_ipf_f64` for a 2-zone, 3-row
// sparse CSR test fixture matching `opgraph_cram16_matches_unmodified_cu`.
static void run_cram16()
{
    opgraph::arena().reset();
    constexpr atome::int32_t    kZones  = 2;
    constexpr atome::int32_t    kRows   = 3;
    constexpr atome::int32_t    kNnz    = 5;
    std::vector<atome::int32_t> row_ptr = {0, 1, 3, 5};
    std::vector<atome::int32_t> col_idx = {0, 0, 1, 1, 2};
    std::vector<atome::f64> zone_vals(static_cast<std::size_t>(kZones * kNnz));
    const double            vals[kZones * kNnz] = {
        -1.0e-3,
        1.0e-3,
        -2.0e-3,
        2.0e-3,
        -5.0e-4,
        -3.0e-3,
        3.0e-3,
        -1.5e-3,
        1.5e-3,
        -8.0e-4,
    };
    for (std::size_t i = 0; i < zone_vals.size(); ++i) {
        zone_vals[i] = opgraph::Real64::input("a" + std::to_string(i),
                                              vals[i]);
    }
    std::vector<atome::f64> dt_s = {
        opgraph::Real64::input("dt0", 10.0),
        opgraph::Real64::input("dt1", 25.0),
    };
    std::vector<atome::f64> n_init(static_cast<std::size_t>(kZones * kRows));
    const double inits[kZones * kRows] = {1.0, 0.25, 0.05, 0.8, 0.4, 0.1};
    for (std::size_t i = 0; i < n_init.size(); ++i) {
        n_init[i] = opgraph::Real64::input("n" + std::to_string(i), inits[i]);
    }
    std::vector<atome::f64> n_out(static_cast<std::size_t>(kZones * kRows));
    std::vector<atome::f64> work_re(static_cast<std::size_t>(kZones * kRows
                                                             * kRows));
    std::vector<atome::f64> work_im(static_cast<std::size_t>(kZones * kRows
                                                             * kRows));
    std::vector<atome::f64> rhs_re(static_cast<std::size_t>(kZones * kRows));
    std::vector<atome::f64> rhs_im(static_cast<std::size_t>(kZones * kRows));

    launch_serial(1U, 128U, [&] {
        cram16_batched_ipf_f64(kZones,
                               kRows,
                               kNnz,
                               row_ptr.data(),
                               col_idx.data(),
                               zone_vals.data(),
                               dt_s.data(),
                               1,
                               1,
                               n_init.data(),
                               n_out.data(),
                               work_re.data(),
                               work_im.data(),
                               rhs_re.data(),
                               rhs_im.data());
    });

    for (std::size_t i = 0; i < n_out.size(); ++i) {
        std::cout << "OUT cram16_" << i << " " << n_out[i].sexpr() << "\n";
    }
    std::cout << "TRACE cram16 " << opgraph::arena().branch_trace() << "\n";
}

// Records symbolic outputs and full branch trace for a 1-zone, 3-row CRAM-16
// fixture crafted to cover zero-entry skip, partial-pivot swap, both sides of
// `dev_cmag_safe` and `dev_cdiv_smith`, and both outcomes of `clamp_neg`.
static void run_cram16_branches()
{
    opgraph::arena().reset();
    constexpr atome::int32_t    kZones     = 1;
    constexpr atome::int32_t    kRows      = 3;
    constexpr atome::int32_t    kNnz       = 5;
    std::vector<atome::int32_t> row_ptr    = {0, 2, 4, 5};
    std::vector<atome::int32_t> col_idx    = {0, 1, 0, 1, 2};
    const double                vals[kNnz] = {0.0, 1.0, 50.0, -2.0, -1.0};
    std::vector<atome::f64>     zone_vals(kNnz);
    for (std::size_t i = 0; i < zone_vals.size(); ++i) {
        zone_vals[i] = opgraph::Real64::input("a" + std::to_string(i),
                                              vals[i]);
    }
    std::vector<atome::f64> dt_s = {opgraph::Real64::input("dt0", 1.0)};
    const double            inits[kRows] = {-1.0, 0.5, 0.25};
    std::vector<atome::f64> n_init(kRows);
    for (std::size_t i = 0; i < n_init.size(); ++i) {
        n_init[i] = opgraph::Real64::input("n" + std::to_string(i), inits[i]);
    }
    std::vector<atome::f64> n_out(kRows);
    std::vector<atome::f64> work_re(static_cast<std::size_t>(kRows * kRows));
    std::vector<atome::f64> work_im(static_cast<std::size_t>(kRows * kRows));
    std::vector<atome::f64> rhs_re(kRows);
    std::vector<atome::f64> rhs_im(kRows);

    launch_serial(1U, 128U, [&] {
        cram16_batched_ipf_f64(kZones,
                               kRows,
                               kNnz,
                               row_ptr.data(),
                               col_idx.data(),
                               zone_vals.data(),
                               dt_s.data(),
                               1,
                               1,
                               n_init.data(),
                               n_out.data(),
                               work_re.data(),
                               work_im.data(),
                               rhs_re.data(),
                               rhs_im.data());
    });

    for (std::size_t i = 0; i < n_out.size(); ++i) {
        std::cout << "OUT cram16b_" << i << " " << n_out[i].sexpr() << "\n";
    }
    std::cout << "TRACE cram16_branches " << opgraph::arena().branch_trace()
              << "\n";
}

// Records symbolic outputs of `cmfd_fission_f64` on a 4-cell, 2-group mesh.
static void run_cmfd_fission()
{
    opgraph::arena().reset();
    constexpr atome::int32_t kCells  = 4;
    constexpr atome::int32_t kGroups = 2;
    std::vector<atome::f64>  vols(kCells), prod(kCells * kGroups),
        emit(kCells * kGroups);
    std::vector<atome::f64> x(2 * kCells * kGroups), y(2 * kCells * kGroups);
    for (int i = 0; i < kCells; ++i) {
        vols[i] = opgraph::Real64::input("v" + std::to_string(i),
                                         1.0 + 0.25 * i);
    }
    for (int i = 0; i < kCells * kGroups; ++i) {
        prod[i] = opgraph::Real64::input("p" + std::to_string(i),
                                         0.1 + 0.05 * i);
        emit[i] = opgraph::Real64::input("e" + std::to_string(i),
                                         (i % 2 == 0) ? 0.7 : 0.3);
    }
    for (int i = 0; i < 2 * kCells * kGroups; ++i) {
        x[i] = opgraph::Real64::input("x" + std::to_string(i), 0.5 + 0.1 * i);
    }
    launch_serial(1U, 256U, [&] {
        cmfd_fission_f64(kCells,
                         kGroups,
                         vols.data(),
                         prod.data(),
                         emit.data(),
                         x.data(),
                         y.data());
    });
    for (std::size_t i = 0; i < y.size(); ++i) {
        std::cout << "OUT fiss_" << i << " " << y[i].sexpr() << "\n";
    }
}

// Records symbolic outputs of `cmfd_scale_copy_f64` and `cmfd_scale_f64`.
static void run_cmfd_scale()
{
    opgraph::arena().reset();
    constexpr atome::int64_t kN    = 4;
    const atome::f64         alpha = opgraph::Real64::input("alpha", 1.75);
    std::vector<atome::f64>  src(kN), dst(kN), x(kN);
    for (atome::int64_t i = 0; i < kN; ++i) {
        src[i] = opgraph::Real64::input("s" + std::to_string(i),
                                        1.0 + 0.5 * i);
        x[i] = opgraph::Real64::input("x" + std::to_string(i), 2.0 - 0.25 * i);
    }
    launch_serial(1U, 256U, [&] {
        cmfd_scale_copy_f64(kN, alpha, src.data(), dst.data());
    });
    launch_serial(1U, 256U, [&] { cmfd_scale_f64(kN, alpha, x.data()); });
    for (std::size_t i = 0; i < dst.size(); ++i) {
        std::cout << "OUT scopy_" << i << " " << dst[i].sexpr() << "\n";
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
        std::cout << "OUT scale_" << i << " " << x[i].sexpr() << "\n";
    }
}

// Evaluates `atome::cmfd::coarse_dot3_last_block` once under CTA arrival
// schedule `perm` and returns the three canonical DAG strings `(aa, ab, bb)`.
static std::vector<std::string>
eval_dot3_once(const std::vector<unsigned>& perm, const int n)
{
    opgraph::arena().reset();
    const int               grid = static_cast<int>(perm.size());
    std::vector<atome::f64> a(n), b(n),
        part(static_cast<std::size_t>(3 * grid));
    for (int i = 0; i < n; ++i) {
        // One element per thread (n = grid * 256) keeps symbolic tree depth
        // bounded while exercising the full inter-block partial reduction.
        a[i] = opgraph::Real64::input("a" + std::to_string(i), 0.01 * (i + 1));
        b[i] = opgraph::Real64::input("b" + std::to_string(i), 0.02 * (i + 1));
    }
    atome::int32_t ticket = 0;
    atome::f64     out0 = 0.0, out1 = 0.0, out2 = 0.0;
    // Shared buffers matching `cmfd_resident.cu`'s 256-thread block reduction.
    static atome::f64     s_a[256], s_b[256], s_c[256];
    static atome::int32_t s_last = 0;

    launch_pool_permuted(perm, 256U, [&] {
        const atome::int32_t tid = static_cast<atome::int32_t>(threadIdx.x);
        const atome::int64_t idx = static_cast<atome::int64_t>(blockIdx.x)
                                       * 256
                                   + tid;

        atome::f64 l0 = 0.0, l1 = 0.0, l2 = 0.0;
        if (idx < n) {
            const atome::f64 av = a[idx];
            const atome::f64 bv = b[idx];
            l0 += av * av;
            l1 += av * bv;
            l2 += bv * bv;
        }
        atome::f64 r0 = 0.0, r1 = 0.0, r2 = 0.0;
        if (atome::cmfd::coarse_dot3_last_block(l0,
                                                l1,
                                                l2,
                                                s_a,
                                                s_b,
                                                s_c,
                                                part.data(),
                                                &ticket,
                                                s_last,
                                                r0,
                                                r1,
                                                r2)) {
            if (tid == 0) {
                out0 = r0;
                out1 = r1;
                out2 = r2;
            }
        }
    });
    return {out0.sexpr(), out1.sexpr(), out2.sexpr()};
}

// Verifies CTA arrival-order invariance for all 4! = 24 S_4 permutations
// (grid=4) and 16 deterministic grid=6 schedules, printing the grid=4 DAGs.
static void run_cmfd_dot3_permuted()
{
    // 1. Exhaustive S_4: all 4! = 24 arrival permutations for grid=4, n=1024.
    std::vector<unsigned>    p4       = {0U, 1U, 2U, 3U};
    std::vector<std::string> ref4     = eval_dot3_once(p4, 1024);
    int                      checked4 = 0;
    do {
        const auto got = eval_dot3_once(p4, 1024);
        if (got != ref4) {
            std::cerr << "FAIL: S_4 permutation mismatch!\n";
            std::exit(2);
        }
        ++checked4;
    } while (std::next_permutation(p4.begin(), p4.end()));

    // 2. 16 deterministic permutations for grid=6, n=1536.
    std::vector<unsigned>    p6_id = {0U, 1U, 2U, 3U, 4U, 5U};
    std::vector<std::string> ref6  = eval_dot3_once(p6_id, 1536);
    const std::vector<std::vector<unsigned>> perms6 = {
        {5U, 4U, 3U, 2U, 1U, 0U},
        {3U, 1U, 5U, 0U, 4U, 2U},
        {2U, 4U, 0U, 5U, 1U, 3U},
        {4U, 0U, 2U, 3U, 5U, 1U},
        {1U, 5U, 3U, 4U, 0U, 2U},
        {0U, 5U, 1U, 4U, 2U, 3U},
        {5U, 0U, 4U, 1U, 3U, 2U},
        {2U, 1U, 0U, 5U, 4U, 3U},
        {3U, 4U, 5U, 0U, 1U, 2U},
        {1U, 2U, 3U, 4U, 5U, 0U},
        {4U, 3U, 2U, 1U, 0U, 5U},
        {0U, 2U, 4U, 1U, 3U, 5U},
        {5U, 3U, 1U, 4U, 2U, 0U},
        {2U, 5U, 3U, 0U, 4U, 1U},
        {3U, 0U, 4U, 2U, 1U, 5U},
        {4U, 5U, 0U, 1U, 2U, 3U},
    };
    for (const auto& p : perms6) {
        if (eval_dot3_once(p, 1536) != ref6) {
            std::cerr << "FAIL: grid=6 permutation mismatch!\n";
            std::exit(2);
        }
    }

    std::cout << "META s4_perms=" << checked4
              << " grid6_perms=" << perms6.size() << "\n";
    std::cout << "OUT dot4_aa " << ref4[0] << "\n";
    std::cout << "OUT dot4_ab " << ref4[1] << "\n";
    std::cout << "OUT dot4_bb " << ref4[2] << "\n";
}

// Self-test verifying that strict non-reassociation catches swapped operands,
// reassociated sums, and reversed reduction orders.
static void run_neg_mutations()
{
    opgraph::arena().reset();
    auto a = opgraph::Real64::input("a", 2.0);
    auto b = opgraph::Real64::input("b", 3.0);
    auto c = opgraph::Real64::input("c", 5.0);
    auto d = opgraph::Real64::input("d", 7.0);

    // Mutation 1: swapped multiplication operands (a * b vs b * a).
    const bool m1_diff = ((a * b).sexpr() != (b * a).sexpr());
    // Mutation 2: reassociated addition ((a + b) + c vs a + (b + c)).
    const bool m2_diff = (((a + b) + c).sexpr() != (a + (b + c)).sexpr());
    // Mutation 3: reversed summation order vs canonical ascending order.
    const std::string asc     = ((((a + b) + c) + d).sexpr());
    const std::string rev     = ((((d + c) + b) + a).sexpr());
    const bool        m3_diff = (asc != rev);

    std::cout << "MUT swapped_mul=" << (m1_diff ? "CAUGHT" : "MISSED") << "\n";
    std::cout << "MUT reassociated_add=" << (m2_diff ? "CAUGHT" : "MISSED")
              << "\n";
    std::cout << "MUT arrival_order_dot=" << (m3_diff ? "CAUGHT" : "MISSED")
              << "\n";
    if (!m1_diff || !m2_diff || !m3_diff) {
        std::exit(3);
    }
}

// Exercises `fma`, `fmax`, `fmin`, `*=`, and `/=` parity against Rust.
static void run_ops_extra()
{
    opgraph::arena().reset();
    auto a = opgraph::Real64::input("a", 2.0);
    auto b = opgraph::Real64::input("b", 3.0);
    auto c = opgraph::Real64::input("c", 5.0);
    auto r = fma(a, b, c);
    r *= fmax(a, b);
    r /= fmin(b, c);
    std::cout << "OUT ops_extra " << r.sexpr() << "\n";
}

// Records symbolic outputs and branch trace for unmodified `subchannel_th.cu`
// closures: fresh MOX k(T), irradiated MOX k(T), clamped T > 3100 K MOX
// k(T), 316Ti clad k(T), and Ross-Stoute gap conductance.
static void run_subchannel_th()
{
    opgraph::arena().reset();
    const auto x_stoich  = opgraph::Real64::input("x_stoich", 0.02);
    const auto porosity  = opgraph::Real64::input("porosity", 0.05);
    const auto bu0       = opgraph::Real64::input("bu0", 0.0);
    const auto ks1       = opgraph::Real64::input("ks1", 1.0);
    const auto t_fresh   = opgraph::Real64::input("t_fresh", 1500.0);
    const auto bu_ir     = opgraph::Real64::input("bu_ir", 45.0);
    const auto ks_scaled = opgraph::Real64::input("ks_scaled", 1.05);
    const auto t_irrad   = opgraph::Real64::input("t_irrad", 1800.0);
    const auto t_hot     = opgraph::Real64::input("t_hot", 3300.0);
    const auto t_clad    = opgraph::Real64::input("t_clad", 820.0);
    const auto r_fo      = opgraph::Real64::input("r_fo", 3.6e-3);
    const auto r_ci      = opgraph::Real64::input("r_ci", 3.68e-3);
    const auto r_co      = opgraph::Real64::input("r_co", 4.25e-3);
    const auto area_f    = opgraph::Real64::input("area_f", 4.0715e-5);
    const auto d_gap     = opgraph::Real64::input("d_gap", 8.0e-5);
    const auto t_fo      = opgraph::Real64::input("t_fo", 1120.0);
    const auto t_ci      = opgraph::Real64::input("t_ci", 860.0);

    const auto mc_fresh = atome::subchannel::dev_make_mox_k_consts(x_stoich,
                                                                   porosity,
                                                                   bu0,
                                                                   ks1);
    const auto sc_mox_fresh = atome::subchannel::dev_mox_k_fast(t_fresh,
                                                                mc_fresh,
                                                                0);

    const auto mc_irrad = atome::subchannel::dev_make_mox_k_consts(x_stoich,
                                                                   porosity,
                                                                   bu_ir,
                                                                   ks_scaled);
    const auto sc_mox_irrad    = atome::subchannel::dev_mox_k_fast(t_irrad,
                                                                   mc_irrad,
                                                                   1);
    const auto sc_mox_hold3100 = atome::subchannel::dev_mox_k_fast(t_hot,
                                                                   mc_irrad,
                                                                   1);

    const auto sc_clad_k = atome::subchannel::dev_clad_k(t_clad);

    const auto rc = atome::subchannel::dev_make_ross_stoute_consts(
        r_fo, r_ci, r_co, area_f, d_gap);
    const auto sc_h_gap = atome::subchannel::dev_ross_stoute_h_gap_fast(t_fo,
                                                                        t_ci,
                                                                        rc);

    std::cout << "OUT sc_mox_fresh " << sc_mox_fresh.sexpr() << "\n";
    std::cout << "OUT sc_mox_irrad " << sc_mox_irrad.sexpr() << "\n";
    std::cout << "OUT sc_mox_hold3100 " << sc_mox_hold3100.sexpr() << "\n";
    std::cout << "OUT sc_clad_k " << sc_clad_k.sexpr() << "\n";
    std::cout << "OUT sc_h_gap " << sc_h_gap.sexpr() << "\n";
    std::cout << "TRACE subchannel_th " << opgraph::arena().branch_trace()
              << "\n";
}


// - main section                                                          - //

// Dispatches a single symbolic ExprDag harness subcommand given in `argv[1]`.
int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: opgraph_harness "
                     "<cram16|cram16_branches|cmfd_fission|cmfd_scale|cmfd_"
                     "dot3_permuted|subchannel_th|ops_extra|neg_mutations>\n";
        return 1;
    }
    const std::string cmd = argv[1];
    if (cmd == "cram16") {
        run_cram16();
    } else if (cmd == "cram16_branches") {
        run_cram16_branches();
    } else if (cmd == "cmfd_fission") {
        run_cmfd_fission();
    } else if (cmd == "cmfd_scale") {
        run_cmfd_scale();
    } else if (cmd == "cmfd_dot3_permuted") {
        run_cmfd_dot3_permuted();
    } else if (cmd == "subchannel_th") {
        run_subchannel_th();
    } else if (cmd == "ops_extra") {
        run_ops_extra();
    } else if (cmd == "neg_mutations") {
        run_neg_mutations();
    } else {
        std::cerr << "unknown command: " << cmd << "\n";
        return 1;
    }
    return 0;
}
