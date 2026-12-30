// SPDX-License-Identifier: MIT
// Symbolic ExprDag harness compiling local CUDA `.cu` kernels
// (`cram16_batched.cu`, `cmfd_resident.cu`, `subchannel_th.cu`,
// `atg_int8_kernels.cu`, `sp3_bsr_kernels.cu`, `moc_2d_kernels.cu`) with
// `atome::f64 = opgraph::Real64`.
//
// Each subcommand resets the global arena, injects symbolic input leaves,
// runs the unmodified CUDA kernel under host-side CTA emulation, and emits
// canonical `OUT`, `META`, or `MUT` lines consumed by `opgraph_equiv.rs`.

#if defined(__APPLE__)
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 600
#endif
#include <setjmp.h>
#include <ucontext.h>
#endif

#include "expr_dag.h"

#include <algorithm>
#include <atomic>
#if defined(__APPLE__)
#include <cstdio>
#include <cstdlib>
#else
#include <barrier>
#include <thread>
#endif
#include <cstdint>
#include <iostream>
#include <numeric>
#include <string>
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
#if defined(__APPLE__)
static Dim3       threadIdx{0, 0, 0};
static Dim3       blockIdx{0, 0, 0};
static Dim3       blockDim{1, 1, 1};
static Dim3       gridDim{1, 1, 1};
static atome::f64 g_shfl_buf[32];  // Staging slot for warp shfl.

enum class FiberState : std::uint8_t { Runnable, WaitCta, WaitWarp0, Done };
struct JmpBuf {
    jmp_buf env;
};

struct FiberPoolState {
    unsigned                       block{0};
    unsigned                       warp0_n{0};
    std::vector<ucontext_t>        uctxs{};
    std::vector<JmpBuf>            envs{};
    std::vector<std::vector<char>> stacks{};
    std::vector<FiberState>        states{};
    jmp_buf                        main_env{};
    jmp_buf                        init_env{};
    unsigned                       cur_tid{0};
    void*                          ctx{nullptr};
    void (*fn)(void*){nullptr};
};

static FiberPoolState* g_fiber_pool = nullptr;

__attribute__((noinline)) static void fiber_yield(const FiberState st)
{
    FiberPoolState* const p   = g_fiber_pool;
    const unsigned        tid = p->cur_tid;
    p->states[tid]            = st;
    if (_setjmp(p->envs[tid].env) == 0) {
        _longjmp(p->main_env, 1);
    }
}

static void fiber_trampoline()
{
    FiberPoolState* const p   = g_fiber_pool;
    const unsigned        tid = p->cur_tid;
    if (_setjmp(p->envs[tid].env) == 0) {
        _longjmp(p->init_env, 1);
    }
    for (;;) {
        p->fn(p->ctx);
        p->states[tid] = FiberState::Done;
        if (_setjmp(p->envs[tid].env) == 0) {
            _longjmp(p->main_env, 1);
        }
    }
}

__attribute__((noinline)) static void fiber_init_one(FiberPoolState* const p,
                                                     const unsigned        t)
{
    p->cur_tid = t;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    getcontext(&p->uctxs[t]);
    p->uctxs[t].uc_stack.ss_sp   = p->stacks[t].data();
    p->uctxs[t].uc_stack.ss_size = p->stacks[t].size();
    p->uctxs[t].uc_link          = nullptr;
    makecontext(&p->uctxs[t], fiber_trampoline, 0);
    if (_setjmp(p->init_env) == 0) {
        setcontext(&p->uctxs[t]);
    }
#pragma clang diagnostic pop
}

__attribute__((noinline)) static void fiber_resume_one(FiberPoolState* const p,
                                                       const unsigned        t)
{
    p->cur_tid = t;
    threadIdx  = {t, 0U, 0U};
    if (_setjmp(p->main_env) == 0) {
        _longjmp(p->envs[t].env, 1);
    }
}
#else
thread_local Dim3      threadIdx{0, 0, 0};
thread_local Dim3      blockIdx{0, 0, 0};
static Dim3            blockDim{1, 1, 1};
static Dim3            gridDim{1, 1, 1};
static std::barrier<>* g_bar       = nullptr;  // Full-CTA `__syncthreads`.
static std::barrier<>* g_warp0_bar = nullptr;  // Warp-0 shuffle barrier.
static atome::f64      g_shfl_buf[32];         // Staging slot for warp shfl.
#endif


// - device helpers section                                                - //

// Host-compilation shims neutralizing CUDA qualifiers and launch attributes.
#define __global__
#define __restrict__
#define __shared__ static
#define __constant__ static const
#define __launch_bounds__(...)
#if defined(__APPLE__)
#define __syncthreads() (fiber_yield(FiberState::WaitCta))
#else
#define __syncthreads() (g_bar->arrive_and_wait())
#endif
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
#if defined(__APPLE__)
    fiber_yield(FiberState::WaitWarp0);
    const atome::f64 out = (lane + delta < 32U) ? g_shfl_buf[lane + delta]
                                                : val;
    fiber_yield(FiberState::WaitWarp0);
#else
    g_warp0_bar->arrive_and_wait();
    const atome::f64 out = (lane + delta < 32U) ? g_shfl_buf[lane + delta]
                                                : val;
    g_warp0_bar->arrive_and_wait();
#endif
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
#include "atg_int8_kernels.cu"
#include "sp3_bsr_kernels.cu"
#include "moc_2d_kernels.cu"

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

// Launches `f` sequentially over a 2D grid `(gx, gy)` and 1D block.
// Valid for kernels without inter-thread barriers or warp shuffles.
template <class F>
static void launch_serial_2d(const unsigned gx,
                             const unsigned gy,
                             const unsigned block,
                             F              f)
{
    gridDim  = {gx, gy, 1U};
    blockDim = {block, 1U, 1U};
    for (unsigned by = 0; by < gy; ++by) {
        for (unsigned bx = 0; bx < gx; ++bx) {
            blockIdx = {bx, by, 0U};
            for (unsigned t = 0; t < block; ++t) {
                threadIdx = {t, 0U, 0U};
                f();
            }
        }
    }
}

#if defined(__APPLE__)
// Single-threaded persistent fiber pool reusing 128 KiB stacks across all
// permuted schedules on macOS, avoiding libc++ std::barrier<> spin-livelock.
class CtaPool {
  public:
    static constexpr unsigned    kMaxBlock   = 256U;
    static constexpr std::size_t kStackBytes = 131072U;

    explicit CtaPool(const unsigned block)
    {
        state_.block   = block;
        state_.warp0_n = block < 32U ? block : 32U;
        state_.uctxs.resize(block);
        state_.envs.resize(block);
        state_.stacks.resize(block);
        state_.states.assign(block, FiberState::Done);
        g_fiber_pool = &state_;
        for (unsigned t = 0U; t < block; ++t) {
            state_.stacks[t].resize(kStackBytes);
            fiber_init_one(&state_, t);
        }
        g_fiber_pool = nullptr;
    }

    CtaPool(const CtaPool&)            = delete;
    CtaPool& operator=(const CtaPool&) = delete;

    template <class F>
    void run_2d(const std::vector<std::pair<unsigned, unsigned>>& sched,
                const unsigned                                    gx,
                const unsigned                                    gy,
                F&                                                f)
    {
        gridDim      = {gx, gy, 1U};
        blockDim     = {state_.block, 1U, 1U};
        state_.ctx   = static_cast<void*>(&f);
        state_.fn    = [](void* p) { (*static_cast<F*>(p))(); };
        g_fiber_pool = &state_;
        for (const auto& [bx, by] : sched) {
            blockIdx = {bx, by, 0U};
            std::fill(state_.states.begin(),
                      state_.states.end(),
                      FiberState::Runnable);
            for (;;) {
                unsigned progressed = 0U;
                for (unsigned t = 0U; t < state_.block; ++t) {
                    if (state_.states[t] == FiberState::Runnable) {
                        fiber_resume_one(&state_, t);
                        ++progressed;
                    }
                }
                unsigned wait_cta   = 0U;
                unsigned wait_warp0 = 0U;
                unsigned done_count = 0U;
                for (unsigned t = 0U; t < state_.block; ++t) {
                    switch (state_.states[t]) {
                    case FiberState::Runnable: break;
                    case FiberState::WaitCta: ++wait_cta; break;
                    case FiberState::WaitWarp0: ++wait_warp0; break;
                    case FiberState::Done: ++done_count; break;
                    }
                }
                if (done_count == state_.block) {
                    break;
                }
                if (wait_warp0 == state_.warp0_n) {
                    for (unsigned t = 0U; t < state_.block; ++t) {
                        if (state_.states[t] == FiberState::WaitWarp0) {
                            state_.states[t] = FiberState::Runnable;
                        }
                    }
                    continue;
                }
                if (wait_cta > 0U && wait_cta + done_count == state_.block) {
                    for (unsigned t = 0U; t < state_.block; ++t) {
                        if (state_.states[t] == FiberState::WaitCta) {
                            state_.states[t] = FiberState::Runnable;
                        }
                    }
                    continue;
                }
                if (progressed == 0U) {
                    std::fprintf(stderr,
                                 "fiber deadlock: block=%u done=%u "
                                 "wait_cta=%u wait_warp0=%u\n",
                                 state_.block,
                                 done_count,
                                 wait_cta,
                                 wait_warp0);
                    std::abort();
                }
            }
        }
        state_.fn    = nullptr;
        state_.ctx   = nullptr;
        g_fiber_pool = nullptr;
    }

  private:
    FiberPoolState state_{};
};
#else
// Persistent 256-thread CTA worker pool reusing host OS threads across all
// permuted schedules within a subcommand (eliminates repeated thread
// create/join overhead across 24–40 schedule permutations while keeping strict
// per-CTA isolation via `start_`/`done_` barriers and fresh `blockIdx` per
// launch). Mirrors `CtaPool::kMaxBlock` reuse in `launch_pool_permuted_2d`.
class CtaPool {
  public:
    static constexpr unsigned kMaxBlock = 256U;

    explicit CtaPool(const unsigned block)
        : block_(block), bar_(static_cast<std::ptrdiff_t>(block)),
          warp0_bar_(static_cast<std::ptrdiff_t>(block < 32U ? block : 32U)),
          start_(static_cast<std::ptrdiff_t>(block) + 1),
          done_(static_cast<std::ptrdiff_t>(block) + 1)
    {
        ts_.reserve(block_);
        for (unsigned t = 0; t < block_; ++t) {
            ts_.emplace_back([this, t] {
                threadIdx = {t, 0U, 0U};
                for (;;) {
                    start_.arrive_and_wait();
                    if (quit_) {
                        return;
                    }
                    blockIdx = {curx_, cury_, 0U};
                    fn_(ctx_);
                    done_.arrive_and_wait();
                }
            });
        }
    }

    ~CtaPool()
    {
        quit_ = true;
        start_.arrive_and_wait();
        for (auto& th : ts_) {
            th.join();
        }
    }

    CtaPool(const CtaPool&)            = delete;
    CtaPool& operator=(const CtaPool&) = delete;

    template <class F>
    void run_2d(const std::vector<std::pair<unsigned, unsigned>>& sched,
                const unsigned                                    gx,
                const unsigned                                    gy,
                F&                                                f)
    {
        gridDim     = {gx, gy, 1U};
        blockDim    = {block_, 1U, 1U};
        g_bar       = &bar_;
        g_warp0_bar = &warp0_bar_;
        ctx_        = static_cast<void*>(&f);
        fn_         = [](void* p) { (*static_cast<F*>(p))(); };
        for (const auto& [bx, by] : sched) {
            curx_ = bx;
            cury_ = by;
            start_.arrive_and_wait();
            done_.arrive_and_wait();
        }
    }

  private:
    unsigned       block_{0};
    std::barrier<> bar_;
    std::barrier<> warp0_bar_;
    std::barrier<> start_;
    std::barrier<> done_;
    unsigned       curx_{0};
    unsigned       cury_{0};
    bool           quit_{false};
    void*          ctx_{nullptr};
    void (*fn_)(void*){nullptr};
    std::vector<std::thread> ts_{};
};
#endif

// Runs a persistent pool of `block` worker threads across 2D CTAs `(bx, by)`
// ordered by `schedule`. Start/done barriers isolate each CTA while honoring
// `__syncthreads` and warp-0 shuffles, exposing any CTA arrival dependence.
template <class F>
static void launch_pool_permuted_2d(
    const std::vector<std::pair<unsigned, unsigned>>& sched,
    const unsigned                                    gx,
    const unsigned                                    gy,
    const unsigned                                    block,
    F                                                 f)
{
    if (block == CtaPool::kMaxBlock) {
        static CtaPool pool(CtaPool::kMaxBlock);
        pool.run_2d(sched, gx, gy, f);
        return;
    }
    CtaPool pool(block);
    pool.run_2d(sched, gx, gy, f);
}

// Runs a persistent pool of `block` worker threads across 1D CTAs ordered by
// `perm`. Start/done barriers isolate each CTA while honoring `__syncthreads`
// and warp-0 shuffles, exposing any CTA arrival-order dependence.
template <class F>
static void launch_pool_permuted(const std::vector<unsigned>& perm,
                                 const unsigned               block,
                                 F                            f)
{
    std::vector<std::pair<unsigned, unsigned>> sched;
    sched.reserve(perm.size());
    for (const unsigned bx : perm) {
        sched.emplace_back(bx, 0U);
    }
    launch_pool_permuted_2d(
        sched, static_cast<unsigned>(perm.size()), 1U, block, f);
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
// schedule `perm`, writing canonical DAG strings `(aa, ab, bb)` into `out`.
static void eval_dot3_once(const std::vector<unsigned>& perm,
                           const int                    n,
                           std::array<std::string, 3>&  out)
{
    opgraph::arena().reset();
    opgraph::arena().reserve(static_cast<std::size_t>(n) * 16U,
                             static_cast<std::size_t>(n) * 16U,
                             static_cast<std::size_t>(n) * 2U);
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
    out0.sexpr_into(out[0]);
    out1.sexpr_into(out[1]);
    out2.sexpr_into(out[2]);
}

// Verifies CTA arrival-order invariance for all 4! = 24 S_4 permutations
// (grid=4) and 16 deterministic grid=6 schedules, printing the grid=4 DAGs.
static void run_cmfd_dot3_permuted()
{
    // 1. Exhaustive S_4: all 4! = 24 arrival permutations for grid=4, n=1024.
    std::vector<unsigned>      p4 = {0U, 1U, 2U, 3U};
    std::array<std::string, 3> ref4;
    std::array<std::string, 3> got;
    eval_dot3_once(p4, 1024, ref4);
    int checked4 = 0;
    do {
        eval_dot3_once(p4, 1024, got);
        if (got != ref4) {
            std::cerr << "FAIL: S_4 permutation mismatch!\n";
            std::exit(2);
        }
        ++checked4;
    } while (std::next_permutation(p4.begin(), p4.end()));

    // 2. 16 deterministic permutations for grid=6, n=1536.
    std::vector<unsigned>      p6_id = {0U, 1U, 2U, 3U, 4U, 5U};
    std::array<std::string, 3> ref6;
    eval_dot3_once(p6_id, 1536, ref6);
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
        eval_dot3_once(p, 1536, got);
        if (got != ref6) {
            std::cerr << "FAIL: grid=6 permutation mismatch!\n";
            std::exit(2);
        }
    }
    for (auto& s : ref6) {
        std::string().swap(s);
    }
    for (auto& s : got) {
        std::string().swap(s);
    }
    opgraph::arena().release();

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

// Exercises `fma`, `fmax`, `fmin`, `ldexp`, `*=`, and `/=` parity against
// Rust.
static void run_ops_extra()
{
    opgraph::arena().reset();
    auto a = opgraph::Real64::input("a", 2.0);
    auto b = opgraph::Real64::input("b", 3.0);
    auto c = opgraph::Real64::input("c", 5.0);
    auto r = fma(a, b, c);
    r *= fmax(a, b);
    r /= fmin(b, c);
    r = ldexp(r, -3);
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

// Symbolic runner for `atg_fp64_gemm_batched_ref` from `atg_int8_kernels.cu`.
// Exercises a small batched FP64 GEMM: C[b][r][c] = sum_p A[b][r][p] *
// B[b][c][p].
static void run_atg_fp64_gemm()
{
    opgraph::arena().reset();
    constexpr int kBatch = 1;
    constexpr int kM     = 2;
    constexpr int kN     = 2;
    constexpr int kK     = 3;

    // Symbolic input matrices A[b][m][k] and B[b][n][k] (B is stored
    // transposed).
    std::vector<atome::f64> a_f64(kBatch * kM * kK);
    std::vector<atome::f64> b_t_f64(kBatch * kN * kK);
    std::vector<atome::f64> c_out(kBatch * kM * kN);

    for (int b = 0; b < kBatch; ++b) {
        for (int r = 0; r < kM; ++r) {
            for (int p = 0; p < kK; ++p) {
                const std::string name       = "a_" + std::to_string(b) + "_"
                                               + std::to_string(r) + "_"
                                               + std::to_string(p);
                a_f64[(b * kM + r) * kK + p] = opgraph::Real64::input(
                    name,
                    0.1 * static_cast<double>((b * kM + r) * kK + p + 1));
            }
        }
        for (int c = 0; c < kN; ++c) {
            for (int p = 0; p < kK; ++p) {
                const std::string name         = "b_" + std::to_string(b) + "_"
                                                 + std::to_string(c) + "_"
                                                 + std::to_string(p);
                b_t_f64[(b * kN + c) * kK + p] = opgraph::Real64::input(
                    name,
                    0.2 * static_cast<double>((b * kN + c) * kK + p + 1));
            }
        }
    }

    launch_serial(1U, 128U, [&] {
        atg_fp64_gemm_batched_ref(
            kBatch, kM, kN, kK, a_f64.data(), b_t_f64.data(), c_out.data());
    });

    for (int idx = 0; idx < kBatch * kM * kN; ++idx) {
        std::cout << "OUT c_" << idx << " " << c_out[idx].sexpr() << "\n";
    }
    std::cout << "TRACE atg_fp64_gemm " << opgraph::arena().branch_trace()
              << "\n";
}

// Symbolic runner for `sp3_vec_axpy_f64` from `sp3_bsr_kernels.cu`.
// Computes y[i] += alpha * x[i] for i in [0, n).
static void run_sp3_vec_axpy()
{
    opgraph::arena().reset();
    constexpr int kN = 4;

    const auto              alpha = opgraph::Real64::input("alpha", 1.5);
    std::vector<atome::f64> x(kN);
    std::vector<atome::f64> y(kN);

    for (int i = 0; i < kN; ++i) {
        x[i] = opgraph::Real64::input("x_" + std::to_string(i),
                                      0.1 * static_cast<double>(i + 1));
        y[i] = opgraph::Real64::input("y_" + std::to_string(i),
                                      0.2 * static_cast<double>(i + 1));
    }

    launch_serial(1U, 256U, [&] {
        sp3_vec_axpy_f64(kN, alpha, x.data(), y.data());
    });

    for (int i = 0; i < kN; ++i) {
        std::cout << "OUT y_" << i << " " << y[i].sexpr() << "\n";
    }
    std::cout << "TRACE sp3_vec_axpy " << opgraph::arena().branch_trace()
              << "\n";
}

// Symbolic runner for `sp3_bsr2x2_spmv_f64` from `sp3_bsr_kernels.cu`.
// Computes y[2i]   = sum_k (b[0]*x[2c] + b[1]*x[2c+1])
//          y[2i+1] = sum_k (b[2]*x[2c] + b[3]*x[2c+1])
// over BSR 2x2 blocks in row i.
static void run_sp3_bsr2x2_spmv()
{
    opgraph::arena().reset();
    // 2 cells, each with 2 non-zero 2x2 blocks.
    // Cell 0: blocks at columns 0, 1
    // Cell 1: blocks at columns 0, 1
    constexpr int kNCells = 2;
    constexpr int kNNZ    = 4;  // 2 blocks per row * 2 rows

    const atome::int32_t row_ptr[kNCells + 1] = {0, 2, 4};
    const atome::int32_t col_idx[kNNZ]        = {0, 1, 0, 1};

    std::vector<atome::f64> vals(kNNZ * 4);
    std::vector<atome::f64> x(kNCells * 2);
    std::vector<atome::f64> y(kNCells * 2);

    for (int k = 0; k < kNNZ * 4; ++k) {
        vals[k] = opgraph::Real64::input("v_" + std::to_string(k),
                                         0.05 * static_cast<double>(k + 1));
    }
    for (int i = 0; i < kNCells * 2; ++i) {
        x[i] = opgraph::Real64::input("x_" + std::to_string(i),
                                      0.1 * static_cast<double>(i + 1));
    }

    launch_serial(1U, 256U, [&] {
        sp3_bsr2x2_spmv_f64(
            kNCells, row_ptr, col_idx, vals.data(), x.data(), y.data());
    });

    for (int i = 0; i < kNCells * 2; ++i) {
        std::cout << "OUT y_" << i << " " << y[i].sexpr() << "\n";
    }
    std::cout << "TRACE sp3_bsr2x2_spmv " << opgraph::arena().branch_trace()
              << "\n";
}

// Packs 4 signed 8-bit lanes into a single little-endian `int32_t` matching
// hardware `__dp4a` / `mma.sync.m16n8k32.s8` lane packing.
static atome::int32_t pack_i8x4(const atome::int8_t v0,
                                const atome::int8_t v1,
                                const atome::int8_t v2,
                                const atome::int8_t v3)
{
    const atome::uint32_t u0 = static_cast<atome::uint8_t>(v0);
    const atome::uint32_t u1 = static_cast<atome::uint8_t>(v1);
    const atome::uint32_t u2 = static_cast<atome::uint8_t>(v2);
    const atome::uint32_t u3 = static_cast<atome::uint8_t>(v3);
    return static_cast<atome::int32_t>(u0 | (u1 << 8U) | (u2 << 16U)
                                       | (u3 << 24U));
}

// Symbolic runner for both `atg_ozaki_gemm_batched_s8_f64` and shared-memory
// tiled `atg_ozaki_gemm_tiled_s8_f64` from `atg_int8_kernels.cu`.
static void run_atg_ozaki()
{
    opgraph::arena().reset();
    constexpr atome::int32_t kBatch   = 1;
    constexpr atome::int32_t kM       = 2;
    constexpr atome::int32_t kN       = 2;
    constexpr atome::int32_t kKWords  = 2;
    constexpr atome::int32_t kNSlices = 3;

    const std::vector<atome::int32_t> a_packed = {
        // slice 0: r=0, r=1
        pack_i8x4(3, -2, 5, 1),
        pack_i8x4(-4, 6, 2, -3),
        pack_i8x4(-7, 2, -1, 4),
        pack_i8x4(3, 5, -2, 1),
        // slice 1
        pack_i8x4(1, -3, 2, 4),
        pack_i8x4(-2, 1, 3, -1),
        pack_i8x4(4, 2, -3, 2),
        pack_i8x4(-1, 3, 1, -2),
        // slice 2
        pack_i8x4(-2, 1, 1, -1),
        pack_i8x4(2, -2, 0, 3),
        pack_i8x4(1, 0, -2, 1),
        pack_i8x4(-1, 2, 1, 0),
    };
    const std::vector<atome::int32_t> b_packed = {
        // slice 0: c=0, c=1
        pack_i8x4(-5, 3, 2, -4),
        pack_i8x4(1, -2, 4, 3),
        pack_i8x4(2, -6, 3, 1),
        pack_i8x4(-3, 4, -1, 2),
        // slice 1
        pack_i8x4(2, -1, 3, 0),
        pack_i8x4(-1, 2, -2, 1),
        pack_i8x4(-2, 3, 1, -2),
        pack_i8x4(2, -1, 0, 3),
        // slice 2
        pack_i8x4(1, 1, -1, 2),
        pack_i8x4(0, -1, 2, -1),
        pack_i8x4(-1, 2, 0, 1),
        pack_i8x4(1, 0, -2, 1),
    };
    const std::vector<atome::int32_t> exp_a = {3, -2};
    const std::vector<atome::int32_t> exp_b = {4, 1};

    std::vector<atome::f64>     c_batched(kBatch * kM * kN);
    std::vector<atome::int64_t> max_batched(kBatch * kM * kN);
    std::vector<atome::f64>     c_tiled(kBatch * kM * kN);
    std::vector<atome::int64_t> max_tiled(kBatch * kM * kN);

    launch_serial(1U, 128U, [&] {
        atg_ozaki_gemm_batched_s8_f64(kBatch,
                                      kM,
                                      kN,
                                      kKWords,
                                      kNSlices,
                                      a_packed.data(),
                                      b_packed.data(),
                                      exp_a.data(),
                                      exp_b.data(),
                                      c_batched.data(),
                                      max_batched.data());
    });
    launch_pool_permuted({0U}, 256U, [&] {
        atg_ozaki_gemm_tiled_s8_f64(kBatch,
                                    kM,
                                    kN,
                                    kKWords,
                                    kNSlices,
                                    a_packed.data(),
                                    b_packed.data(),
                                    exp_a.data(),
                                    exp_b.data(),
                                    c_tiled.data(),
                                    max_tiled.data());
    });

    for (int i = 0; i < kBatch * kM * kN; ++i) {
        std::cout << "OUT ozaki_b_" << i << " " << c_batched[i].sexpr()
                  << "\n";
        std::cout << "OUT ozaki_t_" << i << " " << c_tiled[i].sexpr() << "\n";
    }
    std::cout << "META batched_max=";
    for (int i = 0; i < kBatch * kM * kN; ++i) {
        if (i > 0) {
            std::cout << ",";
        }
        std::cout << max_batched[i];
    }
    std::cout << " tiled_max=";
    for (int i = 0; i < kBatch * kM * kN; ++i) {
        if (i > 0) {
            std::cout << ",";
        }
        std::cout << max_tiled[i];
    }
    std::cout << "\n";
}

// Symbolic runner exercising four additional `sp3_bsr_kernels.cu` kernels:
// `sp3_compact_spmv_f64`, `sp3_extract_diag_inv_f64` (invertible + singular),
// `sp3_group_scatter_rhs_f64` (non-zero + zero scatter), and
// `sp3_reconstruct_pins_f64` (3-pin SA + 0-pin reflector skip).
static void run_sp3_extended()
{
    opgraph::arena().reset();
    constexpr atome::int32_t kNCells  = 2;
    constexpr atome::int32_t kNGroups = 2;

    // 1. sp3_compact_spmv_f64: cell 0 has upper col 1; cell 1 has lower col 0.
    const atome::int32_t    off_ptr[3]   = {0, 1, 2};
    const atome::int32_t    lower_end[2] = {0, 2};
    const atome::int32_t    off_cols[2]  = {1, 0};
    std::vector<atome::f64> compact_vals(kNCells * 4 + 2 * 2);
    std::vector<atome::f64> x(kNCells * 2);
    std::vector<atome::f64> y_cmp(kNCells * 2);
    for (std::size_t k = 0; k < compact_vals.size(); ++k) {
        compact_vals[k] = opgraph::Real64::input("cv_" + std::to_string(k),
                                                 0.05 * (k + 1));
    }
    for (std::size_t i = 0; i < x.size(); ++i) {
        x[i] = opgraph::Real64::input("cx_" + std::to_string(i),
                                      0.1 * (i + 1));
    }
    launch_serial(1U, 256U, [&] {
        sp3_compact_spmv_f64(kNCells,
                             off_ptr,
                             lower_end,
                             off_cols,
                             compact_vals.data(),
                             x.data(),
                             y_cmp.data());
    });

    // 2. sp3_extract_diag_inv_f64: cell 0 invertible, cell 1 singular (det=0).
    const atome::int32_t    d_row_ptr[3] = {0, 1, 2};
    const atome::int32_t    d_col_idx[2] = {0, 1};
    std::vector<atome::f64> d_vals       = {
        opgraph::Real64::input("d0", 4.0),
        opgraph::Real64::input("d1", 1.0),
        opgraph::Real64::input("d2", 2.0),
        opgraph::Real64::input("d3", 3.0),
        opgraph::Real64::input("d4", 2.0),
        opgraph::Real64::input("d5", 4.0),
        opgraph::Real64::input("d6", 1.0),
        opgraph::Real64::input("d7", 2.0),
    };
    std::vector<atome::f64> diag_inv(kNCells * 4);
    launch_serial(1U, 256U, [&] {
        sp3_extract_diag_inv_f64(
            kNCells, d_row_ptr, d_col_idx, d_vals.data(), diag_inv.data());
    });

    // 3. sp3_group_scatter_rhs_f64: g=1, cell 0 scatters, cell 1 zero scatter.
    std::vector<atome::f64> rhs_all(2 * kNCells * kNGroups);
    for (std::size_t i = 0; i < rhs_all.size(); ++i) {
        rhs_all[i] = opgraph::Real64::input("rh_" + std::to_string(i),
                                            0.2 * (i + 1));
    }
    const std::vector<atome::f64> vols = {
        opgraph::Real64::input("vol_0", 1.5),
        opgraph::Real64::input("vol_1", 2.0),
    };
    const atome::int32_t          cell_mat_id[2] = {0, 1};
    const atome::int32_t          mat_indptr[5]  = {0, 0, 1, 1, 1};
    const atome::int32_t          mat_other[1]   = {0};
    const std::vector<atome::f64> mat_vals       = {
        opgraph::Real64::input("mv_0", 0.3),
    };
    const std::vector<atome::f64> phi0_cell = {
        opgraph::Real64::input("phi_0", 1.2),
        opgraph::Real64::input("phi_1", 0.8),
        opgraph::Real64::input("phi_2", 0.4),
        opgraph::Real64::input("phi_3", 0.6),
    };
    std::vector<atome::f64> b_g(kNCells * 2);
    launch_serial(1U, 256U, [&] {
        sp3_group_scatter_rhs_f64(kNCells,
                                  kNGroups,
                                  1,
                                  rhs_all.data(),
                                  vols.data(),
                                  cell_mat_id,
                                  mat_indptr,
                                  mat_other,
                                  mat_vals.data(),
                                  phi0_cell.data(),
                                  b_g.data());
    });

    // 4. sp3_reconstruct_pins_f64: SA 0 has 3 pins, SA 1 has 0 pins (skip).
    constexpr atome::int32_t      kNSa             = 2;
    const atome::int32_t          sa_pin_offsets[] = {0, 3, 3};
    const std::vector<atome::f64> sa_powers        = {
        opgraph::Real64::input("sap_0", 300.0),
        opgraph::Real64::input("sap_1", 0.0),
    };
    const std::vector<atome::f64> pin_ff = {
        opgraph::Real64::input("pff_0", 0.9),
        opgraph::Real64::input("pff_1", 1.1),
        opgraph::Real64::input("pff_2", 1.0),
    };
    std::vector<atome::f64> pin_powers(3);
    launch_serial(static_cast<unsigned>(kNSa), 256U, [&] {
        sp3_reconstruct_pins_f64(kNSa,
                                 sa_pin_offsets,
                                 sa_powers.data(),
                                 pin_ff.data(),
                                 pin_powers.data());
    });

    for (std::size_t i = 0; i < y_cmp.size(); ++i) {
        std::cout << "OUT sp3_cmp_" << i << " " << y_cmp[i].sexpr() << "\n";
    }
    for (std::size_t i = 0; i < diag_inv.size(); ++i) {
        std::cout << "OUT sp3_dinv_" << i << " " << diag_inv[i].sexpr()
                  << "\n";
    }
    for (std::size_t i = 0; i < b_g.size(); ++i) {
        std::cout << "OUT sp3_scat_" << i << " " << b_g[i].sexpr() << "\n";
    }
    for (std::size_t i = 0; i < pin_powers.size(); ++i) {
        std::cout << "OUT sp3_pin_" << i << " " << pin_powers[i].sexpr()
                  << "\n";
    }
    std::cout << "TRACE sp3_extended " << opgraph::arena().branch_trace()
              << "\n";
}

// Helper: converts a host pointer to `atome::uint64_t` for lane pointer
// tables.
template <class T> static atome::uint64_t ptr_u64(T* p)
{
    static_assert(sizeof(void*) == sizeof(atome::uint64_t));
    return reinterpret_cast<atome::uint64_t>(p);
}

// Exercises the fused PCG init/finalize/update pipeline in
// `sp3_bsr_kernels.cu`:
// `sp3_pcg_init_res_precond_f64_f64` (cold_start=1 and cold_start=0),
// `sp3_pcg_init_scalars_tol_f64`, `sp3_bsr2x2_spmv_and_dot_dev_f64`,
// `sp3_pcg_finalize_alpha_f64`, `sp3_pcg_xr_precond_dots_beta_f64_f64`
// (running, converged, and breakdown branches), `sp3_pcg_finalize_beta_f64`,
// `sp3_pcg_finalize_beta_devtol_f64`, and `sp3_pcg_update_p_dev_f64`.
static void run_sp3_pcg_pipeline()
{
    opgraph::arena().reset();
    constexpr atome::int32_t kNCells = 2;
    constexpr unsigned       kGrid   = 2U;
    constexpr atome::int32_t kBlocks = static_cast<atome::int32_t>(kGrid);
    constexpr atome::int32_t kNNZ    = 4;

    const atome::int32_t    row_ptr[kNCells + 1] = {0, 2, 4};
    const atome::int32_t    col_idx[kNNZ]        = {0, 1, 0, 1};
    std::vector<atome::f64> vals(kNNZ * 4);
    std::vector<atome::f64> diag_inv(kNCells * 4);
    std::vector<atome::f64> b(kNCells * 2);
    std::vector<atome::f64> x0(kNCells * 2);
    for (int k = 0; k < kNNZ * 4; ++k) {
        vals[k] = opgraph::Real64::input("pv_" + std::to_string(k),
                                         0.05 * (k + 1));
    }
    for (int k = 0; k < kNCells * 4; ++k) {
        diag_inv[k] = opgraph::Real64::input("pd_" + std::to_string(k),
                                             0.25 + 0.1 * k);
    }
    for (int i = 0; i < kNCells * 2; ++i) {
        b[i]  = opgraph::Real64::input("pb_" + std::to_string(i),
                                       1.0 + 0.5 * i);
        x0[i] = opgraph::Real64::input("px_" + std::to_string(i),
                                       0.2 + 0.1 * i);
    }

    // 1a. sp3_pcg_init_res_precond_f64_f64 with cold_start = 1.
    std::vector<atome::f64> xc(kNCells * 2), rc(kNCells * 2), zc(kNCells * 2),
        pc(kNCells * 2), part_cold(3 * kGrid);
    launch_pool_permuted({1U, 0U}, 256U, [&] {
        sp3_pcg_init_res_precond_f64_f64(kNCells,
                                         1,
                                         row_ptr,
                                         col_idx,
                                         vals.data(),
                                         diag_inv.data(),
                                         b.data(),
                                         xc.data(),
                                         rc.data(),
                                         zc.data(),
                                         pc.data(),
                                         part_cold.data());
    });

    // 1b. sp3_pcg_init_res_precond_f64_f64 with cold_start = 0 (warm start).
    std::vector<atome::f64> xw = x0;
    std::vector<atome::f64> rw(kNCells * 2), zw(kNCells * 2), pw(kNCells * 2),
        part_warm(3 * kGrid);
    launch_pool_permuted({0U, 1U}, 256U, [&] {
        sp3_pcg_init_res_precond_f64_f64(kNCells,
                                         0,
                                         row_ptr,
                                         col_idx,
                                         vals.data(),
                                         diag_inv.data(),
                                         b.data(),
                                         xw.data(),
                                         rw.data(),
                                         zw.data(),
                                         pw.data(),
                                         part_warm.data());
    });

    // 2. sp3_pcg_init_scalars_tol_f64 (running branch).
    std::vector<atome::f64> scalars(8, 0.0);
    const atome::f64        tol = opgraph::Real64::input("ptol", 1.0e-6);
    launch_pool_permuted({0U}, 256U, [&] {
        sp3_pcg_init_scalars_tol_f64(kBlocks,
                                     tol,
                                     part_warm.data(),
                                     scalars.data());
    });

    // 3. sp3_bsr2x2_spmv_and_dot_dev_f64.
    std::vector<atome::f64> ap(kNCells * 2), part_pap(kGrid);
    launch_pool_permuted({1U, 0U}, 256U, [&] {
        sp3_bsr2x2_spmv_and_dot_dev_f64(kNCells,
                                        row_ptr,
                                        col_idx,
                                        vals.data(),
                                        pw.data(),
                                        scalars.data(),
                                        ap.data(),
                                        part_pap.data());
    });

    // 4. sp3_pcg_finalize_alpha_f64.
    launch_pool_permuted({0U}, 256U, [&] {
        sp3_pcg_finalize_alpha_f64(kBlocks, part_pap.data(), scalars.data());
    });

    // 5a. sp3_pcg_xr_precond_dots_beta_f64_f64 (running branch, devtol=0).
    std::vector<atome::f64> xr_x = xw, xr_r = rw, xr_z(kNCells * 2),
                            xr_part(2 * kGrid);
    std::vector<atome::f64> xr_sc = scalars;
    atome::int32_t          t_run = 0;
    const atome::f64 thresh_low   = opgraph::Real64::input("thr_low", 1.0e-20);
    launch_pool_permuted({1U, 0U}, 256U, [&] {
        sp3_pcg_xr_precond_dots_beta_f64_f64(kNCells,
                                             0,
                                             thresh_low,
                                             diag_inv.data(),
                                             pw.data(),
                                             ap.data(),
                                             xr_sc.data(),
                                             xr_x.data(),
                                             xr_r.data(),
                                             xr_z.data(),
                                             xr_part.data(),
                                             &t_run);
    });
    if (t_run != 0) {
        std::cerr << "FAIL: xr_run ticket not reset\n";
        std::exit(2);
    }

    // 5b. sp3_pcg_xr_precond_dots_beta_f64_f64 (converged branch, devtol=1).
    std::vector<atome::f64> cv_x = xw, cv_r = rw, cv_z(kNCells * 2),
                            cv_part(2 * kGrid);
    std::vector<atome::f64> cv_sc = scalars;
    cv_sc[2]                      = opgraph::Real64::input("thr_hi", 1.0e12);
    atome::int32_t t_cv           = 0;
    launch_pool_permuted({1U, 0U}, 256U, [&] {
        sp3_pcg_xr_precond_dots_beta_f64_f64(kNCells,
                                             1,
                                             0.0,
                                             diag_inv.data(),
                                             pw.data(),
                                             ap.data(),
                                             cv_sc.data(),
                                             cv_x.data(),
                                             cv_r.data(),
                                             cv_z.data(),
                                             cv_part.data(),
                                             &t_cv);
    });
    if (t_cv != 0) {
        std::cerr << "FAIL: xr_conv ticket not reset\n";
        std::exit(2);
    }

    // 5c. sp3_pcg_xr_precond_dots_beta_f64_f64 (breakdown branch, rz_prev=0).
    std::vector<atome::f64> bd_x = xw, bd_r = rw, bd_z(kNCells * 2),
                            bd_part(2 * kGrid);
    std::vector<atome::f64> bd_sc = scalars;
    bd_sc[1]                      = opgraph::Real64::input("rz_zero", 0.0);
    atome::int32_t t_bd           = 0;
    launch_pool_permuted({0U, 1U}, 256U, [&] {
        sp3_pcg_xr_precond_dots_beta_f64_f64(kNCells,
                                             0,
                                             thresh_low,
                                             diag_inv.data(),
                                             pw.data(),
                                             ap.data(),
                                             bd_sc.data(),
                                             bd_x.data(),
                                             bd_r.data(),
                                             bd_z.data(),
                                             bd_part.data(),
                                             &t_bd);
    });
    if (t_bd != 0) {
        std::cerr << "FAIL: xr_brk ticket not reset\n";
        std::exit(2);
    }

    // 6. sp3_pcg_finalize_beta_f64.
    std::vector<atome::f64> fb_sc = scalars;
    launch_pool_permuted({0U}, 256U, [&] {
        sp3_pcg_finalize_beta_f64(kBlocks,
                                  thresh_low,
                                  xr_part.data(),
                                  fb_sc.data());
    });

    // 7. sp3_pcg_finalize_beta_devtol_f64.
    std::vector<atome::f64> fbd_sc = scalars;
    launch_pool_permuted({0U}, 256U, [&] {
        sp3_pcg_finalize_beta_devtol_f64(kBlocks,
                                         xr_part.data(),
                                         fbd_sc.data());
    });

    // 8. sp3_pcg_update_p_dev_f64.
    std::vector<atome::f64> pu_p = pw;
    launch_serial(1U, 256U, [&] {
        sp3_pcg_update_p_dev_f64(kNCells * 2,
                                 xr_sc.data(),
                                 xr_z.data(),
                                 pu_p.data());
    });

    for (std::size_t i = 0; i < xc.size(); ++i) {
        std::cout << "OUT ic_x_" << i << " " << xc[i].sexpr() << "\n";
        std::cout << "OUT ic_r_" << i << " " << rc[i].sexpr() << "\n";
        std::cout << "OUT ic_z_" << i << " " << zc[i].sexpr() << "\n";
        std::cout << "OUT ic_p_" << i << " " << pc[i].sexpr() << "\n";
        std::cout << "OUT iw_r_" << i << " " << rw[i].sexpr() << "\n";
        std::cout << "OUT iw_z_" << i << " " << zw[i].sexpr() << "\n";
        std::cout << "OUT iw_p_" << i << " " << pw[i].sexpr() << "\n";
        std::cout << "OUT spmv_ap_" << i << " " << ap[i].sexpr() << "\n";
        std::cout << "OUT xr_run_x_" << i << " " << xr_x[i].sexpr() << "\n";
        std::cout << "OUT xr_run_r_" << i << " " << xr_r[i].sexpr() << "\n";
        std::cout << "OUT xr_run_z_" << i << " " << xr_z[i].sexpr() << "\n";
        std::cout << "OUT pu_p_" << i << " " << pu_p[i].sexpr() << "\n";
    }
    for (std::size_t i = 0; i < part_cold.size(); ++i) {
        std::cout << "OUT ic_part_" << i << " " << part_cold[i].sexpr()
                  << "\n";
        std::cout << "OUT iw_part_" << i << " " << part_warm[i].sexpr()
                  << "\n";
    }
    for (std::size_t i = 0; i < part_pap.size(); ++i) {
        std::cout << "OUT spmv_part_" << i << " " << part_pap[i].sexpr()
                  << "\n";
    }
    for (std::size_t i = 0; i < xr_part.size(); ++i) {
        std::cout << "OUT xr_part_" << i << " " << xr_part[i].sexpr() << "\n";
    }
    for (std::size_t i = 0; i < 8; ++i) {
        std::cout << "OUT sc_init_" << i << " " << scalars[i].sexpr() << "\n";
        std::cout << "OUT sc_xrrun_" << i << " " << xr_sc[i].sexpr() << "\n";
        std::cout << "OUT sc_xrconv_" << i << " " << cv_sc[i].sexpr() << "\n";
        std::cout << "OUT sc_xrbrk_" << i << " " << bd_sc[i].sexpr() << "\n";
        std::cout << "OUT sc_fb_" << i << " " << fb_sc[i].sexpr() << "\n";
        std::cout << "OUT sc_fbd_" << i << " " << fbd_sc[i].sexpr() << "\n";
    }
    std::cout << "TRACE sp3_pcg_pipeline " << opgraph::arena().branch_trace()
              << "\n";
}

// Evaluates `sp3_bsr2x2_spmv_dot_alpha_f64` once under a 4-block permuted CTA
// arrival schedule on a 772-cell mesh (all 4 blocks active).
static std::vector<std::string>
eval_sp3_spmv_dot_alpha_once(const std::vector<unsigned>& perm)
{
    opgraph::arena().reset();
    constexpr atome::int32_t kNCells = 772;
    constexpr unsigned       kGrid   = 4U;
    opgraph::arena().reserve(static_cast<std::size_t>(kNCells) * 24U,
                             static_cast<std::size_t>(kNCells) * 24U,
                             static_cast<std::size_t>(kNCells) * 8U);
    std::vector<atome::int32_t> row_ptr(kNCells + 1);
    std::vector<atome::int32_t> col_idx;
    std::vector<atome::f64>     vals;
    std::vector<atome::f64>     x(kNCells * 2);
    std::vector<atome::f64>     y(kNCells * 2);
    std::vector<atome::f64>     part(kGrid);
    std::vector<atome::f64>     scalars(8, 0.0);
    scalars[1] = opgraph::Real64::input("rz_cur", 2.5);
    row_ptr[0] = 0;
    for (int i = 0; i < kNCells; ++i) {
        col_idx.push_back(i);
        if (i == 0 || i == 256 || i == 512 || i == 768) {
            col_idx.push_back(i + 1);
        }
        row_ptr[i + 1] = static_cast<atome::int32_t>(col_idx.size());
    }
    const int nnz = row_ptr[kNCells];
    vals.resize(static_cast<std::size_t>(nnz) * 4);
    for (int k = 0; k < nnz * 4; ++k) {
        vals[k] = opgraph::Real64::input("sv_" + std::to_string(k),
                                         0.01 * ((k % 17) + 1));
    }
    for (int i = 0; i < kNCells * 2; ++i) {
        x[i] = opgraph::Real64::input("sx_" + std::to_string(i),
                                      0.02 * ((i % 13) + 1));
    }
    atome::int32_t ticket = 0;
    launch_pool_permuted(perm, 256U, [&] {
        sp3_bsr2x2_spmv_dot_alpha_f64(kNCells,
                                      row_ptr.data(),
                                      col_idx.data(),
                                      vals.data(),
                                      x.data(),
                                      scalars.data(),
                                      y.data(),
                                      part.data(),
                                      &ticket);
    });
    if (ticket != 0) {
        std::cerr << "FAIL: spmv_dot_alpha ticket not reset\n";
        std::exit(2);
    }
    return {
        y[0].sexpr(),
        y[1].sexpr(),
        y[512].sexpr(),
        y[1024].sexpr(),
        y[1536].sexpr(),
        part[0].sexpr(),
        part[1].sexpr(),
        part[2].sexpr(),
        part[3].sexpr(),
        scalars[3].sexpr(),
        scalars[4].sexpr(),
        scalars[6].sexpr(),
        scalars[7].sexpr(),
    };
}

// Verifies CTA arrival-order invariance of `sp3_bsr2x2_spmv_dot_alpha_f64`
// across all 4! = 24 S_4 permutations on a 4-block 772-cell fixture.
static void run_sp3_spmv_dot_alpha_permuted()
{
    std::vector<unsigned>    p4      = {0U, 1U, 2U, 3U};
    std::vector<std::string> ref     = eval_sp3_spmv_dot_alpha_once(p4);
    int                      checked = 0;
    do {
        if (eval_sp3_spmv_dot_alpha_once(p4) != ref) {
            std::cerr << "FAIL: sp3_bsr2x2_spmv_dot_alpha S_4 mismatch\n";
            std::exit(2);
        }
        ++checked;
    } while (std::next_permutation(p4.begin(), p4.end()));

    std::cout << "META sp3_s4_perms=" << checked << "\n";
    static const char* kNames[] = {
        "spmv_da_y_0",
        "spmv_da_y_1",
        "spmv_da_y_512",
        "spmv_da_y_1024",
        "spmv_da_y_1536",
        "spmv_da_part_0",
        "spmv_da_part_1",
        "spmv_da_part_2",
        "spmv_da_part_3",
        "spmv_da_pap",
        "spmv_da_alpha",
        "spmv_da_iters",
        "spmv_da_done",
    };
    for (std::size_t i = 0; i < ref.size(); ++i) {
        std::cout << "OUT " << kNames[i] << " " << ref[i] << "\n";
    }
}

// Exercises all 6 lane-batched `sp3_bsr_kernels.cu` kernels with a 2D grid
// (`gridDim.y = 3`, `lane_on = [1, 0, 1]`):
// `sp3_bsr2x2_spmv_dot_alpha_lanes_f64`, `sp3_pcg_update_p_lanes_f64`,
// `sp3_group_scatter_rhs_lanes_f64`, `sp3_copy_lanes_f64`,
// `sp3_update_phi0_group_lanes_f64`, and
// `sp3_compact_spmv_dot_alpha_lanes_f64`.
static void run_sp3_lanes()
{
    opgraph::arena().reset();
    constexpr atome::int32_t kLanes      = 3;
    constexpr atome::int32_t kNCells     = 2;
    constexpr atome::int32_t kNGroups    = 2;
    constexpr atome::int32_t kNNZ        = 4;
    constexpr unsigned       kGx         = 2U;
    constexpr atome::int32_t kPartStride = 4;
    const atome::int32_t     lane_on[3]  = {1, 0, 1};

    const atome::int32_t row_ptr[3]   = {0, 2, 4};
    const atome::int32_t col_idx[4]   = {0, 1, 0, 1};
    const atome::int32_t off_ptr[3]   = {0, 1, 2};
    const atome::int32_t lower_end[2] = {0, 2};
    const atome::int32_t off_cols[2]  = {1, 0};

    std::vector<std::vector<atome::f64>> vals(kLanes), p(kLanes), ap(kLanes),
        z(kLanes), cvals(kLanes), cp(kLanes), cap(kLanes);
    std::vector<std::vector<atome::f64>> copy_src(kLanes), copy_dst(kLanes);
    std::vector<std::vector<atome::f64>> rhs_all(kLanes), vols(kLanes),
        mat_vals(kLanes), phi0(kLanes), bg(kLanes), xg(kLanes), x_all(kLanes);
    std::vector<std::vector<atome::int32_t>> mat_id(kLanes),
        mat_indptr(kLanes), mat_other(kLanes);

    std::vector<atome::f64>     sc_bsr(kLanes * 8, 0.0);
    std::vector<atome::f64>     sc_cmp(kLanes * 8, 0.0);
    std::vector<atome::f64>     part_bsr(kLanes * kPartStride, 0.0);
    std::vector<atome::f64>     part_cmp(kLanes * kPartStride, 0.0);
    std::vector<atome::int32_t> tik_bsr(kLanes, 0);
    std::vector<atome::int32_t> tik_cmp(kLanes, 0);

    for (int l = 0; l < kLanes; ++l) {
        const std::string ls = "l" + std::to_string(l) + "_";
        vals[l].resize(kNNZ * 4);
        p[l].resize(kNCells * 2);
        ap[l].resize(kNCells * 2);
        z[l].resize(kNCells * 2);
        cvals[l].resize(kNCells * 4 + 4);
        cp[l].resize(kNCells * 2);
        cap[l].resize(kNCells * 2);
        copy_src[l].resize(6);
        copy_dst[l].resize(4);
        rhs_all[l].resize(2 * kNCells * kNGroups);
        vols[l].resize(kNCells);
        mat_id[l]     = {0, 1};
        mat_indptr[l] = {0, 0, 1, 1, 1};
        mat_other[l]  = {0};
        mat_vals[l].resize(1);
        phi0[l].resize(kNCells * kNGroups);
        bg[l].resize(kNCells * 2);
        xg[l].resize(kNCells * 2);
        x_all[l].resize(2 * kNCells * kNGroups);

        const double bias = 1.0 + 0.25 * l;
        for (int k = 0; k < kNNZ * 4; ++k) {
            vals[l][k] = opgraph::Real64::input(ls + "v" + std::to_string(k),
                                                0.05 * (k + 1) * bias);
        }
        for (int i = 0; i < kNCells * 2; ++i) {
            p[l][i]   = opgraph::Real64::input(ls + "p" + std::to_string(i),
                                               0.1 * (i + 1) * bias);
            ap[l][i]  = opgraph::Real64::input(ls + "ap" + std::to_string(i),
                                               9.0 + i + l);
            z[l][i]   = opgraph::Real64::input(ls + "z" + std::to_string(i),
                                               0.3 * (i + 1) * bias);
            cp[l][i]  = opgraph::Real64::input(ls + "cp" + std::to_string(i),
                                               0.2 * (i + 1) * bias);
            cap[l][i] = opgraph::Real64::input(ls + "cap" + std::to_string(i),
                                               8.0 + i + l);
            bg[l][i]  = opgraph::Real64::input(ls + "bg" + std::to_string(i),
                                               7.0 + i + l);
            xg[l][i]  = opgraph::Real64::input(ls + "xg" + std::to_string(i),
                                               0.4 * (i + 1) * bias);
        }
        for (int k = 0; k < kNCells * 4 + 4; ++k) {
            cvals[l][k] = opgraph::Real64::input(ls + "cv" + std::to_string(k),
                                                 0.04 * (k + 1) * bias);
        }
        for (int i = 0; i < 6; ++i) {
            copy_src[l][i] = opgraph::Real64::input(ls + "cs"
                                                        + std::to_string(i),
                                                    1.0 + i + l);
        }
        for (int i = 0; i < 4; ++i) {
            copy_dst[l][i] = opgraph::Real64::input(ls + "cd"
                                                        + std::to_string(i),
                                                    6.0 + i + l);
        }
        for (int i = 0; i < 2 * kNCells * kNGroups; ++i) {
            rhs_all[l][i] = opgraph::Real64::input(ls + "rh"
                                                       + std::to_string(i),
                                                   0.2 * (i + 1) * bias);
            x_all[l][i] = opgraph::Real64::input(ls + "xa" + std::to_string(i),
                                                 5.0 + i + l);
        }
        vols[l][0]     = opgraph::Real64::input(ls + "vol0", 1.5 * bias);
        vols[l][1]     = opgraph::Real64::input(ls + "vol1", 2.0 * bias);
        mat_vals[l][0] = opgraph::Real64::input(ls + "mv0", 0.3 * bias);
        for (int i = 0; i < kNCells * kNGroups; ++i) {
            phi0[l][i] = opgraph::Real64::input(ls + "ph" + std::to_string(i),
                                                0.5 + 0.2 * i + l);
        }
        sc_bsr[l * 8 + 1] = opgraph::Real64::input(ls + "rz", 2.0 * bias);
        sc_bsr[l * 8 + 5] = opgraph::Real64::input(ls + "beta", 0.5 * bias);
        sc_cmp[l * 8 + 1] = opgraph::Real64::input(ls + "crz", 1.5 * bias);
    }
    // Sentinel for disabled lane 1 scalars.
    sc_bsr[8 + 7] = 0.0;
    sc_cmp[8 + 7] = 0.0;

    atome::uint64_t vals_ptrs[3], p_ptrs[3], ap_ptrs[3], z_ptrs[3];
    atome::uint64_t cvals_ptrs[3], cp_ptrs[3], cap_ptrs[3];
    atome::uint64_t cs_ptrs[3], cd_ptrs[3];
    atome::uint64_t rhs_ptrs[3], vol_ptrs[3], mid_ptrs[3], mip_ptrs[3],
        mo_ptrs[3], mv_ptrs[3], ph_ptrs[3], bg_ptrs[3], xg_ptrs[3], xa_ptrs[3];
    for (int l = 0; l < kLanes; ++l) {
        vals_ptrs[l]  = ptr_u64(vals[l].data());
        p_ptrs[l]     = ptr_u64(p[l].data());
        ap_ptrs[l]    = ptr_u64(ap[l].data());
        z_ptrs[l]     = ptr_u64(z[l].data());
        cvals_ptrs[l] = ptr_u64(cvals[l].data());
        cp_ptrs[l]    = ptr_u64(cp[l].data());
        cap_ptrs[l]   = ptr_u64(cap[l].data());
        cs_ptrs[l]    = ptr_u64(copy_src[l].data());
        cd_ptrs[l]    = ptr_u64(copy_dst[l].data());
        rhs_ptrs[l]   = ptr_u64(rhs_all[l].data());
        vol_ptrs[l]   = ptr_u64(vols[l].data());
        mid_ptrs[l]   = ptr_u64(mat_id[l].data());
        mip_ptrs[l]   = ptr_u64(mat_indptr[l].data());
        mo_ptrs[l]    = ptr_u64(mat_other[l].data());
        mv_ptrs[l]    = ptr_u64(mat_vals[l].data());
        ph_ptrs[l]    = ptr_u64(phi0[l].data());
        bg_ptrs[l]    = ptr_u64(bg[l].data());
        xg_ptrs[l]    = ptr_u64(xg[l].data());
        xa_ptrs[l]    = ptr_u64(x_all[l].data());
    }

    const std::vector<std::pair<unsigned, unsigned>> sched = {
        {1U, 2U},
        {0U, 0U},
        {1U, 1U},
        {0U, 2U},
        {1U, 0U},
        {0U, 1U},
    };

    // 1. sp3_bsr2x2_spmv_dot_alpha_lanes_f64.
    launch_pool_permuted_2d(
        sched, kGx, static_cast<unsigned>(kLanes), 256U, [&] {
            sp3_bsr2x2_spmv_dot_alpha_lanes_f64(kNCells,
                                                kPartStride,
                                                row_ptr,
                                                col_idx,
                                                vals_ptrs,
                                                p_ptrs,
                                                ap_ptrs,
                                                lane_on,
                                                sc_bsr.data(),
                                                part_bsr.data(),
                                                tik_bsr.data());
        });

    // 2. sp3_pcg_update_p_lanes_f64.
    launch_serial_2d(1U, static_cast<unsigned>(kLanes), 256U, [&] {
        sp3_pcg_update_p_lanes_f64(
            kNCells * 2, z_ptrs, p_ptrs, lane_on, sc_bsr.data());
    });

    // 3. sp3_group_scatter_rhs_lanes_f64.
    launch_serial_2d(1U, static_cast<unsigned>(kLanes), 256U, [&] {
        sp3_group_scatter_rhs_lanes_f64(kNCells,
                                        kNGroups,
                                        1,
                                        rhs_ptrs,
                                        vol_ptrs,
                                        mid_ptrs,
                                        mip_ptrs,
                                        mo_ptrs,
                                        mv_ptrs,
                                        ph_ptrs,
                                        bg_ptrs,
                                        lane_on);
    });

    // 4. sp3_copy_lanes_f64 (src_off = 2).
    launch_serial_2d(1U, static_cast<unsigned>(kLanes), 256U, [&] {
        sp3_copy_lanes_f64(4, 2, cs_ptrs, cd_ptrs, lane_on);
    });

    // 5. sp3_update_phi0_group_lanes_f64 (g = 1).
    launch_serial_2d(1U, static_cast<unsigned>(kLanes), 256U, [&] {
        sp3_update_phi0_group_lanes_f64(
            kNCells, kNGroups, 1, xg_ptrs, ph_ptrs, xa_ptrs, lane_on);
    });

    // 6. sp3_compact_spmv_dot_alpha_lanes_f64.
    launch_pool_permuted_2d(
        sched, kGx, static_cast<unsigned>(kLanes), 256U, [&] {
            sp3_compact_spmv_dot_alpha_lanes_f64(kNCells,
                                                 kPartStride,
                                                 off_ptr,
                                                 lower_end,
                                                 off_cols,
                                                 cvals_ptrs,
                                                 cp_ptrs,
                                                 cap_ptrs,
                                                 lane_on,
                                                 sc_cmp.data(),
                                                 part_cmp.data(),
                                                 tik_cmp.data());
        });

    if (tik_bsr[0] != 0 || tik_bsr[2] != 0 || tik_cmp[0] != 0
        || tik_cmp[2] != 0) {
        std::cerr << "FAIL: enabled lane ticket not reset\n";
        std::exit(2);
    }

    for (int l = 0; l < kLanes; ++l) {
        const std::string pfx = "l" + std::to_string(l) + "_";
        for (int i = 0; i < kNCells * 2; ++i) {
            std::cout << "OUT " << pfx << "ap_" << i << " " << ap[l][i].sexpr()
                      << "\n";
            std::cout << "OUT " << pfx << "p_" << i << " " << p[l][i].sexpr()
                      << "\n";
            std::cout << "OUT " << pfx << "bg_" << i << " " << bg[l][i].sexpr()
                      << "\n";
            std::cout << "OUT " << pfx << "cd_" << i << " "
                      << copy_dst[l][i].sexpr() << "\n";
            std::cout << "OUT " << pfx << "cap_" << i << " "
                      << cap[l][i].sexpr() << "\n";
        }
        for (int i = 0; i < kNCells * kNGroups; ++i) {
            std::cout << "OUT " << pfx << "ph_" << i << " "
                      << phi0[l][i].sexpr() << "\n";
        }
        for (int i = 0; i < 2 * kNCells * kNGroups; ++i) {
            std::cout << "OUT " << pfx << "xa_" << i << " "
                      << x_all[l][i].sexpr() << "\n";
        }
        for (int i = 0; i < 8; ++i) {
            std::cout << "OUT " << pfx << "scb_" << i << " "
                      << sc_bsr[l * 8 + i].sexpr() << "\n";
            std::cout << "OUT " << pfx << "scc_" << i << " "
                      << sc_cmp[l * 8 + i].sexpr() << "\n";
        }
    }
    std::cout << "TRACE sp3_lanes " << opgraph::arena().branch_trace() << "\n";
}


// Records symbolic outputs of unmodified `moc_sweep_ray_batch_f64` covering
// both `tau > 0.0` attenuation and `tau == 0.0` void skip branches.
static void run_moc_2d_sweep()
{
    opgraph::arena().reset();
    constexpr atome::int32_t    kNRays      = 2;
    constexpr atome::int32_t    kNSegs      = 3;
    std::vector<atome::int32_t> ray_offsets = {0, 2, 3};
    std::vector<atome::int32_t> seg_fsr_ids = {0, 1, 1};
    std::vector<atome::f64>     seg_lengths = {
        opgraph::Real64::input("len_0", 0.5),
        opgraph::Real64::input("len_1", 0.25),
        opgraph::Real64::input("len_2", 0.4),
    };
    std::vector<atome::f64> ray_weights = {
        opgraph::Real64::input("rw_0", 0.05),
        opgraph::Real64::input("rw_1", 0.08),
    };
    std::vector<atome::f64> fsr_sig_t = {
        opgraph::Real64::input("st_0", 0.4),
        opgraph::Real64::input("st_1", 0.0),
    };
    std::vector<atome::f64> fsr_q_bar = {
        opgraph::Real64::input("qb_0", 1.2),
        opgraph::Real64::input("qb_1", 0.5),
    };
    const atome::f64 inv_sin_theta = opgraph::Real64::input("ist", 1.85);
    std::vector<atome::f64> psi_in = {
        opgraph::Real64::input("psi_0", 2.0),
        opgraph::Real64::input("psi_1", 1.5),
    };
    std::vector<atome::f64> psi_out(static_cast<std::size_t>(kNRays));
    std::vector<atome::f64> seg_delta(static_cast<std::size_t>(kNSegs));

    launch_serial(1U, 128U, [&] {
        moc_sweep_ray_batch_f64(kNRays,
                                ray_offsets.data(),
                                seg_fsr_ids.data(),
                                seg_lengths.data(),
                                ray_weights.data(),
                                fsr_sig_t.data(),
                                fsr_q_bar.data(),
                                inv_sin_theta,
                                psi_in.data(),
                                psi_out.data(),
                                seg_delta.data());
    });

    for (std::size_t i = 0; i < psi_out.size(); ++i) {
        std::cout << "OUT moc_psi_" << i << " " << psi_out[i].sexpr() << "\n";
    }
    for (std::size_t i = 0; i < seg_delta.size(); ++i) {
        std::cout << "OUT moc_seg_" << i << " " << seg_delta[i].sexpr()
                  << "\n";
    }
    std::cout << "TRACE moc_2d_sweep " << opgraph::arena().branch_trace()
              << "\n";
}


// - main section                                                          - //

// Dispatches a single symbolic ExprDag harness subcommand given in `argv[1]`.
int main(int argc, char** argv)
{
    if (argc < 2) {
        std::cerr << "usage: opgraph_harness "
                     "<cram16|cram16_branches|cmfd_fission|cmfd_scale|cmfd_"
                     "dot3_permuted|subchannel_th|atg_fp64_gemm|atg_ozaki|"
                     "sp3_vec_axpy|sp3_bsr2x2_spmv|sp3_extended|"
                     "sp3_pcg_pipeline|sp3_spmv_dot_alpha_permuted|sp3_lanes|"
                     "moc_2d_sweep|ops_extra|neg_mutations>\n";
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
    } else if (cmd == "atg_fp64_gemm") {
        run_atg_fp64_gemm();
    } else if (cmd == "atg_ozaki") {
        run_atg_ozaki();
    } else if (cmd == "sp3_vec_axpy") {
        run_sp3_vec_axpy();
    } else if (cmd == "sp3_bsr2x2_spmv") {
        run_sp3_bsr2x2_spmv();
    } else if (cmd == "sp3_extended") {
        run_sp3_extended();
    } else if (cmd == "sp3_pcg_pipeline") {
        run_sp3_pcg_pipeline();
    } else if (cmd == "sp3_spmv_dot_alpha_permuted") {
        run_sp3_spmv_dot_alpha_permuted();
    } else if (cmd == "sp3_lanes") {
        run_sp3_lanes();
    } else if (cmd == "moc_2d_sweep") {
        run_moc_2d_sweep();
    } else if (cmd == "ops_extra") {
        run_ops_extra();
    } else if (cmd == "neg_mutations") {
        run_neg_mutations();
    } else {
        std::cerr << "unknown command: " << cmd << "\n";
        return 1;
    }
    opgraph::arena().release();
    return 0;
}
