// SPDX-License-Identifier: MIT
// Host C++20 CUDA execution shim for compiling and emulating live
// crates/atome-mc-cuda/kernels/*.cu without an NVIDIA GPU.
// Provides a persistent 256-thread CtaPool gated by std::barrier<> fences
// to verify CTA-arrival-order invariance across permuted block schedules.

#ifndef ATOME_MC_OPGRAPH_CUDA_HOST_SHIM_H
#define ATOME_MC_OPGRAPH_CUDA_HOST_SHIM_H

#if defined(__APPLE__)
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE 1
#endif
#ifndef _XOPEN_SOURCE
#define _XOPEN_SOURCE 600
#endif
#include <setjmp.h>
#include <ucontext.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#else
#include <barrier>
#include <thread>
#endif
#include <cstddef>
#include <vector>


// - host shim macros section                                              - //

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

#if defined(__APPLE__)
inline atome_mc_shim::Dim3 threadIdx{0U, 0U, 0U};
inline atome_mc_shim::Dim3 blockIdx{0U, 0U, 0U};
inline atome_mc_shim::Dim3 blockDim{1U, 1U, 1U};
inline atome_mc_shim::Dim3 gridDim{1U, 1U, 1U};

namespace atome_mc_shim {

enum class FiberState : std::uint8_t { Runnable, WaitCta, Done };
struct JmpBuf {
    jmp_buf env;
};

struct FiberPoolState {
    unsigned                       block{0U};
    std::vector<ucontext_t>        uctxs{};
    std::vector<JmpBuf>            envs{};
    std::vector<std::vector<char>> stacks{};
    std::vector<FiberState>        states{};
    jmp_buf                        main_env{};
    jmp_buf                        init_env{};
    unsigned                       cur_tid{0U};
    void*                          ctx{nullptr};
    void (*fn)(void*){nullptr};
};

}  // namespace atome_mc_shim

inline atome_mc_shim::FiberPoolState* g_atome_mc_pool = nullptr;

__attribute__((noinline)) inline void
atome_mc_fiber_yield(const atome_mc_shim::FiberState st)
{
    atome_mc_shim::FiberPoolState* const p   = g_atome_mc_pool;
    const unsigned                       tid = p->cur_tid;
    p->states[tid]                           = st;
    if (_setjmp(p->envs[tid].env) == 0) {
        _longjmp(p->main_env, 1);
    }
}

inline void atome_mc_fiber_trampoline()
{
    atome_mc_shim::FiberPoolState* const p   = g_atome_mc_pool;
    const unsigned                       tid = p->cur_tid;
    if (_setjmp(p->envs[tid].env) == 0) {
        _longjmp(p->init_env, 1);
    }
    for (;;) {
        p->fn(p->ctx);
        p->states[tid] = atome_mc_shim::FiberState::Done;
        if (_setjmp(p->envs[tid].env) == 0) {
            _longjmp(p->main_env, 1);
        }
    }
}

__attribute__((noinline)) inline void
atome_mc_fiber_init_one(atome_mc_shim::FiberPoolState* const p,
                        const unsigned                       t)
{
    p->cur_tid = t;
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    getcontext(&p->uctxs[t]);
    p->uctxs[t].uc_stack.ss_sp   = p->stacks[t].data();
    p->uctxs[t].uc_stack.ss_size = p->stacks[t].size();
    p->uctxs[t].uc_link          = nullptr;
    makecontext(&p->uctxs[t], atome_mc_fiber_trampoline, 0);
    if (_setjmp(p->init_env) == 0) {
        setcontext(&p->uctxs[t]);
    }
#pragma clang diagnostic pop
}

__attribute__((noinline)) inline void
atome_mc_fiber_resume_one(atome_mc_shim::FiberPoolState* const p,
                          const unsigned                       t)
{
    p->cur_tid = t;
    threadIdx  = {t, 0U, 0U};
    if (_setjmp(p->main_env) == 0) {
        _longjmp(p->envs[t].env, 1);
    }
}

inline void __syncthreads()
{
    if (g_atome_mc_pool != nullptr) {
        atome_mc_fiber_yield(atome_mc_shim::FiberState::WaitCta);
    }
}
#else
inline thread_local atome_mc_shim::Dim3 threadIdx{0U, 0U, 0U};
inline thread_local atome_mc_shim::Dim3 blockIdx{0U, 0U, 0U};
inline atome_mc_shim::Dim3              blockDim{1U, 1U, 1U};
inline atome_mc_shim::Dim3              gridDim{1U, 1U, 1U};
inline std::barrier<>*                  g_atome_mc_cta_bar = nullptr;

inline void __syncthreads()
{
    if (g_atome_mc_cta_bar != nullptr) {
        g_atome_mc_cta_bar->arrive_and_wait();
    }
}
#endif


// - cta pool section                                                      - //

namespace atome_mc_shim {

#if defined(__APPLE__)
// Single-threaded persistent fiber pool reusing 128 KiB stacks on macOS,
// avoiding libc++ std::barrier<> spin-livelock on oversubscribed runners.
class CtaPool {
  public:
    static constexpr unsigned    kMaxBlock   = 256U;
    static constexpr std::size_t kStackBytes = 131072U;

    explicit CtaPool(const unsigned block)
    {
        state_.block = block;
        state_.uctxs.resize(block);
        state_.envs.resize(block);
        state_.stacks.resize(block);
        state_.states.assign(block, FiberState::Done);
        g_atome_mc_pool = &state_;
        for (unsigned t = 0U; t < block; ++t) {
            state_.stacks[t].resize(kStackBytes);
            atome_mc_fiber_init_one(&state_, t);
        }
        g_atome_mc_pool = nullptr;
    }

    CtaPool(const CtaPool&)            = delete;
    CtaPool& operator=(const CtaPool&) = delete;

    template <class F>
    void run_schedule(const std::vector<unsigned>& schedule,
                      const unsigned               grid,
                      F&                           f)
    {
        gridDim         = {grid, 1U, 1U};
        blockDim        = {state_.block, 1U, 1U};
        state_.ctx      = static_cast<void*>(&f);
        state_.fn       = [](void* p) { (*static_cast<F*>(p))(); };
        g_atome_mc_pool = &state_;
        for (const unsigned bx : schedule) {
            blockIdx = {bx, 0U, 0U};
            std::fill(state_.states.begin(),
                      state_.states.end(),
                      FiberState::Runnable);
            for (;;) {
                unsigned progressed = 0U;
                for (unsigned t = 0U; t < state_.block; ++t) {
                    if (state_.states[t] == FiberState::Runnable) {
                        atome_mc_fiber_resume_one(&state_, t);
                        ++progressed;
                    }
                }
                unsigned wait_cta   = 0U;
                unsigned done_count = 0U;
                for (unsigned t = 0U; t < state_.block; ++t) {
                    switch (state_.states[t]) {
                        case FiberState::Runnable: break;
                        case FiberState::WaitCta: ++wait_cta; break;
                        case FiberState::Done: ++done_count; break;
                    }
                }
                if (done_count == state_.block) {
                    break;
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
                                 "wait_cta=%u\n",
                                 state_.block,
                                 done_count,
                                 wait_cta);
                    std::abort();
                }
            }
        }
        state_.fn       = nullptr;
        state_.ctx      = nullptr;
        g_atome_mc_pool = nullptr;
    }

  private:
    FiberPoolState state_{};
};

// Launches barrier-free 1D kernels serially over (block, thread).
template <class F>
inline void launch_serial_1d(const unsigned grid, const unsigned block, F f)
{
    gridDim         = {grid, 1U, 1U};
    blockDim        = {block, 1U, 1U};
    g_atome_mc_pool = nullptr;
    for (unsigned bx = 0U; bx < grid; ++bx) {
        blockIdx = {bx, 0U, 0U};
        for (unsigned tx = 0U; tx < block; ++tx) {
            threadIdx = {tx, 0U, 0U};
            f();
        }
    }
}
#else
// Persistent 256-thread CTA worker pool executing one CTA at a time across
// arbitrary block arrival schedules while enforcing strict __syncthreads()
// synchronization and isolated per-CTA __shared__ state.
class CtaPool {
  public:
    static constexpr unsigned kMaxBlock = 256U;

    explicit CtaPool(const unsigned block)
        : block_(block), bar_(static_cast<std::ptrdiff_t>(block)),
          start_(static_cast<std::ptrdiff_t>(block) + 1),
          done_(static_cast<std::ptrdiff_t>(block) + 1)
    {
        ts_.reserve(block_);
        for (unsigned t = 0U; t < block_; ++t) {
            ts_.emplace_back([this, t] {
                threadIdx = {t, 0U, 0U};
                for (;;) {
                    start_.arrive_and_wait();
                    if (quit_) {
                        return;
                    }
                    blockIdx = {cur_bx_, 0U, 0U};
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
    void run_schedule(const std::vector<unsigned>& schedule,
                      const unsigned               grid,
                      F&                           f)
    {
        gridDim            = {grid, 1U, 1U};
        blockDim           = {block_, 1U, 1U};
        g_atome_mc_cta_bar = &bar_;
        ctx_               = static_cast<void*>(&f);
        fn_                = [](void* p) { (*static_cast<F*>(p))(); };
        for (const unsigned bx : schedule) {
            cur_bx_ = bx;
            start_.arrive_and_wait();
            done_.arrive_and_wait();
        }
        g_atome_mc_cta_bar = nullptr;
    }

  private:
    unsigned       block_{0U};
    std::barrier<> bar_;
    std::barrier<> start_;
    std::barrier<> done_;
    unsigned       cur_bx_{0U};
    bool           quit_{false};
    void*          ctx_{nullptr};
    void (*fn_)(void*) = nullptr;
    std::vector<std::thread> ts_{};
};

// Launches barrier-free 1D kernels serially over (block, thread).
template <class F>
inline void launch_serial_1d(const unsigned grid, const unsigned block, F f)
{
    gridDim            = {grid, 1U, 1U};
    blockDim           = {block, 1U, 1U};
    g_atome_mc_cta_bar = nullptr;
    for (unsigned bx = 0U; bx < grid; ++bx) {
        blockIdx = {bx, 0U, 0U};
        for (unsigned tx = 0U; tx < block; ++tx) {
            threadIdx = {tx, 0U, 0U};
            f();
        }
    }
}
#endif

// Launches 1D kernels with full __syncthreads() support in CTA schedule order.
template <class F>
inline void launch_permuted_1d(const std::vector<unsigned>& schedule,
                               const unsigned               grid,
                               const unsigned               block,
                               F                            f)
{
    if (block == CtaPool::kMaxBlock) {
        static CtaPool pool(CtaPool::kMaxBlock);
        pool.run_schedule(schedule, grid, f);
        return;
    }
    CtaPool pool(block);
    pool.run_schedule(schedule, grid, f);
}

// Convenience wrapper launching in ascending CTA order 0..grid-1.
template <class F>
inline void launch_cta_1d(const unsigned grid, const unsigned block, F f)
{
    std::vector<unsigned> sched(grid);
    for (unsigned b = 0U; b < grid; ++b) {
        sched[b] = b;
    }
    launch_permuted_1d(sched, grid, block, f);
}

}  // namespace atome_mc_shim

#endif
