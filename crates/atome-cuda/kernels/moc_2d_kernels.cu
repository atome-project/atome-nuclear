// SPDX-License-Identifier: MIT
// Self-contained CUDA C++20 2D Method of Characteristics (MOC) ray-batch sweep
// kernel with deterministic non-contracted FP64 arithmetic (--fmad=false).
// Header-free for host-agnostic NVRTC (--std=c++20 --gpu-architecture=...).


// - types section                                                         - //

#ifndef ATOME_CUDA_TYPES_DEFINED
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
using f64      = double;

static_assert(sizeof(int8_t) == 1U && sizeof(uint8_t) == 1U);
static_assert(sizeof(int16_t) == 2U && sizeof(uint16_t) == 2U);
static_assert(sizeof(int32_t) == 4U && sizeof(uint32_t) == 4U);
static_assert(sizeof(int64_t) == 8U && sizeof(uint64_t) == 8U);
static_assert(sizeof(f32) == 4U && sizeof(f64) == 8U);

}  // namespace atome
#endif


// - kernels section                                                       - //

/*@
  context_everywhere n_rays >= 0;
  requires \pointer(ray_offsets, n_rays + 1, read)
        && \pointer(seg_fsr_ids, n_segs, read)
        && \pointer(seg_lengths, n_segs, read)
        && \pointer(ray_weights, n_rays, read)
        && \pointer(fsr_sig_t, n_fsr, read)
        && \pointer(fsr_q_bar, n_fsr, read)
        && \pointer(psi_in, n_rays, read)
        && \pointer(psi_out, n_rays, write)
        && \pointer(seg_flux_delta, n_segs, write);
  ensures each thread r writes strictly disjoint psi_out[r] and
          seg_flux_delta[ray_offsets[r] .. ray_offsets[r + 1]);
@*/
extern "C" __global__ __launch_bounds__(128) void moc_sweep_ray_batch_f64(
    const atome::int32_t n_rays,
    const atome::int32_t* __restrict__ ray_offsets,
    const atome::int32_t* __restrict__ seg_fsr_ids,
    const atome::f64* __restrict__ seg_lengths,
    const atome::f64* __restrict__ ray_weights,
    const atome::f64* __restrict__ fsr_sig_t,
    const atome::f64* __restrict__ fsr_q_bar,
    const atome::f64 inv_sin_theta,
    const atome::f64* __restrict__ psi_in,
    atome::f64* __restrict__ psi_out,
    atome::f64* __restrict__ seg_flux_delta)
{
    const atome::int32_t r = static_cast<atome::int32_t>(blockIdx.x
                                                             * blockDim.x
                                                         + threadIdx.x);
    if (r >= n_rays) {
        return;
    }

    // Each thread sweeps one cyclic ray across its contiguous CSR span
    // `[start, end)`, emitting strictly disjoint `seg_flux_delta[k]` writes.
    const atome::int32_t start  = ray_offsets[r];
    const atome::int32_t end    = ray_offsets[r + 1];
    const atome::f64     weight = ray_weights[r];
    atome::f64           psi    = psi_in[r];

    const atome::int32_t n_ray_segs = end - start;
    for (atome::int32_t j = 0; j < n_ray_segs; ++j) {
        const atome::int32_t k       = start + j;
        const atome::int32_t fsr     = seg_fsr_ids[k];
        const atome::f64     seg_len = seg_lengths[k];
        const atome::f64     sig_t   = fsr_sig_t[fsr];
        const atome::f64     q_bar   = fsr_q_bar[fsr];
        const atome::f64     tau     = sig_t * seg_len * inv_sin_theta;
        if (tau > 0.0) {
            // Attenuating segment: exact operation order mirrored in Rust
            // `moc_gpu::moc_sweep_ray_batch_cpu_ref` and `opgraph`.
            const atome::f64 one_minus_exp = 1.0 - exp(-tau);
            const atome::f64 delta         = psi - q_bar;
            const atome::f64 delta_psi     = delta * one_minus_exp;
            psi                            = psi - delta_psi;
            seg_flux_delta[k]              = (delta_psi * weight) / sig_t;
        } else {
            // Void / zero-optical-thickness segment: angular flux unchanged.
            seg_flux_delta[k] = 0.0;
        }
    }

    psi_out[r] = psi;
}
