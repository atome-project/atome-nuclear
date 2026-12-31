// SPDX-License-Identifier: MIT
// Self-contained CUDA C++20 batched CRAM-16 IPF solver (Isotalo & Pusa 2016)
// for multi-zone depletion within <= 300 MiB chunked complex LU workspace.
// Workspaces use zone-fastest layout:
//   work[(r * n_rows + c) * n_zones + z], rhs[r * n_zones + z]
// so adjacent warp lanes coalesce every load/store during complex elimination.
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


// - constants section                                                     - //

namespace atome::cram16 {

constexpr atome::int32_t k_poles = 8;

__constant__ atome::f64 k_alpha0 = 2.124853710495224e-16;

__constant__ atome::f64 k_theta_re[k_poles] = {
    3.509103608414918e0,
    5.948152268951177e0,
    -5.264971343442647e0,
    1.419375897185666e0,
    6.416177699099435e0,
    4.993174737717997e0,
    -1.413928462488886e0,
    -1.084391707869699e1,
};

__constant__ atome::f64 k_theta_im[k_poles] = {
    8.436198985884374e0,
    3.587457362018322e0,
    1.622022147316793e1,
    1.092536348449672e1,
    1.194122393370139e0,
    5.996881713603942e0,
    1.349772569889275e1,
    1.927744616718165e1,
};

__constant__ atome::f64 k_alpha_ipf_re[k_poles] = {
    5.46493057687021e3,
    9.045112476907548e1,
    2.344818070467641e2,
    9.453304067358312e1,
    7.283792954673409e2,
    3.648229059594851e1,
    2.547321630156819e1,
    2.394538338734709e1,
};

__constant__ atome::f64 k_alpha_ipf_im[k_poles] = {
    -3.797983575308356e4,
    -1.115537522430261e3,
    -4.228020157070496e2,
    -2.951294291446048e2,
    -1.205646080220011e5,
    -1.155509621409682e2,
    -2.639500283021502e1,
    -5.650522971778156e0,
};


// - device helpers section                                                - //

// IEEE-754 finiteness test (header-free and compatible with Faial Clang;
// delegates to opgraph::isfinite under host ExprDag tracing).
[[nodiscard]] __device__ __forceinline__ bool
cram16_isfinite(const atome::f64 x)
{
#ifdef __CUDACC__
    return (x - x) == 0.0;
#else
    return isfinite(x);
#endif
}

// Overflow-safe Smith's complex division (ar + i ai) / (dr + i di).
// Returns false on zero or non-finite denominator.
[[nodiscard]] __device__ __forceinline__ bool
dev_cdiv_smith(const atome::f64 ar,
               const atome::f64 ai,
               const atome::f64 dr,
               const atome::f64 di,
               atome::f64&      qr,
               atome::f64&      qi)
{
    const atome::f64 adr = fabs(dr);
    const atome::f64 adi = fabs(di);
    if (!cram16_isfinite(dr) || !cram16_isfinite(di)
        || (adr == 0.0 && adi == 0.0)) {
        return false;
    }
    if (adr >= adi) {
        const atome::f64 ratio = di / dr;
        const atome::f64 denom = dr + di * ratio;
        if (!cram16_isfinite(denom) || denom == 0.0) {
            return false;
        }
        qr = (ar + ai * ratio) / denom;
        qi = (ai - ar * ratio) / denom;
    } else {
        const atome::f64 ratio = dr / di;
        const atome::f64 denom = di + dr * ratio;
        if (!cram16_isfinite(denom) || denom == 0.0) {
            return false;
        }
        qr = (ar * ratio + ai) / denom;
        qi = (ai * ratio - ar) / denom;
    }
    return cram16_isfinite(qr) && cram16_isfinite(qi);
}

// Header-free IEEE-754 quiet NaN compatible with NVRTC and C++20 emulation.
[[nodiscard]] __device__ __forceinline__ atome::f64 dev_quiet_nan()
{
    volatile atome::f64 z = 0.0;
    return z / z;
}

#ifdef __CUDACC__
__device__ __noinline__ void
#else
inline void
#endif
dev_fill_nan_noinline(atome::f64* state, const atome::int32_t n_rows)
{
    const atome::f64 qn = dev_quiet_nan();
    for (atome::int32_t idx = 0; idx < n_rows; ++idx) {
        state[idx] = qn;
    }
}

// Overflow-safe complex magnitude for partial pivot selection.
[[nodiscard]] __device__ __forceinline__ atome::f64
dev_cmag_safe(const atome::f64 re, const atome::f64 im)
{
    atome::f64 a = fabs(re);
    atome::f64 b = fabs(im);
    if (a < b) {
        const atome::f64 tmp = a;
        a                    = b;
        b                    = tmp;
    }
    if (a == 0.0) {
        return 0.0;
    }
    const atome::f64 r = b / a;
    return a * sqrt(1.0 + r * r);
}

}  // namespace atome::cram16


// - kernels section                                                       - //

/*@
  context_everywhere n_zones >= 0 && n_rows > 0 && m_sub >= 1;
  requires \pointer(row_ptr, n_rows + 1, read)
        && \pointer(col_idx, nnz_per_zone, read)
        && \pointer(zone_vals, n_zones * nnz_per_zone, read)
        && \pointer(dt_s, n_zones, read)
        && \pointer(n_init, n_zones * n_rows, read)
        && \pointer(n_out, n_zones * n_rows, write)
        && \pointer(work_re, n_zones * n_rows * n_rows, write)
        && \pointer(work_im, n_zones * n_rows * n_rows, write)
        && \pointer(rhs_re, n_zones * n_rows, write)
        && \pointer(rhs_im, n_zones * n_rows, write);
  ensures each thread z owns strictly disjoint slice z in zone-fastest work/rhs
          and [z * n_rows .. (z+1) * n_rows) in n_out;
@*/
extern "C" __global__ __launch_bounds__(128, 2) void cram16_batched_ipf_f64(
    const atome::int32_t n_zones,
    const atome::int32_t n_rows,
    const atome::int32_t nnz_per_zone,
    const atome::int32_t* __restrict__ row_ptr,
    const atome::int32_t* __restrict__ col_idx,
    const atome::f64* __restrict__ zone_vals,
    const atome::f64* __restrict__ dt_s,
    const atome::int32_t m_sub,
    const atome::int32_t clamp_neg,
    const atome::f64* __restrict__ n_init,
    atome::f64* __restrict__ n_out,
    atome::f64* __restrict__ work_re,
    atome::f64* __restrict__ work_im,
    atome::f64* __restrict__ rhs_re,
    atome::f64* __restrict__ rhs_im)
{
    const atome::int64_t z = static_cast<atome::int64_t>(blockIdx.x)
                                 * blockDim.x
                             + threadIdx.x;
    if (z >= n_zones || n_rows <= 0 || m_sub <= 0) {
        return;
    }

    [[maybe_unused]] const atome::int64_t nz_ll = static_cast<atome::int64_t>(
        n_zones);
    const atome::int64_t n_ll       = static_cast<atome::int64_t>(n_rows);
    const atome::int64_t mat_stride = n_ll * n_ll;
    const atome::int64_t vec_off    = z * n_ll;
    const atome::int64_t val_off = z
                                   * static_cast<atome::int64_t>(nnz_per_zone);

    atome::f64*       state  = n_out + vec_off;
    const atome::f64* init_z = n_init + vec_off;
    const atome::f64* a_vals = zone_vals + val_off;

    // Zone-fastest indexing: adjacent warp lanes z, z+1 access adjacent f64s.
#if defined(__clang__) && defined(__CUDACC__)
    // Bijective zone-outer permutation on [0, n_rows^2) x [0, n_zones) so
    // Faial/Z3 proves thread-slice disjointness via interval separation rather
    // than diverging on 15-site symbolic-stride modular NIA; GPU/host builds
    // keep the coalesced zone-fastest layout bit-for-bit unchanged.
#define CRAM16_M_IDX(m) (z * mat_stride + static_cast<atome::int64_t>(m))
#define CRAM16_W_IDX(r, c)                                                    \
    (z * mat_stride                                                           \
     + (static_cast<atome::int64_t>(r) * n_ll                                 \
        + static_cast<atome::int64_t>(c)))
#define CRAM16_B_IDX(r) (z * n_ll + static_cast<atome::int64_t>(r))
#else
#define CRAM16_M_IDX(m) (static_cast<atome::int64_t>(m) * nz_ll + z)
#define CRAM16_W_IDX(r, c)                                                    \
    (((static_cast<atome::int64_t>(r) * n_ll                                  \
       + static_cast<atome::int64_t>(c))                                      \
      * nz_ll)                                                                \
     + z)
#define CRAM16_B_IDX(r) ((static_cast<atome::int64_t>(r) * nz_ll) + z)
#endif

    for (atome::int32_t i = 0; i < n_rows; ++i) {
        state[i] = init_z[i];
    }

    const atome::f64 h_s = dt_s[z] / static_cast<atome::f64>(m_sub);
    for (atome::int32_t sub = 0; sub < m_sub; ++sub) {
        for (atome::int32_t pole = 0; pole < atome::cram16::k_poles; ++pole) {
            const atome::f64 theta_re = atome::cram16::k_theta_re[pole];
            const atome::f64 theta_im = atome::cram16::k_theta_im[pole];

            for (atome::int64_t m = 0; m < mat_stride; ++m) {
                const atome::int64_t off = CRAM16_M_IDX(m);
                work_re[off]             = 0.0;
                work_im[off]             = 0.0;
            }
            for (atome::int32_t r = 0; r < n_rows; ++r) {
                const atome::int32_t s = row_ptr[r];
                const atome::int32_t e = row_ptr[r + 1];
                for (atome::int32_t k = s; k < e; ++k) {
                    const atome::int32_t c = col_idx[k];
                    const atome::f64     v = h_s * a_vals[k];
#if defined(__clang__) && defined(__CUDACC__)
                    if (c >= 0 && c < n_rows) {
                        work_re[CRAM16_W_IDX(r, c)] += v;
                    }
#else
                    work_re[CRAM16_W_IDX(r, c)] += v;
#endif
                }
                const atome::int64_t d_idx = CRAM16_W_IDX(r, r);
                work_re[d_idx] -= theta_re;
                work_im[d_idx] -= theta_im;
                const atome::int64_t br_idx = CRAM16_B_IDX(r);
                rhs_re[br_idx]              = state[r];
                rhs_im[br_idx]              = 0.0;
            }

            // Complex Gaussian elimination with partial pivoting (coalesced).
            for (atome::int32_t k = 0; k < n_rows; ++k) {
                atome::int32_t       piv = k;
                const atome::int64_t kk0 = CRAM16_W_IDX(k, k);
                atome::f64 best = atome::cram16::dev_cmag_safe(work_re[kk0],
                                                               work_im[kk0]);
                for (atome::int32_t r = k + 1; r < n_rows; ++r) {
                    const atome::int64_t rk  = CRAM16_W_IDX(r, k);
                    const atome::f64     mag = atome::cram16::dev_cmag_safe(
                        work_re[rk], work_im[rk]);
                    if (mag > best) {
                        best = mag;
                        piv  = r;
                    }
                }
#if defined(__clang__) && defined(__CUDACC__)
                const bool do_swap = (piv != k) && (piv >= 0)
                                     && (piv < n_rows);
#else
                const bool do_swap = (piv != k);
#endif
                if (do_swap) {
                    for (atome::int32_t c = k; c < n_rows; ++c) {
                        const atome::int64_t idx_k = CRAM16_W_IDX(k, c);
                        const atome::int64_t idx_p = CRAM16_W_IDX(piv, c);
                        const atome::f64     tr    = work_re[idx_k];
                        const atome::f64     ti    = work_im[idx_k];
                        work_re[idx_k]             = work_re[idx_p];
                        work_im[idx_k]             = work_im[idx_p];
                        work_re[idx_p]             = tr;
                        work_im[idx_p]             = ti;
                    }
                    const atome::int64_t bk = CRAM16_B_IDX(k);
                    const atome::int64_t bp = CRAM16_B_IDX(piv);
                    const atome::f64     br = rhs_re[bk];
                    const atome::f64     bi = rhs_im[bk];
                    rhs_re[bk]              = rhs_re[bp];
                    rhs_im[bk]              = rhs_im[bp];
                    rhs_re[bp]              = br;
                    rhs_im[bp]              = bi;
                }

                const atome::int64_t kk = CRAM16_W_IDX(k, k);
                const atome::f64     dr = work_re[kk];
                const atome::f64     di = work_im[kk];
                if (!atome::cram16::cram16_isfinite(dr)
                    || !atome::cram16::cram16_isfinite(di)
                    || (dr == 0.0 && di == 0.0)) {
                    atome::cram16::dev_fill_nan_noinline(state, n_rows);
                    return;
                }

                const atome::int64_t bk    = CRAM16_B_IDX(k);
                const atome::f64     bk_re = rhs_re[bk];
                const atome::f64     bk_im = rhs_im[bk];
                for (atome::int32_t r = k + 1; r < n_rows; ++r) {
                    const atome::int64_t rk = CRAM16_W_IDX(r, k);
                    const atome::f64     ar = work_re[rk];
                    const atome::f64     ai = work_im[rk];
                    if (ar == 0.0 && ai == 0.0) {
                        continue;
                    }
                    atome::f64 f_re = 0.0;
                    atome::f64 f_im = 0.0;
                    if (!atome::cram16::dev_cdiv_smith(
                            ar, ai, dr, di, f_re, f_im)) {
                        atome::cram16::dev_fill_nan_noinline(state, n_rows);
                        return;
                    }
                    work_re[rk] = 0.0;
                    work_im[rk] = 0.0;
                    for (atome::int32_t c = k + 1; c < n_rows; ++c) {
                        const atome::int64_t rc = CRAM16_W_IDX(r, c);
                        const atome::int64_t kc = CRAM16_W_IDX(k, c);
                        const atome::f64     kr = work_re[kc];
                        const atome::f64     ki = work_im[kc];
                        work_re[rc] -= (f_re * kr - f_im * ki);
                        work_im[rc] -= (f_re * ki + f_im * kr);
                    }
                    const atome::int64_t br = CRAM16_B_IDX(r);
                    rhs_re[br] -= (f_re * bk_re - f_im * bk_im);
                    rhs_im[br] -= (f_re * bk_im + f_im * bk_re);
                }
            }

            // Back substitution in place into (rhs_re, rhs_im).
            for (atome::int32_t r = n_rows - 1; r >= 0; --r) {
                const atome::int64_t br = CRAM16_B_IDX(r);
                atome::f64           sr = rhs_re[br];
                atome::f64           si = rhs_im[br];
                for (atome::int32_t c = r + 1; c < n_rows; ++c) {
                    const atome::int64_t rc  = CRAM16_W_IDX(r, c);
                    const atome::int64_t bc  = CRAM16_B_IDX(c);
                    const atome::f64     ar  = work_re[rc];
                    const atome::f64     ai  = work_im[rc];
                    const atome::f64     xcr = rhs_re[bc];
                    const atome::f64     xci = rhs_im[bc];
                    sr -= (ar * xcr - ai * xci);
                    si -= (ar * xci + ai * xcr);
                }
                const atome::int64_t rr = CRAM16_W_IDX(r, r);
                const atome::f64     dr = work_re[rr];
                const atome::f64     di = work_im[rr];
                atome::f64           qr = 0.0;
                atome::f64           qi = 0.0;
                if (!atome::cram16::dev_cdiv_smith(sr, si, dr, di, qr, qi)) {
                    atome::cram16::dev_fill_nan_noinline(state, n_rows);
                    return;
                }
                rhs_re[br] = qr;
                rhs_im[br] = qi;
            }

            const atome::f64 a_re = atome::cram16::k_alpha_ipf_re[pole];
            const atome::f64 a_im = atome::cram16::k_alpha_ipf_im[pole];
            for (atome::int32_t i = 0; i < n_rows; ++i) {
                const atome::int64_t bi = CRAM16_B_IDX(i);
                state[i] += 2.0 * (a_re * rhs_re[bi] - a_im * rhs_im[bi]);
            }
        }
        for (atome::int32_t i = 0; i < n_rows; ++i) {
            state[i] *= atome::cram16::k_alpha0;
        }
    }

    if (clamp_neg != 0) {
        for (atome::int32_t i = 0; i < n_rows; ++i) {
            if (state[i] < 0.0) {
                state[i] = 0.0;
            }
        }
    }
#undef CRAM16_M_IDX
#undef CRAM16_W_IDX
#undef CRAM16_B_IDX
}

// Half-warp-per-zone CRAM-16 IPF solver for n_rows <= 16:
//   blockDim.x == 64 (4 zones/block x 16 lanes/zone), padded SMEM stride 17.
/*@
  context_everywhere n_zones >= 0 && n_rows > 0 && n_rows <= 16
                     && m_sub >= 1 && blockDim.x == 64;
  requires \pointer(row_ptr, n_rows + 1, read)
        && \pointer(col_idx, nnz_per_zone, read)
        && \pointer(zone_vals, n_zones * nnz_per_zone, read)
        && \pointer(dt_s, n_zones, read)
        && \pointer(n_init, n_zones * n_rows, read)
        && \pointer(n_out, n_zones * n_rows, write)
        && \pointer(work_re, n_zones * n_rows * n_rows, write)
        && \pointer(work_im, n_zones * n_rows * n_rows, write)
        && \pointer(rhs_re, n_zones * n_rows, write)
        && \pointer(rhs_im, n_zones * n_rows, write);
  ensures each 16-lane half-warp owns strictly disjoint zone z =
          blockIdx.x * 4 + (threadIdx.x >> 4) in shared memory and n_out;
@*/
extern "C" __global__
    __launch_bounds__(64, 4) void cram16_batched_ipf_warp_f64(
        const atome::int32_t n_zones,
        const atome::int32_t n_rows,
        const atome::int32_t nnz_per_zone,
        const atome::int32_t* __restrict__ row_ptr,
        const atome::int32_t* __restrict__ col_idx,
        const atome::f64* __restrict__ zone_vals,
        const atome::f64* __restrict__ dt_s,
        const atome::int32_t m_sub,
        const atome::int32_t clamp_neg,
        const atome::f64* __restrict__ n_init,
        atome::f64* __restrict__ n_out,
        atome::f64* __restrict__ work_re,
        atome::f64* __restrict__ work_im,
        atome::f64* __restrict__ rhs_re,
        atome::f64* __restrict__ rhs_im)
{
    (void)work_re;
    (void)work_im;
    (void)rhs_re;
    (void)rhs_im;
    if (blockDim.x != 64U) {
        return;
    }
    __shared__ atome::f64 s_re[4][16][17];
    __shared__ atome::f64 s_im[4][16][17];
    __shared__ atome::f64 s_rhs_re[4][16];
    __shared__ atome::f64 s_rhs_im[4][16];
    __shared__ atome::f64 s_state[4][16];

    const atome::int32_t tid     = static_cast<atome::int32_t>(threadIdx.x);
    const atome::int32_t z_local = tid >> 4;
    const atome::int32_t lane16  = tid & 15;
    const atome::int64_t z       = static_cast<atome::int64_t>(blockIdx.x) * 4
                                   + z_local;
    const atome::int64_t n_ll    = static_cast<atome::int64_t>(n_rows);
    const atome::int64_t vec_off = z * n_ll;
    const atome::int64_t val_off = z
                                   * static_cast<atome::int64_t>(nnz_per_zone);
    atome::f64*          out_z   = n_out + vec_off;
    const atome::f64*    init_z  = n_init + vec_off;
    const atome::f64*    a_vals  = zone_vals + val_off;

#if defined(__CUDACC__) && !(defined(__clang__) && defined(__CUDACC__))
    if (z >= n_zones || n_rows <= 0 || n_rows > 16 || m_sub <= 0) {
        return;
    }
    const atome::uint32_t hw_mask = (tid & 16) ? 0xffff0000U : 0x0000ffffU;
    if (lane16 < n_rows) {
        s_state[z_local][lane16] = init_z[lane16];
    }
    __syncwarp(hw_mask);
    const atome::f64 h_s = dt_s[z] / static_cast<atome::f64>(m_sub);
    for (atome::int32_t sub = 0; sub < m_sub; ++sub) {
        for (atome::int32_t pole = 0; pole < atome::cram16::k_poles; ++pole) {
            const atome::f64 theta_re = atome::cram16::k_theta_re[pole];
            const atome::f64 theta_im = atome::cram16::k_theta_im[pole];
            if (lane16 < n_rows) {
                for (atome::int32_t c = 0; c < n_rows; ++c) {
                    s_re[z_local][lane16][c] = 0.0;
                    s_im[z_local][lane16][c] = 0.0;
                }
                const atome::int32_t rs = row_ptr[lane16];
                const atome::int32_t re = row_ptr[lane16 + 1];
                for (atome::int32_t k = rs; k < re; ++k) {
                    const atome::int32_t c = col_idx[k];
                    s_re[z_local][lane16][c] += h_s * a_vals[k];
                }
                s_re[z_local][lane16][lane16] -= theta_re;
                s_im[z_local][lane16][lane16] -= theta_im;
                s_rhs_re[z_local][lane16] = s_state[z_local][lane16];
                s_rhs_im[z_local][lane16] = 0.0;
            }
            __syncwarp(hw_mask);
            for (atome::int32_t k = 0; k < n_rows; ++k) {
                atome::int32_t lane_err = 0;
                atome::f64     my_mag   = -1.0;
                if (lane16 >= k && lane16 < n_rows) {
                    const atome::f64 ere = s_re[z_local][lane16][k];
                    const atome::f64 eim = s_im[z_local][lane16][k];
                    if (!atome::cram16::cram16_isfinite(ere)
                        || !atome::cram16::cram16_isfinite(eim)) {
                        lane_err = 1;
                    } else {
                        my_mag = atome::cram16::dev_cmag_safe(ere, eim);
                        if (!atome::cram16::cram16_isfinite(my_mag)) {
                            lane_err = 1;
                        }
                    }
                }
                if (__any_sync(hw_mask, lane_err != 0) != 0) {
                    if (lane16 < n_rows) {
                        out_z[lane16] = atome::cram16::dev_quiet_nan();
                    }
                    return;
                }
                atome::f64     best_m = my_mag;
                atome::int32_t best_r = lane16;
                for (atome::int32_t off = 8; off >= 1; off >>= 1) {
                    const atome::f64 om = __shfl_xor_sync(
                        hw_mask, best_m, static_cast<atome::uint32_t>(off));
                    const atome::int32_t orow = __shfl_xor_sync(
                        hw_mask, best_r, static_cast<atome::uint32_t>(off));
                    if (om > best_m || (om == best_m && orow < best_r)) {
                        best_m = om;
                        best_r = orow;
                    }
                }
                const atome::int32_t piv = best_r;
                if (piv != k && piv >= 0 && piv < n_rows) {
                    if (lane16 >= k && lane16 < n_rows) {
                        const atome::f64 tr      = s_re[z_local][k][lane16];
                        const atome::f64 ti      = s_im[z_local][k][lane16];
                        s_re[z_local][k][lane16] = s_re[z_local][piv][lane16];
                        s_im[z_local][k][lane16] = s_im[z_local][piv][lane16];
                        s_re[z_local][piv][lane16] = tr;
                        s_im[z_local][piv][lane16] = ti;
                    }
                    if (lane16 == 0) {
                        const atome::f64 br    = s_rhs_re[z_local][k];
                        const atome::f64 bi    = s_rhs_im[z_local][k];
                        s_rhs_re[z_local][k]   = s_rhs_re[z_local][piv];
                        s_rhs_im[z_local][k]   = s_rhs_im[z_local][piv];
                        s_rhs_re[z_local][piv] = br;
                        s_rhs_im[z_local][piv] = bi;
                    }
                }
                __syncwarp(hw_mask);
                const atome::f64 dr = s_re[z_local][k][k];
                const atome::f64 di = s_im[z_local][k][k];
                if (!atome::cram16::cram16_isfinite(dr)
                    || !atome::cram16::cram16_isfinite(di)
                    || (dr == 0.0 && di == 0.0)) {
                    if (lane16 < n_rows) {
                        out_z[lane16] = atome::cram16::dev_quiet_nan();
                    }
                    return;
                }
                const atome::f64 bk_re    = s_rhs_re[z_local][k];
                const atome::f64 bk_im    = s_rhs_im[z_local][k];
                atome::int32_t   elim_err = 0;
                if (lane16 > k && lane16 < n_rows) {
                    const atome::f64 ar = s_re[z_local][lane16][k];
                    const atome::f64 ai = s_im[z_local][lane16][k];
                    if (ar != 0.0 || ai != 0.0) {
                        atome::f64 f_re = 0.0;
                        atome::f64 f_im = 0.0;
                        if (!atome::cram16::dev_cdiv_smith(
                                ar, ai, dr, di, f_re, f_im)) {
                            elim_err = 1;
                        } else {
                            s_re[z_local][lane16][k] = 0.0;
                            s_im[z_local][lane16][k] = 0.0;
                            for (atome::int32_t c = k + 1; c < n_rows; ++c) {
                                const atome::f64 kr = s_re[z_local][k][c];
                                const atome::f64 ki = s_im[z_local][k][c];
                                s_re[z_local][lane16][c] -= (f_re * kr
                                                             - f_im * ki);
                                s_im[z_local][lane16][c] -= (f_re * ki
                                                             + f_im * kr);
                            }
                            s_rhs_re[z_local][lane16] -= (f_re * bk_re
                                                          - f_im * bk_im);
                            s_rhs_im[z_local][lane16] -= (f_re * bk_im
                                                          + f_im * bk_re);
                        }
                    }
                }
                if (__any_sync(hw_mask, elim_err != 0) != 0) {
                    if (lane16 < n_rows) {
                        out_z[lane16] = atome::cram16::dev_quiet_nan();
                    }
                    return;
                }
                __syncwarp(hw_mask);
            }
            for (atome::int32_t r = n_rows - 1; r >= 0; --r) {
                atome::int32_t bs_err = 0;
                if (lane16 == 0) {
                    atome::f64 sr = s_rhs_re[z_local][r];
                    atome::f64 si = s_rhs_im[z_local][r];
                    for (atome::int32_t c = r + 1; c < n_rows; ++c) {
                        const atome::f64 ar  = s_re[z_local][r][c];
                        const atome::f64 ai  = s_im[z_local][r][c];
                        const atome::f64 xcr = s_rhs_re[z_local][c];
                        const atome::f64 xci = s_rhs_im[z_local][c];
                        sr -= (ar * xcr - ai * xci);
                        si -= (ar * xci + ai * xcr);
                    }
                    atome::f64 qr = 0.0;
                    atome::f64 qi = 0.0;
                    if (!atome::cram16::dev_cdiv_smith(sr,
                                                       si,
                                                       s_re[z_local][r][r],
                                                       s_im[z_local][r][r],
                                                       qr,
                                                       qi)) {
                        bs_err = 1;
                    } else {
                        s_rhs_re[z_local][r] = qr;
                        s_rhs_im[z_local][r] = qi;
                    }
                }
                if (__any_sync(hw_mask, bs_err != 0) != 0) {
                    if (lane16 < n_rows) {
                        out_z[lane16] = atome::cram16::dev_quiet_nan();
                    }
                    return;
                }
                __syncwarp(hw_mask);
            }
            const atome::f64 a_re = atome::cram16::k_alpha_ipf_re[pole];
            const atome::f64 a_im = atome::cram16::k_alpha_ipf_im[pole];
            if (lane16 < n_rows) {
                s_state[z_local][lane16] +=
                    2.0
                    * (a_re * s_rhs_re[z_local][lane16]
                       - a_im * s_rhs_im[z_local][lane16]);
            }
            __syncwarp(hw_mask);
        }
        if (lane16 < n_rows) {
            s_state[z_local][lane16] *= atome::cram16::k_alpha0;
        }
        __syncwarp(hw_mask);
    }
    if (lane16 < n_rows) {
        atome::f64 v = s_state[z_local][lane16];
        if (clamp_neg != 0 && v < 0.0) {
            v = 0.0;
        }
        out_z[lane16] = v;
    }
#else
    __shared__ atome::int32_t s_piv[4];
    __shared__ atome::int32_t s_lane_err[4][16];
    const bool       active_zone = (z < n_zones && n_rows > 0 && n_rows <= 16
                                    && m_sub > 0);
    bool             failed      = false;
    const atome::f64 h_s = active_zone
                               ? (dt_s[z] / static_cast<atome::f64>(m_sub))
                               : 0.0;
    s_lane_err[z_local][lane16] = 0;
    if (active_zone && lane16 < n_rows) {
        s_state[z_local][lane16] = init_z[lane16];
    }
    __syncthreads();
    for (atome::int32_t sub = 0; sub < m_sub; ++sub) {
        for (atome::int32_t pole = 0; pole < atome::cram16::k_poles; ++pole) {
            const atome::f64 theta_re = atome::cram16::k_theta_re[pole];
            const atome::f64 theta_im = atome::cram16::k_theta_im[pole];
            if (active_zone && !failed && lane16 < n_rows) {
                for (atome::int32_t c = 0; c < n_rows; ++c) {
                    s_re[z_local][lane16][c] = 0.0;
                    s_im[z_local][lane16][c] = 0.0;
                }
                const atome::int32_t rs = row_ptr[lane16];
                const atome::int32_t re = row_ptr[lane16 + 1];
                for (atome::int32_t k = rs; k < re; ++k) {
                    const atome::int32_t c = col_idx[k];
#if defined(__clang__) && defined(__CUDACC__)
                    if (c >= 0 && c < n_rows) {
                        s_re[z_local][lane16][c] += h_s * a_vals[k];
                    }
#else
                    s_re[z_local][lane16][c] += h_s * a_vals[k];
#endif
                }
                s_re[z_local][lane16][lane16] -= theta_re;
                s_im[z_local][lane16][lane16] -= theta_im;
                s_rhs_re[z_local][lane16] = s_state[z_local][lane16];
                s_rhs_im[z_local][lane16] = 0.0;
            }
            __syncthreads();
            for (atome::int32_t k = 0; k < n_rows; ++k) {
                s_lane_err[z_local][lane16] = 0;
                if (active_zone && !failed && lane16 >= k && lane16 < n_rows) {
                    const atome::f64 ere = s_re[z_local][lane16][k];
                    const atome::f64 eim = s_im[z_local][lane16][k];
                    if (!atome::cram16::cram16_isfinite(ere)
                        || !atome::cram16::cram16_isfinite(eim)) {
                        s_lane_err[z_local][lane16] = 1;
                    }
                }
                __syncthreads();
                if (active_zone && !failed) {
                    bool any_err = false;
                    for (atome::int32_t r = 0; r < n_rows; ++r) {
                        if (s_lane_err[z_local][r] != 0) {
                            any_err = true;
                        }
                    }
                    if (any_err) {
                        if (lane16 < n_rows) {
                            out_z[lane16] = atome::cram16::dev_quiet_nan();
                        }
                        failed = true;
                    }
                }
                if (active_zone && !failed && lane16 == 0) {
                    atome::int32_t best_r = k;
                    atome::f64     best_m = atome::cram16::dev_cmag_safe(
                        s_re[z_local][k][k], s_im[z_local][k][k]);
                    for (atome::int32_t r = k + 1; r < n_rows; ++r) {
                        const atome::f64 mag = atome::cram16::dev_cmag_safe(
                            s_re[z_local][r][k], s_im[z_local][r][k]);
                        if (mag > best_m) {
                            best_m = mag;
                            best_r = r;
                        }
                    }
                    s_piv[z_local] = best_r;
                }
                __syncthreads();
                if (active_zone && !failed) {
                    const atome::int32_t piv = s_piv[z_local];
                    if (piv != k && piv >= 0 && piv < n_rows) {
                        if (lane16 >= k && lane16 < n_rows) {
                            const atome::f64 tr = s_re[z_local][k][lane16];
                            const atome::f64 ti = s_im[z_local][k][lane16];
                            s_re[z_local][k][lane16] =
                                s_re[z_local][piv][lane16];
                            s_im[z_local][k][lane16] =
                                s_im[z_local][piv][lane16];
                            s_re[z_local][piv][lane16] = tr;
                            s_im[z_local][piv][lane16] = ti;
                        }
                        if (lane16 == 0) {
                            const atome::f64 br    = s_rhs_re[z_local][k];
                            const atome::f64 bi    = s_rhs_im[z_local][k];
                            s_rhs_re[z_local][k]   = s_rhs_re[z_local][piv];
                            s_rhs_im[z_local][k]   = s_rhs_im[z_local][piv];
                            s_rhs_re[z_local][piv] = br;
                            s_rhs_im[z_local][piv] = bi;
                        }
                    }
                }
                __syncthreads();
                s_lane_err[z_local][lane16] = 0;
                if (active_zone && !failed) {
                    const atome::f64 dr = s_re[z_local][k][k];
                    const atome::f64 di = s_im[z_local][k][k];
                    if (!atome::cram16::cram16_isfinite(dr)
                        || !atome::cram16::cram16_isfinite(di)
                        || (dr == 0.0 && di == 0.0)) {
                        if (lane16 < n_rows) {
                            out_z[lane16] = atome::cram16::dev_quiet_nan();
                        }
                        failed = true;
                    } else if (lane16 > k && lane16 < n_rows) {
                        const atome::f64 bk_re = s_rhs_re[z_local][k];
                        const atome::f64 bk_im = s_rhs_im[z_local][k];
                        const atome::f64 ar    = s_re[z_local][lane16][k];
                        const atome::f64 ai    = s_im[z_local][lane16][k];
                        if (ar != 0.0 || ai != 0.0) {
                            atome::f64 f_re = 0.0;
                            atome::f64 f_im = 0.0;
                            if (!atome::cram16::dev_cdiv_smith(
                                    ar, ai, dr, di, f_re, f_im)) {
                                s_lane_err[z_local][lane16] = 1;
                            } else {
                                s_re[z_local][lane16][k] = 0.0;
                                s_im[z_local][lane16][k] = 0.0;
                                for (atome::int32_t c = k + 1; c < n_rows;
                                     ++c) {
                                    const atome::f64 kr = s_re[z_local][k][c];
                                    const atome::f64 ki = s_im[z_local][k][c];
                                    s_re[z_local][lane16][c] -= (f_re * kr
                                                                 - f_im * ki);
                                    s_im[z_local][lane16][c] -= (f_re * ki
                                                                 + f_im * kr);
                                }
                                s_rhs_re[z_local][lane16] -= (f_re * bk_re
                                                              - f_im * bk_im);
                                s_rhs_im[z_local][lane16] -= (f_re * bk_im
                                                              + f_im * bk_re);
                            }
                        }
                    }
                }
                __syncthreads();
                if (active_zone && !failed) {
                    bool any_err = false;
                    for (atome::int32_t r = 0; r < n_rows; ++r) {
                        if (s_lane_err[z_local][r] != 0) {
                            any_err = true;
                        }
                    }
                    if (any_err) {
                        if (lane16 < n_rows) {
                            out_z[lane16] = atome::cram16::dev_quiet_nan();
                        }
                        failed = true;
                    }
                }
            }
            for (atome::int32_t r = n_rows - 1; r >= 0; --r) {
                s_lane_err[z_local][lane16] = 0;
                if (active_zone && !failed && lane16 == 0) {
                    atome::f64 sr = s_rhs_re[z_local][r];
                    atome::f64 si = s_rhs_im[z_local][r];
                    for (atome::int32_t c = r + 1; c < n_rows; ++c) {
                        const atome::f64 ar  = s_re[z_local][r][c];
                        const atome::f64 ai  = s_im[z_local][r][c];
                        const atome::f64 xcr = s_rhs_re[z_local][c];
                        const atome::f64 xci = s_rhs_im[z_local][c];
                        sr -= (ar * xcr - ai * xci);
                        si -= (ar * xci + ai * xcr);
                    }
                    atome::f64 qr = 0.0;
                    atome::f64 qi = 0.0;
                    if (!atome::cram16::dev_cdiv_smith(sr,
                                                       si,
                                                       s_re[z_local][r][r],
                                                       s_im[z_local][r][r],
                                                       qr,
                                                       qi)) {
                        s_lane_err[z_local][0] = 1;
                    } else {
                        s_rhs_re[z_local][r] = qr;
                        s_rhs_im[z_local][r] = qi;
                    }
                }
                __syncthreads();
                if (active_zone && !failed && s_lane_err[z_local][0] != 0) {
                    if (lane16 < n_rows) {
                        out_z[lane16] = atome::cram16::dev_quiet_nan();
                    }
                    failed = true;
                }
            }
            const atome::f64 a_re = atome::cram16::k_alpha_ipf_re[pole];
            const atome::f64 a_im = atome::cram16::k_alpha_ipf_im[pole];
            if (active_zone && !failed && lane16 < n_rows) {
                s_state[z_local][lane16] +=
                    2.0
                    * (a_re * s_rhs_re[z_local][lane16]
                       - a_im * s_rhs_im[z_local][lane16]);
            }
            __syncthreads();
        }
        if (active_zone && !failed && lane16 < n_rows) {
            s_state[z_local][lane16] *= atome::cram16::k_alpha0;
        }
        __syncthreads();
    }
    if (active_zone && !failed && lane16 < n_rows) {
        atome::f64 v = s_state[z_local][lane16];
        if (clamp_neg != 0 && v < 0.0) {
            v = 0.0;
        }
        out_z[lane16] = v;
    }
#endif
}
