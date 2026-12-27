// SPDX-License-Identifier: MIT
// Header-free CUDA C++20 volumetric Euclidean ray-tracer for 3D nuclear
// reactor cutaways and live Monte Carlo neutron cascade visualization.
// Supports two scenes:
//   scene_id == 0: Superphenix 919-SA 120-deg cutaway + 24 B4C control rods
//   scene_id == 1: PWR 17x17 underwater Cherenkov fuel assembly + RCCA rods


// - type aliases section                                                  - //

#ifndef ATOME_REACTOR_RT_TYPES_DEFINED
#define ATOME_REACTOR_RT_TYPES_DEFINED
namespace atome_reactor {

using uint8_t  = unsigned char;
using uint32_t = unsigned int;
using int32_t  = int;
using int64_t  = long long;
using uint64_t = unsigned long long;
using f64      = double;

}  // namespace atome_reactor
#endif


// - math helpers section                                                  - //

namespace atome_reactor {

inline constexpr f64 k_pi           = 3.14159265358979323846;
inline constexpr f64 k_two_pi       = 6.28318530717958647692;
inline constexpr f64 k_sqrt3        = 1.73205080756887729353;
inline constexpr f64 k_cutaway_half = 1.04719755119659763109;
inline constexpr f64 k_hex_pitch    = 0.185;
inline constexpr f64 k_core_half_h  = 0.55;
inline constexpr f64 k_tot_half_h   = 0.92;
inline constexpr uint32_t k_ok      = 0U;

inline constexpr uint64_t k_sm_golden   = 0x9E3779B97F4A7C15ULL;
inline constexpr uint64_t k_sm_mix1     = 0xBF58476D1CE4E5B9ULL;
inline constexpr uint64_t k_sm_mix2     = 0x94D049BB133111EBULL;
inline constexpr uint64_t k_f64_one_bit = 0x3FF0000000000000ULL;

__device__ __forceinline__ f64 rt_clamp(const f64 x, const f64 lo,
                                        const f64 hi)
{
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

__device__ __forceinline__ f64 rt_max(const f64 a, const f64 b)
{
    return (a > b) ? a : b;
}

__device__ __forceinline__ f64 rt_min(const f64 a, const f64 b)
{
    return (a < b) ? a : b;
}

__device__ __forceinline__ f64 rt_abs(const f64 x)
{
    return (x < 0.0) ? -x : x;
}

__device__ __forceinline__ f64 rt_floor(const f64 x)
{
    return floor(x);
}

__device__ __forceinline__ f64 rt_sqrt(const f64 x)
{
    return sqrt(rt_max(x, 0.0));
}

__device__ __forceinline__ f64 rt_exp(const f64 x)
{
    return exp(x);
}

__device__ __forceinline__ f64 rt_pow(const f64 b, const f64 e)
{
    return pow(rt_max(b, 0.0), e);
}

__device__ __forceinline__ f64 rt_atan2(const f64 y, const f64 x)
{
    return atan2(y, x);
}

__device__ __forceinline__ uint64_t sm_mix(uint64_t z)
{
    z = (z ^ (z >> 30U)) * k_sm_mix1;
    z = (z ^ (z >> 27U)) * k_sm_mix2;
    return z ^ (z >> 31U);
}

__device__ __forceinline__ f64 sm_next_f64(const uint64_t origin,
                                           uint64_t&      ctr)
{
    const uint64_t nc    = ctr + 1ULL;
    const uint64_t word  = sm_mix(origin + nc * k_sm_golden);
    const uint64_t bits  = k_f64_one_bit | (word >> 12U);
    ctr                  = nc;
    const f64      val   = __longlong_as_double(static_cast<int64_t>(bits));
    return val - 1.0;
}

__device__ __forceinline__ f64 dot3(const f64 ax, const f64 ay, const f64 az,
                                    const f64 bx, const f64 by, const f64 bz)
{
    return ax * bx + ay * by + az * bz;
}

__device__ __forceinline__ f64 smoothstep(const f64 e0, const f64 e1,
                                          const f64 x)
{
    const f64 t = rt_clamp((x - e0) / (e1 - e0), 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

// Smooth unclamped Planckian radiator (normalized blackbody chroma for T [K]).
__device__ __forceinline__ void planck_rgb(const f64 temp_k, const f64 gain,
                                           f64& r, f64& g, f64& b)
{
    const f64 t = rt_clamp(temp_k, 500.0, 6500.0);
    const f64 cr = 1.0 / (rt_exp(22136.0 / t) - 1.0);
    const f64 cg = 1.0 / (rt_exp(26645.0 / t) - 1.0);
    const f64 cb = 1.0 / (rt_exp(31974.0 / t) - 1.0);
    const f64 ref = 1.0 / (rt_exp(22136.0 / 2600.0) - 1.0);
    const f64 s = gain / rt_max(ref, 1.0e-30);
    r = cr * s * 1.18;
    g = cg * s * 1.48;
    b = cb * s * 1.95;
}

// Exact cube-rounded axial hex coordinate `(q, r)` and ring index.
__device__ __forceinline__ void spx_hex_locate(const f64 x, const f64 y,
                                               int32_t& q_out,
                                               int32_t& r_out,
                                               int32_t& ring_out,
                                               f64&     dx_out,
                                               f64&     dy_out)
{
    const f64 fq = (x - y / k_sqrt3) / k_hex_pitch;
    const f64 fr = (2.0 * y / k_sqrt3) / k_hex_pitch;
    const f64 fs = -fq - fr;
    f64 rq = rt_floor(fq + 0.5);
    f64 rr = rt_floor(fr + 0.5);
    f64 rs = rt_floor(fs + 0.5);
    const f64 dq = rt_abs(rq - fq);
    const f64 dr = rt_abs(rr - fr);
    const f64 ds = rt_abs(rs - fs);
    if (dq > dr && dq > ds) {
        rq = -rr - rs;
    } else if (dr > ds) {
        rr = -rq - rs;
    }
    q_out = static_cast<int32_t>(rq);
    r_out = static_cast<int32_t>(rr);
    const int32_t aq = (q_out < 0) ? -q_out : q_out;
    const int32_t ar = (r_out < 0) ? -r_out : r_out;
    const int32_t as = ((q_out + r_out) < 0) ? -(q_out + r_out) : (q_out + r_out);
    int32_t ring = aq;
    if (ar > ring) {
        ring = ar;
    }
    if (as > ring) {
        ring = as;
    }
    ring_out = ring;
    const f64 cx = k_hex_pitch * (rq + 0.5 * rr);
    const f64 cy = k_hex_pitch * (0.5 * k_sqrt3 * rr);
    dx_out = x - cx;
    dy_out = y - cy;
}

__device__ __forceinline__ bool spx_is_rod(const int32_t q, const int32_t r,
                                           const int32_t ring)
{
    const int32_t aq = (q < 0) ? -q : q;
    const int32_t ar = (r < 0) ? -r : r;
    if (ring == 2 && (q == 2 || q == -2 || r == 2)
        && (q == 0 || r == 0 || q + r == 0)) {
        return true;
    }
    if (ring == 4
        && ((q == 0 && ar == 4) || (r == 0 && aq == 4)
            || (q + r == 0 && aq == 4))) {
        return true;
    }
    if (ring == 8
        && ((q == 0 && ar == 8) || (r == 0 && aq == 8)
            || (q + r == 0 && aq == 8) || (q == 4 && r == 4)
            || (q == -4 && r == -4) || (q == 4 && r == -8)
            || (q == -4 && r == 8) || (q == 8 && r == -4)
            || (q == -8 && r == 4))) {
        return true;
    }
    return false;
}

__device__ __forceinline__ bool pwr_is_guide(const int32_t ix,
                                             const int32_t iy)
{
    if (ix == 8 && iy == 8) {
        return true;
    }
    const int32_t dx = (ix > 8) ? (ix - 8) : (8 - ix);
    const int32_t dy = (iy > 8) ? (iy - 8) : (8 - iy);
    return (dx == 0 && (dy == 3 || dy == 6))
           || (dy == 0 && (dx == 3 || dx == 6))
           || (dx == 3 && (dy == 3 || dy == 6))
           || (dx == 6 && dy == 3)
           || (dx == 5 && dy == 5);
}

// Minimum distance squared from point `p` to segment `[a, b]`.
__device__ __forceinline__ f64 seg_dist2(const f64 px, const f64 py,
                                         const f64 pz, const f64 ax,
                                         const f64 ay, const f64 az,
                                         const f64 bx, const f64 by,
                                         const f64 bz)
{
    const f64 vx = bx - ax;
    const f64 vy = by - ay;
    const f64 vz = bz - az;
    const f64 wx = px - ax;
    const f64 wy = py - ay;
    const f64 wz = pz - az;
    const f64 vv = dot3(vx, vy, vz, vx, vy, vz);
    const f64 t  = (vv > 1.0e-18) ? rt_clamp(dot3(wx, wy, wz, vx, vy, vz) / vv,
                                             0.0, 1.0)
                                  : 0.0;
    const f64 dx = wx - t * vx;
    const f64 dy = wy - t * vy;
    const f64 dz = wz - t * vz;
    return dot3(dx, dy, dz, dx, dy, dz);
}

// Minimum distance squared from ray `o + t*d` (`t in [t_min, t_max]`) to
// segment `[a, b]` for crisp volumetric MC neutron tracklet rendering.
__device__ __forceinline__ f64 ray_seg_dist2(
    const f64 ox, const f64 oy, const f64 oz, const f64 dx, const f64 dy,
    const f64 dz, const f64 t_min, const f64 t_max, const f64 ax, const f64 ay,
    const f64 az, const f64 bx, const f64 by, const f64 bz, f64& s_out)
{
    const f64 ux = bx - ax;
    const f64 uy = by - ay;
    const f64 uz = bz - az;
    const f64 wx = ox - ax;
    const f64 wy = oy - ay;
    const f64 wz = oz - az;
    const f64 a  = dot3(dx, dy, dz, dx, dy, dz);
    const f64 b  = dot3(dx, dy, dz, ux, uy, uz);
    const f64 c  = dot3(ux, uy, uz, ux, uy, uz);
    const f64 d  = dot3(dx, dy, dz, wx, wy, wz);
    const f64 e  = dot3(ux, uy, uz, wx, wy, wz);
    const f64 den = a * c - b * b;
    f64 tc = t_min;
    f64 sc = 0.0;
    if (den > 1.0e-12) {
        tc = rt_clamp((b * e - c * d) / den, t_min, t_max);
        sc = rt_clamp((b * tc + e) / rt_max(c, 1.0e-12), 0.0, 1.0);
        tc = rt_clamp((b * sc - d) / rt_max(a, 1.0e-12), t_min, t_max);
    } else {
        sc = rt_clamp((b * t_min + e) / rt_max(c, 1.0e-12), 0.0, 1.0);
        tc = rt_clamp((b * sc - d) / rt_max(a, 1.0e-12), t_min, t_max);
    }
    const f64 rx = (ox + tc * dx) - (ax + sc * ux);
    const f64 ry = (oy + tc * dy) - (ay + sc * uy);
    const f64 rz = (oz + tc * dz) - (az + sc * uz);
    s_out = sc;
    return dot3(rx, ry, rz, rx, ry, rz);
}

__device__ __forceinline__ f64 spx_rod_depression(const f64 x, const f64 y,
                                                  const f64 z,
                                                  const f64 rod_ins)
{
    const f64 rod_bot = k_core_half_h - rod_ins * (2.0 * k_core_half_h);
    if (z < rod_bot - 0.14) {
        return 1.0;
    }
    const f64 z_fac = smoothstep(rod_bot - 0.14, rod_bot + 0.08, z);
    int32_t q = 0, r = 0, ring = 0;
    f64 dx = 0.0, dy = 0.0;
    spx_hex_locate(x, y, q, r, ring, dx, dy);
    f64 dep = 1.0;
    if (spx_is_rod(q, r, ring)) {
        const f64 d2 = dx * dx + dy * dy;
        dep = rt_min(dep, 1.0 - 0.86 * z_fac * rt_exp(-d2 / 0.045));
    } else {
        dep = 1.0 - 0.10 * z_fac * rod_ins;
    }
    return dep;
}

__device__ __forceinline__ f64 spx_hex_sdf(const f64 dx, const f64 dy,
                                           const f64 apothem)
{
    const f64 px = rt_abs(dx);
    const f64 py = rt_abs(dy);
    const f64 d1 = py;
    const f64 d2 = 0.5 * py + 0.8660254037844386 * px;
    return rt_max(d1, d2) - apothem;
}

// Evaluates SDF and material ID for Superphenix 919-SA 120-deg cutaway.
// mat: 0=empty, 1=MOX fuel pin, 2=hex steel wrapper, 3=B4C rod/shaft,
//      4=barrel/diagrid steel, 5=radial/axial blanket, 6=reflector steel.
__device__ __forceinline__ f64 spx_sdf(const f64 x, const f64 y, const f64 z,
                                       const f64 rod_ins, int32_t& mat,
                                       f64& temp_k, f64& glow)
{
    mat    = 0;
    temp_k = 700.0;
    glow   = 0.0;

    const f64 r_cyl = rt_sqrt(x * x + y * y);
    // Exact Lipschitz-1 signed distance outside the front 120-deg cutaway wedge.
    const f64 d_cut_out = rt_max(0.5 * rt_abs(y)
                                     - 0.8660254037844386 * x,
                                 -x);

    // Lower steel diagrid support plate (full 360-deg base for grounding).
    const f64 d_diag = rt_max(r_cyl - 3.38, rt_abs(z + 1.06) - 0.13);
    f64 best = d_diag;
    if (best < 0.05) {
        mat = 4;
    }

    // Outer steel core barrel + flange rings sliced with exact CSG.
    const f64 shell_r = rt_abs(r_cyl - 3.16) - 0.095;
    const f64 barrel  = rt_max(shell_r, rt_abs(z) - 1.02);
    const f64 fl_top  = rt_max(rt_abs(r_cyl - 3.25) - 0.15,
                               rt_abs(z - 0.96) - 0.075);
    const f64 fl_bot  = rt_max(rt_abs(r_cyl - 3.25) - 0.15,
                               rt_abs(z + 0.94) - 0.075);
    const f64 d_bar   = rt_max(rt_min(barrel, rt_min(fl_top, fl_bot)),
                               -d_cut_out);
    if (d_bar < best) {
        best = d_bar;
        mat  = 4;
    }

    // Solid hexagonal core monolith sliced cleanly by -d_cut_out.
    const f64 d_hex_core = rt_max(
        rt_max(r_cyl - 3.06, rt_abs(z) - k_tot_half_h), -d_cut_out);
    int32_t q = 0, r = 0, ring = 0;
    f64 dx = 0.0, dy = 0.0;
    spx_hex_locate(x, y, q, r, ring, dx, dy);
    if (d_hex_core < best) {
        best = d_hex_core;
        const f64 hex_d = spx_hex_sdf(dx, dy, 0.088);
        const bool is_rod = spx_is_rod(q, r, ring);
        if (ring >= 15) {
            mat = (hex_d > -0.013) ? 2 : 6;
        } else if (ring >= 12 || rt_abs(z) > k_core_half_h) {
            if (hex_d > -0.013) {
                mat    = 2;
                temp_k = 800.0;
                glow   = 0.02;
            } else {
                mat    = 5;
                temp_k = 980.0 + 340.0 * rt_exp(-rt_abs(z) * 1.2);
                glow   = 0.12 * (1.0 - 0.60 * rod_ins);
            }
        } else {
            const f64 norm_r = static_cast<f64>(ring) / 11.5;
            const f64 rad_p  = rt_max(0.0, 1.0 - 0.56 * norm_r * norm_r);
            const f64 ax_p   = rt_max(0.0, cos(k_pi * 0.47 * z
                                               / k_core_half_h));
            const f64 dep    = spx_rod_depression(x, y, z, rod_ins);
            const f64 scram  = 1.0 - 0.78 * rt_pow(rod_ins, 1.15);
            const f64 p_loc  = rad_p * ax_p * dep * scram;
            const bool on_cut_face = (rt_abs(d_cut_out) < 0.035
                                      && rt_abs(z) < k_core_half_h);
            if (on_cut_face && !is_rod) {
                const f64 px_mod = dx - rt_floor(dx / 0.042 + 0.5) * 0.042;
                const f64 py_mod = dy - rt_floor(dy / 0.042 + 0.5) * 0.042;
                if (rt_sqrt(px_mod * px_mod + py_mod * py_mod) < 0.0165) {
                    mat    = 1;
                    temp_k = 1350.0 + 1580.0 * p_loc;
                    glow   = 2.85 * p_loc;
                } else {
                    mat    = 2;
                    temp_k = 860.0 + 460.0 * p_loc;
                    glow   = 0.28 * p_loc;
                }
            } else if (hex_d > -0.012 || z > k_tot_half_h - 0.05) {
                mat    = 2;
                temp_k = 820.0 + 320.0 * p_loc;
                glow   = 0.16 * p_loc;
            } else {
                mat    = 1;
                temp_k = 1280.0 + 1560.0 * p_loc;
                glow   = 2.35 * p_loc;
            }
        }
    }

    // 24 real sliding B4C control rods & brushed titanium upper drive shafts.
    if (ring <= 9 && z >= -0.94 && z <= 2.25 && spx_is_rod(q, r, ring)) {
        const f64 rod_bot = k_core_half_h - rod_ins * (2.0 * k_core_half_h);
        const f64 rr      = rt_sqrt(dx * dx + dy * dy);
        const f64 z_hi    = 1.98 - 0.85 * rod_ins;
        const f64 z_mid   = 0.5 * (rod_bot + z_hi);
        const f64 z_hh    = 0.5 * (z_hi - rod_bot);
        const f64 d_rod   = rt_max(rr - 0.030, rt_abs(z - z_mid) - z_hh);
        const f64 d_abs   = rt_max(rr - 0.064,
                                   rt_abs(z - (rod_bot + 0.48)) - 0.48);
        const f64 d_rc    = rt_min(d_rod, d_abs);
        if (d_rc < best) {
            best = d_rc;
            mat  = 3;
            glow = 0.0;
        }
    }
    return best;
}

// Evaluates SDF and material ID for PWR 17x17 underwater Cherenkov assembly.
// mat: 0=water, 1=Zircaloy fuel pin, 2=spacer grid/nozzle, 3=B4C RCCA rod.
__device__ __forceinline__ f64 pwr_sdf(const f64 x, const f64 y, const f64 z,
                                       const f64 rod_ins, int32_t& mat,
                                       f64& power)
{
    mat   = 0;
    power = 0.0;

    const f64 pitch = 0.112;
    const f64 half  = 8.0 * pitch;
    const f64 h_pin = 1.05;
    f64 best        = 10.0;

    // Top & bottom stainless nozzles + 3 Zircaloy spacer grids.
    const f64 box_xy = rt_max(rt_abs(x), rt_abs(y)) - (half + 0.085);
    const f64 d_top  = rt_max(box_xy, rt_abs(z - 1.16) - 0.075);
    const f64 d_bot  = rt_max(box_xy, rt_abs(z + 1.12) - 0.085);
    const f64 g_ring = rt_max(rt_abs(rt_max(rt_abs(x), rt_abs(y))
                                     - (half + 0.055))
                                  - 0.018,
                              rt_min(rt_abs(z - 0.62),
                                     rt_min(rt_abs(z), rt_abs(z + 0.62)))
                                  - 0.032);
    best = rt_min(d_top, rt_min(d_bot, g_ring));
    if (best < 10.0) {
        mat = 2;
    }

    // 17x17 pin lattice (clamped so raymarch SDF stays continuous outside).
    const f64 fx = rt_clamp(rt_floor((x + half) / pitch + 0.5), 0.0, 16.0);
    const f64 fy = rt_clamp(rt_floor((y + half) / pitch + 0.5), 0.0, 16.0);
    const int32_t ix = static_cast<int32_t>(fx);
    const int32_t iy = static_cast<int32_t>(fy);
    const f64 cx = -half + fx * pitch;
    const f64 cy = -half + fy * pitch;
    const f64 rr = rt_sqrt((x - cx) * (x - cx) + (y - cy) * (y - cy));
    if (pwr_is_guide(ix, iy)) {
        const f64 rod_bot = h_pin - rod_ins * (2.0 * h_pin);
        const f64 z_mid   = 0.5 * (rod_bot + 1.95 - 0.7 * rod_ins);
        const f64 z_hh    = 0.5 * (1.95 - 0.7 * rod_ins - rod_bot);
        const f64 d_rod   = rt_max(rr - 0.036, rt_abs(z - z_mid) - z_hh);
        if (d_rod < best) {
            best = d_rod;
            mat  = 3;
        }
    } else {
        const f64 d_pin = rt_max(rr - 0.031, rt_abs(z) - h_pin);
        if (d_pin < best) {
            best = d_pin;
            mat  = 1;
            const f64 r_norm = rt_sqrt(x * x + y * y) / (half * 1.42);
            const f64 rad_p  = rt_max(0.18, 1.0 - 0.55 * r_norm * r_norm);
            const f64 ax_p   = rt_max(0.12, cos(k_pi * 0.45 * z / h_pin));
            const f64 scram  = 1.0 - 0.72 * rt_pow(rod_ins, 1.10);
            power            = rad_p * ax_p * scram;
        }
    }
    return best;
}

__device__ __forceinline__ void eval_scene_sdf(const uint32_t scene_id,
                                               const f64 x, const f64 y,
                                               const f64 z, const f64 rod_ins,
                                               f64& d, int32_t& mat,
                                               f64& temp_k, f64& glow)
{
    if (scene_id == 0U) {
        d = spx_sdf(x, y, z, rod_ins, mat, temp_k, glow);
    } else {
        d = pwr_sdf(x, y, z, rod_ins, mat, glow);
        temp_k = 600.0;
    }
}

__device__ __forceinline__ void eval_normal(const uint32_t scene_id,
                                            const f64 x, const f64 y,
                                            const f64 z, const f64 rod_ins,
                                            f64& nx, f64& ny, f64& nz)
{
    const f64 eps = 0.0045;
    int32_t m = 0;
    f64 t = 0.0, g = 0.0;
    f64 dxp = 0.0, dxm = 0.0, dyp = 0.0, dym = 0.0, dzp = 0.0, dzm = 0.0;
    eval_scene_sdf(scene_id, x + eps, y, z, rod_ins, dxp, m, t, g);
    eval_scene_sdf(scene_id, x - eps, y, z, rod_ins, dxm, m, t, g);
    eval_scene_sdf(scene_id, x, y + eps, z, rod_ins, dyp, m, t, g);
    eval_scene_sdf(scene_id, x, y - eps, z, rod_ins, dym, m, t, g);
    eval_scene_sdf(scene_id, x, y, z + eps, rod_ins, dzp, m, t, g);
    eval_scene_sdf(scene_id, x, y, z - eps, rod_ins, dzm, m, t, g);
    const f64 gx = dxp - dxm;
    const f64 gy = dyp - dym;
    const f64 gz = dzp - dzm;
    const f64 n  = rt_max(rt_sqrt(gx * gx + gy * gy + gz * gz), 1.0e-18);
    nx = gx / n;
    ny = gy / n;
    nz = gz / n;
}

}  // namespace atome_reactor


// - init kernel section                                                   - //

/*@
  requires \valid(out_ox + (0 .. (tile_h * width * chunk_spp) - 1));
  requires \valid(out_oy + (0 .. (tile_h * width * chunk_spp) - 1));
  requires \valid(out_oz + (0 .. (tile_h * width * chunk_spp) - 1));
  requires \valid(out_dx + (0 .. (tile_h * width * chunk_spp) - 1));
  requires \valid(out_dy + (0 .. (tile_h * width * chunk_spp) - 1));
  requires \valid(out_dz + (0 .. (tile_h * width * chunk_spp) - 1));
  requires \valid(out_rng_origin + (0 .. (tile_h * width * chunk_spp) - 1));
  requires \valid(out_rng_counter + (0 .. (tile_h * width * chunk_spp) - 1));
  requires \valid(out_err + (0 .. (tile_h * width * chunk_spp) - 1));
  ensures each thread tid writes disjoint primary ray slot tid;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void reactor_init_rays(
    const atome_reactor::uint32_t width,
    const atome_reactor::uint32_t height,
    const atome_reactor::uint32_t row_start,
    const atome_reactor::uint32_t tile_h,
    const atome_reactor::uint32_t total_spp,
    const atome_reactor::uint32_t sample_offset,
    const atome_reactor::uint32_t chunk_spp,
    const atome_reactor::uint64_t seed,
    const atome_reactor::uint64_t frame_index,
    const atome_reactor::f64      eye_x,
    const atome_reactor::f64      eye_y,
    const atome_reactor::f64      eye_z,
    const atome_reactor::f64      fwd_x,
    const atome_reactor::f64      fwd_y,
    const atome_reactor::f64      fwd_z,
    const atome_reactor::f64      right_x,
    const atome_reactor::f64      right_y,
    const atome_reactor::f64      right_z,
    const atome_reactor::f64      up_x,
    const atome_reactor::f64      up_y,
    const atome_reactor::f64      up_z,
    const atome_reactor::f64      half_w,
    const atome_reactor::f64      half_h,
    atome_reactor::f64* __restrict__ out_ox,
    atome_reactor::f64* __restrict__ out_oy,
    atome_reactor::f64* __restrict__ out_oz,
    atome_reactor::f64* __restrict__ out_dx,
    atome_reactor::f64* __restrict__ out_dy,
    atome_reactor::f64* __restrict__ out_dz,
    atome_reactor::uint64_t* __restrict__ out_rng_origin,
    atome_reactor::uint64_t* __restrict__ out_rng_counter,
    atome_reactor::uint32_t* __restrict__ out_err)
{
    const atome_reactor::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const atome_reactor::uint32_t total_rays = width * tile_h * chunk_spp;
    if (tid >= total_rays) {
        return;
    }
    const atome_reactor::uint32_t local_s = tid % chunk_spp;
    const atome_reactor::uint32_t pix_idx = tid / chunk_spp;
    const atome_reactor::uint32_t py_loc  = pix_idx / width;
    const atome_reactor::uint32_t px      = pix_idx - py_loc * width;
    const atome_reactor::uint32_t py      = row_start + py_loc;
    const atome_reactor::uint32_t samp    = sample_offset + local_s;

    const atome_reactor::uint64_t ray_id =
        ((frame_index * static_cast<atome_reactor::uint64_t>(height)
          + static_cast<atome_reactor::uint64_t>(py))
             * static_cast<atome_reactor::uint64_t>(width)
         + static_cast<atome_reactor::uint64_t>(px))
            * static_cast<atome_reactor::uint64_t>(total_spp)
        + static_cast<atome_reactor::uint64_t>(samp);
    const atome_reactor::uint64_t origin =
        seed + ray_id * 16ULL * atome_reactor::k_sm_golden;
    atome_reactor::uint64_t ctr = 0ULL;
    const atome_reactor::f64 jx = atome_reactor::sm_next_f64(origin, ctr);
    const atome_reactor::f64 jy = atome_reactor::sm_next_f64(origin, ctr);

    const atome_reactor::f64 u =
        (static_cast<atome_reactor::f64>(px) + jx)
            / static_cast<atome_reactor::f64>(width)
        * 2.0
        - 1.0;
    const atome_reactor::f64 v =
        1.0
        - (static_cast<atome_reactor::f64>(py) + jy)
              / static_cast<atome_reactor::f64>(height)
              * 2.0;
    const atome_reactor::f64 rx = fwd_x + u * half_w * right_x
                                  + v * half_h * up_x;
    const atome_reactor::f64 ry = fwd_y + u * half_w * right_y
                                  + v * half_h * up_y;
    const atome_reactor::f64 rz = fwd_z + u * half_w * right_z
                                  + v * half_h * up_z;
    const atome_reactor::f64 inv =
        1.0 / atome_reactor::rt_max(
                  atome_reactor::rt_sqrt(rx * rx + ry * ry + rz * rz),
                  1.0e-30);

    out_ox[tid]          = eye_x;
    out_oy[tid]          = eye_y;
    out_oz[tid]          = eye_z;
    out_dx[tid]          = rx * inv;
    out_dy[tid]          = ry * inv;
    out_dz[tid]          = rz * inv;
    out_rng_origin[tid]  = origin;
    out_rng_counter[tid] = ctr;
    out_err[tid]         = atome_reactor::k_ok;
}


// - trace kernel section                                                  - //

/*@
  requires \valid_read(in_ox + (0 .. n_rays - 1));
  requires \valid_read(in_oy + (0 .. n_rays - 1));
  requires \valid_read(in_oz + (0 .. n_rays - 1));
  requires \valid_read(in_dx + (0 .. n_rays - 1));
  requires \valid_read(in_dy + (0 .. n_rays - 1));
  requires \valid_read(in_dz + (0 .. n_rays - 1));
  requires \valid(out_r + (0 .. n_rays - 1));
  requires \valid(out_g + (0 .. n_rays - 1));
  requires \valid(out_b + (0 .. n_rays - 1));
  ensures each thread tid writes disjoint radiance slot tid;
@*/
extern "C" __global__ __launch_bounds__(256, 1) void reactor_trace_rays(
    const atome_reactor::f64* __restrict__ in_ox,
    const atome_reactor::f64* __restrict__ in_oy,
    const atome_reactor::f64* __restrict__ in_oz,
    const atome_reactor::f64* __restrict__ in_dx,
    const atome_reactor::f64* __restrict__ in_dy,
    const atome_reactor::f64* __restrict__ in_dz,
    const atome_reactor::f64* __restrict__ tr_x0,
    const atome_reactor::f64* __restrict__ tr_y0,
    const atome_reactor::f64* __restrict__ tr_z0,
    const atome_reactor::f64* __restrict__ tr_x1,
    const atome_reactor::f64* __restrict__ tr_y1,
    const atome_reactor::f64* __restrict__ tr_z1,
    const atome_reactor::uint32_t* __restrict__ tr_kind,
    const atome_reactor::f64* __restrict__ tr_int,
    const atome_reactor::uint32_t n_tracks,
    const atome_reactor::uint32_t scene_id,
    const atome_reactor::f64      rod_ins,
    const atome_reactor::uint32_t n_rays,
    atome_reactor::f64* __restrict__ out_r,
    atome_reactor::f64* __restrict__ out_g,
    atome_reactor::f64* __restrict__ out_b)
{
    const atome_reactor::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_rays) {
        return;
    }
    const atome_reactor::f64 ox = in_ox[tid];
    const atome_reactor::f64 oy = in_oy[tid];
    const atome_reactor::f64 oz = in_oz[tid];
    const atome_reactor::f64 dx = in_dx[tid];
    const atome_reactor::f64 dy = in_dy[tid];
    const atome_reactor::f64 dz = in_dz[tid];

    // Deep studio slate-navy (SPX) or dark sapphire borated water (PWR).
    atome_reactor::f64 bg_r = (scene_id == 0U) ? 0.004 : 0.001;
    atome_reactor::f64 bg_g = (scene_id == 0U) ? 0.006 : 0.004;
    atome_reactor::f64 bg_b = (scene_id == 0U) ? 0.012 : 0.018;
    const atome_reactor::f64 vz = atome_reactor::rt_clamp(0.5 + 0.5 * dz, 0.0,
                                                          1.0);
    bg_r += vz * ((scene_id == 0U) ? 0.006 : 0.002);
    bg_g += vz * ((scene_id == 0U) ? 0.009 : 0.009);
    bg_b += vz * ((scene_id == 0U) ? 0.018 : 0.036);

    atome_reactor::f64 t = 0.0;
    const atome_reactor::f64 t_max = 18.0;
    atome_reactor::f64 hit_t = t_max;
    atome_reactor::int32_t hit_mat = 0;
    atome_reactor::f64 hit_temp = 700.0;
    atome_reactor::f64 hit_glow = 0.0;

    for (atome_reactor::uint32_t step = 0U; step < 320U; ++step) {
        const atome_reactor::f64 px = ox + t * dx;
        const atome_reactor::f64 py = oy + t * dy;
        const atome_reactor::f64 pz = oz + t * dz;
        atome_reactor::f64 d = 0.0;
        atome_reactor::int32_t m = 0;
        atome_reactor::f64 temp = 700.0;
        atome_reactor::f64 glow = 0.0;
        atome_reactor::eval_scene_sdf(scene_id, px, py, pz, rod_ins, d, m,
                                      temp, glow);
        if (d < 0.0032) {
            hit_t    = t;
            hit_mat  = m;
            hit_temp = temp;
            hit_glow = glow;
            break;
        }
        const atome_reactor::f64 rr_xy = atome_reactor::rt_sqrt(px * px
                                                                + py * py);
        const atome_reactor::f64 cap =
            (rr_xy < 3.6 && pz > -0.95 && pz < 2.25) ? 0.022 : 0.65;
        t += atome_reactor::rt_clamp(d * 0.55, 0.008, cap);
        if (t > t_max) {
            break;
        }
    }

    atome_reactor::f64 col_r = bg_r;
    atome_reactor::f64 col_g = bg_g;
    atome_reactor::f64 col_b = bg_b;

    if (hit_mat > 0) {
        const atome_reactor::f64 hx = ox + hit_t * dx;
        const atome_reactor::f64 hy = oy + hit_t * dy;
        const atome_reactor::f64 hz = oz + hit_t * dz;
        atome_reactor::f64 nx = 0.0, ny = 0.0, nz = 1.0;
        atome_reactor::eval_normal(scene_id, hx, hy, hz, rod_ins, nx, ny, nz);

        // Two-point studio lighting + rim highlight.
        const atome_reactor::f64 lx1 = 0.58, ly1 = 0.42, lz1 = 0.70;
        const atome_reactor::f64 lx2 = -0.62, ly2 = -0.58, lz2 = 0.52;
        const atome_reactor::f64 diff1 =
            atome_reactor::rt_max(atome_reactor::dot3(nx, ny, nz, lx1, ly1,
                                                      lz1),
                                  0.0);
        const atome_reactor::f64 diff2 =
            atome_reactor::rt_max(atome_reactor::dot3(nx, ny, nz, lx2, ly2,
                                                      lz2),
                                  0.0);
        const atome_reactor::f64 ndv =
            atome_reactor::rt_clamp(-atome_reactor::dot3(nx, ny, nz, dx, dy,
                                                         dz),
                                    0.0, 1.0);
        const atome_reactor::f64 fres = atome_reactor::rt_pow(1.0 - ndv, 3.0);

        atome_reactor::f64 h1x = lx1 - dx, h1y = ly1 - dy, h1z = lz1 - dz;
        const atome_reactor::f64 h1n =
            atome_reactor::rt_max(atome_reactor::rt_sqrt(h1x * h1x + h1y * h1y
                                                         + h1z * h1z),
                                  1.0e-18);
        h1x /= h1n;
        h1y /= h1n;
        h1z /= h1n;
        const atome_reactor::f64 spec =
            atome_reactor::rt_pow(atome_reactor::rt_max(
                                      atome_reactor::dot3(nx, ny, nz, h1x, h1y,
                                                          h1z),
                                      0.0),
                                  42.0);

        if (scene_id == 0U) {
            atome_reactor::f64 er = 0.0, eg = 0.0, eb = 0.0;
            atome_reactor::planck_rgb(hit_temp, hit_glow, er, eg, eb);
            if (hit_mat == 1) {
                col_r = 0.14 * (0.25 + diff1) + er;
                col_g = 0.07 * (0.25 + diff1) + eg;
                col_b = 0.04 * (0.25 + diff1) + eb;
            } else if (hit_mat == 2) {
                col_r = (0.14 + 0.05 * diff2) * (0.20 + 0.80 * diff1)
                        + 0.42 * spec + 0.14 * fres + er * 0.42;
                col_g = (0.16 + 0.06 * diff2) * (0.20 + 0.80 * diff1)
                        + 0.44 * spec + 0.16 * fres + eg * 0.42;
                col_b = (0.19 + 0.08 * diff2) * (0.20 + 0.80 * diff1)
                        + 0.48 * spec + 0.24 * fres + eb * 0.42;
            } else if (hit_mat == 3) {
                col_r = 0.05 * (0.20 + diff1) + 0.34 * spec + 0.06 * fres;
                col_g = 0.06 * (0.20 + diff1) + 0.36 * spec + 0.08 * fres;
                col_b = 0.08 * (0.20 + diff1) + 0.42 * spec + 0.14 * fres;
            } else if (hit_mat == 4) {
                col_r = 0.08 * (0.18 + 0.82 * diff1) + 0.03 * diff2
                        + 0.40 * spec + 0.10 * fres;
                col_g = 0.10 * (0.18 + 0.82 * diff1) + 0.04 * diff2
                        + 0.42 * spec + 0.14 * fres;
                col_b = 0.13 * (0.18 + 0.82 * diff1) + 0.06 * diff2
                        + 0.48 * spec + 0.22 * fres;
            } else if (hit_mat == 5) {
                col_r = 0.12 * (0.22 + 0.78 * diff1) + 0.16 * er + 0.10 * spec;
                col_g = 0.10 * (0.22 + 0.78 * diff1) + 0.16 * eg + 0.10 * spec;
                col_b = 0.09 * (0.22 + 0.78 * diff1) + 0.16 * eb + 0.10 * spec;
            } else {
                col_r = 0.12 * (0.22 + 0.78 * diff1) + 0.44 * spec
                        + 0.12 * fres;
                col_g = 0.14 * (0.22 + 0.78 * diff1) + 0.46 * spec
                        + 0.16 * fres;
                col_b = 0.18 * (0.22 + 0.78 * diff1) + 0.52 * spec
                        + 0.24 * fres;
            }
        } else {
            // PWR underwater Cherenkov shader (sapphire-blue 1/lambda^2 glow).
            if (hit_mat == 1) {
                col_r = 0.04 * (0.20 + diff1) + 0.24 * spec + 0.06 * hit_glow;
                col_g = 0.07 * (0.20 + diff1) + 0.34 * spec + 0.34 * hit_glow;
                col_b = 0.12 * (0.20 + diff1) + 0.46 * spec + 1.55 * hit_glow;
            } else if (hit_mat == 2) {
                col_r = 0.10 * (0.20 + 0.80 * diff1) + 0.44 * spec
                        + 0.05 * fres;
                col_g = 0.13 * (0.20 + 0.80 * diff1) + 0.48 * spec
                        + 0.16 * fres;
                col_b = 0.19 * (0.20 + 0.80 * diff1) + 0.58 * spec
                        + 0.38 * fres;
            } else {
                col_r = 0.03 * (0.20 + diff1) + 0.22 * spec + 0.03 * fres;
                col_g = 0.04 * (0.20 + diff1) + 0.26 * spec + 0.08 * fres;
                col_b = 0.06 * (0.20 + diff1) + 0.34 * spec + 0.18 * fres;
            }
            // Underwater Beer-Lambert tint attenuation.
            const atome_reactor::f64 w_att = atome_reactor::rt_exp(-0.075
                                                                   * hit_t);
            col_r = col_r * w_att + bg_r * (1.0 - w_att);
            col_g = col_g * (0.35 + 0.65 * w_att) + bg_g * (1.0 - w_att);
            col_b = col_b * (0.55 + 0.45 * w_att) + bg_b * (1.0 - w_att);
        }
    }

    // Volumetric core glow march (fast-neutron halo / Cherenkov pool bloom).
    const atome_reactor::f64 vol_dt = (hit_t < 9.5 ? hit_t : 9.5) / 28.0;
    const atome_reactor::f64 scram_f =
        (scene_id == 0U)
            ? (1.0 - 0.72 * atome_reactor::rt_pow(rod_ins, 1.15))
            : (1.0 - 0.72 * atome_reactor::rt_pow(rod_ins, 1.10));
    for (atome_reactor::uint32_t vi = 0U; vi < 28U; ++vi) {
        const atome_reactor::f64 vt = (static_cast<atome_reactor::f64>(vi)
                                       + 0.5)
                                      * vol_dt;
        const atome_reactor::f64 px = ox + vt * dx;
        const atome_reactor::f64 py = oy + vt * dy;
        const atome_reactor::f64 pz = oz + vt * dz;
        if (scene_id == 0U) {
            const atome_reactor::f64 rr2 = px * px + py * py;
            const atome_reactor::f64 ang = atome_reactor::rt_atan2(py, px);
            if (rr2 < 6.4 && atome_reactor::rt_abs(pz) < 0.95
                && atome_reactor::rt_abs(ang) < atome_reactor::k_cutaway_half) {
                const atome_reactor::f64 g =
                    atome_reactor::rt_exp(-rr2 * 0.42 - pz * pz * 2.6)
                    * 0.085 * scram_f * vol_dt;
                col_r += g * 1.45;
                col_g += g * 0.72;
                col_b += g * 0.24;
            }
        } else {
            const atome_reactor::f64 rr2 = px * px + py * py;
            if (rr2 < 3.4 && atome_reactor::rt_abs(pz) < 1.35) {
                const atome_reactor::f64 g =
                    atome_reactor::rt_exp(-rr2 * 0.92 - pz * pz * 1.25)
                    * 0.19 * scram_f * vol_dt;
                col_r += g * 0.06;
                col_g += g * 0.42;
                col_b += g * 2.15;
            }
        }
    }

    // Live Monte Carlo neutron tracklets + fission-birth starbursts.
    for (atome_reactor::uint32_t k = 0U; k < n_tracks; ++k) {
        const atome_reactor::f64 weight = tr_int[k];
        if (weight <= 0.002) {
            continue;
        }
        atome_reactor::f64 s_pos = 0.0;
        const atome_reactor::f64 d2 = atome_reactor::ray_seg_dist2(
            ox, oy, oz, dx, dy, dz, 0.0, hit_t, tr_x0[k], tr_y0[k], tr_z0[k],
            tr_x1[k], tr_y1[k], tr_z1[k], s_pos);
        const atome_reactor::f64 d2_head = atome_reactor::seg_dist2(
            tr_x1[k], tr_y1[k], tr_z1[k], ox, oy, oz, ox + hit_t * dx,
            oy + hit_t * dy, oz + hit_t * dz);
        const atome_reactor::f64 core =
            atome_reactor::rt_exp(-d2 / 0.00018) * (0.28 + 0.72 * s_pos);
        const atome_reactor::f64 halo =
            atome_reactor::rt_exp(-d2 / 0.0018) * 0.28;
        const atome_reactor::f64 head =
            atome_reactor::rt_exp(-d2_head / 0.00048) * 1.65;
        const atome_reactor::f64 lum = weight * (core + halo + head) * 1.25;
        const atome_reactor::uint32_t kind = tr_kind[k];
        if (kind == 0U) {
            col_r += lum * 1.05;
            col_g += lum * 0.92;
            col_b += lum * 1.35;
        } else if (kind == 1U) {
            col_r += lum * 1.35;
            col_g += lum * 0.88;
            col_b += lum * 0.26;
        } else {
            col_r += lum * 0.22;
            col_g += lum * 0.88;
            col_b += lum * 1.45;
        }
    }

    out_r[tid] = col_r;
    out_g[tid] = col_g;
    out_b[tid] = col_b;
}


// - accumulate kernel section                                             - //

/*@
  requires \valid_read(rad_r + (0 .. (n_pixels * chunk_spp) - 1));
  requires \valid_read(rad_g + (0 .. (n_pixels * chunk_spp) - 1));
  requires \valid_read(rad_b + (0 .. (n_pixels * chunk_spp) - 1));
  requires \valid(acc_r + (0 .. n_pixels - 1));
  requires \valid(acc_g + (0 .. n_pixels - 1));
  requires \valid(acc_b + (0 .. n_pixels - 1));
  ensures each thread p accumulates disjoint pixel p in canonical order;
@*/
extern "C" __global__ __launch_bounds__(256, 2) void reactor_accumulate_chunk(
    const atome_reactor::f64* __restrict__ rad_r,
    const atome_reactor::f64* __restrict__ rad_g,
    const atome_reactor::f64* __restrict__ rad_b,
    atome_reactor::f64* __restrict__ acc_r,
    atome_reactor::f64* __restrict__ acc_g,
    atome_reactor::f64* __restrict__ acc_b,
    const atome_reactor::uint32_t n_pixels,
    const atome_reactor::uint32_t chunk_spp)
{
    const atome_reactor::uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= n_pixels) {
        return;
    }
    const atome_reactor::uint32_t base = p * chunk_spp;
    atome_reactor::f64 sr = acc_r[p];
    atome_reactor::f64 sg = acc_g[p];
    atome_reactor::f64 sb = acc_b[p];
    for (atome_reactor::uint32_t s = 0U; s < chunk_spp; ++s) {
        sr += rad_r[base + s];
        sg += rad_g[base + s];
        sb += rad_b[base + s];
    }
    acc_r[p] = sr;
    acc_g[p] = sg;
    acc_b[p] = sb;
}
