// SPDX-License-Identifier: MIT

//! # Pure-Rust CPU reference ray-tracer, bloom, tone-mapping, and PPM/HDR I/O
//!
//! Mirrors `kernels/reactor_rt.cu` operation-for-operation so CPU previews and
//! live CUDA `sm_80`/`sm_120` renders stay mathematically consistent.

use crate::scene::{
    SPX_CORE_HALF_H, SPX_CUTAWAY_HALF_RAD, SPX_HEX_PITCH, SPX_TOTAL_HALF_H, SceneKind,
    ToneMapMode, build_camera, pwr_is_guide_tube, spx_is_control_rod,
};
use crate::tracks::{TRACK_FAST, TRACK_SCATTER, TrackletBuffer, generate_tracklets};
use atome_mc_kernel::error::McError;
use atome_mc_kernel::rng::{Allocate, CounterRng, SplitMix64, StreamAllocator};
use sha2::{Digest, Sha256};
use std::f64::consts::PI;
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;

// - framebuffer and parity section                                                   - //

/// Row-major linear HDR `[r, g, b]` framebuffer (`f64`).
#[derive(Debug, Clone)]
pub struct FrameBuffer {
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Row-major linear RGB pixels.
    pub rgb: Vec<[f64; 3]>,
}

/// Summary of IEEE-754 channel comparison between two equal-sized frames.
#[derive(Debug, Clone, Copy)]
pub struct ParitySummary {
    /// Maximum ULP distance across all RGB channels.
    pub max_ulp_diff: u64,
    /// Maximum absolute difference across all RGB channels.
    pub max_abs_diff: f64,
}

/// Computes symmetric ULP difference between two finite `f64` values.
#[must_use]
pub fn f64_ulp_diff(a: f64, b: f64) -> u64 {
    let to_ord = |x: f64| -> u64 {
        let bits = x.to_bits();
        if (bits >> 63) != 0 {
            !bits
        } else {
            bits | (1_u64 << 63)
        }
    };
    to_ord(a).abs_diff(to_ord(b))
}

/// Compares two [`FrameBuffer`] instances channel-by-channel.
///
/// # Examples
///
/// ```
/// use atome_reactor_rt::trace::{FrameBuffer, compare_frames};
///
/// let a = FrameBuffer {
///     width: 2,
///     height: 1,
///     rgb: vec![[0.25, 0.5, 1.0], [0.0, 0.1, 0.2]],
/// };
/// let summary = compare_frames(&a, &a)?;
/// assert_eq!(summary.max_ulp_diff, 0);
/// assert_eq!(summary.max_abs_diff, 0.0);
/// # Ok::<(), atome_mc_kernel::error::McError>(())
/// ```
///
/// # Errors
/// Returns [`McError::Geometry`] if dimensions disagree.
pub fn compare_frames(
    a: &FrameBuffer,
    b: &FrameBuffer,
) -> Result<ParitySummary, McError> {
    if a.width != b.width || a.height != b.height || a.rgb.len() != b.rgb.len() {
        return Err(McError::Geometry("framebuffer size mismatch".to_owned()));
    }
    let mut max_ulp_diff = 0_u64;
    let mut max_abs_diff = 0.0_f64;
    for (pa, pb) in a.rgb.iter().zip(&b.rgb) {
        for c in 0..3 {
            let ca = pa.get(c).copied().unwrap_or(0.0);
            let cb = pb.get(c).copied().unwrap_or(0.0);
            max_ulp_diff = max_ulp_diff.max(f64_ulp_diff(ca, cb));
            max_abs_diff = max_abs_diff.max((ca - cb).abs());
        }
    }
    Ok(ParitySummary {
        max_ulp_diff,
        max_abs_diff,
    })
}

/// Returns lowercase SHA-256 hex digest of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        let hi = b >> 4;
        let lo = b & 0x0F;
        let ch = |n: u8| -> char {
            match n {
                0..=9 => char::from(b'0' + n),
                _ => char::from(b'a' + (n - 10)),
            }
        };
        out.push(ch(hi));
        out.push(ch(lo));
    }
    out
}

// - SDF and shading helpers section                                                  - //

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
#[expect(
    clippy::imprecise_flops,
    reason = "matches reactor_rt.cu exact exp/sqrt expression order"
)]
fn planck_rgb(temp_k: f64, gain: f64) -> [f64; 3] {
    let t = temp_k.clamp(500.0, 6500.0);
    let cr = 1.0 / ((22_136.0 / t).exp() - 1.0);
    let cg = 1.0 / ((26_645.0 / t).exp() - 1.0);
    let cb = 1.0 / ((31_974.0 / t).exp() - 1.0);
    let ref_v = 1.0_f64 / ((22_136.0_f64 / 2600.0_f64).exp() - 1.0_f64);
    let s = gain / ref_v.max(1.0e-30);
    [cr * s * 1.18, cg * s * 1.48, cb * s * 1.95]
}

#[inline]
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "bounded hex lattice index rounding matching CUDA static_cast<int32_t>"
)]
fn f64_to_i32_exact(x: f64) -> i32 {
    x as i32
}

#[inline]
fn spx_hex_locate(x: f64, y: f64) -> (i32, i32, i32, f64, f64) {
    let sqrt3 = 3.0_f64.sqrt();
    let fq = (x - y / sqrt3) / SPX_HEX_PITCH;
    let fr = (2.0 * y / sqrt3) / SPX_HEX_PITCH;
    let fs = -fq - fr;
    let mut rq = (fq + 0.5).floor();
    let mut rr = (fr + 0.5).floor();
    let rs = (fs + 0.5).floor();
    let dq = (rq - fq).abs();
    let dr = (rr - fr).abs();
    let ds = (rs - fs).abs();
    if dq > dr && dq > ds {
        rq = -rr - rs;
    } else if dr > ds {
        rr = -rq - rs;
    }
    let q = f64_to_i32_exact(rq);
    let r = f64_to_i32_exact(rr);
    let ring = q.abs().max(r.abs()).max((q + r).abs());
    let cx = SPX_HEX_PITCH * (rq + 0.5 * rr);
    let cy = SPX_HEX_PITCH * (0.5 * sqrt3 * rr);
    (q, r, ring, x - cx, y - cy)
}

#[inline]
fn spx_hex_sdf(dx: f64, dy: f64, apothem: f64) -> f64 {
    let px = dx.abs();
    let py = dy.abs();
    py.max(0.5 * py + 0.866_025_403_784_438_6 * px) - apothem
}

#[inline]
fn spx_rod_depression(x: f64, y: f64, z: f64, rod_ins: f64) -> f64 {
    let rod_bot = SPX_CORE_HALF_H - rod_ins * (2.0 * SPX_CORE_HALF_H);
    if z < rod_bot - 0.14 {
        return 1.0;
    }
    let z_fac = smoothstep(rod_bot - 0.14, rod_bot + 0.08, z);
    let (q, r, _, dx, dy) = spx_hex_locate(x, y);
    if spx_is_control_rod(q, r) {
        let d2 = dx * dx + dy * dy;
        1.0 - 0.86 * z_fac * (-d2 / 0.045).exp()
    } else {
        1.0 - 0.10 * z_fac * rod_ins
    }
}

#[inline]
#[expect(
    clippy::imprecise_flops,
    reason = "matches reactor_rt.cu exact exp/sqrt expression order"
)]
fn spx_sdf(x: f64, y: f64, z: f64, rod_ins: f64) -> (f64, i32, f64, f64) {
    let mut mat = 0_i32;
    let mut temp_k = 700.0;
    let mut glow = 0.0;
    let r_cyl = (x * x + y * y).sqrt();
    // Exact Lipschitz-1 signed distance outside the front 120° cutaway wedge
    // (negative inside the removed wedge {x > 0, |y| < x*sqrt(3)}, positive outside).
    let d_cut_out = (0.5 * y.abs() - 0.866_025_403_784_438_6 * x).max(-x);
    let ang = y.atan2(x);

    // Full 360° dark gunmetal lower diagrid support plate.
    let mut best = (r_cyl - 3.38).max((z + 1.06).abs() - 0.13);
    if best < 0.05 {
        mat = 4;
    }

    // Outer steel core barrel + upper/lower flange rings sliced with exact CSG.
    let shell_r = (r_cyl - 3.16).abs() - 0.095;
    let barrel = shell_r.max(z.abs() - 1.02);
    let fl_top = ((r_cyl - 3.25).abs() - 0.15).max((z - 0.96).abs() - 0.075);
    let fl_bot = ((r_cyl - 3.25).abs() - 0.15).max((z + 0.94).abs() - 0.075);
    let d_bar = barrel.min(fl_top.min(fl_bot)).max(-d_cut_out);
    if d_bar < best {
        best = d_bar;
        mat = 4;
    }

    // Solid hexagonal core monolith sliced cleanly by `-d_cut_out`, textured with
    // exact 919-SA hex wrappers, inner/outer MOX fuel zones, radial/axial blankets,
    // steel reflector, and crisp cylindrical fuel pins on the machined cut faces.
    let d_hex_core = (r_cyl - 3.06)
        .max(z.abs() - SPX_TOTAL_HALF_H)
        .max(-d_cut_out);
    let (q, r, ring, dx, dy) = spx_hex_locate(x, y);
    if d_hex_core < best {
        best = d_hex_core;
        let hex_d = spx_hex_sdf(dx, dy, 0.088);
        let is_rod = spx_is_control_rod(q, r);
        if ring >= 15 {
            mat = if hex_d > -0.013 { 2 } else { 6 };
        } else if ring >= 12 || z.abs() > SPX_CORE_HALF_H {
            if hex_d > -0.013 {
                mat = 2;
                temp_k = 800.0;
                glow = 0.02;
            } else {
                mat = 5;
                temp_k = 980.0 + 340.0 * (-z.abs() * 1.2).exp();
                glow = 0.12 * (1.0 - 0.60 * rod_ins);
            }
        } else {
            let norm_r = f64::from(ring) / 11.5;
            let rad_p = (1.0 - 0.56 * norm_r * norm_r).max(0.0);
            let ax_p = (PI * 0.47 * z / SPX_CORE_HALF_H).cos().max(0.0);
            let dep = spx_rod_depression(x, y, z, rod_ins);
            let scram = 1.0 - 0.78 * rod_ins.powf(1.15);
            let p_loc = rad_p * ax_p * dep * scram;
            let on_cut_face = d_cut_out.abs() < 0.035 && z.abs() < SPX_CORE_HALF_H;
            if on_cut_face && !is_rod {
                let px_mod = dx - (dx / 0.042 + 0.5).floor() * 0.042;
                let py_mod = dy - (dy / 0.042 + 0.5).floor() * 0.042;
                if (px_mod * px_mod + py_mod * py_mod).sqrt() < 0.0165 {
                    mat = 1;
                    temp_k = 1350.0 + 1580.0 * p_loc;
                    glow = 2.85 * p_loc;
                } else {
                    mat = 2;
                    temp_k = 860.0 + 460.0 * p_loc;
                    glow = 0.28 * p_loc;
                }
            } else if hex_d > -0.012 || z > SPX_TOTAL_HALF_H - 0.05 {
                mat = 2;
                temp_k = 820.0 + 320.0 * p_loc;
                glow = 0.16 * p_loc;
            } else {
                mat = 1;
                temp_k = 1280.0 + 1560.0 * p_loc;
                glow = 2.35 * p_loc;
            }
        }
    }

    // 24 real sliding B4C control rods & brushed titanium upper drive shafts.
    if ring <= 9 && (-0.94..=2.25).contains(&z) && spx_is_control_rod(q, r) {
        let rod_bot = SPX_CORE_HALF_H - rod_ins * (2.0 * SPX_CORE_HALF_H);
        let rr = (dx * dx + dy * dy).sqrt();
        let shaft_z_hi = 1.98 - 0.85 * rod_ins;
        let z_mid = f64::midpoint(rod_bot, shaft_z_hi);
        let z_hh = 0.5 * (shaft_z_hi - rod_bot);
        let d_rod = (rr - 0.030).max((z - z_mid).abs() - z_hh);
        let d_abs = (rr - 0.064).max((z - (rod_bot + 0.48)).abs() - 0.48);
        let d_rc = d_rod.min(d_abs);
        if d_rc < best {
            best = d_rc;
            mat = 3;
            glow = 0.0;
        }
    }
    let _ = ang;
    (best, mat, temp_k, glow)
}

#[inline]
#[expect(
    clippy::imprecise_flops,
    reason = "matches reactor_rt.cu exact exp/sqrt expression order"
)]
fn pwr_sdf(x: f64, y: f64, z: f64, rod_ins: f64) -> (f64, i32, f64, f64) {
    let pitch = 0.112;
    let half = 8.0 * pitch;
    let h_pin = 1.05;
    let box_xy = x.abs().max(y.abs()) - (half + 0.085);
    let d_top = box_xy.max((z - 1.16).abs() - 0.075);
    let d_bot = box_xy.max((z + 1.12).abs() - 0.085);
    let g_xy = (x.abs().max(y.abs()) - (half + 0.055)).abs() - 0.018;
    let g_z = (z - 0.62).abs().min(z.abs().min((z + 0.62).abs())) - 0.032;
    let mut best = d_top.min(d_bot.min(g_xy.max(g_z)));
    let mut mat = 2_i32;
    let mut power = 0.0;

    let fx = ((x + half) / pitch + 0.5).floor().clamp(0.0, 16.0);
    let fy = ((y + half) / pitch + 0.5).floor().clamp(0.0, 16.0);
    let ix = f64_to_i32_exact(fx);
    let iy = f64_to_i32_exact(fy);
    let cx = -half + fx * pitch;
    let cy = -half + fy * pitch;
    let rr = ((x - cx) * (x - cx) + (y - cy) * (y - cy)).sqrt();
    if pwr_is_guide_tube(ix, iy) {
        let rod_bot = h_pin - rod_ins * (2.0 * h_pin);
        let z_hi = 1.95 - 0.7 * rod_ins;
        let d_rod = (rr - 0.036)
            .max((z - f64::midpoint(rod_bot, z_hi)).abs() - 0.5 * (z_hi - rod_bot));
        if d_rod < best {
            best = d_rod;
            mat = 3;
        }
    } else {
        let d_pin = (rr - 0.031).max(z.abs() - h_pin);
        if d_pin < best {
            best = d_pin;
            mat = 1;
            let r_norm = (x * x + y * y).sqrt() / (half * 1.42);
            let rad_p = (1.0 - 0.55 * r_norm * r_norm).max(0.18);
            let ax_p = (PI * 0.45 * z / h_pin).cos().max(0.12);
            let scram = 1.0 - 0.72 * rod_ins.powf(1.10);
            power = rad_p * ax_p * scram;
        }
    }
    (best, mat, 600.0, power)
}

#[inline]
fn eval_scene(scene: SceneKind, p: [f64; 3], rod_ins: f64) -> (f64, i32, f64, f64) {
    match scene {
        SceneKind::Spx => spx_sdf(p[0], p[1], p[2], rod_ins),
        SceneKind::Pwr => pwr_sdf(p[0], p[1], p[2], rod_ins),
    }
}

#[inline]
fn eval_normal(scene: SceneKind, p: [f64; 3], rod_ins: f64) -> [f64; 3] {
    let e = 0.0045;
    let gx = eval_scene(scene, [p[0] + e, p[1], p[2]], rod_ins).0
        - eval_scene(scene, [p[0] - e, p[1], p[2]], rod_ins).0;
    let gy = eval_scene(scene, [p[0], p[1] + e, p[2]], rod_ins).0
        - eval_scene(scene, [p[0], p[1] - e, p[2]], rod_ins).0;
    let gz = eval_scene(scene, [p[0], p[1], p[2] + e], rod_ins).0
        - eval_scene(scene, [p[0], p[1], p[2] - e], rod_ins).0;
    let n = (gx * gx + gy * gy + gz * gz).sqrt().max(1.0e-18);
    [gx / n, gy / n, gz / n]
}

#[inline]
fn seg_dist2(p: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let v = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let w = [p[0] - a[0], p[1] - a[1], p[2] - a[2]];
    let vv = dot3(v, v);
    let t = if vv > 1.0e-18 {
        (dot3(w, v) / vv).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let d = [w[0] - t * v[0], w[1] - t * v[1], w[2] - t * v[2]];
    dot3(d, d)
}

#[inline]
fn ray_seg_dist2(
    o: [f64; 3],
    d_vec: [f64; 3],
    t_min: f64,
    t_max: f64,
    a_pt: [f64; 3],
    b_pt: [f64; 3],
) -> (f64, f64) {
    let u = [b_pt[0] - a_pt[0], b_pt[1] - a_pt[1], b_pt[2] - a_pt[2]];
    let w = [o[0] - a_pt[0], o[1] - a_pt[1], o[2] - a_pt[2]];
    let a = dot3(d_vec, d_vec);
    let b = dot3(d_vec, u);
    let c = dot3(u, u);
    let d = dot3(d_vec, w);
    let e = dot3(u, w);
    #[expect(
        clippy::suspicious_operation_groupings,
        reason = "Gram matrix determinant a*c - b*b for ray-segment distance"
    )]
    let den = a * c - b * b;
    let (tc, sc) = if den > 1.0e-12 {
        let tc0 = ((b * e - c * d) / den).clamp(t_min, t_max);
        let sc0 = ((b * tc0 + e) / c.max(1.0e-12)).clamp(0.0, 1.0);
        (((b * sc0 - d) / a.max(1.0e-12)).clamp(t_min, t_max), sc0)
    } else {
        let sc0 = ((b * t_min + e) / c.max(1.0e-12)).clamp(0.0, 1.0);
        (((b * sc0 - d) / a.max(1.0e-12)).clamp(t_min, t_max), sc0)
    };
    let rx = (o[0] + tc * d_vec[0]) - (a_pt[0] + sc * u[0]);
    let ry = (o[1] + tc * d_vec[1]) - (a_pt[1] + sc * u[1]);
    let rz = (o[2] + tc * d_vec[2]) - (a_pt[2] + sc * u[2]);
    (rx * rx + ry * ry + rz * rz, sc)
}

#[expect(
    clippy::too_many_lines,
    clippy::imprecise_flops,
    reason = "single shading kernel mirrored line-for-line against reactor_rt.cu"
)]
fn trace_single_ray(
    scene: SceneKind,
    o: [f64; 3],
    d_vec: [f64; 3],
    rod_ins: f64,
    tracks: &TrackletBuffer,
) -> [f64; 3] {
    let vz = (0.5 + 0.5 * d_vec[2]).clamp(0.0, 1.0);
    let (bg_r, bg_g, bg_b) = match scene {
        SceneKind::Spx => (0.004 + vz * 0.006, 0.006 + vz * 0.009, 0.012 + vz * 0.018),
        SceneKind::Pwr => (0.001 + vz * 0.002, 0.004 + vz * 0.009, 0.018 + vz * 0.036),
    };
    let t_max = 18.0;
    let mut t = 0.0;
    let mut hit_t = t_max;
    let mut hit_mat = 0_i32;
    let mut hit_temp = 700.0;
    let mut hit_glow = 0.0;
    for _ in 0..320 {
        let p = [
            o[0] + t * d_vec[0],
            o[1] + t * d_vec[1],
            o[2] + t * d_vec[2],
        ];
        let (d, m, temp, glow) = eval_scene(scene, p, rod_ins);
        if d < 0.0032 {
            hit_t = t;
            hit_mat = m;
            hit_temp = temp;
            hit_glow = glow;
            break;
        }
        let rr_xy = (p[0] * p[0] + p[1] * p[1]).sqrt();
        let cap = if rr_xy < 3.6 && p[2] > -0.95 && p[2] < 2.25 {
            0.022
        } else {
            0.65
        };
        t += (d * 0.55).clamp(0.008, cap);
        if t > t_max {
            break;
        }
    }

    let (mut col_r, mut col_g, mut col_b) = (bg_r, bg_g, bg_b);
    if hit_mat > 0 {
        let hp = [
            o[0] + hit_t * d_vec[0],
            o[1] + hit_t * d_vec[1],
            o[2] + hit_t * d_vec[2],
        ];
        let n = eval_normal(scene, hp, rod_ins);
        let l1 = [0.58, 0.42, 0.70];
        let l2 = [-0.62, -0.58, 0.52];
        let diff1 = dot3(n, l1).max(0.0);
        let diff2 = dot3(n, l2).max(0.0);
        let ndv = (-dot3(n, d_vec)).clamp(0.0, 1.0);
        let fres = (1.0 - ndv).powi(3);
        let h1 = [l1[0] - d_vec[0], l1[1] - d_vec[1], l1[2] - d_vec[2]];
        let h1n = dot3(h1, h1).sqrt().max(1.0e-18);
        let spec = (dot3(n, [h1[0] / h1n, h1[1] / h1n, h1[2] / h1n]).max(0.0)).powi(42);

        match scene {
            SceneKind::Spx => {
                let er = planck_rgb(hit_temp, hit_glow);
                match hit_mat {
                    1 => {
                        col_r = 0.14 * (0.25 + diff1) + er[0];
                        col_g = 0.07 * (0.25 + diff1) + er[1];
                        col_b = 0.04 * (0.25 + diff1) + er[2];
                    }
                    2 => {
                        col_r = (0.14 + 0.05 * diff2) * (0.20 + 0.80 * diff1)
                            + 0.42 * spec
                            + 0.14 * fres
                            + er[0] * 0.42;
                        col_g = (0.16 + 0.06 * diff2) * (0.20 + 0.80 * diff1)
                            + 0.44 * spec
                            + 0.16 * fres
                            + er[1] * 0.42;
                        col_b = (0.19 + 0.08 * diff2) * (0.20 + 0.80 * diff1)
                            + 0.48 * spec
                            + 0.24 * fres
                            + er[2] * 0.42;
                    }
                    3 => {
                        col_r = 0.05 * (0.20 + diff1) + 0.34 * spec + 0.06 * fres;
                        col_g = 0.06 * (0.20 + diff1) + 0.36 * spec + 0.08 * fres;
                        col_b = 0.08 * (0.20 + diff1) + 0.42 * spec + 0.14 * fres;
                    }
                    4 => {
                        col_r = 0.08 * (0.18 + 0.82 * diff1)
                            + 0.03 * diff2
                            + 0.40 * spec
                            + 0.10 * fres;
                        col_g = 0.10 * (0.18 + 0.82 * diff1)
                            + 0.04 * diff2
                            + 0.42 * spec
                            + 0.14 * fres;
                        col_b = 0.13 * (0.18 + 0.82 * diff1)
                            + 0.06 * diff2
                            + 0.48 * spec
                            + 0.22 * fres;
                    }
                    5 => {
                        col_r = 0.12 * (0.22 + 0.78 * diff1) + 0.16 * er[0] + 0.10 * spec;
                        col_g = 0.10 * (0.22 + 0.78 * diff1) + 0.16 * er[1] + 0.10 * spec;
                        col_b = 0.09 * (0.22 + 0.78 * diff1) + 0.16 * er[2] + 0.10 * spec;
                    }
                    _ => {
                        col_r = 0.12 * (0.22 + 0.78 * diff1) + 0.44 * spec + 0.12 * fres;
                        col_g = 0.14 * (0.22 + 0.78 * diff1) + 0.46 * spec + 0.16 * fres;
                        col_b = 0.18 * (0.22 + 0.78 * diff1) + 0.52 * spec + 0.24 * fres;
                    }
                }
            }
            SceneKind::Pwr => {
                match hit_mat {
                    1 => {
                        col_r = 0.04 * (0.20 + diff1) + 0.24 * spec + 0.06 * hit_glow;
                        col_g = 0.07 * (0.20 + diff1) + 0.34 * spec + 0.34 * hit_glow;
                        col_b = 0.12 * (0.20 + diff1) + 0.46 * spec + 1.55 * hit_glow;
                    }
                    2 => {
                        col_r = 0.10 * (0.20 + 0.80 * diff1) + 0.44 * spec + 0.05 * fres;
                        col_g = 0.13 * (0.20 + 0.80 * diff1) + 0.48 * spec + 0.16 * fres;
                        col_b = 0.19 * (0.20 + 0.80 * diff1) + 0.58 * spec + 0.38 * fres;
                    }
                    _ => {
                        col_r = 0.03 * (0.20 + diff1) + 0.22 * spec + 0.03 * fres;
                        col_g = 0.04 * (0.20 + diff1) + 0.26 * spec + 0.08 * fres;
                        col_b = 0.06 * (0.20 + diff1) + 0.34 * spec + 0.18 * fres;
                    }
                }
                let w_att = (-0.075 * hit_t).exp();
                col_r = col_r * w_att + bg_r * (1.0 - w_att);
                col_g = col_g * (0.35 + 0.65 * w_att) + bg_g * (1.0 - w_att);
                col_b = col_b * (0.55 + 0.45 * w_att) + bg_b * (1.0 - w_att);
            }
        }
    }

    let vol_dt = hit_t.min(9.5) / 28.0;
    let scram_f = match scene {
        SceneKind::Spx => 1.0 - 0.72 * rod_ins.powf(1.15),
        SceneKind::Pwr => 1.0 - 0.72 * rod_ins.powf(1.10),
    };
    for vi in 0_u32..28_u32 {
        let vt = (f64::from(vi) + 0.5) * vol_dt;
        let px = o[0] + vt * d_vec[0];
        let py = o[1] + vt * d_vec[1];
        let pz = o[2] + vt * d_vec[2];
        let rr2 = px * px + py * py;
        match scene {
            SceneKind::Spx => {
                if rr2 < 6.4
                    && pz.abs() < 0.95
                    && py.atan2(px).abs() < SPX_CUTAWAY_HALF_RAD
                {
                    let g =
                        (-rr2 * 0.42 - pz * pz * 2.6).exp() * 0.085 * scram_f * vol_dt;
                    col_r += g * 1.45;
                    col_g += g * 0.72;
                    col_b += g * 0.24;
                }
            }
            SceneKind::Pwr => {
                if rr2 < 3.4 && pz.abs() < 1.35 {
                    let g =
                        (-rr2 * 0.92 - pz * pz * 1.25).exp() * 0.19 * scram_f * vol_dt;
                    col_r += g * 0.06;
                    col_g += g * 0.42;
                    col_b += g * 2.15;
                }
            }
        }
    }

    let n_tr = tracks.len();
    for k in 0..n_tr {
        let w = tracks.intensity.get(k).copied().unwrap_or(0.0);
        if w <= 0.002 {
            continue;
        }
        let a_pt = [
            tracks.x0.get(k).copied().unwrap_or(0.0),
            tracks.y0.get(k).copied().unwrap_or(0.0),
            tracks.z0.get(k).copied().unwrap_or(0.0),
        ];
        let b_pt = [
            tracks.x1.get(k).copied().unwrap_or(0.0),
            tracks.y1.get(k).copied().unwrap_or(0.0),
            tracks.z1.get(k).copied().unwrap_or(0.0),
        ];
        let (d2, s_pos) = ray_seg_dist2(o, d_vec, 0.0, hit_t, a_pt, b_pt);
        let d2_head = seg_dist2(
            b_pt,
            o,
            [
                o[0] + hit_t * d_vec[0],
                o[1] + hit_t * d_vec[1],
                o[2] + hit_t * d_vec[2],
            ],
        );
        let core = (-d2 / 0.00018).exp() * (0.28 + 0.72 * s_pos);
        let halo = (-d2 / 0.0018).exp() * 0.28;
        let head = (-d2_head / 0.00048).exp() * 1.65;
        let lum = w * (core + halo + head) * 1.25;
        match tracks.kind.get(k).copied().unwrap_or(0) {
            TRACK_FAST => {
                col_r += lum * 1.05;
                col_g += lum * 0.92;
                col_b += lum * 1.35;
            }
            TRACK_SCATTER => {
                col_r += lum * 1.35;
                col_g += lum * 0.88;
                col_b += lum * 0.26;
            }
            _ => {
                col_r += lum * 0.22;
                col_g += lum * 0.88;
                col_b += lum * 1.45;
            }
        }
    }

    [col_r, col_g, col_b]
}

// - tile renderer section                                                            - //

/// Renders a horizontal tile `[row_start .. row_start + tile_height)` on multi-core CPU.
///
/// # Errors
/// Returns [`McError`] on invalid dimensions or RNG stream exhaustion.
pub fn render_tile_cpu(
    cfg: &crate::scene::ReactorConfig,
    tracks: &TrackletBuffer,
    row_start: usize,
    tile_height: usize,
) -> Result<FrameBuffer, McError> {
    if cfg.width == 0
        || cfg.height == 0
        || tile_height == 0
        || row_start + tile_height > cfg.height
    {
        return Err(McError::Geometry("invalid reactor tile bounds".to_owned()));
    }
    let cam = build_camera(cfg);
    let w_u64 = u64::try_from(cfg.width).unwrap_or(1);
    let h_u64 = u64::try_from(cfg.height).unwrap_or(1);
    let spp_u64 = u64::from(cfg.spp.max(1));
    let wf = f64::from(u32::try_from(cfg.width).unwrap_or(1));
    let hf = f64::from(u32::try_from(cfg.height).unwrap_or(1));
    let inv_spp = 1.0 / f64::from(cfg.spp.max(1));

    let mut rgb = vec![[0.0_f64; 3]; cfg.width * tile_height];
    let n_threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(tile_height);
    let rows_per_chunk = tile_height.div_ceil(n_threads);
    let total_rays = h_u64
        .saturating_mul(w_u64)
        .saturating_mul(spp_u64)
        .saturating_mul(cfg.frame_index.saturating_add(1));
    let alloc = StreamAllocator::new(16, total_rays.max(1))?;

    std::thread::scope(|scope| {
        for (ci, chunk) in rgb.chunks_mut(rows_per_chunk * cfg.width).enumerate() {
            let y0 = row_start + ci * rows_per_chunk;
            let width = cfg.width;
            let scene = cfg.scene;
            let rod_ins = cfg.rod_insertion;
            let spp = cfg.spp.max(1);
            let frame_idx = cfg.frame_index;
            let seed = cfg.seed;
            let alloc_ref = &alloc;
            scope.spawn(move || {
                let n_rows = chunk.len() / width;
                for ly in 0..n_rows {
                    let py = y0 + ly;
                    let py_u64 = u64::try_from(py).unwrap_or(0);
                    for px in 0..width {
                        let px_u64 = u64::try_from(px).unwrap_or(0);
                        let mut acc = [0.0_f64; 3];
                        for s in 0..spp {
                            let ray_id = ((frame_idx * h_u64 + py_u64) * w_u64 + px_u64)
                                * spp_u64
                                + u64::from(s);
                            let (jx, jy) = if let Ok(r) = alloc_ref.allocate(0, ray_id)
                                && let Ok(mut rng) = SplitMix64::from_range(seed, &r)
                            {
                                (
                                    rng.next_f64().unwrap_or(0.5),
                                    rng.next_f64().unwrap_or(0.5),
                                )
                            } else {
                                (0.5, 0.5)
                            };
                            let u = (f64::from(u32::try_from(px).unwrap_or(0)) + jx) / wf
                                * 2.0
                                - 1.0;
                            let v = 1.0
                                - (f64::from(u32::try_from(py).unwrap_or(0)) + jy) / hf
                                    * 2.0;
                            let rx = cam.fwd[0]
                                + u * cam.half_w * cam.right[0]
                                + v * cam.half_h * cam.up[0];
                            let ry = cam.fwd[1]
                                + u * cam.half_w * cam.right[1]
                                + v * cam.half_h * cam.up[1];
                            let rz = cam.fwd[2]
                                + u * cam.half_w * cam.right[2]
                                + v * cam.half_h * cam.up[2];
                            let inv =
                                1.0 / (rx * rx + ry * ry + rz * rz).sqrt().max(1.0e-30);
                            let col = trace_single_ray(
                                scene,
                                cam.eye,
                                [rx * inv, ry * inv, rz * inv],
                                rod_ins,
                                tracks,
                            );
                            acc[0] += col[0];
                            acc[1] += col[1];
                            acc[2] += col[2];
                        }
                        if let Some(slot) = chunk.get_mut(ly * width + px) {
                            *slot =
                                [acc[0] * inv_spp, acc[1] * inv_spp, acc[2] * inv_spp];
                        }
                    }
                }
            });
        }
    });

    Ok(FrameBuffer {
        width: cfg.width,
        height: tile_height,
        rgb,
    })
}

/// Renders a full reactor frame on multi-core CPU with generated MC tracklets.
///
/// # Examples
///
/// ```
/// use atome_reactor_rt::scene::{ReactorConfig, SceneKind};
/// use atome_reactor_rt::trace::{compare_frames, render_frame_cpu};
///
/// let mut cfg = ReactorConfig::parity_default(SceneKind::Spx);
/// cfg.width = 4;
/// cfg.height = 4;
/// cfg.spp = 1;
/// let first = render_frame_cpu(&cfg)?;
/// let second = render_frame_cpu(&cfg)?;
/// assert_eq!(first.rgb.len(), 16);
/// assert_eq!(compare_frames(&first, &second)?.max_ulp_diff, 0);
/// # Ok::<(), atome_mc_kernel::error::McError>(())
/// ```
///
/// # Errors
/// Returns [`McError`] if scene generation or rendering fails.
pub fn render_frame_cpu(
    cfg: &crate::scene::ReactorConfig,
) -> Result<FrameBuffer, McError> {
    let tracks =
        generate_tracklets(cfg.scene, cfg.seed, cfg.time_phase, cfg.rod_insertion)?;
    render_tile_cpu(cfg, &tracks, 0, cfg.height)
}

// - bloom, tone-mapping, and I/O section                                             - //

/// Applies lightweight separable Gaussian bright-pass bloom in place.
pub fn apply_bloom_inplace(frame: &mut FrameBuffer) {
    let w = frame.width;
    let h = frame.height;
    if w < 4 || h < 4 {
        return;
    }
    let bw = (w / 4).max(2);
    let bh = (h / 4).max(2);
    let mut b_buf = vec![[0.0_f64; 3]; bw * bh];
    for by in 0..bh {
        let sy = (by * h) / bh;
        for bx in 0..bw {
            let sx = (bx * w) / bw;
            let px = frame.rgb.get(sy * w + sx).copied().unwrap_or([0.0; 3]);
            let peak = px[0].max(px[1]).max(px[2]);
            if peak > 0.72 {
                let k = (peak - 0.72) / peak.max(1.0e-9);
                if let Some(dst) = b_buf.get_mut(by * bw + bx) {
                    *dst = [px[0] * k, px[1] * k, px[2] * k];
                }
            }
        }
    }
    let mut tmp = vec![[0.0_f64; 3]; bw * bh];
    let weights = [0.06, 0.14, 0.22, 0.26, 0.22, 0.14, 0.06];
    for by in 0..bh {
        for bx in 0..bw {
            let mut sum = [0.0_f64; 3];
            for (ki, &wt) in weights.iter().enumerate() {
                let off = i32::try_from(ki).unwrap_or(0) - 3;
                let xx = (i32::try_from(bx).unwrap_or(0) + off)
                    .clamp(0, i32::try_from(bw - 1).unwrap_or(0));
                let ux = usize::try_from(xx).unwrap_or(0);
                let p = b_buf.get(by * bw + ux).copied().unwrap_or([0.0; 3]);
                sum[0] += p[0] * wt;
                sum[1] += p[1] * wt;
                sum[2] += p[2] * wt;
            }
            if let Some(dst) = tmp.get_mut(by * bw + bx) {
                *dst = sum;
            }
        }
    }
    for by in 0..bh {
        for bx in 0..bw {
            let mut sum = [0.0_f64; 3];
            for (ki, &wt) in weights.iter().enumerate() {
                let off = i32::try_from(ki).unwrap_or(0) - 3;
                let yy = (i32::try_from(by).unwrap_or(0) + off)
                    .clamp(0, i32::try_from(bh - 1).unwrap_or(0));
                let uy = usize::try_from(yy).unwrap_or(0);
                let p = tmp.get(uy * bw + bx).copied().unwrap_or([0.0; 3]);
                sum[0] += p[0] * wt;
                sum[1] += p[1] * wt;
                sum[2] += p[2] * wt;
            }
            if let Some(dst) = b_buf.get_mut(by * bw + bx) {
                *dst = sum;
            }
        }
    }
    for py in 0..h {
        let by = ((py * bh) / h).min(bh - 1);
        for px in 0..w {
            let bx = ((px * bw) / w).min(bw - 1);
            let bl = b_buf.get(by * bw + bx).copied().unwrap_or([0.0; 3]);
            if let Some(dst) = frame.rgb.get_mut(py * w + px) {
                dst[0] += bl[0] * 0.42;
                dst[1] += bl[1] * 0.42;
                dst[2] += bl[2] * 0.42;
            }
        }
    }
}

#[inline]
fn aces_filmic(x: f64) -> f64 {
    let v = x.max(0.0);
    ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0)
}

#[inline]
fn unit_to_u8(x: f64) -> u8 {
    let v = x.clamp(0.0, 1.0);
    let mut lo = 0_u16;
    let mut hi = 255_u16;
    for _ in 0..8 {
        let mid = (lo + hi).div_ceil(2);
        if f64::from(mid) / 255.0 <= v {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    u8::try_from(lo).unwrap_or(255)
}

/// Encodes a [`FrameBuffer`] as deterministic binary PPM P6 bytes.
///
/// # Examples
///
/// ```
/// use atome_reactor_rt::scene::ToneMapMode;
/// use atome_reactor_rt::trace::{FrameBuffer, encode_ppm_p6};
///
/// let frame = FrameBuffer {
///     width: 2,
///     height: 1,
///     rgb: vec![[0.5, 0.25, 0.1], [1.0, 1.0, 1.0]],
/// };
/// let bytes = encode_ppm_p6(&frame, 1.0, ToneMapMode::LuptonAsinh);
/// assert!(bytes.starts_with(b"P6\n2 1\n255\n"));
/// assert_eq!(bytes.len(), b"P6\n2 1\n255\n".len() + 6);
/// ```
#[must_use]
pub fn encode_ppm_p6(
    frame: &FrameBuffer,
    exposure: f64,
    tonemap: ToneMapMode,
) -> Vec<u8> {
    let header = format!("P6\n{} {}\n255\n", frame.width, frame.height);
    let mut out = Vec::with_capacity(header.len() + frame.rgb.len() * 3);
    out.extend_from_slice(header.as_bytes());
    for &px in &frame.rgb {
        let (r, g, b) = (
            (px[0] * exposure).max(0.0),
            (px[1] * exposure).max(0.0),
            (px[2] * exposure).max(0.0),
        );
        let mapped = match tonemap {
            ToneMapMode::AcesFilmic => [aces_filmic(r), aces_filmic(g), aces_filmic(b)],
            ToneMapMode::LuptonAsinh => {
                let lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
                let s = if lum > 1.0e-12 {
                    (lum * 3.8_f64).asinh() / (lum * 3.8_f64.asinh())
                } else {
                    0.0
                };
                [
                    (r * s).clamp(0.0, 1.0),
                    (g * s).clamp(0.0, 1.0),
                    (b * s).clamp(0.0, 1.0),
                ]
            }
        };
        out.push(unit_to_u8(mapped[0].sqrt()));
        out.push(unit_to_u8(mapped[1].sqrt()));
        out.push(unit_to_u8(mapped[2].sqrt()));
    }
    out
}

/// Writes binary PPM P6 bytes atomically to `path`.
///
/// # Errors
/// Returns [`io::Error`] if directory creation or writing fails.
pub fn write_ppm_file(path: &Path, ppm_bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("ppm.tmp");
    let mut w = BufWriter::new(File::create(&tmp)?);
    w.write_all(ppm_bytes)?;
    w.flush()?;
    drop(w);
    fs::rename(&tmp, path)
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::ReactorConfig;

    #[test]
    fn spx_and_pwr_cpu_render_finite_and_deterministic() -> Result<(), McError> {
        for scene in [SceneKind::Spx, SceneKind::Pwr] {
            let cfg = ReactorConfig::parity_default(scene);
            let a = render_frame_cpu(&cfg)?;
            let b = render_frame_cpu(&cfg)?;
            let cmp = compare_frames(&a, &b)?;
            assert_eq!(cmp.max_ulp_diff, 0);
            for px in &a.rgb {
                assert!(px[0].is_finite() && px[1].is_finite() && px[2].is_finite());
            }
        }
        Ok(())
    }

    #[test]
    fn tile_split_matches_full_frame_bit_exact() -> Result<(), McError> {
        let cfg = ReactorConfig::parity_default(SceneKind::Spx);
        let tr =
            generate_tracklets(cfg.scene, cfg.seed, cfg.time_phase, cfg.rod_insertion)?;
        let full = render_tile_cpu(&cfg, &tr, 0, cfg.height)?;
        let top = render_tile_cpu(&cfg, &tr, 0, 9)?;
        let bot = render_tile_cpu(&cfg, &tr, 9, cfg.height - 9)?;
        let mut merged = Vec::with_capacity(cfg.width * cfg.height);
        merged.extend_from_slice(&top.rgb);
        merged.extend_from_slice(&bot.rgb);
        let tiled = FrameBuffer {
            width: cfg.width,
            height: cfg.height,
            rgb: merged,
        };
        assert_eq!(compare_frames(&full, &tiled)?.max_ulp_diff, 0);
        Ok(())
    }

    #[test]
    fn scram_insertion_depresses_core_flux() -> Result<(), McError> {
        let mut open = ReactorConfig::parity_default(SceneKind::Spx);
        open.rod_insertion = 0.0;
        let mut ari = open.clone();
        ari.rod_insertion = 1.0;
        let f_open = render_frame_cpu(&open)?;
        let f_ari = render_frame_cpu(&ari)?;
        let sum =
            |fb: &FrameBuffer| -> f64 { fb.rgb.iter().map(|p| p[0] + p[1] + p[2]).sum() };
        assert!(sum(&f_open) > sum(&f_ari));
        Ok(())
    }
}
