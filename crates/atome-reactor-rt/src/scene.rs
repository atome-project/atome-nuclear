// SPDX-License-Identifier: MIT

//! # Reactor scene descriptors, geometry classifiers, and orbit camera

use std::f64::consts::PI;

// - enums and configuration section                                                  - //

/// Selectable 3D nuclear reactor visualization scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SceneKind {
    /// Superphénix 919-SA hexagonal MOX core with 120° cutaway and live SCRAM.
    #[default]
    Spx,
    /// PWR 17×17 fuel assembly submerged in a Cherenkov water pool.
    Pwr,
}

impl SceneKind {
    /// Numeric identifier passed to `reactor_rt.cu`.
    #[must_use]
    pub const fn id(self) -> u32 {
        match self {
            Self::Spx => 0,
            Self::Pwr => 1,
        }
    }

    /// Lowercase CLI slug.
    #[must_use]
    pub const fn slug(self) -> &'static str {
        match self {
            Self::Spx => "spx",
            Self::Pwr => "pwr",
        }
    }
}

/// Display tone-mapping operator applied to linear HDR radiance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToneMapMode {
    /// Lupton astronomical `asinh` stretch preserving Cherenkov & Planck hues.
    #[default]
    LuptonAsinh,
    /// Narkowicz ACES filmic tone-mapping curve.
    AcesFilmic,
}

/// Complete deterministic render configuration for one frame or tile.
///
/// # Examples
///
/// ```
/// use atome_reactor_rt::scene::{ReactorConfig, SceneKind, build_camera};
///
/// let cfg = ReactorConfig::parity_default(SceneKind::Spx);
/// assert_eq!(cfg.scene.slug(), "spx");
/// assert_eq!((cfg.width, cfg.height), (32, 18));
/// let cam = build_camera(&cfg);
/// assert!(cam.half_w > cam.half_h);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ReactorConfig {
    /// Reactor scene (`Spx` or `Pwr`).
    pub scene: SceneKind,
    /// Image width in pixels.
    pub width: usize,
    /// Image height in pixels.
    pub height: usize,
    /// Samples per pixel.
    pub spp: u32,
    /// Camera distance from core center.
    pub cam_radius: f64,
    /// Camera azimuth angle `[rad]` around the `+Z` core axis.
    pub cam_az: f64,
    /// Camera elevation angle `[rad]` above the midplane.
    pub cam_el: f64,
    /// Vertical field of view `[rad]`.
    pub fov_y_rad: f64,
    /// Control-rod insertion fraction in `[0.0, 1.0]` (`0.0` withdrawn, `1.0` ARI).
    pub rod_insertion: f64,
    /// Normalized animation phase in `[0.0, 1.0]` driving live MC tracklets.
    pub time_phase: f64,
    /// Deterministic master RNG seed.
    pub seed: u64,
    /// Logical frame ordinal for stream-disjoint rendering.
    pub frame_index: u64,
    /// Linear HDR exposure multiplier.
    pub exposure: f64,
    /// Tone-mapping operator.
    pub tonemap: ToneMapMode,
    /// Apply separable pyramid bloom to bright emission.
    pub bloom: bool,
}

impl ReactorConfig {
    /// Default 4K hero preset tailored for `scene`.
    #[must_use]
    pub fn hero_default(scene: SceneKind) -> Self {
        let (cam_radius, cam_az, cam_el, fov_y_rad, rod_insertion, exposure) = match scene
        {
            SceneKind::Spx => (8.65, 0.18, 0.42, 0.58, 0.15, 0.92),
            SceneKind::Pwr => (5.75, 0.52, 0.30, 0.56, 0.20, 0.95),
        };
        Self {
            scene,
            width: 3840,
            height: 2160,
            spp: 64,
            cam_radius,
            cam_az,
            cam_el,
            fov_y_rad,
            rod_insertion,
            time_phase: 0.35,
            seed: 0x5058_2026_0001_u64,
            frame_index: 0,
            exposure,
            tonemap: ToneMapMode::LuptonAsinh,
            bloom: true,
        }
    }

    /// Tiny deterministic parity preset shared by CPU and CUDA tests.
    #[must_use]
    pub fn parity_default(scene: SceneKind) -> Self {
        Self {
            width: 32,
            height: 18,
            spp: 2,
            bloom: false,
            ..Self::hero_default(scene)
        }
    }
}

// - camera basis section                                                             - //

/// Right-handed `+Z`-up pinhole camera basis derived from [`ReactorConfig`].
#[derive(Debug, Clone, Copy)]
pub struct CameraBasis {
    /// Camera eye position `(x, y, z)`.
    pub eye: [f64; 3],
    /// Unit forward vector.
    pub fwd: [f64; 3],
    /// Unit right vector.
    pub right: [f64; 3],
    /// Unit up vector.
    pub up: [f64; 3],
    /// Half image plane width at unit depth.
    pub half_w: f64,
    /// Half image plane height at unit depth.
    pub half_h: f64,
}

/// Normalizes a 3-vector, returning `[1, 0, 0]` if degenerate.
#[inline]
#[must_use]
pub fn normalize3(v: [f64; 3]) -> [f64; 3] {
    let n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
    if !n2.is_finite() || n2 <= 1.0e-30 {
        return [1.0, 0.0, 0.0];
    }
    let inv = 1.0 / n2.sqrt();
    [v[0] * inv, v[1] * inv, v[2] * inv]
}

/// Builds the `+Z`-up pinhole camera basis for `cfg`.
///
/// # Examples
///
/// ```
/// use atome_reactor_rt::scene::{ReactorConfig, SceneKind, build_camera};
///
/// let cfg = ReactorConfig::hero_default(SceneKind::Pwr);
/// let cam = build_camera(&cfg);
/// let fwd_len =
///     (cam.fwd[0].powi(2) + cam.fwd[1].powi(2) + cam.fwd[2].powi(2)).sqrt();
/// assert!((fwd_len - 1.0).abs() < 1.0e-12);
/// ```
#[must_use]
pub fn build_camera(cfg: &ReactorConfig) -> CameraBasis {
    let ce = cfg.cam_el.cos();
    let se = cfg.cam_el.sin();
    let ca = cfg.cam_az.cos();
    let sa = cfg.cam_az.sin();
    let look_z = match cfg.scene {
        SceneKind::Spx => 0.18,
        SceneKind::Pwr => 0.12,
    };
    let eye = [
        cfg.cam_radius * ce * ca,
        cfg.cam_radius * ce * sa,
        look_z + cfg.cam_radius * se,
    ];
    let fwd = normalize3([-eye[0], -eye[1], look_z - eye[2]]);
    let right = normalize3([fwd[1], -fwd[0], 0.0]);
    let up = normalize3([
        right[1] * fwd[2] - right[2] * fwd[1],
        right[2] * fwd[0] - right[0] * fwd[2],
        right[0] * fwd[1] - right[1] * fwd[0],
    ]);
    let half_h = (0.5 * cfg.fov_y_rad).tan();
    let wf = f64::from(u32::try_from(cfg.width.max(1)).unwrap_or(1));
    let hf = f64::from(u32::try_from(cfg.height.max(1)).unwrap_or(1));
    let half_w = half_h * (wf / hf);
    CameraBasis {
        eye,
        fwd,
        right,
        up,
        half_w,
        half_h,
    }
}

/// Computes the smooth camera azimuth and rod insertion for animation frame `frame`.
#[must_use]
pub fn animate_frame_params(
    scene: SceneKind,
    frame: u32,
    total_frames: u32,
) -> (f64, f64, f64) {
    let denom = f64::from(total_frames.max(1));
    let t = f64::from(frame) / denom;
    match scene {
        SceneKind::Spx => {
            // Sweeps smoothly across the front 120° cutaway while rods drop CMP -> ARI.
            let az = -0.32 + 0.64 * (t * PI).sin() - 0.14 * (t * 2.0 * PI).sin();
            let smooth = ((t - 0.15) / 0.65).clamp(0.0, 1.0);
            let rod = smooth * smooth * (3.0 - 2.0 * smooth);
            (az, rod, t)
        }
        SceneKind::Pwr => {
            // Slow majestic orbit around the 17x17 Cherenkov pool while rods withdraw.
            let az = 0.25 + 2.0 * PI * t;
            let smooth = ((t - 0.10) / 0.55).clamp(0.0, 1.0);
            let rod = 0.85 * (1.0 - smooth * smooth * (3.0 - 2.0 * smooth));
            (az, rod, t)
        }
    }
}

// - lattice geometry constants section                                               - //

/// Superphénix flat-to-flat hexagonal pitch `[m]` (scaled to `1.0` scene unit = `1 m`).
pub const SPX_HEX_PITCH: f64 = 0.185;

/// Superphénix active core half-height `[m]` (`[-0.55, +0.55]`).
pub const SPX_CORE_HALF_H: f64 = 0.55;

/// Superphénix total assembly height including axial blankets `[m]`.
pub const SPX_TOTAL_HALF_H: f64 = 0.92;

/// Cutaway wedge half-angle `[rad]` (`±60°` = `120°` open front wedge).
pub const SPX_CUTAWAY_HALF_RAD: f64 = PI / 3.0;

/// Returns `true` when axial hex coordinate `(q, r)` belongs to one of the 24 control rods.
///
/// # Examples
///
/// ```
/// use atome_reactor_rt::scene::spx_is_control_rod;
///
/// assert!(spx_is_control_rod(2, 0));
/// assert!(!spx_is_control_rod(0, 0));
/// ```
#[must_use]
pub const fn spx_is_control_rod(q: i32, r: i32) -> bool {
    let abs_q = q.abs();
    let abs_r = r.abs();
    let abs_s = (q + r).abs();
    let ring = if abs_q >= abs_r && abs_q >= abs_s {
        abs_q
    } else if abs_r >= abs_s {
        abs_r
    } else {
        abs_s
    };
    // 3 inner SAC + 6 ring-4 SCP + 12 ring-8 SCP + 3 outer SCP = 24 absorbers
    if ring == 2 && (q == 2 || q == -2 || r == 2) && (q == 0 || r == 0 || q + r == 0) {
        return true;
    }
    if ring == 4
        && ((q == 0 && abs_r == 4)
            || (r == 0 && abs_q == 4)
            || (q + r == 0 && abs_q == 4))
    {
        return true;
    }
    if ring == 8
        && ((q == 0 && abs_r == 8)
            || (r == 0 && abs_q == 8)
            || (q + r == 0 && abs_q == 8)
            || (q == 4 && r == 4)
            || (q == -4 && r == -4)
            || (q == 4 && r == -8)
            || (q == -4 && r == 8)
            || (q == 8 && r == -4)
            || (q == -8 && r == 4))
    {
        return true;
    }
    false
}

/// Converts axial hex coordinates `(q, r)` to planar `(x, y)` coordinates.
#[inline]
#[must_use]
pub fn spx_axial_to_xy(q: i32, r: i32) -> [f64; 2] {
    let qf = f64::from(q);
    let rf = f64::from(r);
    let sqrt3 = 3.0_f64.sqrt();
    let x = SPX_HEX_PITCH * (qf + 0.5 * rf);
    let y = SPX_HEX_PITCH * (0.5 * sqrt3 * rf);
    [x, y]
}

/// Returns `true` when `(ix, iy)` in `0..17 × 0..17` is a PWR guide-tube / RCCA rod cell.
///
/// # Examples
///
/// ```
/// use atome_reactor_rt::scene::pwr_is_guide_tube;
///
/// assert!(pwr_is_guide_tube(8, 8));
/// assert!(pwr_is_guide_tube(5, 5));
/// assert!(!pwr_is_guide_tube(0, 0));
/// ```
#[must_use]
pub const fn pwr_is_guide_tube(ix: i32, iy: i32) -> bool {
    // Standard Westinghouse 17x17 25-tube pattern (center instrument + 24 RCCA rods).
    if ix == 8 && iy == 8 {
        return true;
    }
    let dx = (ix - 8).abs();
    let dy = (iy - 8).abs();
    (dx == 0 && (dy == 3 || dy == 6))
        || (dy == 0 && (dx == 3 || dx == 6))
        || (dx == 3 && (dy == 3 || dy == 6))
        || (dx == 6 && dy == 3)
        || (dx == 5 && dy == 5)
}
