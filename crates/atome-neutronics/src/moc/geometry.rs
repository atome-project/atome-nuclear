// SPDX-License-Identifier: MIT

//! Cyclic modular 2D Method of Characteristics (MOC) ray tracing and geometry
//! discretization backed by verified ray-spacing and segment-table contracts
//! (`atome_nuclear_kernel::moc_rays`).

use std::f64::consts::{FRAC_PI_2, PI};

use atome_nuclear_kernel::moc_rays::{
    adjust_cyclic_ray_spacing, moc_angle_index_partner, moc_azimuthal_count,
    moc_volume_scale_factor, validate_moc_segment_table,
};

use crate::error::NeutronicsError;

// - constants section                                                                - //

/// Tabuchi-Yamamoto 3-point polar quadrature `sin(theta_p)` values (Yamamoto 2007).
pub const TY3_SIN_THETA: [f64; 3] = [0.166_648, 0.537_707, 0.932_954];

/// Tabuchi-Yamamoto 3-point polar quadrature weights (summing to `1.0`).
pub const TY3_WEIGHTS: [f64; 3] = [0.046_233, 0.283_619, 0.670_148];

// - structures section                                                               - //

/// Tabuchi-Yamamoto 3-point polar quadrature set for 2D MOC sweeps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PolarQuadrature {
    /// Sine of each polar angle (`sin(theta_p)`).
    pub sin_theta: [f64; 3],
    /// Normalized polar weights (`sum = 1.0`).
    pub weights: [f64; 3],
}

impl PolarQuadrature {
    // constructors
    /// Returns the exact Tabuchi-Yamamoto 3-point polar quadrature.
    #[must_use]
    pub const fn tabuchi_yamamoto_3() -> Self {
        Self {
            sin_theta: TY3_SIN_THETA,
            weights: TY3_WEIGHTS,
        }
    }

    // functions
    /// Sum of polar quadrature weights (`1.0`).
    #[must_use]
    pub fn weight_sum(&self) -> f64 {
        self.weights.iter().sum()
    }
}

impl Default for PolarQuadrature {
    fn default() -> Self {
        Self::tabuchi_yamamoto_3()
    }
}

/// Specification of a single square pin cell with optional concentric cylindrical rings.
#[derive(Clone, Debug, PartialEq)]
pub struct MocPinCellSpec {
    /// Square pin-cell pitch `[cm]`.
    pub pitch: f64,
    /// Strictly increasing concentric ring radii `[cm]` strictly less than `pitch / 2`.
    pub radii: Vec<f64>,
    /// Material IDs ordered inner-to-outer (`len == radii.len() + 1`).
    pub material_ids: Vec<usize>,
}

impl MocPinCellSpec {
    // constructors
    /// Creates a homogeneous square pin cell filled with `material_id`.
    #[must_use]
    pub fn homogeneous(pitch: f64, material_id: usize) -> Self {
        Self {
            pitch,
            radii: Vec::new(),
            material_ids: vec![material_id],
        }
    }

    /// Creates a concentric cylindrical pin cell (e.g. fuel / clad / moderator).
    #[must_use]
    pub fn concentric(pitch: f64, radii: Vec<f64>, material_ids: Vec<usize>) -> Self {
        Self {
            pitch,
            radii,
            material_ids,
        }
    }

    // functions
    /// Validates pitch, concentric radii ordering, and material ID array length.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on any geometric violation.
    pub fn validate(&self) -> Result<(), NeutronicsError> {
        if !self.pitch.is_finite() || self.pitch <= 0.0 {
            return Err(NeutronicsError::InvalidInput(
                "MocPinCellSpec pitch must be finite and > 0".to_owned(),
            ));
        }
        if self.material_ids.len() != self.radii.len() + 1 {
            return Err(NeutronicsError::InvalidInput(format!(
                "MocPinCellSpec material_ids len ({}) must equal radii len + 1 ({})",
                self.material_ids.len(),
                self.radii.len() + 1
            )));
        }
        let half = 0.5 * self.pitch;
        let mut prev = 0.0_f64;
        for &r in &self.radii {
            if !r.is_finite() || r <= prev || r >= half {
                return Err(NeutronicsError::InvalidInput(format!(
                    "MocPinCellSpec radius {r} must be strictly increasing in (0, {half})"
                )));
            }
            prev = r;
        }
        Ok(())
    }
}

/// Specification of an `nx x ny` rectangular lattice of square pin cells for 2D MOC.
#[derive(Clone, Debug, PartialEq)]
pub struct MocLatticeSpec {
    /// Number of pin cells along `x`.
    pub nx: usize,
    /// Number of pin cells along `y`.
    pub ny: usize,
    /// Uniform square pin-cell pitch `[cm]`.
    pub pitch: f64,
    /// Row-major (`iy * nx + ix`) pin-cell specifications.
    pub pins: Vec<MocPinCellSpec>,
    /// Number of half-circle azimuthal angles (even, `>= 2`; full circle is `2 * n_azim_half`).
    pub n_azim_half: usize,
    /// Requested ray spacing `[cm]` prior to cyclic boundary spacing adjustment.
    pub ray_spacing_req: f64,
    /// `true` for reflective boundary conditions; `false` for periodic boundary conditions.
    pub reflective: bool,
}

impl MocLatticeSpec {
    // functions
    /// Validates lattice dimensions, pin specs, azimuthal angle count, and spacing.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on invalid geometry or ray parameters.
    pub fn validate(&self) -> Result<(), NeutronicsError> {
        if self.nx == 0 || self.ny == 0 {
            return Err(NeutronicsError::InvalidInput(
                "MocLatticeSpec nx and ny must be >= 1".to_owned(),
            ));
        }
        if !self.pitch.is_finite() || self.pitch <= 0.0 {
            return Err(NeutronicsError::InvalidInput(
                "MocLatticeSpec pitch must be finite and > 0".to_owned(),
            ));
        }
        let expected_pins = self.nx.checked_mul(self.ny).ok_or_else(|| {
            NeutronicsError::InvalidInput("MocLatticeSpec pin count overflow".to_owned())
        })?;
        if self.pins.len() != expected_pins {
            return Err(NeutronicsError::InvalidInput(format!(
                "MocLatticeSpec pins len ({}) must equal nx * ny ({expected_pins})",
                self.pins.len()
            )));
        }
        for pin in &self.pins {
            pin.validate()?;
            if (pin.pitch - self.pitch).abs() > 1.0e-12 * self.pitch {
                return Err(NeutronicsError::InvalidInput(
                    "MocLatticeSpec pin pitch must match lattice pitch".to_owned(),
                ));
            }
        }
        if moc_azimuthal_count(self.n_azim_half).is_none()
            || !self.n_azim_half.is_multiple_of(2)
        {
            return Err(NeutronicsError::InvalidInput(format!(
                "MocLatticeSpec n_azim_half ({}) must be even and in 2..=MOC_MAX_N_HALF",
                self.n_azim_half
            )));
        }
        if !self.ray_spacing_req.is_finite() || self.ray_spacing_req <= 0.0 {
            return Err(NeutronicsError::InvalidInput(
                "MocLatticeSpec ray_spacing_req must be finite and > 0".to_owned(),
            ));
        }
        Ok(())
    }

    /// Total domain width `Lx = nx * pitch` `[cm]`.
    #[must_use]
    pub fn lx(&self) -> f64 {
        usize_to_f64(self.nx) * self.pitch
    }

    /// Total domain height `Ly = ny * pitch` `[cm]`.
    #[must_use]
    pub fn ly(&self) -> f64 {
        usize_to_f64(self.ny) * self.pitch
    }
}

/// Flat Source Region (FSR) metadata and volume-renormalization diagnostics.
#[derive(Clone, Debug, PartialEq)]
pub struct MocFsrRegion {
    /// Global FSR index (`0..n_fsr`).
    pub fsr_id: usize,
    /// Material cross-section index.
    pub material_id: usize,
    /// Owning pin cell index (`0..nx * ny`), or `None` for outer moderator regions.
    pub pin_id: Option<usize>,
    /// Exact analytic geometric area/volume `[cm^2]`.
    pub geom_volume: f64,
    /// Raw ray-tracked area/volume prior to renormalization `[cm^2]`.
    pub track_volume: f64,
    /// Volume renormalization scale factor `geom_volume / track_volume`.
    pub volume_scale: f64,
}

/// Single chord segment along a cyclic MOC characteristic ray.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MocRaySegment {
    /// Traversed FSR index.
    pub fsr_id: usize,
    /// Renormalized segment length `[cm]` in the 2D plane.
    pub length: f64,
}

/// Boundary condition applied to one outer edge of a 2D MOC rectangular lattice.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MocSideBc {
    /// Mirror reflection (zero net current).
    Reflective,
    /// Zero incoming angular flux (free/vacuum boundary).
    Vacuum,
    /// Periodic wrap-around to the opposite edge.
    Periodic,
}

/// Specification of a regular hexagonal fuel assembly lattice (e.g. 31, 91, or 271 pins).
#[derive(Clone, Debug, PartialEq)]
pub struct MocHexLatticeSpec {
    /// Number of hexagonal pin rings around the central pin (`5 -> 91`, `9 -> 271`).
    pub n_rings: usize,
    /// Pin-to-pin center pitch `[cm]`.
    pub pin_pitch_cm: f64,
    /// Assembly duct inner flat-to-flat distance `[cm]`.
    pub duct_flat_to_flat_cm: f64,
    /// Concentric pin outer radius `[cm]`.
    pub fuel_radius_cm: f64,
}

impl MocHexLatticeSpec {
    // functions
    /// Exact pin count `1 + 3 * n_rings * (n_rings + 1)`.
    #[must_use]
    pub const fn pin_count(&self) -> usize {
        1 + 3 * self.n_rings * (self.n_rings + 1)
    }

    /// Returns `(x, y)` coordinates `[cm]` of every hexagonal pin center around `(0, 0)`.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if pitch or duct dimensions are invalid.
    pub fn pin_centers_cm(&self) -> Result<Vec<(f64, f64)>, NeutronicsError> {
        if !self.pin_pitch_cm.is_finite()
            || self.pin_pitch_cm <= 0.0
            || !self.duct_flat_to_flat_cm.is_finite()
            || self.duct_flat_to_flat_cm <= 0.0
        {
            return Err(NeutronicsError::InvalidInput(
                "MocHexLatticeSpec dimensions must be finite and > 0".to_owned(),
            ));
        }
        let s3 = 3.0_f64.sqrt();
        let p = self.pin_pitch_cm;
        let nr = i32::try_from(self.n_rings).map_err(|_| {
            NeutronicsError::InvalidInput(
                "MocHexLatticeSpec n_rings overflows i32".to_owned(),
            )
        })?;
        let mut pts = Vec::with_capacity(self.pin_count());
        for q in -nr..=nr {
            let r_lo = (-nr).max(-q - nr);
            let r_hi = nr.min(-q + nr);
            for r in r_lo..=r_hi {
                let x = p * (f64::from(q) + 0.5 * f64::from(r));
                let y = p * (0.5 * s3 * f64::from(r));
                pts.push((x, y));
            }
        }
        Ok(pts)
    }
}

/// One cyclic modular ray with forward and backward boundary continuation links.
#[derive(Clone, Debug, PartialEq)]
pub struct MocRay {
    /// Half-circle azimuthal angle index (`0..n_azim_half`).
    pub azim_idx: usize,
    /// Normalized azimuthal-and-spacing weight `w_azim * delta_eff` `[cm]`.
    pub weight: f64,
    /// Effective adjusted azimuthal angle `[rad]` in `(0, pi/2)`.
    pub theta_eff: f64,
    /// Effective perpendicular track spacing `[cm]`.
    pub delta_eff: f64,
    /// Continuation ray index when exiting in the forward (`+Omega`) direction.
    pub fwd_next_ray: usize,
    /// Continuation direction (`0` = forward, `1` = backward) for forward exit.
    pub fwd_next_dir: u8,
    /// `true` if the forward continuation enters across a vacuum boundary (`psi_in = 0`).
    pub fwd_vacuum: bool,
    /// Continuation ray index when exiting in the backward (`-Omega`) direction.
    pub bwd_next_ray: usize,
    /// Continuation direction (`0` = forward, `1` = backward) for backward exit.
    pub bwd_next_dir: u8,
    /// `true` if the backward continuation enters across a vacuum boundary (`psi_in = 0`).
    pub bwd_vacuum: bool,
    /// Ordered chord segments from ray entry to ray exit.
    pub segments: Vec<MocRaySegment>,
}

/// Precomputed cyclic 2D MOC ray trace with verified flat CSR segment tables.
#[derive(Clone, Debug, PartialEq)]
pub struct MocRayTrace {
    /// Total number of Flat Source Regions.
    pub n_fsr: usize,
    /// Number of pin cells along `x`.
    pub nx: usize,
    /// Number of pin cells along `y`.
    pub ny: usize,
    /// Total number of pin cells (`nx * ny`).
    pub pin_count: usize,
    /// Domain width `Lx` `[cm]`.
    pub lx: f64,
    /// Domain height `Ly` `[cm]`.
    pub ly: f64,
    /// Number of half-circle azimuthal angles.
    pub n_azim_half: usize,
    /// Full-circle azimuthal angle count `2 * n_azim_half`.
    pub n_azim: usize,
    /// Whether boundary continuations are reflective (`true`) or periodic (`false`).
    pub reflective: bool,
    /// Per-FSR metadata and volume renormalization scales.
    pub regions: Vec<MocFsrRegion>,
    /// Cyclic rays with linked boundary continuations.
    pub rays: Vec<MocRay>,
    /// CSR ray-to-segment offset table (`len == rays.len() + 1`, verified monotone/bounded).
    pub ray_offsets: Vec<u32>,
    /// Flat FSR indices per segment (`len == seg_lengths.len()`, all `< n_fsr`).
    pub seg_fsr_ids: Vec<u32>,
    /// Flat renormalized 2D segment lengths `[cm]`.
    pub seg_lengths: Vec<f64>,
    /// Total analytic geometric area `[cm^2]`.
    pub total_geom_volume: f64,
    /// Total raw ray-tracked area prior to renormalization `[cm^2]`.
    pub total_track_volume: f64,
}

#[derive(Clone, Copy)]
enum Wall {
    Bottom(usize),
    Top(usize),
    Left(usize),
    Right(usize),
}

// - functions section                                                                - //

/// Exact `usize` to `f64` conversion avoiding `as` casts (returns rounded IEEE-754 value).
#[inline]
#[must_use]
fn usize_to_f64(n: usize) -> f64 {
    let hi = u32::try_from(n >> 32).unwrap_or(0);
    let lo = u32::try_from(n & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}

/// Converts `usize` to `u32`, returning an error on overflow.
fn usize_to_u32_checked(n: usize, label: &str) -> Result<u32, NeutronicsError> {
    u32::try_from(n).map_err(|_| {
        NeutronicsError::InvalidInput(format!("{label} value {n} overflows u32"))
    })
}

/// Builds the FSR layout table for `spec`, returning `(regions, cell_fsr_offsets)`.
///
/// When `quadrant_split` is `true`, each concentric ring and outer cell region is split
/// into four azimuthal quadrants (`(dx >= 0) + 2 * (dy >= 0)`) for high-accuracy C5G7 /
/// PWR lattice flux gradients.
fn build_fsr_regions(
    spec: &MocLatticeSpec,
    quadrant_split: bool,
) -> (Vec<MocFsrRegion>, Vec<usize>) {
    let q_count = if quadrant_split { 4_usize } else { 1_usize };
    let q_scale = if quadrant_split { 0.25_f64 } else { 1.0_f64 };
    let mut regions = Vec::new();
    let mut cell_offsets = Vec::with_capacity(spec.pins.len());
    for (pin_idx, pin) in spec.pins.iter().enumerate() {
        cell_offsets.push(regions.len());
        let cell_area = pin.pitch * pin.pitch;
        let mut prev_area = 0.0_f64;
        for (ring_idx, &r) in pin.radii.iter().enumerate() {
            let area = PI * r * r;
            let ring_vol = (area - prev_area) * q_scale;
            for _q in 0..q_count {
                regions.push(MocFsrRegion {
                    fsr_id: regions.len(),
                    material_id: pin.material_ids[ring_idx],
                    pin_id: Some(pin_idx),
                    geom_volume: ring_vol,
                    track_volume: 0.0,
                    volume_scale: 1.0,
                });
            }
            prev_area = area;
        }
        let mod_mat = pin.material_ids[pin.radii.len()];
        let pin_id = if pin.radii.is_empty() {
            Some(pin_idx)
        } else {
            None
        };
        let outer_vol = (cell_area - prev_area) * q_scale;
        for _q in 0..q_count {
            regions.push(MocFsrRegion {
                fsr_id: regions.len(),
                material_id: mod_mat,
                pin_id,
                geom_volume: outer_vol,
                track_volume: 0.0,
                volume_scale: 1.0,
            });
        }
    }
    (regions, cell_offsets)
}

/// Classifies point `(x, y)` inside `spec` to its global FSR index.
fn locate_fsr(
    spec: &MocLatticeSpec,
    cell_offsets: &[usize],
    quadrant_split: bool,
    x: f64,
    y: f64,
) -> usize {
    let pitch = spec.pitch;
    let ix_f = (x / pitch).floor().max(0.0);
    let iy_f = (y / pitch).floor().max(0.0);
    let ix = clamp_coord_index(ix_f, spec.nx);
    let iy = clamp_coord_index(iy_f, spec.ny);
    let cell_idx = iy * spec.nx + ix;
    let cx = (usize_to_f64(ix) + 0.5) * pitch;
    let cy = (usize_to_f64(iy) + 0.5) * pitch;
    let dx = x - cx;
    let dy = y - cy;
    let r2 = dx * dx + dy * dy;
    let pin = &spec.pins[cell_idx];
    let base = cell_offsets[cell_idx];
    let q_count = if quadrant_split { 4_usize } else { 1_usize };
    let quad = if quadrant_split {
        usize::from(dx >= 0.0) + 2 * usize::from(dy >= 0.0)
    } else {
        0
    };
    for (ring_idx, &rad) in pin.radii.iter().enumerate() {
        if r2 < rad * rad {
            return base + ring_idx * q_count + quad;
        }
    }
    base + pin.radii.len() * q_count + quad
}

/// Clamps a floored floating-point grid coordinate into `0..n`.
#[inline]
fn clamp_coord_index(val: f64, n: usize) -> usize {
    let max_idx = n.saturating_sub(1);
    let max_f = usize_to_f64(max_idx);
    let c = val.clamp(0.0, max_f);
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "c is clamped into finite integer range [0.0, n - 1]"
    )]
    {
        c as usize
    }
}

/// Collects and sorts all ray-segment breakpoints against grid lines and pin circles.
#[allow(
    clippy::too_many_arguments,
    reason = "ray-tracing inner helper passes geometry options without per-ray allocation"
)]
fn trace_ray_segments(
    spec: &MocLatticeSpec,
    cell_offsets: &[usize],
    quadrant_split: bool,
    x0: f64,
    y0: f64,
    ux: f64,
    uy: f64,
    total_len: f64,
) -> Vec<MocRaySegment> {
    let pitch = spec.pitch;
    let mut ts = Vec::with_capacity(64);
    ts.push(0.0);
    ts.push(total_len);

    let step = if quadrant_split { 0.5 * pitch } else { pitch };
    let nx_lines = if quadrant_split { 2 * spec.nx } else { spec.nx };
    let ny_lines = if quadrant_split { 2 * spec.ny } else { spec.ny };
    if ux.abs() > 1.0e-14 {
        for ix in 1..nx_lines {
            let t = (usize_to_f64(ix) * step - x0) / ux;
            if t > 0.0 && t < total_len {
                ts.push(t);
            }
        }
    }
    if uy.abs() > 1.0e-14 {
        for iy in 1..ny_lines {
            let t = (usize_to_f64(iy) * step - y0) / uy;
            if t > 0.0 && t < total_len {
                ts.push(t);
            }
        }
    }

    // Ray-circle intersections for concentric pin rings across visited cells,
    // culling cells whose perpendicular distance to the ray exceeds `r_max`.
    for (cell_idx, pin) in spec.pins.iter().enumerate() {
        let Some(&r_max) = pin.radii.last() else {
            continue;
        };
        let ix = cell_idx % spec.nx;
        let iy = cell_idx / spec.nx;
        let cx = (usize_to_f64(ix) + 0.5) * pitch;
        let cy = (usize_to_f64(iy) + 0.5) * pitch;
        let ocx = x0 - cx;
        let ocy = y0 - cy;
        let perp = (ocx * (-uy) + ocy * ux).abs();
        if perp >= r_max {
            continue;
        }
        let b = ocx * ux + ocy * uy;
        let c_base = ocx * ocx + ocy * ocy;
        for &r in &pin.radii {
            let disc = b * b - (c_base - r * r);
            if disc > 0.0 {
                let s = disc.sqrt();
                let t1 = -b - s;
                let t2 = -b + s;
                if t1 > 0.0 && t1 < total_len {
                    ts.push(t1);
                }
                if t2 > 0.0 && t2 < total_len {
                    ts.push(t2);
                }
            }
        }
    }

    ts.sort_by(f64::total_cmp);

    let tol = 1.0e-12 * pitch;
    let mut segs: Vec<MocRaySegment> = Vec::with_capacity(ts.len());
    for pair in ts.windows(2) {
        let t0 = pair[0];
        let t1 = pair[1];
        let dt = t1 - t0;
        if dt <= tol {
            continue;
        }
        let tm = f64::midpoint(t0, t1);
        let fsr_id = locate_fsr(
            spec,
            cell_offsets,
            quadrant_split,
            x0 + tm * ux,
            y0 + tm * uy,
        );
        if let Some(last) = segs.last_mut()
            && last.fsr_id == fsr_id
        {
            last.length += dt;
        } else {
            segs.push(MocRaySegment { fsr_id, length: dt });
        }
    }
    segs
}

/// Bundles geometric inputs for one cyclic quadrant-angle pair.
struct QuadrantPairCtx<'a> {
    spec: &'a MocLatticeSpec,
    cell_offsets: &'a [usize],
    bc_sides: [MocSideBc; 4],
    quadrant_split: bool,
    q_idx: usize,
    nx_t: usize,
    ny_t: usize,
    theta_eff: f64,
    delta_eff: f64,
    w_azim: f64,
}

/// Returns `true` if the given wall carries a vacuum boundary condition under `bc_sides`
/// (`[left, right, bottom, top]`).
#[inline]
const fn wall_is_vacuum(bc_sides: [MocSideBc; 4], w: Wall) -> bool {
    let bc = match w {
        Wall::Left(_) => bc_sides[0],
        Wall::Right(_) => bc_sides[1],
        Wall::Bottom(_) => bc_sides[2],
        Wall::Top(_) => bc_sides[3],
    };
    matches!(bc, MocSideBc::Vacuum)
}

/// Builds cyclic rays and exact port-to-port continuations for one quadrant-angle pair.
#[allow(
    clippy::too_many_lines,
    reason = "traces both Q1/Q2 rays and links reflective/periodic port bijections together"
)]
fn build_quadrant_pair(ctx: &QuadrantPairCtx<'_>, rays: &mut Vec<MocRay>) {
    let QuadrantPairCtx {
        spec,
        cell_offsets,
        bc_sides,
        quadrant_split,
        q_idx,
        nx_t,
        ny_t,
        theta_eff,
        delta_eff,
        w_azim,
    } = *ctx;
    let lx = spec.lx();
    let ly = spec.ly();
    let dx = lx / usize_to_f64(nx_t);
    let dy = ly / usize_to_f64(ny_t);
    let cos_t = theta_eff.cos();
    let sin_t = theta_eff.sin();
    let q1_base = rays.len();
    let n_per_quad = nx_t + ny_t;
    let q2_base = q1_base + n_per_quad;
    let weight = w_azim * delta_eff;

    // Track which Q1/Q2 ray index originates or terminates at each boundary port.
    let mut q1_exit_right = vec![0_usize; ny_t];
    let mut q1_exit_top = vec![0_usize; nx_t];
    let mut q2_exit_left = vec![0_usize; ny_t];
    let mut q2_exit_top = vec![0_usize; nx_t];

    let mut q1_exits = Vec::with_capacity(n_per_quad);
    let mut q2_exits = Vec::with_capacity(n_per_quad);

    // Quadrant 1: (+cos_t, +sin_t), starting on Bottom(0..nx_t) and Left(0..ny_t).
    for k in 0..nx_t {
        let x0 = (usize_to_f64(k) + 0.5) * dx;
        let y0 = 0.0;
        let (exit_wall, total_len) = if nx_t - k <= ny_t {
            let m = nx_t - 1 - k;
            q1_exit_right[m] = rays.len();
            (Wall::Right(m), (lx - x0) / cos_t)
        } else {
            let ke = k + ny_t;
            q1_exit_top[ke] = rays.len();
            (Wall::Top(ke), ly / sin_t)
        };
        let segments = trace_ray_segments(
            spec,
            cell_offsets,
            quadrant_split,
            x0,
            y0,
            cos_t,
            sin_t,
            total_len,
        );
        q1_exits.push((Wall::Bottom(k), exit_wall));
        rays.push(MocRay {
            azim_idx: q_idx,
            weight,
            theta_eff,
            delta_eff,
            fwd_next_ray: 0,
            fwd_next_dir: 0,
            fwd_vacuum: false,
            bwd_next_ray: 0,
            bwd_next_dir: 0,
            bwd_vacuum: false,
            segments,
        });
    }
    for m in 0..ny_t {
        let x0 = 0.0;
        let y0 = (usize_to_f64(m) + 0.5) * dy;
        let (exit_wall, total_len) = if ny_t - m <= nx_t {
            let ke = ny_t - 1 - m;
            q1_exit_top[ke] = rays.len();
            (Wall::Top(ke), (ly - y0) / sin_t)
        } else {
            let me = m + nx_t;
            q1_exit_right[me] = rays.len();
            (Wall::Right(me), lx / cos_t)
        };
        let segments = trace_ray_segments(
            spec,
            cell_offsets,
            quadrant_split,
            x0,
            y0,
            cos_t,
            sin_t,
            total_len,
        );
        q1_exits.push((Wall::Left(m), exit_wall));
        rays.push(MocRay {
            azim_idx: q_idx,
            weight,
            theta_eff,
            delta_eff,
            fwd_next_ray: 0,
            fwd_next_dir: 0,
            fwd_vacuum: false,
            bwd_next_ray: 0,
            bwd_next_dir: 0,
            bwd_vacuum: false,
            segments,
        });
    }

    // Quadrant 2: (-cos_t, +sin_t), starting on Bottom(0..nx_t) and Right(0..ny_t).
    let q2_azim = moc_angle_index_partner(q_idx, spec.n_azim_half).unwrap_or(q_idx);
    for k in 0..nx_t {
        let x0 = (usize_to_f64(k) + 0.5) * dx;
        let y0 = 0.0;
        let (exit_wall, total_len) = if k < ny_t {
            let m = k;
            q2_exit_left[m] = rays.len();
            (Wall::Left(m), x0 / cos_t)
        } else {
            let ke = k - ny_t;
            q2_exit_top[ke] = rays.len();
            (Wall::Top(ke), ly / sin_t)
        };
        let segments = trace_ray_segments(
            spec,
            cell_offsets,
            quadrant_split,
            x0,
            y0,
            -cos_t,
            sin_t,
            total_len,
        );
        q2_exits.push((Wall::Bottom(k), exit_wall));
        rays.push(MocRay {
            azim_idx: q2_azim,
            weight,
            theta_eff,
            delta_eff,
            fwd_next_ray: 0,
            fwd_next_dir: 0,
            fwd_vacuum: false,
            bwd_next_ray: 0,
            bwd_next_dir: 0,
            bwd_vacuum: false,
            segments,
        });
    }
    for m in 0..ny_t {
        let x0 = lx;
        let y0 = (usize_to_f64(m) + 0.5) * dy;
        let (exit_wall, total_len) = if ny_t - m <= nx_t {
            let ke = (nx_t + m) - ny_t;
            q2_exit_top[ke] = rays.len();
            (Wall::Top(ke), (ly - y0) / sin_t)
        } else {
            let me = m + nx_t;
            q2_exit_left[me] = rays.len();
            (Wall::Left(me), lx / cos_t)
        };
        let segments = trace_ray_segments(
            spec,
            cell_offsets,
            quadrant_split,
            x0,
            y0,
            -cos_t,
            sin_t,
            total_len,
        );
        q2_exits.push((Wall::Right(m), exit_wall));
        rays.push(MocRay {
            azim_idx: q2_azim,
            weight,
            theta_eff,
            delta_eff,
            fwd_next_ray: 0,
            fwd_next_dir: 0,
            fwd_vacuum: false,
            bwd_next_ray: 0,
            bwd_next_dir: 0,
            bwd_vacuum: false,
            segments,
        });
    }

    // Link exact cyclic boundary continuations (reflective or periodic).
    for (local, &(start_w, exit_w)) in q1_exits.iter().enumerate() {
        let r = q1_base + local;
        let (fn_r, fn_d) = match (spec.reflective, exit_w) {
            (true, Wall::Right(m)) => (q2_base + nx_t + m, 0),
            (true, Wall::Top(k)) => (q2_exit_top[k], 1),
            (false, Wall::Right(m)) => (q1_base + nx_t + m, 0),
            (false, Wall::Top(k)) => (q1_base + k, 0),
            _ => (r, 0),
        };
        let (bn_r, bn_d) = match (spec.reflective, start_w) {
            (true, Wall::Bottom(k)) => (q2_base + k, 0),
            (true, Wall::Left(m)) => (q2_exit_left[m], 1),
            (false, Wall::Bottom(k)) => (q1_exit_top[k], 1),
            (false, Wall::Left(m)) => (q1_exit_right[m], 1),
            _ => (r, 1),
        };
        rays[r].fwd_next_ray = fn_r;
        rays[r].fwd_next_dir = fn_d;
        rays[r].fwd_vacuum = wall_is_vacuum(bc_sides, exit_w);
        rays[r].bwd_next_ray = bn_r;
        rays[r].bwd_next_dir = bn_d;
        rays[r].bwd_vacuum = wall_is_vacuum(bc_sides, start_w);
    }

    for (local, &(start_w, exit_w)) in q2_exits.iter().enumerate() {
        let r = q2_base + local;
        let (fn_r, fn_d) = match (spec.reflective, exit_w) {
            (true, Wall::Left(m)) => (q1_base + nx_t + m, 0),
            (true, Wall::Top(k)) => (q1_exit_top[k], 1),
            (false, Wall::Left(m)) => (q2_base + nx_t + m, 0),
            (false, Wall::Top(k)) => (q2_base + k, 0),
            _ => (r, 0),
        };
        let (bn_r, bn_d) = match (spec.reflective, start_w) {
            (true, Wall::Bottom(k)) => (q1_base + k, 0),
            (true, Wall::Right(m)) => (q1_exit_right[m], 1),
            (false, Wall::Bottom(k)) => (q2_exit_top[k], 1),
            (false, Wall::Right(m)) => (q2_exit_left[m], 1),
            _ => (r, 1),
        };
        rays[r].fwd_next_ray = fn_r;
        rays[r].fwd_next_dir = fn_d;
        rays[r].fwd_vacuum = wall_is_vacuum(bc_sides, exit_w);
        rays[r].bwd_next_ray = bn_r;
        rays[r].bwd_next_dir = bn_d;
        rays[r].bwd_vacuum = wall_is_vacuum(bc_sides, start_w);
    }
}

/// Generates a cyclic modular 2D MOC ray trace for `spec` with verified spacing adjustment,
/// FSR volume renormalization, and flat CSR segment-table validation
/// (`atome_nuclear_kernel::moc_rays`).
///
/// # Errors
/// Returns [`NeutronicsError`] if `spec` is invalid, any FSR receives zero ray hits (suggesting
/// finer `ray_spacing_req`), or ray-spacing / segment-table invariants fail.
pub fn build_cyclic_ray_trace(
    spec: &MocLatticeSpec,
) -> Result<MocRayTrace, NeutronicsError> {
    let bc = if spec.reflective {
        MocSideBc::Reflective
    } else {
        MocSideBc::Periodic
    };
    build_cyclic_ray_trace_with_bc(spec, [bc; 4])
}

/// Generates a cyclic modular 2D MOC ray trace for `spec` with explicit per-side boundary
/// conditions `bc_sides = [left, right, bottom, top]` (e.g.
/// `[Reflective, Vacuum, Vacuum, Reflective]` for quarter-core C5G7 2D).
///
/// # Errors
/// Returns [`NeutronicsError`] if `spec` is invalid, any FSR receives zero ray hits, or
/// ray-spacing / segment-table invariants fail.
pub fn build_cyclic_ray_trace_with_bc(
    spec: &MocLatticeSpec,
    bc_sides: [MocSideBc; 4],
) -> Result<MocRayTrace, NeutronicsError> {
    build_cyclic_ray_trace_with_options(spec, bc_sides, false)
}

/// Generates a cyclic modular 2D MOC ray trace with explicit per-side boundary conditions
/// `bc_sides = [left, right, bottom, top]` and optional 4-quadrant azimuthal FSR splitting
/// (`quadrant_split = true` splits every ring and moderator region into 4 quadrants).
///
/// # Errors
/// Returns [`NeutronicsError`] if `spec` is invalid, any FSR receives zero ray hits, or
/// ray-spacing / segment-table invariants fail.
pub fn build_cyclic_ray_trace_with_options(
    spec: &MocLatticeSpec,
    bc_sides: [MocSideBc; 4],
    quadrant_split: bool,
) -> Result<MocRayTrace, NeutronicsError> {
    spec.validate()?;
    let n_azim = moc_azimuthal_count(spec.n_azim_half).ok_or_else(|| {
        NeutronicsError::InvalidInput("MOC azimuthal count out of range".to_owned())
    })?;
    let n_quad = spec.n_azim_half / 2;
    let lx = spec.lx();
    let ly = spec.ly();
    let (mut regions, cell_offsets) = build_fsr_regions(spec, quadrant_split);
    let n_fsr = regions.len();

    // Pre-pass spacing adjustment so `rays` is sized once without reallocations.
    let w_azim = 1.0 / usize_to_f64(n_azim);
    let mut quad_params = Vec::with_capacity(n_quad);
    let mut total_rays = 0_usize;
    for q_idx in 0..n_quad {
        let theta_nom = (usize_to_f64(q_idx) + 0.5) * (FRAC_PI_2 / usize_to_f64(n_quad));
        let (nx_t, ny_t, theta_eff, delta_eff) =
            adjust_cyclic_ray_spacing(lx, ly, theta_nom, spec.ray_spacing_req)?;
        total_rays = total_rays.saturating_add(2 * (nx_t + ny_t));
        quad_params.push((q_idx, nx_t, ny_t, theta_eff, delta_eff));
    }

    let mut rays = Vec::with_capacity(total_rays);
    for (q_idx, nx_t, ny_t, theta_eff, delta_eff) in quad_params {
        let ctx = QuadrantPairCtx {
            spec,
            cell_offsets: &cell_offsets,
            bc_sides,
            quadrant_split,
            q_idx,
            nx_t,
            ny_t,
            theta_eff,
            delta_eff,
            w_azim,
        };
        build_quadrant_pair(&ctx, &mut rays);
    }

    // Accumulate raw tracked volume per FSR (2.0 accounts for forward + backward sweeps).
    for ray in &rays {
        let two_w = 2.0 * ray.weight;
        for seg in &ray.segments {
            regions[seg.fsr_id].track_volume += two_w * seg.length;
        }
    }

    let mut total_geom_volume = 0.0_f64;
    let mut total_track_volume = 0.0_f64;
    for reg in &mut regions {
        total_geom_volume += reg.geom_volume;
        total_track_volume += reg.track_volume;
        reg.volume_scale = moc_volume_scale_factor(reg.geom_volume, reg.track_volume)?;
    }

    // Renormalize segment lengths per FSR and flatten into validated CSR arrays.
    let total_segs: usize = rays.iter().map(|r| r.segments.len()).sum();
    let mut ray_offsets = Vec::with_capacity(rays.len() + 1);
    let mut seg_fsr_ids = Vec::with_capacity(total_segs);
    let mut seg_lengths = Vec::with_capacity(total_segs);
    ray_offsets.push(0_u32);
    for ray in &mut rays {
        for seg in &mut ray.segments {
            seg.length *= regions[seg.fsr_id].volume_scale;
            seg_fsr_ids.push(usize_to_u32_checked(seg.fsr_id, "MOC seg_fsr_id")?);
            seg_lengths.push(seg.length);
        }
        ray_offsets.push(usize_to_u32_checked(seg_fsr_ids.len(), "MOC ray_offset")?);
    }

    if !validate_moc_segment_table(n_fsr, &ray_offsets, &seg_fsr_ids) {
        return Err(NeutronicsError::InvalidInput(
            "MOC CSR segment table failed structural validation".to_owned(),
        ));
    }

    Ok(MocRayTrace {
        n_fsr,
        nx: spec.nx,
        ny: spec.ny,
        pin_count: spec.pins.len(),
        lx,
        ly,
        n_azim_half: spec.n_azim_half,
        n_azim,
        reflective: spec.reflective,
        regions,
        rays,
        ray_offsets,
        seg_fsr_ids,
        seg_lengths,
        total_geom_volume,
        total_track_volume,
    })
}
