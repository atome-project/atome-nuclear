// SPDX-License-Identifier: MIT

//! Nuclear SFR core-region, axial rod-weight, and pin-cutout cluster assignment helpers.
//!
//! Bridges validated [`CoreMap`] inventories with physics-agnostic meshes in `atome-mesh`
//! (`Hex2dMesh`, `HexZMesh`, `PinCutoutHexZMesh`) using Creusot-verified indexing from
//! `atome-kernel` (`C17` prism indexing, `C33` cutout indexing) and `atome-nuclear-kernel`
//! (`C24` partial-node control-rod tip decomposition).

use std::collections::BTreeMap;

use atome_kernel::cast::usize_to_f64;
use atome_kernel::cutout::cutout_3d_cell_index;
use atome_kernel::hexgeom::prism_cell_index;
use atome_mesh::{
    CutoutCellRole, CutoutKind, GeometryEngine, MeshError, PinCutoutHexZMesh,
};
use atome_nuclear_kernel::nodal::rod_tip_axial_layer;

use crate::{AssemblyZone, ControlRodBank, CoreMap};

// - constants section                                                                - //

/// Six CCW axial direction steps matching flat indices `0..6` of a flat-topped hexagon.
const CORNER_DIRS: [(i32, i32); 6] = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)];

// - enumerations section                                                             - //

/// Axial layer zone classification for a 5-zone SFR assembly stack (e.g. `0.20 m` lower
/// plenum, `0.30 m` lower axial blanket, `1.00 m` active MOX, `0.30 m` upper axial blanket,
/// and `0.20 m` upper plenum).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AxialZoneKind {
    /// Lower sodium plenum / shielding nozzle.
    LowerPlenum,
    /// Lower depleted UO2 axial blanket.
    LowerBlanket,
    /// Active MOX fissile column.
    ActiveCore,
    /// Upper depleted UO2 axial blanket.
    UpperBlanket,
    /// Upper fission-gas / sodium outlet plenum.
    UpperPlenum,
}

/// Canonical 7-assembly SFR cutout cluster presets for embedded explicit-pin simulations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CutoutClusterPreset {
    /// Cluster A: Inner Ring-4 SCP `(2, 2)` (`Scp31`) + 6 surrounding `IC_MOX` neighbors
    /// (`31` B4C + `1,626` IC MOX pins).
    Ring4Scp7Sa,
    /// Cluster B: Outer IC/OC SCP `(-9, 4)` (`Scp31`) + face-paired DIMEP diluent `(-8, 3)`
    /// (`Dimep85`) + 5 surrounding IC/OC MOX assemblies
    /// (`(-8,4), (-9,5), (-10,5), (-10,4), (-9,3)`).
    OuterScpDimep7Sa,
}

// - structures section                                                               - //

/// Lookup table of `NuclearDataBundle` region indices for building 3D SFR core models.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SfrRegionIndices {
    /// Inner-core MOX region index.
    pub ic_mox: usize,
    /// Outer-core MOX region index.
    pub oc_mox: usize,
    /// Radial blanket depleted UO2 region index.
    pub rad_blanket: usize,
    /// Axial blanket depleted UO2 region index.
    pub ax_blanket: usize,
    /// Main SCP B4C absorber region index.
    pub scp_abs: usize,
    /// Withdrawn control-rod sodium follower region index.
    pub scp_foll: usize,
    /// Backup SAC B4C absorber region index.
    pub sac_abs: usize,
    /// Steel diluent DIMEP region index.
    pub dimep_dil: usize,
    /// Peripheral neutron guide channel `GDN` region index.
    pub neutron_guide: usize,
    /// 316Ti steel reflector region index.
    pub steel_refl: usize,
    /// Upper/lower sodium plenum region index.
    pub na_plenum: usize,
}

/// Continuous per-cell absorber volume fraction `eta in [0.0, 1.0]` for 3D Hex-Z partial-node
/// control-rod insertion (rod-cusping mitigation).
#[derive(Clone, Debug, PartialEq)]
pub struct AxialRodWeights {
    /// Per-cell absorber fraction (`len = nz * n_hex * cells_per_hex`), indexed via `prism_cell_index`.
    pub cell_rodded_frac: Vec<f64>,
}

/// Optional pin/rim heterogeneous material overrides per `(sa_idx, kind)` for [`build_cutout_regions_3d`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CutoutZoneRegionIds {
    /// IC MOX pin region ID.
    pub ic_pin: usize,
    /// IC MOX hexcan/coolant/inter-wrapper rim region ID.
    pub ic_rim: usize,
    /// OC MOX pin region ID.
    pub oc_pin: usize,
    /// OC MOX hexcan/coolant/inter-wrapper rim region ID.
    pub oc_rim: usize,
    /// Axial blanket solid-UO2 pin region ID.
    pub ax_bl_pin: usize,
    /// Axial blanket rim region ID.
    pub ax_bl_rim: usize,
    /// SCP B4C absorber pin region ID.
    pub scp_abs_pin: usize,
    /// SCP guide-tube + hexcan + Na rim region ID.
    pub scp_abs_rim: usize,
    /// DIMEP steel rod region ID.
    pub dimep_pin: usize,
    /// DIMEP wrapper + Na rim region ID.
    pub dimep_rim: usize,
}

/// Axial layer span and tip overlap fraction for one top-down control-rod bank (`C24`).
struct BankRodSpan {
    /// Axial layer containing the partially inserted rod tip (when `tip_frac > 0`).
    tip_layer: usize,
    /// Lowest axial layer that is fully rodded (`eta = 1.0`).
    full_start: usize,
    /// Absorber volume fraction in `[0.0, 1.0)` inside `tip_layer`.
    tip_frac: f64,
}

impl BankRodSpan {
    // constructors

    /// Decomposes continuous top-down insertion `ins_frac` in `[0.0, 1.0]` over `n_active`
    /// layers into fully rodded count plus tip fraction, validated via Creusot `C24`.
    fn from_ins_frac(
        active_lo: usize,
        active_hi: usize,
        n_active: usize,
        ins_frac: f64,
    ) -> Result<Self, MeshError> {
        if !ins_frac.is_finite() || !(0.0..=1.0).contains(&ins_frac) {
            return Err(MeshError::InvalidGeometry(format!(
                "control-rod insertion fraction {ins_frac} must be finite and in [0.0, 1.0]"
            )));
        }
        let raw_layers = ins_frac * usize_to_f64(n_active);
        let ins_layers =
            atome_kernel::cast::f64_to_usize_trunc(raw_layers.floor())?.min(n_active);
        let tip_frac = (raw_layers - usize_to_f64(ins_layers)).clamp(0.0, 1.0);
        let (tip_layer, full_start) = rod_tip_axial_layer(
            active_lo, active_hi, n_active, ins_layers,
        )
        .ok_or_else(|| {
            MeshError::InvalidGeometry(
                "active axial span failed Creusot C24 rod_tip_axial_layer bounds"
                    .to_string(),
            )
        })?;
        Ok(Self {
            tip_layer,
            full_start,
            tip_frac,
        })
    }

    // methods

    /// Returns the absorber volume fraction `eta` in `[0.0, 1.0]` for axial layer `iz`.
    fn layer_eta(&self, iz: usize, active_lo: usize, active_hi: usize) -> f64 {
        if iz >= self.full_start && iz >= active_lo {
            1.0
        } else if iz == self.tip_layer && iz >= active_lo && iz <= active_hi {
            self.tip_frac
        } else {
            0.0
        }
    }
}

// - functions section                                                                - //

/// Finds `(first_idx, last_idx, count)` of [`AxialZoneKind::ActiveCore`] layers without allocating.
fn active_core_span(axial_zones: &[AxialZoneKind]) -> (Option<(usize, usize)>, usize) {
    let mut lo: Option<usize> = None;
    let mut hi = 0_usize;
    let mut count = 0_usize;
    for (iz, z) in axial_zones.iter().enumerate() {
        if matches!(z, AxialZoneKind::ActiveCore) {
            if lo.is_none() {
                lo = Some(iz);
            }
            hi = iz;
            count += 1;
        }
    }
    (lo.map(|l| (l, hi)), count)
}

/// Builds axial layer edges `[cm]` from ordered `(n_layers, thickness_cm, zone_kind)`
/// segments together with each layer's [`AxialZoneKind`].
///
/// # Examples
///
/// ```
/// use atome_data::{AxialZoneKind, build_sfr_axial_z_edges};
///
/// let (edges, kinds) = build_sfr_axial_z_edges(&[
///     (2, 40.0, AxialZoneKind::LowerBlanket),
///     (4, 100.0, AxialZoneKind::ActiveCore),
/// ]);
/// assert_eq!(edges.len(), 7);
/// assert_eq!(kinds.len(), 6);
/// assert!((edges[6] - 140.0).abs() < 1.0e-12);
/// ```
#[must_use]
pub fn build_sfr_axial_z_edges(
    segments: &[(usize, f64, AxialZoneKind)],
) -> (Vec<f64>, Vec<AxialZoneKind>) {
    let total_layers: usize = segments.iter().map(|&(n, _, _)| n.max(1)).sum();
    let mut z_edges = Vec::with_capacity(total_layers + 1);
    z_edges.push(0.0_f64);
    let mut kinds = Vec::with_capacity(total_layers);
    let mut z_cur = 0.0_f64;
    for &(n, thickness, kind) in segments {
        let count = n.max(1);
        let dz = thickness / usize_to_f64(count);
        for _ in 0..count {
            z_cur += dz;
            z_edges.push(z_cur);
            kinds.push(kind);
        }
    }
    (z_edges, kinds)
}

/// Assigns per-cell 3D material region indices (`len = nz * n_hex * cells_per_hex`) using
/// Creusot-proved `C17` [`prism_cell_index`] across active MOX, radial blanket, DIMEP diluents,
/// reflectors, and top-down inserted `SCP` (inner/outer) and `SAC` absorber curtains.
///
/// # Errors
/// Returns `MeshError::InvalidGeometry` if any `prism_cell_index` overflows `usize`.
pub fn build_core_regions_3d(
    map: &CoreMap,
    axial_zones: &[AxialZoneKind],
    cells_per_hex: usize,
    scp_inner_ins_frac: f64,
    scp_outer_ins_frac: f64,
    sac_ins_frac: f64,
    regs: SfrRegionIndices,
) -> Result<Vec<usize>, MeshError> {
    let nz = axial_zones.len();
    let n_hex = map.assemblies.len();
    let total = nz
        .checked_mul(n_hex)
        .and_then(|v| v.checked_mul(cells_per_hex))
        .ok_or_else(|| {
            MeshError::InvalidGeometry("3D region count overflow".to_string())
        })?;
    let mut out = vec![0_usize; total];

    let (span_opt, active_count) = active_core_span(axial_zones);
    let (active_lo, active_hi) = span_opt.unwrap_or_else(|| (0, nz.saturating_sub(1)));
    let n_active = active_count.max(1);
    let cutoff_layer = |frac: f64| -> usize {
        let f = frac.clamp(0.0, 1.0);
        #[allow(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "f is clamped in [0.0, 1.0] and n_active is small axial plane count"
        )]
        let ins_layers = (f * usize_to_f64(n_active)).round() as usize;
        (active_hi + 1).saturating_sub(ins_layers.min(n_active))
    };
    let cuts = (
        active_lo,
        cutoff_layer(scp_inner_ins_frac),
        cutoff_layer(scp_outer_ins_frac),
        cutoff_layer(sac_ins_frac),
    );

    for (iz, &ax) in axial_zones.iter().enumerate() {
        for (sa_idx, sa) in map.assemblies.iter().enumerate() {
            let reg = resolve_homog_sa_region(sa.zone, sa.cr_bank, ax, iz, cuts, regs);
            for sub in 0..cells_per_hex {
                let cell = prism_cell_index(iz, sa_idx, sub, n_hex, cells_per_hex)
                    .ok_or_else(|| {
                        MeshError::InvalidGeometry("C17 prism index overflow".to_string())
                    })?;
                out[cell] = reg;
            }
        }
    }
    Ok(out)
}

/// Builds continuous per-cell absorber volume fractions `eta in [0.0, 1.0]`
/// (`len = nz * n_hex * cells_per_hex`) for top-down control-rod insertion, validated against
/// Creusot `C24` [`rod_tip_axial_layer`].
///
/// # Errors
/// Returns `MeshError::InvalidGeometry` if `cells_per_hex == 0`, `axial_zones` has no contiguous
/// `ActiveCore` span, any insertion fraction is outside `[0.0, 1.0]`, or cell indexing overflows.
pub fn build_core_rod_weights_3d(
    map: &CoreMap,
    axial_zones: &[AxialZoneKind],
    cells_per_hex: usize,
    scp_inner_ins_frac: f64,
    scp_outer_ins_frac: f64,
    sac_ins_frac: f64,
) -> Result<AxialRodWeights, MeshError> {
    if cells_per_hex == 0 || axial_zones.is_empty() {
        return Err(MeshError::InvalidGeometry(
            "build_core_rod_weights_3d requires non-empty axial_zones and cells_per_hex >= 1"
                .to_string(),
        ));
    }
    let nz = axial_zones.len();
    let n_hex = map.assemblies.len();
    let total = nz
        .checked_mul(n_hex)
        .and_then(|v| v.checked_mul(cells_per_hex))
        .ok_or_else(|| {
            MeshError::InvalidGeometry("3D rod weight count overflow".to_string())
        })?;

    let (span_opt, n_active) = active_core_span(axial_zones);
    let (active_lo, active_hi) = span_opt.ok_or_else(|| {
        MeshError::InvalidGeometry(
            "axial_zones must contain at least one ActiveCore layer".to_string(),
        )
    })?;

    let scp_in =
        BankRodSpan::from_ins_frac(active_lo, active_hi, n_active, scp_inner_ins_frac)?;
    let scp_out =
        BankRodSpan::from_ins_frac(active_lo, active_hi, n_active, scp_outer_ins_frac)?;
    let sac = BankRodSpan::from_ins_frac(active_lo, active_hi, n_active, sac_ins_frac)?;

    let mut cell_rodded_frac = vec![0.0_f64; total];
    for iz in 0..nz {
        for (sa_idx, sa) in map.assemblies.iter().enumerate() {
            let eta = match sa.zone {
                AssemblyZone::MainControlRod => {
                    let span = match sa.cr_bank {
                        ControlRodBank::ScpInner => &scp_in,
                        _ => &scp_out,
                    };
                    span.layer_eta(iz, active_lo, active_hi)
                }
                AssemblyZone::BackupShutdown => sac.layer_eta(iz, active_lo, active_hi),
                _ => 0.0,
            };
            for sub in 0..cells_per_hex {
                let cell = prism_cell_index(iz, sa_idx, sub, n_hex, cells_per_hex)
                    .ok_or_else(|| {
                        MeshError::InvalidGeometry("C17 prism index overflow".to_string())
                    })?;
                cell_rodded_frac[cell] = eta;
            }
        }
    }

    Ok(AxialRodWeights { cell_rodded_frac })
}

/// Selects the 7-assembly cutout list `(sa_idx, CutoutKind)` on a validated SFR [`CoreMap`].
///
/// # Errors
/// Returns `MeshError::InvalidGeometry` if any expected cluster assembly coordinate or zone is absent.
pub fn build_sfr_cutout_cluster(
    map: &CoreMap,
    preset: CutoutClusterPreset,
) -> Result<Vec<(usize, CutoutKind)>, MeshError> {
    let mut coord_map: BTreeMap<(i32, i32), usize> = BTreeMap::new();
    for (idx, sa) in map.assemblies.iter().enumerate() {
        coord_map.insert((sa.q, sa.r), idx);
    }
    let center = match preset {
        CutoutClusterPreset::Ring4Scp7Sa => (2_i32, 2_i32),
        CutoutClusterPreset::OuterScpDimep7Sa => (-9_i32, 4_i32),
    };
    let mut out = Vec::with_capacity(7);
    let push_sa = |q: i32,
                   r: i32,
                   out: &mut Vec<(usize, CutoutKind)>|
     -> Result<(), MeshError> {
        let &sa_idx = coord_map.get(&(q, r)).ok_or_else(|| {
            MeshError::InvalidGeometry(format!(
                "cutout cluster assembly ({q}, {r}) missing"
            ))
        })?;
        let zone = map.assemblies[sa_idx].zone;
        let kind = match zone {
            AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox => CutoutKind::Mox271,
            AssemblyZone::RadialBlanket => CutoutKind::Blanket91,
            AssemblyZone::MainControlRod | AssemblyZone::BackupShutdown => {
                CutoutKind::Scp31
            }
            AssemblyZone::SteelDiluent => CutoutKind::Dimep85,
            other => {
                return Err(MeshError::InvalidGeometry(format!(
                    "cutout assembly ({q}, {r}) has unsupported zone {other:?}"
                )));
            }
        };
        out.push((sa_idx, kind));
        Ok(())
    };
    push_sa(center.0, center.1, &mut out)?;
    for (dq, dr) in CORNER_DIRS {
        push_sa(center.0 + dq, center.1 + dr, &mut out)?;
    }
    out.sort_unstable_by_key(|&(idx, _)| idx);
    Ok(out)
}

/// Maps a homogenized assembly `(zone, cr_bank, ax)` at layer `iz` to its [`SfrRegionIndices`] ID.
fn resolve_homog_sa_region(
    zone: AssemblyZone,
    cr_bank: ControlRodBank,
    ax: AxialZoneKind,
    iz: usize,
    (active_lo, scp_in_cut, scp_out_cut, sac_cut): (usize, usize, usize, usize),
    regs: SfrRegionIndices,
) -> usize {
    match (zone, ax) {
        (AssemblyZone::InnerCoreMox, AxialZoneKind::ActiveCore) => regs.ic_mox,
        (AssemblyZone::OuterCoreMox, AxialZoneKind::ActiveCore) => regs.oc_mox,
        (
            AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox,
            AxialZoneKind::LowerBlanket | AxialZoneKind::UpperBlanket,
        ) => regs.ax_blanket,
        (
            AssemblyZone::RadialBlanket,
            AxialZoneKind::LowerBlanket
            | AxialZoneKind::ActiveCore
            | AxialZoneKind::UpperBlanket,
        ) => regs.rad_blanket,
        (
            AssemblyZone::InnerCoreMox
            | AssemblyZone::OuterCoreMox
            | AssemblyZone::RadialBlanket,
            AxialZoneKind::LowerPlenum | AxialZoneKind::UpperPlenum,
        ) => regs.na_plenum,
        (AssemblyZone::MainControlRod, _) => {
            let cut = match cr_bank {
                ControlRodBank::ScpInner => scp_in_cut,
                _ => scp_out_cut,
            };
            if iz >= cut && iz >= active_lo {
                regs.scp_abs
            } else {
                regs.scp_foll
            }
        }
        (AssemblyZone::BackupShutdown, _) => {
            if iz >= sac_cut && iz >= active_lo {
                regs.sac_abs
            } else {
                regs.scp_foll
            }
        }
        (AssemblyZone::SteelDiluent, _) => regs.dimep_dil,
        (AssemblyZone::NeutronGuide, _) => regs.neutron_guide,
        (AssemblyZone::SteelReflector, _) => regs.steel_refl,
    }
}

/// Splits a cell inside a cutout assembly into heterogeneous pin vs rim material region IDs.
fn resolve_cutout_cell_region(
    role: CutoutCellRole,
    zone: AssemblyZone,
    ax: AxialZoneKind,
    hom_reg: usize,
    regs: SfrRegionIndices,
    cr: CutoutZoneRegionIds,
) -> usize {
    match role {
        CutoutCellRole::BackgroundHomog => hom_reg,
        CutoutCellRole::Pin { .. } => match (zone, ax) {
            (AssemblyZone::InnerCoreMox, AxialZoneKind::ActiveCore) => cr.ic_pin,
            (AssemblyZone::OuterCoreMox, AxialZoneKind::ActiveCore) => cr.oc_pin,
            (
                AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox,
                AxialZoneKind::LowerBlanket | AxialZoneKind::UpperBlanket,
            ) => cr.ax_bl_pin,
            (AssemblyZone::MainControlRod, _) if hom_reg == regs.scp_abs => {
                cr.scp_abs_pin
            }
            (AssemblyZone::SteelDiluent, _) => cr.dimep_pin,
            _ => hom_reg,
        },
        CutoutCellRole::Rim { .. } => match (zone, ax) {
            (AssemblyZone::InnerCoreMox, AxialZoneKind::ActiveCore) => cr.ic_rim,
            (AssemblyZone::OuterCoreMox, AxialZoneKind::ActiveCore) => cr.oc_rim,
            (
                AssemblyZone::InnerCoreMox | AssemblyZone::OuterCoreMox,
                AxialZoneKind::LowerBlanket | AxialZoneKind::UpperBlanket,
            ) => cr.ax_bl_rim,
            (AssemblyZone::MainControlRod, _) if hom_reg == regs.scp_abs => {
                cr.scp_abs_rim
            }
            (AssemblyZone::SteelDiluent, _) => cr.dimep_rim,
            _ => hom_reg,
        },
    }
}

/// Assigns per-cell 3D region IDs across `mesh`, using homogenized [`SfrRegionIndices`] everywhere
/// or splitting cutout pins vs rims via `Some(CutoutZoneRegionIds)` inside the cutout assemblies.
///
/// # Errors
/// Returns `MeshError::InvalidGeometry` if any index calculation overflows `usize`.
#[allow(
    clippy::too_many_arguments,
    reason = "direct cutout 3D region builder mirrors build_core_regions_3d"
)]
pub fn build_cutout_regions_3d(
    mesh: &PinCutoutHexZMesh,
    map: &CoreMap,
    axial_zones: &[AxialZoneKind],
    scp_inner_ins_frac: f64,
    scp_outer_ins_frac: f64,
    sac_ins_frac: f64,
    regs: SfrRegionIndices,
    cutout_regs: Option<CutoutZoneRegionIds>,
) -> Result<Vec<usize>, MeshError> {
    let nz = axial_zones.len();
    let n2d = mesh.base_2d().num_cells();
    let total = nz.checked_mul(n2d).ok_or_else(|| {
        MeshError::InvalidGeometry("cutout 3D region count overflow".to_string())
    })?;
    let mut out = vec![0_usize; total];
    let (span_opt, active_count) = active_core_span(axial_zones);
    let (active_lo, active_hi) = span_opt.unwrap_or_else(|| (0, nz.saturating_sub(1)));
    let n_active = active_count.max(1);
    let cutoff_layer = |frac: f64| -> usize {
        let f = frac.clamp(0.0, 1.0);
        #[allow(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped fraction [0, 1] * small layer count"
        )]
        let ins_layers = (f * usize_to_f64(n_active)).round() as usize;
        (active_hi + 1).saturating_sub(ins_layers.min(n_active))
    };
    let cuts = (
        active_lo,
        cutoff_layer(scp_inner_ins_frac),
        cutoff_layer(scp_outer_ins_frac),
        cutoff_layer(sac_ins_frac),
    );
    let sa_indptr = mesh.base_2d().sa_2d_indptr();
    let roles = mesh.base_2d().cell_roles();

    for (iz, &ax) in axial_zones.iter().enumerate() {
        for (sa_idx, sa) in map.assemblies.iter().enumerate() {
            let hom_reg =
                resolve_homog_sa_region(sa.zone, sa.cr_bank, ax, iz, cuts, regs);
            let s = sa_indptr[sa_idx];
            let e = sa_indptr[sa_idx + 1];
            for (off, &role) in roles[s..e].iter().enumerate() {
                let c3 = cutout_3d_cell_index(iz, n2d, s + off).ok_or_else(|| {
                    MeshError::InvalidGeometry("cutout 3D cell overflow".to_string())
                })?;
                out[c3] = match cutout_regs {
                    Some(cr) => {
                        resolve_cutout_cell_region(role, sa.zone, ax, hom_reg, regs, cr)
                    }
                    None => hom_reg,
                };
            }
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    reason = "unit tests fail closed via Result unwrap"
)]
mod tests {
    use super::*;
    use crate::AssemblyEntry;
    use atome_mesh::{BoundaryCond, HexSubdivision, PinCutoutHex2dMesh, hex_ring_coords};

    fn synthetic_hex_core_for_region_tests() -> CoreMap {
        let coords = hex_ring_coords(3);
        let assemblies = coords
            .into_iter()
            .enumerate()
            .map(|(index, c)| {
                let ring = c.q.abs().max(c.r.abs()).max((c.q + c.r).abs());
                let (zone, cr_bank) = match (ring, c.q, c.r) {
                    (0 | 1, _, _) => (AssemblyZone::InnerCoreMox, ControlRodBank::None),
                    (2, 0, -2) => {
                        (AssemblyZone::MainControlRod, ControlRodBank::ScpInner)
                    }
                    (2, 2, -2) => (AssemblyZone::BackupShutdown, ControlRodBank::Sac),
                    (2, -2, 2) => {
                        (AssemblyZone::MainControlRod, ControlRodBank::ScpOuter)
                    }
                    (2, _, _) => (AssemblyZone::OuterCoreMox, ControlRodBank::None),
                    (3, 3, -3) => (AssemblyZone::SteelDiluent, ControlRodBank::None),
                    (3, -3, 3) => (AssemblyZone::NeutronGuide, ControlRodBank::None),
                    _ if index % 3 == 0 => {
                        (AssemblyZone::SteelReflector, ControlRodBank::None)
                    }
                    _ => (AssemblyZone::RadialBlanket, ControlRodBank::None),
                };
                AssemblyEntry {
                    index,
                    q: c.q,
                    r: c.r,
                    ring: usize::try_from(ring).unwrap_or(0),
                    zone,
                    region_id: zone.default_region_id().to_owned(),
                    orifice_zone: usize::from(ring >= 2),
                    cr_bank,
                    n_pins: zone.default_pin_count(),
                }
            })
            .collect();
        CoreMap {
            name: "synthetic-hex-r3".to_string(),
            outer_ring: 3,
            pitch_cold_cm: 17.90,
            sector_120: false,
            assemblies,
        }
    }

    fn synthetic_axial_segments(
        nz_pb: usize,
        nz_lb: usize,
        nz_act: usize,
        nz_ub: usize,
        nz_pt: usize,
    ) -> [(usize, f64, AxialZoneKind); 5] {
        [
            (nz_pb, 20.0, AxialZoneKind::LowerPlenum),
            (nz_lb, 30.0, AxialZoneKind::LowerBlanket),
            (nz_act, 100.0, AxialZoneKind::ActiveCore),
            (nz_ub, 30.0, AxialZoneKind::UpperBlanket),
            (nz_pt, 20.0, AxialZoneKind::UpperPlenum),
        ]
    }

    fn assert_sa_rod_profile(
        weights: &AxialRodWeights,
        ax_kinds: &[AxialZoneKind],
        n_hex: usize,
        cph: usize,
        sa_idx: usize,
        expected_frac: f64,
        is_cr: bool,
    ) {
        let n_active = ax_kinds
            .iter()
            .filter(|z| matches!(z, AxialZoneKind::ActiveCore))
            .count();
        for sub in 0..cph {
            let mut active_sum = 0.0_f64;
            let mut n_partial = 0_usize;
            for (iz, &ax) in ax_kinds.iter().enumerate() {
                let cell = prism_cell_index(iz, sa_idx, sub, n_hex, cph).unwrap();
                let eta = weights.cell_rodded_frac[cell];
                match ax {
                    AxialZoneKind::ActiveCore => {
                        active_sum += eta;
                        if eta > 0.0 && eta < 1.0 {
                            n_partial += 1;
                        }
                    }
                    AxialZoneKind::LowerPlenum | AxialZoneKind::LowerBlanket => {
                        assert_eq!(eta.to_bits(), 0.0_f64.to_bits());
                    }
                    AxialZoneKind::UpperBlanket | AxialZoneKind::UpperPlenum => {
                        let expect_top = if is_cr { 1.0_f64 } else { 0.0_f64 };
                        assert_eq!(eta.to_bits(), expect_top.to_bits());
                    }
                }
            }
            let expected_sum = expected_frac * usize_to_f64(n_active);
            assert!(
                (active_sum - expected_sum).abs() < 1.0e-12,
                "sa={sa_idx}, sub={sub}: got {active_sum}, expected {expected_sum}"
            );
            let expected_partial =
                usize::from((expected_sum - expected_sum.round()).abs() > 1.0e-12);
            assert_eq!(n_partial, expected_partial);
        }
    }

    #[test]
    fn synthetic_hex_z_regions_assign_all_zones() {
        let map = synthetic_hex_core_for_region_tests();
        let n_hex = map.assemblies.len();
        let (z_edges, ax_kinds) =
            build_sfr_axial_z_edges(&synthetic_axial_segments(1, 1, 4, 1, 1));
        assert_eq!(z_edges.len(), 9);
        assert!((z_edges[8] - 200.0).abs() < 1.0e-12);
        let reg_lut = SfrRegionIndices {
            ic_mox: 0,
            oc_mox: 1,
            rad_blanket: 2,
            ax_blanket: 3,
            scp_abs: 4,
            scp_foll: 5,
            sac_abs: 6,
            dimep_dil: 7,
            neutron_guide: 7,
            steel_refl: 8,
            na_plenum: 9,
        };
        let regs_3d =
            build_core_regions_3d(&map, &ax_kinds, 1, 0.5, 0.5, 0.0, reg_lut).unwrap();
        assert_eq!(regs_3d.len(), n_hex * 8);
        assert!(regs_3d.contains(&4) && regs_3d.contains(&5) && regs_3d.contains(&7));
    }

    #[test]
    fn partial_node_rod_weights_conserve_insertion_depth_and_match_c24() {
        let map = synthetic_hex_core_for_region_tests();
        let n_hex = map.assemblies.len();
        let (_, ax_kinds) =
            build_sfr_axial_z_edges(&synthetic_axial_segments(1, 1, 10, 1, 1));

        let scp_in_idx = map
            .assemblies
            .iter()
            .position(|a| {
                a.zone == AssemblyZone::MainControlRod
                    && a.cr_bank == ControlRodBank::ScpInner
            })
            .unwrap();
        let scp_out_idx = map
            .assemblies
            .iter()
            .position(|a| {
                a.zone == AssemblyZone::MainControlRod
                    && a.cr_bank == ControlRodBank::ScpOuter
            })
            .unwrap();
        let sac_idx = map
            .assemblies
            .iter()
            .position(|a| a.zone == AssemblyZone::BackupShutdown)
            .unwrap();
        let fuel_idx = map
            .assemblies
            .iter()
            .position(|a| a.zone == AssemblyZone::InnerCoreMox)
            .unwrap();

        let cph = 6_usize;
        for ins in [0.0_f64, 0.35, 0.40, 1.0] {
            let weights = build_core_rod_weights_3d(
                &map,
                &ax_kinds,
                cph,
                ins,
                ins * 0.5,
                1.0 - ins,
            )
            .unwrap();
            assert_eq!(weights.cell_rodded_frac.len(), ax_kinds.len() * n_hex * cph);
            assert!(
                weights
                    .cell_rodded_frac
                    .iter()
                    .all(|&eta| eta.is_finite() && (0.0..=1.0).contains(&eta))
            );

            for (sa_idx, expected_frac, is_cr) in [
                (scp_in_idx, ins, true),
                (scp_out_idx, ins * 0.5, true),
                (sac_idx, 1.0 - ins, true),
                (fuel_idx, 0.0, false),
            ] {
                assert_sa_rod_profile(
                    &weights,
                    &ax_kinds,
                    n_hex,
                    cph,
                    sa_idx,
                    expected_frac,
                    is_cr,
                );
            }
        }

        let reg_lut = SfrRegionIndices {
            ic_mox: 0,
            oc_mox: 1,
            rad_blanket: 2,
            ax_blanket: 3,
            scp_abs: 4,
            scp_foll: 5,
            sac_abs: 6,
            dimep_dil: 7,
            neutron_guide: 7,
            steel_refl: 8,
            na_plenum: 9,
        };
        let regs_04 =
            build_core_regions_3d(&map, &ax_kinds, 1, 0.40, 0.40, 0.0, reg_lut).unwrap();
        let w_04 =
            build_core_rod_weights_3d(&map, &ax_kinds, 1, 0.40, 0.40, 0.0).unwrap();
        for (cell, &reg) in regs_04.iter().enumerate() {
            if reg == reg_lut.scp_abs || reg == reg_lut.sac_abs {
                assert_eq!(w_04.cell_rodded_frac[cell].to_bits(), 1.0_f64.to_bits());
            } else {
                assert_eq!(w_04.cell_rodded_frac[cell].to_bits(), 0.0_f64.to_bits());
            }
        }

        assert!(build_core_rod_weights_3d(&map, &ax_kinds, 1, -0.01, 0.0, 0.0).is_err());
        assert!(build_core_rod_weights_3d(&map, &ax_kinds, 1, 1.01, 0.0, 0.0).is_err());
        assert!(
            build_core_rod_weights_3d(&map, &ax_kinds, 1, f64::NAN, 0.0, 0.0).is_err()
        );
        assert!(build_core_rod_weights_3d(&map, &ax_kinds, 0, 0.5, 0.5, 0.0).is_err());
        let non_contig = [
            AxialZoneKind::ActiveCore,
            AxialZoneKind::UpperBlanket,
            AxialZoneKind::ActiveCore,
        ];
        assert!(build_core_rod_weights_3d(&map, &non_contig, 1, 0.5, 0.5, 0.0).is_err());
    }

    #[test]
    fn synthetic_large_hex_cutout_clusters_build_cleanly() {
        let coords = hex_ring_coords(17);
        let assemblies = coords
            .iter()
            .enumerate()
            .map(|(index, c)| {
                let ring = c.q.abs().max(c.r.abs()).max((c.q + c.r).abs());
                let (zone, cr_bank) = match (c.q, c.r) {
                    (2, 2) | (-9, 4) => {
                        (AssemblyZone::MainControlRod, ControlRodBank::ScpInner)
                    }
                    (-8, 3) => (AssemblyZone::SteelDiluent, ControlRodBank::None),
                    _ if ring <= 8 => (AssemblyZone::InnerCoreMox, ControlRodBank::None),
                    _ if ring <= 11 => (AssemblyZone::OuterCoreMox, ControlRodBank::None),
                    _ => (AssemblyZone::RadialBlanket, ControlRodBank::None),
                };
                AssemblyEntry {
                    index,
                    q: c.q,
                    r: c.r,
                    ring: usize::try_from(ring).unwrap_or(0),
                    zone,
                    region_id: zone.default_region_id().to_owned(),
                    orifice_zone: usize::from(ring >= 9),
                    cr_bank,
                    n_pins: zone.default_pin_count(),
                }
            })
            .collect();
        let map = CoreMap {
            name: "synthetic-hex-r17".to_string(),
            outer_ring: 17,
            pitch_cold_cm: 17.90,
            sector_120: false,
            assemblies,
        };
        let regs = vec![0_usize; coords.len()];

        for preset in [
            CutoutClusterPreset::Ring4Scp7Sa,
            CutoutClusterPreset::OuterScpDimep7Sa,
        ] {
            let cutouts = build_sfr_cutout_cluster(&map, preset).unwrap();
            assert_eq!(cutouts.len(), 7);
            let mesh2d = PinCutoutHex2dMesh::new(
                &coords,
                &regs,
                17.90,
                HexSubdivision::Tri(1),
                &cutouts,
                None,
                BoundaryCond::Vacuum,
            )
            .unwrap();
            let total_area: f64 = mesh2d.cell_volumes().iter().sum();
            let expect = 919.0 * 0.5 * 3.0_f64.sqrt() * 17.90 * 17.90;
            assert!((total_area - expect).abs() / expect < 1.0e-12);
        }
    }
}
