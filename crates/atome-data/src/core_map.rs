// SPDX-License-Identifier: MIT

//! Hexagonal SFR lattice map, 120° rotational sector symmetry, and pin-power reconstruction
//! (`C16`/`C17`) data structures.
//!
//! All core maps store validated axial `(q, r)` hex coordinates; 120° `C3` rotational sectors
//! map through [`canonical_sector120_coord`]. Plant-specific layouts belong outside `atome-core`.

use std::collections::BTreeSet;

use atome_kernel::cast::usize_to_u32;
use atome_kernel::hexgeom::{HEX_MAX_RING, hex_patch_count, hex_sector120_count};
use atome_kernel::prefix::exclusive_prefix_sum;
pub use atome_mesh::{canonical_sector120_coord, hex_ring_of, in_sector120_fundamental};

use crate::{DataError, NuclearDataBundle};

// - enumerations section                                                             - //

/// Physical zone classification for each hexagonal subassembly in an SFR core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssemblyZone {
    /// Inner-core annular MOX fissile subassembly (`271` pins, `region_id = "ic_mox"`).
    InnerCoreMox,
    /// Outer-core higher-enrichment annular MOX subassembly (`271` pins, `region_id = "oc_mox"`).
    OuterCoreMox,
    /// Radial blanket depleted UO2 fertile subassembly (`91` pins, `region_id = "rad_blanket"`).
    RadialBlanket,
    /// Main control & shutdown bank `SCP` (`31` 90%-enriched B4C pins, `region_id = "scp_abs"`).
    MainControlRod,
    /// Backup complementary shutdown bank `SAC` (`31` B4C pins, `region_id = "sac_abs"`).
    BackupShutdown,
    /// Steel/sodium flux-flattening diluent `DIMEP` (`region_id = "dimep_dil"`).
    SteelDiluent,
    /// Peripheral helium/steel neutron guide channel `GDN` (`region_id = "neutron_guide"`).
    NeutronGuide,
    /// Outer 316Ti stainless steel shielding/reflector subassembly (`region_id = "steel_refl"`).
    SteelReflector,
}

impl AssemblyZone {
    /// Default `NuclearDataBundle` region string for active/main axial zone.
    ///
    /// # Examples
    ///
    /// ```
    /// use atome_data::AssemblyZone;
    ///
    /// assert_eq!(AssemblyZone::InnerCoreMox.default_region_id(), "ic_mox");
    /// assert_eq!(AssemblyZone::InnerCoreMox.default_pin_count(), 271);
    /// assert_eq!(AssemblyZone::parse("scp")?, AssemblyZone::MainControlRod);
    /// # Ok::<(), atome_data::DataError>(())
    /// ```
    #[must_use]
    pub const fn default_region_id(self) -> &'static str {
        match self {
            Self::InnerCoreMox => "ic_mox",
            Self::OuterCoreMox => "oc_mox",
            Self::RadialBlanket => "rad_blanket",
            Self::MainControlRod => "scp_abs",
            Self::BackupShutdown => "sac_abs",
            Self::SteelDiluent => "dimep_dil",
            Self::NeutronGuide => "neutron_guide",
            Self::SteelReflector => "steel_refl",
        }
    }

    /// Physical fuel, blanket, or absorber pin count (`271` MOX, `91` RB, `31` B4C, `0` bypass).
    #[must_use]
    pub const fn default_pin_count(self) -> usize {
        match self {
            Self::InnerCoreMox | Self::OuterCoreMox => 271,
            Self::RadialBlanket => 91,
            Self::MainControlRod | Self::BackupShutdown => 31,
            Self::SteelDiluent | Self::NeutronGuide | Self::SteelReflector => 0,
        }
    }

    /// Integer tag `0..=7` for categorical heatmap visualization.
    #[must_use]
    pub const fn category_id(self) -> usize {
        match self {
            Self::InnerCoreMox => 0,
            Self::OuterCoreMox => 1,
            Self::RadialBlanket => 2,
            Self::MainControlRod => 3,
            Self::BackupShutdown => 4,
            Self::SteelDiluent => 5,
            Self::NeutronGuide => 6,
            Self::SteelReflector => 7,
        }
    }

    /// Parse canonical zone identifier string.
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` on unknown zone tag.
    pub fn parse(tag: &str) -> Result<Self, DataError> {
        match tag {
            "InnerCoreMox" | "ic_mox" => Ok(Self::InnerCoreMox),
            "OuterCoreMox" | "oc_mox" => Ok(Self::OuterCoreMox),
            "RadialBlanket" | "rad_blanket" => Ok(Self::RadialBlanket),
            "MainControlRod" | "scp" => Ok(Self::MainControlRod),
            "BackupShutdown" | "sac" => Ok(Self::BackupShutdown),
            "SteelDiluent" | "dimep" => Ok(Self::SteelDiluent),
            "NeutronGuide" | "neutron_guide" | "NEUTRON_GUIDE" | "ng" => {
                Ok(Self::NeutronGuide)
            }
            "SteelReflector" | "steel_refl" => Ok(Self::SteelReflector),
            _ => Err(DataError::InvalidInput(format!(
                "unknown AssemblyZone '{tag}'"
            ))),
        }
    }

    /// Canonical serialized tag string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InnerCoreMox => "InnerCoreMox",
            Self::OuterCoreMox => "OuterCoreMox",
            Self::RadialBlanket => "RadialBlanket",
            Self::MainControlRod => "MainControlRod",
            Self::BackupShutdown => "BackupShutdown",
            Self::SteelDiluent => "SteelDiluent",
            Self::NeutronGuide => "NeutronGuide",
            Self::SteelReflector => "SteelReflector",
        }
    }
}

/// Control-rod curtain / bank membership for axially movable absorbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlRodBank {
    /// Not a movable absorber rod.
    None,
    /// Inner curtain main control rod (`6` SCP SAs).
    ScpInner,
    /// Outer curtain main control rod (`15` SCP SAs).
    ScpOuter,
    /// Backup complementary shutdown rod (`3` SAC SAs).
    Sac,
}

impl ControlRodBank {
    /// Parse bank string tag.
    ///
    /// # Errors
    /// Returns `DataError::InvalidInput` if unrecognized.
    pub fn parse(tag: &str) -> Result<Self, DataError> {
        match tag {
            "None" | "none" => Ok(Self::None),
            "ScpInner" | "scp_inner" => Ok(Self::ScpInner),
            "ScpOuter" | "scp_outer" => Ok(Self::ScpOuter),
            "Sac" | "sac" => Ok(Self::Sac),
            _ => Err(DataError::InvalidInput(format!(
                "unknown ControlRodBank '{tag}'"
            ))),
        }
    }

    /// Canonical serialized tag string.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "None",
            Self::ScpInner => "ScpInner",
            Self::ScpOuter => "ScpOuter",
            Self::Sac => "Sac",
        }
    }
}

// - structures section                                                               - //

/// Metadata for a single hexagonal subassembly in `(q, r)` core coordinates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssemblyEntry {
    /// Zero-based subassembly index in the core map.
    pub index: usize,
    /// Axial hex lattice coordinate `q`.
    pub q: i32,
    /// Axial hex lattice coordinate `r`.
    pub r: i32,
    /// Hexagonal ring index `max(|q|, |r|, |q + r|)`.
    pub ring: usize,
    /// Subassembly core zone.
    pub zone: AssemblyZone,
    /// Active/midplane `NuclearDataBundle` region ID string.
    pub region_id: String,
    /// Inlet orificing gagging zone (`0..=10`: `0..=6` fuel/blanket, `7` absorbers,
    /// `8` diluent, `9` reflector, `10` neutron guide).
    pub orifice_zone: usize,
    /// Control-rod bank tag (or `None`).
    pub cr_bank: ControlRodBank,
    /// Number of fuel, blanket, or absorber pins inside this subassembly.
    pub n_pins: usize,
}

/// Verified inventory summary across assemblies and physical pins.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreInventory {
    /// Total hexagonal subassemblies (`919` full core, `307` 120° sector).
    pub n_total: usize,
    /// Inner-core MOX subassemblies (`190` full / `64` sector).
    pub n_ic_mox: usize,
    /// Outer-core MOX subassemblies (`168` full / `56` sector).
    pub n_oc_mox: usize,
    /// Radial blanket UO2 subassemblies (`225` full / `75` sector).
    pub n_rb: usize,
    /// Main SCP control-rod subassemblies (`21` full / `7` sector).
    pub n_scp: usize,
    /// Inner SCP curtain count (`6` full / `2` sector).
    pub n_scp_inner: usize,
    /// Outer SCP curtain count (`15` full / `5` sector).
    pub n_scp_outer: usize,
    /// Backup SAC shutdown subassemblies (`3` full / `1` sector).
    pub n_sac: usize,
    /// Steel diluent DIMEP subassemblies (`18` full / `6` sector in `CMP`).
    pub n_dimep: usize,
    /// Neutron guide subassemblies (`3` full / `1` sector).
    pub n_neutron_guide: usize,
    /// 316Ti steel reflector subassemblies (`291` full / `97` sector).
    pub n_refl: usize,
    /// Total physical MOX fuel pins (`97,018` full / `32,520` sector).
    pub total_mox_pins: usize,
    /// Total physical depleted UO2 blanket pins (`20,475` full / `6,825` sector).
    pub total_rb_pins: usize,
    /// Total physical B4C absorber pins (`744` full / `248` sector).
    pub total_absorber_pins: usize,
}

impl CoreInventory {
    /// Sum of fuel (`MOX`) and radial blanket (`UO2`) pins (`117,493` full core).
    #[must_use]
    pub const fn total_fuel_and_blanket_pins(&self) -> usize {
        self.total_mox_pins + self.total_rb_pins
    }
}

/// Canonical validated 2D core map (`919` full core or `307` 120° rotational sector).
#[derive(Clone, Debug, PartialEq)]
pub struct CoreMap {
    /// Descriptive core map identifier.
    pub name: String,
    /// Outermost hexagonal ring index `R`.
    pub outer_ring: usize,
    /// Cold (20 °C) diagrid flat-to-flat assembly pitch `[cm]`.
    pub pitch_cold_cm: f64,
    /// True if this map represents the `120°` rotational sector.
    pub sector_120: bool,
    /// Ordered assembly descriptors.
    pub assemblies: Vec<AssemblyEntry>,
}

// - functions section                                                                - //

impl CoreMap {
    /// Extracts the connected 120° rotational symmetry sector verified against `atome_kernel::hexgeom::hex_sector120_count`.
    ///
    /// # Errors
    /// Returns `DataError::InvalidCoreMap` if sector count mismatches `hex_sector120_count`.
    pub fn to_sector_120(&self) -> Result<Self, DataError> {
        let expected = hex_sector120_count(self.outer_ring);
        let mut sector_assemblies = Vec::with_capacity(expected);
        for sa in &self.assemblies {
            if in_sector120_fundamental(sa.q, sa.r) {
                let mut entry = sa.clone();
                entry.index = sector_assemblies.len();
                sector_assemblies.push(entry);
            }
        }
        if sector_assemblies.len() != expected {
            return Err(DataError::InvalidCoreMap(format!(
                "120-deg sector count {} != C17 hex_sector120_count({})={expected}",
                sector_assemblies.len(),
                self.outer_ring
            )));
        }
        sector_assemblies.shrink_to_fit();
        let sector = Self {
            name: format!("{}-Sector120", self.name),
            outer_ring: self.outer_ring,
            pitch_cold_cm: self.pitch_cold_cm,
            sector_120: true,
            assemblies: sector_assemblies,
        };
        let _ = sector.validate()?;
        Ok(sector)
    }

    /// Validates coordinates, pin counts, index ordering, bank/zone consistency, and returns the [`CoreInventory`].
    ///
    /// # Errors
    /// Returns `DataError::InvalidCoreMap` on invalid pitch, duplicates, out-of-range coordinates, or pin mismatches.
    pub fn validate(&self) -> Result<CoreInventory, DataError> {
        if !self.pitch_cold_cm.is_finite() || self.pitch_cold_cm <= 0.0 {
            return Err(DataError::InvalidCoreMap(
                "CoreMap pitch_cold_cm must be finite and > 0".to_string(),
            ));
        }
        // The C17 counts are proved only for `outer_ring <= HEX_MAX_RING` (their precondition);
        // a map read from untrusted JSON must be rejected before calling them.
        if self.outer_ring > HEX_MAX_RING {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap outer_ring {} exceeds the supported maximum {HEX_MAX_RING}",
                self.outer_ring
            )));
        }
        let expected_n = if self.sector_120 {
            hex_sector120_count(self.outer_ring)
        } else {
            hex_patch_count(self.outer_ring)
        };
        if self.assemblies.len() != expected_n {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap assembly count {} != expected {expected_n} (outer_ring={}, sector_120={})",
                self.assemblies.len(),
                self.outer_ring,
                self.sector_120
            )));
        }
        let mut seen = BTreeSet::new();
        let mut inv = CoreInventory {
            n_total: self.assemblies.len(),
            n_ic_mox: 0,
            n_oc_mox: 0,
            n_rb: 0,
            n_scp: 0,
            n_scp_inner: 0,
            n_scp_outer: 0,
            n_sac: 0,
            n_dimep: 0,
            n_neutron_guide: 0,
            n_refl: 0,
            total_mox_pins: 0,
            total_rb_pins: 0,
            total_absorber_pins: 0,
        };
        for (idx, sa) in self.assemblies.iter().enumerate() {
            self.validate_assembly_entry(idx, sa, &mut seen, &mut inv)?;
        }
        Ok(inv)
    }

    /// Validates one assembly entry's index, ring, uniqueness, sector membership, pin count,
    /// region ID safety, orifice zone, and control-rod bank consistency, updating `inv`.
    fn validate_assembly_entry(
        &self,
        idx: usize,
        sa: &AssemblyEntry,
        seen: &mut BTreeSet<(i32, i32)>,
        inv: &mut CoreInventory,
    ) -> Result<(), DataError> {
        if sa.index != idx {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap entry index {} != position {idx}",
                sa.index
            )));
        }
        let ring = hex_ring_of(sa.q, sa.r);
        if ring != sa.ring || ring > self.outer_ring {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap assembly {idx} ring {} invalid for ({}, {})",
                sa.ring, sa.q, sa.r
            )));
        }
        if !seen.insert((sa.q, sa.r)) {
            return Err(DataError::InvalidCoreMap(format!(
                "duplicate CoreMap coordinate ({}, {})",
                sa.q, sa.r
            )));
        }
        // With the count (`C17`) and distinctness checks, sector membership pins a 120° map
        // to exactly the fundamental sector: `C23` enumerates its `R(R + 1) + 1` hexagons.
        if self.sector_120 && !in_sector120_fundamental(sa.q, sa.r) {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap assembly {idx} ({}, {}) lies outside the 120-deg sector (C23)",
                sa.q, sa.r
            )));
        }
        if sa.n_pins != sa.zone.default_pin_count() {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap assembly {idx} pin count {} mismatches zone {:?}",
                sa.n_pins, sa.zone
            )));
        }
        if sa.region_id.is_empty()
            || sa.region_id.contains('/')
            || sa.region_id.contains('\\')
            || sa.region_id.contains('\0')
            || sa.region_id == "."
            || sa.region_id.contains("..")
        {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap assembly {idx} has unsafe region_id '{}'",
                sa.region_id
            )));
        }
        if sa.orifice_zone > 10 {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap assembly {idx} orifice_zone {} exceeds maximum 10",
                sa.orifice_zone
            )));
        }
        let bank_ok = match sa.zone {
            AssemblyZone::MainControlRod => {
                matches!(
                    sa.cr_bank,
                    ControlRodBank::ScpInner | ControlRodBank::ScpOuter
                )
            }
            AssemblyZone::BackupShutdown => sa.cr_bank == ControlRodBank::Sac,
            _ => sa.cr_bank == ControlRodBank::None,
        };
        if !bank_ok {
            return Err(DataError::InvalidCoreMap(format!(
                "CoreMap assembly {idx} cr_bank {:?} inconsistent with zone {:?}",
                sa.cr_bank, sa.zone
            )));
        }
        match sa.zone {
            AssemblyZone::InnerCoreMox => {
                inv.n_ic_mox += 1;
                inv.total_mox_pins += sa.n_pins;
            }
            AssemblyZone::OuterCoreMox => {
                inv.n_oc_mox += 1;
                inv.total_mox_pins += sa.n_pins;
            }
            AssemblyZone::RadialBlanket => {
                inv.n_rb += 1;
                inv.total_rb_pins += sa.n_pins;
            }
            AssemblyZone::MainControlRod => {
                inv.n_scp += 1;
                inv.total_absorber_pins += sa.n_pins;
                match sa.cr_bank {
                    ControlRodBank::ScpInner => inv.n_scp_inner += 1,
                    ControlRodBank::ScpOuter => inv.n_scp_outer += 1,
                    _ => {}
                }
            }
            AssemblyZone::BackupShutdown => {
                inv.n_sac += 1;
                inv.total_absorber_pins += sa.n_pins;
            }
            AssemblyZone::SteelDiluent => inv.n_dimep += 1,
            AssemblyZone::NeutronGuide => inv.n_neutron_guide += 1,
            AssemblyZone::SteelReflector => inv.n_refl += 1,
        }
        Ok(())
    }
}

/// Tier 1 reconstructed pin-by-pin core power map (`117,493` fuel+blanket pins in full core).
#[derive(Clone, Debug, PartialEq)]
pub struct PinReconResult {
    /// Exclusive prefix-sum offset array (`len == n_sa + 1`) built via Creusot `C16`.
    pub sa_pin_offsets: Vec<u32>,
    /// Reconstructed individual pin powers `[W]` (`len == total_fuel_and_blanket_pins`).
    pub pin_powers_w: Vec<f64>,
    /// Intra-assembly peaking factor `F_q_sa = P_pin_max / P_pin_avg` per assembly (`1.0` for non-fuel).
    pub fq_per_sa: Vec<f64>,
    /// Maximum single-pin power `[W]` per assembly (`0.0` if non-fuel).
    pub peak_pin_power_w_per_sa: Vec<f64>,
    /// 0-based pin index of the peak pin within each assembly.
    pub peak_pin_local_idx: Vec<usize>,
    /// Maximum relative power conservation error `|sum_i P_pin[i] - P_SA| / P_SA`.
    pub max_conservation_rel_err: f64,
    /// Global peak pin index `(sa_idx, local_pin_idx, power_w)` across the entire core.
    pub global_peak_pin: (usize, usize, f64),
}

/// Writes reconstructed pin powers `[W]` into `pin_slice` (`len == np`) using bundle form
/// factors weighted by a capped radial cosine tilt (`<= 0.15`), renormalized to conserve `p_sa`.
/// Reuses `weights` across assemblies to avoid per-assembly heap allocations.
/// Returns `(peak_pin_w, peak_local_idx, fq, conservation_rel_err)`.
fn reconstruct_single_sa_pins(
    form_opt: Option<&[f64]>,
    np: usize,
    p_sa: f64,
    tilt_opt: Option<f64>,
    pin_slice: &mut [f64],
    weights: &mut Vec<f64>,
) -> Result<(f64, usize, f64, f64), DataError> {
    let tilt = tilt_opt.unwrap_or(0.0).min(0.15);
    let np_f = f64::from(usize_to_u32(np)?);
    let p_avg = p_sa / np_f;

    weights.clear();
    weights.reserve(np.saturating_sub(weights.capacity()));
    let mut w_sum = 0.0_f64;
    for local_p in 0..np {
        let base_f = form_opt
            .and_then(|ff| ff.get(local_p).copied())
            .unwrap_or(1.0);
        let tilt_phase = if local_p == 0 {
            0.0
        } else {
            let (ring, pos) = atome_kernel::hexgeom::hex_index_to_ring_pos(local_p);
            let ring_len = 6 * ring;
            let angle = 2.0 * std::f64::consts::PI * f64::from(usize_to_u32(pos)?)
                / f64::from(usize_to_u32(ring_len)?);
            // Linear radial attenuation reaching 1.0 at ring 9 (271-pin MOX outer edge).
            angle.cos() * (f64::from(usize_to_u32(ring)?) / 9.0).min(1.0)
        };
        // Floor weights above zero so skewed tilts never produce negative pin powers.
        let w = (base_f * (1.0 + tilt * tilt_phase)).max(1.0e-6);
        w_sum += w;
        weights.push(w);
    }

    let scale = np_f / w_sum;
    let mut sa_sum = 0.0_f64;
    let mut local_max = 0.0_f64;
    let mut local_best = 0_usize;
    for (local_p, (dst, &w)) in pin_slice.iter_mut().zip(weights.iter()).enumerate() {
        let pw = p_avg * w * scale;
        *dst = pw;
        sa_sum += pw;
        if pw > local_max {
            local_max = pw;
            local_best = local_p;
        }
    }
    let rel_err = if p_sa > 0.0 {
        (sa_sum - p_sa).abs() / p_sa
    } else {
        0.0
    };
    let fq = if p_avg > 0.0 { local_max / p_avg } else { 1.0 };
    Ok((local_max, local_best, fq, rel_err))
}

/// Reconstructs individual pin powers for every fuel and blanket pin (`117,493` pins on `919`-SA
/// core) by combining per-assembly power `sa_power_w[sa]` with Schema v1.5 `/pin_recon/{reg}/form_factors`
/// and optional intra-assembly flux gradient tilt `sa_tilt_amp[sa]`.
///
/// Exact assembly power conservation `sum_p P_pin[p] == P_SA` is preserved to machine precision.
///
/// # Errors
/// Returns `DataError::InvalidInput` if lengths mismatch or power inputs are negative/non-finite.
pub fn reconstruct_core_pin_powers(
    map: &CoreMap,
    sa_power_w: &[f64],
    sa_tilt_amp: Option<&[f64]>,
    bundle: &NuclearDataBundle,
) -> Result<PinReconResult, DataError> {
    let n_sa = map.assemblies.len();
    if sa_power_w.len() != n_sa || sa_power_w.iter().any(|&p| !p.is_finite() || p < 0.0) {
        return Err(DataError::InvalidInput(
            "sa_power_w length mismatch or negative/non-finite value".to_string(),
        ));
    }
    if let Some(tilt) = sa_tilt_amp
        && (tilt.len() != n_sa || tilt.iter().any(|&v| !v.is_finite() || v < 0.0))
    {
        return Err(DataError::InvalidInput(
            "sa_tilt_amp length mismatch or invalid value".to_string(),
        ));
    }

    let pin_counts: Vec<usize> = map
        .assemblies
        .iter()
        .map(|sa| match sa.zone {
            AssemblyZone::InnerCoreMox
            | AssemblyZone::OuterCoreMox
            | AssemblyZone::RadialBlanket => sa.n_pins,
            _ => 0,
        })
        .collect();
    let ptr_usize = exclusive_prefix_sum(&pin_counts)?;
    let mut sa_pin_offsets = Vec::with_capacity(ptr_usize.len());
    for &p in &ptr_usize {
        sa_pin_offsets.push(usize_to_u32(p)?);
    }
    let total_pins = *ptr_usize.last().unwrap_or(&0);
    let mut pin_powers_w = vec![0.0_f64; total_pins];
    let mut fq_per_sa = vec![1.0_f64; n_sa];
    let mut peak_pin_power_w_per_sa = vec![0.0_f64; n_sa];
    let mut peak_pin_local_idx = vec![0_usize; n_sa];
    let mut max_conservation_rel_err = 0.0_f64;
    let mut global_peak = (0_usize, 0_usize, 0.0_f64);

    // Pre-index region form factors once when present so the assembly loop avoids linear scans.
    let form_map = bundle.has_pin_form_factors().then(|| {
        bundle
            .manifest()
            .region_ids
            .iter()
            .enumerate()
            .filter_map(|(ri, id)| {
                bundle.pin_form_factors(ri).map(|ff| (id.as_str(), ff))
            })
            .collect::<std::collections::HashMap<&str, &[f64]>>()
    });
    let max_np = pin_counts.iter().copied().max().unwrap_or(0);
    let mut weights_buf = Vec::with_capacity(max_np);

    for (a_idx, sa) in map.assemblies.iter().enumerate() {
        let np = pin_counts[a_idx];
        if np == 0 {
            continue;
        }
        let form_opt = form_map
            .as_ref()
            .and_then(|fm| fm.get(sa.region_id.as_str()).copied());
        let start = ptr_usize[a_idx];
        let end = ptr_usize[a_idx + 1];
        let (local_max, local_best, fq, err) = reconstruct_single_sa_pins(
            form_opt,
            np,
            sa_power_w[a_idx],
            sa_tilt_amp.map(|t| t[a_idx]),
            &mut pin_powers_w[start..end],
            &mut weights_buf,
        )?;
        fq_per_sa[a_idx] = fq;
        peak_pin_power_w_per_sa[a_idx] = local_max;
        peak_pin_local_idx[a_idx] = local_best;
        max_conservation_rel_err = max_conservation_rel_err.max(err);
        if local_max > global_peak.2 {
            global_peak = (a_idx, local_best, local_max);
        }
    }

    Ok(PinReconResult {
        sa_pin_offsets,
        pin_powers_w,
        fq_per_sa,
        peak_pin_power_w_per_sa,
        peak_pin_local_idx,
        max_conservation_rel_err,
        global_peak_pin: global_peak,
    })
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

    fn synthetic_hex_core_r3() -> CoreMap {
        let outer_ring = 3_usize;
        let r_max = i32::try_from(outer_ring).unwrap();
        let mut assemblies = Vec::with_capacity(hex_patch_count(outer_ring));
        for q in -r_max..=r_max {
            let r1 = (-r_max).max(-q - r_max);
            let r2 = r_max.min(-q + r_max);
            for r in r1..=r2 {
                let ring = hex_ring_of(q, r);
                let (zone, cr_bank, orifice_zone) = match ring {
                    0 => (AssemblyZone::SteelDiluent, ControlRodBank::None, 8),
                    1 => (AssemblyZone::InnerCoreMox, ControlRodBank::None, 0),
                    2 => {
                        let (fq, fr) = canonical_sector120_coord(q, r).unwrap();
                        if (fq, fr) == (0, 2) {
                            (AssemblyZone::MainControlRod, ControlRodBank::ScpInner, 7)
                        } else if (fq, fr) == (1, 1) {
                            (AssemblyZone::BackupShutdown, ControlRodBank::Sac, 7)
                        } else {
                            (AssemblyZone::OuterCoreMox, ControlRodBank::None, 2)
                        }
                    }
                    _ => (AssemblyZone::RadialBlanket, ControlRodBank::None, 4),
                };
                assemblies.push(AssemblyEntry {
                    index: assemblies.len(),
                    q,
                    r,
                    ring,
                    zone,
                    region_id: zone.default_region_id().to_string(),
                    orifice_zone,
                    cr_bank,
                    n_pins: zone.default_pin_count(),
                });
            }
        }
        CoreMap {
            name: "Synthetic-Hex-37".to_string(),
            outer_ring,
            pitch_cold_cm: 15.0,
            sector_120: false,
            assemblies,
        }
    }

    #[test]
    fn synthetic_hex_core_and_sector120_inventory_are_exact() {
        let map = synthetic_hex_core_r3();
        let inv = map.validate().unwrap();
        assert_eq!(inv.n_total, 37);
        assert_eq!(
            (inv.n_dimep, inv.n_ic_mox, inv.n_scp_inner, inv.n_sac),
            (1, 6, 3, 3)
        );
        assert_eq!((inv.n_oc_mox, inv.n_rb), (6, 18));

        let sec = map.to_sector_120().unwrap();
        let sec_inv = sec.validate().unwrap();
        assert_eq!(sec_inv.n_total, 13);
        assert_eq!(
            (
                sec_inv.n_dimep,
                sec_inv.n_ic_mox,
                sec_inv.n_scp_inner,
                sec_inv.n_sac
            ),
            (1, 2, 1, 1)
        );
    }

    #[test]
    fn synthetic_hex_core_preserves_c3_symmetry() {
        use std::collections::BTreeMap;

        let map = synthetic_hex_core_r3();
        let by_qr: BTreeMap<(i32, i32), &AssemblyEntry> =
            map.assemblies.iter().map(|a| ((a.q, a.r), a)).collect();
        for sa in &map.assemblies {
            let rot = (-sa.q - sa.r, sa.q);
            let partner = by_qr[&rot];
            assert_eq!(
                (
                    partner.zone,
                    partner.cr_bank,
                    partner.orifice_zone,
                    partner.n_pins
                ),
                (sa.zone, sa.cr_bank, sa.orifice_zone, sa.n_pins)
            );
        }
    }

    #[test]
    fn extreme_and_off_sector_coordinates_fail_closed() {
        assert_eq!(hex_ring_of(i32::MIN, 0), usize::MAX);
        assert_eq!(hex_ring_of(i32::MAX, i32::MAX), usize::MAX);
        assert_eq!(canonical_sector120_coord(i32::MIN, i32::MIN), None);
        assert!(!in_sector120_fundamental(i32::MIN, i32::MIN));

        let mut map = synthetic_hex_core_r3();
        map.assemblies[5].q = i32::MIN;
        assert!(matches!(map.validate(), Err(DataError::InvalidCoreMap(_))));

        let mut huge = synthetic_hex_core_r3();
        huge.outer_ring = usize::MAX;
        assert!(matches!(huge.validate(), Err(DataError::InvalidCoreMap(_))));

        let mut sec = synthetic_hex_core_r3().to_sector_120().unwrap();
        let sa = &mut sec.assemblies[1];
        let (q, r) = (sa.q, sa.r);
        (sa.q, sa.r) = (-q - r, q);
        assert!(matches!(sec.validate(), Err(DataError::InvalidCoreMap(_))));

        let mut bad_bank = synthetic_hex_core_r3();
        bad_bank.assemblies[0].cr_bank = ControlRodBank::ScpInner;
        assert!(matches!(
            bad_bank.validate(),
            Err(DataError::InvalidCoreMap(_))
        ));

        let mut bad_orif = synthetic_hex_core_r3();
        bad_orif.assemblies[0].orifice_zone = 11;
        assert!(matches!(
            bad_orif.validate(),
            Err(DataError::InvalidCoreMap(_))
        ));
    }
}
