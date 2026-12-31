// SPDX-License-Identifier: MIT

//! Declarative hexagonal SFR core specification builders for fast-spectrum reactor designs.

use std::collections::BTreeMap;
use std::path::Path;

use atome_data::{ControlRodBank, CoreMap};
use atome_io::load_core_map;
use atome_mesh::{AxialCoord, BoundaryCond, Hex2dMesh, HexSubdivision, HexZMesh};
use atome_th::{
    CoreZoneChannelMap, MultiChannelThModel, OrificeSchedule, ThModelConfig,
    ThermalExpansionParams, build_core_channels,
};

use crate::error::{Result, SfrError};

// - structures section                                                               - //

/// One axial zone segment for multi-zone SFR cores (e.g., `CFV` lower fertile,
/// fissile core, upper sodium plenum, and steel shielding).
#[derive(Clone, Debug, PartialEq)]
pub struct AxialSegmentSpec {
    /// Number of uniform finite-volume axial layers inside this segment (`>= 1`).
    pub n_layers: usize,
    /// Total physical thickness of this segment `[cm]` (`> 0.0`).
    pub thickness_cm: f64,
    /// Bundle region ID assigned to non-active layers (or default active fallback).
    pub region_id: String,
    /// Marks whether this segment belongs to the contiguous active core height.
    pub is_active: bool,
}

/// Axial discretization stack and plenum/reflector region identifiers.
///
/// # Examples
///
/// ```
/// use atome_sfr::AxialStackSpec;
///
/// let stack = AxialStackSpec::try_new(vec![10.0, 20.0, 10.0], (1, 2), "lower", "upper")?;
/// assert_eq!(stack.dz_cm.len(), 3);
/// assert_eq!(stack.active_range, (1, 2));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct AxialStackSpec {
    /// Axial layer thicknesses `[cm]`, bottom to top (`len == nz`).
    pub dz_cm: Vec<f64>,
    /// Half-open layer range `[start, end)` representing the active core zone.
    pub active_range: (usize, usize),
    /// Bundle region ID assigned to axial layers strictly below `active_range.0`.
    pub lower_region_id: String,
    /// Bundle region ID assigned to axial layers at or above `active_range.1`.
    pub upper_region_id: String,
    /// Optional per-layer non-active region overrides (populated by [`Self::from_segments`]).
    layer_regions: Option<Vec<String>>,
}

impl AxialStackSpec {
    // constructors
    /// Constructs a validated axial stack specification with uniform lower/upper regions.
    ///
    /// # Errors
    /// Returns [`SfrError::InvalidSpec`] if `dz_cm` is empty, contains non-finite/non-positive
    /// entries, `active_range` is invalid, or either plenum region ID is empty.
    pub fn try_new(
        dz_cm: Vec<f64>,
        active_range: (usize, usize),
        lower_region_id: impl Into<String>,
        upper_region_id: impl Into<String>,
    ) -> Result<Self> {
        if dz_cm.is_empty() {
            return Err(SfrError::InvalidSpec(
                "AxialStackSpec dz_cm must be non-empty".to_string(),
            ));
        }
        for (idx, &dz) in dz_cm.iter().enumerate() {
            if !dz.is_finite() || dz <= 0.0 {
                return Err(SfrError::InvalidSpec(format!(
                    "AxialStackSpec dz_cm[{idx}] must be finite and > 0 (got {dz})"
                )));
            }
        }
        if active_range.0 >= active_range.1 || active_range.1 > dz_cm.len() {
            return Err(SfrError::InvalidSpec(format!(
                "AxialStackSpec active_range {:?} invalid for nz={}",
                active_range,
                dz_cm.len()
            )));
        }
        let lower_region_id = lower_region_id.into();
        let upper_region_id = upper_region_id.into();
        if lower_region_id.trim().is_empty() || upper_region_id.trim().is_empty() {
            return Err(SfrError::InvalidSpec(
                "AxialStackSpec plenum region IDs must be non-empty".to_string(),
            ));
        }
        Ok(Self {
            dz_cm,
            active_range,
            lower_region_id,
            upper_region_id,
            layer_regions: None,
        })
    }

    /// Constructs a validated multi-segment axial stack (supporting lower fertile
    /// blankets, upper sodium plenums, and heterogeneous axial reflectors).
    ///
    /// # Errors
    /// Returns [`SfrError::InvalidSpec`] if `segments` is empty, any segment has invalid
    /// layer count/thickness/region ID, or active segments are missing or non-contiguous.
    pub fn from_segments(segments: &[AxialSegmentSpec]) -> Result<Self> {
        if segments.is_empty() {
            return Err(SfrError::InvalidSpec(
                "AxialStackSpec segments must be non-empty".to_string(),
            ));
        }
        let mut dz_cm = Vec::new();
        let mut layer_regions = Vec::new();
        let mut active_lo: Option<usize> = None;
        let mut active_hi: usize = 0;
        let mut seen_post_active = false;

        for (seg_idx, seg) in segments.iter().enumerate() {
            if seg.n_layers == 0 {
                return Err(SfrError::InvalidSpec(format!(
                    "AxialSegmentSpec[{seg_idx}] n_layers must be >= 1"
                )));
            }
            if !seg.thickness_cm.is_finite() || seg.thickness_cm <= 0.0 {
                return Err(SfrError::InvalidSpec(format!(
                    "AxialSegmentSpec[{seg_idx}] thickness_cm must be finite and > 0 (got {})",
                    seg.thickness_cm
                )));
            }
            if seg.region_id.trim().is_empty() {
                return Err(SfrError::InvalidSpec(format!(
                    "AxialSegmentSpec[{seg_idx}] region_id must be non-empty"
                )));
            }
            let n_f = u32::try_from(seg.n_layers).map_err(|_| {
                SfrError::InvalidSpec(format!(
                    "AxialSegmentSpec[{seg_idx}] n_layers overflows u32"
                ))
            })?;
            let dz = seg.thickness_cm / f64::from(n_f);
            let start = dz_cm.len();
            if seg.is_active {
                if seen_post_active {
                    return Err(SfrError::InvalidSpec(
                        "AxialStackSpec active segments must be contiguous".to_string(),
                    ));
                }
                if active_lo.is_none() {
                    active_lo = Some(start);
                }
                active_hi = start + seg.n_layers;
            } else if active_lo.is_some() {
                seen_post_active = true;
            }
            for _ in 0..seg.n_layers {
                dz_cm.push(dz);
                layer_regions.push(seg.region_id.clone());
            }
        }

        let Some(act_lo) = active_lo else {
            return Err(SfrError::InvalidSpec(
                "AxialStackSpec requires at least one active segment".to_string(),
            ));
        };
        let lower_region_id = layer_regions
            .first()
            .cloned()
            .unwrap_or_else(|| "lower_plenum".to_string());
        let upper_region_id = layer_regions
            .last()
            .cloned()
            .unwrap_or_else(|| "upper_plenum".to_string());
        Ok(Self {
            dz_cm,
            active_range: (act_lo, active_hi),
            lower_region_id,
            upper_region_id,
            layer_regions: Some(layer_regions),
        })
    }

    // functions
    /// Number of axial layers.
    #[must_use]
    pub fn nz(&self) -> usize {
        self.dz_cm.len()
    }

    /// Cumulative axial plane elevations `[cm]` starting at `0.0` (`len == nz + 1`).
    #[must_use]
    pub fn z_edges_cm(&self) -> Vec<f64> {
        let mut edges = Vec::with_capacity(self.dz_cm.len() + 1);
        let mut acc = 0.0_f64;
        edges.push(acc);
        for &dz in &self.dz_cm {
            acc += dz;
            edges.push(acc);
        }
        edges
    }

    /// Axial layer thicknesses converted to meters (`[m]`).
    #[must_use]
    pub fn dz_m(&self) -> Vec<f64> {
        self.dz_cm.iter().map(|&dz| dz * 1.0e-2).collect()
    }

    /// Returns the non-active region label assigned to axial layer `iz`.
    #[must_use]
    pub fn non_active_region_at(&self, iz: usize) -> &str {
        if let Some(ref overrides) = self.layer_regions
            && let Some(label) = overrides.get(iz)
        {
            return label.as_str();
        }
        if iz < self.active_range.0 {
            self.lower_region_id.as_str()
        } else {
            self.upper_region_id.as_str()
        }
    }
}

/// Control-bank insertion state and absorber/follower region identifiers.
#[derive(Clone, Debug, PartialEq)]
pub struct ControlBankSpec {
    /// Human-readable control bank name.
    pub name: String,
    /// Bank selector matching [`atome_data::AssemblyEntry::cr_bank`].
    pub bank: ControlRodBank,
    /// Fractional insertion from top of active zone downward (`0.0 = ARO`, `1.0 = ARI`).
    pub insertion_frac: f64,
    /// Bundle region ID used for inserted absorber axial layers.
    pub absorber_region_id: String,
    /// Bundle region ID used for withdrawn follower axial layers.
    pub follower_region_id: String,
}

impl ControlBankSpec {
    // constructors
    /// Constructs a validated control-bank specification.
    ///
    /// # Errors
    /// Returns [`SfrError::InvalidSpec`] if `insertion_frac` is outside `[0.0, 1.0]` or
    /// any identifier string is empty.
    pub fn try_new(
        name: impl Into<String>,
        bank: ControlRodBank,
        insertion_frac: f64,
        absorber_region_id: impl Into<String>,
        follower_region_id: impl Into<String>,
    ) -> Result<Self> {
        let name = name.into();
        let absorber_region_id = absorber_region_id.into();
        let follower_region_id = follower_region_id.into();
        if name.trim().is_empty()
            || absorber_region_id.trim().is_empty()
            || follower_region_id.trim().is_empty()
        {
            return Err(SfrError::InvalidSpec(
                "ControlBankSpec identifiers must be non-empty".to_string(),
            ));
        }
        validate_insertion_frac(insertion_frac)?;
        Ok(Self {
            name,
            bank,
            insertion_frac,
            absorber_region_id,
            follower_region_id,
        })
    }

    // functions
    /// Returns a copy of this bank with updated `insertion_frac` in `[0.0, 1.0]`.
    ///
    /// # Errors
    /// Returns [`SfrError::InvalidSpec`] if `insertion_frac` is outside `[0.0, 1.0]`.
    pub fn with_insertion_frac(&self, insertion_frac: f64) -> Result<Self> {
        validate_insertion_frac(insertion_frac)?;
        let mut updated = self.clone();
        updated.insertion_frac = insertion_frac;
        Ok(updated)
    }
}

/// Complete liquid-sodium thermal-hydraulics closure specification for an SFR core.
#[derive(Clone, Debug)]
pub struct SfrThClosureSpec {
    /// Inlet orifice pressure-loss coefficient schedule.
    pub orifice: OrificeSchedule,
    /// Per-zone hydraulic and radial-pin channel specifications.
    pub zones: CoreZoneChannelMap,
    /// Solver settings for `MultiChannelThModel`.
    pub model_cfg: ThModelConfig,
    /// Thermal-mechanical expansion feedback parameters.
    pub feedback: ThermalExpansionParams,
    /// Minimum required sodium boiling margin `[K]`.
    pub boiling_margin_k: f64,
}

/// Declarative SFR core specification consumable by [`crate::SfrPipeline`].
#[derive(Clone, Debug)]
pub struct SfrCoreSpec {
    /// Model name identifier.
    pub name: String,
    /// Validated hexagonal core map and assembly metadata.
    pub core_map: CoreMap,
    /// Axial layer stack and plenum/reflector region identifiers.
    pub axial: AxialStackSpec,
    /// Movable control-bank insertion states.
    pub control_banks: Vec<ControlBankSpec>,
    /// Liquid-sodium thermal-hydraulics closures and orifice schedule.
    pub th: SfrThClosureSpec,
    /// Planar hexagonal subdivision (`Hex1`, `Tri(k)`, etc.).
    pub subdivision: HexSubdivision,
    /// Assembly flat-to-flat pitch `[cm]`.
    pub pitch_cm: f64,
    /// Exterior radial boundary condition.
    pub radial_bc: BoundaryCond,
    /// Exterior top/bottom axial boundary condition.
    pub axial_bc: BoundaryCond,
}

impl SfrCoreSpec {
    // constructors
    /// Validates and constructs an [`SfrCoreSpec`].
    ///
    /// # Errors
    /// Returns [`SfrError`] if the core map fails validation, `name` is empty, or
    /// `pitch_cm` is non-finite / non-positive.
    #[allow(
        clippy::too_many_arguments,
        reason = "public declarative SFR builder capturing every orthogonal core model field"
    )]
    pub fn try_new(
        name: impl Into<String>,
        core_map: CoreMap,
        axial: AxialStackSpec,
        control_banks: Vec<ControlBankSpec>,
        th: SfrThClosureSpec,
        subdivision: HexSubdivision,
        pitch_cm: f64,
        radial_bc: BoundaryCond,
        axial_bc: BoundaryCond,
    ) -> Result<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(SfrError::InvalidSpec(
                "SfrCoreSpec name must be non-empty".to_string(),
            ));
        }
        core_map.validate()?;
        if !pitch_cm.is_finite() || pitch_cm <= 0.0 {
            return Err(SfrError::InvalidSpec(format!(
                "SfrCoreSpec pitch_cm must be finite and > 0 (got {pitch_cm})"
            )));
        }
        Ok(Self {
            name,
            core_map,
            axial,
            control_banks,
            th,
            subdivision,
            pitch_cm,
            radial_bc,
            axial_bc,
        })
    }

    // functions
    /// Clones this specification with control bank `bank_name` set to `insertion_frac`.
    ///
    /// # Errors
    /// Returns [`SfrError::InvalidSpec`] if `bank_name` is absent or `insertion_frac` is
    /// outside `[0.0, 1.0]`.
    pub fn with_bank_insertion(
        &self,
        bank_name: &str,
        insertion_frac: f64,
    ) -> Result<Self> {
        let mut updated = self.clone();
        let mut found = false;
        for cb in &mut updated.control_banks {
            if cb.name == bank_name {
                *cb = cb.with_insertion_frac(insertion_frac)?;
                found = true;
            }
        }
        if !found {
            return Err(SfrError::InvalidSpec(format!(
                "control bank '{bank_name}' not found in SfrCoreSpec '{}'",
                self.name
            )));
        }
        Ok(updated)
    }

    /// Builds a 3D [`HexZMesh`] together with the interned region-ID lookup table.
    ///
    /// Control-bank insertion is measured downward from the top of `axial.active_range`:
    /// active layer `iz` is assigned `absorber_region_id` whenever its center sits inside the
    /// inserted depth `insertion_frac * active_height`, and `follower_region_id` otherwise.
    ///
    /// # Errors
    /// Returns [`SfrError`] if mesh construction or symmetry boundary setup fails.
    pub fn build_mesh_with_region_table(
        &self,
        num_groups_for_symmetry: usize,
    ) -> Result<(HexZMesh, Vec<String>)> {
        let coords: Vec<AxialCoord> = self
            .core_map
            .assemblies
            .iter()
            .map(|sa| AxialCoord { q: sa.q, r: sa.r })
            .collect();
        let hex_regions = vec![0_usize; coords.len()];
        let mut base_2d = Hex2dMesh::new(
            &coords,
            &hex_regions,
            self.pitch_cm,
            self.subdivision,
            None,
            self.radial_bc.clone(),
        )?;
        if self.core_map.sector_120 {
            base_2d.apply_sector120_symmetry_bcs(
                self.core_map.outer_ring,
                num_groups_for_symmetry.max(1),
            )?;
        }

        let n_hex = coords.len();
        let cells_per_hex = base_2d.cells_per_hex();
        let n_cells_2d = n_hex * cells_per_hex;
        let nz = self.axial.nz();
        let (act_lo, act_hi) = self.axial.active_range;
        let active_dz_total: f64 = self.axial.dz_cm[act_lo..act_hi].iter().sum();

        let mut region_index: BTreeMap<&str, usize> = BTreeMap::new();
        let mut region_table: Vec<String> = Vec::new();

        let mut bank_by_type: BTreeMap<&str, &ControlBankSpec> = BTreeMap::new();
        for cb in &self.control_banks {
            bank_by_type.insert(cb.bank.as_str(), cb);
        }

        let mut cell_regions_3d = vec![0_usize; nz * n_cells_2d];
        let mut depth_from_top_cm = 0.0_f64;
        let mut layer_depth_center = vec![0.0_f64; nz];
        for iz in (act_lo..act_hi).rev() {
            let dz = self.axial.dz_cm[iz];
            layer_depth_center[iz] = depth_from_top_cm + 0.5 * dz;
            depth_from_top_cm += dz;
        }

        for (iz, &depth_center) in layer_depth_center.iter().enumerate() {
            let layer_off = iz * n_cells_2d;
            for (sa_idx, sa) in self.core_map.assemblies.iter().enumerate() {
                let reg_label = if iz < act_lo || iz >= act_hi {
                    self.axial.non_active_region_at(iz)
                } else if let Some(cb) = bank_by_type.get(sa.cr_bank.as_str()) {
                    if cb.insertion_frac * active_dz_total >= depth_center
                        && cb.insertion_frac > 0.0
                    {
                        cb.absorber_region_id.as_str()
                    } else {
                        cb.follower_region_id.as_str()
                    }
                } else {
                    sa.region_id.as_str()
                };
                let rid = if let Some(&idx) = region_index.get(reg_label) {
                    idx
                } else {
                    let idx = region_table.len();
                    region_index.insert(reg_label, idx);
                    region_table.push(reg_label.to_string());
                    idx
                };
                let base_cell = layer_off + sa_idx * cells_per_hex;
                for slot in &mut cell_regions_3d[base_cell..base_cell + cells_per_hex] {
                    *slot = rid;
                }
            }
        }

        let mesh = HexZMesh::new(
            base_2d,
            self.axial.z_edges_cm(),
            Some(cell_regions_3d),
            self.axial_bc.clone(),
        )?;
        Ok((mesh, region_table))
    }

    /// Builds the multi-channel liquid-sodium thermal-hydraulics model for this SFR core.
    ///
    /// # Errors
    /// Returns [`SfrError::Th`] if any channel or pin-mesh parameter fails validation.
    pub fn build_th_channels(&self) -> Result<MultiChannelThModel> {
        let dz_m = self.axial.dz_m();
        let model = build_core_channels(
            &self.core_map,
            &dz_m,
            &self.th.orifice,
            &self.th.zones,
            self.th.boiling_margin_k,
            self.th.model_cfg.clone(),
        )?;
        Ok(model)
    }
}

// - functions section                                                                - //

/// Loads and validates a serialized hexagonal SFR core map JSON file.
///
/// # Errors
/// Returns [`SfrError::Io`] or [`SfrError::Data`] if reading or validation fails.
pub fn load_sfr_core_map(path: &Path) -> Result<CoreMap> {
    let map = load_core_map(path)?;
    Ok(map)
}

fn validate_insertion_frac(insertion_frac: f64) -> Result<()> {
    if !insertion_frac.is_finite() || !(0.0..=1.0).contains(&insertion_frac) {
        return Err(SfrError::InvalidSpec(format!(
            "ControlBankSpec insertion_frac must be in [0, 1] (got {insertion_frac})"
        )));
    }
    Ok(())
}
