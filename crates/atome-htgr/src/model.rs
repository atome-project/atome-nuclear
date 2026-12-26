// SPDX-License-Identifier: MIT

//! Declarative prismatic (`HexZMesh`) and block (`Xyz3dMesh`) HTGR core specifications
//! and TRISO coated-particle fuel descriptors.

use atome_mesh::{
    AxialCoord, BoundaryCond, GeometryEngine, Hex2dMesh, HexSubdivision, HexZMesh,
    Xyz3dMesh, XyzBoundaryConds,
};

use crate::error::{HtgrError, Result};

// - constants section                                                                - //

/// Nominal HTGR helium primary-loop pressure `[Pa]` (`7.0 MPa`).
pub const HTGR_NOMINAL_PRESSURE_PA: f64 = 7.0e6;
/// Standard TRISO `SiC` fission-product retention ceiling `[K]` (`1600 °C`).
pub const TRISO_MAX_TEMP_K: f64 = 1_873.15;

// - enumerations section                                                             - //

/// Spatial mesh geometry backing an [`HtgrCoreSpec`].
#[derive(Clone, Debug)]
pub enum HtgrGeometryKind {
    /// Prismatic hexagonal block core discretized as [`HexZMesh`].
    PrismaticHexZ {
        /// Axial `(q, r)` column coordinates.
        coords: Vec<AxialCoord>,
        /// Region ID per hexagonal column (`len == coords.len()`).
        hex_regions: Vec<usize>,
        /// Flat-to-flat hexagonal block pitch `[cm]`.
        pitch_cm: f64,
        /// Planar hexagonal subdivision scheme.
        subdivision: HexSubdivision,
        /// Cumulative axial plane elevations `[cm]` (`len == nz + 1`).
        z_edges_cm: Vec<f64>,
        /// Optional per-3D-cell region overrides.
        cell_regions_3d: Option<Vec<usize>>,
        /// Exterior radial boundary condition.
        radial_bc: BoundaryCond,
        /// Exterior top/bottom axial boundary condition.
        axial_bc: BoundaryCond,
    },
    /// Cartesian graphite-block HTGR core discretized as [`Xyz3dMesh`].
    BlockXyz {
        /// Cell widths along `x` `[cm]`.
        dx_cm: Vec<f64>,
        /// Cell widths along `y` `[cm]`.
        dy_cm: Vec<f64>,
        /// Cell heights along `z` `[cm]`.
        dz_cm: Vec<f64>,
        /// Corner origin `(x0, y0, z0)` `[cm]`.
        origin_cm: [f64; 3],
        /// Per-cell region ID in `i + nx * (j + ny * k)` order.
        cell_regions: Vec<usize>,
        /// Exterior six-face boundary conditions.
        boundaries: XyzBoundaryConds,
    },
}

// - structures section                                                               - //

/// TRISO coated-particle fuel geometry and temperature limit specification.
///
/// Layer thicknesses are given in micrometers (`[um]`) outward from the fissile kernel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrisoFuelSpec {
    /// Fuel kernel radius `[um]` (e.g. `212.5` or `250.0`).
    pub kernel_radius_um: f64,
    /// Porous carbon buffer layer thickness `[um]`.
    pub buffer_thickness_um: f64,
    /// Inner pyrolytic carbon (`IPyC`) thickness `[um]`.
    pub ipyc_thickness_um: f64,
    /// Silicon carbide (`SiC`) pressure-vessel layer thickness `[um]`.
    pub sic_thickness_um: f64,
    /// Outer pyrolytic carbon (`OPyC`) thickness `[um]`.
    pub opyc_thickness_um: f64,
    /// Particle packing fraction inside fuel compact (`0 < pf <= 0.5`).
    pub packing_fraction: f64,
    /// Maximum allowable TRISO fuel temperature `[K]` (default `1873.15 K` / `1600 °C`).
    pub max_fuel_temp_k: f64,
}

impl TrisoFuelSpec {
    // constructors
    /// Representative `UCO` TRISO particle geometry (`425 um` kernel diameter, `1600 °C`
    /// retention ceiling).
    #[must_use]
    pub const fn default_uco_triso() -> Self {
        Self {
            kernel_radius_um: 212.5,
            buffer_thickness_um: 100.0,
            ipyc_thickness_um: 40.0,
            sic_thickness_um: 35.0,
            opyc_thickness_um: 40.0,
            packing_fraction: 0.35,
            max_fuel_temp_k: TRISO_MAX_TEMP_K,
        }
    }

    // functions
    /// Total outer particle radius `[um]` across kernel and all four coating layers.
    #[inline]
    #[must_use]
    pub fn outer_radius_um(&self) -> f64 {
        self.kernel_radius_um
            + self.buffer_thickness_um
            + self.ipyc_thickness_um
            + self.sic_thickness_um
            + self.opyc_thickness_um
    }

    /// Validates that all TRISO dimensions, packing fraction, and limit are physical.
    ///
    /// # Errors
    /// Returns [`HtgrError::InvalidSpec`] on non-finite or out-of-range fields.
    pub fn validate(&self) -> Result<()> {
        let dims = [
            self.kernel_radius_um,
            self.buffer_thickness_um,
            self.ipyc_thickness_um,
            self.sic_thickness_um,
            self.opyc_thickness_um,
        ];
        if dims.iter().any(|&v| !v.is_finite() || v <= 0.0) {
            return Err(HtgrError::InvalidSpec(
                "TrisoFuelSpec layer dimensions must be finite and > 0".to_string(),
            ));
        }
        if !self.packing_fraction.is_finite()
            || self.packing_fraction <= 0.0
            || self.packing_fraction > 0.5
        {
            return Err(HtgrError::InvalidSpec(format!(
                "TrisoFuelSpec packing_fraction must be in (0, 0.5] (got {})",
                self.packing_fraction
            )));
        }
        if !self.max_fuel_temp_k.is_finite() || self.max_fuel_temp_k <= 300.0 {
            return Err(HtgrError::InvalidSpec(format!(
                "TrisoFuelSpec max_fuel_temp_k must be finite and > 300 K (got {})",
                self.max_fuel_temp_k
            )));
        }
        Ok(())
    }
}

impl Default for TrisoFuelSpec {
    // required functions
    fn default() -> Self {
        Self::default_uco_triso()
    }
}

/// Declarative HTGR core specification supporting prismatic [`HexZMesh`] and Cartesian
/// block [`Xyz3dMesh`] geometries.
#[derive(Clone, Debug)]
pub struct HtgrCoreSpec {
    /// Model name identifier.
    pub name: String,
    /// Core mesh geometry variant.
    pub geometry: HtgrGeometryKind,
    /// TRISO coated-particle fuel specification.
    pub triso: TrisoFuelSpec,
    /// Primary helium coolant operating pressure `[Pa]`.
    pub system_pressure_pa: f64,
    /// Nominal core-inlet helium temperature `[K]`.
    pub inlet_temp_k: f64,
    /// Nominal core-outlet helium temperature `[K]`.
    pub outlet_temp_k: f64,
}

impl HtgrCoreSpec {
    // constructors
    /// Validates and constructs an [`HtgrCoreSpec`].
    ///
    /// # Errors
    /// Returns [`HtgrError::InvalidSpec`] if `name`, TRISO parameters, pressure, or
    /// inlet/outlet temperatures are invalid.
    pub fn try_new(
        name: impl Into<String>,
        geometry: HtgrGeometryKind,
        triso: TrisoFuelSpec,
        system_pressure_pa: f64,
        inlet_temp_k: f64,
        outlet_temp_k: f64,
    ) -> Result<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(HtgrError::InvalidSpec(
                "HtgrCoreSpec name must be non-empty".to_string(),
            ));
        }
        triso.validate()?;
        if !system_pressure_pa.is_finite() || system_pressure_pa <= 0.0 {
            return Err(HtgrError::InvalidSpec(format!(
                "HtgrCoreSpec system_pressure_pa must be finite and > 0 (got {system_pressure_pa})"
            )));
        }
        if !inlet_temp_k.is_finite()
            || !outlet_temp_k.is_finite()
            || outlet_temp_k <= inlet_temp_k
        {
            return Err(HtgrError::InvalidSpec(
                "HtgrCoreSpec requires finite outlet_temp_k > inlet_temp_k".to_string(),
            ));
        }
        Ok(Self {
            name,
            geometry,
            triso,
            system_pressure_pa,
            inlet_temp_k,
            outlet_temp_k,
        })
    }

    // functions
    /// Builds the concrete [`GeometryEngine`] mesh (`HexZMesh` or `Xyz3dMesh`).
    ///
    /// # Errors
    /// Returns [`HtgrError::Mesh`] if mesh validation fails.
    pub fn build_mesh(&self) -> Result<Box<dyn GeometryEngine>> {
        match &self.geometry {
            HtgrGeometryKind::PrismaticHexZ {
                coords,
                hex_regions,
                pitch_cm,
                subdivision,
                z_edges_cm,
                cell_regions_3d,
                radial_bc,
                axial_bc,
            } => {
                let base_2d = Hex2dMesh::new(
                    coords,
                    hex_regions,
                    *pitch_cm,
                    *subdivision,
                    None,
                    radial_bc.clone(),
                )?;
                let mesh = HexZMesh::new(
                    base_2d,
                    z_edges_cm.clone(),
                    cell_regions_3d.clone(),
                    axial_bc.clone(),
                )?;
                Ok(Box::new(mesh))
            }
            HtgrGeometryKind::BlockXyz {
                dx_cm,
                dy_cm,
                dz_cm,
                origin_cm,
                cell_regions,
                boundaries,
            } => {
                let mesh = Xyz3dMesh::with_boundaries(
                    dx_cm.clone(),
                    dy_cm.clone(),
                    dz_cm.clone(),
                    *origin_cm,
                    cell_regions.clone(),
                    boundaries.clone(),
                )?;
                Ok(Box::new(mesh))
            }
        }
    }
}
