// SPDX-License-Identifier: MIT

//! Declarative `Xyz3dMesh` / `RzMesh` MSR core specifications and circulating-fuel
//! delayed-neutron precursor drift parameters.

use atome_mesh::{BoundaryCond, GeometryEngine, RzMesh, Xyz3dMesh, XyzBoundaryConds};
use atome_th::SaltComposition;

use crate::error::{MsrError, Result};

// - constants section                                                                - //

/// Nominal atmospheric MSR primary-loop pressure `[Pa]` (`0.1 MPa`).
pub const MSR_NOMINAL_PRESSURE_PA: f64 = 1.0e5;

// - enumerations section                                                             - //

/// Spatial mesh geometry backing an [`MsrCoreSpec`].
#[derive(Clone, Debug)]
pub enum MsrGeometryKind {
    /// Cartesian 3D MSR geometry discretized as [`Xyz3dMesh`].
    CartesianXyz {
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
    /// Axisymmetric cylindrical `(R, Z)` MSR geometry discretized as [`RzMesh`].
    CylindricalRz {
        /// Radial bin edges `[cm]` (`len == nr + 1`).
        r_edges_cm: Vec<f64>,
        /// Axial bin edges `[cm]` (`len == nz + 1`).
        z_edges_cm: Vec<f64>,
        /// Per-cell region ID (`len == nr * nz`).
        cell_regions: Vec<usize>,
        /// Default exterior boundary condition.
        default_bc: BoundaryCond,
    },
}

// - structures section                                                               - //

/// Parameters for the circulating-fuel delayed-neutron precursor drift model.
#[derive(Clone, Debug, PartialEq)]
pub struct PrecursorDriftParams {
    /// Mean core residence time `tau_c` `[s]` (`> 0`).
    pub core_residence_time_s: f64,
    /// External primary-loop transit time `tau_l` `[s]` (`>= 0`).
    pub loop_transit_time_s: f64,
    /// Static delayed-neutron group fractions `beta_i` (dimensionless, `>= 0`).
    pub beta_i: Vec<f64>,
    /// Delayed-neutron precursor decay constants `lambda_i` `[s^-1]` (`> 0`).
    pub lambda_i_s_inv: Vec<f64>,
}

impl PrecursorDriftParams {
    // constructors
    /// Representative 6-group `U-235` delayed-neutron precursor set with given loop times.
    ///
    /// # Errors
    /// Returns [`MsrError::InvalidSpec`] if `core_residence_time_s <= 0` or
    /// `loop_transit_time_s < 0`.
    pub fn u235_six_group(
        core_residence_time_s: f64,
        loop_transit_time_s: f64,
    ) -> Result<Self> {
        let params = Self {
            core_residence_time_s,
            loop_transit_time_s,
            beta_i: vec![
                0.000_215, 0.001_424, 0.001_274, 0.002_568, 0.000_748, 0.000_273,
            ],
            lambda_i_s_inv: vec![0.0124, 0.0305, 0.111, 0.301, 1.14, 3.01],
        };
        params.validate()?;
        Ok(params)
    }

    // functions
    /// Validates circulation times and precursor group vectors.
    ///
    /// # Errors
    /// Returns [`MsrError::InvalidSpec`] on invalid, empty, mismatched, or non-finite input.
    pub fn validate(&self) -> Result<()> {
        if !self.core_residence_time_s.is_finite() || self.core_residence_time_s <= 0.0 {
            return Err(MsrError::InvalidSpec(format!(
                "core_residence_time_s must be finite and > 0 (got {})",
                self.core_residence_time_s
            )));
        }
        if !self.loop_transit_time_s.is_finite() || self.loop_transit_time_s < 0.0 {
            return Err(MsrError::InvalidSpec(format!(
                "loop_transit_time_s must be finite and >= 0 (got {})",
                self.loop_transit_time_s
            )));
        }
        if self.beta_i.is_empty() || self.beta_i.len() != self.lambda_i_s_inv.len() {
            return Err(MsrError::InvalidSpec(
                "beta_i and lambda_i_s_inv must be non-empty and have identical lengths"
                    .to_string(),
            ));
        }
        if self.beta_i.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err(MsrError::InvalidSpec(
                "beta_i entries must be finite and >= 0".to_string(),
            ));
        }
        if self
            .lambda_i_s_inv
            .iter()
            .any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err(MsrError::InvalidSpec(
                "lambda_i_s_inv entries must be finite and > 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// Declarative Molten Salt Reactor core specification supporting [`Xyz3dMesh`] and
/// [`RzMesh`] geometries.
#[derive(Clone, Debug)]
pub struct MsrCoreSpec {
    /// Model name identifier.
    pub name: String,
    /// Core mesh geometry variant.
    pub geometry: MsrGeometryKind,
    /// Carrier molten fluoride salt composition (`Flibe` or `NafZrf4`).
    pub salt_composition: SaltComposition,
    /// Primary-loop operating pressure `[Pa]`.
    pub system_pressure_pa: f64,
    /// Circulating-fuel delayed-neutron precursor drift parameters.
    pub precursor_drift: PrecursorDriftParams,
}

impl MsrCoreSpec {
    // constructors
    /// Validates and constructs an [`MsrCoreSpec`].
    ///
    /// # Errors
    /// Returns [`MsrError::InvalidSpec`] if `name`, pressure, or precursor drift fields fail
    /// validation.
    pub fn try_new(
        name: impl Into<String>,
        geometry: MsrGeometryKind,
        salt_composition: SaltComposition,
        system_pressure_pa: f64,
        precursor_drift: PrecursorDriftParams,
    ) -> Result<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(MsrError::InvalidSpec(
                "MsrCoreSpec name must be non-empty".to_string(),
            ));
        }
        if !system_pressure_pa.is_finite() || system_pressure_pa <= 0.0 {
            return Err(MsrError::InvalidSpec(format!(
                "MsrCoreSpec system_pressure_pa must be finite and > 0 (got {system_pressure_pa})"
            )));
        }
        precursor_drift.validate()?;
        Ok(Self {
            name,
            geometry,
            salt_composition,
            system_pressure_pa,
            precursor_drift,
        })
    }

    // functions
    /// Builds the concrete [`GeometryEngine`] mesh (`Xyz3dMesh` or `RzMesh`).
    ///
    /// # Errors
    /// Returns [`MsrError::Mesh`] if mesh validation fails.
    pub fn build_mesh(&self) -> Result<Box<dyn GeometryEngine>> {
        match &self.geometry {
            MsrGeometryKind::CartesianXyz {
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
            MsrGeometryKind::CylindricalRz {
                r_edges_cm,
                z_edges_cm,
                cell_regions,
                default_bc,
            } => {
                let mesh = RzMesh::new(
                    r_edges_cm.clone(),
                    z_edges_cm.clone(),
                    cell_regions.clone(),
                    default_bc.clone(),
                )?;
                Ok(Box::new(mesh))
            }
        }
    }
}
