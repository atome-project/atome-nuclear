// SPDX-License-Identifier: MIT

//! Declarative Cartesian `XYZ` PWR core specification builders.

use atome_mesh::{BoundaryCond, GeometryEngine, Xyz3dMesh, XyzBoundaryConds};
use atome_neutronics::FaceAdfTable;

use crate::error::{PwrError, Result};

// - constants section                                                                - //

/// Nominal PWR primary-loop pressure `[Pa]` (`15.5 MPa`).
pub const PWR_NOMINAL_PRESSURE_PA: f64 = 15.5e6;

// - structures section                                                               - //

/// Declarative Cartesian 3D PWR core specification consumable by [`crate::PwrPipeline`].
///
/// Builds an [`Xyz3dMesh`] with optional Generalized Equivalence Theory assembly
/// discontinuity factors ([`FaceAdfTable`]), thermal upscatter control, and soluble-boron
/// moderator cell masks.
///
/// # Examples
///
/// ```
/// use atome_mesh::BoundaryCond;
/// use atome_pwr::PwrCoreSpec;
///
/// let spec = PwrCoreSpec::uniform_lattice(
///     "pwr-2x2x2",
///     [2, 2, 2],
///     [43.0, 43.0, 40.0],
///     &BoundaryCond::Vacuum,
///     vec![0.0, 1.0e-5],
/// )?;
/// let mesh = spec.build_mesh()?;
/// assert_eq!(mesh.nx(), 2);
/// assert_eq!(mesh.ny(), 2);
/// assert_eq!(mesh.nz(), 2);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct PwrCoreSpec {
    /// Model name identifier.
    pub name: String,
    /// Cell widths along `x` `[cm]`.
    pub dx_cm: Vec<f64>,
    /// Cell widths along `y` `[cm]`.
    pub dy_cm: Vec<f64>,
    /// Cell heights along `z` `[cm]`.
    pub dz_cm: Vec<f64>,
    /// Corner origin `(x0, y0, z0)` `[cm]`.
    pub origin_cm: [f64; 3],
    /// Per-cell region index in `i + nx * (j + ny * k)` order.
    pub cell_regions: Vec<usize>,
    /// Six exterior plane boundary conditions.
    pub boundaries: XyzBoundaryConds,
    /// Optional per-face, per-group discontinuity factor table (`GET`).
    pub adf_table: Option<FaceAdfTable>,
    /// Enables thermal upscatter Gauss-Seidel sweeps inside eigenvalue solves.
    pub allow_upscatter: bool,
    /// Marks cells containing soluble boron (`B-10`) in the water moderator.
    pub boron_cells: Vec<bool>,
    /// Macroscopic absorption cross-section sensitivity `dSigma_a / d(ppm)` `[cm^-1/ppm]`
    /// per energy group.
    pub sig_a_per_ppm: Vec<f64>,
    /// Primary-coolant operating pressure `[Pa]`.
    pub system_pressure_pa: f64,
}

impl PwrCoreSpec {
    // constructors
    /// Validates and constructs a [`PwrCoreSpec`] from explicit Cartesian spacings.
    ///
    /// # Errors
    /// Returns [`PwrError::InvalidSpec`] if any dimension, region array, boron mask, or
    /// operating pressure fails validation.
    #[allow(
        clippy::too_many_arguments,
        reason = "public declarative PWR builder capturing orthogonal core model fields"
    )]
    pub fn try_new(
        name: impl Into<String>,
        dx_cm: Vec<f64>,
        dy_cm: Vec<f64>,
        dz_cm: Vec<f64>,
        origin_cm: [f64; 3],
        cell_regions: Vec<usize>,
        boundaries: XyzBoundaryConds,
        sig_a_per_ppm: Vec<f64>,
        system_pressure_pa: f64,
    ) -> Result<Self> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(PwrError::InvalidSpec(
                "PwrCoreSpec name must be non-empty".to_string(),
            ));
        }
        validate_positive_vec("dx_cm", &dx_cm)?;
        validate_positive_vec("dy_cm", &dy_cm)?;
        validate_positive_vec("dz_cm", &dz_cm)?;
        if origin_cm.iter().any(|v| !v.is_finite()) {
            return Err(PwrError::InvalidSpec(
                "PwrCoreSpec origin_cm must contain finite values".to_string(),
            ));
        }
        let n_cells = dx_cm
            .len()
            .checked_mul(dy_cm.len())
            .and_then(|v| v.checked_mul(dz_cm.len()))
            .ok_or_else(|| {
                PwrError::InvalidSpec("PwrCoreSpec cell count overflow".to_string())
            })?;
        if cell_regions.len() != n_cells {
            return Err(PwrError::InvalidSpec(format!(
                "PwrCoreSpec cell_regions length {} != expected n_cells {n_cells}",
                cell_regions.len()
            )));
        }
        if sig_a_per_ppm.is_empty()
            || sig_a_per_ppm.iter().any(|&v| !v.is_finite() || v < 0.0)
        {
            return Err(PwrError::InvalidSpec(
                "PwrCoreSpec sig_a_per_ppm must be non-empty with finite values >= 0"
                    .to_string(),
            ));
        }
        if !system_pressure_pa.is_finite() || system_pressure_pa <= 0.0 {
            return Err(PwrError::InvalidSpec(format!(
                "PwrCoreSpec system_pressure_pa must be finite and > 0 (got {system_pressure_pa})"
            )));
        }
        Ok(Self {
            name,
            dx_cm,
            dy_cm,
            dz_cm,
            origin_cm,
            cell_regions,
            boundaries,
            adf_table: None,
            allow_upscatter: true,
            boron_cells: vec![true; n_cells],
            sig_a_per_ppm,
            system_pressure_pa,
        })
    }

    /// Builds a uniform Cartesian PWR specification with all cells assigned to region `0`.
    ///
    /// # Errors
    /// Returns [`PwrError::InvalidSpec`] if counts/lengths/boron parameters are invalid.
    pub fn uniform_lattice(
        name: impl Into<String>,
        counts: [usize; 3],
        lengths_cm: [f64; 3],
        default_bc: &BoundaryCond,
        sig_a_per_ppm: Vec<f64>,
    ) -> Result<Self> {
        let [nx, ny, nz] = counts;
        let [lx, ly, lz] = lengths_cm;
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(PwrError::InvalidSpec(
                "PwrCoreSpec uniform counts must all be >= 1".to_string(),
            ));
        }
        let dx_cm = vec![lx / usize_to_f64(nx); nx];
        let dy_cm = vec![ly / usize_to_f64(ny); ny];
        let dz_cm = vec![lz / usize_to_f64(nz); nz];
        let n_cells = nx
            .checked_mul(ny)
            .and_then(|v| v.checked_mul(nz))
            .ok_or_else(|| {
                PwrError::InvalidSpec("PwrCoreSpec cell count overflow".to_string())
            })?;
        Self::try_new(
            name,
            dx_cm,
            dy_cm,
            dz_cm,
            [0.0, 0.0, 0.0],
            vec![0_usize; n_cells],
            XyzBoundaryConds::uniform(default_bc),
            sig_a_per_ppm,
            PWR_NOMINAL_PRESSURE_PA,
        )
    }

    // functions
    /// Attaches a Generalized Equivalence Theory [`FaceAdfTable`] and validates its group
    /// count against `sig_a_per_ppm`.
    ///
    /// # Errors
    /// Returns [`PwrError`] if mesh construction fails or `adf_table` dimensions mismatch.
    pub fn with_adf(mut self, adf_table: FaceAdfTable) -> Result<Self> {
        let mesh = self.build_mesh()?;
        adf_table.validate_for(mesh.faces().len(), self.sig_a_per_ppm.len())?;
        self.adf_table = Some(adf_table);
        Ok(self)
    }

    /// Sets whether thermal upscatter sweeps are enabled for this PWR model.
    #[must_use]
    pub const fn with_upscatter(mut self, allow_upscatter: bool) -> Self {
        self.allow_upscatter = allow_upscatter;
        self
    }

    /// Replaces the soluble-boron cell mask (`len == n_cells`).
    ///
    /// # Errors
    /// Returns [`PwrError::InvalidSpec`] if `boron_cells.len() != self.cell_regions.len()`.
    pub fn with_boron_cells(mut self, boron_cells: Vec<bool>) -> Result<Self> {
        if boron_cells.len() != self.cell_regions.len() {
            return Err(PwrError::InvalidSpec(format!(
                "boron_cells length {} != expected n_cells {}",
                boron_cells.len(),
                self.cell_regions.len()
            )));
        }
        self.boron_cells = boron_cells;
        Ok(self)
    }

    /// Total number of 3D Cartesian finite-volume cells.
    #[inline]
    #[must_use]
    pub fn n_cells(&self) -> usize {
        self.cell_regions.len()
    }

    /// Constructs the 3D [`Xyz3dMesh`] corresponding to this specification.
    ///
    /// # Errors
    /// Returns [`PwrError::Mesh`] if topology or boundary validation fails.
    pub fn build_mesh(&self) -> Result<Xyz3dMesh> {
        let mesh = Xyz3dMesh::with_boundaries(
            self.dx_cm.clone(),
            self.dy_cm.clone(),
            self.dz_cm.clone(),
            self.origin_cm,
            self.cell_regions.clone(),
            self.boundaries.clone(),
        )?;
        Ok(mesh)
    }

    /// Validates any attached [`FaceAdfTable`] against `mesh` and `n_groups`.
    ///
    /// # Errors
    /// Returns [`PwrError::Neutronics`] if the ADF shape or factor values are invalid.
    pub fn validate_adf_for_mesh(&self, mesh: &Xyz3dMesh, n_groups: usize) -> Result<()> {
        if let Some(ref adf) = self.adf_table {
            adf.validate_for(mesh.faces().len(), n_groups)?;
        }
        Ok(())
    }
}

// - functions section                                                                - //

fn validate_positive_vec(label: &str, vals: &[f64]) -> Result<()> {
    if vals.is_empty() {
        return Err(PwrError::InvalidSpec(format!(
            "PwrCoreSpec {label} must be non-empty"
        )));
    }
    for (idx, &v) in vals.iter().enumerate() {
        if !v.is_finite() || v <= 0.0 {
            return Err(PwrError::InvalidSpec(format!(
                "PwrCoreSpec {label}[{idx}] must be finite and > 0 (got {v})"
            )));
        }
    }
    Ok(())
}

#[inline]
fn usize_to_f64(n: usize) -> f64 {
    let hi = u32::try_from(n >> 32).unwrap_or(0);
    let lo = u32::try_from(n & 0xFFFF_FFFF).unwrap_or(0);
    f64::from(hi) * 4_294_967_296.0 + f64::from(lo)
}
