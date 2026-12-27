// SPDX-License-Identifier: MIT

//! Lattice depletion driver and parameterized branch-table generator producing
//! homogenized `MacroXsState` + 4-side Assembly Discontinuity Factors (`BranchTable`).

use atome_data::{BranchInterpMode, BranchPoint, BranchState, BranchTable, MacroXsState};

use crate::error::NeutronicsError;

// - structures section                                                               - //

/// Drives single-assembly depletion trajectories across exposure steps and records
/// homogenized cross sections plus 4-side ADFs.
#[derive(Clone, Debug)]
pub struct AssemblyDepletionDriver {
    /// Assembly / fuel-type identifier.
    pub label: String,
    /// Energy group count of the homogenized library.
    pub n_groups: usize,
    /// Exposure points `[GWd/tHM]` accumulated along the base depletion curve.
    pub burnup_steps_gwd_per_thm: Vec<f64>,
}

impl AssemblyDepletionDriver {
    // constructors
    /// Creates a new [`AssemblyDepletionDriver`] with strictly ascending burnup steps.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `n_groups == 0` or burnup steps are empty
    /// or non-ascending.
    pub fn try_new(
        label: String,
        n_groups: usize,
        burnup_steps_gwd_per_thm: Vec<f64>,
    ) -> Result<Self, NeutronicsError> {
        if n_groups == 0 || burnup_steps_gwd_per_thm.is_empty() {
            return Err(NeutronicsError::InvalidInput(
                "AssemblyDepletionDriver requires n_groups > 0 and non-empty burnup steps"
                    .to_owned(),
            ));
        }
        for w in burnup_steps_gwd_per_thm.windows(2) {
            if !w[0].is_finite() || !w[1].is_finite() || w[1] <= w[0] {
                return Err(NeutronicsError::InvalidInput(
                    "burnup steps must be finite and strictly ascending".to_owned(),
                ));
            }
        }
        Ok(Self {
            label,
            n_groups,
            burnup_steps_gwd_per_thm,
        })
    }
}

/// Generates a validated [`BranchTable`] by evaluating a lattice homogenization closure
/// over a nominal burnup curve plus perturbed thermal/boron/control-rod branch states.
#[derive(Clone, Debug)]
pub struct BranchTableGenerator {
    /// Interpolation mode written into the generated [`BranchTable`].
    pub interp_mode: BranchInterpMode,
}

impl Default for BranchTableGenerator {
    fn default() -> Self {
        Self {
            interp_mode: BranchInterpMode::PchipBurnup,
        }
    }
}

impl BranchTableGenerator {
    // functions
    /// Runs `homogenize` over every state in `states` and assembles a validated
    /// [`BranchTable`].
    ///
    /// # Errors
    /// Propagates errors from `homogenize` or [`BranchTable::try_new`].
    pub fn generate<F>(
        &self,
        label: String,
        n_groups: usize,
        states: &[BranchState],
        mut homogenize: F,
    ) -> Result<BranchTable, NeutronicsError>
    where
        F: FnMut(&BranchState) -> Result<(MacroXsState, Vec<[f64; 4]>), NeutronicsError>,
    {
        let mut points = Vec::with_capacity(states.len());
        for state in states {
            let (homog_xs, adf_sides) = homogenize(state)?;
            points.push(BranchPoint {
                state: *state,
                homog_xs,
                adf_sides,
            });
        }
        BranchTable::try_new(label, n_groups, self.interp_mode, points)
            .map_err(|e| NeutronicsError::InvalidInput(e.to_string()))
    }
}
