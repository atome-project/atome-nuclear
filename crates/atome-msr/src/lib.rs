// SPDX-License-Identifier: MIT

//! Molten Salt Reactor (`MSR`) family crate for the Atome solver stack.
//!
//! Houses Cartesian (`Xyz3dMesh`) and cylindrical (`RzMesh`) MSR core specifications,
//! molten fluoride salt (`FLiBe`, `NaF-ZrF4`) `SaltEos` freezing / boiling / vessel safety
//! margins, circulating-fuel delayed-neutron precursor drift (`effective_beta_eff`), and
//! steady-state eigenvalue pipelines.
//!
//! # Examples
//!
//! ```
//! let limits = atome_msr::MsrSafetyLimits::default();
//! assert!(limits.min_freeze_margin_k > 0.0);
//! ```

#[cfg(feature = "cuda")]
pub use atome_cuda;
pub use atome_data;
pub use atome_mesh;
pub use atome_neutronics;
pub use atome_th;

pub mod error;
pub mod model;
pub mod pipeline;
pub mod th;

pub use error::{MsrError, Result};
pub use model::{
    MSR_NOMINAL_PRESSURE_PA, MsrCoreSpec, MsrGeometryKind, PrecursorDriftParams,
};
pub use pipeline::{MsrEigenConfig, MsrEigenOutput, MsrPipeline};
pub use th::{
    EffectiveBetaResult, MsrSafetyLimits, MsrSafetyMargins, SaltComposition,
    effective_beta_eff, evaluate_msr_safety_margins,
};

/// Convenience prelude re-exporting MSR family models, closures, and pipeline types.
pub mod prelude {
    pub use crate::atome_mesh::{BoundaryCond, RzMesh, Xyz3dMesh, XyzBoundaryConds};
    pub use crate::atome_neutronics::TransportMode;
    pub use crate::error::{MsrError, Result};
    pub use crate::model::{
        MSR_NOMINAL_PRESSURE_PA, MsrCoreSpec, MsrGeometryKind, PrecursorDriftParams,
    };
    pub use crate::pipeline::{MsrEigenConfig, MsrEigenOutput, MsrPipeline};
    pub use crate::th::{
        CoolantEos, EffectiveBetaResult, FLIBE_T_MAX_K, FLIBE_T_MIN_K, MsrSafetyLimits,
        MsrSafetyMargins, NAFZRF4_T_MAX_K, NAFZRF4_T_MIN_K, SaltComposition, SaltEos,
        effective_beta_eff, evaluate_msr_safety_margins,
    };
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use atome_data::{CsrMatrixF64, MacroXsField, MacroXsState};
    use atome_mesh::{BoundaryCond, XyzBoundaryConds};
    use atome_neutronics::TransportMode;

    use super::*;

    fn two_group_msr_xs(n_cells: usize) -> Result<MacroXsField> {
        let mut st = MacroXsState::zeros(2, 1);
        st.sig_t = vec![0.20, 0.35];
        st.sig_tr = vec![0.20, 0.35];
        st.sig_t2 = vec![0.20, 0.35];
        st.d0 = vec![1.0 / 0.60, 1.0 / 1.05];
        st.d2 = vec![9.0 / (35.0 * 0.20), 9.0 / (35.0 * 0.35)];
        st.sig_a = vec![0.015, 0.080];
        st.nu_sig_f = vec![0.025, 0.145];
        st.chi = vec![1.0, 0.0];
        st.chi_p = vec![1.0, 0.0];
        st.chi_d = vec![1.0, 0.0];
        st.beta_i = vec![0.0065];
        st.inv_vel = vec![1.0e-9, 1.0e-7];
        st.sig_s0 = Arc::new(CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 1, 3],
            indices: vec![0, 0, 1],
            values: vec![0.155, 0.030, 0.270],
        });
        Ok(MacroXsField::from_single_state(n_cells, 2, 1, st)?)
    }

    #[test]
    fn rz_and_xyz_msr_eigen_pipelines() -> Result<()> {
        let drift = PrecursorDriftParams::u235_six_group(10.0, 12.0)?;
        let rz_spec = MsrCoreSpec::try_new(
            "msr-rz",
            MsrGeometryKind::CylindricalRz {
                r_edges_cm: vec![0.0, 40.0, 80.0],
                z_edges_cm: vec![0.0, 50.0, 100.0],
                cell_regions: vec![0; 4],
                default_bc: BoundaryCond::Vacuum,
            },
            SaltComposition::Flibe,
            MSR_NOMINAL_PRESSURE_PA,
            drift.clone(),
        )?;
        let rz_pipe = MsrPipeline::new(rz_spec);
        let cfg = MsrEigenConfig {
            mode: TransportMode::DiffusionP1,
            solve_adjoint: true,
            ..MsrEigenConfig::default()
        };
        let rz_out = rz_pipe.solve_steady_eigen(&two_group_msr_xs(4)?, &cfg)?;
        assert!(rz_out.keff > 0.0 && rz_out.keff.is_finite());
        assert!(rz_out.adj_mismatch_pcm.is_some_and(|pcm| pcm < 1.0));

        let xyz_spec = MsrCoreSpec::try_new(
            "msr-xyz",
            MsrGeometryKind::CartesianXyz {
                dx_cm: vec![40.0, 40.0],
                dy_cm: vec![40.0, 40.0],
                dz_cm: vec![50.0, 50.0],
                origin_cm: [0.0, 0.0, 0.0],
                cell_regions: vec![0; 8],
                boundaries: XyzBoundaryConds::uniform(&BoundaryCond::Vacuum),
            },
            SaltComposition::NafZrf4,
            MSR_NOMINAL_PRESSURE_PA,
            drift,
        )?;
        let xyz_pipe = MsrPipeline::new(xyz_spec);
        let xyz_out = xyz_pipe.solve_steady_eigen(&two_group_msr_xs(8)?, &cfg)?;
        assert!(xyz_out.keff > 0.0 && xyz_out.keff.is_finite());
        assert!(xyz_out.adj_mismatch_pcm.is_some_and(|pcm| pcm < 1.0));
        Ok(())
    }

    #[test]
    fn salt_eos_margins_and_precursor_drift_physics() -> Result<()> {
        let flibe = evaluate_msr_safety_margins(
            SaltComposition::Flibe,
            MSR_NOMINAL_PRESSURE_PA,
            873.15,
            973.15,
            930.0,
            MsrSafetyLimits::default_flibe_msr(),
        )?;
        assert!(flibe.all_within_limits);
        assert!(flibe.salt_density_kg_m3 > 1_800.0);
        assert!(flibe.salt_boiling_temp_k > 1_600.0);

        let nafzrf4 = evaluate_msr_safety_margins(
            SaltComposition::NafZrf4,
            MSR_NOMINAL_PRESSURE_PA,
            800.0,
            1_050.0,
            980.0,
            MsrSafetyLimits::default_nafzrf4_msr(),
        )?;
        assert!(!nafzrf4.all_within_limits);
        assert!(nafzrf4.freeze_margin_k < 0.0);
        assert!(nafzrf4.vessel_margin_k < 0.0);

        // Circulating fuel loses delayed neutrons vs static fuel, especially long-lived groups.
        let p_static = PrecursorDriftParams::u235_six_group(10.0, 0.0)?;
        let p_loop = PrecursorDriftParams::u235_six_group(10.0, 12.0)?;
        let p_inf = PrecursorDriftParams::u235_six_group(10.0, 1.0e5)?;
        let b_static = effective_beta_eff(&p_static)?;
        let b_loop = effective_beta_eff(&p_loop)?;
        let b_inf = effective_beta_eff(&p_inf)?;

        assert!((b_static.retention_fraction - 1.0).abs() < 1.0e-12);
        assert!(b_loop.beta_eff_total < b_static.beta_eff_total);
        assert!(b_inf.beta_eff_total < b_loop.beta_eff_total);
        assert!(b_loop.lost_beta_pcm > 0.0);
        // Short-lived group (index 5) retains more than long-lived group (index 0).
        let ret_long = b_loop.beta_eff_per_group[0] / p_loop.beta_i[0];
        let ret_short = b_loop.beta_eff_per_group[5] / p_loop.beta_i[5];
        assert!(ret_short > ret_long);
        Ok(())
    }
}
