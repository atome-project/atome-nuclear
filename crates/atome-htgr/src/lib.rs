// SPDX-License-Identifier: MIT

//! High-Temperature Gas-cooled Reactor (`HTGR`) family crate for the Atome solver stack.
//!
//! Houses prismatic (`HexZMesh`) and Cartesian block (`Xyz3dMesh`) core specifications,
//! TRISO coated-particle fuel descriptors, real-gas helium `HeliumEos` and `1600 °C`
//! (`1873.15 K`) TRISO safety-margin evaluators, and steady-state eigenvalue plus Doppler /
//! temperature reactivity coefficient pipelines.
//!
//! # Examples
//!
//! ```
//! let limits = atome_htgr::HtgrSafetyLimits::default();
//! assert!((limits.max_triso_fuel_temp_k - 1_873.15).abs() < 1.0e-9);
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

pub use error::{HtgrError, Result};
pub use model::{
    HTGR_NOMINAL_PRESSURE_PA, HtgrCoreSpec, HtgrGeometryKind, TRISO_MAX_TEMP_K,
    TrisoFuelSpec,
};
pub use pipeline::{DopplerCoeffResult, HtgrEigenConfig, HtgrEigenOutput, HtgrPipeline};
pub use th::{HtgrSafetyLimits, HtgrSafetyMargins, evaluate_htgr_safety_margins};

/// Convenience prelude re-exporting HTGR family models, closures, and pipeline types.
pub mod prelude {
    pub use crate::atome_mesh::{
        AxialCoord, BoundaryCond, HexSubdivision, HexZMesh, Xyz3dMesh, XyzBoundaryConds,
    };
    pub use crate::atome_neutronics::TransportMode;
    pub use crate::error::{HtgrError, Result};
    pub use crate::model::{
        HTGR_NOMINAL_PRESSURE_PA, HtgrCoreSpec, HtgrGeometryKind, TRISO_MAX_TEMP_K,
        TrisoFuelSpec,
    };
    pub use crate::pipeline::{
        DopplerCoeffResult, HtgrEigenConfig, HtgrEigenOutput, HtgrPipeline,
    };
    pub use crate::th::{
        CoolantEos, HeliumEos, HtgrSafetyLimits, HtgrSafetyMargins,
        evaluate_htgr_safety_margins,
    };
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use atome_data::{CsrMatrixF64, MacroXsField, MacroXsState};
    use atome_mesh::{AxialCoord, BoundaryCond, HexSubdivision, XyzBoundaryConds};
    use atome_neutronics::TransportMode;

    use super::*;

    fn two_group_htgr_xs(n_cells: usize, sig_a_thermal: f64) -> Result<MacroXsField> {
        let mut st = MacroXsState::zeros(2, 1);
        st.sig_t = vec![0.18, 0.30];
        st.sig_tr = vec![0.18, 0.30];
        st.sig_t2 = vec![0.18, 0.30];
        st.d0 = vec![1.0 / 0.54, 1.0 / 0.90];
        st.d2 = vec![9.0 / (35.0 * 0.18), 9.0 / (35.0 * 0.30)];
        st.sig_a = vec![0.008, sig_a_thermal];
        st.nu_sig_f = vec![0.010, 0.115];
        st.chi = vec![1.0, 0.0];
        st.chi_p = vec![1.0, 0.0];
        st.chi_d = vec![1.0, 0.0];
        st.beta_i = vec![0.0065];
        st.inv_vel = vec![1.0e-9, 3.0e-7];
        st.sig_s0 = Arc::new(CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 2, 4],
            indices: vec![0, 1, 0, 1],
            // CSR stores row = g_to, col = g_from: 0->1 downscatter = 0.020, 1->0 upscatter = 0.002.
            values: vec![0.152, 0.002, 0.020, 0.298 - sig_a_thermal],
        });
        Ok(MacroXsField::from_single_state(n_cells, 2, 1, st)?)
    }

    #[test]
    fn prismatic_hexz_and_block_xyz_with_doppler_coeff() -> Result<()> {
        let triso = TrisoFuelSpec::default_uco_triso();
        triso.validate()?;
        assert!((triso.outer_radius_um() - 427.5).abs() < 1.0e-9);

        let hex_spec = HtgrCoreSpec::try_new(
            "htgr-hex",
            HtgrGeometryKind::PrismaticHexZ {
                coords: vec![
                    AxialCoord { q: 0, r: 0 },
                    AxialCoord { q: 1, r: 0 },
                    AxialCoord { q: 0, r: 1 },
                ],
                hex_regions: vec![0, 0, 0],
                pitch_cm: 36.0,
                subdivision: HexSubdivision::Hex1,
                z_edges_cm: vec![0.0, 80.0, 160.0],
                cell_regions_3d: None,
                radial_bc: BoundaryCond::Vacuum,
                axial_bc: BoundaryCond::Vacuum,
            },
            triso,
            HTGR_NOMINAL_PRESSURE_PA,
            723.15,
            1_123.15,
        )?;
        let hex_pipe = HtgrPipeline::new(hex_spec);
        let xs_low = two_group_htgr_xs(6, 0.045)?;
        let xs_high = two_group_htgr_xs(6, 0.048)?;
        let cfg = HtgrEigenConfig {
            mode: TransportMode::DiffusionP1,
            solve_adjoint: true,
            ..HtgrEigenConfig::default()
        };
        let dop = hex_pipe.compute_temperature_coeff_pcm_per_k(
            900.0, &xs_low, 1_200.0, &xs_high, &cfg,
        )?;
        assert!(dop.keff_high < dop.keff_low);
        assert!(dop.alpha_d_pcm_per_k < 0.0);

        let xyz_spec = HtgrCoreSpec::try_new(
            "htgr-xyz",
            HtgrGeometryKind::BlockXyz {
                dx_cm: vec![40.0, 40.0],
                dy_cm: vec![40.0, 40.0],
                dz_cm: vec![80.0],
                origin_cm: [0.0, 0.0, 0.0],
                cell_regions: vec![0; 4],
                boundaries: XyzBoundaryConds::uniform(&BoundaryCond::Vacuum),
            },
            triso,
            HTGR_NOMINAL_PRESSURE_PA,
            723.15,
            1_123.15,
        )?;
        let xyz_pipe = HtgrPipeline::new(xyz_spec);
        let xyz_out = xyz_pipe.solve_steady_eigen(&two_group_htgr_xs(4, 0.045)?, &cfg)?;
        assert!(xyz_out.keff > 0.0 && xyz_out.keff.is_finite());
        assert!(xyz_out.adj_mismatch_pcm.is_some_and(|pcm| pcm < 1.0));
        Ok(())
    }

    #[test]
    fn helium_eos_and_triso_1600c_margin_checks() -> Result<()> {
        let limits = HtgrSafetyLimits::default_prismatic_htgr();
        let ok = evaluate_htgr_safety_margins(
            HTGR_NOMINAL_PRESSURE_PA,
            1_123.15,
            1_550.0,
            700.0,
            limits,
        )?;
        assert!(ok.all_within_limits);
        assert!(ok.helium_density_kg_m3 > 2.0 && ok.helium_density_kg_m3 < 5.0);
        assert!(ok.helium_cp_j_kgk > 5_000.0);
        assert!((ok.triso_fuel_margin_k - 323.15).abs() < 1.0e-9);

        let over = evaluate_htgr_safety_margins(
            HTGR_NOMINAL_PRESSURE_PA,
            1_250.0,
            1_900.0,
            800.0,
            limits,
        )?;
        assert!(!over.all_within_limits);
        assert!(over.triso_fuel_margin_k < 0.0);
        assert!(over.outlet_helium_margin_k < 0.0);
        assert!(over.vessel_margin_k < 0.0);
        Ok(())
    }
}
