// SPDX-License-Identifier: MIT

//! Pressurized Water Reactor (`PWR`) family crate for the Atome solver stack.
//!
//! Houses PWR-specific Cartesian `Xyz3dMesh` core specifications (with optional `GET`
//! assembly discontinuity factors and thermal upscatter flags), light-water `IAPWS-IF97`
//! subcooling and `W-3` DNBR safety-margin evaluators, and steady-state eigenvalue plus
//! critical soluble-boron search pipelines.
//!
//! # Examples
//!
//! ```
//! let limits = atome_pwr::PwrSafetyLimits::default();
//! assert!(limits.min_dnbr >= 1.30);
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

pub use error::{PwrError, Result};
pub use model::{PWR_NOMINAL_PRESSURE_PA, PwrCoreSpec};
pub use pipeline::{PwrCriticalBoronOutput, PwrEigenConfig, PwrEigenOutput, PwrPipeline};
pub use th::{
    PwrSafetyLimits, PwrSafetyMargins, evaluate_pwr_safety_margins,
    evaluate_pwr_w3_margins,
};

/// Convenience prelude re-exporting PWR family models, closures, and pipeline types.
pub mod prelude {
    pub use crate::atome_mesh::{BoundaryCond, Xyz3dMesh, XyzBoundaryConds};
    pub use crate::atome_neutronics::{BoronSearchConfig, FaceAdfTable, TransportMode};
    pub use crate::error::{PwrError, Result};
    pub use crate::model::{PWR_NOMINAL_PRESSURE_PA, PwrCoreSpec};
    pub use crate::pipeline::{
        PwrCriticalBoronOutput, PwrEigenConfig, PwrEigenOutput, PwrPipeline,
    };
    pub use crate::th::{
        CoolantEos, PwrSafetyLimits, PwrSafetyMargins, W3ChfInput, WaterEos,
        compute_dnbr, evaluate_pwr_safety_margins, evaluate_pwr_w3_margins, w3_chf_w_m2,
    };
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use atome_data::{CsrMatrixF64, MacroXsField, MacroXsState};
    use atome_mesh::{BoundaryCond, FaceKind, GeometryEngine};
    use atome_neutronics::{BoronSearchConfig, FaceAdfTable, TransportMode};
    use atome_th::W3ChfInput;

    use super::*;

    fn two_group_pwr_xs(n_cells: usize) -> Result<MacroXsField> {
        let mut st = MacroXsState::zeros(2, 1);
        st.sig_t = vec![0.22, 0.45];
        st.sig_tr = vec![0.22, 0.45];
        st.sig_t2 = vec![0.22, 0.45];
        st.d0 = vec![1.0 / 0.66, 1.0 / 1.35];
        st.d2 = vec![9.0 / (35.0 * 0.22), 9.0 / (35.0 * 0.45)];
        st.sig_a = vec![0.010, 0.065];
        st.nu_sig_f = vec![0.012, 0.130];
        st.chi = vec![1.0, 0.0];
        st.chi_p = vec![1.0, 0.0];
        st.chi_d = vec![1.0, 0.0];
        st.beta_i = vec![0.0065];
        st.inv_vel = vec![1.0e-9, 4.5e-7];
        st.sig_s0 = Arc::new(CsrMatrixF64 {
            n_rows: 2,
            n_cols: 2,
            indptr: vec![0, 2, 4],
            indices: vec![0, 1, 0, 1],
            // CSR stores row = g_to, col = g_from: 0->1 downscatter = 0.025, 1->0 upscatter = 0.002.
            values: vec![0.185, 0.002, 0.025, 0.383],
        });
        Ok(MacroXsField::from_single_state(n_cells, 2, 1, st)?)
    }

    #[test]
    fn xyz_mesh_with_adf_and_upscatter_flag() -> Result<()> {
        let spec = PwrCoreSpec::uniform_lattice(
            "pwr-test",
            [2, 2, 2],
            [160.0, 160.0, 200.0],
            &BoundaryCond::Vacuum,
            vec![0.0, 1.5e-5],
        )?
        .with_upscatter(true);
        let mesh = spec.build_mesh()?;
        assert_eq!(mesh.num_cells(), 8);

        let n_faces = mesh.faces().len();
        let mut adf = FaceAdfTable::uniform_unity(n_faces, 2);
        // Apply a valid non-unity GET discontinuity factor pair on an interior face.
        if let Some((idx, _)) = mesh
            .faces()
            .iter()
            .enumerate()
            .find(|(_, f)| matches!(f.kind, FaceKind::Interior { .. }))
        {
            adf.set_face_group(idx, 1, 0.98, 1.02)?;
        }
        let spec_adf = spec.with_adf(adf)?;
        let xs = two_group_pwr_xs(8)?;
        let pipe = PwrPipeline::new(spec_adf);
        let cfg = PwrEigenConfig {
            mode: TransportMode::DiffusionP1,
            solve_adjoint: true,
            ..PwrEigenConfig::default()
        };
        let out = pipe.solve_steady_eigen(&xs, &cfg)?;
        assert!(
            out.keff > 0.5 && out.keff.is_finite(),
            "unexpected keff={}",
            out.keff
        );
        assert!(out.adj_mismatch_pcm.is_some_and(|pcm| pcm < 1.0));
        Ok(())
    }

    #[test]
    fn water_eos_and_w3_dnbr_safety_margins() -> Result<()> {
        let limits = PwrSafetyLimits::default_uo2_pwr();
        let w3 = W3ChfInput {
            p_pa: PWR_NOMINAL_PRESSURE_PA,
            mass_flux_kg_m2s: 3_500.0,
            x_eq: -0.05,
            d_e_m: 0.012,
            h_in_subcooling_j_kg: 2.0e5,
            axial_flux_factor: 1.0,
        };
        let ok = evaluate_pwr_w3_margins(&w3, 590.0, 9.0e5, 610.0, 1900.0, limits)?;
        assert!(ok.all_within_limits);
        assert!(ok.coolant_density_kg_m3 > 650.0);
        assert!(ok.saturation_temp_k > 617.0 && ok.saturation_temp_k < 619.0);
        assert!(ok.dnbr > limits.min_dnbr);

        let fail = evaluate_pwr_safety_margins(
            PWR_NOMINAL_PRESSURE_PA,
            615.0,
            1.1e6,
            1.0e6,
            640.0,
            2900.0,
            limits,
        )?;
        assert!(!fail.all_within_limits);
        assert!(fail.subcooling_margin_k < 0.0);
        assert!(fail.dnbr_margin < 0.0);
        assert!(fail.clad_margin_k < 0.0);
        assert!(fail.fuel_margin_k < 0.0);
        Ok(())
    }

    #[test]
    fn critical_boron_search_converges_on_xyz_core() -> Result<()> {
        let spec = PwrCoreSpec::uniform_lattice(
            "pwr-boron",
            [2, 2, 2],
            [160.0, 160.0, 200.0],
            &BoundaryCond::Reflective,
            vec![0.0, 2.0e-5],
        )?;
        let xs = two_group_pwr_xs(spec.n_cells())?;
        let pipe = PwrPipeline::new(spec);
        let eig_cfg = PwrEigenConfig {
            mode: TransportMode::DiffusionP1,
            k_tol: 1.0e-8,
            flux_tol: 1.0e-9,
            max_outer: 300,
            ..PwrEigenConfig::default()
        };
        let zero_boron = pipe.solve_steady_eigen(&xs, &eig_cfg)?;
        let target_keff = 0.95 * zero_boron.keff;
        let boron_cfg = BoronSearchConfig {
            target_keff,
            min_ppm: 0.0,
            max_ppm: 5000.0,
            k_tol: 1.0e-6,
            ppm_tol: 1.0e-4,
            max_evals: 40,
        };
        let res = pipe.find_critical_boron(&xs, &eig_cfg, &boron_cfg)?;
        assert!(res.critical_ppm > 0.0 && res.critical_ppm < 5000.0);
        assert!((res.keff - target_keff).abs() < 1.0e-5);
        assert!(res.worth_pcm_per_ppm.is_some_and(|w| w < 0.0));
        Ok(())
    }
}
