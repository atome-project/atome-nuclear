// SPDX-License-Identifier: MIT

//! Reactor-family-agnostic public SDK facade for the Atome multiphysics solver stack.
//!
//! External reactor studies (in separate study repositories)
//! depend on `atome-sdk` as their sole entry point. Reactor-family physics live in
//! feature-gated crates re-exported here (`sfr` under `features = ["sfr"]`, `pwr`
//! under `features = ["pwr"]`, `htgr` under `features = ["htgr"]`, and `msr` under
//! `features = ["msr"]`, or all at once via `features = ["all-families"]`).
//!
//! # Examples
//!
//! ## Default eigenvalue configuration
//!
//! ```
//! let cfg = atome_sdk::EigenRunConfig::default();
//! assert_eq!(
//!     cfg.mode,
//!     atome_sdk::atome_neutronics::TransportMode::TransportSp3
//! );
//! ```
//!
//! ## BEPU 95/95 Wilks summary statistics (`N = 93`)
//!
//! ```
//! use atome_sdk::BepuDriver;
//!
//! let samples: Vec<f64> = (0..93).map(|i| 1.0 + 0.0001 * f64::from(i)).collect();
//! let summary = BepuDriver::summarize_wilks_95_95(&samples)?;
//! assert!(summary.one_sided_lower <= summary.mean && summary.mean <= summary.one_sided_upper);
//! assert!(summary.two_sided_lower <= summary.two_sided_upper);
//! # Ok::<(), atome_sdk::SdkError>(())
//! ```
//!
//! ## Sensitivity / `GPT` sandwich uncertainty vs. `BEPU`
//!
//! ```
//! use atome_sdk::{GptSensitivityDriver, compare_analytical_vs_bepu};
//!
//! let driver = GptSensitivityDriver::new();
//! let sens = vec![0.6, -0.8];
//! let c_x = vec![1.0e-4, 0.0, 0.0, 1.0e-4];
//! let c_r = driver.propagate_uncertainty(1, 2, &sens, &c_x)?;
//! let n = 100_usize;
//! let amp = c_r[0].sqrt() * (((n - 1) as f64) / (n as f64)).sqrt();
//! let samples: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { amp } else { -amp }).collect();
//! let cmp = compare_analytical_vs_bepu(c_r[0], &samples, 0.01)?;
//! assert!(cmp.within_tolerance);
//! # Ok::<(), atome_sdk::SdkError>(())
//! ```
//!
//! ## Steady-state `SP3` forward + discrete adjoint solve
//!
//! ```
//! use std::sync::Arc;
//! use atome_sdk::atome_data::{
//!     DecayBranching, FissionYields, NuclideData, TransmutationBranching,
//! };
//! use atome_sdk::prelude::*;
//!
//! let manifest = Manifest {
//!     schema_version: "2.0.0".to_string(),
//!     library_id: "DOC-2G".to_string(),
//!     sha256_provenance: "0".repeat(64),
//!     bundle_sha256: "0".repeat(64),
//!     njoy_version: "none".to_string(),
//!     openmc_version: "none".to_string(),
//!     hdf5_version: "none".to_string(),
//!     energy_bounds_ev: vec![1.0e7, 1.0e5, 1.0e-5],
//!     num_groups: 2,
//!     delayed_group_count: 1,
//!     delayed_lambda_s_inv: vec![0.08],
//!     legendre_order_max: 0,
//!     allow_upscatter: false,
//!     temperature_grid_k: vec![600.0, 900.0],
//!     sqrt_t_grid: vec![600.0_f64.sqrt(), 900.0_f64.sqrt()],
//!     sqrt_t_keys: vec![
//!         f64_order_key(600.0_f64.sqrt()),
//!         f64_order_key(900.0_f64.sqrt()),
//!     ],
//!     sigma0_grid_b_raw: vec![1.0, 1.0e10],
//!     sigma0_grid_b_asc: vec![1.0, 1.0e10],
//!     ln_sigma0_grid_asc: vec![0.0, 1.0e10_f64.ln()],
//!     ln_sigma0_keys: vec![f64_order_key(0.0), f64_order_key(1.0e10_f64.ln())],
//!     sigma0_was_reversed: false,
//!     region_ids: vec!["core".to_string()],
//!     rx_names: ["total", "absorption", "fission", "n2n"]
//!         .into_iter()
//!         .map(str::to_string)
//!         .collect(),
//!     rx_ss_names: vec!["absorption".to_string()],
//!     nuclide_zais: vec![922_350],
//! };
//! let s0 = CsrMatrixF64 {
//!     n_rows: 2,
//!     n_cols: 2,
//!     indptr: vec![0, 1, 3],
//!     indices: vec![0, 0, 1],
//!     values: vec![6.5, 0.5, 6.0],
//! };
//! let nuc = NuclideData {
//!     zai: 922_350,
//!     atomic_mass_amu: 235.0439,
//!     decay_lambda_s_inv: 0.0,
//!     lambda_sf_s_inv: 0.0,
//!     kappa_prompt_j: 3.1e-11,
//!     kappa_decay_j: 1.0e-12,
//!     kappa_capture_j: 1.0e-12,
//!     sigma_inf: vec![10.0, 12.0, 3.0, 6.0, 2.0, 4.0, 0.0, 0.0],
//!     f_factors: Arc::from(vec![1.0_f64; 8]),
//!     scatter_l: vec![s0],
//!     chi_prompt: vec![1.0, 0.0],
//!     chi_delayed: vec![1.0, 0.0],
//!     nu_prompt: vec![2.5, 2.4],
//!     nu_delayed: vec![0.015, 0.015],
//!     decay_branching: DecayBranching {
//!         mode_id: Vec::new(),
//!         target_zais: Vec::new(),
//!         branching_ratios: Vec::new(),
//!     },
//!     transmutation_branching: TransmutationBranching {
//!         rx_id: Vec::new(),
//!         target_zais: Vec::new(),
//!         isomeric_ratios: Vec::new(),
//!     },
//!     fission_yields: FissionYields {
//!         incident_energies_ev: Vec::new(),
//!         product_zais: Vec::new(),
//!         indep_yields: Vec::new(),
//!         cum_yields: Vec::new(),
//!         sf_product_zais: Vec::new(),
//!         sf_yields: Vec::new(),
//!     },
//! };
//! let escape = EscapeXsMetadata {
//!     bell_factor: 1.2,
//!     mean_chord_cm: vec![1.0],
//!     dancoff: vec![0.2; 2],
//!     sigma_e_cm_inv: vec![0.8; 2],
//! };
//! let bundle = NuclearDataBundle::try_new(
//!     manifest,
//!     vec![1.0e-9, 1.0e-7],
//!     escape,
//!     DecayHeatMetadata::ans51_default_23(),
//!     None,
//!     vec![nuc],
//! )?;
//! let session = SolverSession::new(BundleHandle::from_bundle(bundle));
//! let mesh = RzMesh::new(
//!     vec![0.0, 30.0, 60.0],
//!     vec![0.0, 40.0, 80.0],
//!     vec![0; 4],
//!     BoundaryCond::Vacuum,
//! )?;
//! let mut st = MacroXsState::zeros(2, 1);
//! st.sig_t = vec![0.20, 0.35];
//! st.sig_tr = vec![0.20, 0.35];
//! st.sig_t2 = vec![0.20, 0.35];
//! st.d0 = vec![1.0 / 0.60, 1.0 / 1.05];
//! st.d2 = vec![1.0 / 1.40, 1.0 / 2.45];
//! st.sig_a = vec![0.015, 0.080];
//! st.nu_sig_f = vec![0.025, 0.145];
//! st.chi = vec![1.0, 0.0];
//! st.chi_p = vec![1.0, 0.0];
//! st.chi_d = vec![1.0, 0.0];
//! st.beta_i = vec![0.0065];
//! st.inv_vel = vec![1.0e-9, 1.0e-7];
//! st.sig_s0 = Arc::new(CsrMatrixF64 {
//!     n_rows: 2,
//!     n_cols: 2,
//!     indptr: vec![0, 1, 3],
//!     indices: vec![0, 0, 1],
//!     values: vec![0.155, 0.030, 0.270],
//! });
//! let xs = MacroXsField::from_single_state(4, 2, 1, st)?;
//! let cfg = EigenRunConfig {
//!     solve_adjoint: true,
//!     ..EigenRunConfig::default()
//! };
//! let out = session.solve_eigen_on_mesh(&mesh, &xs, &cfg)?;
//! assert!(out.keff > 0.0);
//! assert!(out.adj_mismatch_pcm.is_some_and(|pcm| pcm < 1.0));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

#[cfg(feature = "cuda")]
pub use atome_cuda;
pub use atome_data;
pub use atome_depletion;
#[cfg(feature = "htgr")]
pub use atome_htgr as htgr;
pub use atome_io;
pub use atome_kernel;
pub use atome_mesh;
#[cfg(feature = "msr")]
pub use atome_msr as msr;
pub use atome_neutronics;
pub use atome_nuclear_kernel;
#[cfg(feature = "pwr")]
pub use atome_pwr as pwr;
#[cfg(feature = "sfr")]
pub use atome_sfr as sfr;
pub use atome_th;
pub use atome_uq;
pub use atome_viz;

pub mod bepu;
pub mod error;
pub mod pipeline;
pub mod sensitivity;

pub use bepu::{BepuDriver, WilksSummary};
pub use error::{Result, SdkError};
pub use pipeline::{BundleHandle, EigenRunConfig, EigenRunOutput, SolverSession};
pub use sensitivity::{
    AnalyticalVsBepuComparison, GllsAssimilationConfig, GllsAssimilationResult,
    GptSensitivityDriver, compare_analytical_vs_bepu, run_glls,
};

// - prelude section                                                                  - //

/// Convenience prelude re-exporting reactor-family-agnostic SDK types.
pub mod prelude {
    pub use crate::atome_data::{
        CsrMatrixF64, DecayHeatMetadata, EscapeXsMetadata, MacroXsField, MacroXsState,
        Manifest, NuclearDataBundle, f64_order_key,
    };
    pub use crate::atome_mesh::{BoundaryCond, GeometryEngine, RzMesh};
    pub use crate::atome_neutronics::TransportMode;
    pub use crate::bepu::{BepuDriver, WilksSummary};
    pub use crate::error::{Result, SdkError};
    pub use crate::pipeline::{
        BundleHandle, EigenRunConfig, EigenRunOutput, SolverSession,
    };
    pub use crate::sensitivity::{
        AnalyticalVsBepuComparison, GllsAssimilationConfig, GllsAssimilationResult,
        GptSensitivityDriver, compare_analytical_vs_bepu, run_glls,
    };
}
