// SPDX-License-Identifier: MIT

//! Integration test proving `atome-sdk` works completely without any reactor-family
//! feature enabled (`--no-default-features`), solving a 2-region axisymmetric `R-Z` core
//! with discrete adjoint parity and `N=93` two-sided 95/95 Wilks statistics.

use std::sync::Arc;

use atome_sdk::atome_data::{
    DecayBranching, FissionYields, NuclideData, TransmutationBranching,
};
use atome_sdk::prelude::*;

// - functions section                                                                - //

fn make_minimal_bundle() -> Result<BundleHandle> {
    let manifest = Manifest {
        schema_version: "2.0.0".to_string(),
        library_id: "SYNTH-GENERIC-2G".to_string(),
        sha256_provenance: "0".repeat(64),
        bundle_sha256: "0".repeat(64),
        njoy_version: "none".to_string(),
        openmc_version: "none".to_string(),
        hdf5_version: "none".to_string(),
        energy_bounds_ev: vec![1.0e7, 1.0e5, 1.0e-5],
        num_groups: 2,
        delayed_group_count: 1,
        delayed_lambda_s_inv: vec![0.08],
        legendre_order_max: 0,
        allow_upscatter: false,
        temperature_grid_k: vec![600.0, 900.0],
        sqrt_t_grid: vec![600.0_f64.sqrt(), 900.0_f64.sqrt()],
        sqrt_t_keys: vec![
            f64_order_key(600.0_f64.sqrt()),
            f64_order_key(900.0_f64.sqrt()),
        ],
        sigma0_grid_b_raw: vec![1.0, 1.0e10],
        sigma0_grid_b_asc: vec![1.0, 1.0e10],
        ln_sigma0_grid_asc: vec![0.0, 1.0e10_f64.ln()],
        ln_sigma0_keys: vec![f64_order_key(0.0), f64_order_key(1.0e10_f64.ln())],
        sigma0_was_reversed: false,
        region_ids: vec!["core".to_string(), "reflector".to_string()],
        rx_names: vec![
            "total".to_string(),
            "absorption".to_string(),
            "fission".to_string(),
            "n2n".to_string(),
        ],
        rx_ss_names: vec!["absorption".to_string()],
        nuclide_zais: vec![922_350],
    };
    let s0 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 3],
        indices: vec![0, 0, 1],
        values: vec![6.5, 0.5, 6.0],
    };
    let nuc = NuclideData {
        zai: 922_350,
        atomic_mass_amu: 235.0439,
        decay_lambda_s_inv: 0.0,
        lambda_sf_s_inv: 0.0,
        kappa_prompt_j: 3.1e-11,
        kappa_decay_j: 1.0e-12,
        kappa_capture_j: 1.0e-12,
        sigma_inf: vec![10.0, 12.0, 3.0, 6.0, 2.0, 4.0, 0.0, 0.0],
        f_factors: Arc::from(vec![1.0_f64; 8]),
        scatter_l: vec![s0],
        chi_prompt: vec![1.0, 0.0],
        chi_delayed: vec![1.0, 0.0],
        nu_prompt: vec![2.5, 2.4],
        nu_delayed: vec![0.015, 0.015],
        decay_branching: DecayBranching {
            mode_id: Vec::new(),
            target_zais: Vec::new(),
            branching_ratios: Vec::new(),
        },
        transmutation_branching: TransmutationBranching {
            rx_id: Vec::new(),
            target_zais: Vec::new(),
            isomeric_ratios: Vec::new(),
        },
        fission_yields: FissionYields {
            incident_energies_ev: Vec::new(),
            product_zais: Vec::new(),
            indep_yields: Vec::new(),
            cum_yields: Vec::new(),
            sf_product_zais: Vec::new(),
            sf_yields: Vec::new(),
        },
    };
    let escape = EscapeXsMetadata {
        bell_factor: 1.2,
        mean_chord_cm: vec![1.0; 2],
        dancoff: vec![0.2; 4],
        sigma_e_cm_inv: vec![0.8; 4],
    };
    let bundle = NuclearDataBundle::try_new(
        manifest,
        [1.0e-9, 1.0e-7].repeat(2),
        escape,
        DecayHeatMetadata::ans51_default_23(),
        None,
        vec![nuc],
    )?;
    Ok(BundleHandle::from_bundle(bundle))
}

fn make_region_xs(
    sig_t: [f64; 2],
    sig_a: [f64; 2],
    nu_sig_f: [f64; 2],
    sig_s01: f64,
) -> Result<MacroXsField> {
    let mut st = MacroXsState::zeros(2, 1);
    st.sig_t = sig_t.to_vec();
    st.sig_tr = sig_t.to_vec();
    st.sig_t2 = sig_t.to_vec();
    st.d0 = vec![1.0 / (3.0 * sig_t[0]), 1.0 / (3.0 * sig_t[1])];
    st.d2 = vec![1.0 / (7.0 * sig_t[0]), 1.0 / (7.0 * sig_t[1])];
    st.sig_a = sig_a.to_vec();
    st.nu_sig_f = nu_sig_f.to_vec();
    st.kappa_prompt_sig_f = vec![0.0, 0.0];
    st.kappa_decay_sig_f = vec![0.0, 0.0];
    st.chi = vec![1.0, 0.0];
    st.chi_p = vec![1.0, 0.0];
    st.chi_d = vec![1.0, 0.0];
    st.beta_i = vec![0.0065];
    st.inv_vel = vec![1.0e-9, 1.0e-7];
    let s00 = (sig_t[0] - sig_a[0] - sig_s01).max(0.0);
    let s11 = (sig_t[1] - sig_a[1]).max(0.0);
    st.sig_s0 = Arc::new(CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 3],
        indices: vec![0, 0, 1],
        values: vec![s00, sig_s01, s11],
    });
    let field = MacroXsField::from_single_state(1, 2, 1, st)?;
    Ok(field)
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[test]
fn generic_engine_rz_core_and_wilks_run_without_family_features() -> Result<()> {
    let bundle = make_minimal_bundle()?;
    let session = SolverSession::new(bundle);

    // 4 radial rings x 4 axial layers: inner 3 rings in middle 2 layers = core (0), rest = reflector (1).
    let r_edges = vec![0.0, 20.0, 40.0, 60.0, 80.0];
    let z_edges = vec![0.0, 25.0, 50.0, 75.0, 100.0];
    let mut regions = Vec::with_capacity(16);
    for iz in 0..4_usize {
        for ir in 0..4_usize {
            let is_core = (1..=2).contains(&iz) && ir < 3;
            regions.push(usize::from(!is_core));
        }
    }
    let mesh = RzMesh::new(r_edges, z_edges, regions, BoundaryCond::Vacuum)?;
    let region_table = vec!["core".to_string(), "reflector".to_string()];
    let region_xs = vec![
        (
            "core".to_string(),
            make_region_xs([0.20, 0.35], [0.015, 0.080], [0.025, 0.145], 0.030)?,
        ),
        (
            "reflector".to_string(),
            make_region_xs([0.15, 0.22], [0.010, 0.020], [0.0, 0.0], 0.020)?,
        ),
    ];
    let cfg = EigenRunConfig {
        mode: TransportMode::TransportSp3,
        k_tol: 1.0e-11,
        flux_tol: 1.0e-10,
        max_outer: 200,
        solve_adjoint: true,
        ..EigenRunConfig::default()
    };

    let out =
        session.solve_eigen_from_region_xs(&mesh, &region_table, &region_xs, &cfg)?;
    let k_adj = out
        .keff_adj
        .ok_or_else(|| SdkError::InvalidSpec("missing adjoint keff".to_string()))?;
    assert!(out.keff > 0.0 && out.keff.is_finite());
    assert!((out.keff - k_adj).abs() < 1.0e-10);

    let samples: Vec<f64> = (0_u32..93).map(|i| 1000.0 + f64::from(i)).collect();
    let wilks = BepuDriver::summarize_wilks_95_95(&samples)?;
    assert_eq!(wilks.n_replicas, 93);
    assert!(wilks.two_sided_lower <= wilks.one_sided_lower);
    assert!(wilks.one_sided_upper <= wilks.two_sided_upper);
    Ok(())
}
