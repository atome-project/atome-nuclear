// SPDX-License-Identifier: MIT

//! Integration tests for thermal lattice self-shielding (`dancoff`, `subgroup`,
//! `thermal_sab`, `branch_table`), mixed [`MocSideBc`] sweeps, surface ADFs, and
//! heterogeneous SPH / control-rod equivalence.

use std::sync::Arc;

use atome_data::{
    BranchInterpMode, BranchState, CsrMatrixF64, MacroXsField, MacroXsState,
    ThermalScatteringTable,
};
use atome_neutronics::lattice::{
    BranchTableGenerator, PinRingSpec, SubgroupBand, annular_collision_probabilities,
    carlvik_sigma_e, carlvik_two_term, equal_area_radii, eval_mutual_shielding_2,
    max_detailed_balance_residual, resolve_thermal_scatter_p0, sauer_dancoff_hex,
    sauer_dancoff_square, solve_tone_pincell,
};
use atome_neutronics::moc::{
    Moc2dSolver, MocLatticeSpec, MocPinCellSpec, MocSideBc, MocSolverConfig,
    build_cyclic_ray_trace_with_bc,
};
use atome_neutronics::sph::{
    HeterogeneousRefTallies, calibrate_heterogeneous_sph,
    evaluate_control_rod_equivalence,
};

// - helper section                                                                   - //

fn make_state(sig_a_th: f64) -> MacroXsState {
    let mut s = MacroXsState::zeros(2, 1);
    s.sig_t = vec![0.5, 0.8 + sig_a_th];
    s.sig_tr = s.sig_t.clone();
    s.sig_t2 = s.sig_t.clone();
    s.d0 = vec![1.0 / (3.0 * s.sig_tr[0]), 1.0 / (3.0 * s.sig_tr[1])];
    s.d2 = s.d0.clone();
    s.sig_a = vec![0.02, sig_a_th];
    s.nu_sig_f = vec![0.005, 0.14];
    s.chi = vec![1.0, 0.0];
    s.chi_p = vec![1.0, 0.0];
    s.sig_s0 = Arc::new(CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 3],
        indices: vec![0, 0, 1],
        values: vec![0.46, 0.02, 0.8],
    });
    s
}

// - tests section                                                                    - //

#[test]
fn dancoff_and_carlvik_two_term_limits() {
    let c_sq = sauer_dancoff_square(0.41, 0.475, 1.26, 1.4, 0.2);
    let c_hx = sauer_dancoff_hex(0.41, 0.475, 1.26, 1.4, 0.2);
    assert!(c_sq > 0.0 && c_sq < 1.0);
    assert!(c_hx > 0.0 && c_hx < 1.0);

    // Exact isolated-pin limit (C = 0): Carlvik (2, 2, -1, 3).
    let (b1, a1, b2, a2) = carlvik_two_term(0.0, 0.82).unwrap();
    assert!((b1 - 2.0).abs() < 1.0e-12);
    assert!((a1 - 2.0).abs() < 1.0e-12);
    assert!((b2 + 1.0).abs() < 1.0e-12);
    assert!((a2 - 3.0).abs() < 1.0e-12);

    let se_iso = carlvik_sigma_e(0.0, 0.82, 0.5).unwrap();
    let se_lat = carlvik_sigma_e(c_sq, 0.82, 0.5).unwrap();
    assert!(se_iso > se_lat && se_lat > 0.0);
}

#[test]
fn annular_cp_reciprocity_conservation_and_tone_shielding() {
    let radii = equal_area_radii(0.41, 5);
    let sig_t = vec![0.4, 0.6, 0.9, 1.4, 2.2];
    let cp = annular_collision_probabilities(&radii, &sig_t, 0.0).unwrap();
    assert!(cp.max_reciprocity_err < 1.0e-12);
    assert!(cp.max_row_sum_err < 1.0e-12);
    for row in &cp.p_ij {
        assert!(*row >= 0.0 && *row <= 1.0 + 1.0e-12);
    }

    let rings: Vec<PinRingSpec> = radii
        .into_iter()
        .map(|r| PinRingSpec {
            r_outer_cm: r,
            nuclide_densities: vec![(922_380, 0.021)],
            sigma_t_by_nuclide: vec![(922_380, 12.0)],
        })
        .collect();
    let tone = solve_tone_pincell(
        &rings,
        0.35,
        |_ri, _zai, s0| 10.0 + 50.0 * s0 / (s0 + 30.0),
        40,
        1.0e-8,
    )
    .unwrap();
    assert!(tone.converged);
    // Outer ring (4) sees more unattenuated moderator escape than center ring (0).
    let s0_in = tone.sigma0_by_ring[0][0].1;
    let s0_out = tone.sigma0_by_ring[4][0].1;
    assert!(s0_out > s0_in);

    // Uncorrelated resonant absorber increases effective dilution, raising shielded XS.
    let u238 = vec![
        SubgroupBand {
            prob: 0.7,
            sig_t: 12.0,
        },
        SubgroupBand {
            prob: 0.3,
            sig_t: 180.0,
        },
    ];
    let pu239 = vec![
        SubgroupBand {
            prob: 0.8,
            sig_t: 15.0,
        },
        SubgroupBand {
            prob: 0.2,
            sig_t: 250.0,
        },
    ];
    let alone = eval_mutual_shielding_2(&u238, &pu239, 0.0, 40.0).unwrap();
    let mutual = eval_mutual_shielding_2(&u238, &pu239, 0.15, 40.0).unwrap();
    assert!(mutual > alone && mutual < 180.0);
}

#[test]
fn thermal_sab_detailed_balance_and_branch_table_pchip() {
    let kt = 8.617_333_262e-5_f64 * 293.6_f64;
    let bounds: [f64; 3] = [1.0, 0.1, 0.01];
    let e0: f64 = f64::midpoint(bounds[0], bounds[1]);
    let e1: f64 = f64::midpoint(bounds[1], bounds[2]);
    let phi0 = (bounds[0] - bounds[1]) * e0 * (-e0 / kt).exp();
    let phi1 = (bounds[1] - bounds[2]) * e1 * (-e1 / kt).exp();
    let s_down = 2.0_f64;
    let s_up = s_down * (phi0 / phi1);
    let m0 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 2, 4],
        indices: vec![0, 1, 0, 1],
        values: vec![1.0, s_up, s_down, 1.5],
    };
    let table = ThermalScatteringTable {
        name: "H_in_H2O".to_owned(),
        bound_zai: 10_010,
        temperatures_k: vec![293.6, 600.0],
        e_max_ev: 4.0,
        scatter_l0_by_t: vec![m0.clone(), m0.clone()],
        scatter_l1_by_t: vec![m0.clone(), m0],
    };
    let p0 = resolve_thermal_scatter_p0(&table, 400.0).unwrap();
    let db = max_detailed_balance_residual(&p0, &bounds, 293.6, 4.0);
    assert!(db < 1.0e-12, "detailed balance residual {db}");

    let states: Vec<BranchState> = [0.0, 10.0, 20.0, 40.0, 60.0]
        .into_iter()
        .map(|bu| BranchState {
            burnup_gwd_per_thm: bu,
            fuel_temp_k: 900.0,
            mod_temp_k: 580.0,
            mod_density_g_cm3: 0.72,
            boron_ppm: 500.0,
            control_rod_inserted: false,
        })
        .collect();
    let btab = BranchTableGenerator {
        interp_mode: BranchInterpMode::PchipBurnup,
    }
    .generate("UO2-test".to_owned(), 2, &states, |st| {
        let sig_a = 0.08 + 0.0005 * st.burnup_gwd_per_thm;
        Ok((make_state(sig_a), vec![[1.0; 4]; 2]))
    })
    .unwrap();
    let query = BranchState {
        burnup_gwd_per_thm: 27.5,
        fuel_temp_k: 900.0,
        mod_temp_k: 580.0,
        mod_density_g_cm3: 0.72,
        boron_ppm: 500.0,
        control_rod_inserted: false,
    };
    let pt = btab.evaluate(&query).unwrap();
    let exact = 0.08 + 0.0005 * 27.5;
    assert!((pt.homog_xs.sig_a[1] - exact).abs() < 1.0e-9);
}

#[test]
fn moc_mixed_vacuum_reflective_and_surface_adfs() {
    let spec = MocLatticeSpec {
        nx: 2,
        ny: 2,
        pitch: 1.26,
        pins: vec![MocPinCellSpec::homogeneous(1.26, 0); 4],
        n_azim_half: 4,
        ray_spacing_req: 0.15,
        reflective: true,
    };
    let trace_ref =
        build_cyclic_ray_trace_with_bc(&spec, [MocSideBc::Reflective; 4]).unwrap();
    let trace_mix = build_cyclic_ray_trace_with_bc(
        &spec,
        [
            MocSideBc::Reflective,
            MocSideBc::Vacuum,
            MocSideBc::Vacuum,
            MocSideBc::Reflective,
        ],
    )
    .unwrap();
    let xs = MacroXsField::from_states(vec![0; 1], 2, 1, &[make_state(0.08)]).unwrap();
    let cfg = MocSolverConfig {
        max_outer: 120,
        max_inner: 20,
        tol_outer: 1.0e-7,
        tol_inner: 1.0e-8,
        anderson_depth: 4,
        ..MocSolverConfig::default()
    };
    let sol_ref = Moc2dSolver::new(&trace_ref, cfg)
        .solve_eigenvalue(&xs, None)
        .unwrap();
    let solver_mix = Moc2dSolver::new(&trace_mix, cfg);
    let sol_mix = solver_mix.solve_eigenvalue(&xs, None).unwrap();
    // Vacuum leakage strictly lowers k_eff relative to all-reflective lattice.
    assert!(sol_mix.keff < sol_ref.keff);
    let adfs = solver_mix.compute_surface_adfs(&sol_mix.flux, 2);
    assert_eq!(adfs.len(), 2);
}

#[test]
fn heterogeneous_sph_and_rod_equivalence() {
    let tallies = HeterogeneousRefTallies {
        n_regions: 2,
        n_groups: 2,
        k_ref: 0.985,
        flux_ref: vec![1.0, 0.5, 0.8, 0.4],
        abs_rate_ref: vec![0.10, 0.12, 0.08, 0.06],
        nuf_rate_ref: vec![0.0, 0.0, 0.0, 0.0],
    };
    let (mu, k_hom, err, iters) = calibrate_heterogeneous_sph(
        &tallies,
        |m| {
            let flux = vec![1.05 / m[0], 0.48 / m[1], 0.78 / m[2], 0.42 / m[3]];
            let k = 0.985 * (1.0 + 0.002 * (1.0 - m[0]));
            Ok((k, flux))
        },
        0.5,
        2.0,
        0.8,
        30,
        1.0e-6,
    )
    .unwrap();
    assert!(iters > 0);
    assert!(err < 0.15);
    assert!((k_hom - 0.985).abs() < 0.01);
    assert!(mu.iter().all(|&v| (0.5..=2.0).contains(&v)));

    let eq = evaluate_control_rod_equivalence(
        1.045,
        &tallies,
        |m| {
            let flux = vec![1.05 / m[0], 0.48 / m[1], 0.78 / m[2], 0.42 / m[3]];
            Ok((0.985, flux))
        },
        0.5,
        2.0,
    )
    .unwrap();
    // Inserting a control rod (k_ari=0.985 < k_aro=1.045) gives negative worth [pcm].
    assert!(eq.worth_ref_pcm < 0.0);
    assert!(eq.worth_err_pcm.abs() < 1.0);
}
