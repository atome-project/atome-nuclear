// SPDX-License-Identifier: MIT

//! Integration tests verifying `atome-sfr` supports multiple SFR designs
//! (7-SA toy core, multi-segment fertile/plenum axial stack, and rod S-curves).

use std::sync::Arc;

use atome_sfr::atome_data::{
    DecayBranching, FissionYields, NuclideData, TransmutationBranching,
};
use atome_sfr::prelude::*;

// - functions section                                                                - //

fn make_minimal_bundle() -> Result<NuclearDataBundle> {
    let manifest = Manifest {
        schema_version: "2.0.0".to_string(),
        library_id: "SYNTH-SFR-2G".to_string(),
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
        region_ids: vec![
            "fuel".to_string(),
            "absorber".to_string(),
            "follower".to_string(),
            "plenum".to_string(),
        ],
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
        mean_chord_cm: vec![1.0; 4],
        dancoff: vec![0.2; 8],
        sigma_e_cm_inv: vec![0.8; 8],
    };
    let bundle = NuclearDataBundle::try_new(
        manifest,
        [1.0e-9, 1.0e-7].repeat(4),
        escape,
        DecayHeatMetadata::ans51_default_23(),
        None,
        vec![nuc],
    )?;
    Ok(bundle)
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

fn make_sfr_region_xs() -> Result<Vec<(String, MacroXsField)>> {
    Ok(vec![
        (
            "fuel".to_string(),
            make_region_xs([0.20, 0.35], [0.015, 0.080], [0.025, 0.145], 0.030)?,
        ),
        (
            "absorber".to_string(),
            make_region_xs([0.45, 0.85], [0.220, 0.600], [0.0, 0.0], 0.005)?,
        ),
        (
            "follower".to_string(),
            make_region_xs([0.10, 0.14], [0.002, 0.004], [0.0, 0.0], 0.015)?,
        ),
        (
            "plenum".to_string(),
            make_region_xs([0.15, 0.22], [0.010, 0.020], [0.0, 0.0], 0.020)?,
        ),
    ])
}

fn make_sfr_th_spec() -> Result<SfrThClosureSpec> {
    let bundle_geom = BundleGeometry::try_new(19, 0.11, 0.012, 0.008, 0.0012, 0.18)?;
    let pin_geom = PinGeometry {
        r_in_m: 0.0,
        r_fo_m: 0.0035,
        r_ci_m: 0.0036,
        r_co_m: 0.0040,
        n_fuel: 4,
        n_clad: 2,
        rim_cluster_ratio: 1.0,
    };
    let fuel_zone = ZoneChannelSpec::FuelPin {
        bundle: Box::new(bundle_geom),
        pin_mesh: pin_geom,
        fuel: MoxFuelSpec {
            pu_frac_y: 0.15,
            om_ratio: 1.98,
            porosity: 0.05,
            burnup_gwd_thm: 0.0,
            rho_kg_m3: 10_400.0,
            k_override_w_mk: None,
            cp_override_j_kgk: None,
            k_scale: 1.0,
        },
        clad: Clad316TiSpec::default(),
        gap: Box::new(GapModel::default()),
        nusselt: NusseltModel::SchadModified,
    };
    let bypass_zone = ZoneChannelSpec::Bypass {
        bundle: bundle_geom,
    };
    Ok(SfrThClosureSpec {
        orifice: OrificeSchedule::try_new(vec![12.0, 120.0], 500.0)?,
        zones: CoreZoneChannelMap {
            inner_core_mox: fuel_zone.clone(),
            outer_core_mox: fuel_zone.clone(),
            radial_blanket: fuel_zone,
            main_control_rod: bypass_zone.clone(),
            backup_shutdown: bypass_zone.clone(),
            steel_diluent: bypass_zone.clone(),
            neutron_guide: bypass_zone.clone(),
            steel_reflector: bypass_zone,
        },
        model_cfg: ThModelConfig::default(),
        feedback: ThermalExpansionParams::default(),
        boiling_margin_k: 10.0,
    })
}

fn make_toy_7sa_sfr(axial: AxialStackSpec, insertion_frac: f64) -> Result<SfrCoreSpec> {
    let coords = [
        (
            0,
            0,
            AssemblyZone::MainControlRod,
            "follower",
            1,
            ControlRodBank::ScpInner,
        ),
        (
            1,
            0,
            AssemblyZone::InnerCoreMox,
            "fuel",
            0,
            ControlRodBank::None,
        ),
        (
            1,
            -1,
            AssemblyZone::InnerCoreMox,
            "fuel",
            0,
            ControlRodBank::None,
        ),
        (
            0,
            -1,
            AssemblyZone::InnerCoreMox,
            "fuel",
            0,
            ControlRodBank::None,
        ),
        (
            -1,
            0,
            AssemblyZone::InnerCoreMox,
            "fuel",
            0,
            ControlRodBank::None,
        ),
        (
            -1,
            1,
            AssemblyZone::InnerCoreMox,
            "fuel",
            0,
            ControlRodBank::None,
        ),
        (
            0,
            1,
            AssemblyZone::InnerCoreMox,
            "fuel",
            0,
            ControlRodBank::None,
        ),
    ];
    let assemblies = coords
        .iter()
        .enumerate()
        .map(
            |(index, &(q, r, zone, region_id, orifice_zone, cr_bank))| AssemblyEntry {
                index,
                q,
                r,
                ring: usize::from(q != 0 || r != 0),
                zone,
                region_id: region_id.to_string(),
                orifice_zone,
                cr_bank,
                n_pins: zone.default_pin_count(),
            },
        )
        .collect();
    let core_map = CoreMap {
        name: "ToySfr7".to_string(),
        outer_ring: 1,
        pitch_cold_cm: 12.0,
        sector_120: false,
        assemblies,
    };
    let banks = vec![ControlBankSpec::try_new(
        "center_rod",
        ControlRodBank::ScpInner,
        insertion_frac,
        "absorber",
        "follower",
    )?];
    let th = make_sfr_th_spec()?;
    SfrCoreSpec::try_new(
        "ToySfr7Model",
        core_map,
        axial,
        banks,
        th,
        HexSubdivision::Hex1,
        12.0,
        BoundaryCond::Vacuum,
        BoundaryCond::Vacuum,
    )
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[test]
fn generic_7sa_sfr_rod_worth_adjoint_th_and_safety() -> Result<()> {
    let axial = AxialStackSpec::try_new(
        vec![20.0, 40.0, 40.0, 20.0],
        (1, 3),
        "plenum",
        "plenum",
    )?;
    let model = make_toy_7sa_sfr(axial, 0.0)?;
    let pipeline = SfrPipeline::new(model, make_minimal_bundle()?);
    let region_xs = make_sfr_region_xs()?;
    let cfg = SfrEigenConfig {
        mode: TransportMode::TransportSp3,
        k_tol: 1.0e-11,
        flux_tol: 1.0e-10,
        max_outer: 200,
        solve_adjoint: true,
        ..SfrEigenConfig::default()
    };

    let aro = pipeline.solve_steady_eigen_from_region_xs(&region_xs, &cfg)?;
    let k_adj = aro
        .keff_adj
        .ok_or_else(|| SfrError::InvalidSpec("missing adjoint keff".to_string()))?;
    assert!((aro.keff - k_adj).abs() < 1.0e-10);

    let worth = pipeline.compute_rod_worth_pcm("center_rod", &region_xs, &cfg)?;
    assert!(
        worth.worth_pcm < 0.0,
        "expected negative rod worth: {worth:?}"
    );

    let th = pipeline.build_th_channels()?;
    assert_eq!(th.channels.len(), 7);

    let margins = evaluate_sfr_safety_margins(
        180.0,
        890.0,
        2_750.0,
        SfrSafetyLimits::default_oxide_sfr(),
    )?;
    assert!(margins.all_within_limits);
    assert!(margins.boiling_margin_k > 0.0);
    assert!(margins.clad_margin_k > 0.0);
    assert!(margins.fuel_margin_k > 0.0);
    Ok(())
}

#[test]
fn cfv_multi_segment_axial_stack_builds_mesh() -> Result<()> {
    let segments = [
        AxialSegmentSpec {
            n_layers: 1,
            thickness_cm: 20.0,
            region_id: "lower_plenum".to_string(),
            is_active: false,
        },
        AxialSegmentSpec {
            n_layers: 1,
            thickness_cm: 25.0,
            region_id: "lower_fertile".to_string(),
            is_active: false,
        },
        AxialSegmentSpec {
            n_layers: 4,
            thickness_cm: 100.0,
            region_id: "fuel".to_string(),
            is_active: true,
        },
        AxialSegmentSpec {
            n_layers: 2,
            thickness_cm: 30.0,
            region_id: "na_plenum".to_string(),
            is_active: false,
        },
        AxialSegmentSpec {
            n_layers: 1,
            thickness_cm: 20.0,
            region_id: "upper_shield".to_string(),
            is_active: false,
        },
    ];
    let axial = AxialStackSpec::from_segments(&segments)?;
    assert_eq!(axial.nz(), 9);
    assert_eq!(axial.active_range, (2, 6));
    let edges = axial.z_edges_cm();
    assert_eq!(edges.len(), 10);
    assert!((edges[9] - 195.0).abs() < 1.0e-12);

    let model = make_toy_7sa_sfr(axial, 0.0)?;
    let (_, regions) = model.build_mesh_with_region_table(2)?;
    assert!(regions.iter().any(|r| r == "lower_fertile"));
    assert!(regions.iter().any(|r| r == "na_plenum"));
    assert!(regions.iter().any(|r| r == "upper_shield"));
    Ok(())
}

#[test]
fn control_rod_scurve_is_strictly_monotone() -> Result<()> {
    let axial = AxialStackSpec::try_new(
        vec![20.0, 40.0, 40.0, 20.0],
        (1, 3),
        "plenum",
        "plenum",
    )?;
    let model = make_toy_7sa_sfr(axial, 0.0)?;
    let pipeline = SfrPipeline::new(model, make_minimal_bundle()?);
    let region_xs = make_sfr_region_xs()?;
    let cfg = SfrEigenConfig {
        mode: TransportMode::TransportSp3,
        k_tol: 1.0e-11,
        flux_tol: 1.0e-10,
        max_outer: 200,
        solve_adjoint: false,
        ..SfrEigenConfig::default()
    };

    let pts =
        pipeline.sweep_rod_scurve("center_rod", &[0.0, 0.5, 1.0], &region_xs, &cfg)?;
    assert_eq!(pts.len(), 3);
    assert!(pts[0].delta_rho_pcm.abs() < 1.0e-12);
    assert!(pts[0].keff > pts[1].keff && pts[1].keff > pts[2].keff);
    assert!(pts[1].delta_rho_pcm < 0.0 && pts[2].delta_rho_pcm < pts[1].delta_rho_pcm);
    Ok(())
}
