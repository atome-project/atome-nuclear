// SPDX-License-Identifier: MIT

//! Integration tests for `atome-data` exercising CSR/BSR validation and `cuSPARSE` exports,
//! hexagonal `CoreMap` 120-degree sector extraction, `NuclearDataBundle` construction, and
//! state-indexed `MacroXsField` round-trips through the public API.

use std::sync::Arc;

use atome_data::{
    AssemblyEntry, AssemblyZone, Bsr2x2MatrixF64, COV_MT_ELASTIC, COV_MT_INELASTIC,
    ControlRodBank, CoreMap, CovarianceReactionTag, CsrMatrixF64, DataError,
    DecayBranching, DecayHeatMetadata, EscapeXsMetadata, FissionYields, MacroXsField,
    MacroXsState, Manifest, NuclearDataBundle, NuclideCovariance, NuclideData,
    TransmutationBranching, canonical_sector120_coord,
    encode_strictly_ascending_f64_keys, f64_order_key, find_bracket_f64,
};

// - functions section                                                                - //

fn synthetic_hex7_map() -> CoreMap {
    let coords = [
        (
            0,
            0,
            AssemblyZone::MainControlRod,
            ControlRodBank::ScpInner,
            7,
        ),
        (1, 0, AssemblyZone::InnerCoreMox, ControlRodBank::None, 0),
        (1, -1, AssemblyZone::InnerCoreMox, ControlRodBank::None, 0),
        (0, -1, AssemblyZone::InnerCoreMox, ControlRodBank::None, 0),
        (-1, 0, AssemblyZone::InnerCoreMox, ControlRodBank::None, 0),
        (-1, 1, AssemblyZone::InnerCoreMox, ControlRodBank::None, 0),
        (0, 1, AssemblyZone::InnerCoreMox, ControlRodBank::None, 0),
    ];
    let assemblies = coords
        .iter()
        .enumerate()
        .map(
            |(index, &(q, r, zone, cr_bank, orifice_zone))| AssemblyEntry {
                index,
                q,
                r,
                ring: usize::from(q != 0 || r != 0),
                zone,
                region_id: zone.default_region_id().to_string(),
                orifice_zone,
                cr_bank,
                n_pins: zone.default_pin_count(),
            },
        )
        .collect();
    CoreMap {
        name: "Integration-Hex-7".to_string(),
        outer_ring: 1,
        pitch_cold_cm: 15.0,
        sector_120: false,
        assemblies,
    }
}

fn minimal_manifest(energy_bounds_ev: Vec<f64>) -> Manifest {
    Manifest {
        schema_version: "2.0.0".to_string(),
        library_id: "DATA-INT-2G".to_string(),
        sha256_provenance: "0".repeat(64),
        bundle_sha256: "0".repeat(64),
        njoy_version: "none".to_string(),
        openmc_version: "none".to_string(),
        hdf5_version: "none".to_string(),
        energy_bounds_ev,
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
        region_ids: vec!["core".to_string()],
        rx_names: ["total", "absorption", "fission", "n2n"]
            .into_iter()
            .map(str::to_string)
            .collect(),
        rx_ss_names: vec!["absorption".to_string()],
        nuclide_zais: vec![922_350],
    }
}

fn minimal_nuclide() -> NuclideData {
    let s0 = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 3],
        indices: vec![0, 0, 1],
        values: vec![6.5, 0.5, 6.0],
    };
    NuclideData {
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
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[test]
fn csr_and_bsr2x2_validate_transpose_and_cusparse_export() -> Result<(), DataError> {
    let csr = CsrMatrixF64 {
        n_rows: 2,
        n_cols: 2,
        indptr: vec![0, 1, 3],
        indices: vec![0, 0, 1],
        values: vec![0.15, 0.03, 0.25],
    };
    csr.validate("csr")?;
    let csr_t = csr.transpose()?;
    assert!((csr_t.entry(0, 1) - 0.03).abs() < 1.0e-15);
    assert!(csr_t.entry(1, 0).abs() < 1.0e-15);
    let cu_csr = csr.to_cusparse_i32()?;
    assert_eq!((cu_csr.n_rows, cu_csr.n_cols), (2, 2));
    assert_eq!(cu_csr.row_ptr, vec![0, 1, 3]);

    let bad_indptr = CsrMatrixF64 {
        indptr: vec![0, 2, 1],
        ..csr.clone()
    };
    assert!(matches!(
        bad_indptr.validate("bad_indptr"),
        Err(DataError::InvalidMatrix(_))
    ));
    let nan_csr = CsrMatrixF64 {
        values: vec![0.15, f64::NAN, 0.25],
        ..csr
    };
    assert!(matches!(
        nan_csr.validate("nan_csr"),
        Err(DataError::InvalidMatrix(_))
    ));

    let bsr = Bsr2x2MatrixF64 {
        n_cells: 2,
        indptr: vec![0, 2, 4],
        indices: vec![0, 1, 0, 1],
        blocks: vec![
            [4.0, 0.5, 0.5, 3.0],
            [-0.2, 0.0, 0.0, -0.1],
            [-0.2, 0.0, 0.0, -0.1],
            [4.0, 0.5, 0.5, 3.0],
        ],
    };
    bsr.validate("bsr")?;
    let cu_bsr = bsr.to_cusparse_i32()?;
    assert_eq!((cu_bsr.n_blocks, cu_bsr.nnz_blocks), (2, 4));
    let bsr_t = bsr.transpose()?;
    assert_eq!(bsr_t, bsr);

    let axis = [1.0, 2.0, 5.0, 10.0];
    let keys = encode_strictly_ascending_f64_keys(&axis, "axis")?;
    assert_eq!(find_bracket_f64(&axis, &keys, 3.5)?, (1, 2));
    assert!(encode_strictly_ascending_f64_keys(&[2.0, 1.0], "desc").is_err());
    Ok(())
}

#[test]
fn core_map_validate_sector120_and_error_cases() -> Result<(), DataError> {
    let map = synthetic_hex7_map();
    let inv = map.validate()?;
    assert_eq!(inv.n_total, 7);
    assert_eq!(inv.total_fuel_and_blanket_pins(), 6 * 271);

    let sector = map.to_sector_120()?;
    assert!(sector.sector_120);
    assert_eq!(sector.assemblies.len(), 3);
    assert_eq!(
        canonical_sector120_coord(1, 0),
        canonical_sector120_coord(-1, 1)
    );

    let bad_pitch = CoreMap {
        pitch_cold_cm: 0.0,
        ..map.clone()
    };
    assert!(matches!(
        bad_pitch.validate(),
        Err(DataError::InvalidCoreMap(_))
    ));

    let mut dup = map;
    dup.assemblies[2].q = dup.assemblies[1].q;
    dup.assemblies[2].r = dup.assemblies[1].r;
    assert!(matches!(dup.validate(), Err(DataError::InvalidCoreMap(_))));
    Ok(())
}

#[test]
fn nuclear_data_bundle_and_macro_xs_field_public_roundtrip() -> Result<(), DataError> {
    let escape = EscapeXsMetadata {
        bell_factor: 1.2,
        mean_chord_cm: vec![1.0],
        dancoff: vec![0.2; 2],
        sigma_e_cm_inv: vec![0.8; 2],
    };
    let bundle = NuclearDataBundle::try_new(
        minimal_manifest(vec![1.0e7, 1.0e5, 1.0e-5]),
        vec![1.0e-9, 1.0e-7],
        escape.clone(),
        DecayHeatMetadata::ans51_default_23(),
        None,
        vec![minimal_nuclide()],
    )?;
    assert_eq!(bundle.manifest().num_groups, 2);
    assert!(bundle.nuclide_by_zai(922_350).is_some());
    assert!(bundle.nuclide_by_zai(942_390).is_none());

    let bad_bundle = NuclearDataBundle::try_new(
        minimal_manifest(vec![1.0e-5, 1.0e5, 1.0e7]),
        vec![1.0e-9, 1.0e-7],
        escape,
        DecayHeatMetadata::ans51_default_23(),
        None,
        vec![minimal_nuclide()],
    );
    assert!(bad_bundle.is_err());

    let s0 = MacroXsState::zeros(2, 1);
    let mut s1 = MacroXsState::zeros(2, 1);
    s1.sig_t = vec![0.2, 0.3];
    let xs = MacroXsField::from_states(vec![0, 1, 0, 1], 2, 1, &[s0, s1])?;
    xs.validate_shapes()?;
    assert_eq!(xs.n_states(), 2);
    assert_eq!(xs.n_cells, 4);
    assert!((xs.sig_t(1, 0) - 0.2).abs() < 1.0e-15);
    assert!(xs.sig_t(0, 0).abs() < 1.0e-15);
    Ok(())
}

#[test]
fn schema_210_and_300_upscatter_and_separate_covariance_tags() -> Result<(), DataError> {
    let escape = EscapeXsMetadata {
        bell_factor: 1.2,
        mean_chord_cm: vec![1.0],
        dancoff: vec![0.2; 2],
        sigma_e_cm_inv: vec![0.8; 2],
    };

    for schema in ["2.1.0", "3.0.0"] {
        let mut manifest = minimal_manifest(vec![1.0e7, 1.0e5, 1.0e-5]);
        manifest.schema_version = schema.to_string();
        manifest.legendre_order_max = 1;
        manifest.allow_upscatter = true;

        let mut nuc = minimal_nuclide();
        // g0 diag = 10 - 3 = 7.0; g1 diag = 12 - 6 - 0.5 = 5.5, P0 upscatter (1->0) = 0.5.
        nuc.scatter_l = vec![
            CsrMatrixF64 {
                n_rows: 2,
                n_cols: 2,
                indptr: vec![0, 2, 3],
                indices: vec![0, 1, 1],
                values: vec![7.0, 0.5, 5.5],
            },
            CsrMatrixF64 {
                n_rows: 2,
                n_cols: 2,
                indptr: vec![0, 2, 3],
                indices: vec![0, 1, 1],
                values: vec![0.3, -0.1, 0.2],
            },
        ];

        let mut rel_cov = vec![0.0_f64; 16];
        let mut factor = vec![0.0_f64; 16];
        for (i, s) in [0.02_f64, 0.04, 0.06, 0.08].into_iter().enumerate() {
            rel_cov[i * 4 + i] = s * s;
            factor[i * 4 + i] = s;
        }
        let cov = NuclideCovariance {
            zai: 922_350,
            reactions: vec![COV_MT_ELASTIC, COV_MT_INELASTIC],
            n_groups: 2,
            rel_cov,
            factor,
            clip_frobenius_rel: 0.0,
        };

        let bundle = NuclearDataBundle::try_new(
            manifest.clone(),
            vec![1.0e-9, 1.0e-7],
            escape.clone(),
            DecayHeatMetadata::ans51_default_23(),
            None,
            vec![nuc.clone()],
        )?
        .with_covariances(vec![cov])?;

        assert!(bundle.manifest().supports_covariances());
        assert!(bundle.manifest().supports_thermal_upscatter_schema());
        assert!(bundle.has_upscatter_entries());
        let stored_cov = &bundle.covariances()[0];
        assert!(stored_cov.has_separate_elastic_inelastic());
        assert_eq!(
            stored_cov.reaction_tags(),
            vec![
                CovarianceReactionTag::Elastic,
                CovarianceReactionTag::Inelastic
            ]
        );
        let el_std = stored_cov
            .reaction_group_rel_std(COV_MT_ELASTIC)
            .ok_or_else(|| DataError::InvalidBundle("missing MT=2 std".to_string()))?;
        assert!((el_std[0] - 0.02).abs() < 1.0e-12);
        let inel_blk = stored_cov
            .reaction_block_rel_cov(COV_MT_INELASTIC)
            .ok_or_else(|| DataError::InvalidBundle("missing MT=4 block".to_string()))?;
        assert!((inel_blk[3] - 0.0064).abs() < 1.0e-12);

        // Negative P0 upscatter rejected on 2.1.0 and 3.0.0.
        let mut neg_nuc = nuc.clone();
        neg_nuc.scatter_l[0].values = vec![7.0, -0.2, 6.2];
        assert!(matches!(
            NuclearDataBundle::try_new(
                manifest.clone(),
                vec![1.0e-9, 1.0e-7],
                escape.clone(),
                DecayHeatMetadata::ans51_default_23(),
                None,
                vec![neg_nuc],
            ),
            Err(DataError::InvalidBundle(_))
        ));

        // allow_upscatter = false rejects nonzero upscatter.
        let mut dis_manifest = manifest;
        dis_manifest.allow_upscatter = false;
        assert!(matches!(
            NuclearDataBundle::try_new(
                dis_manifest,
                vec![1.0e-9, 1.0e-7],
                escape.clone(),
                DecayHeatMetadata::ans51_default_23(),
                None,
                vec![nuc],
            ),
            Err(DataError::InvalidBundle(_))
        ));
    }

    // Unsupported schema 4.0.0 rejected.
    let mut bad_manifest = minimal_manifest(vec![1.0e7, 1.0e5, 1.0e-5]);
    bad_manifest.schema_version = "4.0.0".to_string();
    assert!(matches!(
        NuclearDataBundle::try_new(
            bad_manifest,
            vec![1.0e-9, 1.0e-7],
            escape,
            DecayHeatMetadata::ans51_default_23(),
            None,
            vec![minimal_nuclide()],
        ),
        Err(DataError::InvalidBundle(_))
    ));
    Ok(())
}
