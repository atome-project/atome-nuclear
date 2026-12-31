// SPDX-License-Identifier: MIT

//! Integration tests for `atome-io` exercising canonical core-map round-trips,
//! manifest normalization and fail-closed validation, and SHA-256-sealed CPU-oracle
//! directory verification.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use atome_data::{
    AssemblyEntry, AssemblyZone, COV_MT_ELASTIC, COV_MT_INELASTIC, ControlRodBank,
    CoreMap, CovarianceReactionTag,
};
use atome_io::oracle::{
    CpuOracleArtifacts, Cram16OracleSuiteJson, FullCoreOracleSuiteJson,
    SpmvOracleSuiteJson, SubchannelOracleSuiteJson, read_cpu_oracle_dir,
    write_cpu_oracle_dir,
};
use atome_io::{
    IoError, MAX_MANIFEST_BYTES, core_map_json_string, load_bundle, load_core_map,
    parse_core_map_bytes, parse_manifest_bytes, write_core_map_json,
};

// - functions section                                                                - //

fn unique_temp_dir(prefix: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()))
}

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

fn minimal_oracle_artifacts() -> CpuOracleArtifacts {
    CpuOracleArtifacts {
        manifest_generator: "integration-test".to_owned(),
        host_hardware: "test-cpu".to_owned(),
        spmv: SpmvOracleSuiteJson {
            suite: "spmv_1g_33g_tri1".to_owned(),
            cases: Vec::new(),
        },
        full_core: FullCoreOracleSuiteJson {
            suite: "full_core_steady_pins".to_owned(),
            n_assemblies: 1,
            n_pins: 1,
            k_eff_conf1: 1.0,
            k_adj_conf1: 1.0,
            adjoint_mismatch_pcm: 0.0,
            beta_eff_pcm: 350.0,
            lambda_gen_s: 4.0e-7,
            sa_powers_w: vec![1.0],
            pin_powers_w: vec![1.0],
            pin_powers_sha256: "00".to_owned(),
            pin_recon_cons_err: 0.0,
            tol_dk_eff: 1.0e-10,
            tol_pin_rel: 1.0e-8,
            mesh_subdivision: "hex1".to_owned(),
            cells_per_hex: 1,
            n_axial: 1,
            n_cells: 1,
            n_groups: 2,
            library_id: "test".to_owned(),
            core_map_sha256: "00".to_owned(),
        },
        cram16: Cram16OracleSuiteJson {
            suite: "cram16_batched_64zones".to_owned(),
            order: 16,
            form: "IPF".to_owned(),
            n_zones: 0,
            max_closed_chain_atom_err: 0.0,
            tol_rel_diff: 1.0e-12,
            zones: Vec::new(),
        },
        subchannel_slot: SubchannelOracleSuiteJson {
            suite: "m8a_subchannel_slot".to_owned(),
            n_pins_bundle: 271,
            n_subchannels: 546,
            n_axial: 1,
            mdot_kg_s: 42.7,
            total_power_w: 1.0,
            pin_tilt_slope: 0.2,
            graph_csr_sha256: "00".to_owned(),
            delta_p_pa: 1.0,
            flow_split_x: [1.0, 1.0, 1.0],
            eps_1_star: 0.02,
            c_1l: 0.1,
            kappa_s: 1.3,
            mdot_sub_kg_s: vec![42.7],
            t_na_sub_out_k: vec![700.0],
            t_fuel_avg_k: vec![1000.0],
            t_fuel_max_k: vec![1200.0],
            t_clad_in_k: vec![720.0],
            t_clad_out_k: vec![710.0],
            t_na_k: vec![700.0],
            t_fuel_max_pin_k: vec![1200.0],
            t_clad_in_max_pin_k: vec![720.0],
            intra_bundle_dt_out_k: 0.0,
            energy_balance_rel_err: 0.0,
            subchannel_546_status: "verified_m8a_546_subchannel".to_owned(),
            tol_temp_k: 1.0e-8,
        },
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[test]
fn core_map_json_file_and_bytes_roundtrip() -> Result<(), Box<dyn std::error::Error>> {
    let dir = unique_temp_dir("atome_io_int_core_map");
    fs::create_dir_all(&dir)?;
    let path = dir.join("hex7.json");

    let map = synthetic_hex7_map();
    let json = core_map_json_string(&map)?;
    let parsed_bytes = parse_core_map_bytes(json.as_bytes())?;
    assert_eq!(parsed_bytes, map);

    write_core_map_json(&path, &map)?;
    let loaded = load_core_map(&path)?;
    assert_eq!(loaded, map);
    assert_eq!(loaded.validate()?.total_fuel_and_blanket_pins(), 6 * 271);

    let tampered = json.replace("\"1.5.0\"", "\"9.9.9\"");
    let tampered_path = dir.join("hex7_bad.json");
    fs::write(&tampered_path, tampered)?;
    assert!(matches!(
        load_core_map(&tampered_path),
        Err(IoError::InvalidInput(_))
    ));

    fs::remove_dir_all(&dir)?;
    Ok(())
}

#[test]
fn parse_manifest_bytes_normalizes_reversed_sigma0_and_rejects_bad_input()
-> Result<(), Box<dyn std::error::Error>> {
    let raw = r#"{
        "schema_version": "2.0.0",
        "library_id": "INT-TEST-2G",
        "sha256_provenance": "0000000000000000000000000000000000000000000000000000000000000000",
        "bundle_sha256": "0000000000000000000000000000000000000000000000000000000000000000",
        "njoy_version": "none",
        "openmc_version": "none",
        "hdf5_version": "none",
        "energy_bounds_ev": [1.0e7, 1.0e5, 1.0e-5],
        "num_groups": 2,
        "delayed_group_count": 1,
        "delayed_lambda_s_inv": [0.08],
        "legendre_order_max": 0,
        "allow_upscatter": false,
        "temperature_grid_k": [600.0, 900.0],
        "sigma0_grid_b": [1.0e10, 1.0],
        "region_ids": ["core"],
        "rx_names": ["total", "absorption", "fission", "n2n"],
        "rx_ss_names": ["absorption"],
        "nuclide_zais": [922350]
    }"#;

    let manifest = parse_manifest_bytes(raw.as_bytes())?;
    assert!(manifest.sigma0_was_reversed);
    assert_eq!(manifest.sigma0_grid_b_asc, vec![1.0, 1.0e10]);
    assert!(manifest.ln_sigma0_grid_asc[0] < manifest.ln_sigma0_grid_asc[1]);

    assert!(parse_manifest_bytes(b"").is_err());
    assert!(parse_manifest_bytes(b"{not json").is_err());
    let oversized = vec![b' '; MAX_MANIFEST_BYTES + 1];
    assert!(matches!(
        parse_manifest_bytes(&oversized),
        Err(IoError::InvalidInput(_))
    ));
    Ok(())
}

#[test]
fn cpu_oracle_dir_write_read_and_tamper_detection()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = unique_temp_dir("atome_io_int_oracle");
    let artifacts = minimal_oracle_artifacts();

    let manifest_path = write_cpu_oracle_dir(&dir, &artifacts)?;
    assert!(manifest_path.is_file());

    let loaded = read_cpu_oracle_dir(&dir)?;
    assert_eq!(loaded.manifest.schema_version, "1.0.0");
    assert_eq!(loaded.spmv.suite, "spmv_1g_33g_tri1");
    assert_eq!(loaded.full_core.suite, "full_core_steady_pins");
    assert_eq!(loaded.cram16.suite, "cram16_batched_64zones");
    assert_eq!(loaded.subchannel_slot.suite, "m8a_subchannel_slot");

    fs::write(dir.join("spmv_1g_33g_tri1.json"), b"{\"tampered\":true}")?;
    assert!(matches!(
        read_cpu_oracle_dir(&dir),
        Err(IoError::Integrity(_))
    ));

    fs::remove_dir_all(&dir)?;
    Ok(())
}

/// Appends one typed binary dataset into `h5_path` using `h5import` (zero unsafe FFI).
fn h5import_append(
    scratch: &Path,
    h5_path: &Path,
    dataset_path: &str,
    class: &str,
    bits: usize,
    dims: &[usize],
    bytes: &[u8],
) -> Result<(), Box<dyn std::error::Error>> {
    let key = dataset_path.trim_start_matches('/').replace('/', "_");
    let data_file = scratch.join(format!("{key}.bin"));
    let cfg_file = scratch.join(format!("{key}.cfg"));
    fs::write(&data_file, bytes)?;
    let dims_str = dims
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(" ");
    let cfg = format!(
        "PATH {dataset_path}\n\
         INPUT-CLASS {class}\n\
         INPUT-SIZE {bits}\n\
         RANK {}\n\
         DIMENSION-SIZES {dims_str}\n\
         OUTPUT-CLASS {class}\n\
         OUTPUT-SIZE {bits}\n",
        dims.len()
    );
    fs::write(&cfg_file, cfg)?;
    let status = Command::new("h5import")
        .arg(&data_file)
        .arg("-c")
        .arg(&cfg_file)
        .arg("-o")
        .arg(h5_path)
        .status()?;
    if !status.success() {
        return Err(format!("h5import failed for {dataset_path}").into());
    }
    Ok(())
}

fn f64_slice_ne_bytes(vals: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

fn u32_slice_ne_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

fn write_h5_f64(
    scratch: &Path,
    h5_path: &Path,
    dataset_path: &str,
    dims: &[usize],
    vals: &[f64],
) -> Result<(), Box<dyn std::error::Error>> {
    h5import_append(
        scratch,
        h5_path,
        dataset_path,
        "FP",
        64,
        dims,
        &f64_slice_ne_bytes(vals),
    )
}

fn write_h5_u32(
    scratch: &Path,
    h5_path: &Path,
    dataset_path: &str,
    dims: &[usize],
    vals: &[u32],
) -> Result<(), Box<dyn std::error::Error>> {
    h5import_append(
        scratch,
        h5_path,
        dataset_path,
        "UIN",
        32,
        dims,
        &u32_slice_ne_bytes(vals),
    )
}

fn write_h5_metadata(
    scratch: &Path,
    h5_path: &Path,
) -> Result<(), Box<dyn std::error::Error>> {
    write_h5_f64(
        scratch,
        h5_path,
        "/metadata/inv_velocity_s_per_cm",
        &[1, 2],
        &[1.0e-9, 1.0e-7],
    )?;
    write_h5_f64(
        scratch,
        h5_path,
        "/metadata/escape_xs/bell_factor",
        &[1],
        &[1.2],
    )?;
    write_h5_f64(
        scratch,
        h5_path,
        "/metadata/escape_xs/mean_chord_cm",
        &[1],
        &[1.0],
    )?;
    write_h5_f64(
        scratch,
        h5_path,
        "/metadata/escape_xs/dancoff",
        &[1, 2],
        &[0.2, 0.2],
    )?;
    write_h5_f64(
        scratch,
        h5_path,
        "/metadata/escape_xs/sigma_e_cm_inv",
        &[1, 2],
        &[0.8, 0.8],
    )?;
    write_h5_f64(
        scratch,
        h5_path,
        "/metadata/decay_heat_ans51/alpha_h",
        &[1],
        &[1.0],
    )?;
    write_h5_f64(
        scratch,
        h5_path,
        "/metadata/decay_heat_ans51/lambda_h_s_inv",
        &[1],
        &[0.01],
    )
}

fn write_h5_nuclide(
    scratch: &Path,
    h5_path: &Path,
    p0_upscatter: f64,
    p1_upscatter: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    let p = "/nuclides/92_235_0";
    write_h5_u32(
        scratch,
        h5_path,
        &format!("{p}/scalars/zai"),
        &[1],
        &[922_350],
    )?;
    for (name, val) in [
        ("atomic_mass_amu", 235.0439),
        ("decay_lambda_s_inv", 0.0),
        ("lambda_sf_s_inv", 0.0),
        ("kappa_prompt_ev", 1.93e8),
        ("kappa_decay_ev", 1.0e7),
        ("kappa_capture_ev", 6.5e6),
    ] {
        write_h5_f64(
            scratch,
            h5_path,
            &format!("{p}/scalars/{name}"),
            &[1],
            &[val],
        )?;
    }
    write_h5_f64(
        scratch,
        h5_path,
        &format!("{p}/sigma_inf"),
        &[4, 2],
        &[10.0, 12.0, 3.0, 6.0, 2.0, 4.0, 0.0, 0.0],
    )?;
    write_h5_f64(
        scratch,
        h5_path,
        &format!("{p}/f_factors"),
        &[1, 2, 2, 2],
        &[1.0; 8],
    )?;
    for (l, vals) in [
        (0, [7.0, p0_upscatter, 6.0 - p0_upscatter]),
        (1, [0.3, p1_upscatter, 0.2]),
    ] {
        write_h5_u32(
            scratch,
            h5_path,
            &format!("{p}/scatter_l{l}/indptr"),
            &[3],
            &[0, 2, 3],
        )?;
        write_h5_u32(
            scratch,
            h5_path,
            &format!("{p}/scatter_l{l}/indices"),
            &[3],
            &[0, 1, 1],
        )?;
        write_h5_f64(
            scratch,
            h5_path,
            &format!("{p}/scatter_l{l}/values"),
            &[3],
            &vals,
        )?;
    }
    write_h5_f64(
        scratch,
        h5_path,
        &format!("{p}/fission_spectra/chi_prompt"),
        &[2],
        &[1.0, 0.0],
    )?;
    write_h5_f64(
        scratch,
        h5_path,
        &format!("{p}/fission_spectra/chi_delayed"),
        &[1, 2],
        &[1.0, 0.0],
    )?;
    write_h5_f64(
        scratch,
        h5_path,
        &format!("{p}/fission_spectra/nu_prompt"),
        &[2],
        &[2.5, 2.4],
    )?;
    write_h5_f64(
        scratch,
        h5_path,
        &format!("{p}/fission_spectra/nu_delayed"),
        &[1, 2],
        &[0.015, 0.015],
    )
}

fn write_synthetic_h5_bundle(
    scratch: &Path,
    h5_path: &Path,
    cov_reactions: &[u32],
    p0_upscatter: f64,
    p1_upscatter: f64,
) -> Result<(), Box<dyn std::error::Error>> {
    write_h5_metadata(scratch, h5_path)?;
    write_h5_nuclide(scratch, h5_path, p0_upscatter, p1_upscatter)?;

    let cp = "/uq/covariances/92_235_0";
    let n = cov_reactions.len() * 2;
    let mut rel_cov = vec![0.0_f64; n * n];
    let mut factor = vec![0.0_f64; n * n];
    for i in 0..n {
        let s = 0.02 * f64::from(u32::try_from(i + 1)?);
        rel_cov[i * n + i] = s * s;
        factor[i * n + i] = s;
    }
    write_h5_u32(scratch, h5_path, &format!("{cp}/zai"), &[1], &[922_350])?;
    write_h5_u32(
        scratch,
        h5_path,
        &format!("{cp}/reactions"),
        &[cov_reactions.len()],
        cov_reactions,
    )?;
    write_h5_f64(
        scratch,
        h5_path,
        &format!("{cp}/rel_cov"),
        &[n, n],
        &rel_cov,
    )?;
    write_h5_f64(scratch, h5_path, &format!("{cp}/factor"), &[n, n], &factor)?;
    write_h5_f64(
        scratch,
        h5_path,
        &format!("{cp}/clip_frobenius_rel"),
        &[1],
        &[0.0],
    )
}

fn manifest_json_for_bundle(schema: &str, h5_sha: &str, allow_upscatter: bool) -> String {
    format!(
        r#"{{
            "schema_version": "{schema}",
            "library_id": "INT-H5-2G",
            "sha256_provenance": "0000000000000000000000000000000000000000000000000000000000000000",
            "bundle_sha256": "{h5_sha}",
            "njoy_version": "none",
            "openmc_version": "none",
            "hdf5_version": "none",
            "energy_bounds_ev": [1.0e7, 1.0e5, 1.0e-5],
            "num_groups": 2,
            "delayed_group_count": 1,
            "delayed_lambda_s_inv": [0.08],
            "legendre_order_max": 1,
            "allow_upscatter": {allow_upscatter},
            "temperature_grid_k": [600.0, 900.0],
            "sigma0_grid_b": [1.0, 1.0e10],
            "region_ids": ["core"],
            "rx_names": ["total", "absorption", "fission", "n2n"],
            "rx_ss_names": ["absorption"],
            "nuclide_zais": [922350],
            "uq_covariance_zais": [922350]
        }}"#
    )
}

#[test]
fn load_bundle_roundtrip_schema_210_300_upscatter_and_separate_covariances()
-> Result<(), Box<dyn std::error::Error>> {
    let dir = unique_temp_dir("atome_io_int_h5_210_300");
    let scratch = dir.join("scratch");
    let bundle_dir = dir.join("bundle");
    fs::create_dir_all(&scratch)?;
    fs::create_dir_all(&bundle_dir)?;

    let h5_path = bundle_dir.join("bundle.h5");
    write_synthetic_h5_bundle(
        &scratch,
        &h5_path,
        &[COV_MT_ELASTIC, COV_MT_INELASTIC],
        0.4,
        -0.12,
    )?;
    let h5_sha = atome_io::oracle::sha256_hex_bytes(&fs::read(&h5_path)?);

    for schema in ["2.1.0", "3.0.0"] {
        fs::write(
            bundle_dir.join("manifest.json"),
            manifest_json_for_bundle(schema, &h5_sha, true),
        )?;
        let bundle = load_bundle(&bundle_dir)?;
        assert_eq!(bundle.manifest().schema_version, schema);
        assert!(bundle.manifest().supports_covariances());
        assert!(bundle.manifest().supports_thermal_upscatter_schema());
        assert!(bundle.has_upscatter_entries());
        assert_eq!(bundle.covariances().len(), 1);
        let cov = &bundle.covariances()[0];
        assert!(cov.has_separate_elastic_inelastic());
        assert_eq!(
            cov.reaction_tags(),
            vec![
                CovarianceReactionTag::Elastic,
                CovarianceReactionTag::Inelastic
            ]
        );
        let el_std = cov
            .reaction_group_rel_std(COV_MT_ELASTIC)
            .ok_or("missing elastic std")?;
        assert!((el_std[0] - 0.02).abs() < 1.0e-12);
        assert!((el_std[1] - 0.04).abs() < 1.0e-12);
        let inel_blk = cov
            .reaction_block_rel_cov(COV_MT_INELASTIC)
            .ok_or("missing inelastic block")?;
        assert!((inel_blk[0] - 0.0036).abs() < 1.0e-12);
        assert!((inel_blk[3] - 0.0064).abs() < 1.0e-12);

        // allow_upscatter = false fails closed on the same HDF5 bundle.
        fs::write(
            bundle_dir.join("manifest.json"),
            manifest_json_for_bundle(schema, &h5_sha, false),
        )?;
        assert!(load_bundle(&bundle_dir).is_err());
    }

    // Legacy 1.5.0 with uq_covariance_zais and unsupported 4.0.0 rejected.
    fs::write(
        bundle_dir.join("manifest.json"),
        manifest_json_for_bundle("1.5.0", &h5_sha, true),
    )?;
    assert!(matches!(
        load_bundle(&bundle_dir),
        Err(IoError::InvalidInput(_))
    ));
    fs::write(
        bundle_dir.join("manifest.json"),
        manifest_json_for_bundle("4.0.0", &h5_sha, true),
    )?;
    assert!(matches!(
        load_bundle(&bundle_dir),
        Err(IoError::InvalidInput(_))
    ));

    // MT == 0 in HDF5 covariance reactions rejected by NuclideCovariance::validate.
    let bad_dir = dir.join("bundle_mt0");
    fs::create_dir_all(&bad_dir)?;
    let bad_h5 = bad_dir.join("bundle.h5");
    let bad_scratch = dir.join("scratch_mt0");
    fs::create_dir_all(&bad_scratch)?;
    write_synthetic_h5_bundle(&bad_scratch, &bad_h5, &[0, COV_MT_INELASTIC], 0.4, -0.12)?;
    let bad_sha = atome_io::oracle::sha256_hex_bytes(&fs::read(&bad_h5)?);
    fs::write(
        bad_dir.join("manifest.json"),
        manifest_json_for_bundle("2.1.0", &bad_sha, true),
    )?;
    assert!(load_bundle(&bad_dir).is_err());

    fs::remove_dir_all(&dir)?;
    Ok(())
}
