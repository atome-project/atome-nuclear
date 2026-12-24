// SPDX-License-Identifier: MIT

//! Integration tests for `atome-io` exercising canonical core-map round-trips,
//! manifest normalization and fail-closed validation, and SHA-256-sealed CPU-oracle
//! directory verification.

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use atome_data::{AssemblyEntry, AssemblyZone, ControlRodBank, CoreMap};
use atome_io::oracle::{
    CpuOracleArtifacts, Cram16OracleSuiteJson, FullCoreOracleSuiteJson,
    SpmvOracleSuiteJson, SubchannelOracleSuiteJson, read_cpu_oracle_dir,
    write_cpu_oracle_dir,
};
use atome_io::{
    IoError, MAX_MANIFEST_BYTES, core_map_json_string, load_core_map,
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
