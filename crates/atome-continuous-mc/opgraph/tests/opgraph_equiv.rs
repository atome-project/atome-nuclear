// SPDX-License-Identifier: MIT
//! Integration tests compiling all 6 live `crates/atome-mc-cuda/kernels/*.cu`
//! kernels against `opgraph/cpp/expr_dag.h` (`-ffp-contract=off -Wall -Wextra -Werror`)
//! and asserting exact structural `ExprDag`, branch-trace, metadata, CTA-schedule,
//! and 100% mutation-kill equivalence against Rust mirrors.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "integration tests assert compilation, DAG identity, and mutation kills"
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

use atome_continuous_mc_opgraph::{
    K_SPLITMIX_GOLDEN, K_SURFACE_EPS, K_TWO_PI, Real64, advance_track_mirror,
    branch_trace, collision_mirror, compact_queue_mirror, reduce_tallies_mirror,
    splitmix64_next_f64_origin, surface_cross_mirror, with_fresh_arena,
    xs_lookup_hashed_mirror, xs_lookup_mirror,
};

// - harness compilation section                                                      - //

/// Returns modification time of `path` if readable.
fn file_mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).ok()?.modified().ok()
}

/// Returns `true` when `bin` is at least as new as harness C++ headers and `.cu` files.
fn harness_is_fresh(bin: &Path, srcs: &[&Path], kernels: &Path) -> bool {
    let Some(bin_mtime) = file_mtime(bin) else {
        return false;
    };
    for src in srcs {
        match file_mtime(src) {
            Some(t) if t <= bin_mtime => {}
            _ => return false,
        }
    }
    let Ok(entries) = std::fs::read_dir(kernels) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("cu") {
            match file_mtime(&p) {
                Some(t) if t <= bin_mtime => {}
                _ => return false,
            }
        }
    }
    true
}

/// Compiles `opgraph/cpp/opgraph_harness.cpp` once per test binary.
fn build_harness() -> PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let kernels = root.join("../kernels");
        let core_kernels = root.join("../../../../atome-mc/crates/atome-mc-cuda/kernels");
        assert!(
            kernels.is_dir(),
            "nuclear CUDA kernels not found at {}",
            kernels.display()
        );
        assert!(
            core_kernels.is_dir(),
            "core CUDA kernels not found at {}",
            core_kernels.display()
        );
        let build_dir = root.join("build");
        std::fs::create_dir_all(&build_dir).expect("create opgraph/build");
        let bin = build_dir.join("opgraph_harness");
        let cpp = root.join("cpp/opgraph_harness.cpp");
        let inc_cpp = root.join("cpp");
        let expr_dag = inc_cpp.join("expr_dag.h");
        let shim = inc_cpp.join("cuda_host_shim.h");
        if harness_is_fresh(&bin, &[&cpp, &expr_dag, &shim], &kernels)
            && harness_is_fresh(&bin, &[&cpp, &expr_dag, &shim], &core_kernels)
        {
            return bin;
        }
        let cxx = std::env::var("CXX").unwrap_or_else(|_| "clang++".to_owned());
        let status = Command::new(&cxx)
            .args([
                "-std=c++20",
                "-O2",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-pthread",
            ])
            .arg("-I")
            .arg(&inc_cpp)
            .arg("-I")
            .arg(&kernels)
            .arg("-I")
            .arg(&core_kernels)
            .arg(&cpp)
            .arg("-o")
            .arg(&bin)
            .status()
            .expect("invoke C++20 compiler");
        assert!(status.success(), "{cxx} compilation failed");
        bin
    })
    .clone()
}

/// Runs `opgraph_harness <subcmd>` once and parses `OUT`/`META`/`MUT`/`TRACE` lines.
fn run_cpp(subcmd: &str) -> BTreeMap<String, String> {
    static CACHE: OnceLock<Mutex<BTreeMap<String, BTreeMap<String, String>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut guard = cache.lock().expect("opgraph cache mutex poisoned");
    if let Some(hit) = guard.get(subcmd) {
        return hit.clone();
    }
    let bin = build_harness();
    let out = Command::new(&bin)
        .arg(subcmd)
        .output()
        .expect("run opgraph_harness");
    assert!(
        out.status.success(),
        "opgraph_harness {subcmd} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).expect("utf8 stdout");
    let mut map = BTreeMap::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("OUT ") {
            let (name, expr) = rest.split_once(' ').expect("OUT line format");
            map.insert(name.to_owned(), expr.to_owned());
        } else if let Some(rest) = line.strip_prefix("MUT ") {
            let (name, val) = rest.split_once('=').expect("MUT line format");
            map.insert(format!("MUT:{name}"), val.to_owned());
        } else if let Some(rest) = line.strip_prefix("META ") {
            let (name, val) = rest.split_once(' ').expect("META line format");
            map.insert(format!("META:{name}"), val.to_owned());
        } else if let Some(rest) = line.strip_prefix("TRACE ") {
            let (name, trace) = rest.split_once(' ').expect("TRACE line format");
            map.insert(format!("TRACE:{name}"), trace.to_owned());
        }
    }
    guard.insert(subcmd.to_owned(), map.clone());
    map
}

// - equivalence tests section                                                        - //

#[test]
fn opgraph_xs_lookup_matches_live_cu() {
    let got = run_cpp("xs_lookup");
    with_fresh_arena(|| {
        let queue_in = [0_u32, 1, 2, 3];
        let grid_vals = [1.0e-5, 1.0e-2, 1.0, 1.0e2, 1.0e4, 2.0e7];
        let union_grid: Vec<Real64> = grid_vals
            .iter()
            .enumerate()
            .map(|(i, &v)| Real64::input(&format!("g_{i}"), v))
            .collect();
        let mut mat_st = Vec::new();
        let mut mat_sa = Vec::new();
        let mut mat_sf = Vec::new();
        for m in 0_u32..2 {
            for g in 0_u32..6 {
                let base = (if m == 0 { 1.5 } else { 2.2 }) + 0.1 * f64::from(g);
                mat_st.push(Real64::input(&format!("st_{m}_{g}"), base));
                mat_sa.push(Real64::input(&format!("sa_{m}_{g}"), base * 0.45));
                mat_sf.push(Real64::input(&format!("sf_{m}_{g}"), base * 0.25));
            }
        }
        let energies = [1.0e-5, 0.35, 350.0, 2.0e7];
        let bank_energy: Vec<Real64> = energies
            .iter()
            .enumerate()
            .map(|(i, &v)| Real64::input(&format!("e_{i}"), v))
            .collect();
        let bank_material = [0_u32, 1, 0, 1];
        let out = xs_lookup_mirror(
            &queue_in,
            &bank_energy,
            &bank_material,
            &union_grid,
            &mat_st,
            &mat_sa,
            &mat_sf,
            2,
        );
        for i in 0..4 {
            assert_eq!(got[&format!("xs_st_{i}")], out.sigma_t[i].sexpr());
            assert_eq!(got[&format!("xs_sa_{i}")], out.sigma_a[i].sexpr());
            assert_eq!(got[&format!("xs_sf_{i}")], out.sigma_f[i].sexpr());
            assert_eq!(got[&format!("xs_t_{i}")], out.t[i].sexpr());
        }
        let meta: Vec<String> = (0..4)
            .map(|i| format!("{}:{}:{}", out.lo[i], out.queue_out[i], out.status[i]))
            .collect();
        assert_eq!(got["META:xs_meta"], meta.join(","));
        assert_eq!(got["TRACE:xs_lookup"], branch_trace());
    });
}

#[test]
fn opgraph_xs_lookup_hashed_matches_live_cu() {
    let got = run_cpp("xs_lookup_hashed");
    with_fresh_arena(|| {
        let queue_in = [0_u32, 1, 2, 3];
        let grid_vals = [1.0e-5, 1.0e-2, 1.0, 1.0e2, 1.0e4, 2.0e7];
        let union_grid: Vec<Real64> = grid_vals
            .iter()
            .enumerate()
            .map(|(i, &v)| Real64::input(&format!("hg_{i}"), v))
            .collect();
        let hash_offsets = [0_u32, 1, 2, 4, 5];
        let ln_min_v = grid_vals[0].ln();
        let ln_max_v = grid_vals[5].ln();
        let inv_dln_v = 4.0 / (ln_max_v - ln_min_v);
        let ln_e_min = Real64::input("ln_e_min", ln_min_v);
        let inv_dln = Real64::input("inv_dln", inv_dln_v);

        let mut mat_st = Vec::new();
        let mut mat_sa = Vec::new();
        let mut mat_sf = Vec::new();
        for m in 0_u32..2 {
            for g in 0_u32..6 {
                let base = (if m == 0 { 1.5 } else { 2.2 }) + 0.1 * f64::from(g);
                mat_st.push(Real64::input(&format!("hst_{m}_{g}"), base));
                mat_sa.push(Real64::input(&format!("hsa_{m}_{g}"), base * 0.45));
                mat_sf.push(Real64::input(&format!("hsf_{m}_{g}"), base * 0.25));
            }
        }
        let energies = [1.0e-5, 0.35, 350.0, 2.0e7];
        let bank_energy: Vec<Real64> = energies
            .iter()
            .enumerate()
            .map(|(i, &v)| Real64::input(&format!("he_{i}"), v))
            .collect();
        let bank_material = [0_u32, 1, 0, 1];
        let out = xs_lookup_hashed_mirror(
            &queue_in,
            &bank_energy,
            &bank_material,
            &union_grid,
            &hash_offsets,
            &mat_st,
            &mat_sa,
            &mat_sf,
            ln_e_min,
            inv_dln,
            4,
            2,
        );
        for i in 0..4 {
            assert_eq!(got[&format!("xsh_st_{i}")], out.sigma_t[i].sexpr());
            assert_eq!(got[&format!("xsh_sa_{i}")], out.sigma_a[i].sexpr());
            assert_eq!(got[&format!("xsh_sf_{i}")], out.sigma_f[i].sexpr());
            assert_eq!(got[&format!("xsh_t_{i}")], out.t[i].sexpr());
        }
        let meta: Vec<String> = (0..4)
            .map(|i| format!("{}:{}:{}", out.lo[i], out.queue_out[i], out.status[i]))
            .collect();
        assert_eq!(got["META:xsh_meta"], meta.join(","));
        assert_eq!(got["TRACE:xs_lookup_hashed"], branch_trace());
    });
}

#[test]
fn opgraph_advance_track_matches_live_cu() {
    let got = run_cpp("advance_track");
    with_fresh_arena(|| {
        let queue_in = [0_u32, 1, 2, 3, 4, 5];
        let st_vals = [1.25, 0.25, 0.0, 0.85, 0.0, 0.50];
        let maj_vals = [0.0, 0.0, 0.0, 0.85, 1.40, 1.00];
        let db_vals = [50.0, 0.01, 3.25, 50.0, 50.0, 1.0e-5];
        let mut bx = Vec::new();
        let mut by = Vec::new();
        let mut bz = Vec::new();
        let mut bu = Vec::new();
        let mut bv = Vec::new();
        let mut bw = Vec::new();
        let mut st = Vec::new();
        let mut maj = Vec::new();
        let mut db = Vec::new();
        for i in 0_u32..6 {
            let idx = usize::try_from(i).unwrap();
            bx.push(Real64::input(&format!("x_{i}"), 0.5 * f64::from(i)));
            by.push(Real64::input(&format!("y_{i}"), -0.25 * f64::from(i)));
            bz.push(Real64::input(&format!("z_{i}"), 0.1 * f64::from(i)));
            bu.push(Real64::input(&format!("u_{i}"), 0.6));
            bv.push(Real64::input(&format!("v_{i}"), 0.8));
            bw.push(Real64::input(&format!("w_{i}"), 0.0));
            st.push(Real64::input(&format!("st_{i}"), st_vals[idx]));
            maj.push(Real64::input(&format!("maj_{i}"), maj_vals[idx]));
            db.push(Real64::input(&format!("db_{i}"), db_vals[idx]));
        }
        let rng_base = [0_u64, 100, 200, 300, 400, 500];
        let rng_stride = [16_u64; 6];
        let rng_ctr = vec![0_u64; 6];
        let zone = [0_u8, 0, 0, 1, 1, 1];
        let out = advance_track_mirror(
            &queue_in,
            bx,
            by,
            bz,
            &bu,
            &bv,
            &bw,
            &rng_base,
            &rng_stride,
            rng_ctr,
            &zone,
            &st,
            &maj,
            &db,
            0x1234_5678_9ABC_DEF0,
        );
        for i in 0..6 {
            assert_eq!(got[&format!("adv_x_{i}")], out.x[i].sexpr());
            assert_eq!(got[&format!("adv_y_{i}")], out.y[i].sexpr());
            assert_eq!(got[&format!("adv_z_{i}")], out.z[i].sexpr());
            assert_eq!(got[&format!("adv_d_{i}")], out.flight_dist[i].sexpr());
        }
        let meta: Vec<String> = (0..6)
            .map(|i| format!("{}:{}:{}", out.route[i], out.rng_ctr[i], out.status[i]))
            .collect();
        assert_eq!(got["META:adv_meta"], meta.join(","));
        assert_eq!(got["TRACE:advance_track"], branch_trace());
    });
}

#[test]
fn opgraph_surface_cross_matches_live_cu() {
    let got = run_cpp("surface_cross");
    with_fresh_arena(|| {
        let queue_in = [0_u32, 1, 2];
        let bx = vec![
            Real64::input("sx_0", 0.0),
            Real64::input("sx_1", 0.5),
            Real64::input("sx_2", 9.0),
        ];
        let by = vec![
            Real64::input("sy_0", 0.5),
            Real64::input("sy_1", 0.5),
            Real64::input("sy_2", 0.5),
        ];
        let bz = vec![
            Real64::input("sz_0", 0.5),
            Real64::input("sz_1", 0.5),
            Real64::input("sz_2", 0.5),
        ];
        let bu = [
            Real64::input("su_0", 1.0),
            Real64::input("su_1", 1.0),
            Real64::input("su_2", 1.0),
        ];
        let bv = [
            Real64::input("sv_0", 0.0),
            Real64::input("sv_1", 0.0),
            Real64::input("sv_2", 0.0),
        ];
        let bw = [
            Real64::input("sw_0", 0.0),
            Real64::input("sw_1", 0.0),
            Real64::input("sw_2", 0.0),
        ];
        let wt = [
            Real64::input("wt_0", 1.0),
            Real64::input("wt_1", 0.75),
            Real64::input("wt_2", 0.5),
        ];
        let hit_dist = [
            Real64::input("hd_0", 0.5),
            Real64::input("hd_1", 2.0),
            Real64::input("hd_2", 3.0),
        ];
        let hit_sense = [1_u8, 0, 1];
        let cxmin = [Real64::input("cxmin_0", 0.0), Real64::input("cxmin_1", 2.0)];
        let cxmax = [Real64::input("cxmax_0", 2.0), Real64::input("cxmax_1", 5.0)];
        let cymin = [Real64::input("cymin_0", 0.0), Real64::input("cymin_1", 0.0)];
        let cymax = [Real64::input("cymax_0", 2.0), Real64::input("cymax_1", 2.0)];
        let czmin = [Real64::input("czmin_0", 0.0), Real64::input("czmin_1", 0.0)];
        let czmax = [Real64::input("czmax_0", 2.0), Real64::input("czmax_1", 2.0)];
        let cmat = [10_u32, 20];
        let out = surface_cross_mirror(
            &queue_in,
            bx,
            by,
            bz,
            &bu,
            &bv,
            &bw,
            &wt,
            vec![99, 99, 99],
            vec![99, 99, 99],
            vec![0, 2, 1],
            &hit_dist,
            &hit_sense,
            &cxmin,
            &cxmax,
            &cymin,
            &cymax,
            &czmin,
            &czmax,
            &cmat,
        );
        for i in 0..3 {
            assert_eq!(got[&format!("sc_x_{i}")], out.x[i].sexpr());
            assert_eq!(got[&format!("sc_y_{i}")], out.y[i].sexpr());
            assert_eq!(got[&format!("sc_z_{i}")], out.z[i].sexpr());
            assert_eq!(got[&format!("sc_cur_{i}")], out.current[i].sexpr());
        }
        let meta: Vec<String> = (0..3)
            .map(|i| {
                format!(
                    "{}:{}:{}:{}:{}:{}",
                    out.cell[i],
                    out.material[i],
                    out.crossings[i],
                    out.route[i],
                    out.leaked[i],
                    out.status[i]
                )
            })
            .collect();
        assert_eq!(got["META:sc_meta"], meta.join(","));
        assert_eq!(got["TRACE:surface_cross"], branch_trace());
    });
}

#[test]
fn opgraph_collision_matches_live_cu() {
    let got = run_cpp("collision");
    with_fresh_arena(|| {
        let queue_in = [0_u32, 1, 2];
        let st_v = [2.0, 1.5, 3.0];
        let sa_v = [2.0, 1.5, 0.0];
        let sf_v = [2.0, 0.0, 0.0];
        let rx_v = [1.2, 0.9, 0.4];
        let mut bu = Vec::new();
        let mut bv = Vec::new();
        let mut bw = Vec::new();
        let mut wt = Vec::new();
        let mut st = Vec::new();
        let mut sa = Vec::new();
        let mut sf = Vec::new();
        let mut rx = Vec::new();
        for i in 0_u32..3 {
            let idx = usize::try_from(i).unwrap();
            bu.push(Real64::input(&format!("cu_{i}"), 1.0));
            bv.push(Real64::input(&format!("cv_{i}"), 0.0));
            bw.push(Real64::input(&format!("cw_{i}"), 0.0));
            wt.push(Real64::input(&format!("cwt_{i}"), 0.8 + 0.1 * f64::from(i)));
            st.push(Real64::input(&format!("cst_{i}"), st_v[idx]));
            sa.push(Real64::input(&format!("csa_{i}"), sa_v[idx]));
            sf.push(Real64::input(&format!("csf_{i}"), sf_v[idx]));
            rx.push(Real64::input(&format!("crx_{i}"), rx_v[idx]));
        }
        let fission_nu = Real64::input("fission_nu", 2.45);
        let out = collision_mirror(
            &queue_in,
            bu,
            bv,
            bw,
            &wt,
            &[10, 20, 30],
            &[16, 16, 16],
            vec![0, 0, 0],
            vec![0, 0, 0],
            &st,
            &sa,
            &sf,
            &rx,
            fission_nu,
            0xCAFE_BABE_0000_0001,
        );
        for i in 0..3 {
            assert_eq!(got[&format!("col_u_{i}")], out.u[i].sexpr());
            assert_eq!(got[&format!("col_v_{i}")], out.v[i].sexpr());
            assert_eq!(got[&format!("col_w_{i}")], out.w[i].sexpr());
            assert_eq!(got[&format!("col_c_{i}")], out.contrib[i].sexpr());
        }
        let meta: Vec<String> = (0..3)
            .map(|i| {
                format!(
                    "{}:{}:{}:{}:{}",
                    out.route[i],
                    out.secondaries[i],
                    out.rng_ctr[i],
                    out.collisions[i],
                    out.status[i]
                )
            })
            .collect();
        assert_eq!(got["META:col_meta"], meta.join(","));
        assert_eq!(got["TRACE:collision"], branch_trace());
    });
}

#[test]
fn opgraph_compact_queue_permuted_matches_live_cu() {
    let got = run_cpp("compact_queue");
    with_fresh_arena(|| {
        let n = 600_u32;
        let queue_in: Vec<u32> = (0..n).map(|i| i * 3 + 1).collect();
        let keep: Vec<u8> = (0..n).map(|i| u8::from(((i * 7 + 3) % 5) < 2)).collect();
        let payload: Vec<Real64> = (0..n)
            .map(|i| Real64::input(&format!("cq_p_{i}"), f64::from(i) * 0.25))
            .collect();
        let out = compact_queue_mirror(&queue_in, &keep);
        let mut acc = Real64::constant(0.0);
        for &q in &out.queue_out {
            let lane = usize::try_from((q - 1) / 3).unwrap();
            acc += payload[lane];
        }
        let first_lane = usize::try_from((out.queue_out[0] - 1) / 3).unwrap();
        let last_lane =
            usize::try_from((*out.queue_out.last().unwrap() - 1) / 3).unwrap();
        assert_eq!(got["cq_sum"], acc.sexpr());
        assert_eq!(got["cq_first"], payload[first_lane].sexpr());
        assert_eq!(got["cq_last"], payload[last_lane].sexpr());
        let expected_meta = format!(
            "kept={},off0={},off256={},off512={},offN={},q0={},qLast={}",
            out.total_kept,
            out.offsets[0],
            out.offsets[256],
            out.offsets[512],
            out.offsets[600],
            out.queue_out[0],
            out.queue_out.last().unwrap()
        );
        assert_eq!(got["META:cq_meta"], expected_meta);
    });
}

#[test]
fn opgraph_reduce_tallies_permuted_matches_live_cu() {
    let got = run_cpp("reduce_tallies");
    with_fresh_arena(|| {
        let n_lanes = 600_usize;
        let n_tallies = 2_usize;
        let mut scratch = Vec::with_capacity(n_tallies * n_lanes);
        for t in 0..n_tallies {
            for i in 0..n_lanes {
                let factor = if t == 0 { 0.01 } else { -0.02 };
                let v = factor * f64::from(u32::try_from((i % 19) + 1).unwrap());
                scratch.push(Real64::input(&format!("rt_{t}_{i}"), v));
            }
        }
        let out = reduce_tallies_mirror(&scratch, n_lanes, n_tallies);
        assert_eq!(got["rt_0"], out[0].sexpr());
        assert_eq!(got["rt_1"], out[1].sexpr());
        assert_eq!(got["META:rt_meta"], "schedules=6,blocks=3,lanes=600");
    });
}

// - mutation kill tests section                                                      - //

/// Verifies 100% mutation-kill rate: 4 foundational C++ ExprDag mutations + 12 distinct
/// live-kernel mutations (2 per `.cu` kernel across all 6 production `.cu` files), each
/// paired with a positive control confirming exact equality before mutation.
#[test]
fn opgraph_100_percent_mutation_kill_all_six_kernels() {
    let mut killed = 0_u32;
    let total_mutations = 16_u32;

    // 1..4: C++ ExprDag non-reassociation, operand-swap, FMA, and signed-zero gates.
    let neg = run_cpp("neg_mutations");
    for key in [
        "MUT:reassoc_diff",
        "MUT:mul_swap_diff",
        "MUT:fma_diff",
        "MUT:signed_zero_diff",
    ] {
        assert_eq!(neg[key], "1", "C++ ExprDag mutation {key} was not killed");
        killed += 1;
    }

    // 5..6: xs_lookup.cu (positive control + swapped mul operands + FMA contraction).
    let xs = run_cpp("xs_lookup");
    with_fresh_arena(|| {
        let g1 = Real64::input("g_1", 1.0e-2);
        let g2 = Real64::input("g_2", 1.0);
        let e1 = Real64::input("e_1", 0.35);
        let st0 = Real64::input("st_1_1", 2.3);
        let st1 = Real64::input("st_1_2", 2.4);
        let t = (e1 - g1) / (g2 - g1);
        let ctrl = st0 + t * (st1 - st0);
        assert_eq!(xs["xs_st_1"], ctrl.sexpr(), "xs_lookup positive control");
        let mut_swap = st0 + (st1 - st0) * t;
        assert_ne!(xs["xs_st_1"], mut_swap.sexpr(), "xs_lookup mul swap killed");
        killed += 1;
        let mut_fma = t.fma(st1 - st0, st0);
        assert_ne!(xs["xs_st_1"], mut_fma.sexpr(), "xs_lookup FMA killed");
        killed += 1;
    });

    // 7..8: advance_track.cu (positive control + swapped dist*u + FMA position update).
    let adv = run_cpp("advance_track");
    with_fresh_arena(|| {
        let x0 = Real64::input("x_0", 0.0);
        let u0 = Real64::input("u_0", 0.6);
        let st0 = Real64::input("st_0", 1.25);
        let origin = 0x1234_5678_9ABC_DEF0_u64;
        let mut ctr = 0_u64;
        let r = splitmix64_next_f64_origin(origin, 16, &mut ctr).unwrap();
        let dist_c = -(Real64::constant(1.0) - r).ln() / st0;
        let ctrl = x0 + dist_c * u0;
        assert_eq!(
            adv["adv_x_0"],
            ctrl.sexpr(),
            "advance_track positive control"
        );
        let mut_swap = x0 + u0 * dist_c;
        assert_ne!(
            adv["adv_x_0"],
            mut_swap.sexpr(),
            "advance_track mul swap killed"
        );
        killed += 1;
        let mut_fma = dist_c.fma(u0, x0);
        assert_ne!(adv["adv_x_0"], mut_fma.sexpr(), "advance_track FMA killed");
        killed += 1;
    });

    // 9..10: surface_cross.cu (control + reassociated eps + flipped current sign).
    let sc = run_cpp("surface_cross");
    with_fresh_arena(|| {
        let sx1 = Real64::input("sx_1", 0.5);
        let su1 = Real64::input("su_1", 1.0);
        let hd1 = Real64::input("hd_1", 2.0);
        let wt1 = Real64::input("wt_1", 0.75);
        let eps = Real64::constant(K_SURFACE_EPS) * hd1;
        let step = hd1 + eps;
        let ctrl_x = sx1 + step * su1;
        assert_eq!(
            sc["sc_x_1"],
            ctrl_x.sexpr(),
            "surface_cross positive control"
        );
        let mut_eps = sx1 + (eps + hd1) * su1;
        assert_ne!(
            sc["sc_x_1"],
            mut_eps.sexpr(),
            "surface_cross add swap killed"
        );
        killed += 1;
        let ctrl_cur = -wt1;
        assert_eq!(
            sc["sc_cur_1"],
            ctrl_cur.sexpr(),
            "surface_cross current control"
        );
        assert_ne!(
            sc["sc_cur_1"],
            wt1.sexpr(),
            "surface_cross sign flip killed"
        );
        killed += 1;
    });

    // 11..12: collision.cu (control + reassociated contrib + swapped scatter mul).
    let col = run_cpp("collision");
    with_fresh_arena(|| {
        let wt2 = Real64::input("cwt_2", 1.0);
        let rx2 = Real64::input("crx_2", 0.4);
        let st2 = Real64::input("cst_2", 3.0);
        let ctrl_c = (wt2 * rx2) / st2;
        assert_eq!(col["col_c_2"], ctrl_c.sexpr(), "collision contrib control");
        let mut_reassoc = wt2 * (rx2 / st2);
        assert_ne!(
            col["col_c_2"],
            mut_reassoc.sexpr(),
            "collision contrib reassociation killed"
        );
        killed += 1;

        let origin = 0xCAFE_BABE_0000_0001_u64
            .wrapping_add(30_u64.wrapping_mul(K_SPLITMIX_GOLDEN));
        let mut ctr = 0_u64;
        let _draw = splitmix64_next_f64_origin(origin, 16, &mut ctr).unwrap();
        let r_mu = splitmix64_next_f64_origin(origin, 16, &mut ctr).unwrap();
        let r_phi = splitmix64_next_f64_origin(origin, 16, &mut ctr).unwrap();
        let mu = Real64::constant(2.0) * r_mu - Real64::constant(1.0);
        let phi = Real64::constant(K_TWO_PI) * r_phi;
        let sin_theta = (Real64::constant(1.0) - mu * mu).sqrt();
        let raw_u = sin_theta * phi.cos();
        let raw_v = sin_theta * phi.sin();
        let norm = (raw_u * raw_u + raw_v * raw_v + mu * mu).sqrt();
        let ctrl_u = raw_u / norm;
        assert_eq!(col["col_u_2"], ctrl_u.sexpr(), "collision scatter control");
        let mut_raw_u = phi.cos() * sin_theta;
        let mut_u = mut_raw_u / norm;
        assert_ne!(
            col["col_u_2"],
            mut_u.sexpr(),
            "collision scatter swap killed"
        );
        killed += 1;
    });

    // 13..14: compact_queue.cu (positive control + reversed kept order + dropped tail).
    let cq = run_cpp("compact_queue");
    with_fresh_arena(|| {
        let n = 600_u32;
        let queue_in: Vec<u32> = (0..n).map(|i| i * 3 + 1).collect();
        let keep: Vec<u8> = (0..n).map(|i| u8::from(((i * 7 + 3) % 5) < 2)).collect();
        let payload: Vec<Real64> = (0..n)
            .map(|i| Real64::input(&format!("cq_p_{i}"), f64::from(i) * 0.25))
            .collect();
        let out = compact_queue_mirror(&queue_in, &keep);
        let mut ctrl = Real64::constant(0.0);
        for &q in &out.queue_out {
            ctrl += payload[usize::try_from((q - 1) / 3).unwrap()];
        }
        assert_eq!(cq["cq_sum"], ctrl.sexpr(), "compact_queue positive control");

        let mut rev = Real64::constant(0.0);
        for &q in out.queue_out.iter().rev() {
            rev += payload[usize::try_from((q - 1) / 3).unwrap()];
        }
        assert_ne!(
            cq["cq_sum"],
            rev.sexpr(),
            "compact_queue reversed order killed"
        );
        killed += 1;

        let mut dropped = Real64::constant(0.0);
        for &q in &out.queue_out[..out.queue_out.len() - 1] {
            dropped += payload[usize::try_from((q - 1) / 3).unwrap()];
        }
        assert_ne!(
            cq["cq_sum"],
            dropped.sexpr(),
            "compact_queue dropped item killed"
        );
        killed += 1;
    });

    // 15..16: reduce_tallies.cu (control + reversed Pass-2 blocks + pairwise tree).
    let rt = run_cpp("reduce_tallies");
    with_fresh_arena(|| {
        let n_lanes = 600_usize;
        let mut row0 = Vec::with_capacity(n_lanes);
        for i in 0..n_lanes {
            let v = 0.01 * f64::from(u32::try_from((i % 19) + 1).unwrap());
            row0.push(Real64::input(&format!("rt_0_{i}"), v));
        }
        let mut partials = Vec::with_capacity(3);
        for blk in 0..3 {
            let base = blk * 256;
            let count = (n_lanes - base).min(256);
            let mut acc = Real64::constant(0.0);
            for i in 0..count {
                acc += row0[base + i];
            }
            partials.push(acc);
        }
        let ctrl = Real64::constant(0.0) + partials[0] + partials[1] + partials[2];
        assert_eq!(rt["rt_0"], ctrl.sexpr(), "reduce_tallies positive control");

        // Mutation 15: reversed Pass-2 block reduction order (2 -> 1 -> 0).
        let mut_rev = Real64::constant(0.0) + partials[2] + partials[1] + partials[0];
        assert_ne!(
            rt["rt_0"],
            mut_rev.sexpr(),
            "reduce_tallies reversed blocks killed"
        );
        killed += 1;

        // Mutation 16: reassociated Pass-2 tree `0 + (p0 + (p1 + p2))`.
        let mut_tree =
            Real64::constant(0.0) + (partials[0] + (partials[1] + partials[2]));
        assert_ne!(
            rt["rt_0"],
            mut_tree.sexpr(),
            "reduce_tallies reassociated tree killed"
        );
        killed += 1;
    });

    assert_eq!(killed, total_mutations, "expected 100% mutation kill");
}

#[test]
fn opgraph_device_resident_kernels_smoke_and_parity() {
    let got = run_cpp("csg_and_ce_kernels");
    assert_eq!(
        got["META:csg_ce_ok"],
        "total_fis=10,zone0=1,st0=0,prefix_end=10"
    );
}
