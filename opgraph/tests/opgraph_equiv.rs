// SPDX-License-Identifier: MIT
//! Integration tests compiling live `crates/atome-cuda/kernels/*.cu` kernels against
//! `opgraph/cpp/expr_dag.h` with `-ffp-contract=off -Wall -Wextra -Werror`
//! and checking exact canonical DAG equality against Rust mirrors.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    reason = "integration tests assert compilation and exact canonical DAG equality"
)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};
use std::time::SystemTime;

use atome_opgraph::{
    K_SP3_SCALAR_ALPHA, K_SP3_SCALAR_BETA, K_SP3_SCALAR_DONE_FLAG, K_SP3_SCALAR_PAP,
    K_SP3_SCALAR_RZ_CUR, K_SP3_SCALAR_RZ_PREV_TOL, Real64,
    atg_fp64_gemm_batched_ref_mirror, atg_ozaki_gemm_mirror, blocked_dot3_mirror,
    branch_trace, cmfd_fission_mirror, cmfd_scale_copy_mirror, cmfd_scale_mirror,
    cram16_batched_ipf_mirror, moc_sweep_ray_batch_f64_mirror,
    sp3_block_reduce_sum_256_mirror, sp3_bsr2x2_spmv_and_dot_dev_f64_mirror,
    sp3_bsr2x2_spmv_dot_alpha_f64_mirror, sp3_bsr2x2_spmv_f64_mirror,
    sp3_compact_spmv_dot_alpha_f64_mirror, sp3_compact_spmv_f64_mirror,
    sp3_copy_lane_f64_mirror, sp3_extract_diag_inv_f64_mirror,
    sp3_group_scatter_rhs_f64_mirror, sp3_pcg_finalize_alpha_f64_mirror,
    sp3_pcg_finalize_beta_devtol_f64_mirror, sp3_pcg_finalize_beta_f64_mirror,
    sp3_pcg_init_res_precond_f64_f64_mirror, sp3_pcg_init_scalars_tol_f64_mirror,
    sp3_pcg_update_p_dev_f64_mirror, sp3_pcg_xr_precond_dots_beta_f64_f64_mirror,
    sp3_reconstruct_pins_f64_mirror, sp3_update_phi0_group_f64_mirror,
    sp3_vec_axpy_f64_mirror, subchannel_clad_k_mirror,
    subchannel_make_mox_k_consts_mirror, subchannel_make_ross_stoute_consts_mirror,
    subchannel_mox_k_fast_mirror, subchannel_ross_stoute_h_gap_fast_mirror,
    with_fresh_arena,
};

// - functions section                                                                - //

/// Returns the modification time of `path`, or `None` if unavailable.
fn file_mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).ok()?.modified().ok()
}

/// Returns `true` when `bin` already exists and is at least as new as the harness C++
/// sources and every `.cu` kernel under `kernels`.
fn harness_is_fresh(bin: &Path, cpp: &Path, expr_dag: &Path, kernels: &Path) -> bool {
    let Some(bin_mtime) = file_mtime(bin) else {
        return false;
    };
    for src in [cpp, expr_dag] {
        match file_mtime(src) {
            Some(t) if t <= bin_mtime => {}
            _ => return false,
        }
    }
    let Ok(entries) = std::fs::read_dir(kernels) else {
        return false;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) == Some("cu") {
            match file_mtime(&path) {
                Some(t) if t <= bin_mtime => {}
                _ => return false,
            }
        }
    }
    true
}

/// Compiles `opgraph/cpp/opgraph_harness.cpp` once per test binary (reusing an
/// up-to-date binary across runs) against live `crates/atome-cuda/kernels`.
fn build_harness() -> PathBuf {
    static BIN: OnceLock<PathBuf> = OnceLock::new();
    BIN.get_or_init(|| {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let kernels = root.join("../crates/atome-cuda/kernels");
        assert!(
            kernels.is_dir(),
            "production CUDA kernels not found at {}",
            kernels.display()
        );
        let build_dir = root.join("build");
        std::fs::create_dir_all(&build_dir).expect("create opgraph/build");
        let bin = build_dir.join("opgraph_harness");
        let cpp = root.join("cpp/opgraph_harness.cpp");
        let inc_cpp = root.join("cpp");
        let expr_dag = inc_cpp.join("expr_dag.h");
        if harness_is_fresh(&bin, &cpp, &expr_dag, &kernels) {
            return bin;
        }
        let status = Command::new("clang++")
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
            .arg(&cpp)
            .arg("-o")
            .arg(&bin)
            .status()
            .expect("invoke clang++");
        assert!(status.success(), "clang++ compilation failed");
        bin
    })
    .clone()
}

/// Executes `opgraph_harness <subcmd>` once per unique subcommand (caching parsed output
/// across parallel tests and serializing process spawns so 256-thread CTA pools do not
/// oversubscribe host cores) and returns its `OUT`, `MUT`, `META`, and `TRACE` map.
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
            map.insert("META".to_owned(), rest.to_owned());
        } else if let Some(rest) = line.strip_prefix("TRACE ") {
            let (name, trace) = rest.split_once(' ').expect("TRACE line format");
            map.insert(format!("TRACE:{name}"), trace.to_owned());
        }
    }
    guard.insert(subcmd.to_owned(), map.clone());
    map
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

/// Checks that all 6 outputs of unmodified `cram16_batched_ipf_f64` produce DAGs
/// bit-identical to `cram16_batched_ipf_mirror`.
#[test]
fn opgraph_cram16_matches_unmodified_cu() {
    let got = run_cpp("cram16");
    with_fresh_arena(|| {
        let row_ptr = [0, 1, 3, 5];
        let col_idx = [0, 0, 1, 1, 2];
        let vals = [
            -1.0e-3, 1.0e-3, -2.0e-3, 2.0e-3, -5.0e-4, -3.0e-3, 3.0e-3, -1.5e-3, 1.5e-3,
            -8.0e-4,
        ];
        let zone_vals: Vec<Real64> = vals
            .iter()
            .enumerate()
            .map(|(i, &v)| Real64::input(&format!("a{i}"), v))
            .collect();
        let dt_s = [Real64::input("dt0", 10.0), Real64::input("dt1", 25.0)];
        let inits = [1.0, 0.25, 0.05, 0.8, 0.4, 0.1];
        let n_init: Vec<Real64> = inits
            .iter()
            .enumerate()
            .map(|(i, &v)| Real64::input(&format!("n{i}"), v))
            .collect();
        let mirror = cram16_batched_ipf_mirror(
            2, 3, 5, &row_ptr, &col_idx, &zone_vals, &dt_s, &n_init,
        );
        let out_count = got.keys().filter(|k| k.starts_with("cram16_")).count();
        assert_eq!(out_count, mirror.len());
        for (i, r) in mirror.iter().enumerate() {
            let key = format!("cram16_{i}");
            assert_eq!(got[&key], r.sexpr(), "DAG mismatch on {key}");
        }
        assert_eq!(
            got["TRACE:cram16"],
            branch_trace(),
            "branch-decision trace mismatch on cram16"
        );
    });
    println!("[opgraph] cram16_batched.cu: 6/6 output DAGs + branch trace bit-identical");
}

/// Checks full branch-path coverage and exact branch-decision trace parity across
/// `dev_cmag_safe`, partial pivoting, zero-entry skip, `dev_cdiv_smith`, and `clamp_neg`.
#[test]
fn opgraph_cram16_all_branches_and_trace_match() {
    let got = run_cpp("cram16_branches");
    with_fresh_arena(|| {
        let row_ptr = [0, 2, 4, 5];
        let col_idx = [0, 1, 0, 1, 2];
        let vals = [0.0, 1.0, 50.0, -2.0, -1.0];
        let zone_vals: Vec<Real64> = vals
            .iter()
            .enumerate()
            .map(|(i, &v)| Real64::input(&format!("a{i}"), v))
            .collect();
        let dt_s = [Real64::input("dt0", 1.0)];
        let inits = [-1.0, 0.5, 0.25];
        let n_init: Vec<Real64> = inits
            .iter()
            .enumerate()
            .map(|(i, &v)| Real64::input(&format!("n{i}"), v))
            .collect();
        let mirror = cram16_batched_ipf_mirror(
            1, 3, 5, &row_ptr, &col_idx, &zone_vals, &dt_s, &n_init,
        );
        let out_count = got.keys().filter(|k| k.starts_with("cram16b_")).count();
        assert_eq!(out_count, mirror.len());
        for (i, r) in mirror.iter().enumerate() {
            let key = format!("cram16b_{i}");
            assert_eq!(got[&key], r.sexpr(), "DAG mismatch on {key}");
        }
        let trace = branch_trace();
        assert_eq!(
            got["TRACE:cram16_branches"], trace,
            "branch-decision trace mismatch on cram16_branches"
        );
        for tok in ["<T", "<F", "=T", "=F", ">T", ">F", "GT", "GF"] {
            assert!(
                trace.contains(tok),
                "expected branch token {tok} missing from trace: {trace}"
            );
        }
    });
    println!(
        "[opgraph] cram16_branches: 3/3 DAGs + full branch trace (<T/<F/=T/=F/>T/>F/GT/GF) identical"
    );
}

/// Checks that unmodified `cmfd_fission_f64` (16 outputs) plus `cmfd_scale_copy_f64` and
/// `cmfd_scale_f64` (8 outputs) match their Rust mirrors DAG-for-DAG.
#[test]
fn opgraph_cmfd_fission_and_scale_match_unmodified_cu() {
    let fiss = run_cpp("cmfd_fission");
    with_fresh_arena(|| {
        let vols: Vec<Real64> = (0..4)
            .map(|i| Real64::input(&format!("v{i}"), 1.0 + 0.25 * f64::from(i)))
            .collect();
        let prod: Vec<Real64> = (0..8)
            .map(|i| Real64::input(&format!("p{i}"), 0.1 + 0.05 * f64::from(i)))
            .collect();
        let emit: Vec<Real64> = (0..8)
            .map(|i| Real64::input(&format!("e{i}"), if i % 2 == 0 { 0.7 } else { 0.3 }))
            .collect();
        let x: Vec<Real64> = (0..16)
            .map(|i| Real64::input(&format!("x{i}"), 0.5 + 0.1 * f64::from(i)))
            .collect();
        let ym = cmfd_fission_mirror(4, 2, &vols, &prod, &emit, &x);
        for (i, r) in ym.iter().enumerate() {
            let key = format!("fiss_{i}");
            assert_eq!(fiss[&key], r.sexpr(), "DAG mismatch on {key}");
        }
    });

    let sc = run_cpp("cmfd_scale");
    with_fresh_arena(|| {
        let alpha = Real64::input("alpha", 1.75);
        let src: Vec<Real64> = (0..4)
            .map(|i| Real64::input(&format!("s{i}"), 1.0 + 0.5 * f64::from(i)))
            .collect();
        let mut xs: Vec<Real64> = (0..4)
            .map(|i| Real64::input(&format!("x{i}"), 2.0 - 0.25 * f64::from(i)))
            .collect();
        let dst = cmfd_scale_copy_mirror(alpha, &src);
        cmfd_scale_mirror(alpha, &mut xs);
        for i in 0..4 {
            assert_eq!(sc[&format!("scopy_{i}")], dst[i].sexpr());
            assert_eq!(sc[&format!("scale_{i}")], xs[i].sexpr());
        }
    });
    println!(
        "[opgraph] cmfd_resident.cu fission (16) + scale/scale_copy (8): 24/24 DAGs bit-identical"
    );
}

/// Checks CTA arrival-order independence for `coarse_dot3_last_block` across all 24 `S_4`
/// permutations (`grid=4`) and 16 `grid=6` schedules, matching `blocked_dot3_mirror`.
#[test]
fn opgraph_cmfd_dot3_permuted_schedule_matches_blocked_dot3() {
    let got = run_cpp("cmfd_dot3_permuted");
    assert_eq!(got["META"], "s4_perms=24 grid6_perms=16");
    with_fresh_arena(|| {
        let a: Vec<Real64> = (0..1024)
            .map(|i| Real64::input(&format!("a{i}"), 0.01 * f64::from(i + 1)))
            .collect();
        let b: Vec<Real64> = (0..1024)
            .map(|i| Real64::input(&format!("b{i}"), 0.02 * f64::from(i + 1)))
            .collect();
        let want = blocked_dot3_mirror(&a, &b);
        assert_eq!(got["dot4_aa"], want[0].sexpr(), "dot4_aa DAG mismatch");
        assert_eq!(got["dot4_ab"], want[1].sexpr(), "dot4_ab DAG mismatch");
        assert_eq!(got["dot4_bb"], want[2].sexpr(), "dot4_bb DAG mismatch");
    });
    println!(
        "[opgraph] cmfd_resident.cu coarse_dot3_last_block: 24/24 S_4 + 16/16 grid=6 perms identical to blocked_dot3"
    );
}

/// Checks exact C++ <-> Rust serialization parity for `fma`, `max`, `min`, `ldexp`,
/// `*=`, and `/=`.
#[test]
fn opgraph_extra_ops_fma_max_min_assign_match_cpp() {
    let got = run_cpp("ops_extra");
    with_fresh_arena(|| {
        let a = Real64::input("a", 2.0);
        let b = Real64::input("b", 3.0);
        let c = Real64::input("c", 5.0);
        let mut r = a.fma(b, c);
        r *= a.max(b);
        r /= b.min(c);
        r = r.ldexp(-3);
        assert_eq!(got["ops_extra"], r.sexpr(), "ops_extra DAG mismatch");
    });
    println!(
        "[opgraph] extra ops (fma, max, min, ldexp, *=, /=): bit-identical C++ <-> Rust"
    );
}

/// Checks exact DAG + branch-trace equality on unmodified `subchannel_th.cu` closures
/// (fresh MOX `k(T)`, irradiated MOX `k(T)`, clamped `T > 3100 K`, 316Ti clad `k(T)`,
/// and Ross-Stoute gap conductance).
#[test]
fn opgraph_subchannel_th_matches_unmodified_cu() {
    let got = run_cpp("subchannel_th");
    with_fresh_arena(|| {
        let x_stoich = Real64::input("x_stoich", 0.02);
        let porosity = Real64::input("porosity", 0.05);
        let bu0 = Real64::input("bu0", 0.0);
        let ks1 = Real64::input("ks1", 1.0);
        let t_fresh = Real64::input("t_fresh", 1500.0);
        let bu_ir = Real64::input("bu_ir", 45.0);
        let ks_scaled = Real64::input("ks_scaled", 1.05);
        let t_irrad = Real64::input("t_irrad", 1800.0);
        let t_hot = Real64::input("t_hot", 3300.0);
        let t_clad = Real64::input("t_clad", 820.0);
        let r_fo = Real64::input("r_fo", 3.6e-3);
        let r_ci = Real64::input("r_ci", 3.68e-3);
        let r_co = Real64::input("r_co", 4.25e-3);
        let area_f = Real64::input("area_f", 4.0715e-5);
        let d_gap = Real64::input("d_gap", 8.0e-5);
        let t_fo = Real64::input("t_fo", 1120.0);
        let t_ci = Real64::input("t_ci", 860.0);

        let mc_fresh = subchannel_make_mox_k_consts_mirror(x_stoich, porosity, bu0, ks1);
        let sc_mox_fresh = subchannel_mox_k_fast_mirror(t_fresh, &mc_fresh, 0);

        let mc_irrad =
            subchannel_make_mox_k_consts_mirror(x_stoich, porosity, bu_ir, ks_scaled);
        let sc_mox_irrad = subchannel_mox_k_fast_mirror(t_irrad, &mc_irrad, 1);
        let sc_mox_hold3100 = subchannel_mox_k_fast_mirror(t_hot, &mc_irrad, 1);

        let sc_clad_k = subchannel_clad_k_mirror(t_clad);

        let rc =
            subchannel_make_ross_stoute_consts_mirror(r_fo, r_ci, r_co, area_f, d_gap);
        let sc_h_gap = subchannel_ross_stoute_h_gap_fast_mirror(t_fo, t_ci, &rc);

        assert_eq!(got["sc_mox_fresh"], sc_mox_fresh.sexpr());
        assert_eq!(got["sc_mox_irrad"], sc_mox_irrad.sexpr());
        assert_eq!(got["sc_mox_hold3100"], sc_mox_hold3100.sexpr());
        assert_eq!(got["sc_clad_k"], sc_clad_k.sexpr());
        assert_eq!(got["sc_h_gap"], sc_h_gap.sexpr());
        assert_eq!(
            got["TRACE:subchannel_th"],
            branch_trace(),
            "branch-decision trace mismatch on subchannel_th"
        );
    });
    println!(
        "[opgraph] subchannel_th.cu: 5/5 closure DAGs (exp/pow/atan) + branch trace bit-identical"
    );
}

/// Checks exact DAG equality on unmodified `atg_fp64_gemm_batched_ref` from
/// `atg_int8_kernels.cu` (batched FP64 reference GEMM: C[b][r][c] = sum_p A[b][r][p] * B[b][c][p]).
#[test]
fn opgraph_atg_fp64_gemm_matches_unmodified_cu() {
    let got = run_cpp("atg_fp64_gemm");
    with_fresh_arena(|| {
        const BATCH: usize = 1;
        const M: usize = 2;
        const N: usize = 2;
        const K: usize = 3;

        let mut a_f64 = Vec::with_capacity(BATCH * M * K);
        let mut b_t_f64 = Vec::with_capacity(BATCH * N * K);

        for b in 0..BATCH {
            for r in 0..M {
                for p in 0..K {
                    let name = format!("a_{b}_{r}_{p}");
                    let idx_u32 = u32::try_from((b * M + r) * K + p + 1).unwrap_or(0);
                    a_f64.push(Real64::input(&name, 0.1 * f64::from(idx_u32)));
                }
            }
            for c in 0..N {
                for p in 0..K {
                    let name = format!("b_{b}_{c}_{p}");
                    let idx_u32 = u32::try_from((b * N + c) * K + p + 1).unwrap_or(0);
                    b_t_f64.push(Real64::input(&name, 0.2 * f64::from(idx_u32)));
                }
            }
        }

        let want = atg_fp64_gemm_batched_ref_mirror(BATCH, M, N, K, &a_f64, &b_t_f64);
        for (idx, w) in want.iter().enumerate() {
            let key = format!("c_{idx}");
            assert_eq!(got[&key], w.sexpr(), "c_{idx} DAG mismatch");
        }
        assert_eq!(
            got["TRACE:atg_fp64_gemm"],
            branch_trace(),
            "branch-decision trace mismatch on atg_fp64_gemm"
        );
    });
    println!(
        "[opgraph] atg_int8_kernels.cu atg_fp64_gemm_batched_ref: 4/4 output DAGs + branch trace bit-identical"
    );
}

fn pack_i8x4(v0: i8, v1: i8, v2: i8, v3: i8) -> i32 {
    let u0 = u32::from(v0.cast_unsigned());
    let u1 = u32::from(v1.cast_unsigned());
    let u2 = u32::from(v2.cast_unsigned());
    let u3 = u32::from(v3.cast_unsigned());
    (u0 | (u1 << 8) | (u2 << 16) | (u3 << 24)).cast_signed()
}

fn ozaki_fixture() -> ([i32; 12], [i32; 12], [i32; 2], [i32; 2]) {
    let a_packed = [
        pack_i8x4(3, -2, 5, 1),
        pack_i8x4(-4, 6, 2, -3),
        pack_i8x4(-7, 2, -1, 4),
        pack_i8x4(3, 5, -2, 1),
        pack_i8x4(1, -3, 2, 4),
        pack_i8x4(-2, 1, 3, -1),
        pack_i8x4(4, 2, -3, 2),
        pack_i8x4(-1, 3, 1, -2),
        pack_i8x4(-2, 1, 1, -1),
        pack_i8x4(2, -2, 0, 3),
        pack_i8x4(1, 0, -2, 1),
        pack_i8x4(-1, 2, 1, 0),
    ];
    let b_packed = [
        pack_i8x4(-5, 3, 2, -4),
        pack_i8x4(1, -2, 4, 3),
        pack_i8x4(2, -6, 3, 1),
        pack_i8x4(-3, 4, -1, 2),
        pack_i8x4(2, -1, 3, 0),
        pack_i8x4(-1, 2, -2, 1),
        pack_i8x4(-2, 3, 1, -2),
        pack_i8x4(2, -1, 0, 3),
        pack_i8x4(1, 1, -1, 2),
        pack_i8x4(0, -1, 2, -1),
        pack_i8x4(-1, 2, 0, 1),
        pack_i8x4(1, 0, -2, 1),
    ];
    let exp_a = [3, -2];
    let exp_b = [4, 1];
    (a_packed, b_packed, exp_a, exp_b)
}

/// Computes exact signed integer `diag_acc` sums for cell `(b=0, r=0, c=0)` of the
/// `m=2, n=2, k_words=2, n_slices=3` Ozaki fixture.
fn ozaki_cell0_diag_accs(a_packed: &[i32; 12], b_packed: &[i32; 12]) -> [i32; 3] {
    fn dp4a(pa: i32, pb: i32, mut acc: i32) -> i32 {
        let ua = pa.cast_unsigned();
        let ub = pb.cast_unsigned();
        for lane in 0..4_u32 {
            let sh = lane * 8;
            let ai =
                i32::from(u8::try_from((ua >> sh) & 0xff).unwrap_or(0).cast_signed());
            let bi =
                i32::from(u8::try_from((ub >> sh) & 0xff).unwrap_or(0).cast_signed());
            acc = acc.wrapping_add(ai * bi);
        }
        acc
    }

    let mut out = [0_i32; 3];
    for (diag, slot) in out.iter_mut().enumerate() {
        let mut diag_acc = 0_i32;
        for sa in 0..=diag {
            let sb = diag - sa;
            let a_off = sa * 4;
            let b_off = sb * 4;
            let mut dot = 0_i32;
            for w in 0..2_usize {
                dot = dp4a(a_packed[a_off + w], b_packed[b_off + w], dot);
            }
            diag_acc = diag_acc.wrapping_add(dot);
        }
        *slot = diag_acc;
    }
    out
}

/// Checks exact DAG + `max_acc_out` equality on both unmodified
/// `atg_ozaki_gemm_batched_s8_f64` and shared-memory tiled `atg_ozaki_gemm_tiled_s8_f64`
/// from `atg_int8_kernels.cu` using first-class `Op::Ldexp` nodes.
#[test]
fn opgraph_atg_ozaki_batched_and_tiled_match_unmodified_cu() {
    let got = run_cpp("atg_ozaki");
    let (a_packed, b_packed, exp_a, exp_b) = ozaki_fixture();

    with_fresh_arena(|| {
        let (want_c, want_max) =
            atg_ozaki_gemm_mirror(1, 2, 2, 2, 3, &a_packed, &b_packed, &exp_a, &exp_b);
        for (i, wc) in want_c.iter().enumerate() {
            let expr = wc.sexpr();
            assert!(
                expr.contains("(ldexp "),
                "expected Op::Ldexp node in {expr}"
            );
            assert_eq!(
                got[&format!("ozaki_b_{i}")],
                expr,
                "ozaki batched_{i} mismatch"
            );
            assert_eq!(
                got[&format!("ozaki_t_{i}")],
                expr,
                "ozaki tiled_{i} mismatch"
            );
        }
        let max_csv = want_max
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let want_meta = format!("batched_max={max_csv} tiled_max={max_csv}");
        assert_eq!(got["META"], want_meta, "Ozaki max_acc_out mismatch");
    });
    println!(
        "[opgraph] atg_int8_kernels.cu batched + tiled Ozaki: 4/4 + 4/4 DAGs (Op::Ldexp) + max_acc identical"
    );
}

/// Checks exact DAG equality on unmodified `sp3_vec_axpy_f64` from `sp3_bsr_kernels.cu`.
#[test]
fn opgraph_sp3_vec_axpy_matches_unmodified_cu() {
    let got = run_cpp("sp3_vec_axpy");
    with_fresh_arena(|| {
        const N: usize = 4;
        let alpha = Real64::input("alpha", 1.5);
        let mut x = Vec::with_capacity(N);
        let mut y = Vec::with_capacity(N);
        for i in 0..N {
            let idx_u32 = u32::try_from(i + 1).unwrap_or(0);
            x.push(Real64::input(&format!("x_{i}"), 0.1 * f64::from(idx_u32)));
            y.push(Real64::input(&format!("y_{i}"), 0.2 * f64::from(idx_u32)));
        }
        sp3_vec_axpy_f64_mirror(alpha, &x, &mut y);
        for (i, yi) in y.iter().enumerate() {
            let key = format!("y_{i}");
            assert_eq!(got[&key], yi.sexpr(), "y_{i} DAG mismatch");
        }
        assert_eq!(
            got["TRACE:sp3_vec_axpy"],
            branch_trace(),
            "branch-decision trace mismatch on sp3_vec_axpy"
        );
    });
    println!(
        "[opgraph] sp3_bsr_kernels.cu sp3_vec_axpy_f64: 4/4 output DAGs + branch trace bit-identical"
    );
}

/// Checks exact DAG equality on unmodified `sp3_bsr2x2_spmv_f64` from `sp3_bsr_kernels.cu`.
#[test]
fn opgraph_sp3_bsr2x2_spmv_matches_unmodified_cu() {
    let got = run_cpp("sp3_bsr2x2_spmv");
    with_fresh_arena(|| {
        const N_CELLS: usize = 2;
        const NNZ: usize = 4;

        let row_ptr: [usize; N_CELLS + 1] = [0, 2, 4];
        let col_idx: [usize; NNZ] = [0, 1, 0, 1];

        let mut vals = Vec::with_capacity(NNZ * 4);
        let mut x = Vec::with_capacity(N_CELLS * 2);
        for k in 0..NNZ * 4 {
            let idx_u32 = u32::try_from(k + 1).unwrap_or(0);
            vals.push(Real64::input(&format!("v_{k}"), 0.05 * f64::from(idx_u32)));
        }
        for i in 0..N_CELLS * 2 {
            let idx_u32 = u32::try_from(i + 1).unwrap_or(0);
            x.push(Real64::input(&format!("x_{i}"), 0.1 * f64::from(idx_u32)));
        }

        let want = sp3_bsr2x2_spmv_f64_mirror(N_CELLS, &row_ptr, &col_idx, &vals, &x);
        for (i, yi) in want.iter().enumerate() {
            let key = format!("y_{i}");
            assert_eq!(got[&key], yi.sexpr(), "y_{i} DAG mismatch");
        }
        assert_eq!(
            got["TRACE:sp3_bsr2x2_spmv"],
            branch_trace(),
            "branch-decision trace mismatch on sp3_bsr2x2_spmv"
        );
    });
    println!(
        "[opgraph] sp3_bsr_kernels.cu sp3_bsr2x2_spmv_f64: 4/4 output DAGs + branch trace bit-identical"
    );
}

/// Checks exact DAG + branch-trace equality on four additional unmodified kernels from
/// `sp3_bsr_kernels.cu`: `sp3_compact_spmv_f64` (`C18`), `sp3_extract_diag_inv_f64`
/// (invertible + singular), `sp3_group_scatter_rhs_f64` (non-zero + zero scatter),
/// and `sp3_reconstruct_pins_f64` (3-pin SA + 0-pin reflector skip).
#[test]
fn opgraph_sp3_extended_kernels_and_branches_match_unmodified_cu() {
    let got = run_cpp("sp3_extended");
    with_fresh_arena(|| {
        const N_CELLS: usize = 2;
        const N_GROUPS: usize = 2;

        // 1. sp3_compact_spmv_f64
        let off_ptr = [0, 1, 2];
        let lower_end = [0, 2];
        let off_cols = [1, 0];
        let compact_vals: Vec<Real64> = (0..N_CELLS * 4 + 4)
            .map(|k| {
                let idx_u32 = u32::try_from(k + 1).unwrap_or(0);
                Real64::input(&format!("cv_{k}"), 0.05 * f64::from(idx_u32))
            })
            .collect();
        let x: Vec<Real64> = (0..N_CELLS * 2)
            .map(|i| {
                let idx_u32 = u32::try_from(i + 1).unwrap_or(0);
                Real64::input(&format!("cx_{i}"), 0.1 * f64::from(idx_u32))
            })
            .collect();
        let y_cmp = sp3_compact_spmv_f64_mirror(
            N_CELLS,
            &off_ptr,
            &lower_end,
            &off_cols,
            &compact_vals,
            &x,
        );

        // 2. sp3_extract_diag_inv_f64 (cell 0 invertible, cell 1 singular)
        let d_row_ptr = [0, 1, 2];
        let d_col_idx = [0, 1];
        let d_vals = [
            Real64::input("d0", 4.0),
            Real64::input("d1", 1.0),
            Real64::input("d2", 2.0),
            Real64::input("d3", 3.0),
            Real64::input("d4", 2.0),
            Real64::input("d5", 4.0),
            Real64::input("d6", 1.0),
            Real64::input("d7", 2.0),
        ];
        let diag_inv =
            sp3_extract_diag_inv_f64_mirror(N_CELLS, &d_row_ptr, &d_col_idx, &d_vals);

        // 3. sp3_group_scatter_rhs_f64 (g=1: cell 0 scatters, cell 1 zero)
        let rhs_all: Vec<Real64> = (0..2 * N_CELLS * N_GROUPS)
            .map(|i| {
                let idx_u32 = u32::try_from(i + 1).unwrap_or(0);
                Real64::input(&format!("rh_{i}"), 0.2 * f64::from(idx_u32))
            })
            .collect();
        let vols = [Real64::input("vol_0", 1.5), Real64::input("vol_1", 2.0)];
        let cell_mat_id = [0, 1];
        let mat_indptr = [0, 0, 1, 1, 1];
        let mat_other = [0];
        let mat_vals = [Real64::input("mv_0", 0.3)];
        let phi0_cell = [
            Real64::input("phi_0", 1.2),
            Real64::input("phi_1", 0.8),
            Real64::input("phi_2", 0.4),
            Real64::input("phi_3", 0.6),
        ];
        let b_g = sp3_group_scatter_rhs_f64_mirror(
            N_CELLS,
            N_GROUPS,
            1,
            &rhs_all,
            &vols,
            &cell_mat_id,
            &mat_indptr,
            &mat_other,
            &mat_vals,
            &phi0_cell,
        );

        // 4. sp3_reconstruct_pins_f64 (SA 0 has 3 pins, SA 1 has 0 pins)
        let sa_pin_offsets = [0, 3, 3];
        let sa_powers = [Real64::input("sap_0", 300.0), Real64::input("sap_1", 0.0)];
        let pin_ff = [
            Real64::input("pff_0", 0.9),
            Real64::input("pff_1", 1.1),
            Real64::input("pff_2", 1.0),
        ];
        let pin_powers =
            sp3_reconstruct_pins_f64_mirror(&sa_pin_offsets, &sa_powers, &pin_ff);

        for (i, w) in y_cmp.iter().enumerate() {
            assert_eq!(
                got[&format!("sp3_cmp_{i}")],
                w.sexpr(),
                "sp3_cmp_{i} mismatch"
            );
        }
        for (i, w) in diag_inv.iter().enumerate() {
            assert_eq!(
                got[&format!("sp3_dinv_{i}")],
                w.sexpr(),
                "sp3_dinv_{i} mismatch"
            );
        }
        for (i, w) in b_g.iter().enumerate() {
            assert_eq!(
                got[&format!("sp3_scat_{i}")],
                w.sexpr(),
                "sp3_scat_{i} mismatch"
            );
        }
        for (i, w) in pin_powers.iter().enumerate() {
            assert_eq!(
                got[&format!("sp3_pin_{i}")],
                w.sexpr(),
                "sp3_pin_{i} mismatch"
            );
        }
        let trace = branch_trace();
        assert_eq!(
            got["TRACE:sp3_extended"], trace,
            "branch-decision trace mismatch on sp3_extended"
        );
        for tok in [">T", "<T", "!T", "!F"] {
            assert!(
                trace.contains(tok),
                "expected branch token {tok} missing from trace: {trace}"
            );
        }
    });
    println!(
        "[opgraph] sp3_bsr_kernels.cu extended (compact, diag_inv, scatter_rhs, pins): 15/15 DAGs + branch trace identical"
    );
}

/// Checks exact DAG + branch-trace equality across the fused PCG init/finalize/update
/// pipeline in `sp3_bsr_kernels.cu`:
/// `sp3_pcg_init_res_precond_f64_f64` (`cold_start=1` and `cold_start=0`),
/// `sp3_pcg_init_scalars_tol_f64`, `sp3_bsr2x2_spmv_and_dot_dev_f64`,
/// `sp3_pcg_finalize_alpha_f64`, `sp3_pcg_xr_precond_dots_beta_f64_f64` (running,
/// converged, and breakdown branches), `sp3_pcg_finalize_beta_f64`,
/// `sp3_pcg_finalize_beta_devtol_f64`, and `sp3_pcg_update_p_dev_f64`.
#[test]
fn opgraph_sp3_pcg_pipeline_matches_unmodified_cu() {
    let got = run_cpp("sp3_pcg_pipeline");
    with_fresh_arena(|| {
        const N_CELLS: usize = 2;
        const GRID: usize = 2;
        let row_ptr = [0, 2, 4];
        let col_idx = [0, 1, 0, 1];
        let vals: Vec<Real64> = (0..16)
            .map(|k| Real64::input(&format!("pv_{k}"), 0.05 * f64::from(k + 1)))
            .collect();
        let diag_inv: Vec<Real64> = (0..8)
            .map(|k| Real64::input(&format!("pd_{k}"), 0.25 + 0.1 * f64::from(k)))
            .collect();
        let b: Vec<Real64> = (0..4)
            .map(|i| Real64::input(&format!("pb_{i}"), 1.0 + 0.5 * f64::from(i)))
            .collect();
        let x0: Vec<Real64> = (0..4)
            .map(|i| Real64::input(&format!("px_{i}"), 0.2 + 0.1 * f64::from(i)))
            .collect();

        // 1a. cold_start = 1
        let mut xc = vec![Real64::constant(0.0); 4];
        let (rc, zc, pc, part_cold) = sp3_pcg_init_res_precond_f64_f64_mirror(
            N_CELLS, true, GRID, &row_ptr, &col_idx, &vals, &diag_inv, &b, &mut xc,
        );

        // 1b. cold_start = 0
        let mut xw = x0;
        let (rw, zw, pw, part_warm) = sp3_pcg_init_res_precond_f64_f64_mirror(
            N_CELLS, false, GRID, &row_ptr, &col_idx, &vals, &diag_inv, &b, &mut xw,
        );

        // 2. init_scalars_tol
        let tol = Real64::input("ptol", 1.0e-6);
        let mut scalars = sp3_pcg_init_scalars_tol_f64_mirror(GRID, tol, &part_warm);

        // 3. spmv_and_dot_dev
        let (ap, part_pap) = sp3_bsr2x2_spmv_and_dot_dev_f64_mirror(
            N_CELLS, GRID, &row_ptr, &col_idx, &vals, &pw, &scalars,
        );

        // 4. finalize_alpha
        sp3_pcg_finalize_alpha_f64_mirror(GRID, &part_pap, &mut scalars);

        // 5a. xr_precond_dots_beta (running, devtol = false)
        let mut xr_x = xw.clone();
        let mut xr_r = rw.clone();
        let mut xr_sc = scalars;
        let thr_low = Real64::input("thr_low", 1.0e-20);
        let (xr_z, xr_part) = sp3_pcg_xr_precond_dots_beta_f64_f64_mirror(
            N_CELLS, GRID, false, thr_low, &diag_inv, &pw, &ap, &mut xr_sc, &mut xr_x,
            &mut xr_r,
        );

        // 5b. xr_precond_dots_beta (converged, devtol = true)
        let mut cv_x = xw.clone();
        let mut cv_r = rw.clone();
        let mut cv_sc = scalars;
        cv_sc[K_SP3_SCALAR_RZ_PREV_TOL] = Real64::input("thr_hi", 1.0e12);
        let _ = sp3_pcg_xr_precond_dots_beta_f64_f64_mirror(
            N_CELLS,
            GRID,
            true,
            Real64::constant(0.0),
            &diag_inv,
            &pw,
            &ap,
            &mut cv_sc,
            &mut cv_x,
            &mut cv_r,
        );

        // 5c. xr_precond_dots_beta (breakdown, rz_prev = 0)
        let mut bd_x = xw;
        let mut bd_r = rw.clone();
        let mut bd_sc = scalars;
        bd_sc[K_SP3_SCALAR_RZ_CUR] = Real64::input("rz_zero", 0.0);
        let _ = sp3_pcg_xr_precond_dots_beta_f64_f64_mirror(
            N_CELLS, GRID, false, thr_low, &diag_inv, &pw, &ap, &mut bd_sc, &mut bd_x,
            &mut bd_r,
        );

        // 6. finalize_beta
        let mut fb_sc = scalars;
        sp3_pcg_finalize_beta_f64_mirror(GRID, thr_low, &xr_part, &mut fb_sc);

        // 7. finalize_beta_devtol
        let mut fbd_sc = scalars;
        sp3_pcg_finalize_beta_devtol_f64_mirror(GRID, &xr_part, &mut fbd_sc);

        // 8. update_p_dev
        let mut pu_p = pw.clone();
        sp3_pcg_update_p_dev_f64_mirror(&xr_sc, &xr_z, &mut pu_p);

        for i in 0..4 {
            assert_eq!(got[&format!("ic_x_{i}")], xc[i].sexpr());
            assert_eq!(got[&format!("ic_r_{i}")], rc[i].sexpr());
            assert_eq!(got[&format!("ic_z_{i}")], zc[i].sexpr());
            assert_eq!(got[&format!("ic_p_{i}")], pc[i].sexpr());
            assert_eq!(got[&format!("iw_r_{i}")], rw[i].sexpr());
            assert_eq!(got[&format!("iw_z_{i}")], zw[i].sexpr());
            assert_eq!(got[&format!("iw_p_{i}")], pw[i].sexpr());
            assert_eq!(got[&format!("spmv_ap_{i}")], ap[i].sexpr());
            assert_eq!(got[&format!("xr_run_x_{i}")], xr_x[i].sexpr());
            assert_eq!(got[&format!("xr_run_r_{i}")], xr_r[i].sexpr());
            assert_eq!(got[&format!("xr_run_z_{i}")], xr_z[i].sexpr());
            assert_eq!(got[&format!("pu_p_{i}")], pu_p[i].sexpr());
        }
        for i in 0..6 {
            assert_eq!(got[&format!("ic_part_{i}")], part_cold[i].sexpr());
            assert_eq!(got[&format!("iw_part_{i}")], part_warm[i].sexpr());
        }
        for i in 0..2 {
            assert_eq!(got[&format!("spmv_part_{i}")], part_pap[i].sexpr());
        }
        for i in 0..4 {
            assert_eq!(got[&format!("xr_part_{i}")], xr_part[i].sexpr());
        }
        for i in 0..8 {
            assert_eq!(got[&format!("sc_init_{i}")], scalars[i].sexpr());
            assert_eq!(got[&format!("sc_xrrun_{i}")], xr_sc[i].sexpr());
            assert_eq!(got[&format!("sc_xrconv_{i}")], cv_sc[i].sexpr());
            assert_eq!(got[&format!("sc_xrbrk_{i}")], bd_sc[i].sexpr());
            assert_eq!(got[&format!("sc_fb_{i}")], fb_sc[i].sexpr());
            assert_eq!(got[&format!("sc_fbd_{i}")], fbd_sc[i].sexpr());
        }
        assert_eq!(xr_sc[K_SP3_SCALAR_DONE_FLAG].val, 0.0);
        assert_eq!(cv_sc[K_SP3_SCALAR_DONE_FLAG].val, 1.0);
        assert_eq!(bd_sc[K_SP3_SCALAR_DONE_FLAG].val, -1.0);
        assert_eq!(
            got["TRACE:sp3_pcg_pipeline"],
            branch_trace(),
            "branch-decision trace mismatch on sp3_pcg_pipeline"
        );
    });
    println!(
        "[opgraph] sp3_bsr_kernels.cu PCG pipeline (8 kernels, cold/warm, run/conv/brk): 114/114 DAGs + branch trace identical"
    );
}

/// Checks the 4-block 772-cell fixture used by `sp3_spmv_dot_alpha_permuted`.
fn build_sp3_772_fixture() -> (Vec<usize>, Vec<usize>, Vec<Real64>, Vec<Real64>) {
    const N_CELLS: usize = 772;
    let mut row_ptr = vec![0_usize; N_CELLS + 1];
    let mut col_idx = Vec::with_capacity(N_CELLS + 4);
    for i in 0..N_CELLS {
        col_idx.push(i);
        if i == 0 || i == 256 || i == 512 || i == 768 {
            col_idx.push(i + 1);
        }
        row_ptr[i + 1] = col_idx.len();
    }
    let nnz = row_ptr[N_CELLS];
    let vals: Vec<Real64> = (0..nnz * 4)
        .map(|k| {
            let v = u32::try_from((k % 17) + 1).unwrap_or(1);
            Real64::input(&format!("sv_{k}"), 0.01 * f64::from(v))
        })
        .collect();
    let x: Vec<Real64> = (0..N_CELLS * 2)
        .map(|i| {
            let v = u32::try_from((i % 13) + 1).unwrap_or(1);
            Real64::input(&format!("sx_{i}"), 0.02 * f64::from(v))
        })
        .collect();
    (row_ptr, col_idx, vals, x)
}

/// Checks CTA arrival-order independence for ticketed `sp3_bsr2x2_spmv_dot_alpha_f64`
/// across all `4! = 24` `S_4` permutations on a 4-block 772-cell fixture.
#[test]
fn opgraph_sp3_bsr2x2_spmv_dot_alpha_permuted_schedule_matches_cu() {
    let got = run_cpp("sp3_spmv_dot_alpha_permuted");
    assert_eq!(got["META"], "sp3_s4_perms=24");
    with_fresh_arena(|| {
        let (row_ptr, col_idx, vals, x) = build_sp3_772_fixture();
        let mut scalars = [Real64::constant(0.0); 8];
        scalars[K_SP3_SCALAR_RZ_CUR] = Real64::input("rz_cur", 2.5);
        let (y, part) = sp3_bsr2x2_spmv_dot_alpha_f64_mirror(
            772,
            4,
            &row_ptr,
            &col_idx,
            &vals,
            &x,
            &mut scalars,
        );
        assert_eq!(got["spmv_da_y_0"], y[0].sexpr());
        assert_eq!(got["spmv_da_y_1"], y[1].sexpr());
        assert_eq!(got["spmv_da_y_512"], y[512].sexpr());
        assert_eq!(got["spmv_da_y_1024"], y[1024].sexpr());
        assert_eq!(got["spmv_da_y_1536"], y[1536].sexpr());
        for i in 0..4 {
            assert_eq!(got[&format!("spmv_da_part_{i}")], part[i].sexpr());
        }
        assert_eq!(got["spmv_da_pap"], scalars[K_SP3_SCALAR_PAP].sexpr());
        assert_eq!(got["spmv_da_alpha"], scalars[K_SP3_SCALAR_ALPHA].sexpr());
        assert_eq!(got["spmv_da_iters"], scalars[6].sexpr());
        assert_eq!(got["spmv_da_done"], scalars[K_SP3_SCALAR_DONE_FLAG].sexpr());
    });
    println!(
        "[opgraph] sp3_bsr_kernels.cu sp3_bsr2x2_spmv_dot_alpha_f64: 24/24 S_4 perms + 13/13 DAGs identical"
    );
}

/// Checks exact DAG equality + disabled-lane skip isolation across all 6 lane-batched
/// `sp3_bsr_kernels.cu` variants on a 2D grid (`gridDim.y = 3`, `lane_on = [1, 0, 1]`):
/// `sp3_bsr2x2_spmv_dot_alpha_lanes_f64`, `sp3_pcg_update_p_lanes_f64`,
/// `sp3_group_scatter_rhs_lanes_f64`, `sp3_copy_lanes_f64`,
/// `sp3_update_phi0_group_lanes_f64`, and `sp3_compact_spmv_dot_alpha_lanes_f64`.
#[test]
fn opgraph_sp3_lanes_match_unmodified_cu() {
    let got = run_cpp("sp3_lanes");
    with_fresh_arena(|| {
        const LANES: usize = 3;
        const N_CELLS: usize = 2;
        const N_GROUPS: usize = 2;
        const GX: usize = 2;
        let lane_on = [true, false, true];
        let row_ptr = [0, 2, 4];
        let col_idx = [0, 1, 0, 1];
        let off_ptr = [0, 1, 2];
        let lower_end = [0, 2];
        let off_cols = [1, 0];

        for (l, &enabled) in lane_on.iter().enumerate().take(LANES) {
            let ls = format!("l{l}_");
            let l_u32 = u32::try_from(l).unwrap_or(0);
            let bias = 1.0 + 0.25 * f64::from(l_u32);
            let vals: Vec<Real64> = (0..16)
                .map(|k| {
                    let kv = u32::try_from(k + 1).unwrap_or(1);
                    Real64::input(&format!("{ls}v{k}"), 0.05 * f64::from(kv) * bias)
                })
                .collect();
            let mut p: Vec<Real64> = (0..4)
                .map(|i| {
                    let iv = u32::try_from(i + 1).unwrap_or(1);
                    Real64::input(&format!("{ls}p{i}"), 0.1 * f64::from(iv) * bias)
                })
                .collect();
            let mut ap: Vec<Real64> = (0..4)
                .map(|i| {
                    let iv = u32::try_from(i + l).unwrap_or(0);
                    Real64::input(&format!("{ls}ap{i}"), 9.0 + f64::from(iv))
                })
                .collect();
            let z: Vec<Real64> = (0..4)
                .map(|i| {
                    let iv = u32::try_from(i + 1).unwrap_or(1);
                    Real64::input(&format!("{ls}z{i}"), 0.3 * f64::from(iv) * bias)
                })
                .collect();
            let cp: Vec<Real64> = (0..4)
                .map(|i| {
                    let iv = u32::try_from(i + 1).unwrap_or(1);
                    Real64::input(&format!("{ls}cp{i}"), 0.2 * f64::from(iv) * bias)
                })
                .collect();
            let mut cap: Vec<Real64> = (0..4)
                .map(|i| {
                    let iv = u32::try_from(i + l).unwrap_or(0);
                    Real64::input(&format!("{ls}cap{i}"), 8.0 + f64::from(iv))
                })
                .collect();
            let mut bg: Vec<Real64> = (0..4)
                .map(|i| {
                    let iv = u32::try_from(i + l).unwrap_or(0);
                    Real64::input(&format!("{ls}bg{i}"), 7.0 + f64::from(iv))
                })
                .collect();
            let xg: Vec<Real64> = (0..4)
                .map(|i| {
                    let iv = u32::try_from(i + 1).unwrap_or(1);
                    Real64::input(&format!("{ls}xg{i}"), 0.4 * f64::from(iv) * bias)
                })
                .collect();
            let cvals: Vec<Real64> = (0..12)
                .map(|k| {
                    let kv = u32::try_from(k + 1).unwrap_or(1);
                    Real64::input(&format!("{ls}cv{k}"), 0.04 * f64::from(kv) * bias)
                })
                .collect();
            let copy_src: Vec<Real64> = (0..6)
                .map(|i| {
                    let iv = u32::try_from(i + l).unwrap_or(0);
                    Real64::input(&format!("{ls}cs{i}"), 1.0 + f64::from(iv))
                })
                .collect();
            let mut copy_dst: Vec<Real64> = (0..4)
                .map(|i| {
                    let iv = u32::try_from(i + l).unwrap_or(0);
                    Real64::input(&format!("{ls}cd{i}"), 6.0 + f64::from(iv))
                })
                .collect();
            let rhs_all: Vec<Real64> = (0..8)
                .map(|i| {
                    let iv = u32::try_from(i + 1).unwrap_or(1);
                    Real64::input(&format!("{ls}rh{i}"), 0.2 * f64::from(iv) * bias)
                })
                .collect();
            let mut x_all: Vec<Real64> = (0..8)
                .map(|i| {
                    let iv = u32::try_from(i + l).unwrap_or(0);
                    Real64::input(&format!("{ls}xa{i}"), 5.0 + f64::from(iv))
                })
                .collect();
            let vols = [
                Real64::input(&format!("{ls}vol0"), 1.5 * bias),
                Real64::input(&format!("{ls}vol1"), 2.0 * bias),
            ];
            let mat_vals = [Real64::input(&format!("{ls}mv0"), 0.3 * bias)];
            let mut phi0: Vec<Real64> = (0..4)
                .map(|i| {
                    let iv = u32::try_from(i).unwrap_or(0);
                    Real64::input(
                        &format!("{ls}ph{i}"),
                        0.5 + 0.2 * f64::from(iv) + f64::from(l_u32),
                    )
                })
                .collect();
            let mut sc_bsr = [Real64::constant(0.0); 8];
            let mut sc_cmp = [Real64::constant(0.0); 8];
            sc_bsr[K_SP3_SCALAR_RZ_CUR] = Real64::input(&format!("{ls}rz"), 2.0 * bias);
            sc_bsr[K_SP3_SCALAR_BETA] = Real64::input(&format!("{ls}beta"), 0.5 * bias);
            sc_cmp[K_SP3_SCALAR_RZ_CUR] = Real64::input(&format!("{ls}crz"), 1.5 * bias);

            if enabled {
                let (new_ap, _) = sp3_bsr2x2_spmv_dot_alpha_f64_mirror(
                    N_CELLS,
                    GX,
                    &row_ptr,
                    &col_idx,
                    &vals,
                    &p,
                    &mut sc_bsr,
                );
                ap = new_ap;
                sp3_pcg_update_p_dev_f64_mirror(&sc_bsr, &z, &mut p);
                bg = sp3_group_scatter_rhs_f64_mirror(
                    N_CELLS,
                    N_GROUPS,
                    1,
                    &rhs_all,
                    &vols,
                    &[0, 1],
                    &[0, 0, 1, 1, 1],
                    &[0],
                    &mat_vals,
                    &phi0,
                );
                copy_dst = sp3_copy_lane_f64_mirror(&copy_src, 2, 4);
                sp3_update_phi0_group_f64_mirror(N_CELLS, 1, &xg, &mut phi0, &mut x_all);
                let (new_cap, _) = sp3_compact_spmv_dot_alpha_f64_mirror(
                    N_CELLS,
                    GX,
                    &off_ptr,
                    &lower_end,
                    &off_cols,
                    &cvals,
                    &cp,
                    &mut sc_cmp,
                );
                cap = new_cap;
            }

            let pfx = format!("l{l}_");
            for i in 0..4 {
                assert_eq!(got[&format!("{pfx}ap_{i}")], ap[i].sexpr());
                assert_eq!(got[&format!("{pfx}p_{i}")], p[i].sexpr());
                assert_eq!(got[&format!("{pfx}bg_{i}")], bg[i].sexpr());
                assert_eq!(got[&format!("{pfx}cd_{i}")], copy_dst[i].sexpr());
                assert_eq!(got[&format!("{pfx}cap_{i}")], cap[i].sexpr());
                assert_eq!(got[&format!("{pfx}ph_{i}")], phi0[i].sexpr());
            }
            for i in 0..8 {
                assert_eq!(got[&format!("{pfx}xa_{i}")], x_all[i].sexpr());
                assert_eq!(got[&format!("{pfx}scb_{i}")], sc_bsr[i].sexpr());
                assert_eq!(got[&format!("{pfx}scc_{i}")], sc_cmp[i].sexpr());
            }
        }
    });
    println!(
        "[opgraph] sp3_bsr_kernels.cu lanes (6 kernels, gy=3, lane_on=[1,0,1]): 144/144 DAGs + disabled-lane skip identical"
    );
}

/// Checks exact DAG + branch-trace equality on unmodified `moc_sweep_ray_batch_f64`
/// from `moc_2d_kernels.cu` across both `tau > 0.0` attenuation and `tau == 0.0` void skip.
#[test]
fn opgraph_moc_2d_sweep_matches_unmodified_cu() {
    let got = run_cpp("moc_2d_sweep");
    with_fresh_arena(|| {
        let ray_offsets = [0, 2, 3];
        let seg_fsr_ids = [0, 1, 1];
        let seg_lengths = [
            Real64::input("len_0", 0.5),
            Real64::input("len_1", 0.25),
            Real64::input("len_2", 0.4),
        ];
        let ray_weights = [Real64::input("rw_0", 0.05), Real64::input("rw_1", 0.08)];
        let fsr_sig_t = [Real64::input("st_0", 0.4), Real64::input("st_1", 0.0)];
        let fsr_q_bar = [Real64::input("qb_0", 1.2), Real64::input("qb_1", 0.5)];
        let inv_sin_theta = Real64::input("ist", 1.85);
        let psi_in = [Real64::input("psi_0", 2.0), Real64::input("psi_1", 1.5)];
        let (psi_out, seg_delta) = moc_sweep_ray_batch_f64_mirror(
            &ray_offsets,
            &seg_fsr_ids,
            &seg_lengths,
            &ray_weights,
            &fsr_sig_t,
            &fsr_q_bar,
            inv_sin_theta,
            &psi_in,
        );
        for (i, w) in psi_out.iter().enumerate() {
            assert_eq!(
                got[&format!("moc_psi_{i}")],
                w.sexpr(),
                "moc_psi_{i} mismatch"
            );
        }
        for (i, w) in seg_delta.iter().enumerate() {
            assert_eq!(
                got[&format!("moc_seg_{i}")],
                w.sexpr(),
                "moc_seg_{i} mismatch"
            );
        }
        let trace = branch_trace();
        assert_eq!(
            got["TRACE:moc_2d_sweep"], trace,
            "branch-decision trace mismatch on moc_2d_sweep"
        );
        assert!(
            trace.contains(">T") && trace.contains(">F"),
            "expected both tau > 0 (>T) and tau == 0 (>F) branches in trace: {trace}"
        );
    });
    println!(
        "[opgraph] moc_2d_kernels.cu moc_sweep_ray_batch_f64: 5/5 DAGs + (>T/>F) branch trace bit-identical"
    );
}

/// Verifies that 3 toy mutations and 10 live `.cu` mirror mutations (swapped operands,
/// reversed inter-block summation, ascending Ozaki diagonal order, fused PCG operand
/// swaps, and reversed ticketed block reduction order) are rejected by exact DAG equality.
#[test]
fn opgraph_negative_mutations_are_caught() {
    let got = run_cpp("neg_mutations");
    assert_eq!(got["MUT:swapped_mul"], "CAUGHT");
    assert_eq!(got["MUT:reassociated_add"], "CAUGHT");
    assert_eq!(got["MUT:arrival_order_dot"], "CAUGHT");

    // 1. cmfd_scale_f64: swap operand order (alpha * v instead of v * alpha).
    let sc = run_cpp("cmfd_scale");
    with_fresh_arena(|| {
        let alpha = Real64::input("alpha", 1.75);
        let mut xs: Vec<Real64> = (0..4)
            .map(|i| Real64::input(&format!("x{i}"), 2.0 - 0.25 * f64::from(i)))
            .collect();
        for v in &mut xs {
            *v = alpha * *v;
        }
        assert_ne!(
            sc["scale_0"],
            xs[0].sexpr(),
            "swapped cmfd_scale operand must be caught"
        );
    });

    // 2. cmfd_fission_f64: swap scalar constant order (q * -2.0 instead of -2.0 * q).
    let fiss = run_cpp("cmfd_fission");
    with_fresh_arena(|| {
        let vols: Vec<Real64> = (0..4)
            .map(|i| Real64::input(&format!("v{i}"), 1.0 + 0.25 * f64::from(i)))
            .collect();
        let prod: Vec<Real64> = (0..8)
            .map(|i| Real64::input(&format!("p{i}"), 0.1 + 0.05 * f64::from(i)))
            .collect();
        let emit: Vec<Real64> = (0..8)
            .map(|i| Real64::input(&format!("e{i}"), if i % 2 == 0 { 0.7 } else { 0.3 }))
            .collect();
        let x: Vec<Real64> = (0..16)
            .map(|i| Real64::input(&format!("x{i}"), 0.5 + 0.1 * f64::from(i)))
            .collect();
        let mut ym = cmfd_fission_mirror(4, 2, &vols, &prod, &emit, &x);
        ym[1] = ym[0] * Real64::constant(-2.0);
        assert_ne!(
            fiss["fiss_1"],
            ym[1].sexpr(),
            "swapped cmfd_fission factor must be caught"
        );
    });

    // 3. coarse_dot3_last_block: reverse inter-block summation order.
    let dot = run_cpp("cmfd_dot3_permuted");
    with_fresh_arena(|| {
        let a: Vec<Real64> = (0..1024)
            .map(|i| Real64::input(&format!("a{i}"), 0.01 * f64::from(i + 1)))
            .collect();
        let b: Vec<Real64> = (0..1024)
            .map(|i| Real64::input(&format!("b{i}"), 0.02 * f64::from(i + 1)))
            .collect();
        let mut partials = Vec::new();
        for blk in 0..4_usize {
            let s = blk * 256;
            partials.push(blocked_dot3_mirror(&a[s..s + 256], &b[s..s + 256])[0]);
        }
        let mut rev_sum = Real64::constant(0.0);
        for p in partials.into_iter().rev() {
            rev_sum += p;
        }
        assert_ne!(
            dot["dot4_aa"],
            rev_sum.sexpr(),
            "reversed inter-block dot3 sum must be caught"
        );
    });

    // 4. subchannel_th.cu: swap final MOX k100 * k_mult operand order.
    let sc = run_cpp("subchannel_th");
    with_fresh_arena(|| {
        let x_stoich = Real64::input("x_stoich", 0.02);
        let porosity = Real64::input("porosity", 0.05);
        let bu0 = Real64::input("bu0", 0.0);
        let ks1 = Real64::input("ks1", 1.0);
        let t_fresh = Real64::input("t_fresh", 1500.0);
        let mc_fresh = subchannel_make_mox_k_consts_mirror(x_stoich, porosity, bu0, ks1);
        let inv_t = Real64::constant(1.0) / t_fresh;
        let inv_sqrt_t = Real64::constant(1.0) / t_fresh.sqrt();
        let k100 = Real64::constant(1.1579) / (mc_fresh.a + mc_fresh.c * t_fresh)
            + Real64::constant(2.3434e11)
                * (Real64::constant(-16350.0) * inv_t).exp()
                * (inv_t * inv_t)
                * inv_sqrt_t;
        let swapped = mc_fresh.k_mult * k100;
        assert_ne!(
            sc["sc_mox_fresh"],
            swapped.sexpr(),
            "swapped subchannel_th MOX k(T) operand must be caught"
        );
    });

    // 5. atg_int8_kernels.cu: accumulate Ozaki diagonals ascending instead of descending.
    let oz = run_cpp("atg_ozaki");
    let (a_packed, b_packed, exp_a, exp_b) = ozaki_fixture();
    let diag_accs = ozaki_cell0_diag_accs(&a_packed, &b_packed);
    let eval_cell0_order = |order: [usize; 3]| -> String {
        with_fresh_arena(|| {
            let inv_127_sq = Real64::constant(1.0 / (127.0 * 127.0));
            let mut sum = Real64::constant(0.0);
            for d in order {
                let diag_i32 = i32::try_from(d).unwrap_or(0);
                let scale = inv_127_sq.ldexp(exp_a[0] + exp_b[0] - 7 * diag_i32);
                sum += Real64::constant(f64::from(diag_accs[d])) * scale;
            }
            sum.sexpr()
        })
    };
    assert_eq!(
        oz["ozaki_b_0"],
        eval_cell0_order([2, 1, 0]),
        "descending cell-0 control must match live atg_ozaki"
    );
    assert_ne!(
        oz["ozaki_b_0"],
        eval_cell0_order([0, 1, 2]),
        "ascending Ozaki diagonal order must be caught"
    );

    // 6. sp3_bsr_kernels.cu: swap b[0]*x0 + b[1]*x1 operand order in BSR 2x2 SpMV.
    let spmv = run_cpp("sp3_bsr2x2_spmv");
    with_fresh_arena(|| {
        let row_ptr = [0, 2, 4];
        let col_idx = [0, 1, 0, 1];
        let vals: Vec<Real64> = (0..16)
            .map(|k| Real64::input(&format!("v_{k}"), 0.05 * f64::from(k + 1)))
            .collect();
        let x: Vec<Real64> = (0..4)
            .map(|i| Real64::input(&format!("x_{i}"), 0.1 * f64::from(i + 1)))
            .collect();
        let mut acc0 = Real64::constant(0.0);
        for k in row_ptr[0]..row_ptr[1] {
            let col2 = col_idx[k] * 2;
            let b = &vals[k * 4..k * 4 + 4];
            acc0 += b[1] * x[col2 + 1] + b[0] * x[col2];
        }
        assert_ne!(
            spmv["y_0"],
            acc0.sexpr(),
            "swapped sp3_bsr2x2_spmv operand order must be caught"
        );
    });

    // 7. sp3_pcg_update_p_dev_f64: swap operands in p = z + beta * p (with positive control).
    let pipe = run_cpp("sp3_pcg_pipeline");
    with_fresh_arena(|| {
        let row_ptr = [0, 2, 4];
        let col_idx = [0, 1, 0, 1];
        let vals: Vec<Real64> = (0..16)
            .map(|k| Real64::input(&format!("pv_{k}"), 0.05 * f64::from(k + 1)))
            .collect();
        let diag_inv: Vec<Real64> = (0..8)
            .map(|k| Real64::input(&format!("pd_{k}"), 0.25 + 0.1 * f64::from(k)))
            .collect();
        let b: Vec<Real64> = (0..4)
            .map(|i| Real64::input(&format!("pb_{i}"), 1.0 + 0.5 * f64::from(i)))
            .collect();
        let mut xw: Vec<Real64> = (0..4)
            .map(|i| Real64::input(&format!("px_{i}"), 0.2 + 0.1 * f64::from(i)))
            .collect();
        let (mut rw, _zw, pw, part_warm) = sp3_pcg_init_res_precond_f64_f64_mirror(
            2, false, 2, &row_ptr, &col_idx, &vals, &diag_inv, &b, &mut xw,
        );
        let tol = Real64::input("ptol", 1.0e-6);
        let mut scalars = sp3_pcg_init_scalars_tol_f64_mirror(2, tol, &part_warm);
        let (ap, part_pap) = sp3_bsr2x2_spmv_and_dot_dev_f64_mirror(
            2, 2, &row_ptr, &col_idx, &vals, &pw, &scalars,
        );
        sp3_pcg_finalize_alpha_f64_mirror(2, &part_pap, &mut scalars);
        let thr_low = Real64::input("thr_low", 1.0e-20);
        let r0_before = rw[0];
        let alpha = scalars[K_SP3_SCALAR_ALPHA];
        let (xr_z, _) = sp3_pcg_xr_precond_dots_beta_f64_f64_mirror(
            2,
            2,
            false,
            thr_low,
            &diag_inv,
            &pw,
            &ap,
            &mut scalars,
            &mut xw,
            &mut rw,
        );
        let beta = scalars[K_SP3_SCALAR_BETA];

        // Positive controls matching live C++.
        let ctrl_p0 = xr_z[0] + beta * pw[0];
        assert_eq!(
            pipe["pu_p_0"],
            ctrl_p0.sexpr(),
            "positive control for p = z + beta * p must match live C++"
        );
        let ctrl_r0 = r0_before - alpha * ap[0];
        assert_eq!(
            pipe["xr_run_r_0"],
            ctrl_r0.sexpr(),
            "positive control for r = r - alpha * ap must match live C++"
        );

        // Mutation 7: swapped p = beta * p + z.
        let mut_p0 = beta * pw[0] + xr_z[0];
        assert_ne!(
            pipe["pu_p_0"],
            mut_p0.sexpr(),
            "swapped p = beta * p + z must be caught"
        );

        // Mutation 8: swapped r = r - ap * alpha.
        let mut_r0 = r0_before - ap[0] * alpha;
        assert_ne!(
            pipe["xr_run_r_0"],
            mut_r0.sexpr(),
            "swapped r = r - ap * alpha must be caught"
        );
    });

    // 9. sp3_bsr2x2_spmv_dot_alpha_f64: reversed block reduction order (with positive control).
    let da = run_cpp("sp3_spmv_dot_alpha_permuted");
    with_fresh_arena(|| {
        let (row_ptr, col_idx, vals, x) = build_sp3_772_fixture();
        let mut scalars = [Real64::constant(0.0); 8];
        scalars[K_SP3_SCALAR_RZ_CUR] = Real64::input("rz_cur", 2.5);
        let (_y, part) = sp3_bsr2x2_spmv_dot_alpha_f64_mirror(
            772,
            4,
            &row_ptr,
            &col_idx,
            &vals,
            &x,
            &mut scalars,
        );
        let reduce_order = |order: [usize; 4]| -> String {
            let mut sdata = [Real64::constant(0.0); 256];
            for (tid, &blk) in order.iter().enumerate() {
                sdata[tid] = Real64::constant(0.0) + part[blk];
            }
            sp3_block_reduce_sum_256_mirror(&sdata).sexpr()
        };
        assert_eq!(
            da["spmv_da_pap"],
            reduce_order([0, 1, 2, 3]),
            "positive control ascending block reduction must match live C++"
        );
        assert_ne!(
            da["spmv_da_pap"],
            reduce_order([3, 2, 1, 0]),
            "reversed ticketed block reduction order must be caught"
        );
    });

    // 10. moc_2d_kernels.cu: swap delta_psi * weight operands.
    let moc = run_cpp("moc_2d_sweep");
    with_fresh_arena(|| {
        let len_0 = Real64::input("len_0", 0.5);
        let rw_0 = Real64::input("rw_0", 0.05);
        let st_0 = Real64::input("st_0", 0.4);
        let qb_0 = Real64::input("qb_0", 1.2);
        let ist = Real64::input("ist", 1.85);
        let psi_0 = Real64::input("psi_0", 2.0);
        let tau = st_0 * len_0 * ist;
        let one_minus_exp = Real64::constant(1.0) - (-tau).exp();
        let delta = psi_0 - qb_0;
        let delta_psi = delta * one_minus_exp;
        let swapped = (rw_0 * delta_psi) / st_0;
        assert_ne!(
            moc["moc_seg_0"],
            swapped.sexpr(),
            "swapped moc_2d_kernels delta_psi * weight must be caught"
        );
    });

    // 11. Branch-trace sensitivity: flipped comparison outcome must alter branch trace.
    let base_trace = with_fresh_arena(|| {
        let a = Real64::input("a", 1.0);
        let b = Real64::input("b", 2.0);
        let _ = a < b;
        branch_trace()
    });
    let flipped_trace = with_fresh_arena(|| {
        let a = Real64::input("a", 3.0);
        let b = Real64::input("b", 2.0);
        let _ = a < b;
        branch_trace()
    });
    assert_ne!(
        base_trace, flipped_trace,
        "divergent branch outcome must change branch_trace()"
    );

    println!(
        "[opgraph] negative mutation tests: 3/3 toy + 10/10 live .cu mirror mutations + branch-trace divergence caught"
    );
}
