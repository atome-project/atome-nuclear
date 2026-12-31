// SPDX-License-Identifier: MIT
//! Standalone generator exporting bit-exact `(mantissa, exponent)` pairs (`v = m * 2^e`)
//! for all 64 x 10 Carbajo (2001) fresh-MOX Chebyshev coefficients (`x_stoich = 0.02`,
//! `p_porosity = 0.05`, `bu = 0.0`) into `rocq/theories/MoxKCoeffs.v` so Rocq checks the
//! exact IEEE-754 bit patterns used in Rust. Uses pure-Rust `libm`
//! (`default-features = false`) for bit-identical output across macOS/Linux
//! and x86_64/arm64.
//!
//! Usage:
//!   cargo run --manifest-path scripts/export_mox_k/Cargo.toml            # regenerate
//!   cargo run --manifest-path scripts/export_mox_k/Cargo.toml -- --check # CI drift check

use std::fmt::Write as _;
use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use sha2::{Digest, Sha256};

// - constants section                                                                - //

/// Nominal oxygen-to-metal stoichiometry deviation `x` (`O/M = 2 - x`).
const X_STOICH: f64 = 0.02;
/// Nominal fresh MOX fuel fractional porosity.
const P_POROSITY: f64 = 0.05;
/// Number of uniform temperature panels partitioning `[T_MIN, T_MAX]`.
const N_PANELS: usize = 64;
/// Number of Chebyshev coefficients per panel (degree `9` + `1`).
const DEG_P1: usize = 10;
/// Lower temperature bound of the tabulated MOX conductivity domain [K].
const T_MIN: f64 = 298.15;
/// Upper temperature bound of the tabulated MOX conductivity domain [K].
const T_MAX: f64 = 3100.0;

// - errors section                                                                   - //

#[derive(Debug)]
enum ExportMoxError {
    Usage(String),
    Io(String),
    Validation(String),
    Format(core::fmt::Error),
}

impl core::fmt::Display for ExportMoxError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Usage(msg) | Self::Io(msg) | Self::Validation(msg) => f.write_str(msg),
            Self::Format(err) => write!(f, "format error: {err}"),
        }
    }
}

impl ExportMoxError {
    fn exit_code(&self) -> ExitCode {
        match self {
            Self::Usage(_) => ExitCode::from(2),
            Self::Validation(_) => ExitCode::from(3),
            Self::Io(_) | Self::Format(_) => ExitCode::from(1),
        }
    }
}

// - functions section                                                                - //

/// Evaluates the analytic Carbajo (2001) fresh-MOX thermal conductivity correlation
/// (`x_stoich = 0.02`, `p_porosity = 0.05`, zero burnup) in exact IEEE-754 `f64` order.
fn eval_mox_k_analytic(t_k: f64) -> f64 {
    let f_por = (1.0 - P_POROSITY) / (1.0 + 2.0 * P_POROSITY);
    let a_x = (57.0 / 20.0) * X_STOICH + (7.0 / 200.0);
    let c_x = (-143.0 / 200_000.0) * X_STOICH + (143.0 / 500_000.0);
    let phonon = (11_579.0 / 10_000.0) / (a_x + c_x * t_k);
    let elec =
        234_340_000_000.0 * libm::exp(-16_350.0 / t_k) / (t_k * t_k * libm::sqrt(t_k));
    (phonon + elec) * f_por
}

/// Decomposes any finite `f64` into exact integer `(m, e)` such that `v == m * 2^e`.
fn f64_to_exact_dyadic(v: f64) -> Result<(i64, i32), ExportMoxError> {
    if !v.is_finite() {
        return Err(ExportMoxError::Validation(format!(
            "expected finite f64, got {v}"
        )));
    }
    let bits = v.to_bits();
    let sign: i64 = if (bits >> 63) != 0 { -1 } else { 1 };
    let exp_bits = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1_u64 << 52) - 1);
    if exp_bits == 0 {
        // Subnormal (or signed zero): fixed exponent -1074 with no implicit leading 1 bit.
        if frac == 0 {
            return Ok((0, 0));
        }
        Ok((sign * (frac as i64), -1074))
    } else {
        // Normal IEEE-754 binary64: restore implicit leading 1 bit and remove bias + 52.
        let mant = ((1_u64 << 52) | frac) as i64;
        Ok((sign * mant, exp_bits - 1023 - 52))
    }
}

/// Evaluates `m * 2^e` back to `f64` and verifies exact bit equality (up to `-0.0` vs `+0.0`).
fn verify_roundtrip(v: f64, m: i64, e: i32) -> Result<(), ExportMoxError> {
    if v == 0.0 {
        if m != 0 {
            return Err(ExportMoxError::Validation(format!(
                "zero dyadic roundtrip mismatch: m={m}"
            )));
        }
        return Ok(());
    }
    let recon = libm::ldexp(m as f64, e);
    if v.to_bits() != recon.to_bits() {
        return Err(ExportMoxError::Validation(format!(
            "dyadic roundtrip mismatch for {v:e}: ({m}, {e}) -> {recon:e}"
        )));
    }
    Ok(())
}

/// Returns the lowercase hexadecimal SHA-256 digest of `bytes`.
fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

/// Computes exact `coeffs[p][k]` by projecting [`eval_mox_k_analytic`] onto `T_0..T_9`
/// via Gauss-Chebyshev nodes across all 64 uniform temperature panels.
fn build_coeffs_exact() -> [[f64; DEG_P1]; N_PANELS] {
    let mut coeffs = [[0.0_f64; DEG_P1]; N_PANELS];
    let dt = (T_MAX - T_MIN) / 64.0;
    let pi = core::f64::consts::PI;
    // Precompute the 10 Gauss-Chebyshev nodes on `[-1, 1]`.
    let mut nodes = [0.0_f64; DEG_P1];
    for (j, slot) in nodes.iter_mut().enumerate() {
        let jf = f64::from(u32::try_from(j).unwrap_or(0));
        *slot = libm::cos(pi * (jf + 0.5) / 10.0);
    }
    for (seg, seg_c) in coeffs.iter_mut().enumerate() {
        let sf = f64::from(u32::try_from(seg).unwrap_or(0));
        let a = T_MIN + sf * dt;
        let b = if seg + 1 == N_PANELS { T_MAX } else { a + dt };
        let mid = f64::midpoint(a, b);
        let half = 0.5 * (b - a);
        let mut fvals = [0.0_f64; DEG_P1];
        for j in 0..DEG_P1 {
            let t = (mid + half * nodes[j]).clamp(T_MIN, T_MAX);
            fvals[j] = eval_mox_k_analytic(t);
        }
        // Discrete cosine transform (DCT-II) projecting samples onto `T_0..T_9`.
        for (k, ck) in seg_c.iter_mut().enumerate() {
            let kf = f64::from(u32::try_from(k).unwrap_or(0));
            let mut sum = 0.0_f64;
            for (j, &fv) in fvals.iter().enumerate() {
                let jf = f64::from(u32::try_from(j).unwrap_or(0));
                sum += fv * libm::cos(pi * kf * (jf + 0.5) / 10.0);
            }
            *ck = if k == 0 { 0.1 * sum } else { 0.2 * sum };
        }
    }
    coeffs
}

/// Evaluates a degree-9 Chebyshev panel at mapped coordinate `u in [-1, 1]` using
/// Clenshaw's backward recurrence.
fn eval_clenshaw(c: &[f64; DEG_P1], u: f64) -> f64 {
    let two_u = 2.0 * u;
    let mut b1 = 0.0_f64;
    let mut b2 = 0.0_f64;
    for &ck in c[1..].iter().rev() {
        let b0 = two_u * b1 - b2 + ck;
        b2 = b1;
        b1 = b0;
    }
    u * b1 - b2 + c[0]
}

/// Renders the generated `rocq/theories/MoxKCoeffs.v` module containing exact dyadic
/// `(m, e)` pairs, the SHA-256 digest header, and structural length lemmas.
fn render_mox_k_v(
    coeffs: &[[f64; DEG_P1]; N_PANELS],
    digest: &str,
) -> Result<String, ExportMoxError> {
    let mut out = String::new();
    writeln!(out, "(* SPDX-License-Identifier: MIT *)")
        .map_err(ExportMoxError::Format)?;
    writeln!(out, "(* GENERATED FILE -- do not edit by hand. *)")
        .map_err(ExportMoxError::Format)?;
    writeln!(
        out,
        "(* Source : Carbajo (2001) fresh-MOX Chebyshev table (scripts/export_mox_k) *)"
    )
    .map_err(ExportMoxError::Format)?;
    writeln!(
        out,
        "(* State  : x_stoich = 0.02, p_porosity = 0.05, bu_gwd_thm = 0.0 *)"
    )
    .map_err(ExportMoxError::Format)?;
    writeln!(
        out,
        "(* Domain : [298.15, 3100.0] K, 64 uniform panels, degree 9 (10 coeffs/panel) *)"
    )
    .map_err(ExportMoxError::Format)?;
    writeln!(out, "(* SHA256 (640 x f64 LE bytes): {digest} *)")
        .map_err(ExportMoxError::Format)?;
    writeln!(
        out,
        "(* Regenerate via: cargo run --manifest-path scripts/export_mox_k/Cargo.toml *)"
    )
    .map_err(ExportMoxError::Format)?;
    writeln!(out).map_err(ExportMoxError::Format)?;
    writeln!(out, "From Stdlib Require Import Utf8 ZArith List.")
        .map_err(ExportMoxError::Format)?;
    writeln!(out, "Import ListNotations.").map_err(ExportMoxError::Format)?;
    writeln!(out, "Open Scope Z_scope.").map_err(ExportMoxError::Format)?;
    writeln!(out).map_err(ExportMoxError::Format)?;
    writeln!(
        out,
        "(* - constants section                                                      - *)"
    )
    .map_err(ExportMoxError::Format)?;
    writeln!(out).map_err(ExportMoxError::Format)?;
    writeln!(
        out,
        "(* Exact IEEE-754 binary64 encoding: (m, e) represents m * 2^e bit-for-bit. *)"
    )
    .map_err(ExportMoxError::Format)?;
    writeln!(
        out,
        "Definition mox_k_panels_dyadic : list (list (Z * Z)) := ["
    )
    .map_err(ExportMoxError::Format)?;
    for (p, row) in coeffs.iter().enumerate() {
        write!(out, "  [ ").map_err(ExportMoxError::Format)?;
        for (k, &v) in row.iter().enumerate() {
            let (m, e) = f64_to_exact_dyadic(v)?;
            verify_roundtrip(v, m, e)?;
            let sep = if k + 1 == DEG_P1 { " " } else { "; " };
            let ms = if m < 0 {
                format!("({m})")
            } else {
                format!("{m}")
            };
            let es = if e < 0 {
                format!("({e})")
            } else {
                format!("{e}")
            };
            write!(out, "({ms}, {es}){sep}").map_err(ExportMoxError::Format)?;
        }
        let end = if p + 1 == N_PANELS { " ]" } else { " ];" };
        writeln!(out, "{end}").map_err(ExportMoxError::Format)?;
    }
    writeln!(out, "].").map_err(ExportMoxError::Format)?;
    writeln!(out).map_err(ExportMoxError::Format)?;
    writeln!(
        out,
        "(* - lemmas section                                                         - *)"
    )
    .map_err(ExportMoxError::Format)?;
    writeln!(out).map_err(ExportMoxError::Format)?;
    writeln!(
        out,
        "(* Structural check: table contains exactly 64 uniform temperature panels. *)"
    )
    .map_err(ExportMoxError::Format)?;
    writeln!(
        out,
        "Lemma mox_k_coeffs_panel_count : length mox_k_panels_dyadic = 64%nat."
    )
    .map_err(ExportMoxError::Format)?;
    writeln!(out, "Proof. reflexivity. Qed.").map_err(ExportMoxError::Format)?;
    writeln!(out).map_err(ExportMoxError::Format)?;
    writeln!(
        out,
        "(* Structural check: every panel contains degree-9 + 1 = 10 coefficients. *)"
    )
    .map_err(ExportMoxError::Format)?;
    writeln!(out, "Lemma mox_k_coeffs_all_len10 :").map_err(ExportMoxError::Format)?;
    writeln!(
        out,
        "  Forall (λ row, length row = 10%nat) mox_k_panels_dyadic."
    )
    .map_err(ExportMoxError::Format)?;
    writeln!(out, "Proof. repeat constructor. Qed.").map_err(ExportMoxError::Format)?;
    Ok(out)
}

// - main section                                                                     - //

fn run_export() -> Result<Option<String>, ExportMoxError> {
    let mut check_only = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--check" => check_only = true,
            "-h" | "--help" => {
                return Ok(Some(
                    "usage: export_mox_k [--check]\n\
                     Regenerates rocq/theories/MoxKCoeffs.v or checks freshness."
                        .to_owned(),
                ));
            }
            other => {
                return Err(ExportMoxError::Usage(format!(
                    "unknown flag '{other}' (usage: export_mox_k [--check])"
                )));
            }
        }
    }
    let coeffs = build_coeffs_exact();

    // Cross-check Chebyshev Clenshaw evaluation against the analytic correlation.
    let dt = (T_MAX - T_MIN) / 64.0;
    for (seg, seg_coeffs) in coeffs.iter().enumerate().take(N_PANELS) {
        let sf = seg as f64;
        let a = T_MIN + sf * dt;
        let b = if seg + 1 == N_PANELS { T_MAX } else { a + dt };
        for frac in [0.1_f64, 0.37_f64, 0.5_f64, 0.73_f64, 0.9_f64] {
            let t = a + frac * (b - a);
            let u = (2.0 * t - (a + b)) / (b - a);
            let got = eval_clenshaw(seg_coeffs, u);
            let want = eval_mox_k_analytic(t);
            if (got - want).abs() > 1.0e-12 {
                return Err(ExportMoxError::Validation(format!(
                    "panel {seg} mismatch at T={t}: {got} vs {want}"
                )));
            }
        }
    }

    let mut raw_bytes = Vec::with_capacity(N_PANELS * DEG_P1 * 8);
    for row in &coeffs {
        for &c in row {
            raw_bytes.extend_from_slice(&c.to_le_bytes());
        }
    }
    let digest = sha256_hex(&raw_bytes);
    let expected = render_mox_k_v(&coeffs, &digest)?;

    let out_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../rocq/theories/MoxKCoeffs.v");

    if check_only {
        let actual = fs::read_to_string(&out_path).map_err(|err| {
            ExportMoxError::Io(format!("cannot read {}: {err}", out_path.display()))
        })?;
        if actual != expected {
            return Err(ExportMoxError::Validation(format!(
                "{} drifted from Carbajo (2001) generator (expected sha256={digest}); \
                 regenerate via `cargo run --manifest-path scripts/export_mox_k/Cargo.toml`",
                out_path.display()
            )));
        }
        println!(
            "PASS: {} is fresh (64 panels x 10 coeffs, sha256={digest})",
            out_path.display()
        );
        return Ok(None);
    }

    fs::write(&out_path, expected).map_err(|err| {
        ExportMoxError::Io(format!("cannot write {}: {err}", out_path.display()))
    })?;
    println!(
        "Wrote {} (64 panels x 10 coeffs, sha256={digest})",
        out_path.display()
    );
    Ok(None)
}

/// Builds and cross-checks the 64x10 coefficient table against [`eval_mox_k_analytic`],
/// then either checks `rocq/theories/MoxKCoeffs.v` for drift (`--check`) or rewrites it.
fn main() -> ExitCode {
    match run_export() {
        Ok(Some(msg)) => {
            println!("{msg}");
            ExitCode::SUCCESS
        }
        Ok(None) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("FAIL: {err}");
            err.exit_code()
        }
    }
}
