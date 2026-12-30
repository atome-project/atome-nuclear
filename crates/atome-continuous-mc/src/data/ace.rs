// SPDX-License-Identifier: MIT

//! # ACE — independent CE ingestion path (qualification anchor)
//!
//! Independent ASCII Type-1 continuous-energy neutron ACE reader
//! ([`AsciiAceReader`]) and bundle-vs-ACE cross-validator
//! ([`PathCrossValidator`]), verified against SHA-256-sealed offline fixtures.
//!
//! ## Parser contract ([`AsciiAceReader`])
//!
//! - Input is one ASCII, type-1 continuous-energy neutron ACE table with
//!   either a legacy 1.0 header (`HZ`/`AW0`/`TZ`/`HD` + comment + `IZ`/`AW`
//!   pairs) or a modern `2.0.0`/`2.0.1` header. Binary tables, XSDIR files,
//!   non-neutron table suffixes, and multi-file concatenations are rejected.
//! - Parses `NXS(1..=16)`, `JXS(1..=32)`, and `XSS(1..=NXS(1))` with strictly
//!   checked offset arithmetic and non-overlapping block claims; never infers
//!   block positions from fixed line numbers.
//! - Extracts the `ESZ` energy grid (converted `MeV` → eV via [`MEV_TO_EV`]),
//!   `MT=1` (total) and `MT=2` (elastic) from `ESZ`, and `MT=18` (fission) /
//!   `MT=102` (capture) from `MTR`/`LSIG`/`SIG`, zero-padding partial-grid
//!   reactions (`IE > 1` or `IE - 1 + NE < NES`) onto the full energy grid.
//! - Fails closed ([`McDataError::Ace`]) on any present unsupported block
//!   (`JXS(2)` `NU`, `JXS(8..=11)` `LAND`/`AND`/`LDLW`/`DLW`, `JXS(12..=20)`
//!   photon blocks, `JXS(21)` `FIS`, `JXS(23)` `LUNR` URR probability tables,
//!   `JXS(24..=32)` delayed-neutron/secondary/extension blocks), unsupported
//!   MTR channels, truncated `XSS`, trailing garbage, non-finite/negative xs,
//!   non-increasing energy grid, `AWR <= 0`, or out-of-range temperature
//!   (`TZ / KB_MEV_PER_K`). Arbitrary bytes never panic.
//!
//! ## Cross-validation contract ([`PathCrossValidator`])
//!
//! Compares `MT` 1, 2, 102 (and 18 when fissile) on the union of bundle and
//! ACE grid energies within their common overlap via streaming linear
//! interpolation (bit-identical to [`crate::data::xs::TableLookup`]). Relative
//! difference is `|a - b| / max(|a|, |b|, 1e-30)`. Missing nuclides,
//! temperatures, channels, disjoint grids, empty comparisons, and non-finite
//! values fail closed. [`CrossValidate::validate`] applies a caller-supplied
//! fixture tolerance.
//!
//! ```
//! use atome_continuous_mc::data::ace::{
//!     AceReader, AsciiAceReader, CrossValidate, PathCrossValidator,
//! };
//! use atome_continuous_mc::data::bundle::{BundleReader, Hdf5BundleReader};
//! use atome_continuous_mc::data::error::McDataError;
//! use std::path::Path;
//!
//! # fn main() -> Result<(), McDataError> {
//! let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
//! let bundle = Hdf5BundleReader.open(&dir.join("ce/bundle.h5"))?;
//! let ace_bytes = std::fs::read(dir.join("ace/u238_300k.ace"))
//!     .map_err(|e| McDataError::Ace(e.to_string()))?;
//! let ace = AsciiAceReader.parse(&ace_bytes)?;
//! let report = PathCrossValidator.compare(&bundle, &ace, 300.0)?;
//! PathCrossValidator.validate(&report, 1.0e-8)?;
//! assert_eq!(report.nuclide, "U-238");
//! assert!(report.points >= 1312);
//! # Ok(())
//! # }
//! ```

use crate::data::bundle::Bundle;
use crate::data::error::McDataError;
use crate::data::schema::{
    DOPPLER_MAX_K, DOPPLER_MIN_K, ReactionChannel, TemperatureTable, format_nuclide_name,
    validate_table_slices,
};

// - constants section                                                                - //

/// Boltzmann constant in `MeV/K` used to convert ACE `TZ` (`MeV`) to Kelvin.
pub const KB_MEV_PER_K: f64 = 8.617_333_262e-11;

/// Conversion factor from ACE energies (`MeV`) to schema energies (eV).
pub const MEV_TO_EV: f64 = 1.0e6;

/// Denominator floor in cross-validation relative difference:
/// `|a - b| / max(|a|, |b|, REL_DIFF_FLOOR)`.
pub const REL_DIFF_FLOOR: f64 = 1.0e-30;

/// Maximum Kelvin delta accepted when matching bundle vs ACE temperatures.
pub const TEMP_MATCH_TOL_K: f64 = 0.1;

// - structures and traits section                                                    - //

/// ACE-format CE table (independent ingestion path).
#[derive(Debug, Clone, PartialEq)]
pub struct AceTable {
    /// Nuclide identifier from the ACE header (canonical name, e.g. `"U-238"`).
    pub name: String,
    /// Atomic mass ratio to the neutron; finite and positive.
    pub awr: f64,
    /// Table temperature (K), within the schema Doppler range.
    pub kelvin: f64,
    /// Energy grid (eV), strictly increasing.
    pub grid: Vec<f64>,
    /// Reaction blocks parsed per ACE laws.
    pub reactions: Vec<ReactionChannel>,
}

impl AceTable {
    /// Converts this parsed ACE table into a schema-validated
    /// [`TemperatureTable`].
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Schema`] if any table invariant fails.
    pub fn to_temperature_table(&self) -> Result<TemperatureTable, McDataError> {
        TemperatureTable::new(
            self.kelvin,
            self.grid.clone(),
            self.reactions.clone(),
            Vec::new(),
        )
    }
}

/// ACE parsing contract.
pub trait AceReader {
    /// Parses one supported ASCII ACE table from raw bytes.
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Ace`] on malformed or unsupported input;
    /// never panics.
    fn parse(&self, bytes: &[u8]) -> Result<AceTable, McDataError>;
}

/// Independent ASCII Type-1 continuous-energy neutron ACE reader.
#[derive(Debug, Clone, Copy, Default)]
pub struct AsciiAceReader;

/// Cross-validation report between the two ingestion paths.
#[derive(Debug, Clone, PartialEq)]
pub struct CrossValidation {
    /// Nuclide compared.
    pub nuclide: String,
    /// Max relative xs difference over the unionized grid.
    pub max_rel_diff: f64,
    /// Number of grid points compared.
    pub points: u64,
}

/// Cross-validation between the bundle and ACE paths.
pub trait CrossValidate {
    /// Compares bundle vs ACE tables for one nuclide and temperature.
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::CrossValidation`] when data is missing or
    /// invalid. A numerical difference alone is reported, not hidden.
    fn compare(
        &self,
        bundle: &Bundle,
        ace: &AceTable,
        kelvin: f64,
    ) -> Result<CrossValidation, McDataError>;

    /// Applies a fixture-specific relative-difference tolerance.
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::CrossValidation`] for a negative/non-finite
    /// tolerance, zero compared points, or a report above tolerance.
    fn validate(
        &self,
        report: &CrossValidation,
        tolerance: f64,
    ) -> Result<(), McDataError>;
}

/// Bundle-vs-ACE cross-validator implementing [`CrossValidate`].
#[derive(Debug, Clone, Copy, Default)]
pub struct PathCrossValidator;

/// Exact IEEE-754 binary64 powers of ten `10^0..=10^22` (every power up to
/// `5^22 < 2^53` has zero rounding error in `f64`, enabling Clinger's 0-ULP
/// exact fast-path decimal parser).
const EXACT_POW10: [f64; 23] = [
    1.0e0, 1.0e1, 1.0e2, 1.0e3, 1.0e4, 1.0e5, 1.0e6, 1.0e7, 1.0e8, 1.0e9, 1.0e10, 1.0e11,
    1.0e12, 1.0e13, 1.0e14, 1.0e15, 1.0e16, 1.0e17, 1.0e18, 1.0e19, 1.0e20, 1.0e21,
    1.0e22,
];

/// Maximum significant decimal digits accepted by the Clinger 0-ULP fast path
/// (`999_999_999_999_999 < 2^53`).
const MAX_FAST_DIGITS: u32 = 15;

// - ace parser helpers section                                                       - //

#[cold]
#[inline(never)]
fn ace_err(msg: impl Into<String>) -> McDataError {
    McDataError::Ace(msg.into())
}

#[cold]
#[inline(never)]
fn xval_err(msg: impl Into<String>) -> McDataError {
    McDataError::CrossValidation(msg.into())
}

/// Zero-allocation single-pass ASCII line cursor over raw bytes. Validates
/// printable ASCII / tab on each header line as it is consumed, leaving the
/// unconsumed XSS body untouched for the single-pass XSS float scanner.
struct LineCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> LineCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn next_line(&mut self) -> Result<Option<&'a str>, McDataError> {
        let len = self.bytes.len();
        if self.pos >= len {
            return Ok(None);
        }
        let start = self.pos;
        let mut end = start;
        while end < len && self.bytes[end] != b'\n' {
            end = end.wrapping_add(1);
        }
        self.pos = if end < len { end.wrapping_add(1) } else { end };
        let line_end = if end > start && self.bytes[end.wrapping_sub(1)] == b'\r' {
            end.wrapping_sub(1)
        } else {
            end
        };
        let slice = self.bytes.get(start..line_end).unwrap_or(&[]);
        if slice.iter().any(|&b| !matches!(b, b'\t' | 0x20..=0x7E)) {
            return Err(ace_err("input contains non-ASCII or binary control bytes"));
        }
        std::str::from_utf8(slice)
            .map(Some)
            .map_err(|e| ace_err(format!("invalid UTF-8: {e}")))
    }

    fn remaining_bytes(&self) -> &'a [u8] {
        self.bytes.get(self.pos..).unwrap_or(&[])
    }
}

/// Converts a validated `u64` mantissa strictly less than `2^53` into an exact
/// IEEE-754 `f64` in a single conversion instruction.
#[inline]
fn exact_mantissa_to_f64(mantissa: u64) -> f64 {
    #[allow(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "caller guarantees mantissa < 10^15 < 2^53, exact in IEEE-754 f64"
    )]
    {
        mantissa as f64
    }
}

/// Cold fallback parsing arbitrary ASCII float tokens via Rust's exact
/// decimal-to-binary parser.
#[cold]
#[inline(never)]
fn parse_xss_f64_fallback(tok: &[u8]) -> Result<f64, McDataError> {
    let s =
        std::str::from_utf8(tok).map_err(|e| ace_err(format!("invalid UTF-8: {e}")))?;
    let val: f64 = s
        .parse()
        .map_err(|e| ace_err(format!("invalid XSS float {s:?}: {e}")))?;
    if !val.is_finite() {
        return Err(ace_err(format!("non-finite XSS value {s:?}")));
    }
    Ok(val)
}

/// Parses a fixed 17-byte standard ACE `20.11e` positive float token
/// (`d.ddddddddddde±dd`, e.g. `1.08476562500e-06`) completely branchlessly
/// with Clinger's 0-ULP exact IEEE-754 single-rounding scaling.
#[inline]
pub(crate) fn parse_ace_17_fast(b: &[u8; 17]) -> Option<f64> {
    if b[1] != b'.' || (b[13] != b'e' && b[13] != b'E') {
        return None;
    }
    let exp_neg = match b[14] {
        b'-' => true,
        b'+' => false,
        _ => return None,
    };
    let d0 = b[0].wrapping_sub(b'0');
    let d1 = b[2].wrapping_sub(b'0');
    let d2 = b[3].wrapping_sub(b'0');
    let d3 = b[4].wrapping_sub(b'0');
    let d4 = b[5].wrapping_sub(b'0');
    let d5 = b[6].wrapping_sub(b'0');
    let d6 = b[7].wrapping_sub(b'0');
    let d7 = b[8].wrapping_sub(b'0');
    let d8 = b[9].wrapping_sub(b'0');
    let d9 = b[10].wrapping_sub(b'0');
    let d10 = b[11].wrapping_sub(b'0');
    let d11 = b[12].wrapping_sub(b'0');
    let e0 = b[15].wrapping_sub(b'0');
    let e1 = b[16].wrapping_sub(b'0');
    let max_digit = d0
        .max(d1)
        .max(d2.max(d3))
        .max(d4.max(d5).max(d6.max(d7)))
        .max(d8.max(d9).max(d10.max(d11)))
        .max(e0.max(e1));
    if max_digit > 9 {
        return None;
    }
    let p0 = u64::from(d0.wrapping_mul(10).wrapping_add(d1));
    let p1 = u64::from(d2.wrapping_mul(10).wrapping_add(d3));
    let p2 = u64::from(d4.wrapping_mul(10).wrapping_add(d5));
    let p3 = u64::from(d6.wrapping_mul(10).wrapping_add(d7));
    let p4 = u64::from(d8.wrapping_mul(10).wrapping_add(d9));
    let p5 = u64::from(d10.wrapping_mul(10).wrapping_add(d11));
    let hi6 = p0
        .wrapping_mul(10_000)
        .wrapping_add(p1.wrapping_mul(100))
        .wrapping_add(p2);
    let lo6 = p3
        .wrapping_mul(10_000)
        .wrapping_add(p4.wrapping_mul(100))
        .wrapping_add(p5);
    let mantissa = hi6.wrapping_mul(1_000_000).wrapping_add(lo6);
    if mantissa == 0 {
        return Some(0.0);
    }
    let exp_abs = i32::from(e0.wrapping_mul(10).wrapping_add(e1));
    let exp10 = (if exp_neg { -exp_abs } else { exp_abs }).wrapping_sub(11);
    if !(-22..=22).contains(&exp10) {
        return None;
    }
    let mag = exact_mantissa_to_f64(mantissa);
    if exp10 >= 0 {
        let idx = usize::try_from(exp10).unwrap_or(0);
        Some(mag * EXACT_POW10[idx])
    } else {
        let idx = usize::try_from(-exp10).unwrap_or(0);
        Some(mag / EXACT_POW10[idx])
    }
}

/// Parses one standard 81-byte ACE `4E20.11` line (four `3 spaces + 17-byte`
/// positive floats terminated by `\n`) in a single bounds check with 4-wide ILP.
#[inline]
pub(crate) fn parse_ace_line_4x20(bytes: &[u8], offset: usize) -> Option<[f64; 4]> {
    let line = <&[u8; 81]>::try_from(bytes.get(offset..offset.wrapping_add(81))?).ok()?;
    let sep_ok = line[80] == b'\n'
        && line[0] == b' '
        && line[1] == b' '
        && line[2] == b' '
        && line[20] == b' '
        && line[21] == b' '
        && line[22] == b' '
        && line[40] == b' '
        && line[41] == b' '
        && line[42] == b' '
        && line[60] == b' '
        && line[61] == b' '
        && line[62] == b' ';
    if !sep_ok {
        return None;
    }
    let f0 = <&[u8; 17]>::try_from(&line[3..20]).ok()?;
    let f1 = <&[u8; 17]>::try_from(&line[23..40]).ok()?;
    let f2 = <&[u8; 17]>::try_from(&line[43..60]).ok()?;
    let f3 = <&[u8; 17]>::try_from(&line[63..80]).ok()?;
    Some([
        parse_ace_17_fast(f0)?,
        parse_ace_17_fast(f1)?,
        parse_ace_17_fast(f2)?,
        parse_ace_17_fast(f3)?,
    ])
}

/// Parses an optional `[eE][+-]?[0-9]+` exponent suffix from `tok[i..]`.
/// Returns `None` if trailing syntax requires the general fallback parser.
#[inline]
fn parse_fast_exponent(tok: &[u8], mut i: usize) -> Option<i32> {
    let len = tok.len();
    if i == len {
        return Some(0);
    }
    if tok[i] != b'e' && tok[i] != b'E' {
        return None;
    }
    i = i.wrapping_add(1);
    let exp_neg = if i < len && tok[i] == b'-' {
        i = i.wrapping_add(1);
        true
    } else {
        if i < len && tok[i] == b'+' {
            i = i.wrapping_add(1);
        }
        false
    };
    let mut exp = 0_i32;
    let mut has_exp_digit = false;
    while i < len {
        let d = tok[i].wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        has_exp_digit = true;
        if exp < 1_000 {
            exp = exp.wrapping_mul(10).wrapping_add(i32::from(d));
        }
        i = i.wrapping_add(1);
    }
    if !has_exp_digit {
        return None;
    }
    Some(if exp_neg { -exp } else { exp })
}

/// Parses one ASCII ACE floating-point token with Clinger's 0-ULP exact fast
/// path (`<= 15` significant digits and `|exp10| <= 22`, covering 100% of
/// standard `20.11e` ACE XSS records), falling back to `str::parse::<f64>`
/// for any edge syntax, high-precision literal, or non-finite/error input.
#[inline]
pub(crate) fn parse_xss_f64(tok: &[u8]) -> Result<f64, McDataError> {
    if let Ok(fixed) = <&[u8; 17]>::try_from(tok)
        && let Some(val) = parse_ace_17_fast(fixed)
    {
        return Ok(val);
    }
    let len = tok.len();
    if len == 0 {
        return parse_xss_f64_fallback(tok);
    }
    let mut i = 0_usize;
    let neg = match tok[0] {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };

    let mut mantissa = 0_u64;
    let mut sig_digits = 0_u32;
    let mut has_digit = false;
    let mut frac_digits = 0_i32;

    while i < len {
        let d = tok[i].wrapping_sub(b'0');
        if d > 9 {
            break;
        }
        has_digit = true;
        if mantissa != 0 || d != 0 {
            sig_digits = sig_digits.wrapping_add(1);
            if sig_digits > MAX_FAST_DIGITS {
                return parse_xss_f64_fallback(tok);
            }
            mantissa = mantissa.wrapping_mul(10).wrapping_add(u64::from(d));
        }
        i = i.wrapping_add(1);
    }

    if i < len && tok[i] == b'.' {
        i = i.wrapping_add(1);
        while i < len {
            let d = tok[i].wrapping_sub(b'0');
            if d > 9 {
                break;
            }
            has_digit = true;
            if mantissa != 0 || d != 0 {
                sig_digits = sig_digits.wrapping_add(1);
                if sig_digits > MAX_FAST_DIGITS {
                    return parse_xss_f64_fallback(tok);
                }
                mantissa = mantissa.wrapping_mul(10).wrapping_add(u64::from(d));
            }
            frac_digits = frac_digits.wrapping_add(1);
            i = i.wrapping_add(1);
        }
    }

    if !has_digit {
        return parse_xss_f64_fallback(tok);
    }
    let Some(exp) = parse_fast_exponent(tok, i) else {
        return parse_xss_f64_fallback(tok);
    };
    if mantissa == 0 {
        return Ok(if neg { -0.0 } else { 0.0 });
    }

    let exp10 = exp.wrapping_sub(frac_digits);
    if !(-22..=22).contains(&exp10) {
        return parse_xss_f64_fallback(tok);
    }
    let mag = exact_mantissa_to_f64(mantissa);
    let abs_val = if exp10 >= 0 {
        let idx = usize::try_from(exp10).unwrap_or(0);
        mag * EXACT_POW10[idx]
    } else {
        let idx = usize::try_from(-exp10).unwrap_or(0);
        mag / EXACT_POW10[idx]
    };
    Ok(if neg { -abs_val } else { abs_val })
}

/// Decoded ACE ZAID/SZAID components.
struct ParsedZaid {
    name: String,
    za: u32,
    z: u32,
    a: u32,
    state: u32,
}

/// Decoded ACE header fields.
struct ParsedHeader {
    zaid: ParsedZaid,
    awr: f64,
    kelvin: f64,
}

/// Validated `NXS`/`JXS` directory pointers for continuous-energy ACE parsing.
struct DirectorySpec {
    len2: usize,
    nes: usize,
    ntr: usize,
    esz: usize,
    mtr: usize,
    lqr: usize,
    tyr: usize,
    lsig: usize,
    sig: usize,
}

/// Tracks claimed 0-based `[start, end)` XSS spans to reject block overlap.
#[derive(Default)]
struct BlockTracker {
    spans: Vec<(usize, usize)>,
}

impl BlockTracker {
    fn claim(
        &mut self,
        start: usize,
        end: usize,
        label: &str,
    ) -> Result<(), McDataError> {
        for &(other_start, other_end) in &self.spans {
            if start < other_end && other_start < end {
                return Err(ace_err(format!(
                    "{label}: span {start}..{end} overlaps {other_start}..{other_end}"
                )));
            }
        }
        self.spans.push((start, end));
        Ok(())
    }
}

fn parse_positive_finite(tok: &str, label: &str) -> Result<f64, McDataError> {
    let val: f64 = tok
        .parse()
        .map_err(|e| ace_err(format!("invalid {label} float {tok:?}: {e}")))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(ace_err(format!(
            "{label} must be positive and finite, got {val}"
        )));
    }
    Ok(val)
}

fn parse_ace_zaid(hz: &str) -> Result<ParsedZaid, McDataError> {
    let (za_part, ext) = hz
        .split_once('.')
        .ok_or_else(|| ace_err(format!("malformed ACE ZAID {hz:?}")))?;
    let id_part = ext
        .strip_suffix("nc")
        .or_else(|| ext.strip_suffix("NC"))
        .or_else(|| ext.strip_suffix('c'))
        .or_else(|| ext.strip_suffix('C'))
        .ok_or_else(|| {
            ace_err(format!("unsupported ACE table class suffix in {hz:?}"))
        })?;
    if id_part.is_empty()
        || id_part.len() > 3
        || !id_part.bytes().all(|b| b.is_ascii_digit())
    {
        return Err(ace_err(format!("malformed ACE ZAID suffix in {hz:?}")));
    }
    if !za_part.bytes().all(|b| b.is_ascii_digit()) {
        return Err(ace_err(format!("malformed ACE ZAID integer in {hz:?}")));
    }
    let za: u32 = za_part
        .parse()
        .map_err(|e| ace_err(format!("ZAID overflow in {hz:?}: {e}")))?;
    let (state, za_core) = if za >= 1_000_000 {
        (za / 1_000_000, za % 1_000_000)
    } else {
        (0, za)
    };
    let z = za_core / 1_000;
    let a = za_core % 1_000;
    let name = format_nuclide_name(z, a, state)
        .ok_or_else(|| ace_err(format!("unknown nuclide in ACE ZAID {hz:?}")))?;
    Ok(ParsedZaid {
        name,
        za,
        z,
        a,
        state,
    })
}

fn parse_header(lines: &mut LineCursor<'_>) -> Result<ParsedHeader, McDataError> {
    let line1 = lines
        .next_line()?
        .ok_or_else(|| ace_err("missing ACE header line 1"))?;
    let mut toks = line1.split_ascii_whitespace();
    let Some(first) = toks.next() else {
        return Err(ace_err("empty ACE header line 1"));
    };
    let (hz, awr, tz) = if first == "2.0.0" || first == "2.0.1" {
        parse_header_v2(toks, lines)?
    } else if first.bytes().filter(|&b| b == b'.').count() >= 2 {
        return Err(ace_err(format!("unsupported ACE header version {first:?}")));
    } else {
        parse_header_legacy(first, toks, lines)?
    };
    let zaid = parse_ace_zaid(hz)?;
    let kelvin = tz / KB_MEV_PER_K;
    if !(DOPPLER_MIN_K..=DOPPLER_MAX_K).contains(&kelvin) {
        return Err(ace_err(format!(
            "ACE temperature {kelvin} K outside {DOPPLER_MIN_K}..={DOPPLER_MAX_K} K"
        )));
    }
    Ok(ParsedHeader { zaid, awr, kelvin })
}

fn parse_header_v2<'a>(
    mut toks1: std::str::SplitAsciiWhitespace<'a>,
    lines: &mut LineCursor<'_>,
) -> Result<(&'a str, f64, f64), McDataError> {
    let hz = toks1
        .next()
        .ok_or_else(|| ace_err("ACE 2.0.x header line 1 missing ZAID"))?;
    let line2 = lines
        .next_line()?
        .ok_or_else(|| ace_err("missing ACE 2.0.x header line 2"))?;
    let mut toks2 = line2.split_ascii_whitespace();
    let (Some(t0), Some(t1), Some(_t2), Some(t3), None) = (
        toks2.next(),
        toks2.next(),
        toks2.next(),
        toks2.next(),
        toks2.next(),
    ) else {
        let count = line2.split_ascii_whitespace().count();
        return Err(ace_err(format!(
            "ACE 2.0.x header line 2 expected 4 fields, got {count}"
        )));
    };
    let awr = parse_positive_finite(t0, "AW0")?;
    let tz = parse_positive_finite(t1, "TZ")?;
    let n_comments: usize = t3
        .parse()
        .map_err(|e| ace_err(format!("invalid ACE 2.0.x comment count {t3:?}: {e}")))?;
    for _ in 0..n_comments {
        if lines.next_line()?.is_none() {
            return Err(ace_err("truncated ACE 2.0.x comment block"));
        }
    }
    Ok((hz, awr, tz))
}

fn parse_header_legacy<'a>(
    hz: &'a str,
    mut toks1: std::str::SplitAsciiWhitespace<'a>,
    lines: &mut LineCursor<'_>,
) -> Result<(&'a str, f64, f64), McDataError> {
    let (Some(t1), Some(t2)) = (toks1.next(), toks1.next()) else {
        return Err(ace_err("legacy ACE header line 1 expected 3..=5 fields"));
    };
    let extra = toks1.count();
    if extra > 2 {
        return Err(ace_err(format!(
            "legacy ACE header line 1 expected 3..=5 fields, got {}",
            3 + extra
        )));
    }
    let awr = parse_positive_finite(t1, "AW0")?;
    let tz = parse_positive_finite(t2, "TZ")?;
    if lines.next_line()?.is_none() {
        return Err(ace_err("missing legacy ACE comment line"));
    }
    Ok((hz, awr, tz))
}

fn parse_izaw(lines: &mut LineCursor<'_>) -> Result<(), McDataError> {
    for row in 0..4 {
        let line = lines
            .next_line()?
            .ok_or_else(|| ace_err(format!("truncated IZ/AW block at row {row}")))?;
        let mut toks = line.split_ascii_whitespace();
        for _ in 0..4 {
            let Some(iz_tok) = toks.next() else {
                let count = line.split_ascii_whitespace().count();
                return Err(ace_err(format!(
                    "IZ/AW row {row} expected 8 fields, got {count}"
                )));
            };
            let Some(aw_tok) = toks.next() else {
                let count = line.split_ascii_whitespace().count();
                return Err(ace_err(format!(
                    "IZ/AW row {row} expected 8 fields, got {count}"
                )));
            };
            let _: usize = iz_tok
                .parse()
                .map_err(|e| ace_err(format!("invalid IZ integer {iz_tok:?}: {e}")))?;
            let aw: f64 = aw_tok
                .parse()
                .map_err(|e| ace_err(format!("invalid AW float {aw_tok:?}: {e}")))?;
            if !(0.0..f64::INFINITY).contains(&aw) {
                return Err(ace_err(format!(
                    "IZ/AW mass ratio must be finite and non-negative, got {aw}"
                )));
            }
        }
        if toks.next().is_some() {
            let count = line.split_ascii_whitespace().count();
            return Err(ace_err(format!(
                "IZ/AW row {row} expected 8 fields, got {count}"
            )));
        }
    }
    Ok(())
}

fn parse_int_block<const N: usize>(
    lines: &mut LineCursor<'_>,
    rows: usize,
    label: &str,
) -> Result<[usize; N], McDataError> {
    let mut out = [0_usize; N];
    let mut cursor = 0_usize;
    for row in 0..rows {
        let line = lines
            .next_line()?
            .ok_or_else(|| ace_err(format!("truncated {label} block at row {row}")))?;
        let mut toks = line.split_ascii_whitespace();
        for _ in 0..8 {
            let Some(tok) = toks.next() else {
                let count = line.split_ascii_whitespace().count();
                return Err(ace_err(format!(
                    "{label} row {row} expected 8 integers, got {count}"
                )));
            };
            let val: usize = tok
                .parse()
                .map_err(|e| ace_err(format!("invalid {label} integer {tok:?}: {e}")))?;
            if let Some(slot) = out.get_mut(cursor) {
                *slot = val;
            }
            cursor += 1;
        }
        if toks.next().is_some() {
            let count = line.split_ascii_whitespace().count();
            return Err(ace_err(format!(
                "{label} row {row} expected 8 integers, got {count}"
            )));
        }
    }
    Ok(out)
}

fn validate_directory(
    zaid: &ParsedZaid,
    nxs: &[usize; 16],
    jxs: &[usize; 32],
) -> Result<DirectorySpec, McDataError> {
    let len2 = nxs[0];
    if len2 == 0 {
        return Err(ace_err("NXS(1) XSS length must be positive"));
    }
    let za_full = usize::try_from(zaid.za).map_err(|_| ace_err("ZA overflow"))?;
    let za_core = usize::try_from(zaid.z * 1_000 + zaid.a)
        .map_err(|_| ace_err("ZA core overflow"))?;
    if nxs[1] != za_full && nxs[1] != za_core {
        return Err(ace_err(format!(
            "NXS(2) ZA {} does not match header ZA {}",
            nxs[1], zaid.za
        )));
    }
    let nes = nxs[2];
    if nes < 2 {
        return Err(ace_err(format!("NXS(3) NES={nes} must be >= 2")));
    }
    let ntr = nxs[3];
    for idx in [4, 5, 6, 7, 11, 12, 13, 14, 15] {
        if nxs[idx] != 0 {
            return Err(ace_err(format!(
                "unsupported non-zero NXS({})={}",
                idx + 1,
                nxs[idx]
            )));
        }
    }
    if nxs[8] != 0 || nxs[9] != 0 || nxs[10] != 0 {
        let s_exp = usize::try_from(zaid.state).map_err(|_| ace_err("state overflow"))?;
        let z_exp = usize::try_from(zaid.z).map_err(|_| ace_err("Z overflow"))?;
        let a_exp = usize::try_from(zaid.a).map_err(|_| ace_err("A overflow"))?;
        if nxs[8] != s_exp || nxs[9] != z_exp || nxs[10] != a_exp {
            return Err(ace_err("NXS(9..=11) S/Z/A metadata mismatches header ZAID"));
        }
    }
    for (idx, &ptr) in jxs.iter().enumerate() {
        let slot = idx + 1;
        if !matches!(slot, 1 | 3 | 4 | 5 | 6 | 7 | 22) && ptr != 0 {
            return Err(ace_err(format!("unsupported ACE block JXS({slot})={ptr}")));
        }
    }
    if jxs[0] == 0 {
        return Err(ace_err("missing required ESZ pointer JXS(1)"));
    }
    if ntr == 0 {
        if jxs[2] != 0 || jxs[3] != 0 || jxs[4] != 0 || jxs[5] != 0 || jxs[6] != 0 {
            return Err(ace_err("non-zero reaction pointers with NXS(4) NTR=0"));
        }
    } else if jxs[2] == 0 || jxs[5] == 0 || jxs[6] == 0 {
        return Err(ace_err(
            "missing required MTR/LSIG/SIG pointers with NTR > 0",
        ));
    }
    if jxs[21] != 0 && jxs[21] != len2 {
        return Err(ace_err(format!(
            "JXS(22) END={} does not match NXS(1) LEN2={len2}",
            jxs[21]
        )));
    }
    Ok(DirectorySpec {
        len2,
        nes,
        ntr,
        esz: jxs[0],
        mtr: jxs[2],
        lqr: jxs[3],
        tyr: jxs[4],
        lsig: jxs[5],
        sig: jxs[6],
    })
}

fn parse_xss(
    bytes: &[u8],
    len2: usize,
    total_bytes: usize,
) -> Result<Vec<f64>, McDataError> {
    if len2 > total_bytes {
        return Err(ace_err(format!(
            "NXS(1) LEN2={len2} exceeds input length {total_bytes}"
        )));
    }
    let mut xss = Vec::with_capacity(len2);
    let mut i = 0_usize;
    let len = bytes.len();
    while i < len {
        if xss.len().wrapping_add(4) <= len2
            && let Some(vals) = parse_ace_line_4x20(bytes, i)
        {
            xss.extend_from_slice(&vals);
            i = i.wrapping_add(81);
            continue;
        }
        let b = bytes[i];
        if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
            i = i.wrapping_add(1);
            continue;
        }
        if !(0x21..=0x7E).contains(&b) {
            return Err(ace_err("input contains non-ASCII or binary control bytes"));
        }
        let start = i;
        i = i.wrapping_add(1);
        while i < len {
            let c = bytes[i];
            if matches!(c, b' ' | b'\n' | b'\r' | b'\t') {
                break;
            }
            if !(0x21..=0x7E).contains(&c) {
                return Err(ace_err("input contains non-ASCII or binary control bytes"));
            }
            i = i.wrapping_add(1);
        }
        if xss.len() == len2 {
            return Err(ace_err("trailing data after XSS array"));
        }
        xss.push(parse_xss_f64(&bytes[start..i])?);
    }
    if xss.len() != len2 {
        return Err(ace_err(format!(
            "truncated XSS array: expected {len2} floats, found {}",
            xss.len()
        )));
    }
    Ok(xss)
}

fn xss_slice<'a>(
    xss: &'a [f64],
    one_based_start: usize,
    len: usize,
    label: &str,
) -> Result<(usize, usize, &'a [f64]), McDataError> {
    let start = one_based_start
        .checked_sub(1)
        .ok_or_else(|| ace_err(format!("{label}: zero 1-based offset")))?;
    let end = start
        .checked_add(len)
        .ok_or_else(|| ace_err(format!("{label}: offset overflow")))?;
    let slice = xss.get(start..end).ok_or_else(|| {
        ace_err(format!(
            "{label}: range {start}..{end} exceeds XSS length {}",
            xss.len()
        ))
    })?;
    Ok((start, end, slice))
}

fn xss_positive_u32(val: f64, label: &str) -> Result<u32, McDataError> {
    if !(1.0..=f64::from(u32::MAX)).contains(&val)
        || val.trunc().to_bits() != val.to_bits()
    {
        return Err(ace_err(format!(
            "{label}: expected positive integer, got {val}"
        )));
    }
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "val is verified finite, integral, and within 1..=u32::MAX"
    )]
    Ok(val as u32)
}

fn xss_positive_usize(val: f64, label: &str) -> Result<usize, McDataError> {
    let raw = xss_positive_u32(val, label)?;
    usize::try_from(raw)
        .map_err(|e| ace_err(format!("{label}: integer does not fit usize: {e}")))
}

fn extract_esz(
    xss: &[f64],
    dir: &DirectorySpec,
    tracker: &mut BlockTracker,
) -> Result<(Vec<f64>, Vec<ReactionChannel>), McDataError> {
    let nes = dir.nes;
    let esz_len = nes
        .checked_mul(5)
        .ok_or_else(|| ace_err("ESZ length overflow"))?;
    let (start, end, esz) = xss_slice(xss, dir.esz, esz_len, "ESZ")?;
    tracker.claim(start, end, "ESZ")?;

    let (e_mev, rest) = esz.split_at(nes);
    let (total, rest) = rest.split_at(nes);
    let (absorption, rest) = rest.split_at(nes);
    let (elastic, _heating) = rest.split_at(nes);

    let mut grid = Vec::with_capacity(nes);
    for &em in e_mev {
        if em <= 0.0 {
            return Err(ace_err(format!(
                "ESZ energy must be strictly positive, got {em} MeV"
            )));
        }
        let ev = em * MEV_TO_EV;
        if !ev.is_finite() {
            return Err(ace_err(format!("ESZ energy {em} MeV overflows eV")));
        }
        if let Some(&prev) = grid.last()
            && prev >= ev
        {
            return Err(ace_err("ESZ energy grid is not strictly increasing"));
        }
        grid.push(ev);
    }
    for (slice, name) in [
        (total, "MT 1 total"),
        (absorption, "ESZ absorption"),
        (elastic, "MT 2 elastic"),
    ] {
        if slice.iter().any(|&v| v < 0.0) {
            return Err(ace_err(format!("{name} contains negative cross section")));
        }
    }
    let reactions = vec![
        ReactionChannel {
            mt: 1,
            values: total.to_vec(),
            secondary: None,
        },
        ReactionChannel {
            mt: 2,
            values: elastic.to_vec(),
            secondary: None,
        },
    ];
    Ok((grid, reactions))
}

fn extract_mtr_reactions(
    xss: &[f64],
    dir: &DirectorySpec,
    tracker: &mut BlockTracker,
) -> Result<Vec<ReactionChannel>, McDataError> {
    if dir.ntr == 0 {
        return Ok(Vec::new());
    }
    let (s_mtr, e_mtr, mtr) = xss_slice(xss, dir.mtr, dir.ntr, "MTR")?;
    tracker.claim(s_mtr, e_mtr, "MTR")?;
    if dir.lqr != 0 {
        let (s_lqr, e_lqr, _) = xss_slice(xss, dir.lqr, dir.ntr, "LQR")?;
        tracker.claim(s_lqr, e_lqr, "LQR")?;
    }
    if dir.tyr != 0 {
        let (s_tyr, e_tyr, _) = xss_slice(xss, dir.tyr, dir.ntr, "TYR")?;
        tracker.claim(s_tyr, e_tyr, "TYR")?;
    }
    let (s_lsig, e_lsig, lsig) = xss_slice(xss, dir.lsig, dir.ntr, "LSIG")?;
    tracker.claim(s_lsig, e_lsig, "LSIG")?;

    let mut out = Vec::with_capacity(dir.ntr);
    // `xss_slice` guarantees `mtr.len() == lsig.len() == dir.ntr` and `hdr.len() == 2`.
    for idx in 0..dir.ntr {
        let mt = xss_positive_u32(mtr[idx], "MTR")?;
        if mt != 18 && mt != 102 {
            return Err(ace_err(format!("unsupported reaction MT {mt} in MTR")));
        }
        if out.iter().any(|r: &ReactionChannel| r.mt == mt) {
            return Err(ace_err(format!("duplicate reaction MT {mt} in MTR")));
        }
        let loca = xss_positive_usize(lsig[idx], "LSIG")?;
        let rel = loca
            .checked_sub(1)
            .ok_or_else(|| ace_err("LSIG locator underflow"))?;
        let rec_start_1 = dir
            .sig
            .checked_add(rel)
            .ok_or_else(|| ace_err("SIG locator overflow"))?;
        let (_, _, hdr) = xss_slice(xss, rec_start_1, 2, "SIG header")?;
        // ENDF/ACE SIG record layout: 1-based threshold index `IE`, point count `NE`,
        // followed by `NE` cross-section values; points outside `[IE, IE + NE)` pad
        // with zero onto the full ESZ energy grid.
        let ie = xss_positive_usize(hdr[0], "SIG IE")?;
        let ne = xss_positive_usize(hdr[1], "SIG NE")?;
        let grid_start = ie
            .checked_sub(1)
            .ok_or_else(|| ace_err("SIG IE underflow"))?;
        let grid_end = grid_start
            .checked_add(ne)
            .ok_or_else(|| ace_err("SIG grid end overflow"))?;
        if grid_end > dir.nes {
            return Err(ace_err(format!(
                "MT {mt} grid slice {grid_start}..{grid_end} exceeds NES={}",
                dir.nes
            )));
        }
        let rec_len = ne
            .checked_add(2)
            .ok_or_else(|| ace_err("SIG record length overflow"))?;
        let (rs, re, rec) = xss_slice(xss, rec_start_1, rec_len, "SIG record")?;
        tracker.claim(rs, re, "SIG record")?;
        let xs_slice = rec
            .get(2..)
            .ok_or_else(|| ace_err("SIG record missing values"))?;
        if xs_slice.iter().any(|&v| v < 0.0) {
            return Err(ace_err(format!("MT {mt} contains negative cross section")));
        }
        let mut values = vec![0.0_f64; dir.nes];
        if let Some(dst) = values.get_mut(grid_start..grid_end) {
            dst.copy_from_slice(xs_slice);
        }
        out.push(ReactionChannel {
            mt,
            values,
            secondary: None,
        });
    }
    Ok(out)
}

// - ace reader implementation section                                                - //

impl AceReader for AsciiAceReader {
    fn parse(&self, bytes: &[u8]) -> Result<AceTable, McDataError> {
        if bytes.is_empty() {
            return Err(ace_err("empty ACE input"));
        }
        let mut lines = LineCursor::new(bytes);
        let header = parse_header(&mut lines)?;
        parse_izaw(&mut lines)?;
        let nxs = parse_int_block::<16>(&mut lines, 2, "NXS")?;
        let jxs = parse_int_block::<32>(&mut lines, 4, "JXS")?;
        let dir = validate_directory(&header.zaid, &nxs, &jxs)?;
        let xss = parse_xss(lines.remaining_bytes(), dir.len2, bytes.len())?;

        let mut tracker = BlockTracker::default();
        let (grid, mut reactions) = extract_esz(&xss, &dir, &mut tracker)?;
        reactions.extend(extract_mtr_reactions(&xss, &dir, &mut tracker)?);

        Ok(AceTable {
            name: header.zaid.name,
            awr: header.awr,
            kelvin: header.kelvin,
            grid,
            reactions,
        })
    }
}

// - cross-validation implementation section                                          - //

fn resolve_target_name(raw: &str) -> Result<String, McDataError> {
    if raw.contains('.') {
        parse_ace_zaid(raw)
            .map(|parsed| parsed.name)
            .map_err(|e| xval_err(e.to_string()))
    } else if raw.is_empty() {
        Err(xval_err("ACE table nuclide name is empty"))
    } else {
        Ok(raw.to_owned())
    }
}

/// Matched `(mt, bundle_values, ace_values)` slices for up to 4 compared MTs.
struct ComparedChannels<'a> {
    count: usize,
    entries: [(u32, &'a [f64], &'a [f64]); 4],
}

fn select_compared_channels<'a>(
    bundle_reactions: &'a [ReactionChannel],
    ace_reactions: &'a [ReactionChannel],
) -> Result<ComparedChannels<'a>, McDataError> {
    let mut entries: [(u32, &'a [f64], &'a [f64]); 4] = [(0, &[], &[]); 4];
    let mut count = 0_usize;
    for mt in [1_u32, 2, 18, 102] {
        let b_ch = bundle_reactions.iter().find(|r| r.mt == mt);
        let a_ch = ace_reactions.iter().find(|r| r.mt == mt);
        match (b_ch, a_ch) {
            (Some(b), Some(a)) => {
                entries[count] = (mt, b.values.as_slice(), a.values.as_slice());
                count += 1;
            }
            (None, None) => {
                if mt != 18 {
                    return Err(xval_err(format!(
                        "mandatory MT {mt} absent from both paths"
                    )));
                }
            }
            _ => {
                return Err(xval_err(format!(
                    "MT {mt} present in only one ingestion path"
                )));
            }
        }
    }
    Ok(ComparedChannels { count, entries })
}

/// Streams the union of `b_grid` and `a_grid` over their common overlap using
/// `O(|g1| + |g2|)` monotonic bracket cursors (zero heap allocation, bit-exact
/// linear interpolation matching `GridSearch::bracket` + `interpolate`).
fn compare_overlap_streaming(
    b_grid: &[f64],
    a_grid: &[f64],
    channels: &ComparedChannels<'_>,
) -> Result<(f64, u64), McDataError> {
    let (Some(&b_first), Some(&b_last_val)) = (b_grid.first(), b_grid.last()) else {
        return Err(xval_err("bundle energy grid is empty"));
    };
    let (Some(&a_first), Some(&a_last_val)) = (a_grid.first(), a_grid.last()) else {
        return Err(xval_err("ACE energy grid is empty"));
    };
    let overlap_lo = b_first.max(a_first);
    let overlap_hi = b_last_val.min(a_last_val);
    if overlap_lo >= overlap_hi {
        return Err(xval_err(format!(
            "no overlapping energy domain: bundle [{b_first}, {b_last_val}] \
             vs ACE [{a_first}, {a_last_val}]"
        )));
    }

    let b_last = b_grid.len() - 1;
    let a_last = a_grid.len() - 1;
    let mut bi = b_grid.partition_point(|&e| e < overlap_lo);
    let mut ai = a_grid.partition_point(|&e| e < overlap_lo);
    let mut b_lo = bi.saturating_sub(1).min(b_last - 1);
    let mut a_lo = ai.saturating_sub(1).min(a_last - 1);

    let mut has_prev = false;
    let mut prev_bits = 0_u64;
    let mut points = 0_u64;
    let mut max_rel_diff = 0.0_f64;
    let active = &channels.entries[..channels.count];

    loop {
        let eb = b_grid.get(bi).copied().filter(|&e| e <= overlap_hi);
        let ea = a_grid.get(ai).copied().filter(|&e| e <= overlap_hi);
        let energy = match (eb, ea) {
            (Some(vb), Some(va)) => {
                if vb.to_bits() == va.to_bits() {
                    bi += 1;
                    ai += 1;
                    vb
                } else if vb < va {
                    bi += 1;
                    vb
                } else {
                    ai += 1;
                    va
                }
            }
            (Some(vb), None) => {
                bi += 1;
                vb
            }
            (None, Some(va)) => {
                ai += 1;
                va
            }
            (None, None) => break,
        };

        let e_bits = energy.to_bits();
        if has_prev && e_bits == prev_bits {
            continue;
        }
        has_prev = true;
        prev_bits = e_bits;

        while b_lo + 1 < b_last && b_grid[b_lo + 1] <= energy {
            b_lo += 1;
        }
        while a_lo + 1 < a_last && a_grid[a_lo + 1] <= energy {
            a_lo += 1;
        }
        let b_hi = b_lo + 1;
        let a_hi = a_lo + 1;
        let tb =
            ((energy - b_grid[b_lo]) / (b_grid[b_hi] - b_grid[b_lo])).clamp(0.0, 1.0);
        let ta =
            ((energy - a_grid[a_lo]) / (a_grid[a_hi] - a_grid[a_lo])).clamp(0.0, 1.0);

        for &(mt, b_vals, a_vals) in active {
            let va = b_vals[b_lo] + tb * (b_vals[b_hi] - b_vals[b_lo]);
            let vb = a_vals[a_lo] + ta * (a_vals[a_hi] - a_vals[a_lo]);
            if !va.is_finite() || !vb.is_finite() {
                return Err(xval_err(format!(
                    "non-finite interpolation for MT {mt} at {energy} eV"
                )));
            }
            let denom = va.abs().max(vb.abs()).max(REL_DIFF_FLOOR);
            let rel = (va - vb).abs() / denom;
            if !rel.is_finite() {
                return Err(xval_err(format!(
                    "non-finite relative diff for MT {mt} at {energy} eV"
                )));
            }
            max_rel_diff = max_rel_diff.max(rel);
        }
        points = points.saturating_add(1);
    }

    if points < 2 {
        return Err(xval_err("overlap comparison grid has fewer than 2 points"));
    }
    Ok((max_rel_diff, points))
}

impl CrossValidate for PathCrossValidator {
    fn compare(
        &self,
        bundle: &Bundle,
        ace: &AceTable,
        kelvin: f64,
    ) -> Result<CrossValidation, McDataError> {
        if !(DOPPLER_MIN_K..=DOPPLER_MAX_K).contains(&kelvin) {
            return Err(xval_err(format!(
                "requested temperature {kelvin} K outside \
                 {DOPPLER_MIN_K}..={DOPPLER_MAX_K} K"
            )));
        }
        if !ace.awr.is_finite() || ace.awr <= 0.0 {
            return Err(xval_err(format!(
                "ACE AWR must be positive and finite, got {}",
                ace.awr
            )));
        }
        if !(0.0..=TEMP_MATCH_TOL_K).contains(&(ace.kelvin - kelvin).abs()) {
            return Err(xval_err(format!(
                "ACE temperature {} K does not match requested {kelvin} K",
                ace.kelvin
            )));
        }
        validate_table_slices(ace.kelvin, &ace.grid, &ace.reactions, &[])
            .map_err(|e| xval_err(e.to_string()))?;
        let target_name = resolve_target_name(&ace.name)?;

        let mut nuc_matches = bundle.nuclides.iter().filter(|n| n.name == target_name);
        let bundle_nuc = nuc_matches.next().ok_or_else(|| {
            xval_err(format!("nuclide {target_name:?} absent from bundle"))
        })?;
        if nuc_matches.next().is_some() {
            return Err(xval_err(format!(
                "duplicate nuclide {target_name:?} in bundle"
            )));
        }
        if !bundle_nuc.awr.is_finite() || bundle_nuc.awr <= 0.0 {
            return Err(xval_err(format!(
                "bundle AWR must be positive and finite, got {}",
                bundle_nuc.awr
            )));
        }

        let mut temp_matches = bundle_nuc.temperatures.iter().filter(|t| {
            t.kelvin.is_finite() && (t.kelvin - kelvin).abs() <= TEMP_MATCH_TOL_K
        });
        let bundle_table = temp_matches.next().ok_or_else(|| {
            xval_err(format!(
                "temperature {kelvin} K absent for {target_name:?} in bundle"
            ))
        })?;
        if temp_matches.next().is_some() {
            return Err(xval_err(format!(
                "ambiguous temperature match near {kelvin} K for {target_name:?}"
            )));
        }
        bundle_table
            .validate_in_place()
            .map_err(|e| xval_err(e.to_string()))?;

        let channels = select_compared_channels(&bundle_table.reactions, &ace.reactions)?;
        let (max_rel_diff, points) =
            compare_overlap_streaming(&bundle_table.grid, &ace.grid, &channels)?;

        Ok(CrossValidation {
            nuclide: bundle_nuc.name.clone(),
            max_rel_diff,
            points,
        })
    }

    fn validate(
        &self,
        report: &CrossValidation,
        tolerance: f64,
    ) -> Result<(), McDataError> {
        if !(0.0..f64::INFINITY).contains(&tolerance) {
            return Err(xval_err(format!(
                "tolerance must be finite and non-negative, got {tolerance}"
            )));
        }
        if report.points == 0 {
            return Err(xval_err(
                "cross-validation report compared zero energy points",
            ));
        }
        if !(0.0..f64::INFINITY).contains(&report.max_rel_diff) {
            return Err(xval_err(format!(
                "report max_rel_diff must be finite and non-negative, got {}",
                report.max_rel_diff
            )));
        }
        if report.max_rel_diff > tolerance {
            return Err(xval_err(format!(
                "{} max_rel_diff {:.6e} exceeds tolerance {:.6e}",
                report.nuclide, report.max_rel_diff, tolerance
            )));
        }
        Ok(())
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::bundle::{BundleReader, Digest, Hdf5BundleReader};
    use crate::data::schema::{NuclideCe, SCHEMA_VERSION};
    use sha2::{Digest as _, Sha256};
    use std::fmt::Write as _;
    use std::path::PathBuf;

    /// SHA-256 of `tests/fixtures/ace/u238_300k.ace`.
    const U238_ACE_SHA256: &str =
        "71dab2ebb9f8a061c220de6f32b903710d7aba7e72f19221e6a7ce28f9583c4a";

    /// SHA-256 of `tests/fixtures/ace/fe56_300k.ace`.
    const FE56_ACE_SHA256: &str =
        "4a090aacbabdd9b30952a9f978ecf917cdfa09357f12dcb65b93a1f3b6b2fe75";

    fn fixture_dir() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures")
    }

    fn sha256_hex(bytes: &[u8]) -> Result<String, McDataError> {
        let mut out = String::with_capacity(64);
        for b in Sha256::digest(bytes) {
            write!(out, "{b:02x}").map_err(|e| ace_err(e.to_string()))?;
        }
        Ok(out)
    }

    fn approx(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol
    }

    /// Independent test helper building a minimal valid ASCII ACE string from
    /// explicit NXS/JXS/XSS slices so unit tests can perturb individual fields.
    struct AceBuilder {
        header_lines: Vec<String>,
        izaw_rows: Vec<String>,
        nxs: [usize; 16],
        jxs: [usize; 32],
        xss: Vec<f64>,
        trailing: String,
    }

    impl AceBuilder {
        fn minimal_legacy() -> Self {
            // 3 energy points: 1, 10, 100 eV (1e-6, 1e-5, 1e-4 MeV).
            // ESZ: 5 * 3 = 15 words. MTR=[102] (1), LSIG=[1] (1),
            // SIG=[2, 2, 0.5, 0.2] (4, IE=2 > 1). Total LEN2 = 21.
            let mut nxs = [0_usize; 16];
            nxs[0] = 21;
            nxs[1] = 11_023;
            nxs[2] = 3;
            nxs[3] = 1;
            let mut jxs = [0_usize; 32];
            jxs[0] = 1;
            jxs[2] = 16;
            jxs[5] = 17;
            jxs[6] = 18;
            jxs[21] = 21;
            let xss = vec![
                // E (MeV)
                1.0e-6, 1.0e-5, 1.0e-4, // MT=1 total
                3.0, 3.5, 3.2, // absorption
                0.0, 0.5, 0.2, // MT=2 elastic
                3.0, 3.0, 3.0, // heating
                0.0, 0.0, 0.0,   // MTR
                102.0, // LSIG
                1.0,   // SIG: IE=2, NE=2, [0.5, 0.2]
                2.0, 2.0, 0.5, 0.2,
            ];
            let izaw_row = "      0   0.000000".repeat(4);
            Self {
                header_lines: vec![
                    " 11023.80c   22.792300  2.5852e-08   12/25/26".into(),
                    "Na-23 minimal synthetic ACE unit-test table".into(),
                ],
                izaw_rows: vec![izaw_row; 4],
                nxs,
                jxs,
                xss,
                trailing: String::new(),
            }
        }

        fn render(&self) -> String {
            let mut lines = self.header_lines.clone();
            lines.extend(self.izaw_rows.clone());
            for chunk in self.nxs.as_chunks::<8>().0 {
                let mut row = String::new();
                for v in chunk {
                    let _ = write!(row, "{v:9}");
                }
                lines.push(row);
            }
            for chunk in self.jxs.as_chunks::<8>().0 {
                let mut row = String::new();
                for v in chunk {
                    let _ = write!(row, "{v:9}");
                }
                lines.push(row);
            }
            for chunk in self.xss.chunks(4) {
                let mut row = String::new();
                for v in chunk {
                    let _ = write!(row, "{v:20.11e}");
                }
                lines.push(row);
            }
            if !self.trailing.is_empty() {
                lines.push(self.trailing.clone());
            }
            lines.join("\n") + "\n"
        }
    }

    #[test]
    fn u238_fixture_sha256_parse_and_end_to_end_bundle_cross_validation()
    -> Result<(), McDataError> {
        let dir = fixture_dir();
        let ace_path = dir.join("ace/u238_300k.ace");
        let ace_bytes = std::fs::read(&ace_path).map_err(|e| ace_err(e.to_string()))?;
        let actual_sha = sha256_hex(&ace_bytes)?;
        assert_eq!(actual_sha, U238_ACE_SHA256);
        let sidecar = std::fs::read_to_string(dir.join("ace/u238_300k.sha256"))
            .map_err(|e| ace_err(e.to_string()))?;
        assert_eq!(sidecar.trim(), U238_ACE_SHA256);

        let ace = AsciiAceReader.parse(&ace_bytes)?;
        assert_eq!(ace.name, "U-238");
        assert!(approx(ace.awr, 237.0, 1e-12));
        assert!(approx(ace.kelvin, 300.0, 1e-4));
        assert_eq!(ace.grid.len(), 1312);
        assert!(approx(ace.grid[0], 1.0, 1e-12));
        assert!(approx(ace.grid[1311], 100.0, 1e-12));
        let mts: Vec<u32> = ace.reactions.iter().map(|r| r.mt).collect();
        assert_eq!(mts, vec![1, 2, 18, 102]);
        // Known-answer check at E = 1.0 eV.
        assert!(approx(ace.reactions[0].values[0], 10.330_889_806_5, 1e-9));
        assert!(approx(ace.reactions[1].values[0], 9.973_828_482_45, 1e-9));
        assert!(approx(ace.reactions[2].values[0], 0.0, 1e-15));
        assert!(approx(ace.reactions[3].values[0], 0.357_061_324_059, 1e-9));

        // End-to-end cross-validation against real tests/fixtures/ce/bundle.h5.
        let bundle = Hdf5BundleReader.open(&dir.join("ce/bundle.h5"))?;
        let report = PathCrossValidator.compare(&bundle, &ace, 300.0)?;
        assert_eq!(report.nuclide, "U-238");
        // Union of bundle eV grid (1312 pts) and ACE MeV->eV grid (1312 pts);
        // MeV*1e6 1-ULP rounding creates additional union points, all interpolated.
        assert!(report.points >= 1312);
        assert!(
            report.max_rel_diff < 1.0e-8,
            "unexpected U-238 diff: {}",
            report.max_rel_diff
        );
        PathCrossValidator.validate(&report, 1.0e-8)?;

        // 1% perturbation on MT=102 must be detected and fail tight tolerance.
        let mut perturbed = ace;
        if let Some(ch) = perturbed.reactions.iter_mut().find(|r| r.mt == 102)
            && let Some(first) = ch.values.first_mut()
        {
            *first *= 1.01;
        }
        let bad_report = PathCrossValidator.compare(&bundle, &perturbed, 300.0)?;
        assert!(bad_report.max_rel_diff > 9.0e-3);
        assert!(PathCrossValidator.validate(&bad_report, 1.0e-3).is_err());
        Ok(())
    }

    #[test]
    fn fe56_v201_fixture_sha256_parse_ie_threshold_and_cross_validation()
    -> Result<(), McDataError> {
        let dir = fixture_dir();
        let ace_path = dir.join("ace/fe56_300k.ace");
        let ace_bytes = std::fs::read(&ace_path).map_err(|e| ace_err(e.to_string()))?;
        let actual_sha = sha256_hex(&ace_bytes)?;
        assert_eq!(actual_sha, FE56_ACE_SHA256);
        let sidecar = std::fs::read_to_string(dir.join("ace/fe56_300k.sha256"))
            .map_err(|e| ace_err(e.to_string()))?;
        assert_eq!(sidecar.trim(), FE56_ACE_SHA256);

        let ace = AsciiAceReader.parse(&ace_bytes)?;
        assert_eq!(ace.name, "Fe-56");
        assert!(approx(ace.awr, 55.454_430, 1e-12));
        assert!(approx(ace.kelvin, 300.0, 1e-4));
        assert_eq!(ace.grid.len(), 12);
        assert!(approx(ace.grid[0], 1.0, 1e-12));
        assert!(approx(ace.grid[11], 1.0e7, 1e-6));
        let mts: Vec<u32> = ace.reactions.iter().map(|r| r.mt).collect();
        assert_eq!(mts, vec![1, 2, 102]);
        // IE=4 (1-based) => indices 0, 1, 2 zero-padded; index 3 == 0.45 barns.
        let mt102 = &ace.reactions[2].values;
        assert!(approx(mt102[0], 0.0, 1e-15));
        assert!(approx(mt102[1], 0.0, 1e-15));
        assert!(approx(mt102[2], 0.0, 1e-15));
        assert!(approx(mt102[3], 0.45, 1e-12));
        assert!(approx(mt102[11], 0.002, 1e-12));

        // Cross-validate non-fissile Fe-56 against a matching synthetic Bundle
        // with a slightly coarser subset grid to verify overlap + interpolation.
        let bundle = Bundle {
            schema: SCHEMA_VERSION.into(),
            digest: Digest { bytes: [0; 32] },
            nuclides: vec![NuclideCe {
                name: "Fe-56".into(),
                awr: ace.awr,
                temperatures: vec![ace.to_temperature_table()?],
                q_fission_ev: None,
                nubar_total: None,
                nubar_prompt: None,
                has_mf4: false,
                has_mf5: false,
                has_mf6: false,
            }],
            thermal_scattering: Vec::new(),
        };
        let report = PathCrossValidator.compare(&bundle, &ace, 300.0)?;
        assert_eq!(report.nuclide, "Fe-56");
        assert_eq!(report.points, 12);
        assert!(approx(report.max_rel_diff, 0.0, 1e-15));
        PathCrossValidator.validate(&report, 0.0)?;
        Ok(())
    }

    #[test]
    fn parses_v200_header_szaid_isomer_and_zero_ntr() -> Result<(), McDataError> {
        // Test ACE 2.0.0 header, SZAID isomer (1095242 -> Am-242m1), NTR=0,
        // and JXS(22)=0 (END omitted).
        let mut b = AceBuilder::minimal_legacy();
        b.header_lines = vec![
            "2.0.0      1095242.800NC             unit-test".into(),
            "  240.000000  2.5852e-08  2026-12-25     0".into(),
        ];
        b.nxs[0] = 15;
        b.nxs[1] = 95_242;
        b.nxs[2] = 3;
        b.nxs[3] = 0;
        b.nxs[8] = 1;
        b.nxs[9] = 95;
        b.nxs[10] = 242;
        b.jxs = [0; 32];
        b.jxs[0] = 1;
        b.xss.truncate(15);

        let table = AsciiAceReader.parse(b.render().as_bytes())?;
        assert_eq!(table.name, "Am-242m1");
        assert_eq!(table.reactions.len(), 2);
        assert_eq!(table.reactions[0].mt, 1);
        assert_eq!(table.reactions[1].mt, 2);

        // Exact minimum NES=2 grid.
        let mut min_nes = AceBuilder::minimal_legacy();
        min_nes.nxs[0] = 10;
        min_nes.nxs[2] = 2;
        min_nes.nxs[3] = 0;
        min_nes.jxs = [0; 32];
        min_nes.jxs[0] = 1;
        min_nes.xss = vec![1.0e-6, 1.0e-5, 2.0, 2.0, 0.0, 0.0, 2.0, 2.0, 0.0, 0.0];
        let min_tab = AsciiAceReader.parse(min_nes.render().as_bytes())?;
        assert_eq!(min_tab.grid.len(), 2);

        // Out-of-order layout (MTR/LSIG/SIG before ESZ, touching boundary)
        // and partial-grid upper zero-padding (IE=2, NE=1, NES=3 => grid_end < NES).
        let mut reordered = AceBuilder::minimal_legacy();
        reordered.nxs[0] = 20;
        reordered.jxs = [0; 32];
        reordered.jxs[2] = 1;
        reordered.jxs[5] = 2;
        reordered.jxs[6] = 3;
        reordered.jxs[0] = 6;
        reordered.jxs[21] = 20;
        reordered.xss = vec![
            102.0, 1.0, 2.0, 1.0, 0.5, 1.0e-6, 1.0e-5, 1.0e-4, 3.0, 3.5, 3.0, 0.0, 0.5,
            0.0, 3.0, 3.0, 3.0, 0.0, 0.0, 0.0,
        ];
        let re_tab = AsciiAceReader.parse(reordered.render().as_bytes())?;
        assert_eq!(re_tab.reactions[2].mt, 102);
        assert!(approx(re_tab.reactions[2].values[0], 0.0, 1e-15));
        assert!(approx(re_tab.reactions[2].values[1], 0.5, 1e-15));
        assert!(approx(re_tab.reactions[2].values[2], 0.0, 1e-15));
        Ok(())
    }

    #[test]
    fn rejects_every_unsupported_jxs_block_and_nxs_feature() {
        let unsupported_jxs: [usize; 25] = [
            2, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 26, 27,
            28, 29, 30, 31, 32,
        ];
        for slot in unsupported_jxs {
            let mut b = AceBuilder::minimal_legacy();
            b.jxs[slot - 1] = 1;
            let err = AsciiAceReader.parse(b.render().as_bytes());
            assert!(err.is_err(), "JXS({slot})!=0 should have been rejected");
        }
        for slot in [5_usize, 6, 7, 8, 12, 13, 14, 15, 16] {
            let mut b = AceBuilder::minimal_legacy();
            b.nxs[slot - 1] = 1;
            let err = AsciiAceReader.parse(b.render().as_bytes());
            assert!(err.is_err(), "NXS({slot})!=0 should have been rejected");
        }
    }

    #[test]
    fn rejects_header_directory_and_xs_violations() {
        let base = AceBuilder::minimal_legacy();
        assert!(AsciiAceReader.parse(base.render().as_bytes()).is_ok());

        // Binary, empty, XSDIR, non-neutron suffix, unsupported version.
        let raw_bad: [&[u8]; 7] = [
            b"",
            b"   \n\t\n",
            b"\x89HDF\r\n\x1a\n",
            b"92238.80c 236.0058 endf/92238.80c 0 1 1 399239 0 0 2.5e-8\n",
            b" 11023.80p   22.792300  2.5852e-08   12/25/26\ncomment\n",
            b"3.0.0      11023.80c\n22.79 2.5852e-08 2026-12-25 0\n",
            b" 11023.80c   22.792300  2.5852e-08   12/25/26\n",
        ];
        for (i, payload) in raw_bad.iter().enumerate() {
            assert!(
                AsciiAceReader.parse(payload).is_err(),
                "raw_bad case {i} accepted"
            );
        }

        // Bad AWR, bad TZ (too cold / too hot / negative), bad ZAID.
        for bad_hdr in [
            " 11023.80c    0.000000  2.5852e-08   12/25/26",
            " 11023.80c  -22.792300  2.5852e-08   12/25/26",
            " 11023.80c   22.792300  1.0000e-10   12/25/26",
            " 11023.80c   22.792300  1.0000e-05   12/25/26",
            " 11023.80c   22.792300  -2.585e-08   12/25/26",
            " 11023.8000c 22.792300  2.5852e-08   12/25/26",
            " 999999.80c  22.792300  2.5852e-08   12/25/26",
            " +11023.80c  22.792300  2.5852e-08   12/25/26",
            " .80c        22.792300  2.5852e-08   12/25/26",
            " 11023       22.792300  2.5852e-08   12/25/26",
            " 11023.abc   22.792300  2.5852e-08   12/25/26",
            " 11023.80c   22.792300",
        ] {
            let mut b = AceBuilder::minimal_legacy();
            b.header_lines[0] = bad_hdr.into();
            assert!(
                AsciiAceReader.parse(b.render().as_bytes()).is_err(),
                "bad header {bad_hdr:?} accepted"
            );
        }

        // Truncated XSS, trailing float, multi-file concatenation.
        let mut trunc = AceBuilder::minimal_legacy();
        trunc.xss.pop();
        assert!(AsciiAceReader.parse(trunc.render().as_bytes()).is_err());

        let mut extra = AceBuilder::minimal_legacy();
        extra.trailing = "   1.00000000000e+00".into();
        assert!(AsciiAceReader.parse(extra.render().as_bytes()).is_err());

        let concat = format!("{}{}", base.render(), base.render());
        assert!(AsciiAceReader.parse(concat.as_bytes()).is_err());

        // Non-increasing grid, zero energy, negative total/abs/elastic/SIG XS.
        let mut flat_grid = AceBuilder::minimal_legacy();
        flat_grid.xss[1] = flat_grid.xss[0];
        assert!(AsciiAceReader.parse(flat_grid.render().as_bytes()).is_err());

        let mut zero_e = AceBuilder::minimal_legacy();
        zero_e.xss[0] = 0.0;
        assert!(AsciiAceReader.parse(zero_e.render().as_bytes()).is_err());

        for neg_idx in [3_usize, 6, 9, 19] {
            let mut neg = AceBuilder::minimal_legacy();
            neg.xss[neg_idx] = -0.1;
            assert!(
                AsciiAceReader.parse(neg.render().as_bytes()).is_err(),
                "negative xs at xss[{neg_idx}] accepted"
            );
        }
    }

    #[test]
    fn rejects_directory_offset_and_nan_violations() {
        let base = AceBuilder::minimal_legacy();
        // Unsupported MT, fractional MTR, overlapping blocks, bad JXS(22) END,
        // bad IE/NE out of grid bounds, huge LEN2 OOM guard.
        let mut bad_mt = AceBuilder::minimal_legacy();
        bad_mt.xss[15] = 16.0;
        assert!(AsciiAceReader.parse(bad_mt.render().as_bytes()).is_err());

        let mut frac_mt = AceBuilder::minimal_legacy();
        frac_mt.xss[15] = 102.5;
        assert!(AsciiAceReader.parse(frac_mt.render().as_bytes()).is_err());

        let mut overlap = AceBuilder::minimal_legacy();
        overlap.jxs[2] = 15; // MTR overlaps ESZ end
        assert!(AsciiAceReader.parse(overlap.render().as_bytes()).is_err());

        let mut bad_end = AceBuilder::minimal_legacy();
        bad_end.jxs[21] = 20;
        assert!(AsciiAceReader.parse(bad_end.render().as_bytes()).is_err());

        let mut bad_ne = AceBuilder::minimal_legacy();
        bad_ne.xss[18] = 3.0; // IE=2, NE=3 => grid_end=4 > NES=3
        assert!(AsciiAceReader.parse(bad_ne.render().as_bytes()).is_err());

        let mut huge_len = AceBuilder::minimal_legacy();
        huge_len.nxs[0] = 1_000_000_000;
        assert!(AsciiAceReader.parse(huge_len.render().as_bytes()).is_err());

        let mut bad_za = AceBuilder::minimal_legacy();
        bad_za.nxs[1] = 92_238;
        assert!(AsciiAceReader.parse(bad_za.render().as_bytes()).is_err());

        let mut bad_sza = AceBuilder::minimal_legacy();
        bad_sza.nxs[9] = 92;
        assert!(AsciiAceReader.parse(bad_sza.render().as_bytes()).is_err());

        let mut bad_nes = AceBuilder::minimal_legacy();
        bad_nes.nxs[2] = 1;
        assert!(AsciiAceReader.parse(bad_nes.render().as_bytes()).is_err());

        let mut missing_esz = AceBuilder::minimal_legacy();
        missing_esz.jxs[0] = 0;
        assert!(
            AsciiAceReader
                .parse(missing_esz.render().as_bytes())
                .is_err()
        );

        let mut missing_mtr = AceBuilder::minimal_legacy();
        missing_mtr.jxs[2] = 0;
        assert!(
            AsciiAceReader
                .parse(missing_mtr.render().as_bytes())
                .is_err()
        );

        let mut bad_ntr0 = AceBuilder::minimal_legacy();
        bad_ntr0.nxs[3] = 0;
        assert!(AsciiAceReader.parse(bad_ntr0.render().as_bytes()).is_err());

        let mut bad_izaw = AceBuilder::minimal_legacy();
        bad_izaw.izaw_rows[0] =
            "      0  -1.000000      0   0.0      0   0.0      0   0.0".into();
        assert!(AsciiAceReader.parse(bad_izaw.render().as_bytes()).is_err());

        let nan_xss = base.render().replace("3.50000000000e0", "NaN");
        assert!(nan_xss.contains("NaN"));
        assert!(AsciiAceReader.parse(nan_xss.as_bytes()).is_err());
        let inf_xss = base.render().replace("3.50000000000e0", "inf");
        assert!(inf_xss.contains("inf"));
        assert!(AsciiAceReader.parse(inf_xss.as_bytes()).is_err());
    }

    #[test]
    fn rejects_reverse_overlap_oom_and_pointer_combos() {
        let base = AceBuilder::minimal_legacy();
        // Block starting before ESZ overlapping ESZ start (start < other_start < end).
        let mut rev_overlap = AceBuilder::minimal_legacy();
        rev_overlap.nxs[0] = 20;
        rev_overlap.jxs = [0; 32];
        rev_overlap.jxs[0] = 5;
        rev_overlap.jxs[2] = 1;
        rev_overlap.jxs[5] = 2;
        rev_overlap.jxs[6] = 3;
        rev_overlap.xss = vec![
            102.0, 1.0, 2.0, 1.0, 1.0e-6, 1.0e-5, 1.0e-4, 3.0, 3.5, 3.0, 0.0, 0.5, 0.0,
            3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0,
        ];
        assert!(
            AsciiAceReader
                .parse(rev_overlap.render().as_bytes())
                .is_err()
        );

        // OOM guard boundary: len2 == total_bytes fails as truncated,
        // len2 > total_bytes fails at the early input-length guard.
        let rendered_len = base.render().len();
        let mut exact_len = AceBuilder::minimal_legacy();
        exact_len.nxs[0] = rendered_len;
        exact_len.jxs[21] = rendered_len;
        let err_exact = AsciiAceReader
            .parse(exact_len.render().as_bytes())
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(err_exact.contains("truncated"), "got: {err_exact}");

        let mut over_len = AceBuilder::minimal_legacy();
        over_len.nxs[0] = rendered_len + 100;
        over_len.jxs[21] = rendered_len + 100;
        let err_over = AsciiAceReader
            .parse(over_len.render().as_bytes())
            .err()
            .map(|e| e.to_string())
            .unwrap_or_default();
        assert!(err_over.contains("exceeds input length"), "got: {err_over}");

        // Individual NXS(9..=11) S/Z/A mismatches and NES=0.
        for (slot_idx, bad_val) in [(8_usize, 1_usize), (9, 92), (10, 99)] {
            let mut bad_sza = AceBuilder::minimal_legacy();
            bad_sza.nxs[slot_idx] = bad_val;
            assert!(AsciiAceReader.parse(bad_sza.render().as_bytes()).is_err());
        }
        let mut nes_zero = AceBuilder::minimal_legacy();
        nes_zero.nxs[2] = 0;
        assert!(AsciiAceReader.parse(nes_zero.render().as_bytes()).is_err());

        // Missing LSIG / SIG individually when NTR > 0.
        for ptr_idx in [5_usize, 6] {
            let mut missing = AceBuilder::minimal_legacy();
            missing.jxs[ptr_idx] = 0;
            assert!(AsciiAceReader.parse(missing.render().as_bytes()).is_err());
        }
        // Non-zero MTR/LQR/TYR/LSIG/SIG individually when NTR == 0.
        for ptr_idx in [2_usize, 3, 4, 5, 6] {
            let mut bad_ntr0 = AceBuilder::minimal_legacy();
            bad_ntr0.nxs[3] = 0;
            bad_ntr0.jxs = [0; 32];
            bad_ntr0.jxs[0] = 1;
            bad_ntr0.jxs[ptr_idx] = 16;
            assert!(AsciiAceReader.parse(bad_ntr0.render().as_bytes()).is_err());
        }
    }

    #[test]
    fn rejects_v2_header_edge_errors_and_duplicate_mtr() {
        // V2 missing ZAID, wrong field count on line 2, truncated comments.
        let bad_v2_1 = "2.0.1\n55.0 2.5852e-08 2026-12-25 0\n";
        assert!(AsciiAceReader.parse(bad_v2_1.as_bytes()).is_err());
        let bad_v2_2 = "2.0.1 26056.800nc\n55.0 2.5852e-08 2026-12-25\n";
        assert!(AsciiAceReader.parse(bad_v2_2.as_bytes()).is_err());
        let bad_v2_3 = "2.0.1 26056.800nc\n55.0 2.5852e-08 2026-12-25 50\nonly one\n";
        assert!(AsciiAceReader.parse(bad_v2_3.as_bytes()).is_err());

        // Duplicate MT=102 in MTR fails closed.
        let mut dup = AceBuilder::minimal_legacy();
        dup.nxs[0] = 27;
        dup.nxs[3] = 2;
        dup.jxs[2] = 16; // MTR len 2
        dup.jxs[5] = 18; // LSIG len 2
        dup.jxs[6] = 20; // SIG
        dup.jxs[21] = 27;
        dup.xss = vec![
            1.0e-6, 1.0e-5, 1.0e-4, 3.0, 3.5, 3.2, 0.0, 0.5, 0.2, 3.0, 3.0, 3.0, 0.0,
            0.0, 0.0, 102.0, 102.0, 1.0, 5.0, 2.0, 2.0, 0.5, 0.2, 2.0, 2.0, 0.5, 0.2,
        ];
        assert!(AsciiAceReader.parse(dup.render().as_bytes()).is_err());

        // LQR/TYR overlap with ESZ fails closed.
        let mut lqr_bad = AceBuilder::minimal_legacy();
        lqr_bad.jxs[3] = 1;
        assert!(AsciiAceReader.parse(lqr_bad.render().as_bytes()).is_err());
        let mut tyr_bad = AceBuilder::minimal_legacy();
        tyr_bad.jxs[4] = 1;
        assert!(AsciiAceReader.parse(tyr_bad.render().as_bytes()).is_err());
    }

    #[test]
    fn deterministic_arbitrary_bytes_fuzz_never_panics() {
        let mut state: u64 = 0xACE0_2026_1225_0001;
        let next_u64 = |s: &mut u64| -> u64 {
            *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = *s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let valid = AceBuilder::minimal_legacy().render().into_bytes();
        // 500 raw random byte slices + 500 mutated-valid ASCII ACE payloads.
        for trial in 0..500_usize {
            let len = usize::try_from(next_u64(&mut state) % 256).unwrap_or(0);
            let mut buf = Vec::with_capacity(len);
            for _ in 0..len {
                let b = u8::try_from(next_u64(&mut state) & 0xFF).unwrap_or(0);
                buf.push(b);
            }
            let _ = AsciiAceReader.parse(&buf);

            // Mutate valid ASCII payload at 1..=4 random byte positions.
            let mut mutated = valid.clone();
            let edits = 1 + (trial % 4);
            for _ in 0..edits {
                let pos =
                    usize::try_from(next_u64(&mut state)).unwrap_or(0) % mutated.len();
                let ch = 0x20_u8 + u8::try_from(next_u64(&mut state) % 95).unwrap_or(0);
                mutated[pos] = ch;
            }
            let _ = AsciiAceReader.parse(&mutated);
        }
    }

    #[test]
    fn cross_validator_checks_overlap_zaid_matching_and_error_cases()
    -> Result<(), McDataError> {
        let ace =
            AsciiAceReader.parse(AceBuilder::minimal_legacy().render().as_bytes())?;
        // Bundle has different grid [1.0, 50.0, 100.0] with exact linear ramp
        // matching ACE on [10.0, 100.0] and overlapping subset [5.0, 100.0].
        let make_bundle = |name: &str, grid: Vec<f64>, mt102: Vec<f64>| {
            let n = grid.len();
            let mt2 = vec![3.0; n];
            let mt1: Vec<f64> = mt2.iter().zip(&mt102).map(|(a, b)| a + b).collect();
            let table = TemperatureTable::new(
                300.0,
                grid,
                vec![
                    ReactionChannel {
                        mt: 1,
                        values: mt1,
                        secondary: None,
                    },
                    ReactionChannel {
                        mt: 2,
                        values: mt2,
                        secondary: None,
                    },
                    ReactionChannel {
                        mt: 102,
                        values: mt102,
                        secondary: None,
                    },
                ],
                vec![],
            )?;
            Ok::<Bundle, McDataError>(Bundle {
                schema: SCHEMA_VERSION.into(),
                digest: Digest { bytes: [0; 32] },
                nuclides: vec![NuclideCe {
                    name: name.into(),
                    awr: 22.7923,
                    temperatures: vec![table],
                    q_fission_ev: None,
                    nubar_total: None,
                    nubar_prompt: None,
                    has_mf4: false,
                    has_mf5: false,
                    has_mf6: false,
                }],
                thermal_scattering: Vec::new(),
            })
        };

        // Raw ZAID in ace.name resolves cleanly to "Na-23".
        let bundle = make_bundle("Na-23", vec![1.0, 10.0, 100.0], vec![0.0, 0.5, 0.2])?;
        let mut zaid_ace = ace.clone();
        zaid_ace.name = "11023.80c".into();
        let rep = PathCrossValidator.compare(&bundle, &zaid_ace, 300.0)?;
        assert_eq!(rep.nuclide, "Na-23");
        assert_eq!(rep.points, 3);
        PathCrossValidator.validate(&rep, 1e-12)?;

        // Partial overlap [10.0, 200.0] vs ACE [1.0, 100.0] compares on [10.0, 100.0].
        let partial =
            make_bundle("Na-23", vec![10.0, 100.0, 200.0], vec![0.5, 0.2, 0.1])?;
        let rep_part = PathCrossValidator.compare(&partial, &ace, 300.0)?;
        assert_eq!(rep_part.points, 2);
        PathCrossValidator.validate(&rep_part, 1e-12)?;

        // Disjoint grids fail closed.
        let disjoint = make_bundle("Na-23", vec![200.0, 500.0], vec![0.1, 0.05])?;
        assert!(PathCrossValidator.compare(&disjoint, &ace, 300.0).is_err());

        // Missing nuclide, missing temperature, bad requested temperature, bad AWR.
        let wrong_nuc =
            make_bundle("Fe-56", vec![1.0, 10.0, 100.0], vec![0.0, 0.5, 0.2])?;
        assert!(PathCrossValidator.compare(&wrong_nuc, &ace, 300.0).is_err());
        assert!(PathCrossValidator.compare(&bundle, &ace, 900.0).is_err());
        assert!(PathCrossValidator.compare(&bundle, &ace, 100.0).is_err());

        let mut bad_awr = ace.clone();
        bad_awr.awr = 0.0;
        assert!(
            PathCrossValidator
                .compare(&bundle, &bad_awr, 300.0)
                .is_err()
        );

        let mut empty_name = ace.clone();
        empty_name.name.clear();
        assert!(
            PathCrossValidator
                .compare(&bundle, &empty_name, 300.0)
                .is_err()
        );

        // Channel mismatch (MT=18 on one side only) fails closed.
        let mut with_fission = ace.clone();
        with_fission.reactions.push(ReactionChannel {
            mt: 18,
            values: vec![0.0, 0.0, 0.0],
            secondary: None,
        });
        assert!(
            PathCrossValidator
                .compare(&bundle, &with_fission, 300.0)
                .is_err()
        );

        // Missing mandatory MT=102 on both sides fails closed.
        let mut no_102_ace = ace;
        no_102_ace.reactions.retain(|r| r.mt != 102);
        let mut no_102_bundle = bundle;
        no_102_bundle.nuclides[0].temperatures[0]
            .reactions
            .retain(|r| r.mt != 102);
        assert!(
            PathCrossValidator
                .compare(&no_102_bundle, &no_102_ace, 300.0)
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn cross_validator_validate_rejects_bad_tolerance_and_reports() {
        let ok_rep = CrossValidation {
            nuclide: "Na-23".into(),
            max_rel_diff: 1.0e-6,
            points: 3,
        };
        assert!(PathCrossValidator.validate(&ok_rep, 1.0e-6).is_ok());
        assert!(PathCrossValidator.validate(&ok_rep, -1.0e-6).is_err());
        assert!(PathCrossValidator.validate(&ok_rep, f64::NAN).is_err());
        assert!(PathCrossValidator.validate(&ok_rep, f64::INFINITY).is_err());
        let zero_pts = CrossValidation {
            nuclide: "Na-23".into(),
            max_rel_diff: 0.0,
            points: 0,
        };
        assert!(PathCrossValidator.validate(&zero_pts, 1.0e-3).is_err());
        let nan_diff = CrossValidation {
            nuclide: "Na-23".into(),
            max_rel_diff: f64::NAN,
            points: 3,
        };
        assert!(PathCrossValidator.validate(&nan_diff, 1.0e-3).is_err());
        let neg_diff = CrossValidation {
            nuclide: "Na-23".into(),
            max_rel_diff: -0.1,
            points: 3,
        };
        assert!(PathCrossValidator.validate(&neg_diff, 1.0e-3).is_err());
    }

    #[test]
    fn fast_xss_float_parser_matches_stdlib_bitwise() -> Result<(), McDataError> {
        let edge_cases = [
            "0.0",
            "-0.0",
            "+0.0e+00",
            "-0.00000000000e+00",
            "1.00000000000e-06",
            "1.08476562500e-06",
            "9.99999999999999e+08",
            "1.23456789012345e-08",
            "0.000012345e-10",
            "1e22",
            "1e-22",
            "1e23",
            "1e-23",
            "1.234567890123456789e+03",
            "42",
            "-3.5",
        ];
        for tok in edge_cases {
            let fast = parse_xss_f64(tok.as_bytes())?;
            let std_val: f64 = tok
                .parse()
                .map_err(|e| ace_err(format!("std parse {tok}: {e}")))?;
            assert_eq!(
                fast.to_bits(),
                std_val.to_bits(),
                "bitwise mismatch for {tok:?}: fast={fast:?} vs std={std_val:?}"
            );
        }
        // Verify 0-ULP bit-identity across every single XSS token in both fixtures.
        let dir = fixture_dir();
        for rel in ["ace/u238_300k.ace", "ace/fe56_300k.ace"] {
            let text = std::fs::read_to_string(dir.join(rel))
                .map_err(|e| ace_err(e.to_string()))?;
            let mut cursor = LineCursor::new(text.as_bytes());
            let _ = parse_header(&mut cursor)?;
            parse_izaw(&mut cursor)?;
            let nxs = parse_int_block::<16>(&mut cursor, 2, "NXS")?;
            let _ = parse_int_block::<32>(&mut cursor, 4, "JXS")?;
            let raw_tail = cursor.remaining_bytes();
            let parsed_xss = parse_xss(raw_tail, nxs[0], text.len())?;
            let tail =
                std::str::from_utf8(raw_tail).map_err(|e| ace_err(e.to_string()))?;
            let mut idx = 0_usize;
            for tok in tail.split_ascii_whitespace() {
                let fast = parse_xss_f64(tok.as_bytes())?;
                let std_val: f64 = tok
                    .parse()
                    .map_err(|e| ace_err(format!("std parse {tok}: {e}")))?;
                assert_eq!(
                    fast.to_bits(),
                    std_val.to_bits(),
                    "fixture {rel} token {tok:?} bitwise mismatch"
                );
                assert_eq!(
                    parsed_xss[idx].to_bits(),
                    std_val.to_bits(),
                    "fixture {rel} parse_xss[{idx}] bitwise mismatch"
                );
                idx += 1;
            }
            assert_eq!(idx, parsed_xss.len());
        }
        Ok(())
    }

    #[test]
    fn cross_validator_temperature_and_awr_boundaries() -> Result<(), McDataError> {
        let ace =
            AsciiAceReader.parse(AceBuilder::minimal_legacy().render().as_bytes())?;
        let bundle = Bundle {
            schema: SCHEMA_VERSION.into(),
            digest: Digest { bytes: [0; 32] },
            nuclides: vec![NuclideCe {
                name: "Na-23".into(),
                awr: ace.awr,
                temperatures: vec![ace.to_temperature_table()?],
                q_fission_ev: None,
                nubar_total: None,
                nubar_prompt: None,
                has_mf4: false,
                has_mf5: false,
                has_mf6: false,
            }],
            thermal_scattering: Vec::new(),
        };
        // Within TEMP_MATCH_TOL_K succeeds; beyond TEMP_MATCH_TOL_K and NaN fail.
        let mut edge = ace.clone();
        edge.kelvin = 300.0 + 0.05;
        assert!(PathCrossValidator.compare(&bundle, &edge, 300.0).is_ok());
        edge.kelvin = 300.0 - 0.09;
        assert!(PathCrossValidator.compare(&bundle, &edge, 300.0).is_ok());
        edge.kelvin = 300.0 + 0.15;
        assert!(PathCrossValidator.compare(&bundle, &edge, 300.0).is_err());
        edge.kelvin = f64::NAN;
        assert!(PathCrossValidator.compare(&bundle, &edge, 300.0).is_err());

        // Invalid bundle AWR (0, negative, NaN, inf) fails closed.
        for bad_awr in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut bad_bundle = bundle.clone();
            bad_bundle.nuclides[0].awr = bad_awr;
            assert!(
                PathCrossValidator
                    .compare(&bad_bundle, &ace, 300.0)
                    .is_err()
            );
        }
        Ok(())
    }
}
