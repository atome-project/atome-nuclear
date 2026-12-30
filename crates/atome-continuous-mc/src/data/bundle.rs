// SPDX-License-Identifier: MIT

//! # Bundle — SHA-256-sealed HDF5 nuclear data bundles (production path)
//!
//! Reads and verifies Schema `3.0.0-ce` HDF5 nuclear data bundles emitted by
//! `atome-ndgen build-ce` (`lib/atome_bundle/ce_writer.ml`).
//!
//! ## Provenance contract
//!
//! Before any HDF5 group or dataset is opened, [`Hdf5BundleReader::open`] reads
//! the complete bundle file bytes and verifies its SHA-256 digest against:
//!
//! 1. `<path>.sha256` sidecar (64 hex digits plus optional ASCII whitespace),
//!    preferred when present. If the sidecar exists and is malformed or
//!    mismatched, opening fails closed without falling back.
//! 2. Sibling `manifest.json` in the same directory when `<path>.sha256` does
//!    not exist (`"bundle_sha256"` emitted by `atome-ndgen build-ce`, or
//!    `"sha256"`). If `"schema_version"` is present in `manifest.json`, it must
//!    match [`crate::data::schema::SCHEMA_VERSION`]. Missing or invalid provenance
//!    always fails closed.
//!
//! ## HDF5 layout contract
//!
//! - `/meta/schema_version`: null-terminated fixed-ASCII string dataset, must
//!   equal [`crate::data::schema::SCHEMA_VERSION`] (encoding size and value checked).
//! - `/meta/union_energy_grid_ev`: `f64` 1-D union energy grid (eV); every
//!   cross-section dataset is aligned to this grid.
//! - `/nuclides/<Z>_<A>_<state>/awr`: positive finite `f64` scalar (or 1-element
//!   1-D dataset) atomic mass ratio to the neutron.
//! - `/nuclides/<Z>_<A>_<state>/zai`: `i32` scalar (or 1-element 1-D dataset)
//!   ZAI identifier, cross-checked against `Z * 10000 + A * 10 + state`.
//! - `/nuclides/<Z>_<A>_<state>/energy_grid_ev`: `f64` 1-D local grid.
//! - `/nuclides/<Z>_<A>_<state>/union_grid_idx`: `i32` 1-D union→local
//!   bracket index map.
//! - `/nuclides/<Z>_<A>_<state>/q_fission_ev`: `f64` scalar / 1-element dataset.
//! - `/nuclides/<Z>_<A>_<state>/T_<kelvin>/temp_k`: `f64` scalar / 1-element.
//! - `/nuclides/<Z>_<A>_<state>/T_<kelvin>/mt_list`: `i32` 1-D MT numbers.
//! - `/nuclides/<Z>_<A>_<state>/T_<kelvin>/xs/<MT>`: `f64` 1-D values aligned
//!   to the nuclide-local `energy_grid_ev` when present and matching (Schema
//!   `3.0.0-ce` emitted by `atome-ndgen build-ce`), or to
//!   `/meta/union_energy_grid_ev` for pre-unionized bundles; the `xs` member
//!   set must equal `mt_list`.
//! - Loaded temperatures are sorted ascending by `kelvin`; duplicate `kelvin`
//!   values fail closed.
//! - Optional `nubar`, `mf4`/`mf5`/`mf6`, `T_<kelvin>/urr` (accepting either
//!   monotonic CDFs or normalized PDF band weights from `atome-ndgen PURR`),
//!   and `/thermal_scattering` groups are supported when present; any other
//!   unrecognized group under `/nuclides/<name>` or `T_<kelvin>` fails closed
//!   rather than being silently skipped. Extra scalar metadata under `/meta`
//!   is tolerated (no physics data).
//!
//! ## Verification guarantees
//!
//! - Arbitrary bytes never panic: I/O failures, digest mismatches, schema drift,
//!   malformed JSON/HDF5 layouts, and schema-validation violations all return
//!   [`McDataError::Bundle`] or [`McDataError::Schema`].
//! - Every temperature table passes [`TemperatureTable::new`] (strictly
//!   increasing grid, finite non-negative aligned channels, unique MTs).
//!
//! ```
//! use atome_continuous_mc::data::bundle::{BundleReader, Hdf5BundleReader};
//! use atome_continuous_mc::data::error::McDataError;
//!
//! # fn main() -> Result<(), McDataError> {
//! let reader = Hdf5BundleReader;
//! // SHA-256 of the empty byte slice.
//! let empty_hex =
//!     "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
//! let digest = reader.parse_digest(empty_hex)?;
//! reader.verify(b"", &digest)?;
//! assert!(reader.verify(b"tampered", &digest).is_err());
//! # Ok(())
//! # }
//! ```

use std::fmt::Write as _;
use std::io::{BufRead as _, BufReader};
use std::path::{Path, PathBuf};

use hdf5_metno::types::FixedAscii;
use sha2::Digest as _;
use sha2::Sha256;

use crate::data::error::McDataError;
use crate::data::schema::{
    ELEMENT_SYMBOLS, NuclideCe, ReactionChannel, SCHEMA_VERSION, TemperatureTable,
    ThermalScattering,
};

// - constants section                                                                - //

/// Null-terminated fixed-ASCII storage size of `/meta/schema_version`.
const SCHEMA_VERSION_STORAGE_BYTES: usize = SCHEMA_VERSION.len() + 1;

/// Streaming buffer size (64 KiB) for SHA-256 provenance verification.
const STREAM_BUF_BYTES: usize = 64 * 1024;

/// Maximum nesting depth allowed while scanning sibling `manifest.json`.
const MAX_JSON_DEPTH: usize = 32;

// - structures section                                                               - //

/// SHA-256 provenance digest of a complete bundle file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Digest {
    /// Raw digest bytes.
    pub bytes: [u8; 32],
}

/// A verified Schema 3.x-CE nuclear data bundle.
#[derive(Debug, Clone, PartialEq)]
pub struct Bundle {
    /// Bundle schema version (must equal [`crate::data::schema::SCHEMA_VERSION`]).
    pub schema: String,
    /// SHA-256 of the complete bundle file (provenance seal).
    pub digest: Digest,
    /// Nuclide data sets.
    pub nuclides: Vec<NuclideCe>,
    /// Optional Schema `3.0.0-ce` bound thermal scattering laws (`MF=7`).
    pub thermal_scattering: Vec<ThermalScattering>,
}

// - traits section                                                                   - //

/// Bundle reading and verification.
pub trait BundleReader {
    /// Opens and SHA-256-verifies a bundle and its sidecar.
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Bundle`] on I/O failure, digest mismatch,
    /// schema drift, malformed layout, or schema-validation failure.
    fn open(&self, path: &Path) -> Result<Bundle, McDataError>;

    /// Verifies the digest of complete in-memory file bytes.
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Bundle`] on digest mismatch.
    fn verify(&self, payload: &[u8], expected: &Digest) -> Result<(), McDataError>;

    /// Parses exactly 64 hexadecimal digits plus optional whitespace.
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Bundle`] on invalid length or digits.
    fn parse_digest(&self, text: &str) -> Result<Digest, McDataError>;
}

// - manifest parser section                                                          - //

/// HDF5 bundle reader for the `atome-ndgen` Schema 3.0.0-ce layout.
#[derive(Debug, Clone, Copy, Default)]
pub struct Hdf5BundleReader;

fn bundle_err(message: String) -> McDataError {
    McDataError::Bundle(message)
}

fn io_err(what: &str, error: &std::io::Error) -> McDataError {
    bundle_err(format!("{what}: {error}"))
}

fn sibling_manifest_path(bundle_path: &Path) -> PathBuf {
    bundle_path.parent().map_or_else(
        || PathBuf::from("manifest.json"),
        |dir| dir.join("manifest.json"),
    )
}

/// Top-level fields extracted from a sibling `manifest.json`.
#[derive(Default)]
struct ManifestFields {
    bundle_sha256: Option<String>,
    sha256: Option<String>,
    schema_version: Option<String>,
}

/// Strict, zero-dependency RFC 8259 JSON scanner for `manifest.json`.
struct JsonCursor<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn peek(&self) -> Option<u8> {
        self.src.as_bytes().get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), McDataError> {
        if self.peek() == Some(expected) {
            self.pos += 1;
            Ok(())
        } else {
            Err(bundle_err(format!(
                "manifest.json: expected '{}' at byte {}",
                char::from(expected),
                self.pos
            )))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, McDataError> {
        let end = self
            .pos
            .checked_add(4)
            .ok_or_else(|| bundle_err("manifest.json: unicode escape overflow".into()))?;
        let digits = self.src.get(self.pos..end).ok_or_else(|| {
            bundle_err("manifest.json: truncated unicode escape".into())
        })?;
        if !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(bundle_err(format!(
                "manifest.json: invalid unicode escape \\u{digits}"
            )));
        }
        let code = u16::from_str_radix(digits, 16)
            .map_err(|e| bundle_err(format!("manifest.json: unicode escape: {e}")))?;
        self.pos = end;
        Ok(code)
    }

    fn parse_escape(&mut self) -> Result<char, McDataError> {
        let Some(esc) = self.peek() else {
            return Err(bundle_err("manifest.json: truncated string escape".into()));
        };
        self.pos += 1;
        match esc {
            b'"' => Ok('"'),
            b'\\' => Ok('\\'),
            b'/' => Ok('/'),
            b'b' => Ok('\u{0008}'),
            b'f' => Ok('\u{000C}'),
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b't' => Ok('\t'),
            b'u' => {
                let code = self.parse_hex4()?;
                char::from_u32(u32::from(code)).ok_or_else(|| {
                    bundle_err(format!(
                        "manifest.json: unsupported unicode code unit 0x{code:04x}"
                    ))
                })
            }
            _ => Err(bundle_err(format!(
                "manifest.json: unknown escape at byte {}",
                self.pos
            ))),
        }
    }

    fn parse_string(&mut self) -> Result<String, McDataError> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        while let Some(rest) = self.src.get(self.pos..) {
            let Some(ch) = rest.chars().next() else {
                break;
            };
            self.pos += ch.len_utf8();
            match ch {
                '"' => return Ok(out),
                '\\' => out.push(self.parse_escape()?),
                c if c < '\u{0020}' => {
                    return Err(bundle_err(
                        "manifest.json: unescaped control character in string".into(),
                    ));
                }
                c => out.push(c),
            }
        }
        Err(bundle_err("manifest.json: unterminated string".into()))
    }

    fn skip_digits(&mut self) -> Result<(), McDataError> {
        let start = self.pos;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(bundle_err(format!(
                "manifest.json: expected digit at byte {}",
                self.pos
            )));
        }
        Ok(())
    }

    fn skip_number(&mut self) -> Result<(), McDataError> {
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => {
                return Err(bundle_err(format!(
                    "manifest.json: invalid number at byte {}",
                    self.pos
                )));
            }
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            self.skip_digits()?;
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            self.skip_digits()?;
        }
        Ok(())
    }

    fn skip_literal(&mut self, literal: &str) -> Result<(), McDataError> {
        let matches = self
            .src
            .get(self.pos..)
            .is_some_and(|rest| rest.starts_with(literal));
        if !matches {
            return Err(bundle_err(format!(
                "manifest.json: invalid literal at byte {}",
                self.pos
            )));
        }
        self.pos += literal.len();
        Ok(())
    }

    fn skip_array(&mut self, depth: usize) -> Result<(), McDataError> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_value(depth)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b']') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => {
                    return Err(bundle_err(format!(
                        "manifest.json: expected ',' or ']' at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn skip_object(&mut self, depth: usize) -> Result<(), McDataError> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            let _ = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_value(depth)?;
            self.skip_ws();
            match self.peek() {
                Some(b',') => {
                    self.pos += 1;
                    self.skip_ws();
                }
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(());
                }
                _ => {
                    return Err(bundle_err(format!(
                        "manifest.json: expected ',' or '}}' at byte {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), McDataError> {
        if depth >= MAX_JSON_DEPTH {
            return Err(bundle_err("manifest.json: nesting depth exceeded".into()));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => self.skip_object(depth + 1),
            Some(b'[') => self.skip_array(depth + 1),
            Some(b't') => self.skip_literal("true"),
            Some(b'f') => self.skip_literal("false"),
            Some(b'n') => self.skip_literal("null"),
            Some(b'-' | b'0'..=b'9') => self.skip_number(),
            _ => Err(bundle_err(format!(
                "manifest.json: unexpected value at byte {}",
                self.pos
            ))),
        }
    }
}

fn parse_manifest_fields(text: &str) -> Result<ManifestFields, McDataError> {
    let mut cursor = JsonCursor::new(text);
    cursor.skip_ws();
    cursor.expect_byte(b'{')?;
    cursor.skip_ws();
    let mut fields = ManifestFields::default();
    let mut seen_keys: Vec<String> = Vec::new();
    if cursor.peek() == Some(b'}') {
        cursor.pos += 1;
    } else {
        loop {
            let key = cursor.parse_string()?;
            if seen_keys.contains(&key) {
                return Err(bundle_err(format!(
                    "manifest.json: duplicate top-level key {key:?}"
                )));
            }
            seen_keys.push(key.clone());
            cursor.skip_ws();
            cursor.expect_byte(b':')?;
            cursor.skip_ws();
            match key.as_str() {
                "bundle_sha256" => fields.bundle_sha256 = Some(cursor.parse_string()?),
                "sha256" => fields.sha256 = Some(cursor.parse_string()?),
                "schema_version" => fields.schema_version = Some(cursor.parse_string()?),
                _ => cursor.skip_value(1)?,
            }
            cursor.skip_ws();
            match cursor.peek() {
                Some(b',') => {
                    cursor.pos += 1;
                    cursor.skip_ws();
                }
                Some(b'}') => {
                    cursor.pos += 1;
                    break;
                }
                _ => {
                    return Err(bundle_err(format!(
                        "manifest.json: expected ',' or '}}' at byte {}",
                        cursor.pos
                    )));
                }
            }
        }
    }
    cursor.skip_ws();
    if cursor.pos != cursor.src.len() {
        return Err(bundle_err(format!(
            "manifest.json: trailing content at byte {}",
            cursor.pos
        )));
    }
    Ok(fields)
}

// - hdf5 reader implementation section                                               - //

impl Hdf5BundleReader {
    /// Parses a producer ZAI group name (`<Z>_<A>_<state>`, e.g. `92_238_0`)
    /// into `(nuclide_name, expected_zai)` where
    /// `expected_zai = Z * 10000 + A * 10 + state`.
    ///
    /// # Errors
    ///
    /// Returns [`McDataError::Bundle`] on a malformed group name, an atomic
    /// number outside `1..=118`, a mass number outside `1..=999`, or an
    /// isomeric state outside `0..=9`.
    fn parse_zai_group(group: &str) -> Result<(String, i32), McDataError> {
        let mut parts = group.split('_');
        let z_text = parts
            .next()
            .ok_or_else(|| bundle_err(format!("malformed nuclide group {group}")))?;
        let a_text = parts
            .next()
            .ok_or_else(|| bundle_err(format!("malformed nuclide group {group}")))?;
        let state_text = parts
            .next()
            .ok_or_else(|| bundle_err(format!("malformed nuclide group {group}")))?;
        if parts.next().is_some() {
            return Err(bundle_err(format!("malformed nuclide group {group}")));
        }
        let z = z_text
            .parse::<u32>()
            .map_err(|e| bundle_err(format!("bad Z in {group}: {e}")))?;
        let a = a_text
            .parse::<u32>()
            .map_err(|e| bundle_err(format!("bad A in {group}: {e}")))?;
        let state = state_text
            .parse::<u32>()
            .map_err(|e| bundle_err(format!("bad state in {group}: {e}")))?;
        if a == 0 || a >= 1_000 {
            return Err(bundle_err(format!("mass number out of range in {group}")));
        }
        if state >= 10 {
            return Err(bundle_err(format!("isomer state out of range in {group}")));
        }
        let index = usize::try_from(z).map_err(|e| bundle_err(format!("bad Z: {e}")))?;
        let symbol = ELEMENT_SYMBOLS
            .get(index)
            .copied()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| bundle_err(format!("unknown element Z={z}")))?;
        let expected_zai = z
            .checked_mul(10_000)
            .and_then(|v| a.checked_mul(10).and_then(|a10| v.checked_add(a10)))
            .and_then(|v| v.checked_add(state))
            .and_then(|v| i32::try_from(v).ok())
            .ok_or_else(|| bundle_err(format!("ZAI overflow in {group}")))?;
        let label = if state == 0 {
            format!("{symbol}-{a}")
        } else {
            format!("{symbol}-{a}m{state}")
        };
        Ok((label, expected_zai))
    }

    /// Reads the fixed-ASCII schema-version dataset, checking the
    /// producer's null-terminated encoding size against the expected
    /// string length.
    fn read_schema_version(dataset: &hdf5_metno::Dataset) -> Result<String, McDataError> {
        let size = dataset
            .dtype()
            .map_err(|e| bundle_err(format!("schema_version dtype: {e}")))?
            .size();
        if size != SCHEMA_VERSION_STORAGE_BYTES {
            return Err(bundle_err(format!(
                "schema_version encoding size {size} != expected \
                 {SCHEMA_VERSION_STORAGE_BYTES}"
            )));
        }
        let raw: Vec<FixedAscii<SCHEMA_VERSION_STORAGE_BYTES>> = dataset
            .read_raw()
            .map_err(|e| bundle_err(format!("schema_version read: {e}")))?;
        let first = raw
            .first()
            .ok_or_else(|| bundle_err("schema_version is empty".into()))?;
        Ok(first.as_str().to_owned())
    }

    /// Reads a scalar or 1-element 1-D `f64` dataset.
    fn read_scalar1(
        dataset: &hdf5_metno::Dataset,
        what: &str,
    ) -> Result<f64, McDataError> {
        let shape = dataset.shape();
        if !shape.is_empty() && shape.as_slice() != [1] {
            return Err(bundle_err(format!(
                "{what} has unsupported shape {shape:?}"
            )));
        }
        let values: Vec<f64> = dataset
            .read_raw()
            .map_err(|e| bundle_err(format!("{what} read: {e}")))?;
        if values.len() != 1 {
            return Err(bundle_err(format!("{what} has {} elements", values.len())));
        }
        values
            .first()
            .copied()
            .ok_or_else(|| bundle_err(format!("{what} is empty")))
    }

    /// Reads a scalar or 1-element 1-D `i32` dataset (the producer writes
    /// `zai` as a true HDF5 scalar; 1-element 1-D is also accepted).
    fn read_i32_scalar(
        dataset: &hdf5_metno::Dataset,
        what: &str,
    ) -> Result<i32, McDataError> {
        let shape = dataset.shape();
        if !shape.is_empty() && shape.as_slice() != [1] {
            return Err(bundle_err(format!(
                "{what} has unsupported shape {shape:?}"
            )));
        }
        let values: Vec<i32> = dataset
            .read_raw()
            .map_err(|e| bundle_err(format!("{what} read: {e}")))?;
        if values.len() != 1 {
            return Err(bundle_err(format!("{what} has {} elements", values.len())));
        }
        values
            .first()
            .copied()
            .ok_or_else(|| bundle_err(format!("{what} is empty")))
    }

    /// Extracts and validates the bundle digest from sibling `manifest.json`.
    fn parse_manifest_digest(self, text: &str) -> Result<Digest, McDataError> {
        let fields = parse_manifest_fields(text)?;
        if let Some(schema) = fields.schema_version
            && schema != SCHEMA_VERSION
        {
            return Err(bundle_err(format!(
                "manifest schema drift: {schema} != {SCHEMA_VERSION}"
            )));
        }
        match (fields.bundle_sha256, fields.sha256) {
            (Some(bundle_hex), Some(plain_hex)) => {
                let d_bundle = self.parse_digest(&bundle_hex)?;
                let d_plain = self.parse_digest(&plain_hex)?;
                if d_bundle != d_plain {
                    return Err(bundle_err(
                        "manifest.json has conflicting bundle_sha256 and sha256 fields"
                            .into(),
                    ));
                }
                Ok(d_bundle)
            }
            (Some(hex), None) | (None, Some(hex)) => self.parse_digest(&hex),
            (None, None) => Err(bundle_err(
                "manifest.json missing bundle_sha256/sha256 field".into(),
            )),
        }
    }

    /// Resolves the expected SHA-256 digest: prefers `<path>.sha256` sidecar
    /// when present, otherwise falls back to sibling `manifest.json`.
    fn resolve_expected_digest(self, path: &Path) -> Result<Digest, McDataError> {
        let sidecar = path.with_extension("sha256");
        match std::fs::read_to_string(&sidecar) {
            Ok(sidecar_text) => self.parse_digest(&sidecar_text),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                let manifest = sibling_manifest_path(path);
                let manifest_text =
                    std::fs::read_to_string(&manifest).map_err(|merr| {
                        bundle_err(format!(
                            "missing sidecar {} and manifest {}: {merr}",
                            sidecar.display(),
                            manifest.display()
                        ))
                    })?;
                self.parse_manifest_digest(&manifest_text)
            }
            Err(err) => Err(io_err("sidecar read", &err)),
        }
    }

    /// Reads a 1-D dataset directly into a `Vec<T>` without an intermediate
    /// `ndarray` allocation/copy, enforcing 1-D rank (fail-closed).
    fn read_1d_vec<T: hdf5_metno::H5Type>(
        dataset: &hdf5_metno::Dataset,
        what: &str,
    ) -> Result<Vec<T>, McDataError> {
        let ndim = dataset.ndim();
        if ndim != 1 {
            return Err(bundle_err(format!(
                "{what} expected 1-D dataset, got {ndim}-D"
            )));
        }
        dataset
            .read_raw()
            .map_err(|e| bundle_err(format!("{what} read: {e}")))
    }

    /// Streams the bundle file in 64 KiB chunks into SHA-256 and verifies
    /// the digest without loading the full file into memory.
    fn verify_file_streaming(path: &Path, expected: &Digest) -> Result<(), McDataError> {
        let file = std::fs::File::open(path).map_err(|e| io_err("bundle read", &e))?;
        let mut reader = BufReader::with_capacity(STREAM_BUF_BYTES, file);
        let mut hasher = Sha256::new();
        loop {
            let chunk = reader.fill_buf().map_err(|e| io_err("bundle read", &e))?;
            if chunk.is_empty() {
                break;
            }
            hasher.update(chunk);
            let consumed = chunk.len();
            reader.consume(consumed);
        }
        let actual = hasher.finalize();
        if actual.as_slice() != expected.bytes.as_slice() {
            return Err(bundle_err("sha256 provenance mismatch".into()));
        }
        Ok(())
    }

    /// Reads optional `(x, y)` tabulated `nubar/{total,prompt}` curve.
    #[allow(
        clippy::type_complexity,
        reason = "optional tabulated (energy, nubar) pair matches NuclideCe layout"
    )]
    fn read_nubar_curve(
        nubar_group: &hdf5_metno::Group,
        which: &str,
        label: &str,
    ) -> Result<Option<(Vec<f64>, Vec<f64>)>, McDataError> {
        let Ok(sub) = nubar_group.group(which) else {
            return Ok(None);
        };
        let x_ds = sub
            .dataset("x")
            .map_err(|e| bundle_err(format!("{label}/nubar/{which}/x: {e}")))?;
        let y_ds = sub
            .dataset("y")
            .map_err(|e| bundle_err(format!("{label}/nubar/{which}/y: {e}")))?;
        let xs: Vec<f64> = Self::read_1d_vec(&x_ds, &format!("{label}/nubar/{which}/x"))?;
        let ys: Vec<f64> = Self::read_1d_vec(&y_ds, &format!("{label}/nubar/{which}/y"))?;
        if xs.is_empty() || xs.len() != ys.len() {
            return Err(bundle_err(format!(
                "{label}/nubar/{which}: invalid length x={} y={}",
                xs.len(),
                ys.len()
            )));
        }
        if xs.iter().any(|v| !v.is_finite() || *v < 0.0)
            || xs.windows(2).any(|w| w[0] > w[1])
            || ys.iter().any(|v| !v.is_finite() || *v <= 0.0)
        {
            return Err(bundle_err(format!(
                "{label}/nubar/{which}: x must be finite non-decreasing (>= 0) \
                 and y must be > 0"
            )));
        }
        Ok(Some((xs, ys)))
    }

    /// Normalizes one URR probability row into a monotonic CDF ending at `1.0`.
    /// Accepts either an already-cumulative CDF (`last ≈ 1.0`, non-decreasing)
    /// or normalized PDF band weights (`sum ≈ 1.0`, as emitted by `atome-ndgen`
    /// `PURR`). Rejects empty, non-finite, negative, or unnormalized rows.
    fn normalize_urr_cdf(raw: &[f64], label: &str) -> Result<Vec<f64>, McDataError> {
        if raw.is_empty() || raw.iter().any(|v| !v.is_finite() || *v < 0.0) {
            return Err(bundle_err(format!(
                "{label}/urr: prob row has invalid or negative entry"
            )));
        }
        let is_non_dec = raw.windows(2).all(|w| w[0] <= w[1]);
        let last = raw.last().copied().unwrap_or(0.0);
        if is_non_dec && (last - 1.0).abs() <= 1.0e-12 {
            let mut cdf = raw.to_vec();
            if let Some(end) = cdf.last_mut() {
                *end = 1.0;
            }
            return Ok(cdf);
        }
        let sum: f64 = raw.iter().sum();
        if (sum - 1.0).abs() <= 1.0e-6 {
            let mut cdf = Vec::with_capacity(raw.len());
            let mut acc = 0.0_f64;
            let mut prev = 0.0_f64;
            for &p in raw {
                acc += p / sum;
                let clamped = acc.max(prev).min(1.0);
                cdf.push(clamped);
                prev = clamped;
            }
            if let Some(end) = cdf.last_mut() {
                *end = 1.0;
            }
            return Ok(cdf);
        }
        Err(bundle_err(format!(
            "{label}/urr: prob row is neither CDF nor normalized PDF (sum={sum})"
        )))
    }

    /// Reads optional `T_<K>/urr` probability tables emitted by `ce_writer.ml`.
    fn read_urr_tables(
        temp_group: &hdf5_metno::Group,
        label: &str,
        grid: &[f64],
    ) -> Result<Vec<crate::data::schema::ProbabilityTable>, McDataError> {
        let Ok(urr) = temp_group.group("urr") else {
            return Ok(Vec::new());
        };
        let n_bins_ds = urr
            .dataset("n_bins")
            .map_err(|e| bundle_err(format!("{label}/urr/n_bins: {e}")))?;
        let n_bins_i32 =
            Self::read_i32_scalar(&n_bins_ds, &format!("{label}/urr/n_bins"))?;
        let n_bins = usize::try_from(n_bins_i32)
            .ok()
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                bundle_err(format!("{label}/urr/n_bins must be > 0, got {n_bins_i32}"))
            })?;
        let e_ds = urr
            .dataset("e_grid_ev")
            .map_err(|e| bundle_err(format!("{label}/urr/e_grid_ev: {e}")))?;
        let p_ds = urr
            .dataset("prob")
            .map_err(|e| bundle_err(format!("{label}/urr/prob: {e}")))?;
        let tot_ds = urr
            .dataset("tot")
            .map_err(|e| bundle_err(format!("{label}/urr/tot: {e}")))?;
        let e_grid: Vec<f64> =
            Self::read_1d_vec(&e_ds, &format!("{label}/urr/e_grid_ev"))?;
        let prob_flat: Vec<f64> = p_ds
            .read_raw()
            .map_err(|e| bundle_err(format!("{label}/urr/prob read: {e}")))?;
        let tot_flat: Vec<f64> = tot_ds
            .read_raw()
            .map_err(|e| bundle_err(format!("{label}/urr/tot read: {e}")))?;
        let nu = e_grid.len();
        let expected = nu
            .checked_mul(n_bins)
            .ok_or_else(|| bundle_err(format!("{label}/urr: size overflow")))?;
        if nu < 2 || prob_flat.len() != expected || tot_flat.len() != expected {
            return Err(bundle_err(format!(
                "{label}/urr: shape mismatch nu={nu} n_bins={n_bins} prob={} tot={}",
                prob_flat.len(),
                tot_flat.len()
            )));
        }
        let g_lo = grid.first().copied().unwrap_or(0.0);
        let g_hi = grid.last().copied().unwrap_or(0.0);
        let mut tables = Vec::with_capacity(nu.saturating_sub(1));
        for i in 0..nu.saturating_sub(1) {
            let lo = e_grid[i];
            let hi = e_grid[i + 1];
            if !(lo > 0.0 && lo < hi && lo >= g_lo && hi <= g_hi) {
                return Err(bundle_err(format!(
                    "{label}/urr: window [{lo}, {hi}] outside grid [{g_lo}, {g_hi}]"
                )));
            }
            let base = i * n_bins;
            let probs = Self::normalize_urr_cdf(&prob_flat[base..base + n_bins], label)?;
            let tot = tot_flat[base..base + n_bins].to_vec();
            let pt = crate::data::schema::ProbabilityTable {
                window: (lo, hi),
                probabilities: probs,
                total_xs: tot,
            };
            pt.validate()?;
            tables.push(pt);
        }
        Ok(tables)
    }

    /// Reads the optional nuclide-local `/nuclides/<name>/energy_grid_ev`
    /// dataset emitted by `atome-ndgen build-ce`, failing closed if empty.
    fn read_local_grid(
        group: &hdf5_metno::Group,
        name: &str,
    ) -> Result<Vec<f64>, McDataError> {
        let lg_ds = group
            .dataset("energy_grid_ev")
            .map_err(|e| bundle_err(format!("nuclides/{name}/energy_grid_ev: {e}")))?;
        let lg: Vec<f64> =
            Self::read_1d_vec(&lg_ds, &format!("nuclides/{name}/energy_grid_ev"))?;
        if lg.is_empty() {
            return Err(bundle_err(format!(
                "nuclides/{name}/energy_grid_ev is empty"
            )));
        }
        Ok(lg)
    }

    /// Loads, sorts ascending by Kelvin, and verifies unique temperature
    /// tables for one nuclide group.
    fn read_nuclide_temperatures(
        group: &hdf5_metno::Group,
        name: &str,
        members: &[String],
        temp_count: usize,
        grid: &[f64],
        local_grid: Option<&[f64]>,
    ) -> Result<Vec<TemperatureTable>, McDataError> {
        let mut temperatures = Vec::with_capacity(temp_count);
        for member in members {
            if !member.starts_with("T_") {
                continue;
            }
            let temp_group = group
                .group(member)
                .map_err(|e| bundle_err(format!("nuclides/{name}/{member}: {e}")))?;
            let label = format!("nuclides/{name}/{member}");
            temperatures.push(Self::read_temperature(
                &temp_group,
                &label,
                grid,
                local_grid,
            )?);
        }
        if temperatures.is_empty() {
            return Err(bundle_err(format!("nuclide {name} has no temperatures")));
        }
        // HDF5 member_names() is lexicographic (e.g. T_1000 before T_300);
        // sort ascending by Kelvin and fail closed on duplicate temperatures.
        temperatures.sort_by(|a, b| a.kelvin.total_cmp(&b.kelvin));
        for pair in temperatures.windows(2) {
            if pair[0].kelvin >= pair[1].kelvin {
                return Err(bundle_err(format!(
                    "nuclide {name} has duplicate temperature {} K",
                    pair[0].kelvin
                )));
            }
        }
        Ok(temperatures)
    }

    /// Reads one nuclide group (`/nuclides/<Z>_<A>_<state>`), validating ZAI,
    /// AWR positivity, supported member layout, and sorted unique temperatures.
    fn read_nuclide(
        group: &hdf5_metno::Group,
        name: &str,
        grid: &[f64],
    ) -> Result<NuclideCe, McDataError> {
        let (nuclide_name, expected_zai) = Self::parse_zai_group(name)?;
        let members = group
            .member_names()
            .map_err(|e| bundle_err(format!("nuclide {name} members: {e}")))?;
        let mut temp_count = 0_usize;
        let mut has_local_grid = false;
        let mut has_q_fission = false;
        let mut has_nubar = false;
        let mut has_mf4 = false;
        let mut has_mf5 = false;
        let mut has_mf6 = false;
        for member in &members {
            let known_dataset = matches!(
                member.as_str(),
                "awr" | "zai" | "energy_grid_ev" | "union_grid_idx" | "q_fission_ev"
            );
            if member == "energy_grid_ev" {
                has_local_grid = true;
            } else if member == "q_fission_ev" {
                has_q_fission = true;
            } else if member == "nubar" {
                has_nubar = true;
            } else if member == "mf4" {
                has_mf4 = true;
            } else if member == "mf5" {
                has_mf5 = true;
            } else if member == "mf6" {
                has_mf6 = true;
            } else if member.starts_with("T_") {
                temp_count += 1;
            } else if !known_dataset {
                return Err(bundle_err(format!(
                    "unsupported data group nuclides/{name}/{member}"
                )));
            }
        }
        let zai_dataset = group
            .dataset("zai")
            .map_err(|e| bundle_err(format!("nuclides/{name}/zai: {e}")))?;
        let actual_zai =
            Self::read_i32_scalar(&zai_dataset, &format!("nuclides/{name}/zai"))?;
        if actual_zai != expected_zai {
            return Err(bundle_err(format!(
                "nuclides/{name}/zai mismatch: dataset has {actual_zai}, \
                 expected {expected_zai}"
            )));
        }
        let awr_dataset = group
            .dataset("awr")
            .map_err(|e| bundle_err(format!("nuclides/{name}/awr: {e}")))?;
        let awr = Self::read_scalar1(&awr_dataset, &format!("nuclides/{name}/awr"))?;
        if !awr.is_finite() || awr <= 0.0 {
            return Err(bundle_err(format!(
                "nuclides/{name}/awr must be positive and finite, got {awr}"
            )));
        }
        let q_fission_ev = if has_q_fission {
            let q_ds = group
                .dataset("q_fission_ev")
                .map_err(|e| bundle_err(format!("nuclides/{name}/q_fission_ev: {e}")))?;
            let q = Self::read_scalar1(&q_ds, &format!("nuclides/{name}/q_fission_ev"))?;
            if !q.is_finite() || q < 0.0 {
                return Err(bundle_err(format!(
                    "nuclides/{name}/q_fission_ev must be finite and >= 0, got {q}"
                )));
            }
            Some(q)
        } else {
            None
        };
        let (nubar_total, nubar_prompt) = if has_nubar {
            let nb = group
                .group("nubar")
                .map_err(|e| bundle_err(format!("nuclides/{name}/nubar: {e}")))?;
            let lbl = format!("nuclides/{name}");
            (
                Self::read_nubar_curve(&nb, "total", &lbl)?,
                Self::read_nubar_curve(&nb, "prompt", &lbl)?,
            )
        } else {
            (None, None)
        };
        let local_grid = if has_local_grid {
            Some(Self::read_local_grid(group, name)?)
        } else {
            None
        };
        let temperatures = Self::read_nuclide_temperatures(
            group,
            name,
            &members,
            temp_count,
            grid,
            local_grid.as_deref(),
        )?;
        Ok(NuclideCe {
            name: nuclide_name,
            awr,
            temperatures,
            q_fission_ev,
            nubar_total,
            nubar_prompt,
            has_mf4,
            has_mf5,
            has_mf6,
        })
    }

    /// Reads one optional `/thermal_scattering/<name>` group emitted by
    /// `atome-ndgen` Schema `3.0.0-ce` (`ce_writer.ml`).
    fn read_thermal_scattering(
        group: &hdf5_metno::Group,
        name: &str,
    ) -> Result<ThermalScattering, McDataError> {
        let bound_zai_ds = group.dataset("bound_zai").map_err(|e| {
            bundle_err(format!("thermal_scattering/{name}/bound_zai: {e}"))
        })?;
        let bound_zai = Self::read_i32_scalar(
            &bound_zai_ds,
            &format!("thermal_scattering/{name}/bound_zai"),
        )?;
        let z_u32 = u32::try_from(bound_zai / 10_000)
            .map_err(|_| bundle_err(format!("bad bound_zai {bound_zai} for {name}")))?;
        let a_u32 = u32::try_from((bound_zai / 10) % 1_000)
            .map_err(|_| bundle_err(format!("bad bound_zai {bound_zai} for {name}")))?;
        let z_idx = usize::try_from(z_u32)
            .map_err(|_| bundle_err(format!("bad Z in bound_zai {bound_zai}")))?;
        let symbol = ELEMENT_SYMBOLS
            .get(z_idx)
            .copied()
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                bundle_err(format!("unknown bound element Z={z_u32} in {name}"))
            })?;
        let nuclide = format!("{symbol}-{a_u32}");

        let e_max_ds = group.dataset("e_max_ev").map_err(|e| {
            bundle_err(format!("thermal_scattering/{name}/e_max_ev: {e}"))
        })?;
        let e_max_ev = Self::read_scalar1(
            &e_max_ds,
            &format!("thermal_scattering/{name}/e_max_ev"),
        )?;
        let t_ds = group.dataset("temperatures_k").map_err(|e| {
            bundle_err(format!("thermal_scattering/{name}/temperatures_k: {e}"))
        })?;
        let temperatures_k: Vec<f64> = Self::read_1d_vec(
            &t_ds,
            &format!("thermal_scattering/{name}/temperatures_k"),
        )?;
        let a_ds = group.dataset("alpha_grid").map_err(|e| {
            bundle_err(format!("thermal_scattering/{name}/alpha_grid: {e}"))
        })?;
        let alpha_grid: Vec<f64> =
            Self::read_1d_vec(&a_ds, &format!("thermal_scattering/{name}/alpha_grid"))?;
        let b_ds = group.dataset("beta_grid").map_err(|e| {
            bundle_err(format!("thermal_scattering/{name}/beta_grid: {e}"))
        })?;
        let beta_grid: Vec<f64> =
            Self::read_1d_vec(&b_ds, &format!("thermal_scattering/{name}/beta_grid"))?;
        let s_ds = group.dataset("s_alpha_beta").map_err(|e| {
            bundle_err(format!("thermal_scattering/{name}/s_alpha_beta: {e}"))
        })?;
        let s_alpha_beta: Vec<f64> =
            Self::read_1d_vec(&s_ds, &format!("thermal_scattering/{name}/s_alpha_beta"))?;

        let ts = ThermalScattering {
            bound: name.to_owned(),
            nuclide,
            temperatures_k,
            alpha_grid,
            beta_grid,
            s_alpha_beta,
            e_max_ev,
        };
        ts.validate()?;
        Ok(ts)
    }

    /// Reads one temperature group into a validated [`TemperatureTable`],
    /// failing closed on any unsupported data group. Uses `local_grid` when
    /// present and matching `xs/<MT>` length (as written by `atome-ndgen`),
    /// otherwise `union_grid` for pre-unionized bundles.
    fn read_temperature(
        group: &hdf5_metno::Group,
        label: &str,
        union_grid: &[f64],
        local_grid: Option<&[f64]>,
    ) -> Result<TemperatureTable, McDataError> {
        for member in group
            .member_names()
            .map_err(|e| bundle_err(format!("{label} members: {e}")))?
        {
            if member != "temp_k"
                && member != "mt_list"
                && member != "xs"
                && member != "urr"
            {
                return Err(bundle_err(format!(
                    "unsupported data group {label}/{member}"
                )));
            }
        }
        let temp_dataset = group
            .dataset("temp_k")
            .map_err(|e| bundle_err(format!("{label}/temp_k: {e}")))?;
        let kelvin = Self::read_scalar1(&temp_dataset, &format!("{label}/temp_k"))?;
        let mt_dataset = group
            .dataset("mt_list")
            .map_err(|e| bundle_err(format!("{label}/mt_list: {e}")))?;
        let mt_list: Vec<i32> =
            Self::read_1d_vec(&mt_dataset, &format!("{label}/mt_list"))?;
        if mt_list.is_empty() {
            return Err(bundle_err(format!("{label}/mt_list is empty")));
        }
        let xs_group = group
            .group("xs")
            .map_err(|e| bundle_err(format!("{label}/xs: {e}")))?;
        let mut xs_mts: Vec<i32> = xs_group
            .member_names()
            .map_err(|e| bundle_err(format!("{label}/xs members: {e}")))?
            .iter()
            .map(|name| {
                name.parse::<i32>()
                    .map_err(|e| bundle_err(format!("bad MT dataset {name}: {e}")))
            })
            .collect::<Result<Vec<i32>, McDataError>>()?;
        xs_mts.sort_unstable();
        let mt_matches = if mt_list.is_sorted() {
            xs_mts == mt_list
        } else {
            let mut sorted_mt_list = mt_list.clone();
            sorted_mt_list.sort_unstable();
            xs_mts == sorted_mt_list
        };
        if !mt_matches {
            return Err(bundle_err(format!(
                "{label}: xs datasets {xs_mts:?} != mt_list {mt_list:?}"
            )));
        }
        let mut reactions = Vec::with_capacity(mt_list.len());
        let mut mt_name = String::with_capacity(12);
        for &mt in &mt_list {
            if mt <= 0 {
                return Err(bundle_err(format!("{label}: non-positive MT {mt}")));
            }
            let mt_u32 = u32::try_from(mt)
                .map_err(|e| bundle_err(format!("{label}: bad MT {mt}: {e}")))?;
            mt_name.clear();
            let _ = write!(mt_name, "{mt}");
            let ds = xs_group
                .dataset(&mt_name)
                .map_err(|e| bundle_err(format!("{label}/xs/{mt}: {e}")))?;
            let values: Vec<f64> = Self::read_1d_vec(&ds, &format!("{label}/xs/{mt}"))?;
            reactions.push(ReactionChannel {
                mt: mt_u32,
                values,
                secondary: None,
            });
        }
        let first_len = reactions.first().map_or(0, |r| r.values.len());
        let active_grid = match local_grid {
            Some(lg) if first_len == lg.len() => lg,
            _ if first_len == union_grid.len() => union_grid,
            Some(lg) => lg,
            None => union_grid,
        };
        let probability_tables = Self::read_urr_tables(group, label, active_grid)?;
        TemperatureTable::new(kelvin, active_grid.to_vec(), reactions, probability_tables)
    }
}

impl BundleReader for Hdf5BundleReader {
    fn open(&self, path: &Path) -> Result<Bundle, McDataError> {
        let expected = self.resolve_expected_digest(path)?;
        // The provenance seal covers the complete file bytes; stream in
        // 64 KiB chunks so multi-GB bundles never buffer the entire file.
        Self::verify_file_streaming(path, &expected)?;

        let file = hdf5_metno::File::open(path)
            .map_err(|e| bundle_err(format!("hdf5 open {}: {e}", path.display())))?;
        let schema_dataset = file
            .dataset("meta/schema_version")
            .map_err(|e| bundle_err(format!("meta/schema_version: {e}")))?;
        let schema = Self::read_schema_version(&schema_dataset)?;
        if schema != SCHEMA_VERSION {
            return Err(bundle_err(format!(
                "schema drift: {schema} != {SCHEMA_VERSION}"
            )));
        }
        let grid_dataset = file
            .dataset("meta/union_energy_grid_ev")
            .map_err(|e| bundle_err(format!("meta/union_energy_grid_ev: {e}")))?;
        let grid: Vec<f64> = Self::read_1d_vec(&grid_dataset, "union grid")?;

        let nuclides_group = file
            .group("nuclides")
            .map_err(|e| bundle_err(format!("nuclides group: {e}")))?;
        let nuclide_names = nuclides_group
            .member_names()
            .map_err(|e| bundle_err(format!("nuclides members: {e}")))?;
        let mut nuclides = Vec::with_capacity(nuclide_names.len());
        for name in nuclide_names {
            let group = nuclides_group
                .group(&name)
                .map_err(|e| bundle_err(format!("nuclide {name}: {e}")))?;
            nuclides.push(Self::read_nuclide(&group, &name, &grid)?);
        }
        if nuclides.is_empty() {
            return Err(bundle_err("bundle has no nuclides".into()));
        }
        let thermal_scattering = if let Ok(ts_root) = file.group("thermal_scattering") {
            let mut names = ts_root
                .member_names()
                .map_err(|e| bundle_err(format!("thermal_scattering members: {e}")))?;
            names.sort();
            let mut out = Vec::with_capacity(names.len());
            for name in names {
                let g = ts_root
                    .group(&name)
                    .map_err(|e| bundle_err(format!("thermal_scattering/{name}: {e}")))?;
                out.push(Self::read_thermal_scattering(&g, &name)?);
            }
            out
        } else {
            Vec::new()
        };
        Ok(Bundle {
            schema,
            digest: expected,
            nuclides,
            thermal_scattering,
        })
    }

    fn verify(&self, payload: &[u8], expected: &Digest) -> Result<(), McDataError> {
        let actual = Sha256::digest(payload);
        if actual.as_slice() != expected.bytes.as_slice() {
            return Err(bundle_err("sha256 provenance mismatch".into()));
        }
        Ok(())
    }

    fn parse_digest(&self, text: &str) -> Result<Digest, McDataError> {
        let trimmed = text.trim();
        if trimmed.len() != 64 {
            return Err(bundle_err(format!(
                "digest has {} hex digits, expected 64",
                trimmed.len()
            )));
        }
        let mut bytes = [0_u8; 32];
        for (slot, chunk) in bytes.iter_mut().zip(trimmed.as_bytes().chunks(2)) {
            let pair = std::str::from_utf8(chunk)
                .map_err(|e| bundle_err(format!("digest not ascii: {e}")))?;
            *slot = u8::from_str_radix(pair, 16)
                .map_err(|e| bundle_err(format!("digest digit pair {pair}: {e}")))?;
        }
        Ok(Digest { bytes })
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    const FIXTURE: &str =
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ce/bundle.h5");

    static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> Result<Self, McDataError> {
            let id = NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "atome-mc-bundle-{}-{}-{id}",
                std::process::id(),
                label
            ));
            std::fs::create_dir_all(&path).map_err(|e| io_err("mkdir temp", &e))?;
            Ok(Self { path })
        }

        fn path(&self) -> &Path {
            &self.path
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn fixture_path() -> PathBuf {
        PathBuf::from(FIXTURE)
    }

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    fn hex_encode(bytes: &[u8]) -> Result<String, McDataError> {
        use std::fmt::Write as _;
        let mut out = String::with_capacity(bytes.len() * 2);
        for byte in bytes {
            write!(out, "{byte:02x}")
                .map_err(|e| bundle_err(format!("hex encode: {e}")))?;
        }
        Ok(out)
    }

    fn sha256_hex_file(path: &Path) -> Result<String, McDataError> {
        let payload = std::fs::read(path).map_err(|e| io_err("read for sha256", &e))?;
        hex_encode(Sha256::digest(&payload).as_slice())
    }

    fn write_sidecar(bundle_path: &Path) -> Result<String, McDataError> {
        let hex = sha256_hex_file(bundle_path)?;
        std::fs::write(bundle_path.with_extension("sha256"), &hex)
            .map_err(|e| io_err("write sidecar", &e))?;
        Ok(hex)
    }

    /// Spec for building synthetic HDF5 test bundles.
    struct SynthBundle<'a> {
        schema_str: &'a str,
        schema_storage_len: usize,
        group_name: &'a str,
        zai_value: i32,
        zai_as_1d: bool,
        awr: f64,
        temps: &'a [(&'a str, f64)],
    }

    impl Default for SynthBundle<'static> {
        fn default() -> Self {
            Self {
                schema_str: SCHEMA_VERSION,
                schema_storage_len: SCHEMA_VERSION_STORAGE_BYTES,
                group_name: "92_238_0",
                zai_value: 922_380,
                zai_as_1d: false,
                awr: 237.0,
                temps: &[("T_300", 300.0)],
            }
        }
    }

    fn write_synth_bundle(
        path: &Path,
        spec: &SynthBundle<'_>,
    ) -> Result<(), McDataError> {
        let file = hdf5_metno::File::create(path)
            .map_err(|e| bundle_err(format!("create synth h5: {e}")))?;
        let meta = file
            .create_group("meta")
            .map_err(|e| bundle_err(format!("create meta: {e}")))?;
        match spec.schema_storage_len {
            8 => {
                let s = FixedAscii::<8>::from_ascii(spec.schema_str.as_bytes())
                    .map_err(|e| bundle_err(format!("ascii8: {e}")))?;
                meta.new_dataset_builder()
                    .with_data(&[s])
                    .create("schema_version")
                    .map_err(|e| bundle_err(format!("schema8: {e}")))?;
            }
            9 => {
                let s = FixedAscii::<9>::from_ascii(spec.schema_str.as_bytes())
                    .map_err(|e| bundle_err(format!("ascii9: {e}")))?;
                meta.new_dataset_builder()
                    .with_data(&[s])
                    .create("schema_version")
                    .map_err(|e| bundle_err(format!("schema9: {e}")))?;
            }
            10 => {
                let s = FixedAscii::<10>::from_ascii(spec.schema_str.as_bytes())
                    .map_err(|e| bundle_err(format!("ascii10: {e}")))?;
                meta.new_dataset_builder()
                    .with_data(&[s])
                    .create("schema_version")
                    .map_err(|e| bundle_err(format!("schema10: {e}")))?;
            }
            other => {
                return Err(bundle_err(format!("unsupported test schema len {other}")));
            }
        }
        meta.new_dataset_builder()
            .with_data(&[1.0_f64, 10.0_f64])
            .create("union_energy_grid_ev")
            .map_err(|e| bundle_err(format!("grid: {e}")))?;

        let nucs = file
            .create_group("nuclides")
            .map_err(|e| bundle_err(format!("nuclides: {e}")))?;
        let nuc = nucs
            .create_group(spec.group_name)
            .map_err(|e| bundle_err(format!("nuc group: {e}")))?;
        if spec.zai_as_1d {
            nuc.new_dataset_builder()
                .with_data(&[spec.zai_value])
                .create("zai")
                .map_err(|e| bundle_err(format!("zai 1d: {e}")))?;
        } else {
            nuc.new_dataset::<i32>()
                .create("zai")
                .map_err(|e| bundle_err(format!("zai scalar create: {e}")))?
                .write_scalar(&spec.zai_value)
                .map_err(|e| bundle_err(format!("zai scalar write: {e}")))?;
        }
        nuc.new_dataset_builder()
            .with_data(&[spec.awr])
            .create("awr")
            .map_err(|e| bundle_err(format!("awr: {e}")))?;

        for (t_name, kelvin) in spec.temps {
            let tg = nuc
                .create_group(t_name)
                .map_err(|e| bundle_err(format!("temp group: {e}")))?;
            tg.new_dataset_builder()
                .with_data(&[*kelvin])
                .create("temp_k")
                .map_err(|e| bundle_err(format!("temp_k: {e}")))?;
            tg.new_dataset_builder()
                .with_data(&[1_i32, 102_i32])
                .create("mt_list")
                .map_err(|e| bundle_err(format!("mt_list: {e}")))?;
            let xs = tg
                .create_group("xs")
                .map_err(|e| bundle_err(format!("xs group: {e}")))?;
            xs.new_dataset_builder()
                .with_data(&[5.0_f64, 4.0_f64])
                .create("1")
                .map_err(|e| bundle_err(format!("xs/1: {e}")))?;
            xs.new_dataset_builder()
                .with_data(&[1.0_f64, 0.5_f64])
                .create("102")
                .map_err(|e| bundle_err(format!("xs/102: {e}")))?;
        }
        Ok(())
    }

    #[test]
    fn open_fixture_happy_path() -> Result<(), McDataError> {
        let reader = Hdf5BundleReader;
        let bundle = reader.open(&fixture_path())?;
        assert_eq!(bundle.schema, SCHEMA_VERSION);
        assert_eq!(bundle.nuclides.len(), 1);
        let nuclide = bundle
            .nuclides
            .first()
            .ok_or_else(|| bundle_err("no nuclide".into()))?;
        assert_eq!(nuclide.name, "U-238");
        assert!(approx(nuclide.awr, 237.0));
        assert_eq!(nuclide.temperatures.len(), 2);
        let first = nuclide
            .temperatures
            .first()
            .ok_or_else(|| bundle_err("no temperature".into()))?;
        assert!(approx(first.kelvin, 300.0));
        assert_eq!(first.grid.len(), 1312);
        let mut mts: Vec<u32> = first.reactions.iter().map(|r| r.mt).collect();
        mts.sort_unstable();
        assert_eq!(mts, vec![1, 2, 18, 102]);
        for channel in &first.reactions {
            assert_eq!(channel.values.len(), first.grid.len());
        }
        Ok(())
    }

    #[test]
    fn verify_accepts_fixture_bytes() -> Result<(), McDataError> {
        let reader = Hdf5BundleReader;
        let payload =
            std::fs::read(fixture_path()).map_err(|e| io_err("fixture read", &e))?;
        let sidecar = std::fs::read_to_string(fixture_path().with_extension("sha256"))
            .map_err(|e| io_err("sidecar read", &e))?;
        let digest = reader.parse_digest(&sidecar)?;
        reader.verify(&payload, &digest)
    }

    #[test]
    fn verify_rejects_tampered_payload() -> Result<(), McDataError> {
        let reader = Hdf5BundleReader;
        let mut payload =
            std::fs::read(fixture_path()).map_err(|e| io_err("fixture read", &e))?;
        let sidecar = std::fs::read_to_string(fixture_path().with_extension("sha256"))
            .map_err(|e| io_err("sidecar read", &e))?;
        let digest = reader.parse_digest(&sidecar)?;
        if let Some(byte) = payload.first_mut() {
            *byte ^= 0xFF;
        }
        assert!(reader.verify(&payload, &digest).is_err());
        Ok(())
    }

    #[test]
    fn parse_digest_cases() -> Result<(), McDataError> {
        let reader = Hdf5BundleReader;
        let good = "121f6ef458513dade8010acc9b1a822080f39755d6ef75d939277c67bd241e81";
        let digest = reader.parse_digest(good)?;
        assert_eq!(digest.bytes.first(), Some(&0x12));
        assert_eq!(digest.bytes.last(), Some(&0x81));
        assert!(reader.parse_digest(&format!("  {good}\n")).is_ok());
        let short = good.get(..63).ok_or_else(|| bundle_err("prefix".into()))?;
        assert!(reader.parse_digest(short).is_err());
        assert!(reader.parse_digest(&format!("{good}00")).is_err());
        let bad_prefix = good.get(..63).ok_or_else(|| bundle_err("prefix".into()))?;
        assert!(reader.parse_digest(&format!("{bad_prefix}z")).is_err());
        Ok(())
    }

    #[test]
    fn open_missing_sidecar_and_manifest_fails() -> Result<(), McDataError> {
        let reader = Hdf5BundleReader;
        let dir = TempDir::new("noprovenance")?;
        let copy = dir.path().join("bundle.h5");
        std::fs::copy(fixture_path(), &copy).map_err(|e| io_err("copy fixture", &e))?;
        assert!(reader.open(&copy).is_err());
        Ok(())
    }

    #[test]
    fn open_via_sibling_manifest_bundle_sha256_and_sha256() -> Result<(), McDataError> {
        let reader = Hdf5BundleReader;
        let sidecar_hex =
            std::fs::read_to_string(fixture_path().with_extension("sha256"))
                .map_err(|e| io_err("sidecar read", &e))?;
        let hex = sidecar_hex.trim();

        // 1. Real atome-ndgen build-ce manifest layout ("bundle_sha256").
        let dir1 = TempDir::new("manifest-ndgen")?;
        let h5_1 = dir1.path().join("bundle.h5");
        std::fs::copy(fixture_path(), &h5_1).map_err(|e| io_err("copy", &e))?;
        let ndgen_manifest = format!(
            "{{\n  \"schema_version\": \"{SCHEMA_VERSION}\",\n  \
             \"library_id\": \"endfb-viii.0\",\n  \
             \"compiler_version\": \"atome-ndgen 0.1.0\",\n  \
             \"sha256_provenance\": \"{}\",\n  \
             \"bundle_sha256\": \"{hex}\",\n  \
             \"temperature_grid_k\": [300.0, 900.0],\n  \
             \"nuclide_zais\": [922380],\n  \
             \"union_energy_count\": 1312\n}}\n",
            "0".repeat(64)
        );
        std::fs::write(dir1.path().join("manifest.json"), ndgen_manifest)
            .map_err(|e| io_err("write manifest", &e))?;
        let bundle = reader.open(&h5_1)?;
        assert_eq!(bundle.nuclides.len(), 1);

        // 2. Simplified manifest using the "sha256" field.
        let dir2 = TempDir::new("manifest-sha256")?;
        let h5_2 = dir2.path().join("bundle.h5");
        std::fs::copy(fixture_path(), &h5_2).map_err(|e| io_err("copy", &e))?;
        std::fs::write(
            dir2.path().join("manifest.json"),
            format!("{{\"sha256\": \"{hex}\"}}"),
        )
        .map_err(|e| io_err("write manifest", &e))?;
        let bundle2 = reader.open(&h5_2)?;
        assert_eq!(bundle2.digest, bundle.digest);

        // 3. Sidecar takes precedence when both exist; malformed sidecar fails
        //    closed without falling back to a valid manifest.json.
        std::fs::write(h5_2.with_extension("sha256"), "not-a-digest")
            .map_err(|e| io_err("write bad sidecar", &e))?;
        assert!(reader.open(&h5_2).is_err());
        Ok(())
    }

    #[test]
    fn manifest_json_rejects_malformed_or_ambiguous_inputs() {
        let reader = Hdf5BundleReader;
        let hex = "121f6ef458513dade8010acc9b1a822080f39755d6ef75d939277c67bd241e81";
        let other = "0000000000000000000000000000000000000000000000000000000000000000";
        let bad_cases = [
            "",
            "[]",
            "{}",
            // Only sha256_provenance (input provenance, not bundle digest).
            &format!("{{\"sha256_provenance\": \"{hex}\"}}"),
            // Nested object key must not masquerade as top-level digest.
            &format!("{{\"nested\": {{\"sha256\": \"{hex}\"}}}}"),
            // Conflicting bundle_sha256 and sha256 fields.
            &format!("{{\"bundle_sha256\": \"{hex}\", \"sha256\": \"{other}\"}}"),
            // Duplicate top-level key.
            &format!("{{\"sha256\": \"{hex}\", \"sha256\": \"{hex}\"}}"),
            // Schema drift in manifest.json.
            &format!("{{\"schema_version\": \"2.0.0\", \"bundle_sha256\": \"{hex}\"}}"),
            // Non-string digest value.
            "{\"sha256\": 12345}",
            // Trailing garbage.
            &format!("{{\"sha256\": \"{hex}\"}} trailing"),
            // Trailing comma.
            &format!("{{\"sha256\": \"{hex}\",}}"),
        ];
        for (idx, text) in bad_cases.iter().enumerate() {
            assert!(
                reader.parse_manifest_digest(text).is_err(),
                "invalid manifest case {idx} was accepted: {text}"
            );
        }
    }

    #[test]
    fn open_rejects_tampered_bundle_streaming() -> Result<(), McDataError> {
        let reader = Hdf5BundleReader;
        let fixture_bytes =
            std::fs::read(fixture_path()).map_err(|e| io_err("read fixture", &e))?;
        assert!(
            fixture_bytes.len() > STREAM_BUF_BYTES,
            "fixture must exceed STREAM_BUF_BYTES ({STREAM_BUF_BYTES}) for multi-chunk"
        );
        let sidecar = std::fs::read_to_string(fixture_path().with_extension("sha256"))
            .map_err(|e| io_err("read sidecar", &e))?;
        let good_hex = sidecar.trim();

        // 1. Valid, intact HDF5 bundle (> 64 KiB) paired with a wrong (flipped-bit)
        //    sidecar digest: bypassing `verify_file_streaming` would open the
        //    bundle cleanly, so this must fail with a SHA-256 mismatch error.
        let dir_bad_digest = TempDir::new("bad-digest-stream")?;
        let valid_copy = dir_bad_digest.path().join("bundle.h5");
        std::fs::write(&valid_copy, &fixture_bytes)
            .map_err(|e| io_err("write valid copy", &e))?;
        let mut flipped = good_hex.as_bytes().to_vec();
        let Some(first) = flipped.first_mut() else {
            return Err(bundle_err("empty fixture sidecar".into()));
        };
        *first = if *first == b'0' { b'1' } else { b'0' };
        std::fs::write(valid_copy.with_extension("sha256"), &flipped)
            .map_err(|e| io_err("write flipped sidecar", &e))?;
        let Err(err) = reader.open(&valid_copy) else {
            return Err(bundle_err(
                "valid bundle with wrong sidecar digest was accepted".into(),
            ));
        };
        assert!(
            err.to_string().contains("sha256 provenance mismatch"),
            "unexpected error for wrong sidecar digest: {err}"
        );

        // 2. Tampered byte in the second 64 KiB chunk paired with the original
        //    sidecar: streaming verification must hash past chunk 1 and reject
        //    with a SHA-256 mismatch before HDF5 opens the file.
        let dir_tampered = TempDir::new("tampered-stream")?;
        let tampered_copy = dir_tampered.path().join("bundle.h5");
        let mut tampered_bytes = fixture_bytes;
        let Some(byte) = tampered_bytes.get_mut(STREAM_BUF_BYTES + 128) else {
            return Err(bundle_err("fixture shorter than expected".into()));
        };
        *byte ^= 0xFF;
        std::fs::write(&tampered_copy, &tampered_bytes)
            .map_err(|e| io_err("write tampered", &e))?;
        std::fs::write(tampered_copy.with_extension("sha256"), good_hex)
            .map_err(|e| io_err("write sidecar", &e))?;
        let Err(err) = reader.open(&tampered_copy) else {
            return Err(bundle_err("tampered bundle payload was accepted".into()));
        };
        assert!(
            err.to_string().contains("sha256 provenance mismatch"),
            "unexpected error for tampered second chunk: {err}"
        );
        Ok(())
    }

    #[test]
    fn open_non_hdf5_payload_fails_closed() -> Result<(), McDataError> {
        let reader = Hdf5BundleReader;
        let dir = TempDir::new("garbage")?;
        let copy = dir.path().join("bundle.h5");
        std::fs::write(&copy, b"this is not an hdf5 file")
            .map_err(|e| io_err("write garbage", &e))?;
        // Sidecar matches the garbage payload, so the digest check passes
        // and the failure must come from the HDF5 layer itself.
        let _ = write_sidecar(&copy)?;
        assert!(reader.open(&copy).is_err());
        Ok(())
    }

    #[test]
    fn rejects_invalid_awr() -> Result<(), McDataError> {
        let reader = Hdf5BundleReader;
        for (idx, bad_awr) in [0.0, -1.0, f64::NAN, f64::INFINITY].iter().enumerate() {
            let dir = TempDir::new(&format!("bad-awr-{idx}"))?;
            let path = dir.path().join("bundle.h5");
            let spec = SynthBundle {
                awr: *bad_awr,
                ..SynthBundle::default()
            };
            write_synth_bundle(&path, &spec)?;
            let _ = write_sidecar(&path)?;
            assert!(
                reader.open(&path).is_err(),
                "invalid awr {bad_awr} was accepted"
            );
        }
        Ok(())
    }

    #[test]
    fn sorts_temperatures_ascending_and_rejects_duplicates() -> Result<(), McDataError> {
        let reader = Hdf5BundleReader;
        // HDF5 member_names() is lexicographic: T_1000 comes before T_300!
        let dir = TempDir::new("sort-temps")?;
        let path = dir.path().join("bundle.h5");
        let spec = SynthBundle {
            temps: &[("T_1000", 1000.0), ("T_300", 300.0), ("T_600", 600.0)],
            ..SynthBundle::default()
        };
        write_synth_bundle(&path, &spec)?;
        let _ = write_sidecar(&path)?;
        let bundle = reader.open(&path)?;
        let temps: Vec<f64> = bundle.nuclides[0]
            .temperatures
            .iter()
            .map(|t| t.kelvin)
            .collect();
        assert_eq!(temps, vec![300.0, 600.0, 1000.0]);

        // Duplicate Kelvin across distinct T_* group names must fail closed.
        let dir_dup = TempDir::new("dup-temps")?;
        let path_dup = dir_dup.path().join("bundle.h5");
        let spec_dup = SynthBundle {
            temps: &[("T_300", 300.0), ("T_300_dup", 300.0)],
            ..SynthBundle::default()
        };
        write_synth_bundle(&path_dup, &spec_dup)?;
        let _ = write_sidecar(&path_dup)?;
        assert!(reader.open(&path_dup).is_err());
        Ok(())
    }

    #[test]
    fn cross_checks_zai_dataset_against_group_label() -> Result<(), McDataError> {
        let reader = Hdf5BundleReader;
        // 1-element 1-D ZAI dataset with matching value succeeds (including isomer).
        let dir_ok = TempDir::new("zai-1d-ok")?;
        let path_ok = dir_ok.path().join("bundle.h5");
        let spec_ok = SynthBundle {
            group_name: "95_242_1",
            zai_value: 952_421,
            zai_as_1d: true,
            ..SynthBundle::default()
        };
        write_synth_bundle(&path_ok, &spec_ok)?;
        let _ = write_sidecar(&path_ok)?;
        let bundle = reader.open(&path_ok)?;
        assert_eq!(bundle.nuclides[0].name, "Am-242m1");

        // Mismatched ZAI dataset (U-235 value under 92_238_0 group) fails closed.
        let dir_bad = TempDir::new("zai-mismatch")?;
        let path_bad = dir_bad.path().join("bundle.h5");
        let spec_bad = SynthBundle {
            group_name: "92_238_0",
            zai_value: 922_350,
            ..SynthBundle::default()
        };
        write_synth_bundle(&path_bad, &spec_bad)?;
        let _ = write_sidecar(&path_bad)?;
        assert!(reader.open(&path_bad).is_err());
        Ok(())
    }

    #[test]
    fn read_schema_version_enforces_encoding_size_and_value() -> Result<(), McDataError> {
        let reader = Hdf5BundleReader;
        // 8-byte FixedAscii (missing NUL byte) fails encoding-size guard.
        let dir8 = TempDir::new("schema-len-8")?;
        let path8 = dir8.path().join("bundle.h5");
        write_synth_bundle(
            &path8,
            &SynthBundle {
                schema_str: SCHEMA_VERSION,
                schema_storage_len: 8,
                ..SynthBundle::default()
            },
        )?;
        let _ = write_sidecar(&path8)?;
        assert!(reader.open(&path8).is_err());

        // 10-byte FixedAscii (oversized) fails encoding-size guard.
        let dir10 = TempDir::new("schema-len-10")?;
        let path10 = dir10.path().join("bundle.h5");
        write_synth_bundle(
            &path10,
            &SynthBundle {
                schema_str: SCHEMA_VERSION,
                schema_storage_len: 10,
                ..SynthBundle::default()
            },
        )?;
        let _ = write_sidecar(&path10)?;
        assert!(reader.open(&path10).is_err());

        // Right encoding size (9 bytes) but drifted schema string fails closed.
        let dir_drift = TempDir::new("schema-drift")?;
        let path_drift = dir_drift.path().join("bundle.h5");
        write_synth_bundle(
            &path_drift,
            &SynthBundle {
                schema_str: "3.0.1-ce",
                schema_storage_len: 9,
                ..SynthBundle::default()
            },
        )?;
        let _ = write_sidecar(&path_drift)?;
        assert!(reader.open(&path_drift).is_err());
        Ok(())
    }

    #[test]
    fn loads_thermal_scattering_and_preserves_detailed_balance() -> Result<(), McDataError>
    {
        let dir = TempDir::new("tsl-roundtrip")?;
        let path = dir.path().join("bundle.h5");
        write_synth_bundle(&path, &SynthBundle::default())?;
        {
            let file = hdf5_metno::File::open_rw(&path)
                .map_err(|e| bundle_err(format!("open_rw synth h5: {e}")))?;
            let ts_root = file
                .create_group("thermal_scattering")
                .map_err(|e| bundle_err(format!("create ts root: {e}")))?;
            let h2o = ts_root
                .create_group("H_in_H2O")
                .map_err(|e| bundle_err(format!("create H_in_H2O: {e}")))?;
            h2o.new_dataset::<i32>()
                .create("bound_zai")
                .map_err(|e| bundle_err(format!("bound_zai create: {e}")))?
                .write_scalar(&10_010_i32)
                .map_err(|e| bundle_err(format!("bound_zai write: {e}")))?;
            h2o.new_dataset::<f64>()
                .create("e_max_ev")
                .map_err(|e| bundle_err(format!("e_max_ev create: {e}")))?
                .write_scalar(&4.0_f64)
                .map_err(|e| bundle_err(format!("e_max_ev write: {e}")))?;
            h2o.new_dataset_builder()
                .with_data(&[293.6_f64, 600.0_f64])
                .create("temperatures_k")
                .map_err(|e| bundle_err(format!("temperatures_k: {e}")))?;
            h2o.new_dataset_builder()
                .with_data(&[0.5_f64, 1.5_f64])
                .create("alpha_grid")
                .map_err(|e| bundle_err(format!("alpha_grid: {e}")))?;
            h2o.new_dataset_builder()
                .with_data(&[0.0_f64, 1.0_f64])
                .create("beta_grid")
                .map_err(|e| bundle_err(format!("beta_grid: {e}")))?;
            h2o.new_dataset_builder()
                .with_data(&[
                    0.2_f64, 0.4_f64, 0.6_f64, 0.8_f64, 0.3_f64, 0.5_f64, 0.7_f64,
                    0.9_f64,
                ])
                .create("s_alpha_beta")
                .map_err(|e| bundle_err(format!("s_alpha_beta: {e}")))?;
        }
        let _ = write_sidecar(&path)?;
        let bundle = Hdf5BundleReader.open(&path)?;
        assert_eq!(bundle.thermal_scattering.len(), 1);
        let ts = &bundle.thermal_scattering[0];
        assert_eq!(ts.bound, "H_in_H2O");
        assert_eq!(ts.nuclide, "H-1");
        let s_pos = ts.eval_s_alpha_beta(293.6, 1.0, 1.0);
        let s_neg = ts.eval_s_alpha_beta(293.6, 1.0, -1.0);
        let ratio = s_neg / s_pos;
        assert!((ratio - (-1.0_f64).exp()).abs() < 1e-12);
        Ok(())
    }

    #[test]
    fn loads_schema3_nubar_q_fission_urr_and_mf_flags() -> Result<(), McDataError> {
        let dir = TempDir::new("ce-extended-roundtrip")?;
        let path = dir.path().join("bundle.h5");
        write_synth_bundle(&path, &SynthBundle::default())?;
        {
            let file = hdf5_metno::File::open_rw(&path)
                .map_err(|e| bundle_err(format!("open_rw: {e}")))?;
            let nuc = file
                .group("nuclides/92_238_0")
                .map_err(|e| bundle_err(format!("nuc group: {e}")))?;
            nuc.new_dataset::<f64>()
                .create("q_fission_ev")
                .map_err(|e| bundle_err(format!("q_fission create: {e}")))?
                .write_scalar(&1.8e8_f64)
                .map_err(|e| bundle_err(format!("q_fission write: {e}")))?;
            let nb = nuc
                .create_group("nubar")
                .map_err(|e| bundle_err(format!("nubar group: {e}")))?;
            let tot = nb
                .create_group("total")
                .map_err(|e| bundle_err(format!("nubar/total: {e}")))?;
            tot.new_dataset_builder()
                .with_data(&[1.0_f64, 650.0, 650.0, 1000.0])
                .create("x")
                .map_err(|e| bundle_err(format!("nubar x: {e}")))?;
            tot.new_dataset_builder()
                .with_data(&[2.4_f64, 2.88, 2.86, 3.8])
                .create("y")
                .map_err(|e| bundle_err(format!("nubar y: {e}")))?;
            let _ = nuc
                .create_group("mf4")
                .map_err(|e| bundle_err(format!("mf4: {e}")))?;
            let _ = nuc
                .create_group("mf5")
                .map_err(|e| bundle_err(format!("mf5: {e}")))?;
            let tg = nuc
                .group("T_300")
                .map_err(|e| bundle_err(format!("T_300: {e}")))?;
            let urr = tg
                .create_group("urr")
                .map_err(|e| bundle_err(format!("urr: {e}")))?;
            urr.new_dataset::<i32>()
                .create("n_bins")
                .map_err(|e| bundle_err(format!("n_bins: {e}")))?
                .write_scalar(&2_i32)
                .map_err(|e| bundle_err(format!("n_bins write: {e}")))?;
            urr.new_dataset_builder()
                .with_data(&[1.0_f64, 5.0_f64, 10.0_f64])
                .create("e_grid_ev")
                .map_err(|e| bundle_err(format!("e_grid_ev: {e}")))?;
            urr.new_dataset_builder()
                .with_data(&[0.4_f64, 1.0, 0.5, 1.0, 0.6, 1.0])
                .create("prob")
                .map_err(|e| bundle_err(format!("prob: {e}")))?;
            urr.new_dataset_builder()
                .with_data(&[2.0_f64, 8.0, 3.0, 7.0, 4.0, 6.0])
                .create("tot")
                .map_err(|e| bundle_err(format!("tot: {e}")))?;
        }
        let _ = write_sidecar(&path)?;
        let bundle = Hdf5BundleReader.open(&path)?;
        let nuc = &bundle.nuclides[0];
        assert!(nuc.has_mf4 && nuc.has_mf5 && !nuc.has_mf6);
        assert_eq!(nuc.q_fission_ev, Some(1.8e8));
        assert!(approx(nuc.eval_nubar(650.0).unwrap_or(0.0), 2.88));
        assert!(nuc.eval_nubar(825.0).is_some_and(|v| v > 2.86 && v < 3.8));
        assert_eq!(nuc.temperatures[0].probability_tables.len(), 2);
        Ok(())
    }

    fn add_test_nuclide(
        nucs: &hdf5_metno::Group,
        group_name: &str,
        zai: i32,
        awr: f64,
        local_grid: Option<&[f64]>,
        xs_vals: (&[f64], &[f64], &[f64]),
        with_urr: bool,
    ) -> Result<(), McDataError> {
        let nuc = nucs
            .create_group(group_name)
            .map_err(|e| bundle_err(format!("{group_name}: {e}")))?;
        nuc.new_dataset::<i32>()
            .create("zai")
            .map_err(|e| bundle_err(format!("{group_name} zai: {e}")))?
            .write_scalar(&zai)
            .map_err(|e| bundle_err(format!("{group_name} zai w: {e}")))?;
        nuc.new_dataset_builder()
            .with_data(&[awr])
            .create("awr")
            .map_err(|e| bundle_err(format!("{group_name} awr: {e}")))?;
        if let Some(lg) = local_grid {
            nuc.new_dataset_builder()
                .with_data(lg)
                .create("energy_grid_ev")
                .map_err(|e| bundle_err(format!("{group_name} local grid: {e}")))?;
        }
        let tg = nuc
            .create_group("T_300")
            .map_err(|e| bundle_err(format!("{group_name} T_300: {e}")))?;
        tg.new_dataset_builder()
            .with_data(&[300.0_f64])
            .create("temp_k")
            .map_err(|e| bundle_err(format!("{group_name} temp_k: {e}")))?;
        tg.new_dataset_builder()
            .with_data(&[1_i32, 2_i32, 102_i32])
            .create("mt_list")
            .map_err(|e| bundle_err(format!("{group_name} mt_list: {e}")))?;
        let xs = tg
            .create_group("xs")
            .map_err(|e| bundle_err(format!("{group_name} xs: {e}")))?;
        for (mt, vals) in [("1", xs_vals.0), ("2", xs_vals.1), ("102", xs_vals.2)] {
            xs.new_dataset_builder()
                .with_data(vals)
                .create(mt)
                .map_err(|e| bundle_err(format!("{group_name} xs/{mt}: {e}")))?;
        }
        if with_urr {
            let urr = tg
                .create_group("urr")
                .map_err(|e| bundle_err(format!("{group_name} urr: {e}")))?;
            urr.new_dataset::<i32>()
                .create("n_bins")
                .map_err(|e| bundle_err(format!("urr n_bins: {e}")))?
                .write_scalar(&2_i32)
                .map_err(|e| bundle_err(format!("urr n_bins w: {e}")))?;
            urr.new_dataset_builder()
                .with_data(&[2.0_f64, 5.0, 10.0])
                .create("e_grid_ev")
                .map_err(|e| bundle_err(format!("urr e_grid_ev: {e}")))?;
            urr.new_dataset_builder()
                .with_data(&[0.5_f64, 1.0, 0.5, 1.0, 0.5, 1.0])
                .create("prob")
                .map_err(|e| bundle_err(format!("urr prob: {e}")))?;
            urr.new_dataset_builder()
                .with_data(&[3.0_f64, 7.0, 2.5, 6.5, 2.0, 6.0])
                .create("tot")
                .map_err(|e| bundle_err(format!("urr tot: {e}")))?;
        }
        Ok(())
    }

    #[test]
    fn loads_nuclide_local_energy_grid_distinct_from_union_grid()
    -> Result<(), McDataError> {
        let dir = TempDir::new("local-grid-roundtrip")?;
        let path = dir.path().join("bundle.h5");
        {
            let file = hdf5_metno::File::create(&path)
                .map_err(|e| bundle_err(format!("create local-grid h5: {e}")))?;
            let meta = file
                .create_group("meta")
                .map_err(|e| bundle_err(format!("create meta: {e}")))?;
            let s = FixedAscii::<SCHEMA_VERSION_STORAGE_BYTES>::from_ascii(
                SCHEMA_VERSION.as_bytes(),
            )
            .map_err(|e| bundle_err(format!("schema ascii: {e}")))?;
            meta.new_dataset_builder()
                .with_data(&[s])
                .create("schema_version")
                .map_err(|e| bundle_err(format!("schema_version: {e}")))?;
            meta.new_dataset_builder()
                .with_data(&[1.0_f64, 2.0, 5.0, 10.0, 20.0])
                .create("union_energy_grid_ev")
                .map_err(|e| bundle_err(format!("union grid: {e}")))?;
            let nucs = file
                .create_group("nuclides")
                .map_err(|e| bundle_err(format!("nuclides: {e}")))?;
            add_test_nuclide(
                &nucs,
                "92_238_0",
                922_380,
                237.0,
                Some(&[2.0_f64, 5.0, 10.0]),
                (&[6.0, 5.0, 4.0], &[5.0, 4.0, 3.5], &[1.0, 1.0, 0.5]),
                true,
            )?;
            add_test_nuclide(
                &nucs,
                "11_23_0",
                110_230,
                22.792,
                None,
                (
                    &[3.0, 3.0, 2.8, 2.5, 2.2],
                    &[2.9, 2.9, 2.7, 2.4, 2.1],
                    &[0.1, 0.1, 0.1, 0.1, 0.1],
                ),
                false,
            )?;
        }
        let _ = write_sidecar(&path)?;
        let bundle = Hdf5BundleReader.open(&path)?;
        assert_eq!(bundle.nuclides.len(), 2);
        let u238 = bundle
            .nuclides
            .iter()
            .find(|n| n.name == "U-238")
            .ok_or_else(|| bundle_err("missing U-238".into()))?;
        let na23 = bundle
            .nuclides
            .iter()
            .find(|n| n.name == "Na-23")
            .ok_or_else(|| bundle_err("missing Na-23".into()))?;
        assert_eq!(u238.temperatures[0].grid, vec![2.0, 5.0, 10.0]);
        assert_eq!(u238.temperatures[0].probability_tables.len(), 2);
        assert_eq!(na23.temperatures[0].grid, vec![1.0, 2.0, 5.0, 10.0, 20.0]);
        let merged = crate::data::xs::union_grid(&[
            u238.temperatures[0].clone(),
            na23.temperatures[0].clone(),
        ])?;
        assert_eq!(merged, vec![1.0, 2.0, 5.0, 10.0, 20.0]);
        Ok(())
    }

    #[test]
    fn loads_urr_pdf_band_probabilities_as_cdf() -> Result<(), McDataError> {
        // 20 alternating 25/512 and 26/512 PDF weights matching atome-ndgen PURR.
        let pdf: [f64; 20] = [
            25.0 / 512.0,
            26.0 / 512.0,
            25.0 / 512.0,
            26.0 / 512.0,
            26.0 / 512.0,
            25.0 / 512.0,
            26.0 / 512.0,
            25.0 / 512.0,
            26.0 / 512.0,
            26.0 / 512.0,
            25.0 / 512.0,
            26.0 / 512.0,
            25.0 / 512.0,
            26.0 / 512.0,
            26.0 / 512.0,
            25.0 / 512.0,
            26.0 / 512.0,
            25.0 / 512.0,
            26.0 / 512.0,
            26.0 / 512.0,
        ];
        let cdf = Hdf5BundleReader::normalize_urr_cdf(&pdf, "test")?;
        assert_eq!(cdf.len(), 20);
        assert!(cdf.windows(2).all(|w| w[0] <= w[1]));
        assert_eq!(cdf.last().copied(), Some(1.0));
        // Unnormalized and negative rows must fail closed.
        assert!(
            Hdf5BundleReader::normalize_urr_cdf(&[0.2, 0.2, 0.2], "bad-sum").is_err()
        );
        assert!(
            Hdf5BundleReader::normalize_urr_cdf(&[-0.1, 0.6, 0.5], "negative").is_err()
        );
        // Existing monotonic CDF stays preserved with final entry clamped to 1.0.
        let existing = Hdf5BundleReader::normalize_urr_cdf(&[0.25, 0.75, 1.0], "cdf")?;
        assert_eq!(existing, vec![0.25, 0.75, 1.0]);
        Ok(())
    }
}
