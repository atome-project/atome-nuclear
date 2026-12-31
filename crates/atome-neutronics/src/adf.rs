// SPDX-License-Identifier: MIT

//! Assembly Discontinuity Factor (`ADF`) tables for Generalized Equivalence Theory (`GET`,
//! Smith 1986) heterogeneous interface flux continuity in `FVM` and `NEM` solvers.
//!
//! Each `(face, group)` slot stores the pair `(f_owner, f_neighbor)` of strictly positive,
//! finite surface discontinuity factors such that `f_owner * phi0_owner^s = f_neighbor *
//! phi0_neighbor^s` across interior assembly interfaces. The default unity table (`1.0, 1.0`)
//! preserves bit-identical continuous-flux behavior.

use crate::NeutronicsError;

// - structures section                                                               - //

/// Per-face, per-group Generalized Equivalence Theory discontinuity factor table storing
/// `[f_owner, f_neighbor]` in face-major order `[face * n_groups + group]`.
///
/// # Examples
///
/// ```
/// use atome_neutronics::FaceAdfTable;
///
/// let adf = FaceAdfTable::uniform_unity(4, 2);
/// assert_eq!(adf.n_faces(), 4);
/// assert_eq!(adf.n_groups(), 2);
/// assert!(adf.is_unity());
/// ```
#[derive(Clone, Debug, PartialEq)]
pub struct FaceAdfTable {
    n_faces: usize,
    n_groups: usize,
    pairs: Vec<[f64; 2]>,
}

// - implementations section                                                          - //

impl FaceAdfTable {
    // constructors
    /// Constructs a uniform-unity (`1.0, 1.0`) discontinuity factor table for `n_faces` and
    /// `n_groups`, preserving exact continuous-flux behavior.
    #[must_use]
    pub fn uniform_unity(n_faces: usize, n_groups: usize) -> Self {
        let len = n_faces.checked_mul(n_groups).unwrap_or(0);
        Self {
            n_faces,
            n_groups,
            pairs: vec![[1.0_f64, 1.0_f64]; len],
        }
    }

    /// Constructs a discontinuity factor table from face-major `[f_owner, f_neighbor]` pairs,
    /// validating length and enforcing `f.is_finite() && f > 0.0` for every entry.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on length mismatch, index overflow, or any
    /// non-finite / non-positive discontinuity factor.
    pub fn from_pairs(
        n_faces: usize,
        n_groups: usize,
        pairs: Vec<[f64; 2]>,
    ) -> Result<Self, NeutronicsError> {
        let expected = n_faces.checked_mul(n_groups).ok_or_else(|| {
            NeutronicsError::InvalidInput(
                "FaceAdfTable n_faces * n_groups overflow".to_string(),
            )
        })?;
        if pairs.len() != expected {
            return Err(NeutronicsError::InvalidInput(format!(
                "FaceAdfTable length {} != n_faces ({n_faces}) * n_groups ({n_groups})",
                pairs.len()
            )));
        }
        for (idx, &[f_own, f_nei]) in pairs.iter().enumerate() {
            validate_adf_factor(f_own, idx, "owner")?;
            validate_adf_factor(f_nei, idx, "neighbor")?;
        }
        Ok(Self {
            n_faces,
            n_groups,
            pairs,
        })
    }

    // functions
    /// Number of mesh faces covered by this table.
    #[must_use]
    pub fn n_faces(&self) -> usize {
        self.n_faces
    }

    /// Number of energy groups covered by this table.
    #[must_use]
    pub fn n_groups(&self) -> usize {
        self.n_groups
    }

    /// Returns `true` when every `(f_owner, f_neighbor)` pair is identically `(1.0, 1.0)`.
    #[inline]
    #[must_use]
    #[expect(
        clippy::float_cmp,
        reason = "exact bit-unity check gates zero-overhead continuous-flux fast path"
    )]
    pub fn is_unity(&self) -> bool {
        self.pairs.iter().all(|&[fo, fn_]| fo == 1.0 && fn_ == 1.0)
    }

    /// Returns `true` when every face in energy `group` has identically `(1.0, 1.0)`.
    #[inline]
    #[must_use]
    #[expect(
        clippy::float_cmp,
        reason = "exact bit-unity check gates zero-overhead continuous-flux fast path"
    )]
    pub fn is_unity_for_group(&self, group: usize) -> bool {
        if group >= self.n_groups {
            return false;
        }
        (0..self.n_faces).all(|f| {
            let [fo, fn_] = self.pairs[f * self.n_groups + group];
            fo == 1.0 && fn_ == 1.0
        })
    }

    /// Validates that this table matches `(n_faces, n_groups)` and contains only strictly
    /// positive, finite discontinuity factors.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] on shape mismatch or invalid factor values.
    pub fn validate_for(
        &self,
        n_faces: usize,
        n_groups: usize,
    ) -> Result<(), NeutronicsError> {
        let expected = n_faces.checked_mul(n_groups).ok_or_else(|| {
            NeutronicsError::InvalidInput(
                "FaceAdfTable n_faces * n_groups overflow".to_string(),
            )
        })?;
        if self.n_faces != n_faces
            || self.n_groups != n_groups
            || self.pairs.len() != expected
        {
            return Err(NeutronicsError::InvalidInput(format!(
                "FaceAdfTable shape ({}, {}, len={}) does not match mesh ({n_faces}, {n_groups})",
                self.n_faces,
                self.n_groups,
                self.pairs.len()
            )));
        }
        for (idx, &[f_own, f_nei]) in self.pairs.iter().enumerate() {
            validate_adf_factor(f_own, idx, "owner")?;
            validate_adf_factor(f_nei, idx, "neighbor")?;
        }
        Ok(())
    }

    /// Updates `(f_owner, f_neighbor)` for `(face, group)` with strict domain validation.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if indices are out of range or either factor
    /// is non-finite or `<= 0.0`.
    pub fn set_face_group(
        &mut self,
        face: usize,
        group: usize,
        f_owner: f64,
        f_neighbor: f64,
    ) -> Result<(), NeutronicsError> {
        let idx = self.flat_index(face, group)?;
        validate_adf_factor(f_owner, idx, "owner")?;
        validate_adf_factor(f_neighbor, idx, "neighbor")?;
        self.pairs[idx] = [f_owner, f_neighbor];
        Ok(())
    }

    /// Returns `(f_owner, f_neighbor)` for `(face, group)` with strict bounds checking.
    ///
    /// # Errors
    /// Returns [`NeutronicsError::InvalidInput`] if `face >= n_faces` or `group >= n_groups`.
    pub fn get(&self, face: usize, group: usize) -> Result<(f64, f64), NeutronicsError> {
        let idx = self.flat_index(face, group)?;
        let [f_own, f_nei] = self.pairs[idx];
        Ok((f_own, f_nei))
    }

    /// Computes flat face-major index `face * n_groups + group` with bounds checking.
    #[inline]
    fn flat_index(&self, face: usize, group: usize) -> Result<usize, NeutronicsError> {
        if face >= self.n_faces || group >= self.n_groups {
            return Err(NeutronicsError::InvalidInput(format!(
                "FaceAdfTable index (face={face}, group={group}) out of bounds ({}, {})",
                self.n_faces, self.n_groups
            )));
        }
        face.checked_mul(self.n_groups)
            .and_then(|base| base.checked_add(group))
            .filter(|&idx| idx < self.pairs.len())
            .ok_or_else(|| {
                NeutronicsError::InvalidInput(format!(
                    "FaceAdfTable flat index overflow for (face={face}, group={group})"
                ))
            })
    }
}

// - functions section                                                                - //

/// Validates that a single discontinuity factor is strictly positive and finite.
#[inline]
fn validate_adf_factor(val: f64, idx: usize, side: &str) -> Result<(), NeutronicsError> {
    if !val.is_finite() || val <= 0.0 {
        return Err(NeutronicsError::InvalidInput(format!(
            "invalid {side} ADF value {val} at flat index {idx} (must be finite and > 0)"
        )));
    }
    Ok(())
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
#[allow(clippy::unwrap_used, reason = "unit test fixtures")]
mod tests {
    use super::FaceAdfTable;

    #[test]
    fn uniform_unity_and_set_get_validate_strictly() {
        let mut tbl = FaceAdfTable::uniform_unity(3, 2);
        assert_eq!(tbl.n_faces(), 3);
        assert_eq!(tbl.n_groups(), 2);
        assert!(tbl.is_unity());
        assert!(tbl.is_unity_for_group(0));
        assert!(tbl.is_unity_for_group(1));
        assert!(tbl.validate_for(3, 2).is_ok());
        assert!(tbl.validate_for(2, 2).is_err());

        tbl.set_face_group(1, 0, 0.92, 1.08).unwrap();
        assert!(!tbl.is_unity());
        assert!(!tbl.is_unity_for_group(0));
        assert!(tbl.is_unity_for_group(1));
        assert_eq!(tbl.get(1, 0).unwrap(), (0.92, 1.08));
        assert_eq!(tbl.get(1, 1).unwrap(), (1.0, 1.0));

        assert!(tbl.set_face_group(1, 0, 0.0, 1.0).is_err());
        assert!(tbl.set_face_group(1, 0, -0.5, 1.0).is_err());
        assert!(tbl.set_face_group(1, 0, f64::NAN, 1.0).is_err());
        assert!(tbl.set_face_group(1, 0, 1.0, f64::INFINITY).is_err());
        assert!(tbl.set_face_group(3, 0, 1.0, 1.0).is_err());
        assert!(tbl.get(0, 2).is_err());
        assert!(FaceAdfTable::from_pairs(2, 2, vec![[1.0, 1.0]; 3]).is_err());
        assert!(FaceAdfTable::from_pairs(1, 1, vec![[-1.0, 1.0]]).is_err());
    }
}
