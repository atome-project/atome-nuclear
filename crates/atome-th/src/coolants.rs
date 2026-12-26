// SPDX-License-Identifier: MIT

//! Multi-coolant equations of state backed by Creusot-verified kernel evaluators
//! in `atome_nuclear_kernel::coolant_eos` (contract `C50`).
//!
//! Provides unified [`CoolantEos`] implementations for:
//! - [`WaterEos`]: light water (`IAPWS-IF97` Region 1 + Region 4 saturation,
//!   `IAPWS-2008` viscosity, `IAPWS-1985` industrial thermal conductivity);
//! - [`HeliumEos`]: real-gas helium (Petersen 1970);
//! - [`SaltEos`]: molten fluoride salts ([`SaltComposition::Flibe`] and
//!   [`SaltComposition::NafZrf4`]);
//! - [`LeadEos`]: liquid lead (OECD/NEA Handbook 2015).
//!
//! All four implementations share `invert_enthalpy_bracketed`, a bracketed
//! Newton–Raphson `T(h, p)` solver using exact analytic `dh/dT = c_p(T, p)` with a
//! guaranteed midpoint-bisection fallback whenever a Newton step leaves the active
//! bracket. [`WaterEos::liquid_temp_bounds`] additionally trims the upper liquid
//! boundary against Region 4 `p_sat(T)` rounding so subcooled evaluations stay
//! strictly inside Region 1.

use std::sync::OnceLock;

use crate::eos::AVOGADRO_MOL_INV;
use crate::{CoolantEos, ThError};
use atome_data::{JPerKg, Kelvin, Pascal};
use atome_nuclear_kernel::coolant_eos::{
    HELIUM_P_MAX_PA, HELIUM_P_MIN_PA, HELIUM_T_MAX_K, HELIUM_T_MIN_K, LEAD_T_MAX_K,
    LEAD_T_MIN_K, SaltKind, WATER_P_CRIT_PA, WATER_P_MAX_PA, WATER_PSAT_MIN_PA,
    WATER_T_MAX_K, WATER_T_MIN_K, flibe_cp_f64, he_cp_f64, helium_cp_f64,
    helium_enthalpy_f64, helium_k_f64, helium_mu_f64, helium_rho_f64, lead_cp_f64,
    lead_enthalpy_f64, lead_k_f64, lead_mu_f64, lead_rho_f64, lead_t_boil_k,
    nafzrf4_cp_f64, salt_cp_f64, salt_enthalpy_f64, salt_k_f64, salt_mu_f64,
    salt_rho_f64, salt_t_boil_k, water_cp_f64, water_enthalpy_f64, water_k_f64,
    water_mu_f64, water_psat_mpa_f64, water_rho_f64, water_tsat_k_f64,
};

// - constants section                                                                - //

/// Standard molar mass of light water `H2O` `[kg/mol]`.
pub const WATER_MOLAR_MASS_KG_MOL: f64 = 18.015_28e-3;
/// Lower temperature validity bound `[K]` for `FLiBe` (`2LiF-BeF2`).
pub const FLIBE_T_MIN_K: f64 = 732.0;
/// Upper temperature validity bound `[K]` for `FLiBe` (`2LiF-BeF2`).
pub const FLIBE_T_MAX_K: f64 = 1400.0;
/// Lower temperature validity bound `[K]` for `NaF-ZrF4` (`50-50 mol%`).
pub const NAFZRF4_T_MIN_K: f64 = 773.0;
/// Upper temperature validity bound `[K]` for `NaF-ZrF4` (`50-50 mol%`).
pub const NAFZRF4_T_MAX_K: f64 = 1300.0;

// - enumerations section                                                             - //

/// Molten fluoride salt composition supported by [`SaltEos`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SaltComposition {
    /// `2LiF-BeF2` (`66.7-33.3 mol%`), valid on `[732.0, 1400.0] K`.
    Flibe,
    /// `NaF-ZrF4` (`50-50 mol%`), valid on `[773.0, 1300.0] K`.
    NafZrf4,
}

impl SaltComposition {
    // functions
    /// Converts to the verified kernel [`SaltKind`] discriminant.
    #[inline]
    #[must_use]
    pub const fn to_kernel_kind(self) -> SaltKind {
        match self {
            Self::Flibe => SaltKind::Flibe,
            Self::NafZrf4 => SaltKind::NafZrf4,
        }
    }

    /// Returns the liquid temperature validity interval `(t_min_k, t_max_k)` `[K]`.
    #[inline]
    #[must_use]
    pub const fn temp_bounds_k(self) -> (f64, f64) {
        match self {
            Self::Flibe => (FLIBE_T_MIN_K, FLIBE_T_MAX_K),
            Self::NafZrf4 => (NAFZRF4_T_MIN_K, NAFZRF4_T_MAX_K),
        }
    }
}

// - structures section                                                               - //

/// Light-water equation of state (`IAPWS-IF97` Region 1 + Region 4 saturation).
///
/// # Examples
///
/// ```
/// use atome_data::{Kelvin, Pascal};
/// use atome_th::{CoolantEos, WaterEos};
///
/// let eos = WaterEos;
/// let t = Kelvin::new(573.15);
/// let p = Pascal::new(15.5e6);
/// let h = eos.enthalpy_from_tp(t, p)?;
/// let t_back = eos.temp_from_hp(h, p)?;
/// assert!((t_back.get() - 573.15).abs() < 1.0e-8);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaterEos;

impl WaterEos {
    // functions
    /// Isobaric specific heat `c_p(T, P)` `[J/(kg*K)]`.
    ///
    /// # Errors
    /// Returns `ThError` if `(t, p)` lies outside `IAPWS-IF97` Region 1.
    pub fn specific_heat(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        Ok(water_cp_f64(t.get(), p.get())?)
    }

    /// Converts liquid water mass density `[kg/m^3]` into molecular number density
    /// `[molecule/(b*cm)]`.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if `rho_kg_m3` is not finite and strictly positive.
    pub fn atom_density_b_cm(rho_kg_m3: f64) -> Result<f64, ThError> {
        if !rho_kg_m3.is_finite() || rho_kg_m3 <= 0.0 {
            return Err(ThError::InvalidInput(format!(
                "water density {rho_kg_m3} kg/m^3 must be finite and > 0"
            )));
        }
        Ok(1.0e-30 * rho_kg_m3 * AVOGADRO_MOL_INV / WATER_MOLAR_MASS_KG_MOL)
    }

    /// Returns the valid Region 1 liquid temperature bracket `(t_lo, t_hi)` `[K]` at pressure `p`.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if `p` is non-finite or outside `[611.213 Pa, 100 MPa]`.
    pub fn liquid_temp_bounds(&self, p: Pascal) -> Result<(f64, f64), ThError> {
        let p_pa = p.get();
        if !p_pa.is_finite() || !(WATER_PSAT_MIN_PA..=WATER_P_MAX_PA).contains(&p_pa) {
            return Err(ThError::InvalidInput(format!(
                "water pressure {p_pa} Pa outside [{WATER_PSAT_MIN_PA}, {WATER_P_MAX_PA}] Pa"
            )));
        }
        let mut t_hi = if p_pa <= WATER_P_CRIT_PA {
            WATER_T_MAX_K.min(water_tsat_k_f64(p_pa)?)
        } else {
            WATER_T_MAX_K
        };
        // Guard against Region 4 inverse rounding error pushing `p_sat(t_hi)` slightly above `p_pa`.
        for _ in 0..8 {
            if t_hi <= WATER_T_MIN_K {
                break;
            }
            if water_psat_mpa_f64(t_hi)? * 1.0e6 <= p_pa {
                break;
            }
            t_hi -= 1.0e-7 * t_hi;
        }
        let t_hi = t_hi.max(WATER_T_MIN_K);
        Ok((WATER_T_MIN_K, t_hi))
    }

    /// Returns valid Region 1 liquid specific enthalpy bounds `(h_min, h_max)` `[J/kg]` at `p`.
    ///
    /// # Errors
    /// Returns `ThError` if `p` is outside the Region 1 pressure domain.
    pub fn enthalpy_bounds(&self, p: Pascal) -> Result<(JPerKg, JPerKg), ThError> {
        let (t_lo, t_hi) = self.liquid_temp_bounds(p)?;
        let h_lo = water_enthalpy_f64(t_lo, p.get())?;
        let h_hi = water_enthalpy_f64(t_hi, p.get())?;
        Ok((JPerKg::new(h_lo), JPerKg::new(h_hi)))
    }

    /// Inverts enthalpy `h` at pressure `p` into liquid temperature `[K]` seeded from `t_guess_k`.
    ///
    /// # Errors
    /// Returns `ThError::InvalidInput` if `p` or `h` lies outside `IAPWS-IF97` Region 1.
    #[inline]
    pub fn temp_from_hp_with_guess(
        &self,
        h: JPerKg,
        p: Pascal,
        t_guess_k: f64,
    ) -> Result<Kelvin, ThError> {
        let p_pa = p.get();
        let (t_lo, t_hi, h_lo, h_hi) = self.cached_bounds(p)?;
        let t_k = invert_enthalpy_bracketed_with_bounds(
            h.get(),
            t_lo,
            t_hi,
            h_lo,
            h_hi,
            Some(t_guess_k),
            "water",
            |t| Ok(water_enthalpy_f64(t, p_pa)?),
            |t| Ok(water_cp_f64(t, p_pa)?),
        )?;
        Ok(Kelvin::new(t_k))
    }

    /// Returns cached `(t_lo, t_hi, h_lo, h_hi)` for pressure `p`, avoiding repeated
    /// `IAPWS-IF97` saturation and endpoint evaluations at constant operating pressure.
    #[inline]
    fn cached_bounds(self, p: Pascal) -> Result<(f64, f64, f64, f64), ThError> {
        use std::cell::Cell;
        thread_local! {
            static LAST: Cell<(u64, f64, f64, f64, f64)> = const {
                Cell::new((u64::MAX, 0.0, 0.0, 0.0, 0.0))
            };
        }
        let p_pa = p.get();
        let p_bits = p_pa.to_bits();
        if let Some(hit) = LAST.with(|c| {
            let (k, t_lo, t_hi, h_lo, h_hi) = c.get();
            (k == p_bits).then_some((t_lo, t_hi, h_lo, h_hi))
        }) {
            return Ok(hit);
        }
        let (t_lo, t_hi) = self.liquid_temp_bounds(p)?;
        let h_lo = water_enthalpy_f64(t_lo, p_pa)?;
        let h_hi = water_enthalpy_f64(t_hi, p_pa)?;
        LAST.with(|c| c.set((p_bits, t_lo, t_hi, h_lo, h_hi)));
        Ok((t_lo, t_hi, h_lo, h_hi))
    }
}

impl CoolantEos for WaterEos {
    // required functions
    #[inline]
    fn temp_from_hp(&self, h: JPerKg, p: Pascal) -> Result<Kelvin, ThError> {
        let p_pa = p.get();
        let (t_lo, t_hi, h_lo, h_hi) = self.cached_bounds(p)?;
        let t_k = invert_enthalpy_bracketed_with_bounds(
            h.get(),
            t_lo,
            t_hi,
            h_lo,
            h_hi,
            None,
            "water",
            |t| Ok(water_enthalpy_f64(t, p_pa)?),
            |t| Ok(water_cp_f64(t, p_pa)?),
        )?;
        Ok(Kelvin::new(t_k))
    }

    #[inline]
    fn enthalpy_from_tp(&self, t: Kelvin, p: Pascal) -> Result<JPerKg, ThError> {
        Ok(JPerKg::new(water_enthalpy_f64(t.get(), p.get())?))
    }

    #[inline]
    fn density(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        Ok(water_rho_f64(t.get(), p.get())?)
    }

    #[inline]
    fn thermal_conductivity(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        Ok(water_k_f64(t.get(), p.get())?)
    }

    #[inline]
    fn viscosity(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        Ok(water_mu_f64(t.get(), p.get())?)
    }

    #[inline]
    fn saturation_temp(&self, p: Pascal) -> Result<Kelvin, ThError> {
        Ok(Kelvin::new(water_tsat_k_f64(p.get())?))
    }
}

/// Real-gas helium equation of state (Petersen 1970, Risoe Report No. 224).
///
/// # Examples
///
/// ```
/// use atome_data::{Kelvin, Pascal};
/// use atome_th::{CoolantEos, HeliumEos};
///
/// let eos = HeliumEos;
/// let h = eos.enthalpy_from_tp(Kelvin::new(1000.0), Pascal::new(7.0e6))?;
/// let t = eos.temp_from_hp(h, Pascal::new(7.0e6))?;
/// assert!((t.get() - 1000.0).abs() < 1.0e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HeliumEos;

impl HeliumEos {
    // functions
    /// Isobaric specific heat `c_p(T, P)` `[J/(kg*K)]`.
    ///
    /// # Errors
    /// Returns `ThError` if `(t, p)` lies outside `[300, 1500] K x [0.1, 15] MPa`.
    pub fn specific_heat(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        Ok(helium_cp_f64(t.get(), p.get())?)
    }

    /// Returns valid helium enthalpy bounds `(h_min, h_max)` `[J/kg]` at pressure `p`.
    ///
    /// # Errors
    /// Returns `ThError` if `p` lies outside `[0.1, 15] MPa`.
    pub fn enthalpy_bounds(&self, p: Pascal) -> Result<(JPerKg, JPerKg), ThError> {
        let p_pa = p.get();
        let h_lo = helium_enthalpy_f64(HELIUM_T_MIN_K, p_pa)?;
        let h_hi = helium_enthalpy_f64(HELIUM_T_MAX_K, p_pa)?;
        Ok((JPerKg::new(h_lo), JPerKg::new(h_hi)))
    }
}

impl CoolantEos for HeliumEos {
    // required functions
    #[inline]
    fn temp_from_hp(&self, h: JPerKg, p: Pascal) -> Result<Kelvin, ThError> {
        let p_pa = p.get();
        if !p_pa.is_finite() || !(HELIUM_P_MIN_PA..=HELIUM_P_MAX_PA).contains(&p_pa) {
            return Err(ThError::InvalidInput(format!(
                "helium pressure {p_pa} Pa outside [{HELIUM_P_MIN_PA}, {HELIUM_P_MAX_PA}] Pa"
            )));
        }
        // `helium_enthalpy_f64(T, P) = he_cp_f64() * (T - WATER_T_MIN_K)` is exact linear in T.
        let cp = he_cp_f64();
        let h_lo = cp * (HELIUM_T_MIN_K - WATER_T_MIN_K);
        let h_hi = cp * (HELIUM_T_MAX_K - WATER_T_MIN_K);
        let t_k = invert_linear_enthalpy(
            h.get(),
            WATER_T_MIN_K,
            cp,
            HELIUM_T_MIN_K,
            HELIUM_T_MAX_K,
            h_lo,
            h_hi,
            "helium",
        )?;
        Ok(Kelvin::new(t_k))
    }

    #[inline]
    fn enthalpy_from_tp(&self, t: Kelvin, p: Pascal) -> Result<JPerKg, ThError> {
        Ok(JPerKg::new(helium_enthalpy_f64(t.get(), p.get())?))
    }

    #[inline]
    fn density(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        Ok(helium_rho_f64(t.get(), p.get())?)
    }

    #[inline]
    fn thermal_conductivity(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        Ok(helium_k_f64(t.get(), p.get())?)
    }

    #[inline]
    fn viscosity(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        Ok(helium_mu_f64(t.get(), p.get())?)
    }

    #[inline]
    fn saturation_temp(&self, _p: Pascal) -> Result<Kelvin, ThError> {
        Err(ThError::InvalidInput(
            "helium is supercritical in [300, 1500] K x [0.1, 15] MPa and has no liquid-vapor saturation curve".to_string(),
        ))
    }
}

/// Molten fluoride salt equation of state (`FLiBe` or `NaF-ZrF4`).
///
/// # Examples
///
/// ```
/// use atome_data::{Kelvin, Pascal};
/// use atome_th::{CoolantEos, SaltEos};
///
/// let eos = SaltEos::flibe();
/// let h = eos.enthalpy_from_tp(Kelvin::new(950.0), Pascal::new(1.0e5))?;
/// let t = eos.temp_from_hp(h, Pascal::new(1.0e5))?;
/// assert!((t.get() - 950.0).abs() < 1.0e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SaltEos {
    /// Selected molten fluoride salt composition.
    pub composition: SaltComposition,
}

impl SaltEos {
    // constructors
    /// Constructs a molten salt EOS for the given `composition`.
    #[must_use]
    pub const fn new(composition: SaltComposition) -> Self {
        Self { composition }
    }

    /// Constructs a `FLiBe` (`2LiF-BeF2`) molten salt EOS.
    #[must_use]
    pub const fn flibe() -> Self {
        Self::new(SaltComposition::Flibe)
    }

    /// Constructs a `NaF-ZrF4` (`50-50 mol%`) molten salt EOS.
    #[must_use]
    pub const fn naf_zrf4() -> Self {
        Self::new(SaltComposition::NafZrf4)
    }

    // functions
    /// Isobaric specific heat `c_p(T, P)` `[J/(kg*K)]`.
    ///
    /// # Errors
    /// Returns `ThError` if `p` is not finite and strictly positive, or `t` is out of range.
    pub fn specific_heat(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        validate_positive_pressure("molten salt", p)?;
        Ok(salt_cp_f64(self.composition.to_kernel_kind(), t.get())?)
    }

    /// Returns valid liquid salt specific enthalpy bounds `(h_min, h_max)` `[J/kg]`.
    ///
    /// # Errors
    /// Returns `ThError` if the kernel enthalpy evaluation fails.
    pub fn enthalpy_bounds(&self) -> Result<(JPerKg, JPerKg), ThError> {
        let kind = self.composition.to_kernel_kind();
        let (t_lo, t_hi) = self.composition.temp_bounds_k();
        let h_lo = salt_enthalpy_f64(kind, t_lo)?;
        let h_hi = salt_enthalpy_f64(kind, t_hi)?;
        Ok((JPerKg::new(h_lo), JPerKg::new(h_hi)))
    }
}

impl CoolantEos for SaltEos {
    // required functions
    #[inline]
    fn temp_from_hp(&self, h: JPerKg, p: Pascal) -> Result<Kelvin, ThError> {
        validate_positive_pressure("molten salt", p)?;
        let (t_lo, t_hi) = self.composition.temp_bounds_k();
        // `salt_enthalpy_f64(kind, T) = cp * (T - t_lo)` is exact linear in T.
        let cp = match self.composition {
            SaltComposition::Flibe => flibe_cp_f64(),
            SaltComposition::NafZrf4 => nafzrf4_cp_f64(),
        };
        let h_hi = cp * (t_hi - t_lo);
        let t_k = invert_linear_enthalpy(
            h.get(),
            t_lo,
            cp,
            t_lo,
            t_hi,
            0.0,
            h_hi,
            "molten salt",
        )?;
        Ok(Kelvin::new(t_k))
    }

    #[inline]
    fn enthalpy_from_tp(&self, t: Kelvin, p: Pascal) -> Result<JPerKg, ThError> {
        validate_positive_pressure("molten salt", p)?;
        Ok(JPerKg::new(salt_enthalpy_f64(
            self.composition.to_kernel_kind(),
            t.get(),
        )?))
    }

    #[inline]
    fn density(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        validate_positive_pressure("molten salt", p)?;
        Ok(salt_rho_f64(self.composition.to_kernel_kind(), t.get())?)
    }

    #[inline]
    fn thermal_conductivity(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        validate_positive_pressure("molten salt", p)?;
        Ok(salt_k_f64(self.composition.to_kernel_kind(), t.get())?)
    }

    #[inline]
    fn viscosity(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        validate_positive_pressure("molten salt", p)?;
        Ok(salt_mu_f64(self.composition.to_kernel_kind(), t.get())?)
    }

    #[inline]
    fn saturation_temp(&self, p: Pascal) -> Result<Kelvin, ThError> {
        validate_positive_pressure("molten salt", p)?;
        Ok(Kelvin::new(salt_t_boil_k(
            self.composition.to_kernel_kind(),
        )))
    }
}

/// Liquid lead equation of state (OECD/NEA Handbook 2015, `[600.6, 1500.0] K`).
///
/// # Examples
///
/// ```
/// use atome_data::{Kelvin, Pascal};
/// use atome_th::{CoolantEos, LeadEos};
///
/// let eos = LeadEos;
/// let h = eos.enthalpy_from_tp(Kelvin::new(720.0), Pascal::new(1.0e5))?;
/// let t = eos.temp_from_hp(h, Pascal::new(1.0e5))?;
/// assert!((t.get() - 720.0).abs() < 1.0e-9);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LeadEos;

impl LeadEos {
    // functions
    /// Isobaric specific heat `c_p(T, P)` `[J/(kg*K)]`.
    ///
    /// # Errors
    /// Returns `ThError` if `p` is not finite and strictly positive, or `t` is out of range.
    pub fn specific_heat(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        validate_positive_pressure("liquid lead", p)?;
        Ok(lead_cp_f64(t.get())?)
    }

    /// Returns valid liquid lead specific enthalpy bounds `(h_min, h_max)` `[J/kg]`.
    ///
    /// # Errors
    /// Returns `ThError` if the kernel enthalpy evaluation fails.
    pub fn enthalpy_bounds(&self) -> Result<(JPerKg, JPerKg), ThError> {
        let h_lo = lead_enthalpy_f64(LEAD_T_MIN_K)?;
        let h_hi = lead_enthalpy_f64(LEAD_T_MAX_K)?;
        Ok((JPerKg::new(h_lo), JPerKg::new(h_hi)))
    }
}

impl CoolantEos for LeadEos {
    // required functions
    #[inline]
    fn temp_from_hp(&self, h: JPerKg, p: Pascal) -> Result<Kelvin, ThError> {
        validate_positive_pressure("liquid lead", p)?;
        let (h_lo, h_hi) = lead_enthalpy_bounds_cached()?;
        let t_k = invert_enthalpy_bracketed_with_bounds(
            h.get(),
            LEAD_T_MIN_K,
            LEAD_T_MAX_K,
            h_lo,
            h_hi,
            None,
            "liquid lead",
            lead_enthalpy_opt,
            lead_cp_opt,
        )?;
        Ok(Kelvin::new(t_k))
    }

    #[inline]
    fn enthalpy_from_tp(&self, t: Kelvin, p: Pascal) -> Result<JPerKg, ThError> {
        validate_positive_pressure("liquid lead", p)?;
        Ok(JPerKg::new(lead_enthalpy_f64(t.get())?))
    }

    #[inline]
    fn density(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        validate_positive_pressure("liquid lead", p)?;
        Ok(lead_rho_f64(t.get())?)
    }

    #[inline]
    fn thermal_conductivity(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        validate_positive_pressure("liquid lead", p)?;
        Ok(lead_k_f64(t.get())?)
    }

    #[inline]
    fn viscosity(&self, t: Kelvin, p: Pascal) -> Result<f64, ThError> {
        validate_positive_pressure("liquid lead", p)?;
        Ok(lead_mu_f64(t.get())?)
    }

    #[inline]
    fn saturation_temp(&self, p: Pascal) -> Result<Kelvin, ThError> {
        validate_positive_pressure("liquid lead", p)?;
        Ok(Kelvin::new(lead_t_boil_k()))
    }
}

// - functions section                                                                - //

/// Validates that pressure `[Pa]` is finite and strictly positive.
#[inline]
fn validate_positive_pressure(label: &str, p: Pascal) -> Result<f64, ThError> {
    let p_pa = p.get();
    if !p_pa.is_finite() || p_pa <= 0.0 {
        return Err(ThError::InvalidInput(format!(
            "{label} pressure {p_pa} Pa must be finite and > 0"
        )));
    }
    Ok(p_pa)
}

#[inline]
fn lead_enthalpy_opt(t_k: f64) -> Result<f64, ThError> {
    Ok(lead_enthalpy_f64(t_k)?)
}

#[inline]
fn lead_cp_opt(t_k: f64) -> Result<f64, ThError> {
    Ok(lead_cp_f64(t_k)?)
}

/// Cached pressure-independent liquid lead enthalpy endpoints `(h(T_min), h(T_max))`.
static LEAD_H_BOUNDS: OnceLock<(f64, f64)> = OnceLock::new();

#[inline]
fn lead_enthalpy_bounds_cached() -> Result<(f64, f64), ThError> {
    if let Some(&b) = LEAD_H_BOUNDS.get() {
        return Ok(b);
    }
    let b = (
        lead_enthalpy_f64(LEAD_T_MIN_K)?,
        lead_enthalpy_f64(LEAD_T_MAX_K)?,
    );
    let _ = LEAD_H_BOUNDS.set(b);
    Ok(b)
}

/// Exact closed-form inverter for constant-`c_p` coolants (`h(T) = cp * (T - t_ref)`),
/// preserving identical domain validation and endpoint clamping as [`invert_enthalpy_bracketed`].
#[inline]
#[allow(
    clippy::too_many_arguments,
    reason = "constant-cp analytical inverter mirrors bracketed endpoint bounds"
)]
fn invert_linear_enthalpy(
    h_val: f64,
    t_ref: f64,
    cp: f64,
    t_lo: f64,
    t_hi: f64,
    h_lo: f64,
    h_hi: f64,
    label: &str,
) -> Result<f64, ThError> {
    if !h_val.is_finite() {
        return Err(ThError::InvalidInput(format!(
            "{label} enthalpy {h_val} J/kg must be finite"
        )));
    }
    let span = (h_hi - h_lo).abs().max(1.0);
    let eps = 1.0e-8 * span;
    if h_val < h_lo - eps || h_val > h_hi + eps {
        return Err(ThError::InvalidInput(format!(
            "{label} enthalpy {h_val} J/kg outside valid range [{h_lo:.6}, {h_hi:.6}] J/kg"
        )));
    }
    if h_val <= h_lo {
        return Ok(t_lo);
    }
    if h_val >= h_hi {
        return Ok(t_hi);
    }
    Ok((t_ref + h_val / cp).clamp(t_lo, t_hi))
}

/// Bracketed Newton–Raphson enthalpy inverter given precomputed endpoint enthalpies `(h_lo, h_hi)`.
#[allow(
    clippy::too_many_arguments,
    reason = "internal enthalpy inverter takes precomputed endpoints to avoid repeated boundary calls"
)]
fn invert_enthalpy_bracketed_with_bounds<H, C>(
    h_val: f64,
    t_lo: f64,
    t_hi: f64,
    h_lo: f64,
    h_hi: f64,
    t_guess_k: Option<f64>,
    label: &str,
    h_fn: H,
    cp_fn: C,
) -> Result<f64, ThError>
where
    H: Fn(f64) -> Result<f64, ThError>,
    C: Fn(f64) -> Result<f64, ThError>,
{
    if !h_val.is_finite() {
        return Err(ThError::InvalidInput(format!(
            "{label} enthalpy {h_val} J/kg must be finite"
        )));
    }
    let span = (h_hi - h_lo).abs().max(1.0);
    let eps = 1.0e-8 * span;
    if h_val < h_lo - eps || h_val > h_hi + eps {
        return Err(ThError::InvalidInput(format!(
            "{label} enthalpy {h_val} J/kg outside valid range [{h_lo:.6}, {h_hi:.6}] J/kg"
        )));
    }
    if h_val <= h_lo {
        return Ok(t_lo);
    }
    if h_val >= h_hi {
        return Ok(t_hi);
    }

    let mut lo = t_lo;
    let mut hi = t_hi;
    let mut t = match t_guess_k {
        Some(g) if g.is_finite() => g.clamp(lo, hi),
        _ => {
            let frac = (h_val - h_lo) / (h_hi - h_lo);
            t_lo + (t_hi - t_lo) * frac
        }
    };
    if t <= lo || t >= hi {
        t = f64::midpoint(lo, hi);
    }

    for _ in 0..64 {
        let f = h_fn(t)? - h_val;
        if f < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        let cp = cp_fn(t)?;
        let dt = f / cp;
        let t_newton = t - dt;
        if f.abs() <= 1.0e-13 * span
            || dt.abs() <= 1.0e-13 * t.max(1.0)
            || (hi - lo) <= 1.0e-12 * t.max(1.0)
        {
            return Ok(t_newton.clamp(t_lo, t_hi));
        }
        t = if t_newton > lo && t_newton < hi {
            t_newton
        } else {
            f64::midpoint(lo, hi)
        };
    }

    Ok(f64::midpoint(lo, hi))
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_roundtrip_and_positivity<E: CoolantEos>(
        eos: &E,
        temps: &[f64],
        p_pa: f64,
        label: &str,
    ) -> Result<(), ThError> {
        let p = Pascal::new(p_pa);
        for &t_ref in temps {
            let t = Kelvin::new(t_ref);
            let h = eos.enthalpy_from_tp(t, p)?;
            let t_back = eos.temp_from_hp(h, p)?;
            let err = (t_back.get() - t_ref).abs();
            assert!(
                err < 1.0e-8,
                "{label} round-trip error {err:.3e} K at T={t_ref}, P={p_pa}"
            );
            assert!(eos.density(t, p)? > 0.0);
            assert!(eos.thermal_conductivity(t, p)? > 0.0);
            assert!(eos.viscosity(t, p)? > 0.0);
        }
        Ok(())
    }

    #[test]
    fn all_four_coolants_roundtrip_and_positive_properties() -> Result<(), ThError> {
        let water = WaterEos;
        let water_temps = [280.0, 350.0, 450.0, 573.15, 610.0];
        assert_roundtrip_and_positivity(&water, &water_temps, 15.5e6, "water")?;
        let pwr_t = Kelvin::new(573.15);
        let pwr_p = Pascal::new(15.5e6);
        let rho = water.density(pwr_t, pwr_p)?;
        let cp = water.specific_heat(pwr_t, pwr_p)?;
        let k = water.thermal_conductivity(pwr_t, pwr_p)?;
        let mu = water.viscosity(pwr_t, pwr_p)?;
        assert!((rho - 726.0).abs() / 726.0 < 0.01, "rho={rho}");
        assert!((cp - 5458.34).abs() / 5458.34 < 0.01, "cp={cp}");
        assert!((k - 0.556).abs() / 0.556 < 0.02, "k={k}");
        assert!(mu > 0.0 && mu < 2.0e-4, "mu={mu}");
        let t_sat = water.saturation_temp(pwr_p)?;
        assert!((t_sat.get() - 617.94).abs() < 0.2, "t_sat={}", t_sat.get());
        assert!(WaterEos::atom_density_b_cm(rho)? > 0.02);

        let he = HeliumEos;
        let he_temps = [350.0, 600.0, 900.0, 1200.0, 1450.0];
        assert_roundtrip_and_positivity(&he, &he_temps, 7.0e6, "helium")?;
        assert!(he.specific_heat(Kelvin::new(900.0), Pascal::new(7.0e6))? > 5000.0);
        assert!(he.saturation_temp(Pascal::new(7.0e6)).is_err());

        for salt in [SaltEos::flibe(), SaltEos::naf_zrf4()] {
            let (t_lo, t_hi) = salt.composition.temp_bounds_k();
            let temps = [t_lo + 10.0, f64::midpoint(t_lo, t_hi), t_hi - 10.0];
            assert_roundtrip_and_positivity(&salt, &temps, 1.0e5, "salt")?;
            assert!(salt.specific_heat(Kelvin::new(temps[1]), Pascal::new(1.0e5))? > 0.0);
            assert!(salt.saturation_temp(Pascal::new(1.0e5))?.get() > 1600.0);
        }

        let lead = LeadEos;
        let lead_temps = [610.0, 750.0, 1000.0, 1300.0, 1490.0];
        assert_roundtrip_and_positivity(&lead, &lead_temps, 1.0e5, "lead")?;
        assert!(lead.specific_heat(Kelvin::new(750.0), Pascal::new(1.0e5))? > 130.0);
        assert!(lead.saturation_temp(Pascal::new(1.0e5))?.get() > 2000.0);
        Ok(())
    }

    #[test]
    fn fail_closed_domain_and_non_finite_rejection() {
        let p_bad = Pascal::new(-1.0);
        let p_nan = Pascal::new(f64::NAN);
        assert!(
            WaterEos
                .temp_from_hp(JPerKg::new(f64::NAN), Pascal::new(15.5e6))
                .is_err()
        );
        assert!(
            WaterEos
                .temp_from_hp(JPerKg::new(1.0e9), Pascal::new(15.5e6))
                .is_err()
        );
        assert!(WaterEos.density(Kelvin::new(500.0), p_bad).is_err());
        assert!(
            HeliumEos
                .density(Kelvin::new(200.0), Pascal::new(7.0e6))
                .is_err()
        );
        assert!(SaltEos::flibe().density(Kelvin::new(900.0), p_nan).is_err());
        assert!(LeadEos.density(Kelvin::new(700.0), p_bad).is_err());
        assert!(WaterEos::atom_density_b_cm(0.0).is_err());
    }
}
