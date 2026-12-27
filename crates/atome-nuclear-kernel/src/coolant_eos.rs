// SPDX-License-Identifier: MIT

//! Creusot-verified multi-coolant equation-of-state (EOS) kernels (`C50`).
//!
//! Provides domain-validity predicates, clamping bounds, and strict positivity proofs over ghost
//! `Real` arithmetic alongside checked `f64` evaluators returning `Result<f64, SolverErr>` with
//! strict `rho, cp, mu, k > 0` post-checks for:
//! - **Light water (`IAPWS-IF97` Region 1 + Region 4 saturation, `IAPWS-2008` viscosity,
//!   `IAPWS-1985` industrial thermal conductivity)** over `T in [273.15, 623.15] K`,
//!   `P in [p_sat(T), 100 MPa]`;
//! - **Helium (Petersen 1970 / VDI real gas)** over `T in [300.0, 1500.0] K`,
//!   `P in [0.1, 15.0] MPa`;
//! - **Molten fluoride salts (`FLiBe` `2LiF-BeF2` on `[732.0, 1400.0] K`, `NaF-ZrF4` on
//!   `[773.0, 1300.0] K`)**;
//! - **Liquid lead (OECD/NEA Handbook 2015)** over `T in [600.6, 1500.0] K`.
//!
//! # Examples
//!
//! ```
//! use atome_nuclear_kernel::coolant_eos::{
//!     SaltKind, helium_rho_f64, lead_rho_f64, salt_rho_f64, water_rho_f64,
//! };
//!
//! assert!((water_rho_f64(573.15, 15.5e6)? - 726.0).abs() / 726.0 < 0.01);
//! assert!(helium_rho_f64(1000.0, 7.0e6)? > 0.0);
//! assert!(salt_rho_f64(SaltKind::Flibe, 900.0)? > 1700.0);
//! assert!(lead_rho_f64(700.0)? > 10_000.0);
//! # Ok::<(), atome_nuclear_kernel::SolverErr>(())
//! ```

#[cfg_attr(
    not(creusot),
    allow(
        unused_imports,
        reason = "Creusot Real type used only under cfg(creusot)"
    )
)]
use creusot_std::logic::real::Real;
use creusot_std::prelude::*;

use atome_kernel::define_rat_const;
#[cfg(not(creusot))]
use atome_kernel::units::SolverErr;

// - constants section                                                                - //

// --- 1. Molten salt FLiBe (2LiF-BeF2, 66.7-33.3 mol%) rational constants ---

define_rat_const!(
    FLIBE_RHO_C0_NUM,
    FLIBE_RHO_C0_DEN,
    FLIBE_RHO_C0_RAT,
    flibe_rho_c0_real,
    flibe_rho_c0_f64,
    2413,
    1
);
define_rat_const!(
    FLIBE_RHO_C1_NUM,
    FLIBE_RHO_C1_DEN,
    FLIBE_RHO_C1_RAT,
    flibe_rho_c1_real,
    flibe_rho_c1_f64,
    61,
    125
);
define_rat_const!(
    FLIBE_CP_NUM,
    FLIBE_CP_DEN,
    FLIBE_CP_RAT,
    flibe_cp_real,
    flibe_cp_f64,
    2386,
    1
);
define_rat_const!(
    FLIBE_K_NUM,
    FLIBE_K_DEN,
    FLIBE_K_RAT,
    flibe_k_real,
    flibe_k_f64,
    11,
    10
);

// --- 2. Molten salt NaF-ZrF4 (50-50 mol%) rational constants ---

define_rat_const!(
    NAFZRF4_RHO_C0_NUM,
    NAFZRF4_RHO_C0_DEN,
    NAFZRF4_RHO_C0_RAT,
    nafzrf4_rho_c0_real,
    nafzrf4_rho_c0_f64,
    3540,
    1
);
define_rat_const!(
    NAFZRF4_RHO_C1_NUM,
    NAFZRF4_RHO_C1_DEN,
    NAFZRF4_RHO_C1_RAT,
    nafzrf4_rho_c1_real,
    nafzrf4_rho_c1_f64,
    23,
    25
);
define_rat_const!(
    NAFZRF4_CP_NUM,
    NAFZRF4_CP_DEN,
    NAFZRF4_CP_RAT,
    nafzrf4_cp_real,
    nafzrf4_cp_f64,
    1172,
    1
);
define_rat_const!(
    NAFZRF4_K_NUM,
    NAFZRF4_K_DEN,
    NAFZRF4_K_RAT,
    nafzrf4_k_real,
    nafzrf4_k_f64,
    49,
    100
);

// --- 3. Liquid Lead (OECD/NEA Handbook 2015, Sobolev) rational constants ---

define_rat_const!(
    PB_RHO_C0_NUM,
    PB_RHO_C0_DEN,
    PB_RHO_C0_RAT,
    pb_rho_c0_real,
    pb_rho_c0_f64,
    11_441,
    1
);
define_rat_const!(
    PB_RHO_C1_NUM,
    PB_RHO_C1_DEN,
    PB_RHO_C1_RAT,
    pb_rho_c1_real,
    pb_rho_c1_f64,
    2559,
    2000
);
define_rat_const!(
    PB_CP_C0_NUM,
    PB_CP_C0_DEN,
    PB_CP_C0_RAT,
    pb_cp_c0_real,
    pb_cp_c0_f64,
    881,
    5
);
define_rat_const!(
    PB_CP_C1_NUM,
    PB_CP_C1_DEN,
    PB_CP_C1_RAT,
    pb_cp_c1_real,
    pb_cp_c1_f64,
    -4923,
    100_000
);
define_rat_const!(
    PB_CP_C2_NUM,
    PB_CP_C2_DEN,
    PB_CP_C2_RAT,
    pb_cp_c2_real,
    pb_cp_c2_f64,
    193,
    12_500_000
);
define_rat_const!(
    PB_CP_CM2_NUM,
    PB_CP_CM2_DEN,
    PB_CP_CM2_RAT,
    pb_cp_cm2_real,
    pb_cp_cm2_f64,
    -1_524_000,
    1
);
define_rat_const!(
    PB_K_C0_NUM,
    PB_K_C0_DEN,
    PB_K_C0_RAT,
    pb_k_c0_real,
    pb_k_c0_f64,
    46,
    5
);
define_rat_const!(
    PB_K_C1_NUM,
    PB_K_C1_DEN,
    PB_K_C1_RAT,
    pb_k_c1_real,
    pb_k_c1_f64,
    11,
    1000
);

// --- 4. Helium (Petersen 1970, Risoe Report No. 224) rational constants ---

define_rat_const!(
    HE_R_NUM, HE_R_DEN, HE_R_RAT, he_r_real, he_r_f64, 20_771, 10
);
define_rat_const!(
    HE_CP_NUM, HE_CP_DEN, HE_CP_RAT, he_cp_real, he_cp_f64, 5193, 1
);

// --- 5. Domain bounds and IAPWS reference constants (f64) ---

/// Lower temperature bound `[K]` for IAPWS-IF97 Region 1 liquid water.
#[cfg(not(creusot))]
pub const WATER_T_MIN_K: f64 = 273.15;
/// Upper temperature bound `[K]` for IAPWS-IF97 Region 1 liquid water.
#[cfg(not(creusot))]
pub const WATER_T_MAX_K: f64 = 623.15;
/// Critical temperature `[K]` of ordinary water (IAPWS-IF97).
#[cfg(not(creusot))]
pub const WATER_T_CRIT_K: f64 = 647.096;
/// Upper pressure bound `[Pa]` for IAPWS-IF97 Region 1 liquid water (`100 MPa`).
#[cfg(not(creusot))]
pub const WATER_P_MAX_PA: f64 = 100.0e6;
/// Lower saturation pressure bound `[Pa]` (triple point, IAPWS-IF97 Region 4).
#[cfg(not(creusot))]
pub const WATER_PSAT_MIN_PA: f64 = 611.213;
/// Critical pressure `[Pa]` of ordinary water (IAPWS-IF97).
#[cfg(not(creusot))]
pub const WATER_P_CRIT_PA: f64 = 22.064e6;

/// Lower temperature bound `[K]` for helium real-gas EOS.
#[cfg(not(creusot))]
pub const HELIUM_T_MIN_K: f64 = 300.0;
/// Upper temperature bound `[K]` for helium real-gas EOS.
#[cfg(not(creusot))]
pub const HELIUM_T_MAX_K: f64 = 1500.0;
/// Lower pressure bound `[Pa]` for helium real-gas EOS (`0.1 MPa`).
#[cfg(not(creusot))]
pub const HELIUM_P_MIN_PA: f64 = 0.1e6;
/// Upper pressure bound `[Pa]` for helium real-gas EOS (`15 MPa`).
#[cfg(not(creusot))]
pub const HELIUM_P_MAX_PA: f64 = 15.0e6;

/// Lower temperature bound `[K]` for liquid lead (OECD/NEA Handbook 2015).
#[cfg(not(creusot))]
pub const LEAD_T_MIN_K: f64 = 600.6;
/// Upper temperature bound `[K]` for liquid lead (OECD/NEA Handbook 2015).
#[cfg(not(creusot))]
pub const LEAD_T_MAX_K: f64 = 1500.0;

#[cfg(not(creusot))]
const IF97_R4_N: [f64; 10] = [
    0.116_705_214_527_67e4,
    -0.724_213_167_032_06e6,
    -0.170_738_469_400_92e2,
    0.120_208_247_024_70e5,
    -0.323_255_503_223_33e7,
    0.149_151_086_135_30e2,
    -0.482_326_573_615_91e4,
    0.405_113_405_420_57e6,
    -0.238_555_575_678_49e0,
    0.650_175_348_447_98e3,
];

#[cfg(not(creusot))]
const IF97_R1_P_STAR_PA: f64 = 16.53e6;
#[cfg(not(creusot))]
const IF97_R1_T_STAR_K: f64 = 1386.0;
#[cfg(not(creusot))]
const IF97_R1_R_J_KGK: f64 = 461.526;

#[cfg(not(creusot))]
const IF97_R1_TERMS: [(i32, i32, f64); 34] = [
    (0, -2, 0.146_329_712_131_67e0),
    (0, -1, -0.845_481_871_691_14e0),
    (0, 0, -0.375_636_036_720_40e1),
    (0, 1, 0.338_551_691_683_85e1),
    (0, 2, -0.957_919_633_878_72e0),
    (0, 3, 0.157_720_385_132_28e0),
    (0, 4, -0.166_164_171_995_01e-1),
    (0, 5, 0.812_146_299_835_68e-3),
    (1, -9, 0.283_190_801_238_04e-3),
    (1, -7, -0.607_063_015_658_74e-3),
    (1, -1, -0.189_900_682_184_19e-1),
    (1, 0, -0.325_297_487_705_05e-1),
    (1, 1, -0.218_417_171_754_14e-1),
    (1, 3, -0.528_383_579_699_30e-4),
    (2, -3, -0.471_843_210_732_67e-3),
    (2, 0, -0.300_017_807_930_26e-3),
    (2, 1, 0.476_613_939_069_87e-4),
    (2, 3, -0.441_418_453_308_46e-5),
    (2, 17, -0.726_949_962_975_94e-15),
    (3, -4, -0.316_796_448_450_54e-4),
    (3, 0, -0.282_707_979_853_12e-5),
    (3, 6, -0.852_051_281_201_03e-9),
    (4, -5, -0.224_252_819_080_00e-5),
    (4, -2, -0.651_712_228_956_01e-6),
    (4, 10, -0.143_417_299_379_24e-12),
    (5, -8, -0.405_169_968_601_17e-6),
    (8, -11, -0.127_343_017_416_41e-8),
    (8, -6, -0.174_248_712_306_34e-9),
    (21, -29, -0.687_621_312_955_31e-18),
    (23, -31, 0.144_783_078_285_21e-19),
    (29, -38, 0.263_357_816_627_95e-22),
    (30, -39, -0.119_476_226_400_71e-22),
    (31, -40, 0.182_280_945_814_04e-23),
    (32, -41, -0.935_370_872_924_58e-25),
];

#[cfg(not(creusot))]
const IAPWS_MU_H0: [f64; 4] = [1.677_52, 2.204_62, 0.636_656_4, -0.241_605];

#[cfg(not(creusot))]
const IAPWS_MU_HIJ: [(i32, i32, f64); 21] = [
    (0, 0, 5.200_94e-1),
    (1, 0, 8.508_95e-2),
    (2, 0, -1.083_74e0),
    (3, 0, -2.895_55e-1),
    (0, 1, 2.225_31e-1),
    (1, 1, 9.991_15e-1),
    (2, 1, 1.887_97e0),
    (3, 1, 1.266_13e0),
    (5, 1, 1.205_73e-1),
    (0, 2, -2.813_78e-1),
    (1, 2, -9.068_51e-1),
    (2, 2, -7.724_79e-1),
    (3, 2, -4.898_37e-1),
    (4, 2, -2.570_40e-1),
    (0, 3, 1.619_13e-1),
    (1, 3, 2.573_99e-1),
    (0, 4, -3.253_72e-2),
    (3, 4, 6.984_52e-2),
    (4, 5, 8.721_02e-3),
    (3, 6, -4.356_73e-3),
    (5, 6, -5.932_64e-4),
];

// - types section                                                                    - //

/// Molten fluoride salt coolants supported by [`coolant_eos`](self).
#[derive(std::clone::Clone, Copy, Debug)]
#[cfg_attr(not(creusot), derive(PartialEq, Eq))]
pub enum SaltKind {
    /// `2LiF-BeF2` (`66.7-33.3 mol%`), valid on `[732.0, 1400.0] K`.
    Flibe,
    /// `NaF-ZrF4` (`50-50 mol%`), valid on `[773.0, 1300.0] K`.
    NafZrf4,
}

// - functions section                                                                - //

// - creusot logic specifications and formal proofs                                   - //

/// Clamps `x` into the closed interval `[lo, hi]` in exact `Real` arithmetic.
#[logic(open)]
pub fn clamp_domain_real(x: Real, lo: Real, hi: Real) -> Real {
    pearlite! {
        let upper = if x <= hi { x } else { hi };
        if upper >= lo { upper } else { lo }
    }
}

/// Proves clamping guarantees `lo <= clamp_domain_real(x, lo, hi) <= hi` whenever `lo <= hi`.
#[logic]
#[requires(lo <= hi)]
#[ensures({
    let c = clamp_domain_real(x, lo, hi);
    lo <= c && c <= hi
})]
pub fn clamp_domain_bounds(x: Real, lo: Real, hi: Real) {}

/// Predicate stating `t_k` and `p_pa` satisfy the liquid water Region 1 domain constraints.
#[logic(open)]
pub fn water_domain_valid_real(t_k: Real, p_pa: Real, p_sat_pa: Real) -> bool {
    pearlite! {
        let t_lo = Real::from_int(27_315) / Real::from_int(100);
        let t_hi = Real::from_int(62_315) / Real::from_int(100);
        let p_hi = Real::from_int(100_000_000);
        t_lo <= t_k && t_k <= t_hi && p_sat_pa <= p_pa && p_pa <= p_hi
    }
}

/// Predicate stating all four primary coolant transport/thermodynamic properties are strictly positive.
#[logic(open)]
pub fn eos_props_strictly_positive_real(rho: Real, cp: Real, mu: Real, k: Real) -> bool {
    pearlite! {
        rho > Real::zero() && cp > Real::zero() && mu > Real::zero() && k > Real::zero()
    }
}

/// Proves `dh = cp * (t2 - t1) > 0` whenever `cp > 0` and `t2 > t1` (strict enthalpy monotonicity).
#[logic]
#[requires(cp > Real::zero() && t1 < t2)]
#[ensures(cp * (t2 - t1) > Real::zero())]
pub fn enthalpy_monotone_real(cp: Real, t1: Real, t2: Real) {}

/// Linear density law `c0 - c1 * T` in exact `Real` arithmetic.
#[logic(open)]
pub fn linear_rho_real(c0: Real, c1: Real, t: Real) -> Real {
    pearlite! { c0 - c1 * t }
}

/// Proves `FLiBe` density `> 1700 kg/m^3` and strictly decreasing on `[732, 1400] K`, with
/// `cp > 0` and `k > 0`.
#[logic]
#[requires(Real::from_int(732) <= t1 && t1 < t2 && t2 <= Real::from_int(1400))]
#[ensures(linear_rho_real(flibe_rho_c0_real(), flibe_rho_c1_real(), t1) > Real::from_int(1700))]
#[ensures(linear_rho_real(flibe_rho_c0_real(), flibe_rho_c1_real(), t2) > Real::from_int(1700))]
#[ensures(
    linear_rho_real(flibe_rho_c0_real(), flibe_rho_c1_real(), t1)
        > linear_rho_real(flibe_rho_c0_real(), flibe_rho_c1_real(), t2)
)]
#[ensures(flibe_cp_real() > Real::zero() && flibe_k_real() > Real::zero())]
pub fn flibe_rho_positive_and_decreasing(t1: Real, t2: Real) {}

/// Proves `NaF-ZrF4` density `> 2300 kg/m^3` and strictly decreasing on `[773, 1300] K`, with
/// `cp > 0` and `k > 0`.
#[logic]
#[requires(Real::from_int(773) <= t1 && t1 < t2 && t2 <= Real::from_int(1300))]
#[ensures(linear_rho_real(nafzrf4_rho_c0_real(), nafzrf4_rho_c1_real(), t1) > Real::from_int(2300))]
#[ensures(linear_rho_real(nafzrf4_rho_c0_real(), nafzrf4_rho_c1_real(), t2) > Real::from_int(2300))]
#[ensures(
    linear_rho_real(nafzrf4_rho_c0_real(), nafzrf4_rho_c1_real(), t1)
        > linear_rho_real(nafzrf4_rho_c0_real(), nafzrf4_rho_c1_real(), t2)
)]
#[ensures(nafzrf4_cp_real() > Real::zero() && nafzrf4_k_real() > Real::zero())]
pub fn nafzrf4_rho_positive_and_decreasing(t1: Real, t2: Real) {}

/// Proves OECD/NEA liquid lead density `> 9500 kg/m^3` and strictly decreasing on `[600.6, 1500] K`.
#[logic]
#[requires(Real::from_int(3003) / Real::from_int(5) <= t1 && t1 < t2 && t2 <= Real::from_int(1500))]
#[ensures(linear_rho_real(pb_rho_c0_real(), pb_rho_c1_real(), t1) > Real::from_int(9500))]
#[ensures(linear_rho_real(pb_rho_c0_real(), pb_rho_c1_real(), t2) > Real::from_int(9500))]
#[ensures(
    linear_rho_real(pb_rho_c0_real(), pb_rho_c1_real(), t1)
        > linear_rho_real(pb_rho_c0_real(), pb_rho_c1_real(), t2)
)]
pub fn lead_rho_positive_and_decreasing(t1: Real, t2: Real) {}

/// Scaled OECD/NEA liquid lead heat capacity `T^2 * cp_Pb(T)` in exact `Real` arithmetic.
#[logic(open)]
pub fn lead_cp_scaled_real(t: Real) -> Real {
    pearlite! {
        let t2 = t * t;
        pb_cp_c0_real() * t2
            + pb_cp_c1_real() * t2 * t
            + pb_cp_c2_real() * t2 * t2
            + pb_cp_cm2_real()
    }
}

/// Proves OECD/NEA liquid lead `cp_Pb(T) > 130 J/(kg*K)` on `[600.6, 1500] K`.
#[logic]
#[requires(Real::from_int(3003) / Real::from_int(5) <= t && t <= Real::from_int(1500))]
#[ensures(lead_cp_scaled_real(t) > Real::from_int(130) * t * t)]
pub fn lead_cp_strictly_positive(t: Real) {
    proof_assert! {
        let t2 = t * t;
        let q = pb_cp_c0_real() - Real::from_int(130) + pb_cp_c1_real() * t + pb_cp_c2_real() * t2;
        q > Real::from_int(6)
    };
}

/// OECD/NEA liquid lead thermal conductivity `k_Pb(T) = 9.2 + 0.011 * T` in exact `Real` arithmetic.
#[logic(open)]
pub fn lead_k_real(t: Real) -> Real {
    pearlite! { pb_k_c0_real() + pb_k_c1_real() * t }
}

/// Proves OECD/NEA liquid lead `k_Pb(T) > 15 W/(m*K)` and strictly increasing on `[600.6, 1500] K`.
#[logic]
#[requires(Real::from_int(3003) / Real::from_int(5) <= t1 && t1 < t2 && t2 <= Real::from_int(1500))]
#[ensures(lead_k_real(t1) > Real::from_int(15))]
#[ensures(lead_k_real(t1) < lead_k_real(t2))]
pub fn lead_k_strictly_positive(t1: Real, t2: Real) {}

/// Proves real-gas helium density `P / (Z * R_He * T) > 0` and `cp_He > 0` for `Z >= 1`, `P > 0`, `T > 0`.
#[logic]
#[requires(t > Real::zero() && p > Real::zero() && z >= Real::one())]
#[ensures(p / (z * he_r_real() * t) > Real::zero())]
#[ensures(he_cp_real() > Real::zero())]
pub fn helium_rho_and_cp_positive(t: Real, p: Real, z: Real) {}

// - executable f64 helpers                                                           - //

#[cfg(not(creusot))]
#[inline]
fn eos_invalid(msg: &'static str) -> SolverErr {
    SolverErr::InvalidInput(msg.to_string())
}

#[cfg(not(creusot))]
#[inline]
fn ensure_pos_finite(val: f64, msg: &'static str) -> Result<f64, SolverErr> {
    if !val.is_finite() || val <= 0.0 {
        return Err(SolverErr::NonConverged(msg.to_string()));
    }
    Ok(val)
}

#[cfg(not(creusot))]
#[inline]
fn ensure_finite(val: f64, msg: &'static str) -> Result<f64, SolverErr> {
    if !val.is_finite() {
        return Err(SolverErr::NonConverged(msg.to_string()));
    }
    Ok(val)
}

#[cfg(not(creusot))]
fn validate_water_r1(t_k: f64, p_pa: f64) -> Result<(), SolverErr> {
    if !t_k.is_finite() || !(WATER_T_MIN_K..=WATER_T_MAX_K).contains(&t_k) {
        return Err(eos_invalid("water temperature outside [273.15, 623.15] K"));
    }
    if !p_pa.is_finite() || p_pa > WATER_P_MAX_PA {
        return Err(eos_invalid("water pressure non-finite or above 100 MPa"));
    }
    let p_sat_pa = water_psat_mpa_f64(t_k)? * 1.0e6;
    if p_pa < p_sat_pa {
        return Err(eos_invalid("water pressure below saturation p_sat(T)"));
    }
    Ok(())
}

#[cfg(not(creusot))]
#[inline]
fn validate_helium(t_k: f64, p_pa: f64) -> Result<(), SolverErr> {
    if !t_k.is_finite() || !(HELIUM_T_MIN_K..=HELIUM_T_MAX_K).contains(&t_k) {
        return Err(eos_invalid("helium temperature outside [300, 1500] K"));
    }
    if !p_pa.is_finite() || !(HELIUM_P_MIN_PA..=HELIUM_P_MAX_PA).contains(&p_pa) {
        return Err(eos_invalid("helium pressure outside [0.1, 15.0] MPa"));
    }
    Ok(())
}

#[cfg(not(creusot))]
#[inline]
fn validate_salt(kind: SaltKind, t_k: f64) -> Result<(), SolverErr> {
    let (t_min, t_max) = match kind {
        SaltKind::Flibe => (732.0, 1400.0),
        SaltKind::NafZrf4 => (773.0, 1300.0),
    };
    if !t_k.is_finite() || !(t_min..=t_max).contains(&t_k) {
        return Err(eos_invalid("molten salt temperature outside valid range"));
    }
    Ok(())
}

#[cfg(not(creusot))]
#[inline]
fn validate_lead(t_k: f64) -> Result<(), SolverErr> {
    if !t_k.is_finite() || !(LEAD_T_MIN_K..=LEAD_T_MAX_K).contains(&t_k) {
        return Err(eos_invalid(
            "liquid lead temperature outside [600.6, 1500] K",
        ));
    }
    Ok(())
}

// - light water (iapws-if97 region 1 & region 4)                                     - //

/// Evaluates `IAPWS-IF97` Region 4 saturation pressure `p_sat(T)` `[MPa]` for
/// `t_k in [273.15, 647.096] K` (exact `n1..n10` quadratic equation).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `t_k` is out of range or non-finite, or
/// [`SolverErr::NonConverged`] if the result is non-finite or non-positive.
#[cfg(not(creusot))]
pub fn water_psat_mpa_f64(t_k: f64) -> Result<f64, SolverErr> {
    if !t_k.is_finite() || !(WATER_T_MIN_K..=WATER_T_CRIT_K).contains(&t_k) {
        return Err(eos_invalid(
            "water saturation temperature outside [273.15, 647.096] K",
        ));
    }
    let n = IF97_R4_N;
    let theta = t_k + n[8] / (t_k - n[9]);
    let theta2 = theta * theta;
    let a = theta2 + n[0] * theta + n[1];
    let b = n[2] * theta2 + n[3] * theta + n[4];
    let c = n[5] * theta2 + n[6] * theta + n[7];
    let disc = (b * b - 4.0 * a * c).max(0.0).sqrt();
    let ratio = 2.0 * c / (-b + disc);
    let r2 = ratio * ratio;
    let p_mpa = r2 * r2;
    ensure_pos_finite(p_mpa, "IAPWS-IF97 p_sat non-finite or <= 0")
}

/// Evaluates `IAPWS-IF97` Region 4 saturation temperature `T_sat(P)` `[K]` for
/// `p_pa in [611.213, 22_064_000.0] Pa` (exact `n1..n10` quadratic equation).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `p_pa` is out of range or non-finite, or
/// [`SolverErr::NonConverged`] if the result is non-finite or non-positive.
#[cfg(not(creusot))]
pub fn water_tsat_k_f64(p_pa: f64) -> Result<f64, SolverErr> {
    if !p_pa.is_finite() || !(WATER_PSAT_MIN_PA..=WATER_P_CRIT_PA).contains(&p_pa) {
        return Err(eos_invalid(
            "water saturation pressure outside [611.213 Pa, 22.064 MPa]",
        ));
    }
    let n = IF97_R4_N;
    let beta = (p_pa * 1.0e-6).powf(0.25);
    let beta2 = beta * beta;
    let e = beta2 + n[2] * beta + n[5];
    let f = n[0] * beta2 + n[3] * beta + n[6];
    let g = n[1] * beta2 + n[4] * beta + n[7];
    let disc = (f * f - 4.0 * e * g).max(0.0).sqrt();
    let d = 2.0 * g / (-f - disc);
    let inner = (n[9] + d) * (n[9] + d) - 4.0 * (n[8] + n[9] * d);
    let t_k = 0.5 * (n[9] + d - inner.max(0.0).sqrt());
    ensure_pos_finite(t_k, "IAPWS-IF97 T_sat non-finite or <= 0")
}

/// Evaluates `IAPWS-IF97` Region 1 Gibbs partial derivatives `(gamma_pi, gamma_tau, gamma_tau_tau)`.
#[cfg(not(creusot))]
fn if97_r1_derivs(t_k: f64, p_pa: f64) -> (f64, f64, f64, f64, f64) {
    let pi = p_pa / IF97_R1_P_STAR_PA;
    let tau = IF97_R1_T_STAR_K / t_k;
    let a = 7.1 - pi;
    let b = tau - 1.222;
    let mut g_pi = 0.0_f64;
    let mut g_tau = 0.0_f64;
    let mut g_tt = 0.0_f64;
    for &(ii, jj, ni) in &IF97_R1_TERMS {
        let a_i = a.powi(ii);
        let b_j = b.powi(jj);
        if ii != 0 {
            g_pi -= ni * f64::from(ii) * a.powi(ii - 1) * b_j;
        }
        if jj != 0 {
            let jf = f64::from(jj);
            g_tau += ni * a_i * jf * b.powi(jj - 1);
            if jj != 1 {
                g_tt += ni * a_i * jf * f64::from(jj - 1) * b.powi(jj - 2);
            }
        }
    }
    (pi, tau, g_pi, g_tau, g_tt)
}

/// Evaluates `IAPWS-IF97` Region 1 compressed liquid water density `rho(T, P)` `[kg/m^3]`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `(t_k, p_pa)` is outside Region 1, or
/// [`SolverErr::NonConverged`] if `rho` is non-finite or `<= 0`.
#[cfg(not(creusot))]
pub fn water_rho_f64(t_k: f64, p_pa: f64) -> Result<f64, SolverErr> {
    validate_water_r1(t_k, p_pa)?;
    let (pi, _, g_pi, _, _) = if97_r1_derivs(t_k, p_pa);
    let rho = p_pa / (IF97_R1_R_J_KGK * t_k * pi * g_pi);
    ensure_pos_finite(rho, "water density non-finite or <= 0")
}

/// Evaluates `IAPWS-IF97` Region 1 compressed liquid water specific heat `cp(T, P)` `[J/(kg*K)]`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `(t_k, p_pa)` is outside Region 1, or
/// [`SolverErr::NonConverged`] if `cp` is non-finite or `<= 0`.
#[cfg(not(creusot))]
pub fn water_cp_f64(t_k: f64, p_pa: f64) -> Result<f64, SolverErr> {
    validate_water_r1(t_k, p_pa)?;
    let (_, tau, _, _, g_tt) = if97_r1_derivs(t_k, p_pa);
    let cp = -IF97_R1_R_J_KGK * tau * tau * g_tt;
    ensure_pos_finite(cp, "water cp non-finite or <= 0")
}

/// Evaluates `IAPWS-IF97` Region 1 specific enthalpy `h(T, P)` `[J/kg]` (`dh/dT = cp > 0`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `(t_k, p_pa)` is outside Region 1, or
/// [`SolverErr::NonConverged`] if `h` is non-finite.
#[cfg(not(creusot))]
pub fn water_enthalpy_f64(t_k: f64, p_pa: f64) -> Result<f64, SolverErr> {
    validate_water_r1(t_k, p_pa)?;
    let (_, tau, _, g_tau, _) = if97_r1_derivs(t_k, p_pa);
    let h = IF97_R1_R_J_KGK * t_k * tau * g_tau;
    ensure_finite(h, "water enthalpy non-finite")
}

/// Evaluates `IAPWS-2008` liquid water dynamic viscosity `mu(T, P)` `[Pa*s]`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `(t_k, p_pa)` is outside Region 1, or
/// [`SolverErr::NonConverged`] if `mu` is non-finite or `<= 0`.
#[cfg(not(creusot))]
pub fn water_mu_f64(t_k: f64, p_pa: f64) -> Result<f64, SolverErr> {
    let rho = water_rho_f64(t_k, p_pa)?;
    let t_bar = t_k / WATER_T_CRIT_K;
    let inv_t = 1.0 / t_bar;
    let rho_bar = rho / 322.0;
    let denom = ((IAPWS_MU_H0[3] * inv_t + IAPWS_MU_H0[2]) * inv_t + IAPWS_MU_H0[1])
        * inv_t
        + IAPWS_MU_H0[0];
    let mu_0 = 100.0 * t_bar.sqrt() / denom;
    let dt = inv_t - 1.0;
    let dr = rho_bar - 1.0;
    let mut sum = 0.0_f64;
    for &(ii, jj, hij) in &IAPWS_MU_HIJ {
        sum += hij * dt.powi(ii) * dr.powi(jj);
    }
    let mu = 1.0e-6 * mu_0 * (rho_bar * sum).exp();
    ensure_pos_finite(mu, "water viscosity non-finite or <= 0")
}

/// Evaluates `IAPWS-1985` industrial liquid water thermal conductivity `k(T, P)` `[W/(m*K)]`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `(t_k, p_pa)` is outside Region 1, or
/// [`SolverErr::NonConverged`] if `k` is non-finite or `<= 0`.
#[cfg(not(creusot))]
pub fn water_k_f64(t_k: f64, p_pa: f64) -> Result<f64, SolverErr> {
    let rho = water_rho_f64(t_k, p_pa)?;
    let t_bar = t_k / 647.26;
    let rho_bar = rho / 317.7;
    let l0 = t_bar.sqrt()
        * (((-0.004_224_64 * t_bar + 0.015_614_6) * t_bar + 0.029_962_1) * t_bar
            + 0.010_281_1);
    let shift = rho_bar + 2.392_190;
    let l1 =
        -0.397_070 + 0.400_302 * rho_bar + 1.060_000 * (-0.171_587 * shift * shift).exp();
    let d_t = (t_bar - 1.0).abs() + 0.003_089_76;
    let q = 2.0 + 0.082_299_4 / d_t.powf(0.6);
    let s = if t_bar >= 1.0 {
        1.0 / d_t
    } else {
        10.0932 / d_t.powf(0.6)
    };
    let l2 = (0.070_130_9 / t_bar.powi(10) + 0.011_852_0)
        * rho_bar.powf(1.8)
        * (0.642_857 * (1.0 - rho_bar.powf(2.8))).exp()
        + 0.001_699_37
            * s
            * rho_bar.powf(q)
            * ((q / (1.0 + q)) * (1.0 - rho_bar.powf(1.0 + q))).exp()
        + (-1.020_000) * (-4.117_17 * t_bar.powf(1.5) - 6.179_37 / rho_bar.powi(5)).exp();
    ensure_pos_finite(
        l0 + l1 + l2,
        "water thermal conductivity non-finite or <= 0",
    )
}

// - helium (petersen 1970 / vdi real gas)                                            - //

/// Evaluates Petersen (1970) real-gas helium compressibility factor `Z(T, P)`.
#[cfg(not(creusot))]
#[inline]
fn helium_z(t_k: f64, p_pa: f64) -> f64 {
    1.0 + 4.446e-6 * p_pa / t_k.powf(1.2)
}

/// Evaluates Petersen (1970) real-gas helium density `rho(T, P)` `[kg/m^3]`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `(t_k, p_pa)` is outside `[300, 1500] K x [0.1, 15] MPa`.
#[cfg(not(creusot))]
pub fn helium_rho_f64(t_k: f64, p_pa: f64) -> Result<f64, SolverErr> {
    validate_helium(t_k, p_pa)?;
    let z = helium_z(t_k, p_pa);
    let rho = p_pa / (z * he_r_f64() * t_k);
    ensure_pos_finite(rho, "helium density non-finite or <= 0")
}

/// Evaluates Petersen (1970) helium isobaric specific heat `cp(T, P)` `[J/(kg*K)]`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `(t_k, p_pa)` is outside `[300, 1500] K x [0.1, 15] MPa`.
#[cfg(not(creusot))]
pub fn helium_cp_f64(t_k: f64, p_pa: f64) -> Result<f64, SolverErr> {
    validate_helium(t_k, p_pa)?;
    ensure_pos_finite(he_cp_f64(), "helium cp non-finite or <= 0")
}

/// Evaluates helium specific enthalpy `h(T, P) = cp * (T - 273.15)` `[J/kg]` (`dh/dT = cp > 0`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `(t_k, p_pa)` is outside `[300, 1500] K x [0.1, 15] MPa`.
#[cfg(not(creusot))]
pub fn helium_enthalpy_f64(t_k: f64, p_pa: f64) -> Result<f64, SolverErr> {
    validate_helium(t_k, p_pa)?;
    ensure_finite(
        he_cp_f64() * (t_k - WATER_T_MIN_K),
        "helium enthalpy non-finite",
    )
}

/// Evaluates Petersen (1970) helium dynamic viscosity `mu(T, P)` `[Pa*s]`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `(t_k, p_pa)` is outside `[300, 1500] K x [0.1, 15] MPa`.
#[cfg(not(creusot))]
pub fn helium_mu_f64(t_k: f64, p_pa: f64) -> Result<f64, SolverErr> {
    validate_helium(t_k, p_pa)?;
    let mu = 3.674e-7 * t_k.powf(0.7);
    ensure_pos_finite(mu, "helium viscosity non-finite or <= 0")
}

/// Evaluates Petersen (1970) helium thermal conductivity `k(T, P)` `[W/(m*K)]`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `(t_k, p_pa)` is outside `[300, 1500] K x [0.1, 15] MPa`.
#[cfg(not(creusot))]
pub fn helium_k_f64(t_k: f64, p_pa: f64) -> Result<f64, SolverErr> {
    validate_helium(t_k, p_pa)?;
    let exp = 0.71 * (1.0 - 2.0e-9 * p_pa);
    let k = 2.682e-3 * (1.0 + 1.123e-8 * p_pa) * t_k.powf(exp);
    ensure_pos_finite(k, "helium thermal conductivity non-finite or <= 0")
}

// - molten salts (flibe & naf-zrf4)                                                  - //

/// Returns the atmospheric boiling temperature `[K]` for the selected molten salt.
#[cfg(not(creusot))]
#[must_use]
pub const fn salt_t_boil_k(kind: SaltKind) -> f64 {
    match kind {
        SaltKind::Flibe => 1703.15,
        SaltKind::NafZrf4 => 1623.15,
    }
}

/// Evaluates molten salt density `rho(T)` `[kg/m^3]`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `t_k` is outside the salt's liquid validity range.
#[cfg(not(creusot))]
pub fn salt_rho_f64(kind: SaltKind, t_k: f64) -> Result<f64, SolverErr> {
    validate_salt(kind, t_k)?;
    let rho = match kind {
        SaltKind::Flibe => flibe_rho_c0_f64() - flibe_rho_c1_f64() * t_k,
        SaltKind::NafZrf4 => nafzrf4_rho_c0_f64() - nafzrf4_rho_c1_f64() * t_k,
    };
    ensure_pos_finite(rho, "molten salt density non-finite or <= 0")
}

/// Evaluates molten salt specific heat `cp(T)` `[J/(kg*K)]`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `t_k` is outside the salt's liquid validity range.
#[cfg(not(creusot))]
pub fn salt_cp_f64(kind: SaltKind, t_k: f64) -> Result<f64, SolverErr> {
    validate_salt(kind, t_k)?;
    let cp = match kind {
        SaltKind::Flibe => flibe_cp_f64(),
        SaltKind::NafZrf4 => nafzrf4_cp_f64(),
    };
    ensure_pos_finite(cp, "molten salt cp non-finite or <= 0")
}

/// Evaluates molten salt specific enthalpy `h(T) = cp * (T - T_min)` `[J/kg]` (`dh/dT = cp > 0`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `t_k` is outside the salt's liquid validity range.
#[cfg(not(creusot))]
pub fn salt_enthalpy_f64(kind: SaltKind, t_k: f64) -> Result<f64, SolverErr> {
    validate_salt(kind, t_k)?;
    let (cp, t_ref) = match kind {
        SaltKind::Flibe => (flibe_cp_f64(), 732.0),
        SaltKind::NafZrf4 => (nafzrf4_cp_f64(), 773.0),
    };
    ensure_finite(cp * (t_k - t_ref), "molten salt enthalpy non-finite")
}

/// Evaluates molten salt dynamic viscosity `mu(T)` `[Pa*s]` (Arrhenius correlation).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `t_k` is outside the salt's liquid validity range.
#[cfg(not(creusot))]
pub fn salt_mu_f64(kind: SaltKind, t_k: f64) -> Result<f64, SolverErr> {
    validate_salt(kind, t_k)?;
    let mu = match kind {
        SaltKind::Flibe => 1.16e-4 * (3755.0 / t_k).exp(),
        SaltKind::NafZrf4 => 7.09e-5 * (4168.0 / t_k).exp(),
    };
    ensure_pos_finite(mu, "molten salt viscosity non-finite or <= 0")
}

/// Evaluates molten salt thermal conductivity `k(T)` `[W/(m*K)]`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `t_k` is outside the salt's liquid validity range.
#[cfg(not(creusot))]
pub fn salt_k_f64(kind: SaltKind, t_k: f64) -> Result<f64, SolverErr> {
    validate_salt(kind, t_k)?;
    let k = match kind {
        SaltKind::Flibe => flibe_k_f64(),
        SaltKind::NafZrf4 => nafzrf4_k_f64(),
    };
    ensure_pos_finite(k, "molten salt thermal conductivity non-finite or <= 0")
}

// - liquid lead (oecd/nea handbook 2015)                                             - //

/// Returns the atmospheric boiling temperature `[K]` of liquid lead.
#[cfg(not(creusot))]
#[must_use]
pub const fn lead_t_boil_k() -> f64 {
    2022.15
}

/// Evaluates OECD/NEA liquid lead density `rho(T)` `[kg/m^3]` on `[600.6, 1500.0] K`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `t_k` is outside `[600.6, 1500.0] K`.
#[cfg(not(creusot))]
pub fn lead_rho_f64(t_k: f64) -> Result<f64, SolverErr> {
    validate_lead(t_k)?;
    let rho = pb_rho_c0_f64() - pb_rho_c1_f64() * t_k;
    ensure_pos_finite(rho, "liquid lead density non-finite or <= 0")
}

/// Evaluates OECD/NEA liquid lead specific heat `cp(T)` `[J/(kg*K)]` on `[600.6, 1500.0] K`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `t_k` is outside `[600.6, 1500.0] K`.
#[cfg(not(creusot))]
pub fn lead_cp_f64(t_k: f64) -> Result<f64, SolverErr> {
    validate_lead(t_k)?;
    let cp = pb_cp_c0_f64()
        + t_k * (pb_cp_c1_f64() + pb_cp_c2_f64() * t_k)
        + pb_cp_cm2_f64() / (t_k * t_k);
    ensure_pos_finite(cp, "liquid lead cp non-finite or <= 0")
}

/// Evaluates OECD/NEA liquid lead specific enthalpy `h(T)` `[J/kg]` referenced to `600.6 K`
/// (`dh/dT = cp(T) > 0`).
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `t_k` is outside `[600.6, 1500.0] K`.
#[cfg(not(creusot))]
pub fn lead_enthalpy_f64(t_k: f64) -> Result<f64, SolverErr> {
    validate_lead(t_k)?;
    let t0 = LEAD_T_MIN_K;
    let dt = t_k - t0;
    let h = pb_cp_c0_f64() * dt
        + 0.5 * pb_cp_c1_f64() * (t_k * t_k - t0 * t0)
        + (pb_cp_c2_f64() / 3.0) * (t_k * t_k * t_k - t0 * t0 * t0)
        - pb_cp_cm2_f64() * (1.0 / t_k - 1.0 / t0);
    ensure_finite(h, "liquid lead enthalpy non-finite")
}

/// Evaluates OECD/NEA liquid lead dynamic viscosity `mu(T)` `[Pa*s]` on `[600.6, 1500.0] K`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `t_k` is outside `[600.6, 1500.0] K`.
#[cfg(not(creusot))]
pub fn lead_mu_f64(t_k: f64) -> Result<f64, SolverErr> {
    validate_lead(t_k)?;
    let mu = 4.55e-4 * (1069.0 / t_k).exp();
    ensure_pos_finite(mu, "liquid lead viscosity non-finite or <= 0")
}

/// Evaluates OECD/NEA liquid lead thermal conductivity `k(T)` `[W/(m*K)]` on `[600.6, 1500.0] K`.
///
/// # Errors
/// Returns [`SolverErr::InvalidInput`] if `t_k` is outside `[600.6, 1500.0] K`.
#[cfg(not(creusot))]
pub fn lead_k_f64(t_k: f64) -> Result<f64, SolverErr> {
    validate_lead(t_k)?;
    let k = pb_k_c0_f64() + pb_k_c1_f64() * t_k;
    ensure_pos_finite(k, "liquid lead thermal conductivity non-finite or <= 0")
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    #[test]
    fn water_if97_pwr_operating_point_and_saturation() {
        let p_sat = water_psat_mpa_f64(573.15).unwrap();
        assert!((p_sat - 8.5879).abs() < 0.01, "p_sat(573.15)={p_sat}");
        let t_sat_155 = water_tsat_k_f64(15.5e6).unwrap();
        assert!(
            (t_sat_155 - 617.94).abs() < 0.1,
            "t_sat(15.5 MPa)={t_sat_155}"
        );
        let t_rt = water_tsat_k_f64(p_sat * 1.0e6).unwrap();
        assert!((t_rt - 573.15).abs() < 1.0e-4, "roundtrip T_sat={t_rt}");

        // Official IAPWS-IF97 Table 5 verification states for Region 1.
        for &(t_k, p_pa, v_ref, h_ref, cp_ref) in &[
            (
                300.0,
                3.0e6,
                0.100_215_168e-2,
                0.115_331_273e6,
                4_173.012_18,
            ),
            (
                300.0,
                80.0e6,
                0.971_180_894e-3,
                0.184_142_828e6,
                4_010.089_87,
            ),
            (
                500.0,
                3.0e6,
                0.120_241_800e-2,
                0.975_542_239e6,
                4_655.806_82,
            ),
        ] {
            let v = 1.0 / water_rho_f64(t_k, p_pa).unwrap();
            let h = water_enthalpy_f64(t_k, p_pa).unwrap();
            let cp = water_cp_f64(t_k, p_pa).unwrap();
            assert!((v - v_ref).abs() / v_ref < 1.0e-8, "v({t_k},{p_pa})={v}");
            assert!((h - h_ref).abs() / h_ref < 1.0e-8, "h({t_k},{p_pa})={h}");
            assert!(
                (cp - cp_ref).abs() / cp_ref < 1.0e-8,
                "cp({t_k},{p_pa})={cp}"
            );
        }

        let rho = water_rho_f64(573.15, 15.5e6).unwrap();
        let cp = water_cp_f64(573.15, 15.5e6).unwrap();
        let h = water_enthalpy_f64(573.15, 15.5e6).unwrap();
        let mu = water_mu_f64(573.15, 15.5e6).unwrap();
        let k = water_k_f64(573.15, 15.5e6).unwrap();
        assert!((rho - 726.0).abs() / 726.0 < 0.01, "rho={rho}");
        assert!((cp - 5458.34).abs() / 5458.34 < 0.01, "cp={cp}");
        assert!((h - 1_340_000.0).abs() / 1_340_000.0 < 0.01, "h={h}");
        assert!((mu - 9.0e-5).abs() / 9.0e-5 < 0.05, "mu={mu}");
        assert!((k - 0.556).abs() / 0.556 < 0.02, "k={k}");

        // Monotone enthalpy dh/dT = cp
        let dt = 0.5;
        let dh = water_enthalpy_f64(573.15 + dt, 15.5e6).unwrap() - h;
        assert!(dh > 0.0);
        assert!((dh / dt - cp).abs() / cp < 1.0e-2);

        // Domain rejections
        assert!(water_rho_f64(270.0, 15.5e6).is_err());
        assert!(water_rho_f64(573.15, 5.0e6).is_err());
        assert!(water_rho_f64(573.15, 120.0e6).is_err());
    }

    #[test]
    fn helium_salts_and_lead_eos_properties() {
        let rho_he = helium_rho_f64(1000.0, 7.0e6).unwrap();
        let cp_he = helium_cp_f64(1000.0, 7.0e6).unwrap();
        let mu_he = helium_mu_f64(1000.0, 7.0e6).unwrap();
        let k_he = helium_k_f64(1000.0, 7.0e6).unwrap();
        assert!(rho_he > 3.0 && rho_he < 4.0, "rho_he={rho_he}");
        assert!((cp_he - 5193.0).abs() < 1.0e-9);
        assert!(mu_he > 4.0e-5 && mu_he < 5.0e-5, "mu_he={mu_he}");
        assert!(k_he > 0.3 && k_he < 0.4, "k_he={k_he}");
        assert!(
            helium_enthalpy_f64(1100.0, 7.0e6).unwrap()
                > helium_enthalpy_f64(1000.0, 7.0e6).unwrap()
        );
        assert!(helium_rho_f64(250.0, 7.0e6).is_err());

        for kind in [SaltKind::Flibe, SaltKind::NafZrf4] {
            assert!(salt_t_boil_k(kind) > 1600.0);
            let r1 = salt_rho_f64(kind, 900.0).unwrap();
            let r2 = salt_rho_f64(kind, 1100.0).unwrap();
            assert!(r1 > r2 && r2 > 0.0);
            assert!(salt_cp_f64(kind, 900.0).unwrap() > 0.0);
            assert!(
                salt_enthalpy_f64(kind, 1000.0).unwrap()
                    > salt_enthalpy_f64(kind, 900.0).unwrap()
            );
            assert!(
                salt_mu_f64(kind, 900.0).unwrap() > salt_mu_f64(kind, 1100.0).unwrap()
            );
            assert!(salt_k_f64(kind, 900.0).unwrap() > 0.0);
        }
        assert!(salt_rho_f64(SaltKind::Flibe, 700.0).is_err());
        assert!(salt_rho_f64(SaltKind::NafZrf4, 750.0).is_err());

        assert!(lead_t_boil_k() > 2000.0);
        let rho_pb = lead_rho_f64(700.0).unwrap();
        let cp_pb = lead_cp_f64(700.0).unwrap();
        let mu_pb = lead_mu_f64(700.0).unwrap();
        let k_pb = lead_k_f64(700.0).unwrap();
        assert!((rho_pb - 10_545.35).abs() < 0.1, "rho_pb={rho_pb}");
        assert!(cp_pb > 140.0 && cp_pb < 155.0, "cp_pb={cp_pb}");
        assert!(mu_pb > 1.8e-3 && mu_pb < 2.3e-3, "mu_pb={mu_pb}");
        assert!((k_pb - 16.9).abs() < 0.05, "k_pb={k_pb}");
        let dt = 1.0;
        let dh =
            lead_enthalpy_f64(700.0 + dt).unwrap() - lead_enthalpy_f64(700.0).unwrap();
        assert!((dh / dt - cp_pb).abs() / cp_pb < 1.0e-3);
        assert!(lead_rho_f64(590.0).is_err());
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::*;

    #[kani::proof]
    fn check_salt_and_lead_positivity() {
        let t_flibe: f64 = kani::any();
        match salt_rho_f64(SaltKind::Flibe, t_flibe) {
            Ok(v) => {
                kani::cover!(true, "FLiBe rho Ok reachable");
                assert!(v.is_finite() && v > 0.0);
            }
            Err(_) => {
                assert!(!t_flibe.is_finite() || !(732.0..=1400.0).contains(&t_flibe));
            }
        }

        let t_pb: f64 = kani::any();
        match lead_rho_f64(t_pb) {
            Ok(v) => {
                kani::cover!(true, "lead rho Ok reachable");
                assert!(v.is_finite() && v > 0.0);
            }
            Err(_) => {
                assert!(!t_pb.is_finite() || !(600.6..=1500.0).contains(&t_pb));
            }
        }

        let t_cp: f64 = kani::any();
        match lead_cp_f64(t_cp) {
            Ok(v) => {
                kani::cover!(true, "lead cp Ok reachable");
                assert!(v.is_finite() && v > 0.0);
            }
            Err(_) => {
                assert!(!t_cp.is_finite() || !(600.6..=1500.0).contains(&t_cp));
            }
        }

        let t_k: f64 = kani::any();
        match lead_k_f64(t_k) {
            Ok(v) => {
                kani::cover!(true, "lead k Ok reachable");
                assert!(v.is_finite() && v > 0.0);
            }
            Err(_) => {
                assert!(!t_k.is_finite() || !(600.6..=1500.0).contains(&t_k));
            }
        }
    }

    #[kani::proof]
    fn check_helium_and_salt_domain_clamping() {
        let t_he: f64 = kani::any();
        let p_he: f64 = kani::any();
        match helium_cp_f64(t_he, p_he) {
            Ok(v) => {
                kani::cover!(true, "helium cp Ok reachable");
                assert!(v.is_finite() && v > 0.0);
            }
            Err(_) => {
                assert!(
                    !t_he.is_finite()
                        || !(HELIUM_T_MIN_K..=HELIUM_T_MAX_K).contains(&t_he)
                        || !p_he.is_finite()
                        || !(HELIUM_P_MIN_PA..=HELIUM_P_MAX_PA).contains(&p_he)
                );
            }
        }

        let t_nz: f64 = kani::any();
        match salt_rho_f64(SaltKind::NafZrf4, t_nz) {
            Ok(v) => {
                kani::cover!(true, "NaF-ZrF4 rho Ok reachable");
                assert!(v.is_finite() && v > 0.0);
            }
            Err(_) => {
                assert!(!t_nz.is_finite() || !(773.0..=1300.0).contains(&t_nz));
            }
        }
    }
}
