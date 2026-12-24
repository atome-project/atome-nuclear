// SPDX-License-Identifier: MIT

//! Zero-dependency deterministic `SplitMix64` property tests for `atome-nuclear-kernel`.
//!
//! Exercises `zai`, `bateman`, `axial`, `damping`, `pcqm_ctrl`, and `stall` across
//! `2,000` deterministic randomized trials per property.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::float_cmp,
    reason = "property tests assert exact power-of-two ladder values and invariants"
)]

use atome_nuclear_kernel::axial::{AXIAL_MAX_LAYERS, axial_zone_layers};
use atome_nuclear_kernel::bateman::clamp_nuclide_densities_f64;
use atome_nuclear_kernel::damping::{
    DAMPING_MAX_LEVEL, damping_accepts_convergence, damping_level_next, damping_omega,
};
use atome_nuclear_kernel::pcqm_ctrl::{bdf2_coeffs_f64, pcqm_accept_next_dt_f64};
use atome_nuclear_kernel::stall::{
    no_progress, picard_round_off_floor, picard_stop_below, progress_best_cycle,
};
use atome_nuclear_kernel::zai::{
    MAX_PHYSICAL_ZAI, is_lfp_zai, zai_decode_checked, zai_encode_checked,
};

// - helpers section                                                                  - //

/// Deterministic `SplitMix64` PRNG (zero external dependencies).
struct Rng(u64);

impl Rng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, upper: usize) -> usize {
        assert!(upper > 0);
        let u = u64::try_from(upper).expect("upper fits u64");
        usize::try_from(self.next_u64() % u).expect("mod fits usize")
    }

    fn next_u32(&mut self, upper: u32) -> u32 {
        assert!(upper > 0);
        u32::try_from(self.next_u64() % u64::from(upper)).expect("mod fits u32")
    }

    #[allow(
        clippy::cast_precision_loss,
        clippy::as_conversions,
        reason = "53-bit shift produces uniform f64 in [0, 1)"
    )]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1_u64 << 53) as f64)
    }

    fn next_range_f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[test]
fn prop_zai_roundtrip_and_lfp_disjoint_2000_trials() {
    let mut rng = Rng::new(0xA70E_B10C_0002_0001);
    for trial in 0..2_000_usize {
        let z = rng.next_u32(119);
        let a = rng.next_u32(301);
        let m = rng.next_u32(10);
        let key = zai_encode_checked(z, a, m).expect("valid (Z, A, M) encodes");
        assert!(key <= MAX_PHYSICAL_ZAI, "trial {trial}: key above max");
        assert!(
            !is_lfp_zai(key),
            "trial {trial}: physical key collided w/ LFP"
        );
        assert_eq!(
            zai_decode_checked(key),
            Some((z, a, m)),
            "trial {trial}: decode roundtrip mismatch"
        );
    }
    assert_eq!(zai_encode_checked(119, 250, 0), None);
    assert_eq!(zai_encode_checked(92, 301, 0), None);
    assert_eq!(zai_encode_checked(92, 238, 10), None);
}

#[test]
fn prop_bateman_clamp_conservation_and_idempotence_2000_trials() {
    let mut rng = Rng::new(0xA70E_B10C_0002_0002);
    for trial in 0..2_000_usize {
        let n = 1 + rng.next_usize(32);
        let mut raw: Vec<f64> = (0..n).map(|_| rng.next_range_f64(-10.0, 10.0)).collect();
        let raw_sum: f64 = raw.iter().sum();
        let summary = clamp_nuclide_densities_f64(&mut raw).expect("finite inputs");
        assert!(
            raw.iter().all(|&x| x >= 0.0),
            "trial {trial}: negative left"
        );
        let clamped_sum: f64 = raw.iter().sum();
        assert!(
            ((clamped_sum - summary.total_clamped_density) - raw_sum).abs() < 1.0e-10,
            "trial {trial}: conservation error"
        );
        // Second clamping pass must be strictly idempotent with zero loss.
        let second = clamp_nuclide_densities_f64(&mut raw).expect("idempotent pass");
        assert_eq!(second.clamped_count, 0, "trial {trial}: not idempotent");
        assert_eq!(second.total_clamped_density, 0.0);
    }
}

#[test]
fn prop_axial_zone_layers_exact_and_proportional_2000_trials() {
    let mut rng = Rng::new(0xA70E_B10C_0002_0003);
    for trial in 0..2_000_usize {
        let n = 5 + rng.next_usize(AXIAL_MAX_LAYERS - 4);
        let (a, b, c, d, e) = axial_zone_layers(n).expect("valid layer count");
        assert_eq!(a + b + c + d + e, n, "trial {trial}: sum != n");
        assert!(a >= 1 && b >= 1 && c >= 1 && a == e && b == d);
        assert!(n - 5 <= 10 * a && 10 * a <= n + 5);
        assert!(3 * n - 15 <= 20 * b && 20 * b <= 3 * n + 5);
        assert!(n < 15 || n - 15 <= 2 * c);
        assert!(2 * c <= n + 15);
    }
    for k in 1..=50_usize {
        assert_eq!(
            axial_zone_layers(20 * k),
            Some((2 * k, 3 * k, 10 * k, 3 * k, 2 * k))
        );
    }
    assert_eq!(axial_zone_layers(4), None);
    assert_eq!(axial_zone_layers(AXIAL_MAX_LAYERS + 1), None);
}

#[test]
fn prop_damping_ladder_and_calm_restoration_2000_trials() {
    let mut rng = Rng::new(0xA70E_B10C_0002_0004);
    let mut level = 0_u8;
    for trial in 0..2_000_usize {
        let spike = (rng.next_u64() & 1) == 1;
        let w = damping_omega(level);
        let next = damping_level_next(level, spike);
        assert!(next <= DAMPING_MAX_LEVEL, "trial {trial}: overflow level");
        let expected_w = if spike {
            (w * 0.5).max(0.125)
        } else {
            (w * 2.0).min(1.0)
        };
        assert_eq!(damping_omega(next).to_bits(), expected_w.to_bits());
        assert_eq!(
            damping_accepts_convergence(next),
            damping_omega(next) == 1.0
        );
        // From any reachable level, three consecutive calm cycles restore level 0.
        let restored = damping_level_next(
            damping_level_next(damping_level_next(next, false), false),
            false,
        );
        assert_eq!(
            restored, 0,
            "trial {trial}: 3 calm cycles did not restore 0"
        );
        level = next;
    }
}

#[test]
fn prop_pcqm_bdf2_consistency_and_quadratic_exactness_2000_trials() {
    let mut rng = Rng::new(0xA70E_B10C_0002_0005);
    for trial in 0..2_000_usize {
        let dt_prev = rng.next_range_f64(0.1, 10.0);
        let ratio = rng.next_range_f64(0.05, 2.0);
        let dt_n = ratio * dt_prev;
        let (a0, a1, a2) = bdf2_coeffs_f64(dt_n, dt_prev).expect("valid ratio <= 2");
        assert!(a0 > 1.0 && a1 < -1.0 && a2 > 0.0);
        assert!(
            (a0 + a1 + a2).abs() < 1.0e-13,
            "trial {trial}: consistency sum != 0"
        );
        let t_n = rng.next_range_f64(-5.0, 5.0);
        let c0 = rng.next_range_f64(-3.0, 3.0);
        let c1 = rng.next_range_f64(-3.0, 3.0);
        let c2 = rng.next_range_f64(-3.0, 3.0);
        let y = |t: f64| c0 + c1 * t + c2 * t * t;
        let dy_num = (a0 * y(t_n + dt_n) + a1 * y(t_n) + a2 * y(t_n - dt_prev)) / dt_n;
        let dy_exact = c1 + 2.0 * c2 * (t_n + dt_n);
        assert!(
            (dy_num - dy_exact).abs() < 1.0e-10,
            "trial {trial}: BDF-2 quadratic error {}",
            (dy_num - dy_exact).abs()
        );

        let dt_min = rng.next_range_f64(0.01, 1.0);
        let dt_max = dt_min + rng.next_range_f64(0.0, 20.0);
        let eta_psi = rng.next_range_f64(0.0, 0.5);
        let eta_tol = rng.next_range_f64(1.0e-6, 0.1);
        let next = pcqm_accept_next_dt_f64(dt_n, dt_min, dt_max, eta_psi, eta_tol)
            .expect("valid accept step inputs");
        assert!(next >= dt_min && next <= dt_max && next > 0.0);
    }
}

#[test]
fn prop_stall_latency_and_picard_floor_2000_trials() {
    let mut rng = Rng::new(0xA70E_B10C_0002_0006);
    for trial in 0..2_000_usize {
        let best = rng.next_usize(1_000);
        let cycle = best + rng.next_usize(100);
        let window = 1 + rng.next_usize(40);
        let renewed = (rng.next_u64() & 1) == 1;
        let nb = progress_best_cycle(best, cycle, renewed);
        assert!(nb <= cycle, "trial {trial}: best exceeded cycle");
        assert_eq!(no_progress(cycle, best, window), cycle >= best + window);

        let n_shells = 1 + rng.next_usize(4_096);
        let t_max = rng.next_range_f64(300.0, 4_000.0);
        let floor = picard_round_off_floor(n_shells, t_max);
        assert!(floor.is_finite() && floor >= 0.0);
        let tol = rng.next_range_f64(1.0e-12, 1.0e-8);
        let md_lo = rng.next_range_f64(0.0, tol * 0.99);
        assert!(picard_stop_below(md_lo, f64::INFINITY, tol, floor));
        let md_hi = tol.max(floor) * rng.next_range_f64(1.01, 2.0);
        assert!(!picard_stop_below(md_hi, md_hi * 0.5, tol, floor));
        assert!(!picard_stop_below(f64::NAN, f64::INFINITY, tol, floor));
    }
}
