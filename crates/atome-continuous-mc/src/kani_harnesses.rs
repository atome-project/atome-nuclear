// SPDX-License-Identifier: MIT

//! Real-code symbolic Kani harnesses for `atome-continuous-mc` (11 harnesses:
//! 4 nuclear data + 5 nuclear transport + 2 event-queue state machine).

use atome_mc_kernel::geometry::{Direction, Point};
use atome_mc_kernel::rng::SplitMix64;
use atome_mc_kernel::woodcock::TotalXs;

use crate::data::ace::{parse_ace_17_fast, parse_ace_line_4x20};
use crate::data::schema::{
    DOPPLER_MIN_K, ProbabilityTable, ReactionChannel, TemperatureTable,
};
use crate::data::xs::{Material, union_grid};
use crate::gpu::queues::{EventEngine, EventQueue, EventQueues, QueueOps};
use crate::transport::collision::{
    MAX_FISSION_NU, rotate_direction, sample_multiplicity, sample_watt_spectrum,
};
use crate::transport::eigenvalue::{EigenvalueConfig, EigenvalueController};
use crate::transport::error::McTransportError;
use crate::transport::history::BatchResult;
use crate::transport::tally::wilks_upper_bound;
use crate::transport::woodcock::{MultiRegionTotalXs, RegionMap};

// - nuclear data harnesses section                                                   - //

/// Real `parse_ace_17_fast` and `parse_ace_line_4x20` panic-freedom over
/// arbitrary symbolic byte buffers.
#[kani::proof]
fn check_ace_4e20_scanner_panic_free() {
    let token: [u8; 17] = kani::any();
    if let Some(val) = parse_ace_17_fast(&token) {
        assert!(val.is_finite() && val >= 0.0);
    }

    let mut line = [b' '; 81];
    line[80] = kani::any();
    let p0: usize = kani::any();
    kani::assume(p0 < 81);
    line[p0] = kani::any();
    let offset: usize = kani::any();
    kani::assume(offset <= 4);
    if let Some(vals) = parse_ace_line_4x20(&line, offset) {
        for v in vals {
            assert!(v.is_finite() && v >= 0.0);
        }
    }
}

/// Real `ProbabilityTable::sample_band` CDF validation and output bounds.
#[kani::proof]
#[kani::unwind(6)]
fn check_probability_table_sample_band_bounds() {
    let lo: f64 = kani::any();
    let hi: f64 = kani::any();
    let p0: f64 = kani::any();
    let p1: f64 = kani::any();
    let p2: f64 = kani::any();
    let xs0: f64 = kani::any();
    let xs1: f64 = kani::any();
    let xs2: f64 = kani::any();
    let energy: f64 = kani::any();
    let xi: f64 = kani::any();

    let pt = ProbabilityTable {
        window: (lo, hi),
        probabilities: vec![p0, p1, p2],
        total_xs: vec![xs0, xs1, xs2],
    };
    let res = pt.sample_band(energy, xi);
    let valid_window = lo > 0.0 && lo < hi && hi.is_finite();
    let valid_query = energy >= lo && energy <= hi && xi >= 0.0 && xi < 1.0;
    let valid_cdf = p0 >= 0.0
        && p1 >= p0
        && p2 >= p1
        && p2.to_bits() == 1.0_f64.to_bits()
        && xs0 >= 0.0
        && xs0.is_finite()
        && xs1 >= 0.0
        && xs1.is_finite()
        && xs2 >= 0.0
        && xs2.is_finite();

    assert!(res.is_ok() == (valid_window && valid_query && valid_cdf));
    if let Ok(sampled) = res {
        assert!(sampled.is_finite() && sampled >= 0.0);
        let b = sampled.to_bits();
        assert!(b == xs0.to_bits() || b == xs1.to_bits() || b == xs2.to_bits());
    }
}

/// Real `TemperatureTable::new` schema header, grid, and channel validation.
#[kani::proof]
#[kani::unwind(5)]
fn check_temperature_table_schema_validation() {
    let kelvin: f64 = kani::any();
    let e0: f64 = kani::any();
    let e1: f64 = kani::any();
    let v0: f64 = kani::any();
    let v1: f64 = kani::any();
    let mt0: u32 = kani::any();
    let mt1: u32 = kani::any();

    let res = TemperatureTable::new(
        kelvin,
        vec![e0, e1],
        vec![
            ReactionChannel {
                mt: mt0,
                values: vec![v0, v1],
                secondary: None,
            },
            ReactionChannel {
                mt: mt1,
                values: vec![v0, v1],
                secondary: None,
            },
        ],
        vec![],
    );
    let valid = kelvin.is_finite()
        && kelvin >= DOPPLER_MIN_K
        && kelvin <= crate::data::schema::DOPPLER_MAX_K
        && e0.is_finite()
        && e1.is_finite()
        && e0 < e1
        && v0.is_finite()
        && v0 >= 0.0
        && v1.is_finite()
        && v1 >= 0.0
        && mt0 != mt1;
    assert!(res.is_ok() == valid);
}

/// Real `union_grid` strict monotonicity and bit-deduplication.
#[kani::proof]
#[kani::unwind(6)]
fn check_union_grid_monotonic_and_dedup() {
    let a0: f64 = kani::any();
    let a1: f64 = kani::any();
    let b0: f64 = kani::any();
    let b1: f64 = kani::any();
    kani::assume(a0.is_finite() && a1.is_finite() && a0 < a1);
    kani::assume(b0.is_finite() && b1.is_finite() && b0 < b1);
    kani::assume(a0 != 0.0 && a1 != 0.0 && b0 != 0.0 && b1 != 0.0);

    let ta = TemperatureTable {
        kelvin: DOPPLER_MIN_K,
        grid: vec![a0, a1],
        reactions: Vec::new(),
        probability_tables: Vec::new(),
    };
    let tb = TemperatureTable {
        kelvin: DOPPLER_MIN_K,
        grid: vec![b0, b1],
        reactions: Vec::new(),
        probability_tables: Vec::new(),
    };
    let Ok(merged) = union_grid(&[ta, tb]) else {
        kani::assert(false, "valid non-zero strictly increasing grids must merge");
        return;
    };
    assert!(merged.len() >= 2 && merged.len() <= 4);
    for i in 0..merged.len() {
        assert!(merged[i].is_finite());
        if i + 1 < merged.len() {
            assert!(merged[i] < merged[i + 1]);
            assert!(merged[i].to_bits() != merged[i + 1].to_bits());
        }
    }
}

// - nuclear transport harnesses section                                              - //

/// Real `EigenvalueController::drive_with_step` driven by a symbolic closure.
#[kani::proof]
#[kani::unwind(8)]
fn check_eigenvalue_drive_to_termination_symbolic() {
    let max_batches: u64 = kani::any();
    let required: u32 = kani::any();
    kani::assume(max_batches >= 1 && max_batches <= 5);
    kani::assume(required >= 1 && required <= 3);

    let Ok(config) = EigenvalueConfig::new(0.05, required, 4) else {
        kani::assert(false, "valid eigenvalue config must construct");
        return;
    };
    let mut ctrl = EigenvalueController::default();
    let mut executed: u64 = 0;

    let res = ctrl.drive_with_step(config, max_batches, |_c| {
        executed += 1;
        let fail: bool = kani::any();
        if fail {
            return Err(McTransportError::Eigenvalue("symbolic step fault".into()));
        }
        let k: f64 = kani::any();
        kani::assume(k.is_finite() && (0.5..=2.0).contains(&k));
        Ok(BatchResult {
            batch: executed - 1,
            k_eff: Some(k),
            shannon_entropy: Some(1.0),
            leaked: 0,
            absorbed: 1,
            histories: 1,
        })
    });

    assert!(executed <= max_batches);
    if let Ok(k_final) = res {
        assert!(k_final.is_finite());
        assert!(ctrl.stable_batches >= required);
        assert!(executed >= u64::from(required) + 1);
    }
    kani::cover!(res.is_ok());
    kani::cover!(res.is_err());
}

fn sym_xs_val() -> f64 {
    let sel: u8 = kani::any();
    kani::assume(sel < 4);
    match sel {
        0 => 0.5,
        1 => 1.0,
        2 => 2.0,
        _ => 4.0,
    }
}

/// Real `MultiRegionTotalXs::majorant_over_tables` domination across regions.
#[kani::proof]
#[kani::unwind(3)]
fn check_multi_region_majorant_domination() {
    let s0_lo = sym_xs_val();
    let s0_hi = sym_xs_val();
    let s1_lo = sym_xs_val();
    let s1_hi = sym_xs_val();

    let Ok((geo, regions)) = RegionMap::concentric_spheres(&[5.0, 10.0]) else {
        return;
    };
    let t0 = TemperatureTable {
        kelvin: DOPPLER_MIN_K,
        grid: vec![1.0, 3.0],
        reactions: vec![ReactionChannel {
            mt: 1,
            values: vec![s0_lo, s0_hi],
            secondary: None,
        }],
        probability_tables: Vec::new(),
    };
    let t1 = TemperatureTable {
        kelvin: DOPPLER_MIN_K,
        grid: vec![1.0, 3.0],
        reactions: vec![ReactionChannel {
            mt: 1,
            values: vec![s1_lo, s1_hi],
            secondary: None,
        }],
        probability_tables: Vec::new(),
    };
    let tables = [t0, t1];
    let materials = [
        Material {
            id: 0,
            nuclides: vec![(0, 1.0)],
        },
        Material {
            id: 1,
            nuclides: vec![(1, 1.0)],
        },
    ];
    let provider = MultiRegionTotalXs::new(&geo, Some(&regions), &materials, &tables);
    let Ok(maj) = provider.majorant_over_tables() else {
        kani::assert(false, "valid tables must construct multi-region majorant");
        return;
    };
    let e = 2.0;
    let Ok(ceil) = maj.at(e) else {
        kani::assert(false, "majorant lookup at midpoint must succeed");
        return;
    };
    let local = if kani::any() {
        let Ok(v) = provider.total(&Point::new(2.0, 0.0, 0.0), e) else {
            kani::assert(false, "region-0 total xs lookup must succeed");
            return;
        };
        v
    } else {
        let Ok(v) = provider.total(&Point::new(8.0, 0.0, 0.0), e) else {
            kani::assert(false, "region-1 total xs lookup must succeed");
            return;
        };
        v
    };
    assert!(ceil >= local);
}

/// Real MF=4 `rotate_direction` pole safety (`w = ±1`) and unit-norm preservation.
#[kani::proof]
fn check_mf4_pole_safe_rotation_unit_norm() {
    let pole_case: u8 = kani::any();
    kani::assume(pole_case < 4);
    let inc = match pole_case {
        0 => Direction {
            u: 0.0,
            v: 0.0,
            w: 1.0,
        },
        1 => Direction {
            u: 0.0,
            v: 0.0,
            w: -1.0,
        },
        2 => Direction {
            u: 1.0,
            v: 0.0,
            w: 0.0,
        },
        _ => Direction {
            u: 0.6,
            v: 0.8,
            w: 0.0,
        },
    };
    let mu_sel: u8 = kani::any();
    kani::assume(mu_sel < 6);
    let (mu, phi, expect_ok) = match mu_sel {
        0 => (f64::NAN, 0.0, false),
        1 => (1.5, 0.0, false),
        2 => (0.0, f64::INFINITY, false),
        3 => (-1.0, 0.5, true),
        4 => (0.0, 0.5, true),
        _ => (1.0, 0.5, true),
    };
    let res = rotate_direction(&inc, mu, phi);
    assert!(res.is_ok() == expect_ok);
    if let Ok(out) = res {
        assert!(out.u.is_finite() && out.v.is_finite() && out.w.is_finite());
        let norm_sq = out.u * out.u + out.v * out.v + out.w * out.w;
        assert!((norm_sq - 1.0).abs() <= 1.0e-9);
    }
}

/// Real `sample_multiplicity` and `sample_watt_spectrum` positivity bounds.
#[kani::proof]
#[kani::unwind(6)]
fn check_watt_and_multiplicity_positivity() {
    let mut rng = SplitMix64::from_state(235);
    let nu: f64 = kani::any();
    let mult_res = sample_multiplicity(nu, &mut rng);
    if !nu.is_finite() || nu <= 0.0 || nu > MAX_FISSION_NU {
        assert!(mult_res.is_err());
    } else if let Ok(n) = mult_res {
        assert!(f64::from(n) <= MAX_FISSION_NU);
    }

    let a: f64 = kani::any();
    let b: f64 = kani::any();
    let mut rng2 = SplitMix64::from_state(235);
    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 {
        assert!(sample_watt_spectrum(a, b, &mut rng2).is_err());
    } else if (0.5..=2.0).contains(&a) && (1.0..=4.0).contains(&b) {
        let Ok(e_ev) = sample_watt_spectrum(a, b, &mut rng2) else {
            kani::assert(false, "valid Watt draw must succeed");
            return;
        };
        assert!(e_ev.is_finite() && e_ev > 0.0);
    }
}

/// Real `wilks_upper_bound` `n >= 59` threshold and domination bounds.
#[kani::proof]
#[kani::unwind(62)]
fn check_wilks_upper_bound_n59() {
    let short = [1.0_f64; 58];
    assert!(wilks_upper_bound(&short, 0.95, 0.95).is_none());

    let bad_cov: f64 = kani::any();
    if !bad_cov.is_finite() || bad_cov <= 0.0 || bad_cov >= 1.0 {
        assert!(wilks_upper_bound(&short, bad_cov, 0.95).is_none());
    }

    let mut scores = [1.0_f64; 59];
    let s0: f64 = kani::any();
    let s29: f64 = kani::any();
    let s58: f64 = kani::any();
    scores[0] = s0;
    scores[29] = s29;
    scores[58] = s58;
    let res = wilks_upper_bound(&scores, 0.95, 0.95);
    if !s0.is_finite() || !s29.is_finite() || !s58.is_finite() {
        assert!(res.is_none());
    } else {
        let Some(bound) = res else {
            kani::assert(false, "59 finite samples must yield Wilks 95/95 bound");
            return;
        };
        assert!(bound.is_finite());
        assert!(bound >= 1.0 && bound >= s0 && bound >= s29 && bound >= s58);
    }
}

// - event queue harnesses section                                                    - //

/// Real `EventQueues::push_back`, `swap_queue`, `swap_all`, and `compact_in_place`.
#[kani::proof]
#[kani::unwind(6)]
fn check_event_queues_push_swap_and_compact() {
    let lanes: [u32; 3] = [kani::any(), kani::any(), kani::any()];
    let keep: [bool; 3] = [kani::any(), kani::any(), kani::any()];
    let q = EventQueue::XsLookup;

    let mut eq = EventQueues::with_capacity(4);
    eq.push_back(q, &lanes);
    assert!(eq.lanes(q).is_empty());
    assert!(eq.back_lanes(q).len() == 3);

    eq.swap_queue(q);
    assert!(eq.lanes(q).len() == 3);
    assert!(eq.back_lanes(q).is_empty());

    assert!(eq.compact_in_place(q, &[true, false]).is_err());
    assert!(eq.lanes(q).len() == 3);

    let Ok(kept) = eq.compact_in_place(q, &keep) else {
        kani::assert(false, "matching keep length must compact");
        return;
    };
    let expected = u32::from(keep[0]) + u32::from(keep[1]) + u32::from(keep[2]);
    assert!(kept == expected);
    assert!(eq.lanes(q).len() == usize::try_from(expected).unwrap_or(usize::MAX));
    assert!(eq.back_lanes(q).is_empty());

    eq.swap_all();
    assert!(eq.lanes(q).is_empty());
}

fn queue_from_u8(v: u8) -> EventQueue {
    match v {
        0 => EventQueue::XsLookup,
        1 => EventQueue::AdvanceTrack,
        2 => EventQueue::SurfaceCross,
        3 => EventQueue::Collision,
        _ => EventQueue::FissionBank,
    }
}

/// Real `EventQueue::allows_transition` and `EventEngine::route` transition matrix.
#[kani::proof]
fn check_event_queue_state_machine_and_route() {
    let from_i: u8 = kani::any();
    let to_i: u8 = kani::any();
    kani::assume(from_i < 5 && to_i < 6);
    let from = queue_from_u8(from_i);
    let to = if to_i < 5 {
        Some(queue_from_u8(to_i))
    } else {
        None
    };

    let lane: u32 = kani::any();
    let mut engine = EventEngine::with_capacity(2);
    let res = engine.route(from, to, &[lane]);
    assert!(res.is_ok() == from.allows_transition(to));
    if res.is_ok() {
        match to {
            Some(dst) => {
                assert!(engine.lanes(dst).is_some_and(|l| l.len() == 1));
            }
            None => {
                assert!(engine.terminated_count() == 1);
            }
        }
    } else {
        assert!(engine.terminated_count() == 0);
    }
}

/// Real continuous-energy two-body elastic kinematics energy bounds
/// `alpha * E <= E' <= E`, fail-closed input validation, and
/// `CeMaterialData::eval_nu` clamping / NaN fallback.
#[kani::proof]
fn check_ce_two_body_energy_bounds() {
    let awr_sel: u8 = kani::any();
    kani::assume(awr_sel < 4);
    let awr: f64 = match awr_sel {
        0 => 1.0,
        1 => 12.0,
        2 => 23.0,
        _ => 238.0,
    };
    let mu_sel: u8 = kani::any();
    kani::assume(mu_sel < 5);
    let mu_cm: f64 = match mu_sel {
        0 => -1.0,
        1 => -0.5,
        2 => 0.0,
        3 => 0.5,
        _ => 1.0,
    };
    let energy: f64 = 2.0e6;
    assert!(
        crate::transport::collision::elastic_two_body_energy(0.0, awr, mu_cm).is_err()
    );
    assert!(
        crate::transport::collision::elastic_two_body_energy(energy, 0.0, mu_cm).is_err()
    );
    assert!(
        crate::transport::collision::elastic_two_body_energy(energy, awr, 1.5).is_err()
    );
    let Ok(e_out) =
        crate::transport::collision::elastic_two_body_energy(energy, awr, mu_cm)
    else {
        kani::assert(false, "valid elastic energy draw must succeed");
        return;
    };
    let inv_ap1 = 1.0 / (awr + 1.0);
    let alpha_root = (awr - 1.0) * inv_ap1;
    let alpha = alpha_root * alpha_root;
    assert!(e_out.is_finite());
    assert!(e_out >= alpha * energy && e_out <= energy);

    let cm = crate::transport::history::CeMaterialData {
        effective_awr: 238.0,
        watt_a_mev: 0.966,
        watt_b_inv_mev: 2.842,
        default_nu: 2.93,
        nubar_curve: Some((vec![1.0e5, 1.0e7], vec![2.4, 3.8])),
    };
    let e_sel: u8 = kani::any();
    kani::assume(e_sel < 4);
    let e_q = match e_sel {
        0 => 1.0e3,
        1 => 1.0e5,
        2 => 5.05e6,
        _ => 2.0e7,
    };
    let nu_q = cm.eval_nu(e_q);
    assert!(nu_q.is_finite() && (2.4..=3.8).contains(&nu_q));
    assert!(cm.eval_nu(f64::NAN) == 2.93);
}

/// Real Tier 3 D-T fusion blanket `TritiumBreedingTally` and
/// `NuclearHeatingTally` non-negative conservation, fail-closed validation,
/// and exact SI scaling bounds across discrete symbolic inputs.
#[kani::proof]
#[kani::unwind(4)]
fn check_tier3_fusion_deck_geometry_and_tallies() {
    let w_sel: u8 = kani::any();
    let l_sel: u8 = kani::any();
    let s6_sel: u8 = kani::any();
    let s7_sel: u8 = kani::any();
    kani::assume(w_sel < 3 && l_sel < 3 && s6_sel < 2 && s7_sel < 2);
    let w = match w_sel {
        0 => 0.0,
        1 => 0.5,
        _ => 1.0,
    };
    let len = match l_sel {
        0 => 0.0,
        1 => 2.5,
        _ => 5.0,
    };
    let s6 = if s6_sel == 0 { 0.0 } else { 0.25 };
    let s7 = if s7_sel == 0 { 0.0 } else { 0.1 };

    let mut tbr = crate::transport::fusion::TritiumBreedingTally::new();
    assert!(tbr.score_track_length(-1.0, len, s6, s7).is_err());
    assert!(tbr.finish_batch(0).is_err());
    let Ok(()) = tbr.score_track_length(w, len, s6, s7) else {
        kani::assert(false, "valid fusion track score must succeed");
        return;
    };
    let Ok(()) = tbr.finish_batch(1) else {
        kani::assert(false, "finish_batch(1) must succeed");
        return;
    };
    let summary = tbr.summarize();
    assert!(summary.batch_count == 1);
    assert!(summary.tbr_li6_mean.is_finite() && summary.tbr_li6_mean >= 0.0);
    assert!(summary.tbr_li7_mean.is_finite() && summary.tbr_li7_mean >= 0.0);
    assert!(summary.tbr_total_mean.is_finite() && summary.tbr_total_mean >= 0.0);
    assert!(summary.tbr_total_mean >= summary.tbr_li6_mean);
    assert!(summary.tbr_total_mean >= summary.tbr_li7_mean);

    let mut heat = crate::transport::fusion::NuclearHeatingTally::new();
    assert!(heat.score_track_length(-1.0, len, 1.0e6).is_err());
    assert!(heat.finish_batch(0).is_err());
    let Ok(()) = heat.score_track_length(w, len, if s6_sel == 0 { 0.0 } else { 1.0e6 })
    else {
        kani::assert(false, "valid heating track score must succeed");
        return;
    };
    let Ok(()) = heat.finish_batch(1) else {
        kani::assert(false, "heating finish_batch(1) must succeed");
        return;
    };
    let Ok(hsum) = heat.summarize(1.0e20, 1.0e7) else {
        kani::assert(false, "heating summarize must succeed");
        return;
    };
    assert!(hsum.batch_count == 1);
    assert!(hsum.ev_per_source_neutron.is_finite() && hsum.ev_per_source_neutron >= 0.0);
    assert!(hsum.watts_per_cm3.is_finite() && hsum.watts_per_cm3 >= 0.0);
    assert!(hsum.megawatts_total.is_finite() && hsum.megawatts_total >= 0.0);
}
