// SPDX-License-Identifier: MIT

//! MC-3 integration tests: one-group infinite-medium eigenvalue power
//! iteration against the analytic `k_inf` of the toy fissile medium,
//! bit determinism, and fail-closed behavior (non-convergence, empty
//! production bank).

use atome_continuous_mc::data::toy;
use atome_continuous_mc::transport::eigenvalue::{
    Eigenvalue, EigenvalueConfig, EigenvalueContext, EigenvalueController, FissionModel,
};
use atome_continuous_mc::transport::error::McTransportError;
use atome_continuous_mc::transport::history::{RunConfig, TransportContext};
use atome_continuous_mc::transport::source::SourceDist;
use atome_mc_kernel::count_to_f64;
use atome_mc_kernel::geometry::{Geometry, Point};

// - constants and helpers section                                                    - //

/// Sphere radius for the infinite-medium approximation:
/// `Sigma_t * R = 0.02 * 5000 = 100` mean free paths, so the leakage
/// bias is ~`exp(-100)` — negligible against the statistical sigma.
const SPHERE_RADIUS: f64 = 5_000.0;

/// Fixed master seed (deterministic replay).
const SEED: u64 = 0x5EED_1234;

fn infinite_medium_ctx(
    histories_per_batch: u64,
) -> Result<TransportContext, McTransportError> {
    Ok(TransportContext {
        geometry: Geometry::sphere(SPHERE_RADIUS)
            .map_err(|err| McTransportError::History(format!("geometry: {err}")))?,
        materials: vec![toy::fissile_material()],
        tables: vec![
            toy::fissile_table()
                .map_err(|err| McTransportError::History(format!("table: {err}")))?,
        ],
        source: SourceDist::Point {
            position: Point::new(0.0, 0.0, 0.0),
            energy: toy::TOY_SOURCE_ENERGY,
        },
        config: RunConfig {
            inactive_batches: 0,
            active_batches: 0,
            histories_per_batch,
            seed: SEED,
        },
    })
}

fn eigen_ctx<'a>(
    transport: &'a TransportContext,
    fission: &'a FissionModel,
    config: EigenvalueConfig,
) -> EigenvalueContext<'a> {
    EigenvalueContext {
        transport,
        fission,
        config,
    }
}

/// Mean and sample standard deviation of the batch k history
/// (two-pass). Returns `(NaN, NaN)` for fewer than two batches.
fn k_statistics(history: &[f64]) -> (f64, f64) {
    let n = count_to_f64(u64::try_from(history.len()).unwrap_or(u64::MAX));
    if n < 2.0 {
        return (f64::NAN, f64::NAN);
    }
    let mean = history.iter().sum::<f64>() / n;
    let var = history.iter().map(|k| (k - mean) * (k - mean)).sum::<f64>() / (n - 1.0);
    (mean, var.sqrt())
}

// - tests section                                                                    - //

#[test]
fn infinite_medium_k_inf_matches_analytic() -> Result<(), McTransportError> {
    let transport = infinite_medium_ctx(10_000)?;
    let fission = FissionModel::new(toy::TOY_FISSILE_NU, toy::TOY_SOURCE_ENERGY)?;
    let config = EigenvalueConfig::new(0.02, 3, 4)?;
    let ctx = eigen_ctx(&transport, &fission, config);
    let mut controller = EigenvalueController::default();
    let k_final = controller.drive_to_termination(&ctx, 60)?;

    // The returned k is the last batch estimate.
    let last = controller.k_history.last().copied().unwrap_or(f64::NAN);
    assert_eq!(k_final.to_bits(), last.to_bits());

    // Batch statistics over the k history: the mean agrees with the
    // analytic k_inf = nu * Sigma_f / Sigma_a = 1.875 within five
    // sigma of the mean.
    let (mean, sd) = k_statistics(&controller.k_history);
    let n = count_to_f64(u64::try_from(controller.k_history.len()).unwrap_or(u64::MAX));
    let sigma_mean = sd / n.sqrt();
    assert!(
        (mean - toy::TOY_K_INF).abs() <= 5.0 * sigma_mean,
        "k mean {mean} vs analytic {} (5 sigma {sigma_mean})",
        toy::TOY_K_INF
    );
    // Every batch k is positive; entropy is a finite non-negative
    // diagnostic; convergence fired within the batch budget.
    for k in &controller.k_history {
        assert!(*k > 0.0);
    }
    for h in &controller.entropy_history {
        assert!(h.is_finite() && *h >= 0.0);
    }
    assert!(controller.batch <= 60);
    assert!(controller.stable_batches >= config.stable_batches_required());
    Ok(())
}

#[test]
fn eigenvalue_run_is_bit_deterministic() -> Result<(), McTransportError> {
    let transport = infinite_medium_ctx(2_000)?;
    let fission = FissionModel::new(toy::TOY_FISSILE_NU, toy::TOY_SOURCE_ENERGY)?;
    let config = EigenvalueConfig::new(0.05, 2, 4)?;
    let ctx = eigen_ctx(&transport, &fission, config);
    let mut first = EigenvalueController::default();
    first.drive_to_termination(&ctx, 30)?;
    let mut second = EigenvalueController::default();
    second.drive_to_termination(&ctx, 30)?;
    assert_eq!(first.k_history.len(), second.k_history.len());
    for (a, b) in first.k_history.iter().zip(&second.k_history) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert_eq!(first.bank, second.bank);
    Ok(())
}

#[test]
fn non_convergence_fails_closed() -> Result<(), McTransportError> {
    let transport = infinite_medium_ctx(500)?;
    let fission = FissionModel::new(toy::TOY_FISSILE_NU, toy::TOY_SOURCE_ENERGY)?;
    // One batch cannot satisfy any stable-batch rule (the first batch
    // has no predecessor), so a one-batch budget always fails closed.
    let config = EigenvalueConfig::new(0.02, 1, 4)?;
    let ctx = eigen_ctx(&transport, &fission, config);
    let mut controller = EigenvalueController::default();
    assert!(controller.drive_to_termination(&ctx, 1).is_err());
    Ok(())
}

#[test]
fn empty_production_bank_fails_closed() -> Result<(), McTransportError> {
    // Capture-only medium (no MT 18): no fission secondaries can be
    // produced, so the first batch fails closed.
    let mut transport = infinite_medium_ctx(100)?;
    transport.tables = vec![
        toy::absorber_table()
            .map_err(|err| McTransportError::History(format!("table: {err}")))?,
    ];
    transport.materials = vec![toy::slab_material()];
    let fission = FissionModel::new(toy::TOY_FISSILE_NU, toy::TOY_SOURCE_ENERGY)?;
    let config = EigenvalueConfig::new(0.02, 1, 4)?;
    let ctx = eigen_ctx(&transport, &fission, config);
    let mut controller = EigenvalueController::default();
    assert!(controller.step(&ctx).is_err());
    Ok(())
}
