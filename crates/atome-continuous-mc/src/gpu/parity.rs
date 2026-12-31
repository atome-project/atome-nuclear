// SPDX-License-Identifier: MIT

//! # Parity — CPU↔GPU bitwise parity harness (blocking gate)
//!
//! Strict zero-tolerance bitwise parity verification comparing a reference
//! transport runner against an event-based GPU-emulation (or live GPU)
//! runner on identical fixed seeds.
//!
//! ## Contract
//!
//! - Both closures are called **exactly once** with the same [`ParityConfig`].
//! - Counts (`histories`, `leaked`, `absorbed`) compare identically.
//! - Floating-point outputs (`leakage_fraction`, tally `mean`, `rel_err`,
//!   and optional `wilks_95_95`) compare via [`f64::to_bits`] — zero
//!   numerical tolerance.
//! - Tally count, order, [`TallyId`], and [`EstimatorKind`] must match.
//! - [`compare_banks_bitwise`] additionally verifies exact bitwise equality
//!   across every active lane and all 13 `SoA` fields of [`ParticleBank`].

use crate::transport::error::McTransportError;
use crate::transport::history::FixedSourceSummary;
use atome_mc_kernel::error::McError;
use atome_mc_kernel::estimator::{EstimatorKind, TallyId};

use atome_mc_cuda::bank::{BankOps, ParticleBank};

// - types section                                                                    - //

/// One backend invocation used by the parity harness.
pub type RunFn<'a> =
    dyn FnMut(&ParityConfig) -> Result<FixedSourceSummary, McTransportError> + 'a;

// - structures section                                                               - //

/// Bit-level details of the first mismatching tally record.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TallyMismatch {
    /// Tally identifier (or expected identifier for a missing record).
    pub id: TallyId,
    /// Estimator kind; equal ids with different kinds never compare equal.
    pub kind: EstimatorKind,
    /// CPU mean bits.
    pub cpu_mean_bits: u64,
    /// GPU/emulation mean bits.
    pub gpu_mean_bits: u64,
    /// CPU relative-error bits.
    pub cpu_rel_err_bits: u64,
    /// GPU/emulation relative-error bits.
    pub gpu_rel_err_bits: u64,
    /// CPU optional Wilks bits.
    pub cpu_wilks_bits: Option<u64>,
    /// GPU/emulation optional Wilks bits.
    pub gpu_wilks_bits: Option<u64>,
}

/// Result of a CPU↔GPU bitwise parity comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParityReport {
    /// Number of histories requested on each side.
    pub histories: u64,
    /// Tally records inspected, including missing records.
    pub tallies_compared: u64,
    /// Mismatching summary/tally groups (must be zero to pass).
    pub mismatches: u64,
    /// Whether counts, outcomes, leakage, or tally layout differed.
    pub summary_mismatch: bool,
    /// First mismatching tally id/kind and bit patterns, if any.
    pub first_mismatch: Option<TallyMismatch>,
}

impl ParityReport {
    /// Returns `true` when every summary field and tally record matched
    /// bit-for-bit.
    #[must_use]
    pub const fn passed(&self) -> bool {
        self.mismatches == 0 && !self.summary_mismatch && self.first_mismatch.is_none()
    }

    /// Blocking gate helper: converts any mismatch into an [`McError::Estimator`]
    /// carrying diagnostic context.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Estimator`] when [`Self::passed`] is `false`.
    pub fn require_pass(&self) -> Result<(), McError> {
        if self.passed() {
            return Ok(());
        }
        Err(McError::Estimator(format!(
            "bitwise parity failed: {} mismatch(es), summary_mismatch={}, \
             first_mismatch={:?}",
            self.mismatches, self.summary_mismatch, self.first_mismatch
        )))
    }
}

/// Parity harness configuration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParityConfig {
    /// Master seed (counter-based stream derivation).
    pub seed: u64,
    /// Histories per comparison run.
    pub histories: u64,
}

/// Bit-level details of the first mismatching lane field between two
/// [`ParticleBank`] instances.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BankMismatch {
    /// Active lane index where divergence was detected.
    pub lane: u32,
    /// Name of the diverging `SoA` lane field.
    pub field: &'static str,
    /// CPU reference bit pattern.
    pub cpu_bits: u64,
    /// GPU/emulation bit pattern.
    pub gpu_bits: u64,
}

/// Result of a bitwise [`ParticleBank`] state comparison.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BankParityReport {
    /// Number of lanes compared (`max(cpu.len(), gpu.len())`).
    pub lanes_compared: u32,
    /// Total mismatching lanes (plus one when active lengths differ).
    pub mismatches: u64,
    /// Whether active lengths differed.
    pub length_mismatch: bool,
    /// First mismatching lane and field bits, if any.
    pub first_mismatch: Option<BankMismatch>,
}

impl BankParityReport {
    /// Returns `true` when both banks have identical active length and
    /// bit-identical contents across all 13 `SoA` lanes.
    #[must_use]
    pub const fn passed(&self) -> bool {
        self.mismatches == 0 && !self.length_mismatch && self.first_mismatch.is_none()
    }
}

// - traits section                                                                   - //

/// CPU↔GPU bitwise parity comparison contract.
pub trait ParityHarness {
    /// Runs identical fixed-seed workloads and compares all summary
    /// values bitwise.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Estimator`] when `config.histories == 0` or
    /// either side fails to complete the workload.
    fn compare(
        &self,
        cpu: &mut RunFn<'_>,
        gpu: &mut RunFn<'_>,
        config: &ParityConfig,
    ) -> Result<ParityReport, McError>;
}

/// Blocking zero-tolerance bitwise parity harness.
///
/// ```
/// use atome_continuous_mc::gpu::parity::{
///     BitwiseParityHarness, ParityConfig, ParityHarness,
/// };
/// use atome_mc_kernel::error::McError;
/// use atome_continuous_mc::transport::history::FixedSourceSummary;
///
/// # fn main() -> Result<(), McError> {
/// let harness = BitwiseParityHarness;
/// let cfg = ParityConfig { seed: 42, histories: 16 };
/// let mut cpu = |c: &ParityConfig| {
///     Ok(FixedSourceSummary {
///         histories: c.histories,
///         leaked: 4,
///         absorbed: 12,
///         leakage_fraction: 0.25,
///         tallies: Vec::new(),
///     })
/// };
/// let mut gpu = cpu;
/// let report = harness.compare(&mut cpu, &mut gpu, &cfg)?;
/// report.require_pass()?;
/// assert_eq!(report.mismatches, 0);
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, Default)]
pub struct BitwiseParityHarness;

// - implementations section                                                          - //

impl ParityHarness for BitwiseParityHarness {
    fn compare(
        &self,
        cpu: &mut RunFn<'_>,
        gpu: &mut RunFn<'_>,
        config: &ParityConfig,
    ) -> Result<ParityReport, McError> {
        if config.histories == 0 {
            return Err(McError::Estimator(
                "parity comparison requires positive histories".into(),
            ));
        }

        let cpu_sum = cpu(config)
            .map_err(|err| McError::Estimator(format!("cpu runner failed: {err}")))?;
        let gpu_sum = gpu(config)
            .map_err(|err| McError::Estimator(format!("gpu runner failed: {err}")))?;

        let mut summary_mismatch = cpu_sum.histories != gpu_sum.histories
            || cpu_sum.leaked != gpu_sum.leaked
            || cpu_sum.absorbed != gpu_sum.absorbed
            || cpu_sum.leakage_fraction.to_bits() != gpu_sum.leakage_fraction.to_bits()
            || cpu_sum.tallies.len() != gpu_sum.tallies.len();

        let max_tallies = cpu_sum.tallies.len().max(gpu_sum.tallies.len());
        let tallies_compared = u64::try_from(max_tallies)
            .map_err(|_| McError::Estimator("tally count overflows u64".into()))?;
        let mut tally_mismatches = 0_u64;
        let mut first_mismatch: Option<TallyMismatch> = None;

        for idx in 0..max_tallies {
            match (cpu_sum.tallies.get(idx), gpu_sum.tallies.get(idx)) {
                (Some(c), Some(g)) => {
                    let layout_diff = c.id != g.id || c.kind != g.kind;
                    let c_wilks = c.wilks_95_95.map(f64::to_bits);
                    let g_wilks = g.wilks_95_95.map(f64::to_bits);
                    let value_diff = c.mean.to_bits() != g.mean.to_bits()
                        || c.rel_err.to_bits() != g.rel_err.to_bits()
                        || c_wilks != g_wilks;
                    if layout_diff {
                        summary_mismatch = true;
                    }
                    if layout_diff || value_diff {
                        tally_mismatches = tally_mismatches.saturating_add(1);
                        if first_mismatch.is_none() {
                            first_mismatch = Some(TallyMismatch {
                                id: c.id.clone(),
                                kind: c.kind,
                                cpu_mean_bits: c.mean.to_bits(),
                                gpu_mean_bits: g.mean.to_bits(),
                                cpu_rel_err_bits: c.rel_err.to_bits(),
                                gpu_rel_err_bits: g.rel_err.to_bits(),
                                cpu_wilks_bits: c_wilks,
                                gpu_wilks_bits: g_wilks,
                            });
                        }
                    }
                }
                (Some(c), None) => {
                    summary_mismatch = true;
                    tally_mismatches = tally_mismatches.saturating_add(1);
                    if first_mismatch.is_none() {
                        first_mismatch = Some(TallyMismatch {
                            id: c.id.clone(),
                            kind: c.kind,
                            cpu_mean_bits: c.mean.to_bits(),
                            gpu_mean_bits: 0,
                            cpu_rel_err_bits: c.rel_err.to_bits(),
                            gpu_rel_err_bits: 0,
                            cpu_wilks_bits: c.wilks_95_95.map(f64::to_bits),
                            gpu_wilks_bits: None,
                        });
                    }
                }
                (None, Some(g)) => {
                    summary_mismatch = true;
                    tally_mismatches = tally_mismatches.saturating_add(1);
                    if first_mismatch.is_none() {
                        first_mismatch = Some(TallyMismatch {
                            id: g.id.clone(),
                            kind: g.kind,
                            cpu_mean_bits: 0,
                            gpu_mean_bits: g.mean.to_bits(),
                            cpu_rel_err_bits: 0,
                            gpu_rel_err_bits: g.rel_err.to_bits(),
                            cpu_wilks_bits: None,
                            gpu_wilks_bits: g.wilks_95_95.map(f64::to_bits),
                        });
                    }
                }
                (None, None) => {}
            }
        }

        let mismatches = tally_mismatches.saturating_add(u64::from(summary_mismatch));
        Ok(ParityReport {
            histories: config.histories,
            tallies_compared,
            mismatches,
            summary_mismatch,
            first_mismatch,
        })
    }
}

/// Compares two [`ParticleBank`] snapshots bit-for-bit across all 13 `SoA`
/// lanes (`f64::to_bits` on floating lanes, exact equality on integer lanes).
#[must_use]
pub fn compare_banks_bitwise(cpu: &ParticleBank, gpu: &ParticleBank) -> BankParityReport {
    let length_mismatch = cpu.len() != gpu.len();
    let lanes_compared = cpu.len().max(gpu.len());
    let shared = cpu.len().min(gpu.len());
    let mut lane_mismatches = 0_u64;
    let mut first_mismatch: Option<BankMismatch> = None;

    for lane in 0..shared {
        let mismatch = match (cpu.get(lane), gpu.get(lane)) {
            (Some(c), Some(g)) => first_particle_field_diff(lane, &c, &g),
            _ => Some(BankMismatch {
                lane,
                field: "missing_lane",
                cpu_bits: 0,
                gpu_bits: 0,
            }),
        };
        if let Some(m) = mismatch {
            lane_mismatches = lane_mismatches.saturating_add(1);
            if first_mismatch.is_none() {
                first_mismatch = Some(m);
            }
        }
    }

    let extra_lanes = u64::from(lanes_compared.saturating_sub(shared));
    let mismatches = lane_mismatches
        .saturating_add(extra_lanes)
        .saturating_add(u64::from(length_mismatch));
    BankParityReport {
        lanes_compared,
        mismatches,
        length_mismatch,
        first_mismatch,
    }
}

fn first_particle_field_diff(
    lane: u32,
    c: &atome_mc_cuda::bank::Particle,
    g: &atome_mc_cuda::bank::Particle,
) -> Option<BankMismatch> {
    let checks: [(&'static str, u64, u64); 13] = [
        ("x", c.position.x.to_bits(), g.position.x.to_bits()),
        ("y", c.position.y.to_bits(), g.position.y.to_bits()),
        ("z", c.position.z.to_bits(), g.position.z.to_bits()),
        ("u", c.direction.u.to_bits(), g.direction.u.to_bits()),
        ("v", c.direction.v.to_bits(), g.direction.v.to_bits()),
        ("w", c.direction.w.to_bits(), g.direction.w.to_bits()),
        ("energy", c.energy.to_bits(), g.energy.to_bits()),
        ("weight", c.weight.to_bits(), g.weight.to_bits()),
        ("material", u64::from(c.material), u64::from(g.material)),
        ("cell", u64::from(c.cell), u64::from(g.cell)),
        ("rng_base", c.rng_base, g.rng_base),
        ("rng_stride", c.rng_stride, g.rng_stride),
        ("rng_ctr", c.rng_ctr, g.rng_ctr),
    ];
    for (field, cb, gb) in checks {
        if cb != gb {
            return Some(BankMismatch {
                lane,
                field,
                cpu_bits: cb,
                gpu_bits: gb,
            });
        }
    }
    None
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::toy;
    use crate::gpu::queues::{
        CanonicalCpuReference, DispatchOrder, EventEngine, EventRunOptions,
    };
    use crate::transport::history::{CpuTransport, RunConfig, TransportContext};
    use crate::transport::source::SourceDist;
    use crate::transport::tally::TallyRequest;
    use atome_mc_kernel::geometry::{Direction, Geometry, Point};

    fn absorber_context(seed: u64, histories: u64) -> Result<TransportContext, McError> {
        let dir = Direction::new(1.0, 0.0, 0.0)?;
        let table = toy::absorber_table()
            .map_err(|err| McError::Estimator(format!("toy table: {err}")))?;
        Ok(TransportContext {
            geometry: Geometry::slab_x(toy::TOY_SLAB_THICKNESS)?,
            materials: vec![toy::slab_material()],
            tables: vec![table],
            source: SourceDist::Beam {
                position: Point::new(1.0e-6, 0.0, 0.0),
                direction: dir,
                energy: toy::TOY_SOURCE_ENERGY,
            },
            config: RunConfig {
                inactive_batches: 1,
                active_batches: 4,
                histories_per_batch: histories,
                seed,
            },
        })
    }

    fn fissile_scattering_context(
        seed: u64,
        histories: u64,
    ) -> Result<TransportContext, McError> {
        let table = toy::fissile_table()
            .map_err(|err| McError::Estimator(format!("fissile table: {err}")))?;
        Ok(TransportContext {
            geometry: Geometry::slab_x(50.0)?,
            materials: vec![toy::fissile_material()],
            tables: vec![table],
            source: SourceDist::Point {
                position: Point::new(25.0, 0.0, 0.0),
                energy: toy::TOY_SOURCE_ENERGY,
            },
            config: RunConfig {
                inactive_batches: 0,
                active_batches: 3,
                histories_per_batch: histories,
                seed,
            },
        })
    }

    fn standard_tallies() -> Vec<TallyRequest> {
        vec![
            TallyRequest {
                id: TallyId {
                    cell: 0,
                    reaction: 102,
                    energy_bin: 0,
                },
                kind: EstimatorKind::TrackLength,
            },
            TallyRequest {
                id: TallyId {
                    cell: 0,
                    reaction: 102,
                    energy_bin: 0,
                },
                kind: EstimatorKind::Collision,
            },
            TallyRequest {
                id: TallyId {
                    cell: 0,
                    reaction: 1,
                    energy_bin: 0,
                },
                kind: EstimatorKind::SurfaceCurrent,
            },
        ]
    }

    #[test]
    fn cpu_transport_vs_event_engine_slab_is_bit_identical() -> Result<(), McError> {
        // Pure absorber with <= 256 histories/batch: single reduction block
        // matches unmodified CpuTransport bit-for-bit across all tallies!
        let requests = standard_tallies();
        let cfg = ParityConfig {
            seed: 0x2026_0001,
            histories: 128,
        };
        let mut cpu = |c: &ParityConfig| {
            let ctx = absorber_context(c.seed, c.histories)
                .map_err(|err| McTransportError::History(err.to_string()))?;
            let mut transport = CpuTransport::new();
            for req in &requests {
                transport.register_tally(req)?;
            }
            transport.run_fixed_source(&ctx)
        };
        let mut gpu = |c: &ParityConfig| {
            let ctx = absorber_context(c.seed, c.histories)
                .map_err(|err| McTransportError::History(err.to_string()))?;
            let mut engine = EventEngine::with_capacity(128);
            engine.run_fixed_source(&ctx, &requests)
        };

        let report = BitwiseParityHarness.compare(&mut cpu, &mut gpu, &cfg)?;
        report.require_pass()?;
        assert_eq!(report.mismatches, 0);
        assert_eq!(report.tallies_compared, 3);
        Ok(())
    }

    #[test]
    fn canonical_cpu_vs_event_engine_multiblock_and_energy_sorted_zero_mismatches()
    -> Result<(), McError> {
        // 1024 histories/batch = 4 reduction blocks, multi-scatter fissile slab!
        let requests = standard_tallies();
        let cfg = ParityConfig {
            seed: 0xF155_1011,
            histories: 1024,
        };
        let mut cpu_bank: Option<ParticleBank> = None;
        let mut gpu_bank: Option<ParticleBank> = None;

        for dispatch in [
            DispatchOrder::Stable,
            DispatchOrder::ByEnergy,
            DispatchOrder::ByLaneIndex,
        ] {
            let mut cpu = |c: &ParityConfig| {
                let ctx = fissile_scattering_context(c.seed, c.histories)
                    .map_err(|err| McTransportError::History(err.to_string()))?;
                let (sum, snap) =
                    CanonicalCpuReference.run_fixed_source(&ctx, &requests)?;
                cpu_bank = Some(snap);
                Ok(sum)
            };
            let mut gpu = |c: &ParityConfig| {
                let ctx = fissile_scattering_context(c.seed, c.histories)
                    .map_err(|err| McTransportError::History(err.to_string()))?;
                let mut engine = EventEngine::with_capacity(1024);
                let opts = EventRunOptions {
                    dispatch,
                    cta_schedule: Some(vec![2, 0, 3, 1]),
                };
                let (sum, snap) =
                    engine.run_fixed_source_with_bank_snapshot(&ctx, &requests, &opts)?;
                gpu_bank = Some(snap);
                Ok(sum)
            };

            let report = BitwiseParityHarness.compare(&mut cpu, &mut gpu, &cfg)?;
            report.require_pass()?;
            assert_eq!(report.mismatches, 0);

            if let (Some(cb), Some(gb)) = (&cpu_bank, &gpu_bank) {
                let bank_report = compare_banks_bitwise(cb, gb);
                assert!(bank_report.passed());
                assert_eq!(bank_report.lanes_compared, 1024);
            }
        }
        Ok(())
    }

    #[test]
    fn parity_detects_one_bit_mutations_reorders_missing_and_errors()
    -> Result<(), McError> {
        let requests = standard_tallies();
        let ctx = absorber_context(7, 64)?;
        let mut engine = EventEngine::default();
        let base = engine
            .run_fixed_source(&ctx, &requests)
            .map_err(|err| McError::Estimator(err.to_string()))?;
        let cfg = ParityConfig {
            seed: 7,
            histories: 64,
        };

        // 1. One-bit tally mean mutation detected.
        let mut bad_mean = base.clone();
        if let Some(first) = bad_mean.tallies.first_mut() {
            first.mean = f64::from_bits(first.mean.to_bits() ^ 1);
        }
        let rep = BitwiseParityHarness.compare(
            &mut |_| Ok(base.clone()),
            &mut |_| Ok(bad_mean.clone()),
            &cfg,
        )?;
        assert!(!rep.passed());
        assert_eq!(rep.mismatches, 1);
        assert!(!rep.summary_mismatch);
        assert!(rep.first_mismatch.is_some());
        assert!(rep.require_pass().is_err());

        // 2. Reordered tallies detected with summary_mismatch.
        let mut reordered = base.clone();
        reordered.tallies.swap(0, 1);
        let rep_order = BitwiseParityHarness.compare(
            &mut |_| Ok(base.clone()),
            &mut |_| Ok(reordered.clone()),
            &cfg,
        )?;
        assert!(rep_order.summary_mismatch);
        assert_eq!(rep_order.mismatches, 3); // 1 summary + 2 swapped records

        // 3. Missing tally detected.
        let mut missing = base.clone();
        let _ = missing.tallies.pop();
        let rep_miss = BitwiseParityHarness.compare(
            &mut |_| Ok(base.clone()),
            &mut |_| Ok(missing.clone()),
            &cfg,
        )?;
        assert!(rep_miss.summary_mismatch);
        assert_eq!(rep_miss.tallies_compared, 3);
        assert_eq!(rep_miss.mismatches, 2);

        // 4. One-bit leakage mutation detected.
        let mut bad_leak = base.clone();
        bad_leak.leakage_fraction =
            f64::from_bits(bad_leak.leakage_fraction.to_bits() ^ 1);
        let rep_leak = BitwiseParityHarness.compare(
            &mut |_| Ok(base.clone()),
            &mut |_| Ok(bad_leak.clone()),
            &cfg,
        )?;
        assert!(rep_leak.summary_mismatch);
        assert_eq!(rep_leak.mismatches, 1);

        // 5. Runner error returns Err(McError::Estimator).
        let err = BitwiseParityHarness.compare(
            &mut |_| Ok(base.clone()),
            &mut |_| Err(McTransportError::History("simulated device fault".into())),
            &cfg,
        );
        assert!(err.is_err());

        // 6. Bank 1-ULP mutation detected with exact lane/field diagnostic.
        let (_, bank_a) = engine
            .run_fixed_source_with_bank_snapshot(
                &ctx,
                &requests,
                &EventRunOptions::default(),
            )
            .map_err(|e| McError::Estimator(e.to_string()))?;
        let mut bank_b = bank_a.clone();
        let p0 = bank_b
            .get(0)
            .ok_or_else(|| McError::Estimator("missing lane 0".into()))?;
        let nudged = Point::new(
            f64::from_bits(p0.position.x.to_bits() ^ 1),
            p0.position.y,
            p0.position.z,
        );
        bank_b.set_position(0, &nudged)?;
        let bank_rep = compare_banks_bitwise(&bank_a, &bank_b);
        assert!(!bank_rep.passed());
        assert_eq!(bank_rep.mismatches, 1);
        assert_eq!(bank_rep.first_mismatch.map(|m| m.field), Some("x"));
        Ok(())
    }

    #[test]
    fn parity_40_cta_schedules_zero_mismatches() -> Result<(), McError> {
        fn permute4(k: usize, arr: &mut [usize; 4], out: &mut Vec<Vec<usize>>) {
            if k == 1 {
                out.push(arr.to_vec());
                return;
            }
            permute4(k - 1, arr, out);
            for i in 0..(k - 1) {
                if k % 2 == 0 {
                    arr.swap(i, k - 1);
                } else {
                    arr.swap(0, k - 1);
                }
                permute4(k - 1, arr, out);
            }
        }
        let mut s4 = Vec::with_capacity(24);
        let mut init4 = [0_usize, 1, 2, 3];
        permute4(4, &mut init4, &mut s4);

        let grid6: [[usize; 6]; 16] = [
            [0, 1, 2, 3, 4, 5],
            [5, 4, 3, 2, 1, 0],
            [1, 3, 5, 0, 2, 4],
            [4, 2, 0, 5, 3, 1],
            [2, 5, 0, 3, 1, 4],
            [3, 0, 4, 1, 5, 2],
            [5, 0, 4, 1, 3, 2],
            [2, 3, 1, 4, 0, 5],
            [0, 2, 4, 5, 3, 1],
            [1, 0, 3, 2, 5, 4],
            [4, 5, 2, 3, 0, 1],
            [3, 5, 1, 4, 2, 0],
            [0, 5, 1, 4, 2, 3],
            [2, 0, 5, 1, 4, 3],
            [4, 1, 5, 2, 0, 3],
            [3, 2, 4, 0, 5, 1],
        ];

        let requests = standard_tallies();
        // 24 S_4 schedules on 1000 histories (4 blocks).
        let ctx4 = fissile_scattering_context(0xCAFE_0004, 1000)?;
        let (ref4, _) = CanonicalCpuReference
            .run_fixed_source(&ctx4, &requests)
            .map_err(|e| McError::Estimator(e.to_string()))?;
        let cfg4 = ParityConfig {
            seed: 0xCAFE_0004,
            histories: 1000,
        };
        for sched in &s4 {
            let mut engine = EventEngine::with_capacity(1000);
            let opts = EventRunOptions {
                dispatch: DispatchOrder::ByEnergy,
                cta_schedule: Some(sched.clone()),
            };
            let report = BitwiseParityHarness.compare(
                &mut |_| Ok(ref4.clone()),
                &mut |_| engine.run_fixed_source_with_options(&ctx4, &requests, &opts),
                &cfg4,
            )?;
            report.require_pass()?;
        }

        // 16 grid=6 schedules on 1500 histories (6 blocks).
        let ctx6 = fissile_scattering_context(0xCAFE_0006, 1500)?;
        let (ref6, _) = CanonicalCpuReference
            .run_fixed_source(&ctx6, &requests)
            .map_err(|e| McError::Estimator(e.to_string()))?;
        let cfg6 = ParityConfig {
            seed: 0xCAFE_0006,
            histories: 1500,
        };
        for sched in grid6 {
            let mut engine = EventEngine::with_capacity(1500);
            let opts = EventRunOptions {
                dispatch: DispatchOrder::ByLaneIndex,
                cta_schedule: Some(sched.to_vec()),
            };
            let report = BitwiseParityHarness.compare(
                &mut |_| Ok(ref6.clone()),
                &mut |_| engine.run_fixed_source_with_options(&ctx6, &requests, &opts),
                &cfg6,
            )?;
            report.require_pass()?;
        }
        Ok(())
    }

    #[test]
    fn parity_detects_wilks_mutations_and_zero_histories() -> Result<(), McError> {
        let requests = standard_tallies();
        let ctx = absorber_context(0xCAFE_0007, 64)?;
        let (base, _) = CanonicalCpuReference
            .run_fixed_source(&ctx, &requests)
            .map_err(|e| McError::Estimator(e.to_string()))?;
        let cfg = ParityConfig {
            seed: 0xCAFE_0007,
            histories: 64,
        };
        let mut with_wilks = base.clone();
        if let Some(first) = with_wilks.tallies.first_mut() {
            first.wilks_95_95 = Some(0.5);
        }
        let mut nudged_wilks = with_wilks.clone();
        if let Some(first) = nudged_wilks.tallies.first_mut() {
            first.wilks_95_95 = Some(f64::from_bits(0.5_f64.to_bits() ^ 1));
        }
        let rep_opt = BitwiseParityHarness.compare(
            &mut |_| Ok(base.clone()),
            &mut |_| Ok(with_wilks.clone()),
            &cfg,
        )?;
        assert_eq!(rep_opt.mismatches, 1);
        let rep_bit = BitwiseParityHarness.compare(
            &mut |_| Ok(with_wilks.clone()),
            &mut |_| Ok(nudged_wilks.clone()),
            &cfg,
        )?;
        assert_eq!(rep_bit.mismatches, 1);
        assert!(
            BitwiseParityHarness
                .compare(
                    &mut |_| Ok(base.clone()),
                    &mut |_| Ok(base.clone()),
                    &ParityConfig {
                        seed: 0,
                        histories: 0,
                    },
                )
                .is_err()
        );
        Ok(())
    }
}
