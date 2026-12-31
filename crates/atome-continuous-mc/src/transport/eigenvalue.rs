// SPDX-License-Identifier: MIT

//! # Eigenvalue — power iteration and fission source convergence
//!
//! Power-iteration criticality solver ([`EigenvalueController`]): computes
//! batch `k = produced fission weight / N`, performs deterministic
//! weight-proportional bank resampling on counter-based streams, enforces
//! consecutive-batch convergence rules, and tracks spatial Shannon entropy.
//!
//! ## Contract
//!
//! - [`FissionModel`] supplies constant `nu` and secondary energy; secondaries
//!   are isotropic with unit weight and non-integer `nu` uses floor plus one
//!   Bernoulli draw (`collision::sample_multiplicity`).
//! - Collision sampling distinguishes fission from capture:
//!   `P(fission) = Sigma_f / Sigma_t`,
//!   `P(capture) = (Sigma_a - Sigma_f) / Sigma_t`, with
//!   `0 <= Sigma_f <= Sigma_a <= Sigma_t` enforced by the data layer.
//! - Convergence requires `|k - k_previous| <= tolerance` for a configured
//!   number of consecutive batches; exhausting `max_batches` fails closed.
//!
//! ## RNG layout
//!
//! One [`StreamAllocator`] layout per run with `N + 1` streams per batch:
//! histories `0..N` transport particles while stream `N` seeds batch 0 and
//! resamples the bank, guaranteeing pairwise-disjoint streams across batches
//! with stride `max(HISTORY_RNG_STRIDE, 8N + 128)`.

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::data::xs::HashedTableLookup;
use atome_mc_kernel::count_to_f64;
use atome_mc_kernel::geometry::{Direction, Point};
use atome_mc_kernel::rng::{Allocate, CounterRng, SplitMix64, StreamAllocator};

use crate::transport::error::McTransportError;
use crate::transport::history::{
    BatchResult, CpuTransport, EigenOutcome, HISTORY_RNG_STRIDE, StepXsCache,
    TransportContext, maybe_build_hashed_lookup, partition_history_range,
};
use crate::transport::source::{
    IsotropicSource, SourceSampler, sample_isotropic_direction,
};

// - constants section                                                                - //

/// Maximum Shannon-entropy bins per axis (caps the `bins^3` grid
/// allocation at `262_144` cells).
pub const MAX_ENTROPY_BINS: u32 = 64;

// - structures section                                                               - //

/// One fission-source bank entry.
#[derive(Debug, Clone, PartialEq)]
pub struct BankParticle {
    /// Position of the fission site.
    pub position: Point,
    /// Sampled secondary energy (eV).
    pub energy: f64,
    /// Sampled secondary direction.
    pub direction: Direction,
    /// Statistical weight.
    pub weight: f64,
}

/// Constant-parameter fission model for the MVP.
///
/// Fields are private; construction validates the invariants
/// (`0 < nu <= collision::MAX_FISSION_NU`, positive finite secondary
/// energy).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FissionModel {
    /// Mean secondary neutrons per fission.
    nu: f64,
    /// Mono-energetic secondary energy (eV).
    secondary_energy: f64,
}

impl FissionModel {
    /// Creates a validated constant-parameter fission model.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Eigenvalue`] when `nu` is not
    /// finite, non-positive, or above [`crate::transport::collision::MAX_FISSION_NU`],
    /// or when `secondary_energy` is not positive and finite.
    pub fn new(nu: f64, secondary_energy: f64) -> Result<Self, McTransportError> {
        if !nu.is_finite()
            || nu <= 0.0
            || nu > crate::transport::collision::MAX_FISSION_NU
        {
            return Err(McTransportError::Eigenvalue(format!(
                "fission nu {nu} outside (0, {}]",
                crate::transport::collision::MAX_FISSION_NU
            )));
        }
        if !secondary_energy.is_finite() || secondary_energy <= 0.0 {
            return Err(McTransportError::Eigenvalue(
                "fission secondary energy must be positive and finite".into(),
            ));
        }
        Ok(Self {
            nu,
            secondary_energy,
        })
    }

    /// Mean secondary neutrons per fission.
    #[must_use]
    pub fn nu(&self) -> f64 {
        self.nu
    }

    /// Mono-energetic secondary energy (eV).
    #[must_use]
    pub fn secondary_energy(&self) -> f64 {
        self.secondary_energy
    }
}

/// Convergence and entropy settings for power iteration.
///
/// Fields are private; construction validates the invariants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EigenvalueConfig {
    /// Absolute batch-to-batch k tolerance.
    convergence_tolerance: f64,
    /// Consecutive in-tolerance batches required.
    stable_batches_required: u32,
    /// Fixed spatial bins per axis for Shannon entropy.
    entropy_bins: u32,
}

impl EigenvalueConfig {
    /// Creates a validated eigenvalue configuration.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Eigenvalue`] when the tolerance is
    /// not positive and finite, `stable_batches_required` is zero, or
    /// `entropy_bins` is zero or above [`MAX_ENTROPY_BINS`].
    pub fn new(
        convergence_tolerance: f64,
        stable_batches_required: u32,
        entropy_bins: u32,
    ) -> Result<Self, McTransportError> {
        if !convergence_tolerance.is_finite() || convergence_tolerance <= 0.0 {
            return Err(McTransportError::Eigenvalue(
                "convergence tolerance must be positive and finite".into(),
            ));
        }
        if stable_batches_required == 0 {
            return Err(McTransportError::Eigenvalue(
                "stable_batches_required must be positive".into(),
            ));
        }
        if entropy_bins == 0 || entropy_bins > MAX_ENTROPY_BINS {
            return Err(McTransportError::Eigenvalue(format!(
                "entropy_bins {entropy_bins} outside 1..={MAX_ENTROPY_BINS}"
            )));
        }
        Ok(Self {
            convergence_tolerance,
            stable_batches_required,
            entropy_bins,
        })
    }

    /// Absolute batch-to-batch k tolerance.
    #[must_use]
    pub fn convergence_tolerance(&self) -> f64 {
        self.convergence_tolerance
    }

    /// Consecutive in-tolerance batches required.
    #[must_use]
    pub fn stable_batches_required(&self) -> u32 {
        self.stable_batches_required
    }

    /// Fixed spatial bins per axis for Shannon entropy.
    #[must_use]
    pub fn entropy_bins(&self) -> u32 {
        self.entropy_bins
    }
}

/// Transport, fission physics, and iteration settings for one run.
#[derive(Debug, Clone)]
pub struct EigenvalueContext<'a> {
    /// Shared geometry, materials, tables, and run configuration.
    pub transport: &'a TransportContext,
    /// Constant-parameter fission physics for the MVP.
    pub fission: &'a FissionModel,
    /// Convergence and entropy settings for power iteration.
    pub config: EigenvalueConfig,
}

/// Power-iteration eigenvalue controller.
#[derive(Debug, Clone, PartialEq)]
pub struct EigenvalueController {
    /// Current batch index.
    pub batch: u64,
    /// Current k-eff estimate.
    pub k_eff: f64,
    /// Per-batch k estimates in execution order (MVP addition for
    /// batch statistics and reporting).
    pub k_history: Vec<f64>,
    /// Shannon entropy history (convergence diagnostic).
    pub entropy_history: Vec<f64>,
    /// Current normalized fission-source bank.
    pub bank: Vec<BankParticle>,
    /// Consecutive batches currently inside the k tolerance.
    pub stable_batches: u32,
    threads: usize,
}

impl Default for EigenvalueController {
    fn default() -> Self {
        Self {
            batch: 0,
            k_eff: 0.0,
            k_history: Vec::new(),
            entropy_history: Vec::new(),
            bank: Vec::new(),
            stable_batches: 0,
            threads: 1,
        }
    }
}

// - traits section                                                                   - //

/// Power-iteration eigenvalue solver.
pub trait Eigenvalue {
    /// Runs one normalized power-iteration batch; strict progress.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Eigenvalue`] on invalid
    /// configuration, bank/transport failure, bank size mismatch, an
    /// empty production bank, or bank overflow.
    fn step(
        &mut self,
        ctx: &EigenvalueContext<'_>,
    ) -> Result<BatchResult, McTransportError>;

    /// Drives iteration until the configured convergence rule fires.
    ///
    /// Re-entry semantics: calling this on a controller that already
    /// ran batches continues from the current bank/batch index, but
    /// the first batch of the new call has no `k_previous` and therefore
    /// cannot increment `stable_batches`.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Eigenvalue`] when `max_batches` is
    /// exhausted before convergence; non-convergence is never silent.
    fn drive_to_termination(
        &mut self,
        ctx: &EigenvalueContext<'_>,
        max_batches: u64,
    ) -> Result<f64, McTransportError>;

    /// Shannon entropy over fixed spatial bins of the source bank.
    ///
    /// ```
    /// use atome_mc_kernel::geometry::{Direction, Point};
    /// use atome_continuous_mc::transport::eigenvalue::{
    ///     BankParticle, Eigenvalue, EigenvalueController,
    /// };
    /// use atome_continuous_mc::transport::error::McTransportError;
    ///
    /// # fn main() -> Result<(), McTransportError> {
    /// let particle = |x: f64| BankParticle {
    ///     position: Point::new(x, 0.0, 0.0),
    ///     energy: 1.0e6,
    ///     direction: Direction { u: 1.0, v: 0.0, w: 0.0 },
    ///     weight: 1.0,
    /// };
    /// let controller = EigenvalueController::default();
    /// // Two particles in opposite x bins: H = ln 2.
    /// let h = controller.shannon_entropy(&[particle(0.0), particle(10.0)], 2)?;
    /// assert!((h - 2.0_f64.ln()).abs() < 1e-12);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Eigenvalue`] for zero bins, bins
    /// above [`MAX_ENTROPY_BINS`], an empty bank, or non-finite
    /// positions/weights.
    fn shannon_entropy(
        &self,
        bank: &[BankParticle],
        bins: u32,
    ) -> Result<f64, McTransportError>;
}

// - bank and entropy helper functions section                                        - //

/// Production-bank capacity for one batch: generous bound above the
/// physical maximum `N * (floor(nu) + 1)` secondaries; exceeding it
/// indicates pathological data and fails closed.
fn bank_capacity(histories: u64) -> u64 {
    histories.saturating_mul(64).saturating_add(4_096)
}

/// Pushes one banked secondary with a checked capacity bound.
///
/// # Errors
///
/// Returns [`McTransportError::Eigenvalue`] when the bank is at
/// capacity (fail-closed bank overflow).
#[inline]
fn push_banked(
    bank: &mut Vec<BankParticle>,
    capacity: u64,
    particle: BankParticle,
) -> Result<(), McTransportError> {
    if u64::try_from(bank.len()).unwrap_or(u64::MAX) >= capacity {
        return Err(McTransportError::Eigenvalue("fission bank overflow".into()));
    }
    bank.push(particle);
    Ok(())
}

/// Next random draw mapped to the eigenvalue error domain.
#[inline]
fn next_eigen_f64(rng: &mut SplitMix64) -> Result<f64, McTransportError> {
    rng.next_f64()
        .map_err(|err| McTransportError::Eigenvalue(format!("rng: {err}")))
}

/// Spatial bin index for one axis: zero on a degenerate axis
/// (`max <= min`), otherwise `floor(frac * bins)` clamped to
/// `bins - 1` (the top edge falls in the last bin).
#[inline]
fn bin_index(value: f64, min: f64, max: f64, bins: u32) -> u32 {
    if max <= min {
        return 0;
    }
    let fraction = ((value - min) / (max - min)).clamp(0.0, 1.0);
    let scaled = (fraction * f64::from(bins)).floor();
    #[allow(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "scaled in [0, bins<=64]; floor fits u32 exactly"
    )]
    let index = scaled as u32;
    index.min(bins - 1)
}

/// `SplitMix64` golden-ratio increment (matches `atome_mc_kernel::rng::SplitMix64`).
const SPLITMIX_GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// Cache-line-aligned per-worker scratch reused across power-iteration batches
/// to prevent false sharing (128 B lines on Apple Silicon) and `Vec` churn.
#[derive(Default)]
#[repr(align(128))]
struct WorkerBatchScratch {
    prod: Vec<BankParticle>,
    chunk_spans: Vec<(usize, usize, usize)>,
    leaked: u64,
    absorbed: u64,
    flown: u64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
    min_z: f64,
    max_z: f64,
    err: Option<McTransportError>,
}

/// Cache-line-aligned per-worker entropy histogram scratch.
#[derive(Default)]
#[repr(align(128))]
struct WorkerHist {
    counts: Vec<u64>,
}

/// Reusable per-batch scratch buffers shared across power-iteration batches
/// to eliminate per-batch heap allocations and vector growth churn.
#[derive(Default)]
struct BatchScratch {
    production: Vec<BankParticle>,
    next_bank: Vec<BankParticle>,
    cumulative: Vec<f64>,
    entropy_counts: Vec<u64>,
    worker_scratches: Vec<WorkerBatchScratch>,
    worker_hists: Vec<WorkerHist>,
    transport: CpuTransport,
    hashed: Option<HashedTableLookup>,
}

impl BatchScratch {
    fn preallocated(
        histories: usize,
        nu: f64,
        bins: u32,
        capacity: u64,
        hashed: Option<HashedTableLookup>,
    ) -> Self {
        let cap_usize = usize::try_from(capacity).unwrap_or(usize::MAX);
        let prod_factor = if nu > 1.0 { 2_usize } else { 1_usize };
        let prod_est = histories.saturating_mul(prod_factor).min(cap_usize);
        let bins_usize = usize::try_from(bins).unwrap_or(0);
        let cells = bins_usize
            .checked_mul(bins_usize)
            .and_then(|s| s.checked_mul(bins_usize))
            .unwrap_or(0);
        Self {
            production: Vec::with_capacity(prod_est),
            next_bank: Vec::with_capacity(histories),
            cumulative: Vec::new(),
            entropy_counts: Vec::with_capacity(cells),
            worker_scratches: Vec::new(),
            worker_hists: Vec::new(),
            transport: CpuTransport::new(),
            hashed,
        }
    }
}

/// Outcome counters of one transported batch (production lives in scratch).
struct BatchCounts {
    /// Histories leaked from the geometry.
    leaked: u64,
    /// Histories absorbed (capture or fission).
    absorbed: u64,
    /// Histories transported.
    flown: u64,
}

/// Seeds the batch-0 bank from the external source on the bank stream.
///
/// # Errors
///
/// Returns [`McTransportError`] on source sampling failure or bank
/// overflow.
fn seed_bank_from_source(
    ctx: &TransportContext,
    bank: &mut Vec<BankParticle>,
    rng: &mut SplitMix64,
    capacity: u64,
) -> Result<(), McTransportError> {
    let sampler = IsotropicSource;
    let n_usize = usize::try_from(ctx.config.histories_per_batch).unwrap_or(0);
    bank.reserve(n_usize.saturating_sub(bank.len()));
    for _ in 0..ctx.config.histories_per_batch {
        let birth = sampler.sample(&ctx.source, rng)?;
        push_banked(
            bank,
            capacity,
            BankParticle {
                position: birth.position,
                energy: birth.energy,
                direction: birth.direction,
                weight: 1.0,
            },
        )?;
    }
    Ok(())
}

/// Transports a contiguous history slice `[range.0, range.1)` into a local
/// production vector and counters.
#[allow(
    clippy::too_many_arguments,
    reason = "worker shares immutable refs cleanly under std::thread::scope"
)]
fn transport_range(
    ctx: &EigenvalueContext<'_>,
    allocator: &StreamAllocator,
    batch: u64,
    bank: &[BankParticle],
    capacity: u64,
    transport: &CpuTransport,
    hashed: Option<&HashedTableLookup>,
    range: (u64, u64),
    production: &mut Vec<BankParticle>,
) -> Result<BatchCounts, McTransportError> {
    let transport_ctx = ctx.transport;
    let seed = transport_ctx.config.seed;
    let nu = ctx.fission.nu();
    let sec_energy = ctx.fission.secondary_energy();
    let mut xs_cache = StepXsCache::default();
    let mut leaked = 0_u64;
    let mut absorbed = 0_u64;
    let mut flown = 0_u64;
    let mut fis_pos = Point::new(0.0, 0.0, 0.0);
    let placeholder = Direction {
        u: 1.0,
        v: 0.0,
        w: 0.0,
    };
    for history in range.0..range.1 {
        let rng_range = allocator
            .allocate(batch, history)
            .map_err(|err| McTransportError::Eigenvalue(format!("range: {err}")))?;
        let mut rng = SplitMix64::from_range(seed, &rng_range)
            .map_err(|err| McTransportError::Eigenvalue(format!("stream: {err}")))?;
        let parent = bank
            .get(usize::try_from(history).unwrap_or(usize::MAX))
            .ok_or_else(|| {
                McTransportError::Eigenvalue("bank index out of range".into())
            })?;
        let outcome = transport.run_history_eigen_fast(
            transport_ctx,
            &parent.position,
            &parent.direction,
            parent.energy,
            &mut rng,
            nu,
            &mut xs_cache,
            hashed,
            &mut fis_pos,
        )?;
        flown = flown.saturating_add(1);
        match outcome {
            EigenOutcome::Leaked => leaked = leaked.saturating_add(1),
            EigenOutcome::Absorbed => absorbed = absorbed.saturating_add(1),
            EigenOutcome::Fission(secondaries) => {
                absorbed = absorbed.saturating_add(1);
                // Advance the history stream by two draws per secondary to
                // preserve the exact RNG stride/exhaustion contract; each
                // resampled particle draws its live direction in
                // `resample_bank_into`.
                for _ in 0..secondaries {
                    let _ = next_eigen_f64(&mut rng)?;
                    let _ = next_eigen_f64(&mut rng)?;
                    push_banked(
                        production,
                        capacity,
                        BankParticle {
                            position: fis_pos.clone(),
                            energy: sec_energy,
                            direction: placeholder.clone(),
                            weight: 1.0,
                        },
                    )?;
                }
            }
        }
    }
    Ok(BatchCounts {
        leaked,
        absorbed,
        flown,
    })
}

/// Resets and grows `worker_scratches` for `t` workers without dropping capacity.
fn prepare_worker_scratches(
    worker_scratches: &mut Vec<WorkerBatchScratch>,
    t: usize,
    n_chunks: usize,
    prod_cap_hint: usize,
) {
    if worker_scratches.len() < t {
        let est_per_worker = prod_cap_hint.div_ceil(t).max(64);
        worker_scratches.resize_with(t, || WorkerBatchScratch {
            prod: Vec::with_capacity(est_per_worker),
            chunk_spans: Vec::with_capacity(n_chunks),
            leaked: 0,
            absorbed: 0,
            flown: 0,
            min_x: f64::INFINITY,
            max_x: f64::NEG_INFINITY,
            min_y: f64::INFINITY,
            max_y: f64::NEG_INFINITY,
            min_z: f64::INFINITY,
            max_z: f64::NEG_INFINITY,
            err: None,
        });
    }
    for ws in worker_scratches.iter_mut().take(t) {
        ws.prod.clear();
        ws.chunk_spans.clear();
        ws.leaked = 0;
        ws.absorbed = 0;
        ws.flown = 0;
        ws.min_x = f64::INFINITY;
        ws.max_x = f64::NEG_INFINITY;
        ws.min_y = f64::INFINITY;
        ws.max_y = f64::NEG_INFINITY;
        ws.min_z = f64::INFINITY;
        ws.max_z = f64::NEG_INFINITY;
        ws.err = None;
    }
}

/// Validates and computes a worker bank's axis-aligned bounding box.
fn worker_local_bbox(ws: &mut WorkerBatchScratch) -> Result<(), McTransportError> {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut min_z = f64::INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for particle in &ws.prod {
        let x = particle.position.x;
        let y = particle.position.y;
        let z = particle.position.z;
        if !x.is_finite()
            || !y.is_finite()
            || !z.is_finite()
            || !particle.weight.is_finite()
            || particle.weight <= 0.0
        {
            return Err(McTransportError::Eigenvalue(
                "bank particle has non-finite position or non-positive weight".into(),
            ));
        }
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        min_z = min_z.min(z);
        max_z = max_z.max(z);
    }
    ws.min_x = min_x;
    ws.max_x = max_x;
    ws.min_y = min_y;
    ws.max_y = max_y;
    ws.min_z = min_z;
    ws.max_z = max_z;
    Ok(())
}

/// Parallel work-stealing transport, entropy binning, and unit-weight
/// resampling with zero copy into `scratch.production` and exact 0-ULP parity
/// with the serial path (`1T == 2T == 4T == 8T`).
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "borrows batch buffers directly under std::thread::scope with zero unsafe"
)]
fn transport_and_resample_parallel(
    ctx: &EigenvalueContext<'_>,
    allocator: &StreamAllocator,
    batch: u64,
    bank: &[BankParticle],
    capacity: u64,
    bank_base: u64,
    start_ctr: u64,
    bank_stride: u64,
    threads: usize,
    scratch: &mut BatchScratch,
) -> Result<(BatchCounts, u64, f64), McTransportError> {
    let total = ctx.transport.config.histories_per_batch;
    let seed = ctx.transport.config.seed;
    let bins = ctx.config.entropy_bins();
    if bins == 0 || bins > MAX_ENTROPY_BINS {
        return Err(McTransportError::Eigenvalue(format!(
            "entropy bins {bins} outside 1..={MAX_ENTROPY_BINS}"
        )));
    }
    let bins_usize = usize::try_from(bins).unwrap_or(usize::MAX);
    let cells = bins_usize
        .checked_mul(bins_usize)
        .and_then(|side| side.checked_mul(bins_usize))
        .ok_or_else(|| {
            McTransportError::Eigenvalue("entropy grid size overflow".into())
        })?;
    let words_needed = total.checked_mul(3).ok_or_else(|| {
        McTransportError::Eigenvalue("resample RNG count overflow".into())
    })?;
    let end_ctr = start_ctr.checked_add(words_needed).ok_or_else(|| {
        McTransportError::Eigenvalue("resample RNG counter overflow".into())
    })?;
    if end_ctr > bank_stride {
        return Err(McTransportError::Eigenvalue(
            "bounded random stream exhausted".into(),
        ));
    }

    let t = threads.max(1);
    let total_usize = usize::try_from(total).unwrap_or(usize::MAX);
    let n_chunks = t.saturating_mul(16).clamp(t, 128).min(total_usize).max(1);
    let prod_cap_hint = scratch.production.capacity();
    prepare_worker_scratches(&mut scratch.worker_scratches, t, n_chunks, prod_cap_hint);

    let next_chunk = AtomicUsize::new(0);
    let chunk_ref = &next_chunk;
    let transport_ref = &scratch.transport;
    let hashed_ref = scratch.hashed.as_ref();
    let active_workers = &mut scratch.worker_scratches[..t];

    // Scope 1: parallel work-stealing transport + local bounding box.
    std::thread::scope(|scope| {
        for ws in active_workers.iter_mut() {
            scope.spawn(move || {
                loop {
                    let cid = chunk_ref.fetch_add(1, Ordering::Relaxed);
                    if cid >= n_chunks {
                        break;
                    }
                    let range = partition_history_range(total, n_chunks, cid);
                    let start = ws.prod.len();
                    match transport_range(
                        ctx,
                        allocator,
                        batch,
                        bank,
                        capacity,
                        transport_ref,
                        hashed_ref,
                        range,
                        &mut ws.prod,
                    ) {
                        Ok(c) => {
                            ws.leaked = ws.leaked.saturating_add(c.leaked);
                            ws.absorbed = ws.absorbed.saturating_add(c.absorbed);
                            ws.flown = ws.flown.saturating_add(c.flown);
                            ws.chunk_spans.push((cid, start, ws.prod.len()));
                        }
                        Err(e) => {
                            ws.err = Some(e);
                            return;
                        }
                    }
                }
                if let Err(e) = worker_local_bbox(ws) {
                    ws.err = Some(e);
                }
            });
        }
    });

    // Tiny O(n_chunks <= 64) serial prefix-sum & global bbox merge.
    let mut leaked = 0_u64;
    let mut absorbed = 0_u64;
    let mut flown = 0_u64;
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut min_z = f64::INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    let mut chunk_spans: Vec<(usize, usize, usize)> = vec![(0, 0, 0); n_chunks];
    for (wi, ws) in active_workers.iter_mut().enumerate() {
        if let Some(e) = ws.err.take() {
            return Err(e);
        }
        leaked = leaked.saturating_add(ws.leaked);
        absorbed = absorbed.saturating_add(ws.absorbed);
        flown = flown.saturating_add(ws.flown);
        if !ws.prod.is_empty() {
            min_x = min_x.min(ws.min_x);
            max_x = max_x.max(ws.max_x);
            min_y = min_y.min(ws.min_y);
            max_y = max_y.max(ws.max_y);
            min_z = min_z.min(ws.min_z);
            max_z = max_z.max(ws.max_z);
        }
        for &(cid, s, e) in &ws.chunk_spans {
            if let Some(slot) = chunk_spans.get_mut(cid) {
                *slot = (wi, s, e);
            }
        }
    }

    let mut chunk_offsets: Vec<usize> = Vec::with_capacity(n_chunks + 1);
    let mut chunk_sources: Vec<(usize, usize)> = Vec::with_capacity(n_chunks);
    chunk_offsets.push(0);
    let mut running = 0_usize;
    for &(wi, s, e) in &chunk_spans {
        chunk_sources.push((wi, s));
        running = running.saturating_add(e.saturating_sub(s));
        chunk_offsets.push(running);
    }
    let produced_u64 = u64::try_from(running).unwrap_or(u64::MAX);
    if running == 0 {
        return Err(McTransportError::Eigenvalue(
            "empty production bank (no fission secondaries)".into(),
        ));
    }
    if produced_u64 > capacity {
        return Err(McTransportError::Eigenvalue(format!(
            "production bank capacity {capacity} exceeded ({produced_u64})"
        )));
    }
    let max_exact_unit: usize = 1_usize << 52;
    if running > max_exact_unit {
        return Err(McTransportError::Eigenvalue(
            "production bank exceeds exact unit-weight range".into(),
        ));
    }

    // Prepare reusable next_bank and per-worker entropy histograms.
    let placeholder = BankParticle {
        position: Point::new(0.0, 0.0, 0.0),
        energy: 1.0,
        direction: Direction {
            u: 1.0,
            v: 0.0,
            w: 0.0,
        },
        weight: 1.0,
    };
    scratch.next_bank.resize(total_usize, placeholder);
    if scratch.worker_hists.len() < t {
        scratch.worker_hists.resize_with(t, || WorkerHist {
            counts: Vec::with_capacity(cells),
        });
    }
    for wh in scratch.worker_hists.iter_mut().take(t) {
        wh.counts.clear();
        wh.counts.resize(cells, 0_u64);
    }

    let total_weight = count_to_f64(produced_u64);
    let last_idx = running.saturating_sub(1);
    let resamp_chunks = t.saturating_mul(8).clamp(t, 64).min(total_usize).max(1);
    let chunk_len = total_usize.div_ceil(resamp_chunks).max(1);
    let work_items: Vec<(usize, &mut [BankParticle])> = scratch
        .next_bank
        .chunks_mut(chunk_len)
        .enumerate()
        .map(|(ci, sl)| (ci * chunk_len, sl))
        .collect();
    let work_queue = Mutex::new(work_items);
    let workers_ro: &[WorkerBatchScratch] = &scratch.worker_scratches[..t];
    let offsets_ref: &[usize] = &chunk_offsets;
    let sources_ref: &[(usize, usize)] = &chunk_sources;
    let hists_mut: &mut [WorkerHist] = &mut scratch.worker_hists[..t];
    let first_err: Mutex<Option<McTransportError>> = Mutex::new(None);
    let err_ref = &first_err;
    let q_ref = &work_queue;

    // Scope 2: parallel entropy histogram + parallel work-stealing resampling.
    std::thread::scope(|scope| {
        for (wi, wh) in hists_mut.iter_mut().enumerate() {
            scope.spawn(move || {
                if let Some(ws) = workers_ro.get(wi) {
                    for particle in &ws.prod {
                        let ix = bin_index(particle.position.x, min_x, max_x, bins);
                        let iy = bin_index(particle.position.y, min_y, max_y, bins);
                        let iz = bin_index(particle.position.z, min_z, max_z, bins);
                        let flat = usize::try_from(ix).unwrap_or(usize::MAX)
                            + bins_usize
                                * (usize::try_from(iy).unwrap_or(usize::MAX)
                                    + bins_usize
                                        * usize::try_from(iz).unwrap_or(usize::MAX));
                        if let Some(slot) = wh.counts.get_mut(flat) {
                            *slot = slot.saturating_add(1);
                        }
                    }
                }
                loop {
                    let next_item = q_ref
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .pop();
                    let Some((chunk_start, dst_slice)) = next_item else {
                        break;
                    };
                    for (offset, slot) in dst_slice.iter_mut().enumerate() {
                        let idx = chunk_start + offset;
                        let idx_u64 = u64::try_from(idx).unwrap_or(0);
                        let word_off = bank_base
                            .wrapping_add(start_ctr)
                            .wrapping_add(idx_u64.wrapping_mul(3));
                        let mut slot_rng = SplitMix64::from_state(
                            seed.wrapping_add(word_off.wrapping_mul(SPLITMIX_GOLDEN)),
                        );
                        let draw = match next_eigen_f64(&mut slot_rng) {
                            Ok(u) => u * total_weight,
                            Err(e) => {
                                let mut g = err_ref
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                return;
                            }
                        };
                        #[allow(
                            clippy::as_conversions,
                            clippy::cast_possible_truncation,
                            clippy::cast_sign_loss,
                            reason = "draw in [0, running], running <= 2^52"
                        )]
                        let p_idx = (draw.floor() as usize).min(last_idx);
                        #[allow(
                            clippy::as_conversions,
                            clippy::cast_possible_truncation,
                            reason = "running > 0 and p_idx < running so guess < n_chunks"
                        )]
                        let mut cid = (((p_idx as u128) * (n_chunks as u128))
                            / (running as u128))
                            as usize;
                        if cid >= n_chunks {
                            cid = n_chunks - 1;
                        }
                        while cid + 1 < n_chunks
                            && offsets_ref.get(cid + 1).is_some_and(|&o| o <= p_idx)
                        {
                            cid += 1;
                        }
                        while cid > 0 && offsets_ref.get(cid).is_some_and(|&o| o > p_idx)
                        {
                            cid -= 1;
                        }
                        let parent_opt = sources_ref.get(cid).and_then(|&(pwi, ps)| {
                            let base_off = offsets_ref.get(cid).copied().unwrap_or(0);
                            workers_ro
                                .get(pwi)
                                .and_then(|pws| pws.prod.get(ps + (p_idx - base_off)))
                        });
                        let Some(parent) = parent_opt else {
                            let mut g = err_ref
                                .lock()
                                .unwrap_or_else(std::sync::PoisonError::into_inner);
                            if g.is_none() {
                                *g = Some(McTransportError::Eigenvalue(
                                    "resample index out of range".into(),
                                ));
                            }
                            return;
                        };
                        let direction = match sample_isotropic_direction(&mut slot_rng) {
                            Ok(d) => d,
                            Err(e) => {
                                let mut g = err_ref
                                    .lock()
                                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                                if g.is_none() {
                                    *g = Some(e);
                                }
                                return;
                            }
                        };
                        *slot = BankParticle {
                            position: parent.position.clone(),
                            energy: parent.energy,
                            direction,
                            weight: 1.0,
                        };
                    }
                }
            });
        }
    });

    if let Some(e) = first_err
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        return Err(e);
    }

    scratch.entropy_counts.clear();
    scratch.entropy_counts.resize(cells, 0_u64);
    for wh in &scratch.worker_hists[..t] {
        for (dst, &src) in scratch.entropy_counts.iter_mut().zip(wh.counts.iter()) {
            *dst = dst.saturating_add(src);
        }
    }
    let mut entropy = 0.0_f64;
    for &count in &scratch.entropy_counts {
        if count > 0 {
            let p = count_to_f64(count) / total_weight;
            entropy -= p * p.ln();
        }
    }
    Ok((
        BatchCounts {
            leaked,
            absorbed,
            flown,
        },
        produced_u64,
        entropy,
    ))
}

/// Transports one batch from `bank`, banking fission secondaries into
/// `production` (cleared before use) at their birth sites in exact history
/// order (`0..histories_per_batch`), using `std::thread::scope` when
/// `threads > 1` and `histories_per_batch >= threads * 2`.
///
/// # Errors
///
/// Returns [`McTransportError`] on RNG allocation failure, transport
/// failure, or bank overflow.
#[allow(
    clippy::too_many_arguments,
    reason = "borrows immutable batch context without allocating wrappers"
)]
fn transport_batch(
    ctx: &EigenvalueContext<'_>,
    allocator: &StreamAllocator,
    batch: u64,
    bank: &[BankParticle],
    capacity: u64,
    transport: &CpuTransport,
    hashed: Option<&HashedTableLookup>,
    threads: usize,
    worker_scratches: &mut Vec<WorkerBatchScratch>,
    production: &mut Vec<BankParticle>,
) -> Result<BatchCounts, McTransportError> {
    production.clear();
    let total = ctx.transport.config.histories_per_batch;
    let t = threads.max(1);
    let min_par = u64::try_from(t).unwrap_or(1).saturating_mul(2);
    if t <= 1 || total < min_par {
        return transport_range(
            ctx,
            allocator,
            batch,
            bank,
            capacity,
            transport,
            hashed,
            (0, total),
            production,
        );
    }

    let total_usize = usize::try_from(total).unwrap_or(usize::MAX);
    let n_chunks = t.saturating_mul(16).clamp(t, 128).min(total_usize).max(1);
    prepare_worker_scratches(worker_scratches, t, n_chunks, production.capacity());

    let next_chunk = AtomicUsize::new(0);
    let chunk_ref = &next_chunk;
    let active_workers = &mut worker_scratches[..t];
    std::thread::scope(|scope| {
        for ws in active_workers.iter_mut() {
            scope.spawn(move || {
                loop {
                    let cid = chunk_ref.fetch_add(1, Ordering::Relaxed);
                    if cid >= n_chunks {
                        break;
                    }
                    let range = partition_history_range(total, n_chunks, cid);
                    let start = ws.prod.len();
                    match transport_range(
                        ctx,
                        allocator,
                        batch,
                        bank,
                        capacity,
                        transport,
                        hashed,
                        range,
                        &mut ws.prod,
                    ) {
                        Ok(c) => {
                            ws.leaked = ws.leaked.saturating_add(c.leaked);
                            ws.absorbed = ws.absorbed.saturating_add(c.absorbed);
                            ws.flown = ws.flown.saturating_add(c.flown);
                            ws.chunk_spans.push((cid, start, ws.prod.len()));
                        }
                        Err(e) => {
                            ws.err = Some(e);
                            break;
                        }
                    }
                }
            });
        }
    });

    let mut leaked = 0_u64;
    let mut absorbed = 0_u64;
    let mut flown = 0_u64;
    let mut chunk_map: Vec<(usize, usize, usize)> = vec![(0, 0, 0); n_chunks];
    for (wi, ws) in active_workers.iter_mut().enumerate() {
        if let Some(e) = ws.err.take() {
            return Err(e);
        }
        leaked = leaked.saturating_add(ws.leaked);
        absorbed = absorbed.saturating_add(ws.absorbed);
        flown = flown.saturating_add(ws.flown);
        for &(cid, s, e) in &ws.chunk_spans {
            if let Some(slot) = chunk_map.get_mut(cid) {
                *slot = (wi, s, e);
            }
        }
    }
    // Replay chunks in strict ascending order `0..n_chunks` for bit-exact determinism.
    for (wi, s, e) in chunk_map {
        if let Some(slice) = active_workers.get(wi).and_then(|ws| ws.prod.get(s..e)) {
            for particle in slice {
                push_banked(production, capacity, particle.clone())?;
            }
        }
    }
    Ok(BatchCounts {
        leaked,
        absorbed,
        flown,
    })
}

/// Deterministic weight-proportional resampling to `histories`
/// unit-weight particles on the bank stream into `next_bank` (reused):
/// each slot draws `u * total_weight` and takes the parent whose
/// cumulative weight bracket contains the draw.
///
/// When every produced particle carries unit weight `1.0` and
/// `production.len() <= 2^52`, the prefix sums are exact consecutive
/// integers `1.0..=M`, so `partition_point(|e| *e <= draw)` simplifies
/// bit-identically to `O(1)` `draw.floor()` with zero cumulative-buffer
/// allocation.
///
/// # Errors
///
/// Returns [`McTransportError::Eigenvalue`] on a non-positive total
/// weight, RNG exhaustion, or bank overflow.
fn resample_bank_into(
    production: &[BankParticle],
    histories: u64,
    rng: &mut SplitMix64,
    capacity: u64,
    cumulative: &mut Vec<f64>,
    next_bank: &mut Vec<BankParticle>,
) -> Result<(), McTransportError> {
    let one_bits = 1.0_f64.to_bits();
    let max_exact_unit: usize = 1_usize << 52;
    let all_unit = production.len() <= max_exact_unit
        && production.iter().all(|p| p.weight.to_bits() == one_bits);

    let n_usize = usize::try_from(histories).unwrap_or(usize::MAX);
    next_bank.clear();
    next_bank.reserve(n_usize.saturating_sub(next_bank.capacity()));
    let last_idx = production.len().saturating_sub(1);

    if all_unit {
        let total_weight = count_to_f64(u64::try_from(production.len()).unwrap_or(0));
        if !total_weight.is_finite() || total_weight <= 0.0 {
            return Err(McTransportError::Eigenvalue(
                "production bank weight is not positive and finite".into(),
            ));
        }
        for _ in 0..histories {
            let draw = next_eigen_f64(rng)? * total_weight;
            #[allow(
                clippy::as_conversions,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "draw in [0, production.len()], production.len() <= 2^52"
            )]
            let index = (draw.floor() as usize).min(last_idx);
            let parent = production.get(index).ok_or_else(|| {
                McTransportError::Eigenvalue("resample index out of range".into())
            })?;
            let direction = sample_isotropic_direction(rng)?;
            push_banked(
                next_bank,
                capacity,
                BankParticle {
                    position: parent.position.clone(),
                    energy: parent.energy,
                    direction,
                    weight: 1.0,
                },
            )?;
        }
        return Ok(());
    }

    let total_weight: f64 = production.iter().map(|p| p.weight).sum();
    if !total_weight.is_finite() || total_weight <= 0.0 {
        return Err(McTransportError::Eigenvalue(
            "production bank weight is not positive and finite".into(),
        ));
    }
    cumulative.clear();
    cumulative.reserve(production.len().saturating_sub(cumulative.capacity()));
    let mut running = 0.0;
    for particle in production {
        running += particle.weight;
        cumulative.push(running);
    }
    for _ in 0..histories {
        let draw = next_eigen_f64(rng)? * total_weight;
        let index = cumulative
            .partition_point(|edge| *edge <= draw)
            .min(last_idx);
        let parent = production.get(index).ok_or_else(|| {
            McTransportError::Eigenvalue("resample index out of range".into())
        })?;
        let direction = sample_isotropic_direction(rng)?;
        push_banked(
            next_bank,
            capacity,
            BankParticle {
                position: parent.position.clone(),
                energy: parent.energy,
                direction,
                weight: 1.0,
            },
        )?;
    }
    Ok(())
}

/// Shannon entropy using a caller-owned reusable bin-count buffer.
fn shannon_entropy_with_counts(
    bank: &[BankParticle],
    bins: u32,
    counts: &mut Vec<u64>,
) -> Result<f64, McTransportError> {
    if bins == 0 || bins > MAX_ENTROPY_BINS {
        return Err(McTransportError::Eigenvalue(format!(
            "entropy bins {bins} outside 1..={MAX_ENTROPY_BINS}"
        )));
    }
    if bank.is_empty() {
        return Err(McTransportError::Eigenvalue(
            "shannon entropy of an empty bank".into(),
        ));
    }
    // Fused validation and bounding-box pass over the bank.
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut min_z = f64::INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for particle in bank {
        let x = particle.position.x;
        let y = particle.position.y;
        let z = particle.position.z;
        if !x.is_finite()
            || !y.is_finite()
            || !z.is_finite()
            || !particle.weight.is_finite()
            || particle.weight <= 0.0
        {
            return Err(McTransportError::Eigenvalue(
                "bank particle has non-finite position or non-positive weight".into(),
            ));
        }
        min_x = min_x.min(x);
        max_x = max_x.max(x);
        min_y = min_y.min(y);
        max_y = max_y.max(y);
        min_z = min_z.min(z);
        max_z = max_z.max(z);
    }
    let bins_usize = usize::try_from(bins).unwrap_or(usize::MAX);
    let cells = bins_usize
        .checked_mul(bins_usize)
        .and_then(|side| side.checked_mul(bins_usize))
        .ok_or_else(|| {
            McTransportError::Eigenvalue("entropy grid size overflow".into())
        })?;
    counts.clear();
    counts.resize(cells, 0_u64);
    for particle in bank {
        let ix = bin_index(particle.position.x, min_x, max_x, bins);
        let iy = bin_index(particle.position.y, min_y, max_y, bins);
        let iz = bin_index(particle.position.z, min_z, max_z, bins);
        let flat = usize::try_from(ix).unwrap_or(usize::MAX)
            + bins_usize
                * (usize::try_from(iy).unwrap_or(usize::MAX)
                    + bins_usize * usize::try_from(iz).unwrap_or(usize::MAX));
        let slot = counts.get_mut(flat).ok_or_else(|| {
            McTransportError::Eigenvalue("entropy bin index out of range".into())
        })?;
        *slot = slot.saturating_add(1);
    }
    let total = count_to_f64(u64::try_from(bank.len()).unwrap_or(u64::MAX));
    let mut entropy = 0.0;
    for &count in counts.iter() {
        if count > 0 {
            let p = count_to_f64(count) / total;
            entropy -= p * p.ln();
        }
    }
    Ok(entropy)
}

// - eigenvalue controller implementation section                                     - //

impl EigenvalueController {
    /// Sets the worker thread count for deterministic parallel power iteration
    /// (clamped to `>= 1`; default `1`).
    #[must_use]
    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    /// Configured worker thread count (`>= 1`).
    #[must_use]
    pub const fn threads(&self) -> usize {
        if self.threads == 0 { 1 } else { self.threads }
    }

    fn step_with_scratch(
        &mut self,
        ctx: &EigenvalueContext<'_>,
        scratch: &mut BatchScratch,
    ) -> Result<BatchResult, McTransportError> {
        let transport_ctx = ctx.transport;
        transport_ctx.config.validate()?;
        let histories = transport_ctx.config.histories_per_batch;
        let n_usize = usize::try_from(histories).unwrap_or(usize::MAX);
        let seed = transport_ctx.config.seed;
        let batch = self.batch;

        // One allocator layout: N history streams + 1 bank stream.
        let bank_stride = histories.saturating_mul(8).saturating_add(128);
        let stride = HISTORY_RNG_STRIDE.max(bank_stride);
        let streams = histories.checked_add(1).ok_or_else(|| {
            McTransportError::Eigenvalue("history count overflow".into())
        })?;
        let allocator = StreamAllocator::new(stride, streams)
            .map_err(|err| McTransportError::Eigenvalue(format!("allocator: {err}")))?;
        let bank_range = allocator
            .allocate(batch, histories)
            .map_err(|err| McTransportError::Eigenvalue(format!("bank range: {err}")))?;
        let mut bank_rng = SplitMix64::from_range(seed, &bank_range)
            .map_err(|err| McTransportError::Eigenvalue(format!("bank stream: {err}")))?;

        let capacity = bank_capacity(histories);
        if batch == 0 {
            self.bank.clear();
            seed_bank_from_source(
                transport_ctx,
                &mut self.bank,
                &mut bank_rng,
                capacity,
            )?;
        }
        if self.bank.len() != n_usize {
            return Err(McTransportError::Eigenvalue(format!(
                "fission bank size {} != histories {histories}",
                self.bank.len()
            )));
        }

        let t = self.threads();
        let min_par = u64::try_from(t).unwrap_or(1).saturating_mul(2);
        let (flown, produced, entropy) = if t > 1 && histories >= min_par {
            transport_and_resample_parallel(
                ctx,
                &allocator,
                batch,
                &self.bank,
                capacity,
                bank_range.base(),
                bank_rng.counter(),
                bank_range.stride(),
                t,
                scratch,
            )?
        } else {
            let flown = transport_batch(
                ctx,
                &allocator,
                batch,
                &self.bank,
                capacity,
                &scratch.transport,
                scratch.hashed.as_ref(),
                t,
                &mut scratch.worker_scratches,
                &mut scratch.production,
            )?;
            let produced = u64::try_from(scratch.production.len()).unwrap_or(u64::MAX);
            if produced == 0 {
                return Err(McTransportError::Eigenvalue(
                    "empty production bank (no fission secondaries)".into(),
                ));
            }
            let entropy = shannon_entropy_with_counts(
                &scratch.production,
                ctx.config.entropy_bins(),
                &mut scratch.entropy_counts,
            )?;
            resample_bank_into(
                &scratch.production,
                histories,
                &mut bank_rng,
                capacity,
                &mut scratch.cumulative,
                &mut scratch.next_bank,
            )?;
            (flown, produced, entropy)
        };
        // Batch k estimate: produced fission weight / source weight N
        // (unit-weight secondaries, so the weight is the count).
        let k = count_to_f64(produced) / count_to_f64(histories);

        std::mem::swap(&mut self.bank, &mut scratch.next_bank);
        self.batch = batch.saturating_add(1);
        self.k_eff = k;
        self.k_history.push(k);
        self.entropy_history.push(entropy);
        Ok(BatchResult {
            batch,
            k_eff: Some(k),
            shannon_entropy: Some(entropy),
            leaked: flown.leaked,
            absorbed: flown.absorbed,
            histories: flown.flown,
        })
    }
    /// Drives power-iteration convergence using a caller-supplied batch step
    /// closure, returning the converged `k_eff` once `stable_batches` reaches
    /// `config.stable_batches_required()`.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Eigenvalue`] when `max_batches == 0`,
    /// `step_fn` returns an error or `k_eff == None`, or `max_batches` is
    /// exhausted before convergence.
    pub fn drive_with_step<F>(
        &mut self,
        config: EigenvalueConfig,
        max_batches: u64,
        mut step_fn: F,
    ) -> Result<f64, McTransportError>
    where
        F: FnMut(&mut Self) -> Result<BatchResult, McTransportError>,
    {
        if max_batches == 0 {
            return Err(McTransportError::Eigenvalue(
                "max_batches must be positive".into(),
            ));
        }
        let mut previous: Option<f64> = None;
        let tol = config.convergence_tolerance();
        let required = config.stable_batches_required();
        for _ in 0..max_batches {
            let result = step_fn(self)?;
            let k = result.k_eff.ok_or_else(|| {
                McTransportError::Eigenvalue("batch returned no k estimate".into())
            })?;
            match previous {
                Some(prev) if (k - prev).abs() <= tol => {
                    self.stable_batches = self.stable_batches.saturating_add(1);
                }
                _ => self.stable_batches = 0,
            }
            previous = Some(k);
            if self.stable_batches >= required {
                return Ok(k);
            }
        }
        Err(McTransportError::Eigenvalue(
            "eigenvalue did not converge within max_batches".into(),
        ))
    }
}

impl Eigenvalue for EigenvalueController {
    fn step(
        &mut self,
        ctx: &EigenvalueContext<'_>,
    ) -> Result<BatchResult, McTransportError> {
        let histories = ctx.transport.config.histories_per_batch;
        let n_usize = usize::try_from(histories).unwrap_or(0);
        let hashed = maybe_build_hashed_lookup(&ctx.transport.tables);
        let mut scratch = BatchScratch::preallocated(
            n_usize,
            ctx.fission.nu(),
            ctx.config.entropy_bins(),
            bank_capacity(histories),
            hashed,
        );
        self.step_with_scratch(ctx, &mut scratch)
    }

    fn drive_to_termination(
        &mut self,
        ctx: &EigenvalueContext<'_>,
        max_batches: u64,
    ) -> Result<f64, McTransportError> {
        if max_batches == 0 {
            return Err(McTransportError::Eigenvalue(
                "max_batches must be positive".into(),
            ));
        }
        let histories = ctx.transport.config.histories_per_batch;
        let n_usize = usize::try_from(histories).unwrap_or(0);
        let hashed = maybe_build_hashed_lookup(&ctx.transport.tables);
        let mut scratch = BatchScratch::preallocated(
            n_usize,
            ctx.fission.nu(),
            ctx.config.entropy_bins(),
            bank_capacity(histories),
            hashed,
        );
        let hist_cap = usize::try_from(max_batches.min(128)).unwrap_or(128);
        self.k_history.reserve(hist_cap);
        self.entropy_history.reserve(hist_cap);
        self.drive_with_step(ctx.config, max_batches, |ctrl| {
            ctrl.step_with_scratch(ctx, &mut scratch)
        })
    }

    fn shannon_entropy(
        &self,
        bank: &[BankParticle],
        bins: u32,
    ) -> Result<f64, McTransportError> {
        let mut counts = Vec::new();
        shannon_entropy_with_counts(bank, bins, &mut counts)
    }
}

// - tests section                                                                    - //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;

    fn particle(x: f64, y: f64, z: f64) -> BankParticle {
        BankParticle {
            position: Point::new(x, y, z),
            energy: 1.0e6,
            direction: Direction {
                u: 1.0,
                v: 0.0,
                w: 0.0,
            },
            weight: 1.0,
        }
    }

    fn approx(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn fission_model_validates() -> Result<(), McTransportError> {
        assert!(FissionModel::new(0.0, 1.0e6).is_err());
        assert!(FissionModel::new(-1.0, 1.0e6).is_err());
        assert!(FissionModel::new(f64::NAN, 1.0e6).is_err());
        assert!(FissionModel::new(17.0, 1.0e6).is_err());
        assert!(FissionModel::new(2.5, 0.0).is_err());
        assert!(FissionModel::new(2.5, f64::NAN).is_err());
        let model = FissionModel::new(2.5, 1.0e6)?;
        assert!(approx(model.nu(), 2.5));
        assert!(approx(model.secondary_energy(), 1.0e6));
        Ok(())
    }

    #[test]
    fn eigenvalue_config_validates() {
        assert!(EigenvalueConfig::new(0.0, 1, 4).is_err());
        assert!(EigenvalueConfig::new(-0.1, 1, 4).is_err());
        assert!(EigenvalueConfig::new(f64::NAN, 1, 4).is_err());
        assert!(EigenvalueConfig::new(0.01, 0, 4).is_err());
        assert!(EigenvalueConfig::new(0.01, 1, 0).is_err());
        assert!(EigenvalueConfig::new(0.01, 1, MAX_ENTROPY_BINS + 1).is_err());
        assert!(EigenvalueConfig::new(0.01, 3, 4).is_ok());
    }

    #[test]
    fn shannon_entropy_analytic_cases() -> Result<(), McTransportError> {
        let controller = EigenvalueController::default();
        // One particle: single occupied bin -> H = 0.
        let single = vec![particle(0.0, 0.0, 0.0)];
        assert!(approx(controller.shannon_entropy(&single, 4)?, 0.0));
        // Two particles on opposite x bins: H = ln 2.
        let pair = vec![particle(0.0, 0.0, 0.0), particle(10.0, 0.0, 0.0)];
        let h_pair = controller.shannon_entropy(&pair, 2)?;
        assert!(approx(h_pair, 2.0_f64.ln()));
        // Eight cube corners with 2 bins per axis: H = ln 8.
        let mut corners = Vec::new();
        for x in [0.0, 10.0] {
            for y in [0.0, 10.0] {
                for z in [0.0, 10.0] {
                    corners.push(particle(x, y, z));
                }
            }
        }
        let h_corners = controller.shannon_entropy(&corners, 2)?;
        assert!(approx(h_corners, 8.0_f64.ln()));
        Ok(())
    }

    #[test]
    fn shannon_entropy_fail_closed() {
        let controller = EigenvalueController::default();
        let bank = vec![particle(0.0, 0.0, 0.0)];
        assert!(controller.shannon_entropy(&bank, 0).is_err());
        assert!(
            controller
                .shannon_entropy(&bank, MAX_ENTROPY_BINS + 1)
                .is_err()
        );
        assert!(controller.shannon_entropy(&[], 4).is_err());
        let mut bad = particle(0.0, 0.0, 0.0);
        bad.weight = 0.0;
        assert!(controller.shannon_entropy(&[bad], 4).is_err());
        let mut bad = particle(0.0, 0.0, 0.0);
        bad.position.x = f64::NAN;
        assert!(controller.shannon_entropy(&[bad], 4).is_err());
    }

    #[test]
    fn bank_capacity_fail_closed() -> Result<(), McTransportError> {
        let mut bank = Vec::new();
        // Zero capacity rejects the first push.
        assert!(push_banked(&mut bank, 0, particle(0.0, 0.0, 0.0)).is_err());
        // Capacity one accepts exactly one push.
        push_banked(&mut bank, 1, particle(0.0, 0.0, 0.0))?;
        assert!(push_banked(&mut bank, 1, particle(1.0, 0.0, 0.0)).is_err());
        assert_eq!(bank.len(), 1);
        Ok(())
    }

    #[test]
    fn resample_unit_weight_matches_general_prefix_sum_bitwise()
    -> Result<(), McTransportError> {
        let count = 257_usize;
        let mut unit_prod = Vec::with_capacity(count);
        let mut scaled_prod = Vec::with_capacity(count);
        for i in 0..count {
            let x = f64::from(u32::try_from(i).unwrap_or(0));
            unit_prod.push(particle(x, 0.0, 0.0));
            let mut scaled = particle(x, 0.0, 0.0);
            // Weight 2.0 is exact power-of-two scaling: forces the general
            // prefix-sum + partition_point path with bit-identical selections.
            scaled.weight = 2.0;
            scaled_prod.push(scaled);
        }
        let mut rng_a = SplitMix64::from_state(0xBEEF_CAFE);
        let mut rng_b = SplitMix64::from_state(0xBEEF_CAFE);
        let mut cum = Vec::new();
        let mut out_unit = Vec::new();
        let mut out_scaled = Vec::new();
        resample_bank_into(&unit_prod, 512, &mut rng_a, 1024, &mut cum, &mut out_unit)?;
        assert!(
            cum.is_empty(),
            "unit-weight fast path must not allocate cumulative"
        );
        resample_bank_into(
            &scaled_prod,
            512,
            &mut rng_b,
            1024,
            &mut cum,
            &mut out_scaled,
        )?;
        assert_eq!(out_unit, out_scaled);
        Ok(())
    }

    #[test]
    fn drive_rejects_zero_max_batches() -> Result<(), McTransportError> {
        use crate::transport::history::RunConfig;
        use crate::transport::source::SourceDist;
        use atome_mc_kernel::geometry::Geometry;

        let mut controller = EigenvalueController::default();
        let transport = TransportContext {
            geometry: Geometry::slab_x(1.0)
                .map_err(|err| McTransportError::History(format!("geometry: {err}")))?,
            materials: vec![],
            tables: vec![],
            source: SourceDist::DeuteriumTritium,
            config: RunConfig {
                inactive_batches: 0,
                active_batches: 0,
                histories_per_batch: 1,
                seed: 0,
            },
        };
        let fission = FissionModel::new(2.5, 1.0e6)?;
        let config = EigenvalueConfig::new(0.01, 1, 4)?;
        let ctx = EigenvalueContext {
            transport: &transport,
            fission: &fission,
            config,
        };
        assert!(controller.drive_to_termination(&ctx, 0).is_err());
        Ok(())
    }

    #[test]
    fn parallel_eigenvalue_matches_serial_bit_exact() -> Result<(), McTransportError> {
        use crate::data::toy;
        use crate::transport::history::RunConfig;
        use crate::transport::source::SourceDist;
        use atome_mc_kernel::geometry::Geometry;

        let table = toy::fissile_table()
            .map_err(|err| McTransportError::History(format!("table: {err}")))?;
        let transport = TransportContext {
            geometry: Geometry::sphere(5_000.0)
                .map_err(|err| McTransportError::History(format!("geometry: {err}")))?,
            materials: vec![toy::fissile_material()],
            tables: vec![table],
            source: SourceDist::Point {
                position: Point::new(0.0, 0.0, 0.0),
                energy: toy::TOY_SOURCE_ENERGY,
            },
            config: RunConfig {
                inactive_batches: 0,
                active_batches: 0,
                histories_per_batch: 512,
                seed: 0xDEAD_BEEF,
            },
        };
        let fission = FissionModel::new(toy::TOY_FISSILE_NU, toy::TOY_SOURCE_ENERGY)?;
        let config = EigenvalueConfig::new(1.0e-6, 100, 4)?;
        let ctx = EigenvalueContext {
            transport: &transport,
            fission: &fission,
            config,
        };
        let mut serial = EigenvalueController::default();
        let mut parallel = EigenvalueController::default().with_threads(4);
        let mut parallel8 = EigenvalueController::default().with_threads(8);
        assert_eq!(serial.threads(), 1);
        assert_eq!(parallel.threads(), 4);
        assert_eq!(parallel8.threads(), 8);
        for _ in 0..4 {
            let s = serial.step(&ctx)?;
            let p = parallel.step(&ctx)?;
            let p8 = parallel8.step(&ctx)?;
            assert_eq!(p.leaked, s.leaked);
            assert_eq!(p.absorbed, s.absorbed);
            assert_eq!(p.histories, s.histories);
            assert_eq!(p.k_eff.map(f64::to_bits), s.k_eff.map(f64::to_bits));
            assert_eq!(
                p.shannon_entropy.map(f64::to_bits),
                s.shannon_entropy.map(f64::to_bits)
            );
            assert_eq!(p8.leaked, s.leaked);
            assert_eq!(p8.absorbed, s.absorbed);
            assert_eq!(p8.histories, s.histories);
            assert_eq!(p8.k_eff.map(f64::to_bits), s.k_eff.map(f64::to_bits));
            assert_eq!(
                p8.shannon_entropy.map(f64::to_bits),
                s.shannon_entropy.map(f64::to_bits)
            );
        }
        assert_eq!(parallel.k_eff.to_bits(), serial.k_eff.to_bits());
        assert_eq!(parallel.k_history.len(), serial.k_history.len());
        for (a, b) in parallel.k_history.iter().zip(&serial.k_history) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in parallel.entropy_history.iter().zip(&serial.entropy_history) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(parallel.bank.len(), serial.bank.len());
        for (pa, pb) in parallel.bank.iter().zip(&serial.bank) {
            assert_eq!(pa.position.x.to_bits(), pb.position.x.to_bits());
            assert_eq!(pa.position.y.to_bits(), pb.position.y.to_bits());
            assert_eq!(pa.position.z.to_bits(), pb.position.z.to_bits());
            assert_eq!(pa.direction.u.to_bits(), pb.direction.u.to_bits());
            assert_eq!(pa.direction.v.to_bits(), pb.direction.v.to_bits());
            assert_eq!(pa.direction.w.to_bits(), pb.direction.w.to_bits());
            assert_eq!(pa.energy.to_bits(), pb.energy.to_bits());
            assert_eq!(pa.weight.to_bits(), pb.weight.to_bits());
        }
        Ok(())
    }
}
