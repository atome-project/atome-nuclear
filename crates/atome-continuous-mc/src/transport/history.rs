// SPDX-License-Identifier: MIT

//! # History — history-based transport loop (gold reference)
//!
//! `CpuTransport` analog surface-tracking and multi-region Woodcock
//! delta-tracking history loops (analog capture, fission channels with
//! optional secondary banking, track-length + collision + surface-current
//! estimators, counter-based per-history streams, batch statistics) with
//! analytic slab and delta-tracking parity integration tests. Eigenvalue
//! iteration lives in `eigenvalue.rs`.
//!
//! The auditable reference implementation: one history at a time, from
//! source birth to absorption or leakage. The GPU backend
//! (`atome-mc-cuda`) must reproduce its results **bitwise** on fixed
//! seeds — counter-based streams make that well-defined.
//!
//! ## Verification obligations
//!
//! - Creusot (host controller, pattern: proof-layering
//!   `CmfdController`): `run_history` terminates (variant: crossing +
//!   collision budget); `run_batch` strict progress.
//! - Kani: `check_history_loop_terminates` — symbolic multi-step loop
//!   with `kani::cover!` on each terminal outcome.
//! - Deterministic replay: same seed gives identical track sequences
//!   (CPU unit-tested and bitwise parity target for the CUDA backend).
//!
//! ## Acceptance tests
//!
//! - Infinite-medium k-inf vs analytic values.
//! - Godiva/Jezebel k-eff vs ICSBEP within combined uncertainty
//!   (Tier 1 validation).
//! - Track-length vs collision estimators agree within combined σ.

use crate::data::schema::{SecondaryDist, TemperatureTable};
use crate::data::xs::{HashedTableLookup, MacroXs, Material, TableLookup, XsLookup};
use atome_mc_kernel::count_to_f64;
use atome_mc_kernel::geometry::{
    Cell, CellOp, Direction, Geometry, PARALLEL_EPS, Point, Sense, Surface, SurfaceKind,
};
use atome_mc_kernel::rng::{Allocate, CounterRng, SplitMix64, StreamAllocator};
use atome_mc_kernel::tracking::{
    CsTracker, Hit, ParticleState, Ray, SURFACE_EPS, Tracker,
};
use atome_mc_kernel::woodcock::{
    DeltaStep, DeltaTracker, DeltaTracking, Majorant, TotalXs,
};

use crate::transport::collision::{CollisionPhysics, sample_multiplicity};
use crate::transport::error::McTransportError;
use crate::transport::source::{IsotropicSource, SourceDist, SourceSampler};
use crate::transport::tally::{
    BatchTally, EstimatorKind, TallyAccumulator, TallyRequest, TallySummary,
};
pub use crate::transport::woodcock::MAX_DELTA_STEPS;
use crate::transport::woodcock::RegionMap;

// - data structures section                                                          - //

/// One neutron's birth state.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceParticle {
    /// Starting position.
    pub position: Point,
    /// Starting direction.
    pub direction: Direction,
    /// Starting energy (eV).
    pub energy: f64,
}

/// Configuration of a transport run.
#[derive(Debug, Clone, PartialEq)]
pub struct RunConfig {
    /// Number of inactive (source-convergence) batches.
    pub inactive_batches: u32,
    /// Number of active (score-accumulating) batches.
    pub active_batches: u32,
    /// Histories per batch; strictly positive invariant.
    pub histories_per_batch: u64,
    /// Master seed for counter-based stream derivation.
    pub seed: u64,
}

impl RunConfig {
    /// Validates configuration invariants before any transport work.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] when `histories_per_batch`
    /// is zero, which would make tally normalization undefined.
    pub fn validate(&self) -> Result<(), McTransportError> {
        if self.histories_per_batch == 0 {
            return Err(McTransportError::History(
                "histories_per_batch must be positive".into(),
            ));
        }
        Ok(())
    }
}

/// Outcome of one history.
#[derive(Debug, Clone, PartialEq)]
pub enum HistoryOutcome {
    /// Absorbed (capture or fission) in cell `cell`.
    Absorbed {
        /// Absorbing cell index.
        cell: u32,
    },
    /// Leaked from the geometry.
    Leaked,
    /// Fission produced secondary bank particles.
    Fission {
        /// Fission cell index.
        cell: u32,
        /// Number of secondaries banked.
        secondaries: u32,
        /// Fission site position (secondary birth point).
        position: Point,
    },
}

/// Compact outcome of one eigenvalue history (fits in registers; avoids the
/// overlapping `ldur q0` stack copy of `HistoryOutcome::Fission`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EigenOutcome {
    Absorbed,
    Leaked,
    Fission(u32),
}

/// Scans `geo.surfaces` for the nearest positive ray intersection without
/// materializing a `Ray` struct or computing `surface.level(&past)` on
/// non-crossing collision steps (`0`-ULP bit-identical to `CsTracker`).
#[inline]
fn nearest_surface_distance(
    geo: &Geometry,
    origin: &Point,
    dir: &Direction,
) -> Option<f64> {
    let mut best: Option<f64> = None;
    for surface in &geo.surfaces {
        if let Some(t) = surface.intersect(origin, dir) {
            let better = match best {
                None => true,
                Some(best_t) => t < best_t,
            };
            if better {
                best = Some(t);
            }
        }
    }
    best
}

/// Batch-level diagnostics.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchResult {
    /// Batch index.
    pub batch: u64,
    /// k-eff estimate for this batch (eigenvalue runs).
    pub k_eff: Option<f64>,
    /// Shannon entropy of the fission source (convergence diagnostic).
    pub shannon_entropy: Option<f64>,
    /// Histories leaked in this batch (MVP addition to the scaffold).
    pub leaked: u64,
    /// Histories absorbed in this batch (MVP addition).
    pub absorbed: u64,
    /// Histories transported in this batch (MVP addition).
    pub histories: u64,
}

/// Summary of active batches in a fixed-source campaign.
#[derive(Debug, Clone, PartialEq)]
pub struct FixedSourceSummary {
    /// Active histories transported; inactive batches are excluded.
    pub histories: u64,
    /// Active histories leaked from the geometry.
    pub leaked: u64,
    /// Active histories absorbed.
    pub absorbed: u64,
    /// Leakage fraction (`leaked / histories`).
    pub leakage_fraction: f64,
    /// Tally summaries with batch statistics over active batches.
    pub tallies: Vec<TallySummary>,
}

/// Collision/energy physics model shared between CPU and GPU transport engines.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum PhysicsMode {
    /// Infinite-mass isotropic elastic scatter and constant-`nu` fission
    /// (preserves exact legacy MVP parity tests).
    #[default]
    IsoMvp,
    /// Continuous-energy elastic two-body kinematics (`AWR`), inelastic
    /// evaporation slowing down, `(n,2n)` multiplication, energy-dependent
    /// `nu_bar(E)`, and Watt prompt fission spectra (`MF=4/5/6`).
    ContinuousEnergy,
}

/// Optional continuous-energy material metadata used identically by CPU and
/// GPU solvers when [`PhysicsMode::ContinuousEnergy`] is active.
#[derive(Debug, Clone, PartialEq)]
pub struct CeMaterialData {
    /// Effective atomic mass ratio `A` for two-body elastic slowing down.
    pub effective_awr: f64,
    /// Watt prompt fission spectrum parameter `a` (`MeV`).
    pub watt_a_mev: f64,
    /// Watt prompt fission spectrum parameter `b` (`1/MeV`).
    pub watt_b_inv_mev: f64,
    /// Optional constant `nu_bar` override when no tabulated curve is present.
    pub default_nu: f64,
    /// Optional tabulated `nu_bar(E)` pairs `(energy_ev, nu)` aligned ascending.
    pub nubar_curve: Option<(Vec<f64>, Vec<f64>)>,
}

impl Default for CeMaterialData {
    fn default() -> Self {
        Self {
            effective_awr: 238.0,
            watt_a_mev: crate::transport::collision::WATT_U235_A_MEV,
            watt_b_inv_mev: crate::transport::collision::WATT_U235_B_INV_MEV,
            default_nu: 2.93,
            nubar_curve: None,
        }
    }
}

impl CeMaterialData {
    /// Evaluates `nu_bar(energy_ev)` via linear interpolation or falls back to
    /// `self.default_nu`.
    #[must_use]
    pub fn eval_nu(&self, energy_ev: f64) -> f64 {
        let Some((xs, ys)) = &self.nubar_curve else {
            return self.default_nu;
        };
        if xs.is_empty() || xs.len() != ys.len() || !energy_ev.is_finite() {
            return self.default_nu;
        }
        if xs.len() == 1 || energy_ev <= xs[0] {
            return ys[0];
        }
        let last = xs.len() - 1;
        if energy_ev >= xs[last] {
            return ys[last];
        }
        let hi = xs.partition_point(|&e| e < energy_ev).min(last);
        let lo = hi.saturating_sub(1);
        let span = xs[hi] - xs[lo];
        if span <= 0.0 || !span.is_finite() {
            return ys[lo];
        }
        let t = ((energy_ev - xs[lo]) / span).clamp(0.0, 1.0);
        ys[lo] + t * (ys[hi] - ys[lo])
    }
}

/// Immutable run context shared by all histories.
#[derive(Debug, Clone, PartialEq)]
pub struct TransportContext {
    /// Geometry under transport.
    pub geometry: Geometry,
    /// Material table (index-aligned with geometry cells).
    pub materials: Vec<Material>,
    /// Cross-section tables, index-aligned with material nuclide
    /// indices (MVP addition; the scaffold spec omitted them).
    pub tables: Vec<TemperatureTable>,
    /// External source distribution (MVP addition).
    pub source: SourceDist,
    /// Run configuration.
    pub config: RunConfig,
}

// - traits section                                                                   - //

/// History-based transport loop.
///
/// Deviation from the scaffold spec: methods take `&mut self` — tally
/// accumulation and outcome counting are mutable run state.
pub trait HistoryLoop {
    /// Transports one history from `birth` to termination in
    /// fixed-source mode (fission channels degrade to capture; see
    /// [`CollisionPhysics::sample`]).
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] on tracking failure
    /// (lost particle, crossing/collision-budget exhaustion).
    fn run_history(
        &mut self,
        ctx: &TransportContext,
        birth: &SourceParticle,
        rng: &mut SplitMix64,
    ) -> Result<HistoryOutcome, McTransportError> {
        self.run_history_with_fission(ctx, birth, rng, None)
    }

    /// Transports one history from `birth` to termination with an
    /// optional constant fission neutron yield. When `fission_nu` is
    /// `Some`, fission-channel collisions return
    /// [`HistoryOutcome::Fission`] carrying the site position and
    /// sampled multiplicity for secondary banking (eigenvalue runs).
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] on tracking failure
    /// (lost particle, crossing/collision-budget exhaustion) and
    /// [`McTransportError::Collision`] on physics sampling failures.
    fn run_history_with_fission(
        &mut self,
        ctx: &TransportContext,
        birth: &SourceParticle,
        rng: &mut SplitMix64,
        fission_nu: Option<f64>,
    ) -> Result<HistoryOutcome, McTransportError>;

    /// Runs one full batch and returns batch-level diagnostics.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] when any history fails.
    fn run_batch(
        &mut self,
        ctx: &TransportContext,
        batch: u64,
    ) -> Result<BatchResult, McTransportError>;
}

// - constants and cache structures section                                           - //

/// Collision budget per history (MVP guard against pathological
/// scatter loops; becomes the Creusot termination variant later).
pub const MAX_COLLISIONS_PER_HISTORY: u32 = 10_000;

/// Random words reserved per history (shared with future GPU backends).
///
/// The current loop needs at most four draws per collision, one per
/// surface crossing, and four source/terminal slack draws. A terminal
/// fission adds one multiplicity draw plus two isotropy draws per
/// banked secondary (at most `2 * (floor(MAX_FISSION_NU) + 1) = 34`
/// with the MVP ν cap), sampled from the same stream by the eigenvalue
/// loop: `4 * 10_000 + 10_000 + 4 + 1 + 34 = 50_039 < 65_536`.
/// Exhaustion still fails closed if a future physics change
/// invalidates this bound.
pub const HISTORY_RNG_STRIDE: u64 = 65_536;

/// Cached macroscopic cross sections plus precomputed channel probabilities
/// for one `(cell, energy.to_bits())` pair within an immutable
/// [`TransportContext`].
#[derive(Debug, Clone)]
struct CachedMacroXs {
    cell: u32,
    energy_bits: u64,
    macro_xs: MacroXs,
    p_fission: f64,
    p_absorb: f64,
}

/// Batch-scoped 4-entry direct-mapped cache for pure macroscopic cross-section
/// lookups keyed by exact `(cell, energy.to_bits())` within one immutable
/// [`TransportContext`]. Four slots prevent multi-region thrashing across
/// adjacent cells in heterogeneous slabs and reflected cores.
#[derive(Debug, Clone, Default)]
pub(crate) struct StepXsCache {
    macro_entries: [Option<CachedMacroXs>; 4],
    mt_entries: [Option<(u32, u64, u32, f64)>; 4],
}

/// Precomputed outer-boundary evaluator for Woodcock delta-tracking that skips
/// internal region surfaces and avoids repeated `Box<Cell>` tree traversals
/// while remaining 100% bit-identical to `geo.root` containment and surface
/// intersection.
enum OuterBounds {
    /// Axis-aligned x-slab root: `Intersection(Plane(+x, d_lo)+, Plane(+x, d_hi)-)`.
    SlabX {
        s_lo: usize,
        s_hi: usize,
        d_lo: f64,
        d_hi: f64,
    },
    /// Single-sphere outer boundary: `Region(surface, Negative)`.
    Sphere { surface: usize },
    /// General CSG outer boundary scanning only surfaces referenced by `geo.root`.
    General { root_surfaces: Vec<usize> },
}

impl OuterBounds {
    fn from_geometry(geo: &Geometry) -> Self {
        if let Cell::Op {
            op: CellOp::Intersection,
            left,
            right,
        } = &geo.root
            && let (
                Cell::Region {
                    surface: s_lo,
                    sense: Sense::Positive,
                },
                Cell::Region {
                    surface: s_hi,
                    sense: Sense::Negative,
                },
            ) = (left.as_ref(), right.as_ref())
            && let (Some(SurfaceKind::Plane(p_lo)), Some(SurfaceKind::Plane(p_hi))) =
                (geo.surfaces.get(*s_lo), geo.surfaces.get(*s_hi))
        {
            let c0 = p_lo.coeffs();
            let c1 = p_hi.coeffs();
            if c0[0].to_bits() == 1.0_f64.to_bits()
                && c0[1].to_bits() == 0.0_f64.to_bits()
                && c0[2].to_bits() == 0.0_f64.to_bits()
                && c1[0].to_bits() == 1.0_f64.to_bits()
                && c1[1].to_bits() == 0.0_f64.to_bits()
                && c1[2].to_bits() == 0.0_f64.to_bits()
            {
                return Self::SlabX {
                    s_lo: *s_lo,
                    s_hi: *s_hi,
                    d_lo: c0[3],
                    d_hi: c1[3],
                };
            }
        }
        if let Cell::Region {
            surface,
            sense: Sense::Negative,
        } = &geo.root
            && matches!(geo.surfaces.get(*surface), Some(SurfaceKind::Sphere(_)))
        {
            return Self::Sphere { surface: *surface };
        }
        let mut root_surfaces = Vec::new();
        Self::collect_surfaces(&geo.root, &mut root_surfaces);
        root_surfaces.sort_unstable();
        root_surfaces.dedup();
        Self::General { root_surfaces }
    }

    fn collect_surfaces(cell: &Cell, out: &mut Vec<usize>) {
        match cell {
            Cell::Region { surface, .. } => out.push(*surface),
            Cell::Op { left, right, .. } => {
                Self::collect_surfaces(left, out);
                Self::collect_surfaces(right, out);
            }
            Cell::Not { cell } => Self::collect_surfaces(cell, out),
        }
    }

    #[inline]
    fn contains(&self, geo: &Geometry, p: &Point) -> bool {
        match self {
            Self::SlabX { d_lo, d_hi, .. } => {
                p.y.is_finite()
                    && p.z.is_finite()
                    && p.x + *d_lo > 0.0
                    && p.x + *d_hi < 0.0
            }
            Self::Sphere { surface } => {
                geo.surfaces.get(*surface).is_some_and(|s| s.level(p) < 0.0)
            }
            Self::General { .. } => geo.root.contains(geo, p),
        }
    }

    /// Nearest ray intersection that exits `geo.root`, bit-identical to
    /// scanning all surfaces against `geo.root.contains`.
    #[inline]
    fn exit_hit(&self, geo: &Geometry, origin: &Point, dir: &Direction) -> Option<Hit> {
        match self {
            Self::SlabX {
                s_lo,
                s_hi,
                d_lo,
                d_hi,
            } => {
                if origin.y.is_finite()
                    && origin.z.is_finite()
                    && dir.v.is_finite()
                    && dir.w.is_finite()
                    && origin.x + *d_lo > 0.0
                    && origin.x + *d_hi < 0.0
                {
                    if dir.u.abs() < PARALLEL_EPS {
                        return None;
                    }
                    let (surface, d) = if dir.u > 0.0 {
                        (*s_hi, *d_hi)
                    } else {
                        (*s_lo, *d_lo)
                    };
                    let t = -(origin.x + d) / dir.u;
                    if t > 0.0 {
                        let eps = SURFACE_EPS * t.max(1.0);
                        let past_x = origin.x + (t + eps) * dir.u;
                        if !(past_x + *d_lo > 0.0 && past_x + *d_hi < 0.0) {
                            let sense = if past_x + d > 0.0 {
                                Sense::Positive
                            } else {
                                Sense::Negative
                            };
                            return Some(Hit {
                                distance: t,
                                surface,
                                sense,
                            });
                        }
                    }
                    return None;
                }
                self.exit_hit_over_indices(geo, &[*s_lo, *s_hi], origin, dir)
            }
            Self::Sphere { surface } => {
                self.exit_hit_over_indices(geo, &[*surface], origin, dir)
            }
            Self::General { root_surfaces } => {
                self.exit_hit_over_indices(geo, root_surfaces, origin, dir)
            }
        }
    }

    #[inline]
    fn exit_hit_over_indices(
        &self,
        geo: &Geometry,
        indices: &[usize],
        origin: &Point,
        dir: &Direction,
    ) -> Option<Hit> {
        let mut best: Option<(f64, usize, Sense)> = None;
        for &index in indices {
            let Some(surface) = geo.surfaces.get(index) else {
                continue;
            };
            let Some(t) = surface.intersect(origin, dir) else {
                continue;
            };
            if best.is_some_and(|(best_t, _, _)| t >= best_t) {
                continue;
            }
            let eps = SURFACE_EPS * t.max(1.0);
            let past = origin.offset(dir, t + eps);
            if self.contains(geo, &past) {
                continue;
            }
            let sense = if surface.level(&past) > 0.0 {
                Sense::Positive
            } else {
                Sense::Negative
            };
            best = Some((t, index, sense));
        }
        best.map(|(distance, surface, sense)| Hit {
            distance,
            surface,
            sense,
        })
    }
}

/// Borrowed Woodcock majorant, total-xs, and outer-boundary evaluator passed
/// to the inner delta loop.
struct DeltaTarget<'a, T: TotalXs> {
    majorant: &'a Majorant,
    total_xs: &'a T,
    outer: &'a OuterBounds,
}

/// Minimum table grid length to automatically build a [`HashedTableLookup`].
pub(crate) const HASH_LOOKUP_MIN_GRID_LEN: usize = 128;

/// Builds a [`HashedTableLookup`] when any table has at least
/// [`HASH_LOOKUP_MIN_GRID_LEN`] grid points.
pub(crate) fn maybe_build_hashed_lookup(
    tables: &[TemperatureTable],
) -> Option<HashedTableLookup> {
    if tables
        .iter()
        .any(|t| t.grid.len() >= HASH_LOOKUP_MIN_GRID_LEN)
    {
        HashedTableLookup::build_default(tables).ok()
    } else {
        None
    }
}

/// Computes the balanced contiguous history range `[start, end)` for worker
/// `tid` in `0..threads`.
#[inline]
pub(crate) fn partition_history_range(
    total: u64,
    threads: usize,
    tid: usize,
) -> (u64, u64) {
    let t_u64 = u64::try_from(threads.max(1)).unwrap_or(1);
    let id_u64 = u64::try_from(tid).unwrap_or(0);
    let base = total / t_u64;
    let rem = total % t_u64;
    let start = id_u64 * base + id_u64.min(rem);
    let len = base + u64::from(id_u64 < rem);
    (start, start + len)
}

/// Per-worker accumulator for deterministic multi-core fixed-source batches.
struct BatchWorkerResult {
    leaked: u64,
    absorbed: u64,
    histories: u64,
    /// Per-history tally scores laid out as `[(h - start) * n_tallies + t]`.
    /// Empty when `n_tallies == 0`.
    scores: Vec<f64>,
    delta_tracker: DeltaTracker,
}

/// CPU fixed-source transport (impl target for [`HistoryLoop`]).
///
/// Holds the mutable run state: current-batch tally accumulator,
/// batch-statistics log, optional multi-region cell partition, Woodcock
/// delta-tracking diagnostics, worker thread count, and active-batch outcome
/// counters. Every `(batch, history)` receives a checked disjoint counter
/// range from [`StreamAllocator`]; the master seed is passed to
/// [`SplitMix64::from_range`], never XOR-ed into private RNG state.
#[derive(Debug, Clone)]
pub struct CpuTransport {
    tracker: CsTracker,
    delta_tracker: DeltaTracker,
    max_delta_steps: Option<u32>,
    regions: Option<RegionMap>,
    lookup: TableLookup,
    tallies: BatchTally,
    /// Per-batch unnormalized score sums index-aligned with `tallies.requests()`.
    batch_sums: Vec<f64>,
    scores_buf: Vec<f64>,
    leaked: u64,
    absorbed: u64,
    histories: u64,
    threads: usize,
}

impl Default for CpuTransport {
    fn default() -> Self {
        Self {
            tracker: CsTracker,
            delta_tracker: DeltaTracker::default(),
            max_delta_steps: None,
            regions: None,
            lookup: TableLookup,
            tallies: BatchTally::default(),
            batch_sums: Vec::new(),
            scores_buf: Vec::new(),
            leaked: 0,
            absorbed: 0,
            histories: 0,
            threads: 1,
        }
    }
}

// - cpu transport implementation section                                             - //

impl CpuTransport {
    /// Creates a transport with no tallies registered.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Attaches a multi-region [`RegionMap`] for multi-cell analog and
    /// Woodcock delta-tracking runs.
    #[must_use]
    pub fn with_regions(mut self, regions: RegionMap) -> Self {
        self.regions = Some(regions);
        self
    }

    /// Replaces or clears the optional multi-region [`RegionMap`].
    pub fn set_regions(&mut self, regions: Option<RegionMap>) {
        self.regions = regions;
    }

    /// Sets a custom per-history Woodcock delta-step budget (defaults to
    /// [`MAX_DELTA_STEPS`]).
    #[must_use]
    pub fn with_max_delta_steps(mut self, max_steps: u32) -> Self {
        self.max_delta_steps = Some(max_steps);
        self
    }

    /// Sets the worker thread count for deterministic parallel batch transport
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

    /// Returns Woodcock delta-tracking diagnostics accumulated so far
    /// (`real_collisions`, `virtual_collisions`, `boundary_events`,
    /// `virtual_fraction`).
    #[must_use]
    pub fn delta_tracker(&self) -> &DeltaTracker {
        &self.delta_tracker
    }

    /// Locates the cell containing `point`, honoring the optional
    /// [`RegionMap`] when configured and falling back to single-cell
    /// [`Tracker::locate`] otherwise.
    #[inline]
    fn locate_cell(&self, geometry: &Geometry, point: &Point) -> Option<u32> {
        match &self.regions {
            Some(regions) => regions.locate(geometry, point),
            None => self.tracker.locate(geometry, point),
        }
    }

    /// Registers a tally request before a run.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Tally`] on duplicate registration.
    pub fn register_tally(&mut self, req: &TallyRequest) -> Result<(), McTransportError> {
        self.tallies.register(req)?;
        self.batch_sums.resize(self.tallies.len(), 0.0);
        Ok(())
    }

    /// Active histories transported so far.
    #[must_use]
    pub fn histories(&self) -> u64 {
        self.histories
    }

    /// Active histories leaked so far.
    #[must_use]
    pub fn leaked(&self) -> u64 {
        self.leaked
    }

    /// Active histories absorbed so far.
    #[must_use]
    pub fn absorbed(&self) -> u64 {
        self.absorbed
    }

    /// Runs the full fixed-source campaign (inactive + active batches)
    /// and returns outcome counts plus tally summaries.
    ///
    /// ```
    /// use atome_continuous_mc::data::toy;
    /// use atome_mc_kernel::geometry::{Direction, Geometry, Point};
    /// use atome_continuous_mc::transport::history::{CpuTransport, RunConfig, TransportContext};
    /// use atome_continuous_mc::transport::source::SourceDist;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let ctx = TransportContext {
    ///     geometry: Geometry::slab_x(toy::TOY_SLAB_THICKNESS)?,
    ///     materials: vec![toy::slab_material()],
    ///     tables: vec![toy::absorber_table()?],
    ///     source: SourceDist::Beam {
    ///         position: Point::new(1e-6, 0.0, 0.0),
    ///         direction: Direction::new(1.0, 0.0, 0.0)?,
    ///         energy: toy::TOY_SOURCE_ENERGY,
    ///     },
    ///     config: RunConfig {
    ///         inactive_batches: 0,
    ///         active_batches: 2,
    ///         histories_per_batch: 64,
    ///         seed: 7,
    ///     },
    /// };
    /// let summary = CpuTransport::new().run_fixed_source(&ctx)?;
    /// assert_eq!(summary.histories, 128);
    /// assert_eq!(summary.leaked + summary.absorbed, 128);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] when any history fails.
    pub fn run_fixed_source(
        &mut self,
        ctx: &TransportContext,
    ) -> Result<FixedSourceSummary, McTransportError> {
        self.run_fixed_source_campaign(ctx, |this, batch, hashed| {
            this.run_batch_with_hash(ctx, batch, hashed)
        })
    }

    /// Shared fixed-source campaign driver (validation, tally reservation,
    /// optional hash-grid construction, batch loop, and summary).
    fn run_fixed_source_campaign(
        &mut self,
        ctx: &TransportContext,
        mut run_batch: impl FnMut(
            &mut Self,
            u64,
            Option<&HashedTableLookup>,
        ) -> Result<BatchResult, McTransportError>,
    ) -> Result<FixedSourceSummary, McTransportError> {
        ctx.config.validate()?;
        if let Ok(active_cap) = usize::try_from(ctx.config.active_batches) {
            self.tallies.reserve_batches(active_cap);
        }
        let hashed = maybe_build_hashed_lookup(&ctx.tables);
        let total_batches =
            u64::from(ctx.config.inactive_batches) + u64::from(ctx.config.active_batches);
        for batch in 0..total_batches {
            let _ = run_batch(self, batch, hashed.as_ref())?;
        }
        Ok(self.build_fixed_source_summary())
    }

    /// Accumulates active-batch counters and normalizes per-batch tally scores
    /// into [`BatchTally`], reusing `self.scores_buf` to avoid allocation.
    fn record_active_batch(
        &mut self,
        ctx: &TransportContext,
        histories: u64,
        leaked: u64,
        absorbed: u64,
    ) -> Result<(), McTransportError> {
        self.histories = self.histories.saturating_add(histories);
        self.leaked = self.leaked.saturating_add(leaked);
        self.absorbed = self.absorbed.saturating_add(absorbed);
        let normalization = count_to_f64(ctx.config.histories_per_batch);
        self.scores_buf.clear();
        self.scores_buf.reserve(self.tallies.len());
        for idx in 0..self.tallies.len() {
            let raw = self.batch_sums.get(idx).copied().unwrap_or(0.0);
            self.scores_buf.push(raw / normalization);
        }
        self.tallies.record_batch(&self.scores_buf)
    }

    /// Builds a [`FixedSourceSummary`] from the accumulated active-batch state.
    fn build_fixed_source_summary(&self) -> FixedSourceSummary {
        let leakage_fraction = if self.histories == 0 {
            0.0
        } else {
            count_to_f64(self.leaked) / count_to_f64(self.histories)
        };
        FixedSourceSummary {
            histories: self.histories,
            leaked: self.leaked,
            absorbed: self.absorbed,
            leakage_fraction,
            tallies: self.tallies.summarize(),
        }
    }

    /// Material for a cell (index-aligned with `ctx.materials`).
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] when the cell has no
    /// material.
    #[inline]
    fn material_for(
        ctx: &TransportContext,
        cell: u32,
    ) -> Result<&Material, McTransportError> {
        let index = usize::try_from(cell)
            .map_err(|_| McTransportError::History("cell index overflow".into()))?;
        ctx.materials.get(index).ok_or_else(|| {
            McTransportError::History(format!("no material for cell {cell}"))
        })
    }

    /// Macro xs (and precomputed collision channel thresholds) for the
    /// particle's current cell and energy, using the batch-scoped cache
    /// when `(cell, energy.to_bits())` matches.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] on lookup failure.
    #[inline]
    fn macro_xs_cached(
        lookup: TableLookup,
        hashed: Option<&HashedTableLookup>,
        ctx: &TransportContext,
        cell: u32,
        energy: f64,
        cache: &mut StepXsCache,
    ) -> Result<(MacroXs, f64, f64), McTransportError> {
        let energy_bits = energy.to_bits();
        let slot = usize::try_from(cell & 3).unwrap_or(0);
        if let Some(ref entry) = cache.macro_entries[slot]
            && entry.cell == cell
            && entry.energy_bits == energy_bits
        {
            return Ok((entry.macro_xs.clone(), entry.p_fission, entry.p_absorb));
        }
        let material = Self::material_for(ctx, cell)?;
        let xs = match hashed {
            Some(h) => h.macro_xs(material, &ctx.tables, energy),
            None => lookup.macro_xs(material, &ctx.tables, energy),
        }
        .map_err(|err| McTransportError::History(format!("xs lookup: {err}")))?;
        let (p_fission, p_absorb) = if xs.total > 0.0 {
            let fission = xs.fission.unwrap_or(0.0).clamp(0.0, xs.absorption);
            let capture = (xs.absorption - fission).clamp(0.0, xs.total);
            let pf = (fission / xs.total).clamp(0.0, 1.0);
            let pc = (capture / xs.total).clamp(0.0, 1.0);
            (pf, (pf + pc).min(1.0))
        } else {
            (0.0, 0.0)
        };
        cache.macro_entries[slot] = Some(CachedMacroXs {
            cell,
            energy_bits,
            macro_xs: xs.clone(),
            p_fission,
            p_absorb,
        });
        Ok((xs, p_fission, p_absorb))
    }

    /// Reaction-channel macro xs using the batch-scoped cache when
    /// `(cell, energy.to_bits(), reaction)` matches.
    #[allow(
        clippy::too_many_arguments,
        reason = "hot xs helper avoids heap-allocating parameter structs"
    )]
    #[inline]
    fn macro_xs_mt_cached(
        lookup: TableLookup,
        hashed: Option<&HashedTableLookup>,
        ctx: &TransportContext,
        cell: u32,
        reaction: u32,
        energy: f64,
        cache: &mut StepXsCache,
        err_prefix: &str,
    ) -> Result<f64, McTransportError> {
        let energy_bits = energy.to_bits();
        let slot = usize::try_from(cell & 3).unwrap_or(0);
        if let Some((c_cell, c_bits, c_mt, c_val)) = cache.mt_entries[slot]
            && c_cell == cell
            && c_bits == energy_bits
            && c_mt == reaction
        {
            return Ok(c_val);
        }
        let material = Self::material_for(ctx, cell)?;
        let xs = match hashed {
            Some(h) => h.macro_xs_mt(material, &ctx.tables, reaction, energy),
            None => lookup.macro_xs_mt(material, &ctx.tables, reaction, energy),
        }
        .map_err(|err| McTransportError::Tally(format!("{err_prefix}: {err}")))?;
        cache.mt_entries[slot] = Some((cell, energy_bits, reaction, xs));
        Ok(xs)
    }

    /// Track-length contributions for registered tallies matching the
    /// particle's current cell (single energy bin 0 in the MVP).
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError`] on material or xs lookup failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "hot tally helper borrows slices directly without allocation"
    )]
    #[inline]
    fn score_track_length(
        requests: &[TallyRequest],
        batch_sums: &mut [f64],
        lookup: TableLookup,
        hashed: Option<&HashedTableLookup>,
        ctx: &TransportContext,
        state: &ParticleState,
        path: f64,
        cache: &mut StepXsCache,
    ) -> Result<(), McTransportError> {
        for (req, sum) in requests.iter().zip(batch_sums.iter_mut()) {
            if req.kind != EstimatorKind::TrackLength
                || req.id.cell != state.cell
                || req.id.energy_bin != 0
            {
                continue;
            }
            let xs = Self::macro_xs_mt_cached(
                lookup,
                hashed,
                ctx,
                state.cell,
                req.id.reaction,
                state.energy,
                cache,
                "track-length xs",
            )?;
            *sum += state.weight * path * xs;
        }
        Ok(())
    }

    /// Collision-estimator contributions at a collision site.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError`] on material or xs lookup failure.
    #[allow(
        clippy::too_many_arguments,
        reason = "hot tally helper borrows slices directly without allocation"
    )]
    #[inline]
    fn score_collision(
        requests: &[TallyRequest],
        batch_sums: &mut [f64],
        lookup: TableLookup,
        hashed: Option<&HashedTableLookup>,
        ctx: &TransportContext,
        state: &ParticleState,
        macro_xs: &MacroXs,
        cache: &mut StepXsCache,
    ) -> Result<(), McTransportError> {
        for (req, sum) in requests.iter().zip(batch_sums.iter_mut()) {
            if req.kind != EstimatorKind::Collision
                || req.id.cell != state.cell
                || req.id.energy_bin != 0
            {
                continue;
            }
            let xs = Self::macro_xs_mt_cached(
                lookup,
                hashed,
                ctx,
                state.cell,
                req.id.reaction,
                state.energy,
                cache,
                "collision xs",
            )?;
            if macro_xs.total > 0.0 {
                *sum += state.weight * xs / macro_xs.total;
            }
        }
        Ok(())
    }

    /// Surface-current contributions for registered current tallies
    /// matching the crossed surface. MVP convention: the surface arena
    /// index rides in `TallyId.reaction` for `SurfaceCurrent` requests.
    /// Called before the crossing so the exited cell and the hit sense
    /// are scored.
    #[inline]
    fn score_surface_current(
        requests: &[TallyRequest],
        batch_sums: &mut [f64],
        state: &ParticleState,
        hit: &Hit,
    ) {
        if !state.weight.is_finite() || state.weight <= 0.0 {
            return;
        }
        let contribution = match hit.sense {
            Sense::Positive => state.weight,
            Sense::Negative => -state.weight,
        };
        for (req, sum) in requests.iter().zip(batch_sums.iter_mut()) {
            if req.kind != EstimatorKind::SurfaceCurrent
                || req.id.cell != state.cell
                || req.id.energy_bin != 0
            {
                continue;
            }
            let surface = usize::try_from(req.id.reaction).unwrap_or(usize::MAX);
            if surface != hit.surface {
                continue;
            }
            *sum += contribution;
        }
    }

    /// Scores track-length and surface-current tallies for a boundary
    /// crossing, then advances `state` across `hit`. Returns `Ok(true)`
    /// when the particle remains inside the geometry, `Ok(false)` on leak.
    #[inline]
    fn handle_boundary_crossing(
        &self,
        ctx: &TransportContext,
        state: &mut ParticleState,
        hit: &Hit,
        xs_cache: &mut StepXsCache,
        hashed: Option<&HashedTableLookup>,
        batch_sums: &mut [f64],
    ) -> Result<bool, McTransportError> {
        let requests = self.tallies.requests();
        if !requests.is_empty() && !batch_sums.is_empty() {
            Self::score_track_length(
                requests,
                batch_sums,
                self.lookup,
                hashed,
                ctx,
                state,
                hit.distance,
                xs_cache,
            )?;
            Self::score_surface_current(requests, batch_sums, state, hit);
        }
        match self.tracker.cross_surface(&ctx.geometry, state, hit) {
            Ok(Some(_)) => {
                if let Some(regions) = &self.regions {
                    let Some(next_cell) = regions.locate(&ctx.geometry, &state.position)
                    else {
                        return Ok(false);
                    };
                    state.cell = next_cell;
                }
                Ok(true)
            }
            Ok(None) => Ok(false),
            Err(err) => Err(McTransportError::History(format!("cross_surface: {err}"))),
        }
    }

    /// Scores track-length and collision tallies for a collision step and
    /// advances `state.position` to the collision site.
    #[allow(
        clippy::too_many_arguments,
        reason = "hot collision helper borrows slices directly without allocation"
    )]
    #[inline]
    fn advance_and_score_collision(
        &self,
        ctx: &TransportContext,
        state: &mut ParticleState,
        distance: f64,
        macro_xs: &MacroXs,
        xs_cache: &mut StepXsCache,
        hashed: Option<&HashedTableLookup>,
        batch_sums: &mut [f64],
    ) -> Result<(), McTransportError> {
        let requests = self.tallies.requests();
        if !requests.is_empty() && !batch_sums.is_empty() {
            Self::score_track_length(
                requests,
                batch_sums,
                self.lookup,
                hashed,
                ctx,
                state,
                distance,
                xs_cache,
            )?;
        }
        state.position = state.position.offset(&state.direction, distance);
        if !requests.is_empty() && !batch_sums.is_empty() {
            Self::score_collision(
                requests,
                batch_sums,
                self.lookup,
                hashed,
                ctx,
                state,
                macro_xs,
                xs_cache,
            )?;
        }
        Ok(())
    }

    /// Core history loop borrowing registered requests in place (zero
    /// per-history heap allocation) and reusing a batch-scoped XS cache.
    #[allow(
        clippy::too_many_arguments,
        reason = "shared read-only history loop enables zero-unsafe thread::scope"
    )]
    pub(crate) fn run_history_with_accum(
        &self,
        ctx: &TransportContext,
        birth: &SourceParticle,
        rng: &mut SplitMix64,
        fission_nu: Option<f64>,
        xs_cache: &mut StepXsCache,
        hashed: Option<&HashedTableLookup>,
        batch_sums: &mut [f64],
    ) -> Result<HistoryOutcome, McTransportError> {
        let cell = self
            .locate_cell(&ctx.geometry, &birth.position)
            .ok_or_else(|| {
                McTransportError::Source("birth point outside geometry".into())
            })?;
        let mut state = ParticleState::new(
            birth.position.clone(),
            birth.direction.clone(),
            birth.energy,
            1.0,
            cell,
        )
        .map_err(|err| McTransportError::History(format!("birth state: {err}")))?;
        let mut collisions = 0_u32;
        loop {
            let (macro_xs, p_fission, p_absorb) = Self::macro_xs_cached(
                self.lookup,
                hashed,
                ctx,
                state.cell,
                state.energy,
                xs_cache,
            )?;
            let ray = Ray {
                origin: state.position.clone(),
                dir: state.direction.clone(),
            };
            let boundary = self.tracker.distance_to_boundary(&ctx.geometry, &ray);
            if macro_xs.total <= 0.0 {
                // Void cell: no collision possible; fly to the boundary.
                let Some(hit) = boundary else {
                    return Ok(HistoryOutcome::Leaked);
                };
                if !self.handle_boundary_crossing(
                    ctx, &mut state, &hit, xs_cache, hashed, batch_sums,
                )? {
                    return Ok(HistoryOutcome::Leaked);
                }
                continue;
            }
            // Analog collision distance: s = -ln(1 - r) / Sigma_t.
            let r = rng
                .next_f64()
                .map_err(|err| McTransportError::History(format!("rng: {err}")))?;
            let collision_distance = -(1.0 - r).ln() / macro_xs.total;
            if let Some(hit) = boundary
                && hit.distance < collision_distance
            {
                if !self.handle_boundary_crossing(
                    ctx, &mut state, &hit, xs_cache, hashed, batch_sums,
                )? {
                    return Ok(HistoryOutcome::Leaked);
                }
                continue;
            }
            // Collision first (or no boundary ahead).
            self.advance_and_score_collision(
                ctx,
                &mut state,
                collision_distance,
                &macro_xs,
                xs_cache,
                hashed,
                batch_sums,
            )?;
            collisions = collisions.saturating_add(1);
            if collisions >= MAX_COLLISIONS_PER_HISTORY {
                return Err(McTransportError::History(
                    "collision budget exhausted".into(),
                ));
            }
            let draw = rng
                .next_f64()
                .map_err(|err| McTransportError::Collision(format!("rng: {err}")))?;
            if draw < p_fission {
                match fission_nu {
                    Some(nu) => {
                        let secondaries = sample_multiplicity(nu, rng)?;
                        return Ok(HistoryOutcome::Fission {
                            cell: state.cell,
                            secondaries,
                            position: state.position.clone(),
                        });
                    }
                    None => return Ok(HistoryOutcome::Absorbed { cell: state.cell }),
                }
            } else if draw < p_absorb {
                return Ok(HistoryOutcome::Absorbed { cell: state.cell });
            }
            // MVP: infinite-mass isotropic elastic scatter, energy unchanged.
            let (_, direction) =
                self.sample_secondary(&SecondaryDist::TwoBody, state.energy, rng)?;
            state.direction = direction;
        }
    }

    /// Zero-copy eigenvalue history loop avoiding `SourceParticle`, `Ray`, and
    /// `HistoryOutcome::Fission` stack copies (`STLF`-clean) while staying
    /// `0`-ULP bit-identical to [`Self::run_history_with_accum`] with empty
    /// tally accumulators.
    #[allow(
        clippy::too_many_arguments,
        reason = "register-friendly eigenvalue loop eliminates stack STLF hazards"
    )]
    pub(crate) fn run_history_eigen_fast(
        &self,
        ctx: &TransportContext,
        pos: &Point,
        dir: &Direction,
        energy: f64,
        rng: &mut SplitMix64,
        fission_nu: f64,
        xs_cache: &mut StepXsCache,
        hashed: Option<&HashedTableLookup>,
        out_pos: &mut Point,
    ) -> Result<EigenOutcome, McTransportError> {
        let mut cell = self.locate_cell(&ctx.geometry, pos).ok_or_else(|| {
            McTransportError::Source("birth point outside geometry".into())
        })?;
        if !energy.is_finite() || energy <= 0.0 {
            return Err(McTransportError::History(
                "birth state: tracking error: non-positive or non-finite energy/weight"
                    .into(),
            ));
        }
        let mut cur_pos = Point::new(pos.x, pos.y, pos.z);
        let mut cur_dir = Direction {
            u: dir.u,
            v: dir.v,
            w: dir.w,
        };
        let mut crossings = 0_u32;
        let mut collisions = 0_u32;
        loop {
            let (macro_xs, p_fission, p_absorb) =
                Self::macro_xs_cached(self.lookup, hashed, ctx, cell, energy, xs_cache)?;
            let boundary = nearest_surface_distance(&ctx.geometry, &cur_pos, &cur_dir);
            if macro_xs.total <= 0.0 {
                let Some(hit_t) = boundary else {
                    return Ok(EigenOutcome::Leaked);
                };
                if crossings >= atome_mc_kernel::tracking::MAX_SURFACE_CROSSINGS {
                    return Err(McTransportError::History(
                        "cross_surface: tracking error: surface-crossing budget exhausted"
                            .into(),
                    ));
                }
                if !hit_t.is_finite() || hit_t <= 0.0 {
                    return Err(McTransportError::History(
                        "cross_surface: tracking error: invalid boundary hit distance"
                            .into(),
                    ));
                }
                crossings += 1;
                let eps = SURFACE_EPS * hit_t.max(1.0);
                cur_pos = cur_pos.offset(&cur_dir, hit_t + eps);
                let Some(next_cell) = self.locate_cell(&ctx.geometry, &cur_pos) else {
                    return Ok(EigenOutcome::Leaked);
                };
                cell = next_cell;
                continue;
            }
            let r = rng
                .next_f64()
                .map_err(|err| McTransportError::History(format!("rng: {err}")))?;
            let collision_distance = -(1.0 - r).ln() / macro_xs.total;
            if let Some(hit_t) = boundary
                && hit_t < collision_distance
            {
                if crossings >= atome_mc_kernel::tracking::MAX_SURFACE_CROSSINGS {
                    return Err(McTransportError::History(
                        "cross_surface: tracking error: surface-crossing budget exhausted"
                            .into(),
                    ));
                }
                if !hit_t.is_finite() || hit_t <= 0.0 {
                    return Err(McTransportError::History(
                        "cross_surface: tracking error: invalid boundary hit distance"
                            .into(),
                    ));
                }
                crossings += 1;
                let eps = SURFACE_EPS * hit_t.max(1.0);
                cur_pos = cur_pos.offset(&cur_dir, hit_t + eps);
                let Some(next_cell) = self.locate_cell(&ctx.geometry, &cur_pos) else {
                    return Ok(EigenOutcome::Leaked);
                };
                cell = next_cell;
                continue;
            }
            cur_pos = cur_pos.offset(&cur_dir, collision_distance);
            collisions = collisions.saturating_add(1);
            if collisions >= MAX_COLLISIONS_PER_HISTORY {
                return Err(McTransportError::History(
                    "collision budget exhausted".into(),
                ));
            }
            let draw = rng
                .next_f64()
                .map_err(|err| McTransportError::Collision(format!("rng: {err}")))?;
            if draw < p_fission {
                let secondaries = sample_multiplicity(fission_nu, rng)?;
                *out_pos = cur_pos;
                return Ok(EigenOutcome::Fission(secondaries));
            }
            if draw < p_absorb {
                return Ok(EigenOutcome::Absorbed);
            }
            let (_, next_dir) =
                self.sample_secondary(&SecondaryDist::TwoBody, energy, rng)?;
            cur_dir = next_dir;
        }
    }

    /// Handles a [`DeltaStep::Boundary`] event by scoring surface current
    /// on the exited cell and crossing the outer surface.
    ///
    /// Invariant: [`DeltaTracking::step`] leaves `state.position` untouched
    /// when returning [`DeltaStep::Boundary`], so `outer_hit.distance` is
    /// still measured from `state.position`.
    #[inline]
    fn handle_delta_boundary(
        &self,
        ctx: &TransportContext,
        state: &mut ParticleState,
        outer_hit: Option<&Hit>,
        batch_sums: &mut [f64],
    ) -> Result<bool, McTransportError> {
        let Some(hit) = outer_hit else {
            return Ok(false);
        };
        let requests = self.tallies.requests();
        if !requests.is_empty() && !batch_sums.is_empty() {
            let eps = SURFACE_EPS * hit.distance.max(1.0);
            let before = state
                .position
                .offset(&state.direction, (hit.distance - eps).max(0.0));
            if let Some(exit_cell) = self.locate_cell(&ctx.geometry, &before) {
                state.cell = exit_cell;
            }
            Self::score_surface_current(requests, batch_sums, state, hit);
        }
        match self.tracker.cross_surface(&ctx.geometry, state, hit) {
            Ok(Some(_)) => match self.locate_cell(&ctx.geometry, &state.position) {
                Some(cell) => {
                    state.cell = cell;
                    Ok(true)
                }
                None => Ok(false),
            },
            Ok(None) => Ok(false),
            Err(err) => Err(McTransportError::History(format!("cross_surface: {err}"))),
        }
    }

    /// Handles an accepted real collision during Woodcock delta-tracking:
    /// locates the cell, scores collision-estimator tallies, and samples
    /// the reaction channel and secondary direction.
    #[allow(
        clippy::too_many_arguments,
        reason = "shared read-only collision handler enables thread::scope"
    )]
    #[inline]
    fn handle_delta_real_collision(
        &self,
        ctx: &TransportContext,
        state: &mut ParticleState,
        rng: &mut SplitMix64,
        fission_nu: Option<f64>,
        xs_cache: &mut StepXsCache,
        hashed: Option<&HashedTableLookup>,
        batch_sums: &mut [f64],
    ) -> Result<Option<HistoryOutcome>, McTransportError> {
        let Some(cell) = self.locate_cell(&ctx.geometry, &state.position) else {
            return Ok(Some(HistoryOutcome::Leaked));
        };
        state.cell = cell;
        let (macro_xs, p_fission, p_absorb) = Self::macro_xs_cached(
            self.lookup,
            hashed,
            ctx,
            state.cell,
            state.energy,
            xs_cache,
        )?;
        let requests = self.tallies.requests();
        if !requests.is_empty() && !batch_sums.is_empty() {
            Self::score_collision(
                requests,
                batch_sums,
                self.lookup,
                hashed,
                ctx,
                state,
                &macro_xs,
                xs_cache,
            )?;
        }
        let draw = rng
            .next_f64()
            .map_err(|err| McTransportError::Collision(format!("rng: {err}")))?;
        if draw < p_fission {
            return match fission_nu {
                Some(nu) => {
                    let secondaries = sample_multiplicity(nu, rng)?;
                    Ok(Some(HistoryOutcome::Fission {
                        cell: state.cell,
                        secondaries,
                        position: state.position.clone(),
                    }))
                }
                None => Ok(Some(HistoryOutcome::Absorbed { cell: state.cell })),
            };
        }
        if draw < p_absorb {
            return Ok(Some(HistoryOutcome::Absorbed { cell: state.cell }));
        }
        let (_, direction) =
            self.sample_secondary(&SecondaryDist::TwoBody, state.energy, rng)?;
        state.direction = direction;
        Ok(None)
    }

    /// Core Woodcock delta-tracking history loop with batch-scoped XS cache.
    #[allow(
        clippy::too_many_arguments,
        reason = "shared read-only delta loop enables zero-unsafe thread::scope"
    )]
    fn run_delta_history_with_accum<T: TotalXs>(
        &self,
        ctx: &TransportContext,
        target: &DeltaTarget<'_, T>,
        birth: &SourceParticle,
        rng: &mut SplitMix64,
        fission_nu: Option<f64>,
        xs_cache: &mut StepXsCache,
        hashed: Option<&HashedTableLookup>,
        delta_tracker: &mut DeltaTracker,
        batch_sums: &mut [f64],
    ) -> Result<HistoryOutcome, McTransportError> {
        let cell = self
            .locate_cell(&ctx.geometry, &birth.position)
            .ok_or_else(|| {
                McTransportError::Source("birth point outside geometry".into())
            })?;
        let mut state = ParticleState::new(
            birth.position.clone(),
            birth.direction.clone(),
            birth.energy,
            1.0,
            cell,
        )
        .map_err(|err| McTransportError::History(format!("birth state: {err}")))?;
        let max_delta_steps = self.max_delta_steps.unwrap_or(MAX_DELTA_STEPS);
        let mut delta_steps = 0_u32;
        let mut real_collisions = 0_u32;
        loop {
            if delta_steps >= max_delta_steps {
                return Err(McTransportError::History(
                    "delta-tracking virtual/step budget exhausted".into(),
                ));
            }
            delta_steps = delta_steps.saturating_add(1);
            let outer_hit =
                target
                    .outer
                    .exit_hit(&ctx.geometry, &state.position, &state.direction);
            let boundary = outer_hit.as_ref().map(|hit| hit.distance);
            let step = delta_tracker
                .step(target.majorant, target.total_xs, &mut state, rng, boundary)
                .map_err(|err| McTransportError::History(format!("delta step: {err}")))?;
            match step {
                DeltaStep::Boundary { .. } => {
                    if !self.handle_delta_boundary(
                        ctx,
                        &mut state,
                        outer_hit.as_ref(),
                        batch_sums,
                    )? {
                        return Ok(HistoryOutcome::Leaked);
                    }
                }
                DeltaStep::Virtual { .. } => {
                    if !target.outer.contains(&ctx.geometry, &state.position) {
                        return Ok(HistoryOutcome::Leaked);
                    }
                }
                DeltaStep::Collision { .. } => {
                    if let Some(outcome) = self.handle_delta_real_collision(
                        ctx, &mut state, rng, fission_nu, xs_cache, hashed, batch_sums,
                    )? {
                        return Ok(outcome);
                    }
                    real_collisions = real_collisions.saturating_add(1);
                    if real_collisions >= MAX_COLLISIONS_PER_HISTORY {
                        return Err(McTransportError::History(
                            "collision budget exhausted".into(),
                        ));
                    }
                }
            }
        }
    }

    /// Transports one history via multi-region Woodcock delta-tracking in
    /// fixed-source mode (fission degrades to capture), enforcing the
    /// fail-closed [`MAX_DELTA_STEPS`] virtual-collision budget and scoring
    /// collision estimators on real collisions.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] on majorant violation, step or
    /// collision budget exhaustion, invalid birth state, or tracking error.
    pub fn run_delta_history<T: TotalXs>(
        &mut self,
        ctx: &TransportContext,
        majorant: &Majorant,
        total_xs: &T,
        birth: &SourceParticle,
        rng: &mut SplitMix64,
    ) -> Result<HistoryOutcome, McTransportError> {
        self.run_delta_history_with_fission(ctx, majorant, total_xs, birth, rng, None)
    }

    /// Transports one history via multi-region Woodcock delta-tracking with
    /// an optional constant fission neutron yield `fission_nu`, fail-closed
    /// [`MAX_DELTA_STEPS`] budget, and collision-estimator scoring.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] on majorant violation, step or
    /// collision budget exhaustion, invalid birth state, or tracking error,
    /// and [`McTransportError::Collision`] on reaction sampling failure.
    pub fn run_delta_history_with_fission<T: TotalXs>(
        &mut self,
        ctx: &TransportContext,
        majorant: &Majorant,
        total_xs: &T,
        birth: &SourceParticle,
        rng: &mut SplitMix64,
        fission_nu: Option<f64>,
    ) -> Result<HistoryOutcome, McTransportError> {
        let mut xs_cache = StepXsCache::default();
        let mut delta_tracker = DeltaTracker::default();
        let mut batch_sums = core::mem::take(&mut self.batch_sums);
        let outer = OuterBounds::from_geometry(&ctx.geometry);
        let target = DeltaTarget {
            majorant,
            total_xs,
            outer: &outer,
        };
        let res = self.run_delta_history_with_accum(
            ctx,
            &target,
            birth,
            rng,
            fission_nu,
            &mut xs_cache,
            None,
            &mut delta_tracker,
            &mut batch_sums,
        );
        self.batch_sums = batch_sums;
        self.merge_delta_tracker(&delta_tracker);
        res
    }

    fn merge_delta_tracker(&mut self, local: &DeltaTracker) {
        for _ in 0..local.real_collisions() {
            self.delta_tracker.record_real();
        }
        for _ in 0..local.virtual_collisions() {
            self.delta_tracker.record_virtual();
        }
        for _ in 0..local.boundary_events() {
            self.delta_tracker.record_boundary();
        }
    }

    fn merge_worker_results(
        &mut self,
        results: Vec<BatchWorkerResult>,
    ) -> (u64, u64, u64) {
        let n_tallies = self.tallies.len();
        let mut leaked = 0_u64;
        let mut absorbed = 0_u64;
        let mut histories = 0_u64;
        for worker in results {
            leaked = leaked.saturating_add(worker.leaked);
            absorbed = absorbed.saturating_add(worker.absorbed);
            histories = histories.saturating_add(worker.histories);
            self.merge_delta_tracker(&worker.delta_tracker);
            if n_tallies > 0 {
                for row in worker.scores.chunks_exact(n_tallies) {
                    for (dst, &val) in self.batch_sums.iter_mut().zip(row) {
                        *dst += val;
                    }
                }
            }
        }
        (leaked, absorbed, histories)
    }

    fn run_delta_worker<T: TotalXs + Sync>(
        &self,
        ctx: &TransportContext,
        target: &DeltaTarget<'_, T>,
        allocator: &StreamAllocator,
        batch: u64,
        range: (u64, u64),
        hashed: Option<&HashedTableLookup>,
    ) -> Result<BatchWorkerResult, McTransportError> {
        let sampler = IsotropicSource;
        let n_tallies = self.tallies.len();
        let count = usize::try_from(range.1 - range.0).unwrap_or(0);
        let mut scores = if n_tallies > 0 {
            vec![0.0_f64; count.saturating_mul(n_tallies)]
        } else {
            Vec::new()
        };
        let mut xs_cache = StepXsCache::default();
        let mut local_tracker = DeltaTracker::default();
        let mut leaked = 0_u64;
        let mut absorbed = 0_u64;
        let mut histories = 0_u64;
        for (local_i, history) in (range.0..range.1).enumerate() {
            let rng_range = allocator
                .allocate(batch, history)
                .map_err(|err| McTransportError::History(format!("rng range: {err}")))?;
            let mut rng = SplitMix64::from_range(ctx.config.seed, &rng_range)
                .map_err(|err| McTransportError::History(format!("rng stream: {err}")))?;
            let birth = sampler.sample(&ctx.source, &mut rng)?;
            let row = if n_tallies > 0 {
                let s = local_i * n_tallies;
                &mut scores[s..s + n_tallies]
            } else {
                &mut []
            };
            let outcome = self.run_delta_history_with_accum(
                ctx,
                target,
                &birth,
                &mut rng,
                None,
                &mut xs_cache,
                hashed,
                &mut local_tracker,
                row,
            )?;
            histories = histories.saturating_add(1);
            match &outcome {
                HistoryOutcome::Leaked => leaked = leaked.saturating_add(1),
                HistoryOutcome::Absorbed { .. } | HistoryOutcome::Fission { .. } => {
                    absorbed = absorbed.saturating_add(1);
                }
            }
        }
        Ok(BatchWorkerResult {
            leaked,
            absorbed,
            histories,
            scores,
            delta_tracker: local_tracker,
        })
    }

    fn run_delta_batch_with_hash<T: TotalXs + Sync>(
        &mut self,
        ctx: &TransportContext,
        majorant: &Majorant,
        total_xs: &T,
        batch: u64,
        hashed: Option<&HashedTableLookup>,
    ) -> Result<BatchResult, McTransportError> {
        ctx.config.validate()?;
        self.batch_sums.fill(0.0);
        self.batch_sums.resize(self.tallies.len(), 0.0);
        let active = batch >= u64::from(ctx.config.inactive_batches);
        let allocator =
            StreamAllocator::new(HISTORY_RNG_STRIDE, ctx.config.histories_per_batch)
                .map_err(|err| {
                    McTransportError::History(format!("rng allocator: {err}"))
                })?;
        let outer = OuterBounds::from_geometry(&ctx.geometry);
        let target = DeltaTarget {
            majorant,
            total_xs,
            outer: &outer,
        };
        let threads = self.threads();
        let min_par = u64::try_from(threads).unwrap_or(1).saturating_mul(2);
        let (leaked, absorbed, histories) = if threads > 1
            && ctx.config.histories_per_batch >= min_par
        {
            let total = ctx.config.histories_per_batch;
            let this: &Self = self;
            let results = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(threads);
                for tid in 0..threads {
                    let range = partition_history_range(total, threads, tid);
                    let target_ref = &target;
                    let alloc_ref = &allocator;
                    handles.push(scope.spawn(move || {
                        this.run_delta_worker(
                            ctx, target_ref, alloc_ref, batch, range, hashed,
                        )
                    }));
                }
                let mut out = Vec::with_capacity(threads);
                for handle in handles {
                    let joined = handle.join().map_err(|_| {
                        McTransportError::History("worker thread panicked".into())
                    })?;
                    out.push(joined?);
                }
                Ok::<Vec<BatchWorkerResult>, McTransportError>(out)
            })?;
            self.merge_worker_results(results)
        } else {
            let sampler = IsotropicSource;
            let mut leaked = 0_u64;
            let mut absorbed = 0_u64;
            let mut histories = 0_u64;
            let mut xs_cache = StepXsCache::default();
            let mut local_tracker = DeltaTracker::default();
            let mut batch_sums = core::mem::take(&mut self.batch_sums);
            for history in 0..ctx.config.histories_per_batch {
                let range = allocator.allocate(batch, history).map_err(|err| {
                    McTransportError::History(format!("rng range: {err}"))
                })?;
                let mut rng =
                    SplitMix64::from_range(ctx.config.seed, &range).map_err(|err| {
                        McTransportError::History(format!("rng stream: {err}"))
                    })?;
                let birth = sampler.sample(&ctx.source, &mut rng)?;
                let outcome = self.run_delta_history_with_accum(
                    ctx,
                    &target,
                    &birth,
                    &mut rng,
                    None,
                    &mut xs_cache,
                    hashed,
                    &mut local_tracker,
                    &mut batch_sums,
                )?;
                histories = histories.saturating_add(1);
                match &outcome {
                    HistoryOutcome::Leaked => leaked = leaked.saturating_add(1),
                    HistoryOutcome::Absorbed { .. } | HistoryOutcome::Fission { .. } => {
                        absorbed = absorbed.saturating_add(1);
                    }
                }
            }
            self.batch_sums = batch_sums;
            self.merge_delta_tracker(&local_tracker);
            (leaked, absorbed, histories)
        };
        if active {
            self.record_active_batch(ctx, histories, leaked, absorbed)?;
        }
        Ok(BatchResult {
            batch,
            k_eff: None,
            shannon_entropy: None,
            leaked,
            absorbed,
            histories,
        })
    }

    /// Runs one full batch using multi-region Woodcock delta-tracking on
    /// counter-based streams.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] when configuration validation
    /// or any history fails.
    pub fn run_delta_batch<T: TotalXs + Sync>(
        &mut self,
        ctx: &TransportContext,
        majorant: &Majorant,
        total_xs: &T,
        batch: u64,
    ) -> Result<BatchResult, McTransportError> {
        let hashed = maybe_build_hashed_lookup(&ctx.tables);
        self.run_delta_batch_with_hash(ctx, majorant, total_xs, batch, hashed.as_ref())
    }

    /// Runs a full fixed-source campaign (inactive + active batches) via
    /// multi-region Woodcock delta-tracking and returns outcome counts plus
    /// collision/surface-current tally summaries.
    ///
    /// ```
    /// use atome_continuous_mc::data::toy;
    /// use atome_mc_kernel::geometry::{Direction, Geometry, Point};
    /// use atome_continuous_mc::transport::history::{CpuTransport, RunConfig, TransportContext};
    /// use atome_continuous_mc::transport::source::SourceDist;
    /// use atome_continuous_mc::transport::woodcock::MultiRegionTotalXs;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let ctx = TransportContext {
    ///     geometry: Geometry::slab_x(toy::TOY_SLAB_THICKNESS)?,
    ///     materials: vec![toy::slab_material()],
    ///     tables: vec![toy::absorber_table()?],
    ///     source: SourceDist::Beam {
    ///         position: Point::new(1e-6, 0.0, 0.0),
    ///         direction: Direction::new(1.0, 0.0, 0.0)?,
    ///         energy: toy::TOY_SOURCE_ENERGY,
    ///     },
    ///     config: RunConfig {
    ///         inactive_batches: 0,
    ///         active_batches: 2,
    ///         histories_per_batch: 64,
    ///         seed: 7,
    ///     },
    /// };
    /// let xs = MultiRegionTotalXs::from_context(&ctx, None);
    /// let majorant = xs.majorant_over_tables()?;
    /// let summary = CpuTransport::new().run_delta_fixed_source(&ctx, &majorant, &xs)?;
    /// assert_eq!(summary.histories, 128);
    /// assert_eq!(summary.leaked + summary.absorbed, 128);
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] when configuration validation
    /// or any history fails.
    pub fn run_delta_fixed_source<T: TotalXs + Sync>(
        &mut self,
        ctx: &TransportContext,
        majorant: &Majorant,
        total_xs: &T,
    ) -> Result<FixedSourceSummary, McTransportError> {
        self.run_fixed_source_campaign(ctx, |this, batch, hashed| {
            this.run_delta_batch_with_hash(ctx, majorant, total_xs, batch, hashed)
        })
    }

    fn run_batch_worker(
        &self,
        ctx: &TransportContext,
        allocator: &StreamAllocator,
        batch: u64,
        range: (u64, u64),
        hashed: Option<&HashedTableLookup>,
    ) -> Result<BatchWorkerResult, McTransportError> {
        let sampler = IsotropicSource;
        let n_tallies = self.tallies.len();
        let count = usize::try_from(range.1 - range.0).unwrap_or(0);
        let mut scores = if n_tallies > 0 {
            vec![0.0_f64; count.saturating_mul(n_tallies)]
        } else {
            Vec::new()
        };
        let mut xs_cache = StepXsCache::default();
        let mut leaked = 0_u64;
        let mut absorbed = 0_u64;
        let mut histories = 0_u64;
        for (local_i, history) in (range.0..range.1).enumerate() {
            let rng_range = allocator
                .allocate(batch, history)
                .map_err(|err| McTransportError::History(format!("rng range: {err}")))?;
            let mut rng = SplitMix64::from_range(ctx.config.seed, &rng_range)
                .map_err(|err| McTransportError::History(format!("rng stream: {err}")))?;
            let birth = sampler.sample(&ctx.source, &mut rng)?;
            let row = if n_tallies > 0 {
                let s = local_i * n_tallies;
                &mut scores[s..s + n_tallies]
            } else {
                &mut []
            };
            let outcome = self.run_history_with_accum(
                ctx,
                &birth,
                &mut rng,
                None,
                &mut xs_cache,
                hashed,
                row,
            )?;
            histories = histories.saturating_add(1);
            match &outcome {
                HistoryOutcome::Leaked => leaked = leaked.saturating_add(1),
                HistoryOutcome::Absorbed { .. } | HistoryOutcome::Fission { .. } => {
                    absorbed = absorbed.saturating_add(1);
                }
            }
        }
        Ok(BatchWorkerResult {
            leaked,
            absorbed,
            histories,
            scores,
            delta_tracker: DeltaTracker::default(),
        })
    }

    fn run_batch_with_hash(
        &mut self,
        ctx: &TransportContext,
        batch: u64,
        hashed: Option<&HashedTableLookup>,
    ) -> Result<BatchResult, McTransportError> {
        ctx.config.validate()?;
        self.batch_sums.fill(0.0);
        self.batch_sums.resize(self.tallies.len(), 0.0);
        let active = batch >= u64::from(ctx.config.inactive_batches);
        let allocator =
            StreamAllocator::new(HISTORY_RNG_STRIDE, ctx.config.histories_per_batch)
                .map_err(|err| {
                    McTransportError::History(format!("rng allocator: {err}"))
                })?;
        let threads = self.threads();
        let min_par = u64::try_from(threads).unwrap_or(1).saturating_mul(2);
        let (leaked, absorbed, histories) = if threads > 1
            && ctx.config.histories_per_batch >= min_par
        {
            let total = ctx.config.histories_per_batch;
            let this: &Self = self;
            let results = std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(threads);
                for tid in 0..threads {
                    let range = partition_history_range(total, threads, tid);
                    let alloc_ref = &allocator;
                    handles.push(scope.spawn(move || {
                        this.run_batch_worker(ctx, alloc_ref, batch, range, hashed)
                    }));
                }
                let mut out = Vec::with_capacity(threads);
                for handle in handles {
                    let joined = handle.join().map_err(|_| {
                        McTransportError::History("worker thread panicked".into())
                    })?;
                    out.push(joined?);
                }
                Ok::<Vec<BatchWorkerResult>, McTransportError>(out)
            })?;
            self.merge_worker_results(results)
        } else {
            let sampler = IsotropicSource;
            let mut leaked = 0_u64;
            let mut absorbed = 0_u64;
            let mut histories = 0_u64;
            let mut xs_cache = StepXsCache::default();
            let mut batch_sums = core::mem::take(&mut self.batch_sums);
            for history in 0..ctx.config.histories_per_batch {
                let range = allocator.allocate(batch, history).map_err(|err| {
                    McTransportError::History(format!("rng range: {err}"))
                })?;
                let mut rng =
                    SplitMix64::from_range(ctx.config.seed, &range).map_err(|err| {
                        McTransportError::History(format!("rng stream: {err}"))
                    })?;
                let birth = sampler.sample(&ctx.source, &mut rng)?;
                let outcome = self.run_history_with_accum(
                    ctx,
                    &birth,
                    &mut rng,
                    None,
                    &mut xs_cache,
                    hashed,
                    &mut batch_sums,
                )?;
                histories = histories.saturating_add(1);
                match &outcome {
                    HistoryOutcome::Leaked => leaked = leaked.saturating_add(1),
                    HistoryOutcome::Absorbed { .. } | HistoryOutcome::Fission { .. } => {
                        absorbed = absorbed.saturating_add(1);
                    }
                }
            }
            self.batch_sums = batch_sums;
            (leaked, absorbed, histories)
        };
        if active {
            // Campaign counters and tally statistics include active
            // batches only. BatchResult above still describes this batch.
            self.record_active_batch(ctx, histories, leaked, absorbed)?;
        }
        Ok(BatchResult {
            batch,
            k_eff: None,
            shannon_entropy: None,
            leaked,
            absorbed,
            histories,
        })
    }
}

// - history loop trait implementation section                                        - //

impl HistoryLoop for CpuTransport {
    fn run_history_with_fission(
        &mut self,
        ctx: &TransportContext,
        birth: &SourceParticle,
        rng: &mut SplitMix64,
        fission_nu: Option<f64>,
    ) -> Result<HistoryOutcome, McTransportError> {
        let mut xs_cache = StepXsCache::default();
        let mut batch_sums = core::mem::take(&mut self.batch_sums);
        let res = self.run_history_with_accum(
            ctx,
            birth,
            rng,
            fission_nu,
            &mut xs_cache,
            None,
            &mut batch_sums,
        );
        self.batch_sums = batch_sums;
        res
    }

    fn run_batch(
        &mut self,
        ctx: &TransportContext,
        batch: u64,
    ) -> Result<BatchResult, McTransportError> {
        let hashed = maybe_build_hashed_lookup(&ctx.tables);
        self.run_batch_with_hash(ctx, batch, hashed.as_ref())
    }
}

// - tests section                                                                    - //

#[cfg(all(test, not(creusot)))]
mod tests {
    use super::*;
    use crate::data::toy;
    use crate::transport::woodcock::MultiRegionTotalXs;
    use atome_mc_kernel::estimator::TallyId;

    fn make_slab_ctx(histories: u64, batches: u32) -> Result<TransportContext, String> {
        let dir = Direction::new(1.0, 0.0, 0.0).map_err(|e| format!("{e}"))?;
        let geo =
            Geometry::slab_x(toy::TOY_SLAB_THICKNESS).map_err(|e| format!("{e}"))?;
        let table = toy::absorber_table().map_err(|e| format!("{e}"))?;
        Ok(TransportContext {
            geometry: geo,
            materials: vec![toy::slab_material()],
            tables: vec![table],
            source: SourceDist::Beam {
                position: Point::new(1e-6, 0.0, 0.0),
                direction: dir,
                energy: toy::TOY_SOURCE_ENERGY,
            },
            config: RunConfig {
                inactive_batches: 0,
                active_batches: batches,
                histories_per_batch: histories,
                seed: 0x1337_C0DE,
            },
        })
    }

    #[test]
    fn parallel_fixed_source_and_delta_match_serial_bit_exact()
    -> Result<(), Box<dyn std::error::Error>> {
        let (geo, regions) = RegionMap::slab_x_regions(&[0.0, 30.0, 80.0])?;
        let table = toy::absorber_table()?;
        let ctx = TransportContext {
            geometry: geo,
            materials: vec![toy::slab_material(), toy::slab_material()],
            tables: vec![table],
            source: SourceDist::Beam {
                position: Point::new(1e-6, 0.0, 0.0),
                direction: Direction::new(1.0, 0.0, 0.0)?,
                energy: toy::TOY_SOURCE_ENERGY,
            },
            config: RunConfig {
                inactive_batches: 0,
                active_batches: 2,
                histories_per_batch: 512,
                seed: 0x4242_9999,
            },
        };
        let req_tl = TallyRequest {
            id: TallyId {
                cell: 0,
                reaction: 102,
                energy_bin: 0,
            },
            kind: EstimatorKind::TrackLength,
        };
        let req_col = TallyRequest {
            id: TallyId {
                cell: 1,
                reaction: 102,
                energy_bin: 0,
            },
            kind: EstimatorKind::Collision,
        };

        // Analog fixed-source parity (1T vs 4T).
        let mut s_tr = CpuTransport::new().with_regions(regions.clone());
        let mut p_tr = CpuTransport::new()
            .with_regions(regions.clone())
            .with_threads(4);
        assert_eq!(s_tr.threads(), 1);
        assert_eq!(p_tr.threads(), 4);
        for req in [&req_tl, &req_col] {
            s_tr.register_tally(req)?;
            p_tr.register_tally(req)?;
        }
        let s_sum = s_tr.run_fixed_source(&ctx)?;
        let p_sum = p_tr.run_fixed_source(&ctx)?;
        assert_eq!(p_sum.histories, s_sum.histories);
        assert_eq!(p_sum.leaked, s_sum.leaked);
        assert_eq!(p_sum.absorbed, s_sum.absorbed);
        assert_eq!(
            p_sum.leakage_fraction.to_bits(),
            s_sum.leakage_fraction.to_bits()
        );
        for (a, b) in p_sum.tallies.iter().zip(&s_sum.tallies) {
            assert_eq!(a.mean.to_bits(), b.mean.to_bits());
            assert_eq!(a.rel_err.to_bits(), b.rel_err.to_bits());
        }

        // Woodcock delta-tracking parity (1T vs 4T).
        let total_xs = MultiRegionTotalXs::from_context(&ctx, Some(&regions));
        let majorant = total_xs.majorant_over_tables()?;
        let mut sd_tr = CpuTransport::new().with_regions(regions.clone());
        let mut pd_tr = CpuTransport::new()
            .with_regions(regions.clone())
            .with_threads(4);
        sd_tr.register_tally(&req_col)?;
        pd_tr.register_tally(&req_col)?;
        let sd_sum = sd_tr.run_delta_fixed_source(&ctx, &majorant, &total_xs)?;
        let pd_sum = pd_tr.run_delta_fixed_source(&ctx, &majorant, &total_xs)?;
        assert_eq!(pd_sum.histories, sd_sum.histories);
        assert_eq!(pd_sum.leaked, sd_sum.leaked);
        assert_eq!(pd_sum.absorbed, sd_sum.absorbed);
        assert_eq!(
            pd_sum.leakage_fraction.to_bits(),
            sd_sum.leakage_fraction.to_bits()
        );
        assert_eq!(
            pd_tr.delta_tracker().real_collisions(),
            sd_tr.delta_tracker().real_collisions()
        );
        assert_eq!(
            pd_tr.delta_tracker().virtual_collisions(),
            sd_tr.delta_tracker().virtual_collisions()
        );
        assert_eq!(
            pd_tr.delta_tracker().boundary_events(),
            sd_tr.delta_tracker().boundary_events()
        );
        for (a, b) in pd_sum.tallies.iter().zip(&sd_sum.tallies) {
            assert_eq!(a.mean.to_bits(), b.mean.to_bits());
            assert_eq!(a.rel_err.to_bits(), b.rel_err.to_bits());
        }

        // Also test threads=0 clamping and single-slab parity with no tallies.
        let slab = make_slab_ctx(256, 2)?;
        let a = CpuTransport::new()
            .with_threads(0)
            .run_fixed_source(&slab)?;
        let b = CpuTransport::new()
            .with_threads(4)
            .run_fixed_source(&slab)?;
        assert_eq!(a.leaked, b.leaked);
        assert_eq!(a.absorbed, b.absorbed);
        Ok(())
    }
}
