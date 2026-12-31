// SPDX-License-Identifier: MIT

//! # Queues — event queues, canonical reductions, and host event engine
//!
//! Double-buffered event queues ([`EventQueues`]), the canonical two-pass
//! 256-lane tally reduction matching `L1_MC_Reduction.v` (`MC-RED-1`) and
//! `kernels/reduce_tallies.cu`, and the host-side event-based step engine
//! ([`EventEngine`]) executing:
//!
//! `xs_lookup` -> `advance_track` -> `surface_cross` | `collision`
//! -> `compact_queue` -> `reduce_tallies`.
//!
//! ## Determinism & energy-sorting invariance
//!
//! Every history owns a disjoint [`SplitMix64`] counter range
//! `(rng_base, rng_stride, rng_ctr)` and accumulates its own scores into a
//! dedicated per-history tally slot `per_history[tally * H + history_id]`.
//! Reordering the `XsLookup` queue by energy ([`DispatchOrder::ByEnergy`])
//! or lane index ([`DispatchOrder::ByLaneIndex`]) improves warp coherence
//! without altering any history's random stream, trajectory bits, or final
//! two-pass reduced tally bits.

use crate::data::xs::{MacroXs, Material, TableLookup, XsLookup};
use crate::transport::collision::MAX_FISSION_NU;
use crate::transport::error::McTransportError;
use crate::transport::history::{
    FixedSourceSummary, HISTORY_RNG_STRIDE, MAX_COLLISIONS_PER_HISTORY, TransportContext,
};
use crate::transport::source::{IsotropicSource, SourceSampler};
use crate::transport::tally::{BatchTally, TallyAccumulator, TallyRequest};
use atome_mc_kernel::count_to_f64;
use atome_mc_kernel::error::McError;
use atome_mc_kernel::estimator::EstimatorKind;
use atome_mc_kernel::geometry::{Direction, Sense};
use atome_mc_kernel::rng::{Allocate, CounterRng, SplitMix64, StreamAllocator};
use atome_mc_kernel::tracking::{
    CsTracker, Hit, MAX_SURFACE_CROSSINGS, ParticleState, Ray, Tracker,
};
use atome_mc_kernel::woodcock::{
    DeltaStep, DeltaTracker, DeltaTracking, Majorant, TotalXs,
};

use atome_mc_cuda::bank::{BankOps, Particle, ParticleBank};
pub use atome_mc_cuda::reduce::{
    REDUCTION_BLOCK_SIZE, canonical_reduce_f64, reduce_tallies, reduce_tallies_into,
    scheduled_reduce_f64,
};

// - constants section                                                                - //

/// Number of event queue kinds in the event-based state machine.
const QUEUE_COUNT: usize = 5;

/// Canonical ordering of all five event queue kinds.
const ALL_QUEUES: [EventQueue; QUEUE_COUNT] = [
    EventQueue::XsLookup,
    EventQueue::AdvanceTrack,
    EventQueue::SurfaceCross,
    EventQueue::Collision,
    EventQueue::FissionBank,
];

// - enumerations section                                                             - //

/// Event queue identifiers (event-based transport state machine).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventQueue {
    /// Cross-section lookup events.
    XsLookup,
    /// Track advancement events.
    AdvanceTrack,
    /// Surface crossing events.
    SurfaceCross,
    /// Collision events.
    Collision,
    /// Fission banking events.
    FissionBank,
}

impl EventQueue {
    /// Canonical array index `0..5` in enum declaration order.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::XsLookup => 0,
            Self::AdvanceTrack => 1,
            Self::SurfaceCross => 2,
            Self::Collision => 3,
            Self::FissionBank => 4,
        }
    }

    /// Returns `true` when transitioning `self -> target` is permitted by
    /// the event-based state machine.
    #[must_use]
    pub const fn allows_transition(self, target: Option<Self>) -> bool {
        matches!(
            (self, target),
            (Self::XsLookup | Self::FissionBank, Some(Self::AdvanceTrack))
                if matches!(self, Self::XsLookup)
        ) || matches!(
            (self, target),
            (
                Self::AdvanceTrack,
                Some(Self::SurfaceCross | Self::Collision | Self::XsLookup)
            ) | (Self::SurfaceCross, Some(Self::XsLookup) | None)
                | (
                    Self::Collision,
                    Some(Self::XsLookup | Self::FissionBank) | None
                )
                | (Self::FissionBank, Some(Self::XsLookup))
        )
    }
}

/// Queue ordering hook applied before `xs_lookup` dispatch.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DispatchOrder {
    /// Preserve arrival / compacted lane order.
    #[default]
    Stable,
    /// Sort `XsLookup` queue by ascending neutron energy (coalesces grid brackets).
    ByEnergy,
    /// Sort `XsLookup` queue by ascending bank lane index (coalesces `SoA` reads).
    ByLaneIndex,
    /// Adaptive GPU order: `Stable` when XS tables fit in L2, periodic energy
    /// sort otherwise; CPU treats this identically to [`Self::Stable`].
    Auto,
}

// - structures section                                                               - //

/// A compacted event queue: bank lane indices pending one event kind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Queue {
    /// Queue kind.
    pub kind: EventQueue,
    /// Bank lane indices pending this event.
    pub lanes: Vec<u32>,
}

/// Reusable double-buffered event queue storage across all five event kinds.
///
/// Front buffers hold the active event round; back buffers receive staged or
/// compacted lanes without heap reallocations in hot loops.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventQueues {
    front: [Queue; QUEUE_COUNT],
    back: [Vec<u32>; QUEUE_COUNT],
}

/// Configuration for [`EventEngine::run_fixed_source_with_options`].
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EventRunOptions {
    /// Dispatch ordering applied to `XsLookup` lanes each round.
    pub dispatch: DispatchOrder,
    /// Optional CTA arrival permutation for Pass 1 of `reduce_tallies`.
    /// Must be a permutation of `0..ceil(histories_per_batch / 256)`.
    pub cta_schedule: Option<Vec<usize>>,
}

/// Number of radix bits for `ByEnergy` top-exponent+sign counting scatter.
const ENERGY_RADIX_BITS: u32 = 11;

/// Number of radix buckets (`2^11 = 2048`, 8 KiB `u32` histogram on heap).
const ENERGY_RADIX_BINS: usize = 1 << ENERGY_RADIX_BITS;

/// Bit shift extracting top 11 sign+exponent bits from total-order `u64` key.
const ENERGY_RADIX_SHIFT: u32 = 64 - ENERGY_RADIX_BITS;

/// Minimum queue length to engage radix bucketing over direct `sort_unstable`.
const ENERGY_RADIX_THRESHOLD: usize = 256;

/// Reusable per-round and per-batch scratch buffers paired with [`ParticleBank`].
#[derive(Debug, Clone, Default)]
pub struct EventScratch {
    /// Looked-up macroscopic cross sections per active bank lane.
    pub macro_xs: Vec<MacroXs>,
    /// Pending boundary hit per active bank lane.
    pub pending_hit: Vec<Option<Hit>>,
    /// Stable history ordinal `0..histories_per_batch` per active bank lane.
    pub history_id: Vec<u32>,
    /// Surface-crossing counter per active bank lane.
    pub crossings: Vec<u32>,
    /// Collision counter per active bank lane.
    pub collisions: Vec<u32>,
    /// Reusable keep flags for compaction.
    keep_flags: Vec<bool>,
    /// Reusable exclusive prefix-sum offsets for zero-allocation compaction.
    plan_offsets: Vec<u32>,
    /// Reusable `(energy_order_key, lane)` workspace for `ByEnergy` sorting.
    sort_keys: Vec<(u64, u32)>,
    /// Reusable radix-scatter output buffer for `ByEnergy` sorting.
    sort_tmp: Vec<(u64, u32)>,
    /// Reusable `2048`-bin `u32` histogram for `ByEnergy` radix bucketing.
    sort_hist: Vec<u32>,
    /// Reusable drained-lane buffer swapped with active queues (zero alloc).
    stage_lanes: Vec<u32>,
    /// Reusable primary routing buffer (`to_surface` / `to_xs`).
    route_a: Vec<u32>,
    /// Reusable secondary routing buffer (`to_collision` / `leaked` / `to_fission`).
    route_b: Vec<u32>,
    /// Reusable tertiary routing buffer (`absorbed`).
    route_c: Vec<u32>,
    /// Reusable per-batch normalized tally score buffer.
    batch_scores: Vec<f64>,
    /// Per-history tally accumulators laid out as `[tally * n_histories + h]`.
    pub per_history_tallies: Vec<f64>,
    /// Number of histories represented by `per_history_tallies`.
    pub n_histories: usize,
    /// Number of tallies represented by `per_history_tallies`.
    pub n_tallies: usize,
}

/// Host-side event-based transport engine.
///
/// Privately stores exactly one [`Queue`] per [`EventQueue`] in canonical
/// enum order plus reusable double-buffered back storage.
///
/// ```
/// use atome_continuous_mc::gpu::queues::{EventEngine, EventQueue, QueueOps};
/// use atome_mc_kernel::error::McError;
///
/// # fn main() -> Result<(), McError> {
/// let mut engine = EventEngine::new();
/// engine.seed_xs_lookup(4, &[0, 1, 2])?;
/// let drained = engine.drain(EventQueue::XsLookup)?;
/// engine.route(EventQueue::XsLookup, Some(EventQueue::AdvanceTrack), &drained)?;
/// assert_eq!(engine.lanes(EventQueue::AdvanceTrack), Some(&[0, 1, 2][..]));
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EventEngine {
    queues: EventQueues,
    terminated: u64,
}

/// Sequential history-based reference using canonical 256-lane two-pass
/// tally reductions (exact reference for multi-block GPU bitwise parity).
#[derive(Debug, Clone, Copy, Default)]
pub struct CanonicalCpuReference;

// - traits section                                                                   - //

/// Event queue operations on the five canonical event queues.
pub trait QueueOps {
    /// Constructs the five empty queues in canonical order.
    fn new() -> Self
    where
        Self: Sized;

    /// Borrows one queue's lanes in stable order.
    fn lanes(&self, queue: EventQueue) -> Option<&[u32]>;

    /// Drains one queue, leaving it empty.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] if the queue is unavailable.
    fn drain(&mut self, queue: EventQueue) -> Result<Vec<u32>, McError>;

    /// Routes previously drained lanes to `to`, or to accounted
    /// termination when `to` is `None`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] for a transition outside the allowed
    /// matrix. The source queue is not mutated by this call.
    fn route(
        &mut self,
        from: EventQueue,
        to: Option<EventQueue>,
        lanes: &[u32],
    ) -> Result<(), McError>;

    /// Compacts one queue after processing using prefix sums.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] on keep-length or plan mismatch.
    fn compact(&mut self, queue: EventQueue, keep: &[bool]) -> Result<u32, McError>;
}

// - event queues implementation section                                              - //

impl Default for EventQueues {
    fn default() -> Self {
        Self::new()
    }
}

impl EventQueues {
    /// Creates five empty double-buffered queues in canonical enum order.
    #[must_use]
    pub fn new() -> Self {
        Self {
            front: ALL_QUEUES.map(|kind| Queue {
                kind,
                lanes: Vec::new(),
            }),
            back: [Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()],
        }
    }

    /// Creates five empty double-buffered queues with pre-allocated per-queue
    /// capacity for zero-reallocation hot-loop execution.
    #[must_use]
    pub fn with_capacity(per_queue_capacity: usize) -> Self {
        Self {
            front: ALL_QUEUES.map(|kind| Queue {
                kind,
                lanes: Vec::with_capacity(per_queue_capacity),
            }),
            back: [
                Vec::with_capacity(per_queue_capacity),
                Vec::with_capacity(per_queue_capacity),
                Vec::with_capacity(per_queue_capacity),
                Vec::with_capacity(per_queue_capacity),
                Vec::with_capacity(per_queue_capacity),
            ],
        }
    }

    /// Clears both front and back buffers without freeing allocations.
    pub fn clear(&mut self) {
        for q in &mut self.front {
            q.lanes.clear();
        }
        for b in &mut self.back {
            b.clear();
        }
    }

    /// Borrows the active front lanes of `queue`.
    #[must_use]
    pub fn lanes(&self, queue: EventQueue) -> &[u32] {
        &self.front[queue.index()].lanes
    }

    /// Borrows the staged back lanes of `queue`.
    #[must_use]
    pub fn back_lanes(&self, queue: EventQueue) -> &[u32] {
        &self.back[queue.index()]
    }

    /// Appends lanes to the back buffer of `queue`.
    pub fn push_back(&mut self, queue: EventQueue, lanes: &[u32]) {
        self.back[queue.index()].extend_from_slice(lanes);
    }

    /// Swaps front and back buffers for one queue and clears the new back
    /// buffer (zero reallocation).
    pub fn swap_queue(&mut self, queue: EventQueue) {
        let idx = queue.index();
        core::mem::swap(&mut self.front[idx].lanes, &mut self.back[idx]);
        self.back[idx].clear();
    }

    /// Swaps front and back buffers across all five queues and clears all
    /// back buffers (zero reallocation).
    pub fn swap_all(&mut self) {
        for idx in 0..QUEUE_COUNT {
            core::mem::swap(&mut self.front[idx].lanes, &mut self.back[idx]);
            self.back[idx].clear();
        }
    }

    /// Sorts `queue`'s front lanes by ascending neutron energy from `bank`
    /// (breaking ties by ascending lane index for complete determinism).
    ///
    /// Uses zero-allocation `sort_unstable_by` over exact IEEE-754 total-order
    /// energy keys.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] if any queued lane is out of bounds for
    /// `bank`.
    pub fn sort_by_energy(
        &mut self,
        queue: EventQueue,
        bank: &ParticleBank,
    ) -> Result<(), McError> {
        let energies = bank.energy_slice();
        let active_len = bank.len();
        let lanes = &mut self.front[queue.index()].lanes;
        for &lane in lanes.iter() {
            if lane >= active_len {
                return Err(McError::Tracking(format!(
                    "queued lane {lane} outside bank length {active_len}"
                )));
            }
        }
        lanes.sort_unstable_by(|&a, &b| {
            let ea = usize::try_from(a)
                .ok()
                .and_then(|i| energies.get(i).copied())
                .unwrap_or(0.0);
            let eb = usize::try_from(b)
                .ok()
                .and_then(|i| energies.get(i).copied())
                .unwrap_or(0.0);
            f64_total_order_key(ea)
                .cmp(&f64_total_order_key(eb))
                .then_with(|| a.cmp(&b))
        });
        Ok(())
    }

    /// Sorts `queue`'s front lanes by ascending neutron energy using reusable
    /// `(energy_key, lane)` buffers and a 1-pass 11-bit top-exponent+sign
    /// counting/radix scatter (`2048` bins) followed by per-bucket
    /// `sort_unstable` when `lanes.len() >= 256` (bit-identical total order
    /// to [`Self::sort_by_energy`], zero per-round heap allocation).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] if any queued lane is out of bounds for
    /// `bank`.
    fn sort_by_energy_with_scratch(
        &mut self,
        queue: EventQueue,
        bank: &ParticleBank,
        key_buf: &mut Vec<(u64, u32)>,
        tmp_buf: &mut Vec<(u64, u32)>,
        hist_buf: &mut Vec<u32>,
    ) -> Result<(), McError> {
        let energies = bank.energy_slice();
        let active_len = bank.len();
        let lanes = &mut self.front[queue.index()].lanes;
        key_buf.clear();
        reserve_exact_if_needed(key_buf, lanes.len());
        let mut prev_pair = (0_u64, 0_u32);
        let mut already_sorted = true;
        for &lane in lanes.iter() {
            if lane >= active_len {
                return Err(McError::Tracking(format!(
                    "queued lane {lane} outside bank length {active_len}"
                )));
            }
            let e = usize::try_from(lane)
                .ok()
                .and_then(|i| energies.get(i).copied())
                .unwrap_or(0.0);
            let pair = (f64_total_order_key(e), lane);
            if !key_buf.is_empty() && pair < prev_pair {
                already_sorted = false;
            }
            prev_pair = pair;
            key_buf.push(pair);
        }
        if already_sorted {
            return Ok(());
        }
        if key_buf.len() < ENERGY_RADIX_THRESHOLD || u32::try_from(key_buf.len()).is_err()
        {
            key_buf.sort_unstable();
            for (dst, &(_, lane)) in lanes.iter_mut().zip(key_buf.iter()) {
                *dst = lane;
            }
            return Ok(());
        }

        // 1-pass 11-bit top-exponent+sign counting/radix scatter (2048 bins).
        hist_buf.clear();
        reserve_exact_if_needed(hist_buf, ENERGY_RADIX_BINS + 1);
        hist_buf.resize(ENERGY_RADIX_BINS + 1, 0_u32);
        for &(key, _) in key_buf.iter() {
            let bucket = usize::try_from(key >> ENERGY_RADIX_SHIFT).unwrap_or(0);
            if let Some(count) = hist_buf.get_mut(bucket + 1) {
                *count = count.saturating_add(1);
            }
        }
        let mut running = 0_u32;
        for slot in hist_buf.iter_mut().skip(1) {
            let c = *slot;
            *slot = running;
            running = running.saturating_add(c);
        }
        // `hist_buf[b + 1]` holds start offset of bucket `b`; scatter into `tmp_buf`.
        tmp_buf.clear();
        reserve_exact_if_needed(tmp_buf, key_buf.len());
        tmp_buf.resize(key_buf.len(), (0_u64, 0_u32));
        for &pair in key_buf.iter() {
            let bucket = usize::try_from(pair.0 >> ENERGY_RADIX_SHIFT).unwrap_or(0);
            if let Some(pos_slot) = hist_buf.get_mut(bucket + 1) {
                let dst_idx = usize::try_from(*pos_slot).unwrap_or(0);
                if let Some(dst) = tmp_buf.get_mut(dst_idx) {
                    *dst = pair;
                }
                *pos_slot = pos_slot.saturating_add(1);
            }
        }
        // After scatter, `hist_buf[b]`..`hist_buf[b + 1]` bounds each bucket exactly.
        for b in 0..ENERGY_RADIX_BINS {
            let start =
                usize::try_from(hist_buf.get(b).copied().unwrap_or(0)).unwrap_or(0);
            let end = usize::try_from(hist_buf.get(b + 1).copied().unwrap_or(0))
                .unwrap_or(start);
            if end.saturating_sub(start) > 1
                && let Some(slice) = tmp_buf.get_mut(start..end)
            {
                slice.sort_unstable();
            }
        }
        for (dst, &(_, lane)) in lanes.iter_mut().zip(tmp_buf.iter()) {
            *dst = lane;
        }
        Ok(())
    }

    /// Sorts `queue`'s front lanes by ascending bank lane index for coalesced
    /// `SoA` reads.
    pub fn sort_by_lane_index(&mut self, queue: EventQueue) {
        self.front[queue.index()].lanes.sort_unstable();
    }

    /// Zero-allocation double-buffered compaction of `queue`'s front lanes
    /// into its back buffer, followed by a buffer swap.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] on keep-length mismatch or overflow.
    pub fn compact_in_place(
        &mut self,
        queue: EventQueue,
        keep: &[bool],
    ) -> Result<u32, McError> {
        let idx = queue.index();
        let src_len = self.front[idx].lanes.len();
        if keep.len() != src_len {
            #[cfg(kani)]
            return Err(McError::Compaction("queue keep/length mismatch".into()));
            #[cfg(not(kani))]
            return Err(McError::Compaction(format!(
                "queue keep length {} != queue length {src_len}",
                keep.len()
            )));
        }
        self.back[idx].clear();
        let mut kept = 0_u32;
        for (&lane, &flag) in self.front[idx].lanes.iter().zip(keep) {
            if flag {
                kept = kept.checked_add(1).ok_or_else(|| {
                    McError::Compaction("kept-element count overflow".into())
                })?;
                self.back[idx].push(lane);
            }
        }
        core::mem::swap(&mut self.front[idx].lanes, &mut self.back[idx]);
        self.back[idx].clear();
        Ok(kept)
    }

    /// Allocated host capacity of `queue`'s front buffer (for zero-realloc tests).
    #[cfg(test)]
    #[must_use]
    fn front_capacity(&self, queue: EventQueue) -> usize {
        self.front[queue.index()].lanes.capacity()
    }

    /// Ensures active front queue buffers can hold at least `cap` lanes
    /// without repeated power-of-two doubling reallocations during a batch.
    fn reserve_front_exact(&mut self, cap: usize) {
        for q in [
            EventQueue::XsLookup,
            EventQueue::AdvanceTrack,
            EventQueue::SurfaceCross,
            EventQueue::Collision,
        ] {
            let lanes = &mut self.front[q.index()].lanes;
            if lanes.capacity() < cap {
                lanes.reserve_exact(cap - lanes.len());
            }
        }
    }
}

// - event scratch helpers section                                                    - //

/// Reserves exact capacity on `vec` only if its current capacity is below `cap`.
#[inline]
fn reserve_exact_if_needed<T>(vec: &mut Vec<T>, cap: usize) {
    if vec.capacity() < cap {
        vec.reserve_exact(cap - vec.len());
    }
}

/// Compacts a lane-aligned vector in place according to `keep` (zero alloc).
#[inline]
fn retain_by_keep<T>(vec: &mut Vec<T>, keep: &[bool]) {
    let mut flags = keep.iter().copied();
    vec.retain(|_| flags.next().unwrap_or(false));
}

impl EventScratch {
    /// Resets per-batch buffers for `n_histories` and `n_tallies`, reserving
    /// exact capacities once and reusing heap allocations across batches.
    pub fn reset_for_batch(&mut self, n_histories: usize, n_tallies: usize) {
        self.macro_xs.clear();
        self.pending_hit.clear();
        self.history_id.clear();
        self.crossings.clear();
        self.collisions.clear();
        self.keep_flags.clear();
        self.plan_offsets.clear();
        self.sort_keys.clear();
        self.sort_tmp.clear();
        self.sort_hist.clear();
        self.stage_lanes.clear();
        self.route_a.clear();
        self.route_b.clear();
        self.route_c.clear();
        self.batch_scores.clear();

        reserve_exact_if_needed(&mut self.macro_xs, n_histories);
        reserve_exact_if_needed(&mut self.pending_hit, n_histories);
        reserve_exact_if_needed(&mut self.history_id, n_histories);
        reserve_exact_if_needed(&mut self.crossings, n_histories);
        reserve_exact_if_needed(&mut self.collisions, n_histories);
        reserve_exact_if_needed(&mut self.keep_flags, n_histories);
        reserve_exact_if_needed(&mut self.plan_offsets, n_histories.saturating_add(1));
        reserve_exact_if_needed(&mut self.stage_lanes, n_histories);
        reserve_exact_if_needed(&mut self.route_a, n_histories);
        reserve_exact_if_needed(&mut self.route_b, n_histories);
        reserve_exact_if_needed(&mut self.batch_scores, n_tallies);

        self.n_histories = n_histories;
        self.n_tallies = n_tallies;
        let total = n_histories.saturating_mul(n_tallies);
        self.per_history_tallies.clear();
        reserve_exact_if_needed(&mut self.per_history_tallies, total);
        self.per_history_tallies.resize(total, 0.0);
    }

    /// Registers one initial active particle lane for `history_id`.
    #[inline]
    fn push_initial_lane(&mut self, history_id: u32) {
        self.macro_xs.push(MacroXs {
            total: 0.0,
            absorption: 0.0,
            fission: None,
        });
        self.pending_hit.push(None);
        self.history_id.push(history_id);
        self.crossings.push(0);
        self.collisions.push(0);
    }

    /// Adds a score contribution to `per_history_tallies[tally * n_histories + h]`.
    #[inline]
    fn add_tally(&mut self, tally_idx: usize, history_id: u32, contribution: f64) {
        let Ok(h) = usize::try_from(history_id) else {
            return;
        };
        let slot = tally_idx * self.n_histories + h;
        if let Some(cell) = self.per_history_tallies.get_mut(slot) {
            *cell += contribution;
        }
    }

    /// Compacts all five per-lane metadata buffers in place according to
    /// `self.keep_flags` with zero temporary heap allocations.
    fn compact_in_place_by_keep(&mut self) {
        retain_by_keep(&mut self.history_id, &self.keep_flags);
        retain_by_keep(&mut self.crossings, &self.keep_flags);
        retain_by_keep(&mut self.collisions, &self.keep_flags);
        retain_by_keep(&mut self.macro_xs, &self.keep_flags);
        retain_by_keep(&mut self.pending_hit, &self.keep_flags);
    }
}

// - event engine implementation section                                              - //

impl Default for EventEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl QueueOps for EventEngine {
    fn new() -> Self {
        Self {
            queues: EventQueues::new(),
            terminated: 0,
        }
    }

    fn lanes(&self, queue: EventQueue) -> Option<&[u32]> {
        Some(self.queues.lanes(queue))
    }

    fn drain(&mut self, queue: EventQueue) -> Result<Vec<u32>, McError> {
        let idx = queue.index();
        let drained = core::mem::take(&mut self.queues.front[idx].lanes);
        Ok(drained)
    }

    fn route(
        &mut self,
        from: EventQueue,
        to: Option<EventQueue>,
        lanes: &[u32],
    ) -> Result<(), McError> {
        if !from.allows_transition(to) {
            #[cfg(kani)]
            return Err(McError::Tracking("invalid event transition".into()));
            #[cfg(not(kani))]
            return Err(McError::Tracking(format!(
                "invalid event transition: {from:?} -> {to:?}"
            )));
        }
        if let Some(target) = to {
            self.queues.front[target.index()]
                .lanes
                .extend_from_slice(lanes);
        } else {
            let count = u64::try_from(lanes.len())
                .map_err(|_| McError::Tracking("termination count overflow".into()))?;
            self.terminated = self.terminated.saturating_add(count);
        }
        Ok(())
    }

    fn compact(&mut self, queue: EventQueue, keep: &[bool]) -> Result<u32, McError> {
        self.queues.compact_in_place(queue, keep)
    }
}

impl EventEngine {
    /// Creates an event engine with pre-allocated queue capacity.
    #[must_use]
    pub fn with_capacity(per_queue_capacity: usize) -> Self {
        Self {
            queues: EventQueues::with_capacity(per_queue_capacity),
            terminated: 0,
        }
    }

    /// Borrows the underlying double-buffered [`EventQueues`].
    #[must_use]
    pub fn queues(&self) -> &EventQueues {
        &self.queues
    }

    /// Total accounted particle terminations routed to `None`.
    #[must_use]
    pub fn terminated_count(&self) -> u64 {
        self.terminated
    }

    /// Resets all queues and termination counters without freeing memory.
    pub fn reset(&mut self) {
        self.queues.clear();
        self.terminated = 0;
    }

    /// Seeds initial source particle lanes into [`EventQueue::XsLookup`]
    /// after validating every lane is strictly less than `bank_len`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] if any lane is out of bounds.
    pub fn seed_xs_lookup(
        &mut self,
        bank_len: u32,
        lanes: &[u32],
    ) -> Result<(), McError> {
        validate_lanes_in_bank(bank_len, lanes)?;
        self.queues.front[EventQueue::XsLookup.index()]
            .lanes
            .extend_from_slice(lanes);
        Ok(())
    }

    /// Validates all `lanes` against `bank.len()` before routing `from -> to`.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] if any lane is out of bank bounds or the
    /// transition is disallowed.
    pub fn route_checked(
        &mut self,
        bank: &ParticleBank,
        from: EventQueue,
        to: Option<EventQueue>,
        lanes: &[u32],
    ) -> Result<(), McError> {
        validate_lanes_in_bank(bank.len(), lanes)?;
        self.route(from, to, lanes)
    }

    /// Applies the requested [`DispatchOrder`] to [`EventQueue::XsLookup`].
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] if a queued lane is out of bank bounds.
    pub fn order_xs_queue(
        &mut self,
        bank: &ParticleBank,
        order: DispatchOrder,
    ) -> Result<(), McError> {
        match order {
            DispatchOrder::Stable | DispatchOrder::Auto => Ok(()),
            DispatchOrder::ByEnergy => {
                self.queues.sort_by_energy(EventQueue::XsLookup, bank)
            }
            DispatchOrder::ByLaneIndex => {
                self.queues.sort_by_lane_index(EventQueue::XsLookup);
                Ok(())
            }
        }
    }

    /// Swaps `queue`'s front lanes into reusable `dst` and clears the front
    /// buffer so both vectors preserve their allocated capacity (zero alloc).
    fn drain_into(&mut self, queue: EventQueue, dst: &mut Vec<u32>) {
        let idx = queue.index();
        dst.clear();
        core::mem::swap(&mut self.queues.front[idx].lanes, dst);
    }

    /// Applies [`DispatchOrder`] to [`EventQueue::XsLookup`] using reusable
    /// `scratch.sort_keys` to eliminate per-round allocation in `ByEnergy`.
    fn order_xs_queue_with_scratch(
        &mut self,
        bank: &ParticleBank,
        order: DispatchOrder,
        scratch: &mut EventScratch,
    ) -> Result<(), McError> {
        match order {
            DispatchOrder::Stable | DispatchOrder::Auto => Ok(()),
            DispatchOrder::ByEnergy => self.queues.sort_by_energy_with_scratch(
                EventQueue::XsLookup,
                bank,
                &mut scratch.sort_keys,
                &mut scratch.sort_tmp,
                &mut scratch.sort_hist,
            ),
            DispatchOrder::ByLaneIndex => {
                self.queues.sort_by_lane_index(EventQueue::XsLookup);
                Ok(())
            }
        }
    }

    /// Stage 1 (`xs_lookup`): drains [`EventQueue::XsLookup`] into reusable
    /// scratch, looks up macroscopic cross sections (using a pure 1-entry MRU
    /// `(cell, energy_bits)` cache for zero-cost coherence on sorted queues),
    /// and routes to [`EventQueue::AdvanceTrack`] with zero heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] on missing material or failed XS
    /// interpolation.
    pub fn stage_xs_lookup(
        &mut self,
        bank: &ParticleBank,
        ctx: &TransportContext,
        scratch: &mut EventScratch,
    ) -> Result<usize, McTransportError> {
        self.drain_into(EventQueue::XsLookup, &mut scratch.stage_lanes);
        let count = scratch.stage_lanes.len();
        let lookup = TableLookup;
        let cells = bank.cell_slice();
        let energies = bank.energy_slice();
        let mut last_lookup: Option<(u32, u64, MacroXs)> = None;

        for &lane in &scratch.stage_lanes {
            let idx = lane_usize(lane)?;
            let cell = *cells.get(idx).ok_or_else(|| {
                McTransportError::History("lane cell out of range".into())
            })?;
            let energy = *energies.get(idx).ok_or_else(|| {
                McTransportError::History("lane energy out of range".into())
            })?;
            let e_bits = energy.to_bits();
            let xs =
                if let Some((c, eb, cached)) = &last_lookup
                    && *c == cell
                    && *eb == e_bits
                {
                    cached.clone()
                } else {
                    let material = material_for(ctx, cell)?;
                    let fresh = lookup.macro_xs(material, &ctx.tables, energy).map_err(
                        |err| McTransportError::History(format!("xs lookup: {err}")),
                    )?;
                    last_lookup = Some((cell, e_bits, fresh.clone()));
                    fresh
                };
            if let Some(slot) = scratch.macro_xs.get_mut(idx) {
                *slot = xs;
            }
        }
        self.route_checked(
            bank,
            EventQueue::XsLookup,
            Some(EventQueue::AdvanceTrack),
            &scratch.stage_lanes,
        )
        .map_err(|err| McTransportError::History(format!("route xs_lookup: {err}")))?;
        scratch.stage_lanes.clear();
        Ok(count)
    }

    /// Stage 2 (`advance_track`, surface zone): drains
    /// [`EventQueue::AdvanceTrack`] into reusable scratch, samples analog free
    /// paths, scores track-length / collision / surface-current tallies into
    /// per-history scratch, advances colliding positions, and routes lanes to
    /// [`EventQueue::SurfaceCross`] or [`EventQueue::Collision`] with zero
    /// heap allocations.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError`] on RNG exhaustion or tally XS failure.
    pub fn stage_advance_track(
        &mut self,
        bank: &mut ParticleBank,
        ctx: &TransportContext,
        requests: &[TallyRequest],
        scratch: &mut EventScratch,
    ) -> Result<usize, McTransportError> {
        self.drain_into(EventQueue::AdvanceTrack, &mut scratch.stage_lanes);
        let count = scratch.stage_lanes.len();
        scratch.route_a.clear();
        scratch.route_b.clear();
        let mut xs_mt_cache = XsMtCache::default();

        // Take stage_lanes out temporarily via a 0-capacity empty swap so
        // `scratch` can be mutated cleanly without allocating.
        let mut lanes = core::mem::take(&mut scratch.stage_lanes);
        let mut to_surface = core::mem::take(&mut scratch.route_a);
        let mut to_collision = core::mem::take(&mut scratch.route_b);

        let res = (|| -> Result<(), McTransportError> {
            for &lane in &lanes {
                if advance_single_lane(
                    bank,
                    lane,
                    ctx,
                    requests,
                    scratch,
                    &mut xs_mt_cache,
                )? {
                    to_surface.push(lane);
                } else {
                    to_collision.push(lane);
                }
            }
            self.route_checked(
                bank,
                EventQueue::AdvanceTrack,
                Some(EventQueue::SurfaceCross),
                &to_surface,
            )
            .map_err(|err| McTransportError::History(format!("route surface: {err}")))?;
            self.route_checked(
                bank,
                EventQueue::AdvanceTrack,
                Some(EventQueue::Collision),
                &to_collision,
            )
            .map_err(|err| {
                McTransportError::History(format!("route collision: {err}"))
            })?;
            Ok(())
        })();

        lanes.clear();
        to_surface.clear();
        to_collision.clear();
        scratch.stage_lanes = lanes;
        scratch.route_a = to_surface;
        scratch.route_b = to_collision;
        res?;
        Ok(count)
    }

    /// Woodcock delta-tracking variant of `advance_track` exercising
    /// `AdvanceTrack -> SurfaceCross | Collision | XsLookup` (virtual).
    ///
    /// # Errors
    ///
    /// Returns [`McError::Tracking`] on majorant violation, RNG failure, or
    /// invalid bank state.
    pub fn stage_advance_woodcock(
        &mut self,
        bank: &mut ParticleBank,
        majorant: &Majorant,
        xs: &impl TotalXs,
        boundary: Option<f64>,
        seed: u64,
    ) -> Result<DeltaTracker, McError> {
        let lanes = self.drain(EventQueue::AdvanceTrack)?;
        let mut tracker = DeltaTracker::new();
        let mut to_surface = Vec::new();
        let mut to_collision = Vec::new();
        let mut to_virtual = Vec::new();

        for &lane in &lanes {
            let p = bank
                .get(lane)
                .ok_or_else(|| McError::Tracking("missing bank lane".into()))?;
            let mut state = ParticleState::new(
                p.position.clone(),
                p.direction.clone(),
                p.energy,
                p.weight,
                p.cell,
            )?;
            let range = StreamAllocator::new(p.rng_stride, 1)?.allocate(0, 0)?;
            let mut rng = SplitMix64::from_range(seed, &range)?;
            // Advance local SplitMix64 to match p.rng_ctr if non-zero.
            for _ in 0..p.rng_ctr {
                let _ = rng.next_word()?;
            }
            let step = tracker.step(majorant, xs, &mut state, &mut rng, boundary)?;
            let draws = rng.counter().saturating_sub(p.rng_ctr);
            for _ in 0..draws {
                let _ = bank.draw_rng_word(lane, seed)?;
            }
            bank.set_position(lane, &state.position)?;
            match step {
                DeltaStep::Boundary { .. } => to_surface.push(lane),
                DeltaStep::Collision { .. } => to_collision.push(lane),
                DeltaStep::Virtual { .. } => to_virtual.push(lane),
            }
        }
        self.route_checked(
            bank,
            EventQueue::AdvanceTrack,
            Some(EventQueue::SurfaceCross),
            &to_surface,
        )?;
        self.route_checked(
            bank,
            EventQueue::AdvanceTrack,
            Some(EventQueue::Collision),
            &to_collision,
        )?;
        self.route_checked(
            bank,
            EventQueue::AdvanceTrack,
            Some(EventQueue::XsLookup),
            &to_virtual,
        )?;
        Ok(tracker)
    }

    /// Stage 3 (`surface_cross`): drains [`EventQueue::SurfaceCross`] into
    /// reusable scratch, executes `CsTracker::cross_surface`, updates bank
    /// position/cell/material, routes internal crossings to
    /// [`EventQueue::XsLookup`], and terminates leaked lanes via
    /// `SurfaceCross -> None` with zero heap allocations.
    ///
    /// Returns the number of histories that leaked in this stage.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::History`] on crossing-budget exhaustion or
    /// invalid hit data.
    pub fn stage_surface_cross(
        &mut self,
        bank: &mut ParticleBank,
        ctx: &TransportContext,
        scratch: &mut EventScratch,
    ) -> Result<u64, McTransportError> {
        self.drain_into(EventQueue::SurfaceCross, &mut scratch.stage_lanes);
        scratch.route_a.clear();
        scratch.route_b.clear();
        let mut lanes = core::mem::take(&mut scratch.stage_lanes);
        let mut to_xs = core::mem::take(&mut scratch.route_a);
        let mut leaked = core::mem::take(&mut scratch.route_b);
        let tracker = CsTracker;

        let res = (|| -> Result<u64, McTransportError> {
            for &lane in &lanes {
                let idx = lane_usize(lane)?;
                let maybe_hit = scratch.pending_hit.get_mut(idx).and_then(Option::take);
                let Some(hit) = maybe_hit else {
                    leaked.push(lane);
                    continue;
                };
                let (pos, dir, energy, weight, cell) =
                    bank.lane_kinematics(idx).ok_or_else(|| {
                        McTransportError::History("lane missing in bank".into())
                    })?;
                let crossings = *scratch.crossings.get(idx).ok_or_else(|| {
                    McTransportError::History("crossings scratch missing".into())
                })?;
                if crossings >= MAX_SURFACE_CROSSINGS {
                    return Err(McTransportError::History(
                        "surface-crossing budget exhausted".into(),
                    ));
                }
                let mut state = ParticleState::new(pos, dir, energy, weight, cell)
                    .map_err(|err| McTransportError::History(format!("state: {err}")))?;
                state.crossings = crossings;
                match tracker.cross_surface(&ctx.geometry, &mut state, &hit) {
                    Ok(Some(_)) => {
                        bank.set_position(lane, &state.position).map_err(|err| {
                            McTransportError::History(format!("set_position: {err}"))
                        })?;
                        bank.set_cell_material(lane, state.cell, state.cell)
                            .map_err(|err| {
                                McTransportError::History(format!("set_cell: {err}"))
                            })?;
                        if let Some(slot) = scratch.crossings.get_mut(idx) {
                            *slot = state.crossings;
                        }
                        to_xs.push(lane);
                    }
                    Ok(None) => {
                        leaked.push(lane);
                    }
                    Err(err) => {
                        return Err(McTransportError::History(format!(
                            "cross_surface: {err}"
                        )));
                    }
                }
            }

            let leaked_count = u64::try_from(leaked.len())
                .map_err(|_| McTransportError::History("leaked count overflow".into()))?;
            self.route_checked(
                bank,
                EventQueue::SurfaceCross,
                Some(EventQueue::XsLookup),
                &to_xs,
            )
            .map_err(|err| McTransportError::History(format!("route to xs: {err}")))?;
            self.route_checked(bank, EventQueue::SurfaceCross, None, &leaked)
                .map_err(|err| McTransportError::History(format!("route leak: {err}")))?;
            Ok(leaked_count)
        })();

        lanes.clear();
        to_xs.clear();
        leaked.clear();
        scratch.stage_lanes = lanes;
        scratch.route_a = to_xs;
        scratch.route_b = leaked;
        res
    }

    /// Stage 4 (`collision`): drains [`EventQueue::Collision`] into reusable
    /// scratch, samples capture / fission / elastic-scatter in exact
    /// `transport::collision` draw order (`outcome`, `mu`, `phi`), updates
    /// scattered directions, and routes lanes to [`EventQueue::XsLookup`],
    /// [`EventQueue::FissionBank`], or `None` (captured) with zero heap
    /// allocations.
    ///
    /// Returns the number of histories absorbed in this stage.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError::Collision`] or [`McTransportError::History`]
    /// on budget exhaustion, invalid XS/nu, or RNG failure.
    pub fn stage_collision(
        &mut self,
        bank: &mut ParticleBank,
        ctx: &TransportContext,
        scratch: &mut EventScratch,
        fission_nu: Option<f64>,
    ) -> Result<u64, McTransportError> {
        self.drain_into(EventQueue::Collision, &mut scratch.stage_lanes);
        scratch.route_a.clear();
        scratch.route_b.clear();
        scratch.route_c.clear();
        let mut lanes = core::mem::take(&mut scratch.stage_lanes);
        let mut to_xs = core::mem::take(&mut scratch.route_a);
        let mut to_fission = core::mem::take(&mut scratch.route_b);
        let mut absorbed = core::mem::take(&mut scratch.route_c);

        let res = (|| -> Result<u64, McTransportError> {
            for &lane in &lanes {
                match collide_single_lane(bank, lane, ctx, scratch, fission_nu)? {
                    CollisionRoute::Scatter => to_xs.push(lane),
                    CollisionRoute::Fission => to_fission.push(lane),
                    CollisionRoute::Absorbed => absorbed.push(lane),
                }
            }

            let absorbed_count = u64::try_from(absorbed.len() + to_fission.len())
                .map_err(|_| {
                    McTransportError::History("absorbed count overflow".into())
                })?;
            self.route_checked(
                bank,
                EventQueue::Collision,
                Some(EventQueue::XsLookup),
                &to_xs,
            )
            .map_err(|err| McTransportError::History(format!("route scatter: {err}")))?;
            self.route_checked(
                bank,
                EventQueue::Collision,
                Some(EventQueue::FissionBank),
                &to_fission,
            )
            .map_err(|err| McTransportError::History(format!("route fission: {err}")))?;
            self.route_checked(bank, EventQueue::Collision, None, &absorbed)
                .map_err(|err| {
                    McTransportError::History(format!("route absorb: {err}"))
                })?;
            Ok(absorbed_count)
        })();

        lanes.clear();
        to_xs.clear();
        to_fission.clear();
        absorbed.clear();
        scratch.stage_lanes = lanes;
        scratch.route_a = to_xs;
        scratch.route_b = to_fission;
        scratch.route_c = absorbed;
        res
    }

    /// Stage 5 (`compact_queue`): compacts `bank` into `back_bank` (zero
    /// allocation) keeping only lanes currently scheduled in
    /// [`EventQueue::XsLookup`], compacts `scratch` in place with zero
    /// allocations, swaps banks, and remaps `XsLookup` lane indices through
    /// reusable exclusive prefix-sum offsets.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Compaction`] on plan or capacity errors.
    pub fn stage_compact_queue(
        &mut self,
        bank: &mut ParticleBank,
        back_bank: &mut ParticleBank,
        scratch: &mut EventScratch,
    ) -> Result<u32, McError> {
        if self.queues.lanes(EventQueue::XsLookup).is_empty() {
            bank.clear();
            scratch.macro_xs.clear();
            scratch.pending_hit.clear();
            scratch.history_id.clear();
            scratch.crossings.clear();
            scratch.collisions.clear();
            return Ok(0);
        }
        let active = usize::try_from(bank.len())
            .map_err(|_| McError::Compaction("bank len overflow".into()))?;
        scratch.keep_flags.clear();
        scratch.keep_flags.resize(active, false);
        for &lane in self.queues.lanes(EventQueue::XsLookup) {
            let idx = usize::try_from(lane)
                .map_err(|_| McError::Compaction("lane overflow".into()))?;
            let slot = scratch.keep_flags.get_mut(idx).ok_or_else(|| {
                McError::Compaction(format!("queued lane {lane} outside bank"))
            })?;
            *slot = true;
        }

        // Build exclusive prefix-sum remap table directly into reusable workspace.
        scratch.plan_offsets.clear();
        let needed = active.checked_add(1).ok_or_else(|| {
            McError::Compaction("compaction input length overflow".into())
        })?;
        reserve_exact_if_needed(&mut scratch.plan_offsets, needed);
        scratch.plan_offsets.push(0);
        let mut kept = 0_u32;
        for &flag in &scratch.keep_flags {
            if flag {
                kept = kept.checked_add(1).ok_or_else(|| {
                    McError::Compaction("kept-element count overflow".into())
                })?;
            }
            scratch.plan_offsets.push(kept);
        }

        // Fast path: when every active lane remains live, bank and scratch
        // layouts are already dense and every prefix offset is the identity.
        if kept == bank.len() {
            return Ok(kept);
        }

        let gathered =
            bank.compact_into_checked_keep(&scratch.keep_flags, kept, back_bank)?;
        scratch.compact_in_place_by_keep();
        core::mem::swap(bank, back_bank);

        // Remap queued lane indices through the deterministic prefix offsets.
        let xs_lanes = &mut self.queues.front[EventQueue::XsLookup.index()].lanes;
        for lane in xs_lanes.iter_mut() {
            let idx = usize::try_from(*lane)
                .map_err(|_| McError::Compaction("lane overflow".into()))?;
            let remapped = *scratch.plan_offsets.get(idx).ok_or_else(|| {
                McError::Compaction("offset missing during remap".into())
            })?;
            *lane = remapped;
        }
        Ok(gathered)
    }

    /// Stage 6 (`reduce_tallies`): canonically reduces per-history batch
    /// tallies across all registered tally requests.
    ///
    /// # Errors
    ///
    /// Returns [`McError::Estimator`] on invalid schedule or non-finite values.
    pub fn stage_reduce_tallies(
        scratch: &EventScratch,
        cta_schedule: Option<&[usize]>,
    ) -> Result<Vec<f64>, McError> {
        if scratch.n_tallies == 0 {
            return Ok(Vec::new());
        }
        reduce_tallies(
            &scratch.per_history_tallies,
            scratch.n_histories,
            scratch.n_tallies,
            cta_schedule,
        )
    }

    /// Runs a full fixed-source campaign (inactive + active batches) using the
    /// event-based six-stage loop with default options.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError`] on invalid configuration, tracking,
    /// collision, or tally failure.
    pub fn run_fixed_source(
        &mut self,
        ctx: &TransportContext,
        tallies: &[TallyRequest],
    ) -> Result<FixedSourceSummary, McTransportError> {
        self.run_fixed_source_with_options(ctx, tallies, &EventRunOptions::default())
    }

    /// Runs a full fixed-source campaign with explicit [`EventRunOptions`]
    /// (energy/lane-index dispatch ordering and optional CTA arrival schedule).
    ///
    /// Allocates only two double-buffered [`ParticleBank`]s (`bank` +
    /// `back_bank`), skipping bank-snapshot cloning when no snapshot is
    /// requested.
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError`] on invalid configuration, tracking,
    /// collision, or tally failure.
    pub fn run_fixed_source_with_options(
        &mut self,
        ctx: &TransportContext,
        tallies: &[TallyRequest],
        opts: &EventRunOptions,
    ) -> Result<FixedSourceSummary, McTransportError> {
        let (summary, _snapshot) =
            self.run_fixed_source_core(ctx, tallies, opts, false)?;
        Ok(summary)
    }

    /// Runs a fixed-source campaign and also returns the populated initial
    /// bank of the final batch (for bitwise bank-state parity verification).
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError`] on any transport or validation error.
    pub fn run_fixed_source_with_bank_snapshot(
        &mut self,
        ctx: &TransportContext,
        tallies: &[TallyRequest],
        opts: &EventRunOptions,
    ) -> Result<(FixedSourceSummary, ParticleBank), McTransportError> {
        let (summary, snapshot) = self.run_fixed_source_core(ctx, tallies, opts, true)?;
        let bank = snapshot.ok_or_else(|| {
            McTransportError::History("missing final batch snapshot".into())
        })?;
        Ok((summary, bank))
    }

    fn run_fixed_source_core(
        &mut self,
        ctx: &TransportContext,
        tallies: &[TallyRequest],
        opts: &EventRunOptions,
        capture_snapshot: bool,
    ) -> Result<(FixedSourceSummary, Option<ParticleBank>), McTransportError> {
        ctx.config.validate()?;
        let cap_u32 = u32::try_from(ctx.config.histories_per_batch).map_err(|_| {
            McTransportError::History("histories_per_batch exceeds u32".into())
        })?;
        let cap_usize = usize::try_from(cap_u32).map_err(|_| {
            McTransportError::History("histories_per_batch exceeds usize".into())
        })?;

        let mut batch_tally = BatchTally::default();
        for req in tallies {
            batch_tally.register(req)?;
        }
        let mut bank = ParticleBank::with_capacity(cap_u32)
            .map_err(|err| McTransportError::History(format!("bank alloc: {err}")))?;
        let mut back_bank = ParticleBank::with_capacity(cap_u32).map_err(|err| {
            McTransportError::History(format!("back bank alloc: {err}"))
        })?;
        let mut last_snapshot: Option<ParticleBank> = None;
        let mut scratch = EventScratch::default();
        self.queues.reserve_front_exact(cap_usize);

        let allocator =
            StreamAllocator::new(HISTORY_RNG_STRIDE, ctx.config.histories_per_batch)
                .map_err(|err| {
                    McTransportError::History(format!("rng allocator: {err}"))
                })?;

        let total_batches =
            u64::from(ctx.config.inactive_batches) + u64::from(ctx.config.active_batches);
        let mut active_histories = 0_u64;
        let mut active_leaked = 0_u64;
        let mut active_absorbed = 0_u64;
        let norm = count_to_f64(ctx.config.histories_per_batch);

        for batch in 0..total_batches {
            self.reset();
            bank.clear();
            back_bank.clear();
            scratch.reset_for_batch(cap_usize, tallies.len());

            seed_batch_bank(ctx, batch, &allocator, &mut bank, &mut scratch)?;
            if capture_snapshot && batch + 1 == total_batches {
                last_snapshot = Some(bank.clone());
            }
            // Seed initial lanes 0..bank.len() directly without a temp Vec.
            self.queues.front[EventQueue::XsLookup.index()]
                .lanes
                .extend(0..bank.len());

            let mut batch_leaked = 0_u64;
            let mut batch_absorbed = 0_u64;
            while !self.queues.lanes(EventQueue::XsLookup).is_empty() {
                self.order_xs_queue_with_scratch(&bank, opts.dispatch, &mut scratch)
                    .map_err(|err| {
                        McTransportError::History(format!("order queue: {err}"))
                    })?;
                let _ = self.stage_xs_lookup(&bank, ctx, &mut scratch)?;
                let _ =
                    self.stage_advance_track(&mut bank, ctx, tallies, &mut scratch)?;
                batch_leaked = batch_leaked.saturating_add(self.stage_surface_cross(
                    &mut bank,
                    ctx,
                    &mut scratch,
                )?);
                batch_absorbed = batch_absorbed.saturating_add(self.stage_collision(
                    &mut bank,
                    ctx,
                    &mut scratch,
                    None,
                )?);
                let _ = self
                    .stage_compact_queue(&mut bank, &mut back_bank, &mut scratch)
                    .map_err(|err| {
                        McTransportError::History(format!("compact: {err}"))
                    })?;
            }

            if batch >= u64::from(ctx.config.inactive_batches) {
                active_histories =
                    active_histories.saturating_add(ctx.config.histories_per_batch);
                active_leaked = active_leaked.saturating_add(batch_leaked);
                active_absorbed = active_absorbed.saturating_add(batch_absorbed);
                record_active_batch_tallies(
                    &mut scratch,
                    opts.cta_schedule.as_deref(),
                    norm,
                    &mut batch_tally,
                )?;
            }
        }

        let leakage_fraction = if active_histories == 0 {
            0.0
        } else {
            count_to_f64(active_leaked) / count_to_f64(active_histories)
        };
        Ok((
            FixedSourceSummary {
                histories: active_histories,
                leaked: active_leaked,
                absorbed: active_absorbed,
                leakage_fraction,
                tallies: batch_tally.summarize(),
            },
            last_snapshot,
        ))
    }
}

// - canonical sequential reference section                                           - //

impl CanonicalCpuReference {
    /// Runs `ctx` sequentially one history at a time while accumulating
    /// per-history scores reduced with [`canonical_reduce_f64`] (matching
    /// `L1_MC_Reduction.v` and `kernels/reduce_tallies.cu`).
    ///
    /// # Errors
    ///
    /// Returns [`McTransportError`] on invalid configuration, tracking,
    /// collision, or tally failure.
    pub fn run_fixed_source(
        &self,
        ctx: &TransportContext,
        tallies: &[TallyRequest],
    ) -> Result<(FixedSourceSummary, ParticleBank), McTransportError> {
        ctx.config.validate()?;
        let cap_u32 = u32::try_from(ctx.config.histories_per_batch).map_err(|_| {
            McTransportError::History("histories_per_batch exceeds u32".into())
        })?;
        let cap_usize = usize::try_from(cap_u32).map_err(|_| {
            McTransportError::History("histories_per_batch exceeds usize".into())
        })?;
        let mut batch_tally = BatchTally::default();
        for req in tallies {
            batch_tally.register(req)?;
        }
        let allocator =
            StreamAllocator::new(HISTORY_RNG_STRIDE, ctx.config.histories_per_batch)
                .map_err(|err| {
                    McTransportError::History(format!("rng allocator: {err}"))
                })?;
        let mut batch_bank = ParticleBank::with_capacity(cap_u32)
            .map_err(|err| McTransportError::History(format!("bank alloc: {err}")))?;
        let mut last_snapshot: Option<ParticleBank> = None;
        let total_batches =
            u64::from(ctx.config.inactive_batches) + u64::from(ctx.config.active_batches);
        let mut active_histories = 0_u64;
        let mut active_leaked = 0_u64;
        let mut active_absorbed = 0_u64;
        let mut scratch = EventScratch::default();
        let norm = count_to_f64(ctx.config.histories_per_batch);

        for batch in 0..total_batches {
            scratch.reset_for_batch(cap_usize, tallies.len());
            batch_bank.clear();
            seed_batch_bank(ctx, batch, &allocator, &mut batch_bank, &mut scratch)?;
            if batch + 1 == total_batches {
                last_snapshot = Some(batch_bank.clone());
            }

            let mut batch_leaked = 0_u64;
            let mut batch_absorbed = 0_u64;
            let mut xs_mt_cache = XsMtCache::default();
            for lane in 0..batch_bank.len() {
                let leaked = run_single_history_from_bank(
                    &mut batch_bank,
                    lane,
                    ctx,
                    tallies,
                    &mut scratch,
                    &mut xs_mt_cache,
                )?;
                if leaked {
                    batch_leaked = batch_leaked.saturating_add(1);
                } else {
                    batch_absorbed = batch_absorbed.saturating_add(1);
                }
            }

            if batch >= u64::from(ctx.config.inactive_batches) {
                active_histories =
                    active_histories.saturating_add(ctx.config.histories_per_batch);
                active_leaked = active_leaked.saturating_add(batch_leaked);
                active_absorbed = active_absorbed.saturating_add(batch_absorbed);
                record_active_batch_tallies(&mut scratch, None, norm, &mut batch_tally)?;
            }
        }

        let leakage_fraction = if active_histories == 0 {
            0.0
        } else {
            count_to_f64(active_leaked) / count_to_f64(active_histories)
        };
        let snapshot = last_snapshot
            .ok_or_else(|| McTransportError::History("missing snapshot".into()))?;
        Ok((
            FixedSourceSummary {
                histories: active_histories,
                leaked: active_leaked,
                absorbed: active_absorbed,
                leakage_fraction,
                tallies: batch_tally.summarize(),
            },
            snapshot,
        ))
    }
}

// - internal helpers section                                                         - //

/// Routing outcome of one colliding neutron in [`EventEngine::stage_collision`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CollisionRoute {
    Scatter,
    Fission,
    Absorbed,
}

/// Samples one collision event in exact `transport::collision` draw order.
fn collide_single_lane(
    bank: &mut ParticleBank,
    lane: u32,
    ctx: &TransportContext,
    scratch: &mut EventScratch,
    fission_nu: Option<f64>,
) -> Result<CollisionRoute, McTransportError> {
    let idx = lane_usize(lane)?;
    let xs = scratch
        .macro_xs
        .get(idx)
        .cloned()
        .ok_or_else(|| McTransportError::Collision("missing macro xs".into()))?;
    if xs.total <= 0.0 {
        return Err(McTransportError::Collision(
            "total xs not positive at collision site".into(),
        ));
    }
    let coll_slot = scratch
        .collisions
        .get_mut(idx)
        .ok_or_else(|| McTransportError::History("collisions scratch missing".into()))?;
    *coll_slot = coll_slot.saturating_add(1);
    if *coll_slot >= MAX_COLLISIONS_PER_HISTORY {
        return Err(McTransportError::History(
            "collision budget exhausted".into(),
        ));
    }

    let fission = xs.fission.unwrap_or(0.0).clamp(0.0, xs.absorption);
    let capture = (xs.absorption - fission).clamp(0.0, xs.total);
    let p_fission = (fission / xs.total).clamp(0.0, 1.0);
    let p_capture = (capture / xs.total).clamp(0.0, 1.0);
    let p_absorb = (p_fission + p_capture).min(1.0);
    let draw = bank
        .draw_rng_f64(lane, ctx.config.seed)
        .map_err(|err| McTransportError::Collision(format!("rng: {err}")))?;

    if draw < p_fission {
        if let Some(nu) = fission_nu {
            if !nu.is_finite() || nu <= 0.0 || nu > MAX_FISSION_NU {
                return Err(McTransportError::Collision(format!(
                    "fission nu {nu} outside (0, {MAX_FISSION_NU}]"
                )));
            }
            let _ = bank
                .draw_rng_f64(lane, ctx.config.seed)
                .map_err(|err| McTransportError::Collision(format!("rng: {err}")))?;
            return Ok(CollisionRoute::Fission);
        }
        return Ok(CollisionRoute::Absorbed);
    }
    if draw < p_absorb {
        return Ok(CollisionRoute::Absorbed);
    }

    // Exact transport::collision::sample_secondary draw order: mu, phi.
    let r_mu = bank
        .draw_rng_f64(lane, ctx.config.seed)
        .map_err(|err| McTransportError::Collision(format!("rng: {err}")))?;
    let r_phi = bank
        .draw_rng_f64(lane, ctx.config.seed)
        .map_err(|err| McTransportError::Collision(format!("rng: {err}")))?;
    let mu = 2.0 * r_mu - 1.0;
    let phi = std::f64::consts::TAU * r_phi;
    let sin_theta = (1.0 - mu * mu).sqrt();
    let (sin_phi, cos_phi) = phi.sin_cos();
    let dir = Direction::new(sin_theta * cos_phi, sin_theta * sin_phi, mu)
        .map_err(|err| McTransportError::Collision(format!("secondary: {err}")))?;
    bank.set_direction(lane, &dir)
        .map_err(|err| McTransportError::Collision(format!("set_direction: {err}")))?;
    Ok(CollisionRoute::Scatter)
}

/// Reduces and normalizes active-batch tallies directly into `batch_tally`.
fn record_active_batch_tallies(
    scratch: &mut EventScratch,
    cta_schedule: Option<&[usize]>,
    norm: f64,
    batch_tally: &mut BatchTally,
) -> Result<(), McTransportError> {
    scratch.batch_scores.clear();
    if scratch.n_tallies > 0 {
        reduce_tallies_into(
            &scratch.per_history_tallies,
            scratch.n_histories,
            scratch.n_tallies,
            cta_schedule,
            &mut scratch.batch_scores,
        )
        .map_err(|err| McTransportError::Tally(format!("reduce: {err}")))?;
        for val in &mut scratch.batch_scores {
            *val /= norm;
        }
    }
    batch_tally.record_batch(&scratch.batch_scores)?;
    Ok(())
}

/// Maps any IEEE-754 `f64` to an order-preserving `u64` key identical to
/// [`f64::total_cmp`].
#[inline]
const fn f64_total_order_key(x: f64) -> u64 {
    let bits = x.to_bits();
    if (bits >> 63) != 0 {
        !bits
    } else {
        bits ^ (1_u64 << 63)
    }
}

/// Pure 1-entry MRU cache for `TableLookup::macro_xs_mt` within a single
/// transport stage (bit-identical because `macro_xs_mt` is deterministic).
#[derive(Debug, Clone, Copy, Default)]
struct XsMtCache {
    last: Option<(u32, u32, u64, f64)>,
}

impl XsMtCache {
    #[inline]
    fn get_or_lookup(
        &mut self,
        ctx: &TransportContext,
        cell: u32,
        reaction: u32,
        energy: f64,
        label: &str,
    ) -> Result<f64, McTransportError> {
        let e_bits = energy.to_bits();
        if let Some((c, mt, eb, val)) = self.last
            && c == cell
            && mt == reaction
            && eb == e_bits
        {
            return Ok(val);
        }
        let material = material_for(ctx, cell)?;
        let val = TableLookup
            .macro_xs_mt(material, &ctx.tables, reaction, energy)
            .map_err(|err| McTransportError::Tally(format!("{label}: {err}")))?;
        self.last = Some((cell, reaction, e_bits, val));
        Ok(val)
    }
}

fn validate_lanes_in_bank(bank_len: u32, lanes: &[u32]) -> Result<(), McError> {
    for &lane in lanes {
        if lane >= bank_len {
            return Err(McError::Tracking(format!(
                "lane {lane} outside active bank length {bank_len}"
            )));
        }
    }
    Ok(())
}

fn lane_usize(lane: u32) -> Result<usize, McTransportError> {
    usize::try_from(lane)
        .map_err(|_| McTransportError::History("lane index overflows usize".into()))
}

fn material_for(
    ctx: &TransportContext,
    cell: u32,
) -> Result<&Material, McTransportError> {
    let idx = usize::try_from(cell)
        .map_err(|_| McTransportError::History("cell index overflow".into()))?;
    ctx.materials
        .get(idx)
        .ok_or_else(|| McTransportError::History(format!("no material for cell {cell}")))
}

fn seed_batch_bank(
    ctx: &TransportContext,
    batch: u64,
    allocator: &StreamAllocator,
    bank: &mut ParticleBank,
    scratch: &mut EventScratch,
) -> Result<(), McTransportError> {
    let sampler = IsotropicSource;
    let tracker = CsTracker;
    for history in 0..ctx.config.histories_per_batch {
        let range = allocator
            .allocate(batch, history)
            .map_err(|err| McTransportError::History(format!("rng range: {err}")))?;
        let mut rng = SplitMix64::from_range(ctx.config.seed, &range)
            .map_err(|err| McTransportError::History(format!("rng stream: {err}")))?;
        let birth = sampler.sample(&ctx.source, &mut rng)?;
        let cell = tracker
            .locate(&ctx.geometry, &birth.position)
            .ok_or_else(|| {
                McTransportError::Source("birth point outside geometry".into())
            })?;
        let particle = Particle {
            position: birth.position,
            direction: birth.direction,
            energy: birth.energy,
            weight: 1.0,
            material: cell,
            cell,
            rng_base: range.base(),
            rng_stride: range.stride(),
            rng_ctr: rng.counter(),
        };
        let _ = bank
            .push(&particle)
            .map_err(|err| McTransportError::History(format!("bank push: {err}")))?;
        let h_u32 = u32::try_from(history)
            .map_err(|_| McTransportError::History("history id overflow".into()))?;
        scratch.push_initial_lane(h_u32);
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "explicit per-lane physics scalars keep scoring pure and borrow-friendly"
)]
fn score_track_length_lane(
    requests: &[TallyRequest],
    ctx: &TransportContext,
    cell: u32,
    energy: f64,
    weight: f64,
    path: f64,
    history_id: u32,
    scratch: &mut EventScratch,
    xs_mt_cache: &mut XsMtCache,
) -> Result<(), McTransportError> {
    for (tally_idx, req) in requests.iter().enumerate() {
        if req.kind != EstimatorKind::TrackLength
            || req.id.cell != cell
            || req.id.energy_bin != 0
        {
            continue;
        }
        let xs = xs_mt_cache.get_or_lookup(
            ctx,
            cell,
            req.id.reaction,
            energy,
            "track-length xs",
        )?;
        scratch.add_tally(tally_idx, history_id, weight * path * xs);
    }
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "explicit per-lane physics scalars keep scoring pure and borrow-friendly"
)]
fn score_collision_lane(
    requests: &[TallyRequest],
    ctx: &TransportContext,
    cell: u32,
    energy: f64,
    weight: f64,
    macro_xs: &MacroXs,
    history_id: u32,
    scratch: &mut EventScratch,
    xs_mt_cache: &mut XsMtCache,
) -> Result<(), McTransportError> {
    if macro_xs.total <= 0.0 {
        return Ok(());
    }
    for (tally_idx, req) in requests.iter().enumerate() {
        if req.kind != EstimatorKind::Collision
            || req.id.cell != cell
            || req.id.energy_bin != 0
        {
            continue;
        }
        let xs = xs_mt_cache.get_or_lookup(
            ctx,
            cell,
            req.id.reaction,
            energy,
            "collision xs",
        )?;
        scratch.add_tally(tally_idx, history_id, weight * xs / macro_xs.total);
    }
    Ok(())
}

fn score_surface_current_lane(
    requests: &[TallyRequest],
    cell: u32,
    weight: f64,
    hit: &Hit,
    history_id: u32,
    scratch: &mut EventScratch,
) {
    if !weight.is_finite() || weight <= 0.0 {
        return;
    }
    let contribution = match hit.sense {
        Sense::Positive => weight,
        Sense::Negative => -weight,
    };
    for (tally_idx, req) in requests.iter().enumerate() {
        if req.kind != EstimatorKind::SurfaceCurrent
            || req.id.cell != cell
            || req.id.energy_bin != 0
        {
            continue;
        }
        let surface = usize::try_from(req.id.reaction).unwrap_or(usize::MAX);
        if surface != hit.surface {
            continue;
        }
        scratch.add_tally(tally_idx, history_id, contribution);
    }
}

/// Advances one surface-zone lane, scoring tallies and returning `true` when
/// routed to [`EventQueue::SurfaceCross`] or `false` for [`EventQueue::Collision`].
fn advance_single_lane(
    bank: &mut ParticleBank,
    lane: u32,
    ctx: &TransportContext,
    requests: &[TallyRequest],
    scratch: &mut EventScratch,
    xs_mt_cache: &mut XsMtCache,
) -> Result<bool, McTransportError> {
    let idx = lane_usize(lane)?;
    let (pos, dir, energy, weight, cell) = bank
        .lane_kinematics(idx)
        .ok_or_else(|| McTransportError::History("lane missing in bank".into()))?;
    let xs = scratch
        .macro_xs
        .get(idx)
        .cloned()
        .ok_or_else(|| McTransportError::History("xs scratch missing".into()))?;
    let hist = *scratch
        .history_id
        .get(idx)
        .ok_or_else(|| McTransportError::History("history id missing".into()))?;
    let ray = Ray {
        origin: pos.clone(),
        dir: dir.clone(),
    };
    let boundary = CsTracker.distance_to_boundary(&ctx.geometry, &ray);

    if xs.total <= 0.0 {
        if let Some(hit) = boundary {
            score_boundary_hit(
                requests,
                ctx,
                cell,
                energy,
                weight,
                &hit,
                hist,
                scratch,
                xs_mt_cache,
            )?;
            set_pending_hit(scratch, idx, Some(hit));
        } else {
            set_pending_hit(scratch, idx, None);
        }
        return Ok(true);
    }

    let r = bank
        .draw_rng_f64(lane, ctx.config.seed)
        .map_err(|err| McTransportError::History(format!("rng: {err}")))?;
    let dist_c = -(1.0 - r).ln() / xs.total;
    if let Some(hit) = boundary
        && hit.distance < dist_c
    {
        score_boundary_hit(
            requests,
            ctx,
            cell,
            energy,
            weight,
            &hit,
            hist,
            scratch,
            xs_mt_cache,
        )?;
        set_pending_hit(scratch, idx, Some(hit));
        return Ok(true);
    }

    score_track_length_lane(
        requests,
        ctx,
        cell,
        energy,
        weight,
        dist_c,
        hist,
        scratch,
        xs_mt_cache,
    )?;
    let next_pos = pos.offset(&dir, dist_c);
    bank.set_position(lane, &next_pos)
        .map_err(|err| McTransportError::History(format!("set_position: {err}")))?;
    score_collision_lane(
        requests,
        ctx,
        cell,
        energy,
        weight,
        &xs,
        hist,
        scratch,
        xs_mt_cache,
    )?;
    Ok(false)
}

fn set_pending_hit(scratch: &mut EventScratch, idx: usize, hit: Option<Hit>) {
    if let Some(slot) = scratch.pending_hit.get_mut(idx) {
        *slot = hit;
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "explicit per-lane physics scalars keep scoring pure and borrow-friendly"
)]
fn score_boundary_hit(
    requests: &[TallyRequest],
    ctx: &TransportContext,
    cell: u32,
    energy: f64,
    weight: f64,
    hit: &Hit,
    hist: u32,
    scratch: &mut EventScratch,
    xs_mt_cache: &mut XsMtCache,
) -> Result<(), McTransportError> {
    score_track_length_lane(
        requests,
        ctx,
        cell,
        energy,
        weight,
        hit.distance,
        hist,
        scratch,
        xs_mt_cache,
    )?;
    score_surface_current_lane(requests, cell, weight, hit, hist, scratch);
    Ok(())
}

/// Samples isotropic scatter or capture inside sequential reference transport.
/// Returns `Ok(true)` if the particle was absorbed, `Ok(false)` if scattered.
fn resolve_reference_collision(
    bank: &mut ParticleBank,
    lane: u32,
    seed: u64,
    macro_xs: &MacroXs,
    state: &mut ParticleState,
) -> Result<bool, McTransportError> {
    let fission = macro_xs
        .fission
        .unwrap_or(0.0)
        .clamp(0.0, macro_xs.absorption);
    let capture = (macro_xs.absorption - fission).clamp(0.0, macro_xs.total);
    let p_fission = (fission / macro_xs.total).clamp(0.0, 1.0);
    let p_capture = (capture / macro_xs.total).clamp(0.0, 1.0);
    let p_absorb = (p_fission + p_capture).min(1.0);
    let draw = bank
        .draw_rng_f64(lane, seed)
        .map_err(|err| McTransportError::Collision(format!("rng: {err}")))?;
    if draw < p_absorb {
        return Ok(true);
    }
    let r_mu = bank
        .draw_rng_f64(lane, seed)
        .map_err(|err| McTransportError::Collision(format!("rng: {err}")))?;
    let r_phi = bank
        .draw_rng_f64(lane, seed)
        .map_err(|err| McTransportError::Collision(format!("rng: {err}")))?;
    let mu = 2.0 * r_mu - 1.0;
    let phi = std::f64::consts::TAU * r_phi;
    let sin_theta = (1.0 - mu * mu).sqrt();
    let (sin_phi, cos_phi) = phi.sin_cos();
    state.direction = Direction::new(sin_theta * cos_phi, sin_theta * sin_phi, mu)
        .map_err(|err| McTransportError::Collision(format!("secondary: {err}")))?;
    Ok(false)
}

/// Scores and executes one boundary crossing in sequential reference mode.
/// Returns `Ok(true)` if the particle leaked, `Ok(false)` if it stayed inside.
fn cross_boundary_in_history(
    ctx: &TransportContext,
    requests: &[TallyRequest],
    state: &mut ParticleState,
    hit: &Hit,
    lane: u32,
    scratch: &mut EventScratch,
    xs_mt_cache: &mut XsMtCache,
) -> Result<bool, McTransportError> {
    score_track_length_lane(
        requests,
        ctx,
        state.cell,
        state.energy,
        state.weight,
        hit.distance,
        lane,
        scratch,
        xs_mt_cache,
    )?;
    score_surface_current_lane(requests, state.cell, state.weight, hit, lane, scratch);
    match CsTracker.cross_surface(&ctx.geometry, state, hit) {
        Ok(Some(_)) => Ok(false),
        Ok(None) => Ok(true),
        Err(err) => Err(McTransportError::History(format!("cross_surface: {err}"))),
    }
}

/// Runs one history sequentially to termination (returns `true` if leaked).
fn run_single_history_from_bank(
    bank: &mut ParticleBank,
    lane: u32,
    ctx: &TransportContext,
    requests: &[TallyRequest],
    scratch: &mut EventScratch,
    xs_mt_cache: &mut XsMtCache,
) -> Result<bool, McTransportError> {
    let lookup = TableLookup;
    let idx = lane_usize(lane)?;
    let (pos, dir, energy, weight, cell) = bank
        .lane_kinematics(idx)
        .ok_or_else(|| McTransportError::History("lane missing".into()))?;
    let mut state = ParticleState::new(pos, dir, energy, weight, cell)
        .map_err(|err| McTransportError::History(format!("state: {err}")))?;
    let mut collisions = 0_u32;

    loop {
        let material = material_for(ctx, state.cell)?;
        let macro_xs = lookup
            .macro_xs(material, &ctx.tables, state.energy)
            .map_err(|err| McTransportError::History(format!("xs: {err}")))?;
        let ray = Ray {
            origin: state.position.clone(),
            dir: state.direction.clone(),
        };
        let boundary = CsTracker.distance_to_boundary(&ctx.geometry, &ray);
        if macro_xs.total <= 0.0 {
            let Some(hit) = boundary else {
                return Ok(true);
            };
            if cross_boundary_in_history(
                ctx,
                requests,
                &mut state,
                &hit,
                lane,
                scratch,
                xs_mt_cache,
            )? {
                return Ok(true);
            }
            continue;
        }

        let r = bank
            .draw_rng_f64(lane, ctx.config.seed)
            .map_err(|err| McTransportError::History(format!("rng: {err}")))?;
        let dist_c = -(1.0 - r).ln() / macro_xs.total;
        if let Some(hit) = boundary
            && hit.distance < dist_c
        {
            if cross_boundary_in_history(
                ctx,
                requests,
                &mut state,
                &hit,
                lane,
                scratch,
                xs_mt_cache,
            )? {
                return Ok(true);
            }
            continue;
        }

        score_track_length_lane(
            requests,
            ctx,
            state.cell,
            state.energy,
            state.weight,
            dist_c,
            lane,
            scratch,
            xs_mt_cache,
        )?;
        state.position = state.position.offset(&state.direction, dist_c);
        score_collision_lane(
            requests,
            ctx,
            state.cell,
            state.energy,
            state.weight,
            &macro_xs,
            lane,
            scratch,
            xs_mt_cache,
        )?;
        collisions = collisions.saturating_add(1);
        if collisions >= MAX_COLLISIONS_PER_HISTORY {
            return Err(McTransportError::History(
                "collision budget exhausted".into(),
            ));
        }
        if resolve_reference_collision(
            bank,
            lane,
            ctx.config.seed,
            &macro_xs,
            &mut state,
        )? {
            return Ok(false);
        }
    }
}

// - tests section                                                                    - //

#[cfg(test)]
mod tests {
    use super::*;
    use atome_mc_kernel::geometry::Point;

    struct ConstantXs(f64);

    impl TotalXs for ConstantXs {
        fn total(&self, _position: &Point, _energy: f64) -> Result<f64, McError> {
            Ok(self.0)
        }
    }

    fn make_particle(energy: f64, base: u64) -> Result<Particle, McError> {
        Ok(Particle {
            position: Point::new(0.0, 0.0, 0.0),
            direction: Direction::new(1.0, 0.0, 0.0)?,
            energy,
            weight: 1.0,
            material: 0,
            cell: 0,
            rng_base: base,
            rng_stride: 64,
            rng_ctr: 0,
        })
    }

    /// Generates all `4! = 24` permutations of `0..4`.
    fn s4_schedules() -> Vec<Vec<usize>> {
        // Heap's algorithm (deterministic, zero external deps).
        fn permute(k: usize, arr: &mut [usize; 4], out: &mut Vec<Vec<usize>>) {
            if k == 1 {
                out.push(arr.to_vec());
                return;
            }
            permute(k - 1, arr, out);
            for i in 0..(k - 1) {
                if k % 2 == 0 {
                    arr.swap(i, k - 1);
                } else {
                    arr.swap(0, k - 1);
                }
                permute(k - 1, arr, out);
            }
        }
        let mut out = Vec::with_capacity(24);
        let mut a = [0_usize, 1, 2, 3];
        permute(4, &mut a, &mut out);
        out
    }

    #[test]
    fn transition_matrix_enforces_allowed_and_disallowed_routes() -> Result<(), McError> {
        let mut engine = EventEngine::new();
        engine.seed_xs_lookup(5, &[0, 1, 2])?;
        let drained = engine.drain(EventQueue::XsLookup)?;
        assert_eq!(drained, vec![0, 1, 2]);
        assert_eq!(engine.lanes(EventQueue::XsLookup), Some(&[][..]));

        // Allowed transitions preserve order and multiplicity.
        engine.route(
            EventQueue::XsLookup,
            Some(EventQueue::AdvanceTrack),
            &drained,
        )?;
        assert_eq!(engine.lanes(EventQueue::AdvanceTrack), Some(&[0, 1, 2][..]));

        let adv = engine.drain(EventQueue::AdvanceTrack)?;
        engine.route(
            EventQueue::AdvanceTrack,
            Some(EventQueue::SurfaceCross),
            &[adv[0]],
        )?;
        engine.route(
            EventQueue::AdvanceTrack,
            Some(EventQueue::Collision),
            &[adv[1]],
        )?;
        engine.route(
            EventQueue::AdvanceTrack,
            Some(EventQueue::XsLookup),
            &[adv[2]],
        )?;

        let surf = engine.drain(EventQueue::SurfaceCross)?;
        engine.route(EventQueue::SurfaceCross, None, &surf)?;
        assert_eq!(engine.terminated_count(), 1);

        let coll = engine.drain(EventQueue::Collision)?;
        engine.route(EventQueue::Collision, Some(EventQueue::FissionBank), &coll)?;
        let fis = engine.drain(EventQueue::FissionBank)?;
        engine.route(EventQueue::FissionBank, Some(EventQueue::XsLookup), &fis)?;
        assert_eq!(engine.lanes(EventQueue::XsLookup), Some(&[2, 1][..]));

        // Disallowed transitions fail closed without mutating any queue.
        let snap = engine.clone();
        assert!(engine.route(EventQueue::XsLookup, None, &[0]).is_err());
        assert!(
            engine
                .route(EventQueue::XsLookup, Some(EventQueue::Collision), &[0])
                .is_err()
        );
        assert!(engine.route(EventQueue::AdvanceTrack, None, &[0]).is_err());
        assert!(
            engine
                .route(EventQueue::SurfaceCross, Some(EventQueue::Collision), &[0])
                .is_err()
        );
        assert!(engine.route(EventQueue::FissionBank, None, &[0]).is_err());
        assert_eq!(engine, snap);
        Ok(())
    }

    #[test]
    fn energy_sorting_and_double_buffered_compaction_preserve_capacity()
    -> Result<(), McError> {
        let mut bank = ParticleBank::with_capacity(8)?;
        bank.push(&make_particle(5.0e6, 0)?)?;
        bank.push(&make_particle(1.0e5, 64)?)?;
        bank.push(&make_particle(1.0e6, 128)?)?;
        bank.push(&make_particle(1.0e5, 192)?)?;

        let mut queues = EventQueues::with_capacity(16);
        let init_cap = queues.front_capacity(EventQueue::XsLookup);
        queues.push_back(EventQueue::XsLookup, &[0, 1, 2, 3]);
        queues.swap_queue(EventQueue::XsLookup);
        queues.sort_by_energy(EventQueue::XsLookup, &bank)?;
        // Ascending energy with deterministic lane tie-break:
        // 1 (1e5), 3 (1e5), 2 (1e6), 0 (5e6).
        assert_eq!(queues.lanes(EventQueue::XsLookup), &[1, 3, 2, 0]);

        let kept =
            queues.compact_in_place(EventQueue::XsLookup, &[true, false, true, true])?;
        assert_eq!(kept, 3);
        assert_eq!(queues.lanes(EventQueue::XsLookup), &[1, 2, 0]);
        assert_eq!(queues.front_capacity(EventQueue::XsLookup), init_cap);

        queues.sort_by_lane_index(EventQueue::XsLookup);
        assert_eq!(queues.lanes(EventQueue::XsLookup), &[0, 1, 2]);
        Ok(())
    }

    #[test]
    fn woodcock_stage_routes_virtual_real_and_boundary() -> Result<(), McError> {
        let mut bank = ParticleBank::with_capacity(4)?;
        bank.push(&make_particle(1.5, 0)?)?;
        let majorant = Majorant::new(vec![1.0, 2.0], vec![2.0, 2.0])?;
        let mut engine = EventEngine::new();

        // Zero total -> always virtual collision -> XsLookup.
        engine.seed_xs_lookup(bank.len(), &[0])?;
        let d = engine.drain(EventQueue::XsLookup)?;
        engine.route(EventQueue::XsLookup, Some(EventQueue::AdvanceTrack), &d)?;
        let tracker = engine.stage_advance_woodcock(
            &mut bank,
            &majorant,
            &ConstantXs(0.0),
            None,
            7,
        )?;
        assert_eq!(tracker.virtual_collisions(), 1);
        assert_eq!(engine.lanes(EventQueue::XsLookup), Some(&[0][..]));

        // Equal total == majorant -> always real collision -> Collision.
        let d2 = engine.drain(EventQueue::XsLookup)?;
        engine.route(EventQueue::XsLookup, Some(EventQueue::AdvanceTrack), &d2)?;
        let tracker2 = engine.stage_advance_woodcock(
            &mut bank,
            &majorant,
            &ConstantXs(2.0),
            None,
            7,
        )?;
        assert_eq!(tracker2.real_collisions(), 1);
        assert_eq!(engine.lanes(EventQueue::Collision), Some(&[0][..]));
        Ok(())
    }

    #[test]
    fn canonical_reduction_matches_cpp_cuda_golden_and_40_cta_schedules()
    -> Result<(), McError> {
        // Exact same non-associative 1000-lane vector as
        // opgraph/cpp/mc_cuda_emulation_test.cpp.
        let mut lanes = Vec::with_capacity(1000);
        for i in 0_u32..1000 {
            let v = if i == 0 {
                1.0e16
            } else if i == 256 {
                -1.0e16
            } else {
                let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
                sign * (0.125 + f64::from((i * 17) % 97) * 1.0e-4)
            };
            lanes.push(v);
        }

        let canonical = canonical_reduce_f64(&lanes)?;
        // Cross-language golden bit pattern emitted by reduce_tallies.cu
        // under clang++ C++20.
        assert_eq!(canonical.to_bits(), 0x4035_07a7_86c2_2683_u64);

        // All 24 S_4 CTA schedules match bit-for-bit.
        for sched in s4_schedules() {
            let val = scheduled_reduce_f64(&lanes, &sched)?;
            assert_eq!(val.to_bits(), canonical.to_bits());
        }

        // 16 grid=6 schedules on 1500 lanes match bit-for-bit.
        let lanes6: Vec<f64> = (0_u32..1500)
            .map(|i| {
                if i == 0 {
                    1.0e16
                } else if i == 256 {
                    -1.0e16
                } else {
                    f64::from((i * 13) % 89) * 1.0e-3
                }
            })
            .collect();
        let canonical6 = canonical_reduce_f64(&lanes6)?;
        let grid6_scheds: [[usize; 6]; 16] = [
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
        for sched in grid6_scheds {
            let val = scheduled_reduce_f64(&lanes6, &sched)?;
            assert_eq!(val.to_bits(), canonical6.to_bits());
        }

        // Fail-closed cases: empty, NaN, bad schedule.
        assert!(canonical_reduce_f64(&[]).is_err());
        assert!(canonical_reduce_f64(&[1.0, f64::NAN]).is_err());
        assert!(scheduled_reduce_f64(&lanes, &[0, 0, 2, 3]).is_err());
        assert!(scheduled_reduce_f64(&lanes, &[0, 1, 2]).is_err());
        Ok(())
    }

    #[test]
    fn sort_by_energy_with_scratch_matches_total_order_zero_realloc()
    -> Result<(), McError> {
        let mut bank = ParticleBank::with_capacity(8)?;
        for (i, e) in [3.0e6, 1.0e5, 2.0e6, 1.0e5, 5.0e6, 2.0e6]
            .into_iter()
            .enumerate()
        {
            let base = u64::try_from(i)
                .map_err(|_| McError::Compaction("idx overflow".into()))?
                * 64;
            bank.push(&make_particle(e, base)?)?;
        }

        let mut q_a = EventQueues::with_capacity(8);
        let mut q_b = EventQueues::with_capacity(8);
        q_a.push_back(EventQueue::XsLookup, &[0, 1, 2, 3, 4, 5]);
        q_a.swap_queue(EventQueue::XsLookup);
        q_b.push_back(EventQueue::XsLookup, &[0, 1, 2, 3, 4, 5]);
        q_b.swap_queue(EventQueue::XsLookup);

        let mut scratch = Vec::with_capacity(8);
        let mut tmp = Vec::with_capacity(8);
        let mut hist = Vec::with_capacity(ENERGY_RADIX_BINS + 1);
        let init_cap = scratch.capacity();
        q_a.sort_by_energy(EventQueue::XsLookup, &bank)?;
        q_b.sort_by_energy_with_scratch(
            EventQueue::XsLookup,
            &bank,
            &mut scratch,
            &mut tmp,
            &mut hist,
        )?;
        assert_eq!(
            q_a.lanes(EventQueue::XsLookup),
            q_b.lanes(EventQueue::XsLookup)
        );
        assert_eq!(q_b.lanes(EventQueue::XsLookup), &[1, 3, 2, 5, 0, 4]);
        assert_eq!(scratch.capacity(), init_cap);

        // Second call hits the already-sorted fast path identically.
        q_b.sort_by_energy_with_scratch(
            EventQueue::XsLookup,
            &bank,
            &mut scratch,
            &mut tmp,
            &mut hist,
        )?;
        assert_eq!(q_b.lanes(EventQueue::XsLookup), &[1, 3, 2, 5, 0, 4]);
        assert_eq!(scratch.capacity(), init_cap);
        Ok(())
    }

    #[test]
    fn sort_by_energy_radix_4096_matches_naive_bit_exact() -> Result<(), McError> {
        let n = 4_096_u32;
        let cap = 4_096_usize;
        let mut bank = ParticleBank::with_capacity(n)?;
        let mut rng = SplitMix64::from_state(0xABCD_1234_5678_EF01);
        let e_min = 1.0e-5_f64;
        let e_max = 2.0e7_f64;
        let span_ln = (e_max / e_min).ln();
        for i in 0..n {
            let e = match i % 16 {
                // Inject exact ties and sub-ULP neighbors.
                0 => 1.0e6,
                1 => f64::from_bits(1.0e6_f64.to_bits() + 1),
                2 => e_min,
                3 => e_max,
                _ => (e_min * (span_ln * rng.next_f64()?).exp()).clamp(e_min, e_max),
            };
            let base = u64::from(i) * 64;
            bank.push(&make_particle(e, base)?)?;
        }
        let all_lanes: Vec<u32> = (0..n).collect();
        let mut q_ref = EventQueues::with_capacity(cap);
        let mut q_radix = EventQueues::with_capacity(cap);
        q_ref.push_back(EventQueue::XsLookup, &all_lanes);
        q_ref.swap_queue(EventQueue::XsLookup);
        q_radix.push_back(EventQueue::XsLookup, &all_lanes);
        q_radix.swap_queue(EventQueue::XsLookup);

        let mut keys = Vec::with_capacity(cap);
        let mut tmp = Vec::with_capacity(cap);
        let mut hist = Vec::with_capacity(ENERGY_RADIX_BINS + 1);
        q_ref.sort_by_energy(EventQueue::XsLookup, &bank)?;
        q_radix.sort_by_energy_with_scratch(
            EventQueue::XsLookup,
            &bank,
            &mut keys,
            &mut tmp,
            &mut hist,
        )?;
        assert_eq!(
            q_radix.lanes(EventQueue::XsLookup),
            q_ref.lanes(EventQueue::XsLookup)
        );
        // Verify zero reallocation on second run with reversed order.
        let k_cap = keys.capacity();
        let t_cap = tmp.capacity();
        let h_cap = hist.capacity();
        q_radix.front[EventQueue::XsLookup.index()].lanes.reverse();
        q_radix.sort_by_energy_with_scratch(
            EventQueue::XsLookup,
            &bank,
            &mut keys,
            &mut tmp,
            &mut hist,
        )?;
        assert_eq!(
            q_radix.lanes(EventQueue::XsLookup),
            q_ref.lanes(EventQueue::XsLookup)
        );
        assert_eq!(keys.capacity(), k_cap);
        assert_eq!(tmp.capacity(), t_cap);
        assert_eq!(hist.capacity(), h_cap);
        Ok(())
    }
}
