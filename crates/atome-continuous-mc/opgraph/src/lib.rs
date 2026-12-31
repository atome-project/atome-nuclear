// SPDX-License-Identifier: MIT
//! Pure Rust symbolic `ExprDag` recorder and exact mirrors of all 6 live
//! `crates/atome-mc-cuda/kernels/*.cu` kernels.
//!
//! Strictly non-reassociating: hash-consing keys on exact `(op, lhs, rhs, aux)`
//! with zero commutativity, associativity, or FMA folding so every C++20 `.cu`
//! kernel matches its Rust mirror DAG character-for-character.

#![allow(
    clippy::neg_cmp_op_on_partial_ord,
    reason = "symbolic opgraph mirrors must preserve exact C++ comparison tokens"
)]

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

// - constants section                                                                - //

/// SplitMix64 golden-ratio increment (matches `atome_mc::k_splitmix_golden`).
pub const K_SPLITMIX_GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;
/// SplitMix64 first avalanche multiplier.
pub const K_SPLITMIX_MIX1: u64 = 0xBF58_476D_1CE4_E5B9;
/// SplitMix64 second avalanche multiplier.
pub const K_SPLITMIX_MIX2: u64 = 0x94D0_49BB_1331_11EB;
/// IEEE-754 bit pattern for `1.0_f64`.
pub const K_F64_ONE_BITS: u64 = 0x3FF0_0000_0000_0000;
/// Exact `2 * pi` literal matching `collision.cu` (`k_two_pi`).
pub const K_TWO_PI: f64 = std::f64::consts::TAU;
/// Relative surface crossing nudge matching `surface_cross.cu`.
pub const K_SURFACE_EPS: f64 = 1.0e-9;

/// Kernel status: OK.
pub const K_OK: u32 = 0;
/// Route tag: terminated.
pub const K_ROUTE_TERMINATED: u32 = 0;
/// Route tag: surface crossing.
pub const K_ROUTE_SURFACE_CROSS: u32 = 1;
/// Route tag: collision.
pub const K_ROUTE_COLLISION: u32 = 2;
/// Route tag: cross-section lookup.
pub const K_ROUTE_XS_LOOKUP: u32 = 3;
/// Route tag: fission bank.
pub const K_ROUTE_FISSION_BANK: u32 = 4;

// - enumerations section                                                             - //

/// Node operation tags mirroring `opgraph::Op` in `opgraph/cpp/expr_dag.h` 1-to-1.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    /// Named symbolic input leaf.
    Input = 0,
    /// Literal IEEE-754 `f64` constant (keyed strictly by raw bits).
    Const = 1,
    /// Binary addition `a + b` (non-commutative).
    Add = 2,
    /// Binary subtraction `a - b`.
    Sub = 3,
    /// Binary multiplication `a * b` (non-commutative).
    Mul = 4,
    /// Binary division `a / b`.
    Div = 5,
    /// Unary negation `-a`.
    Neg = 6,
    /// Ternary fused multiply-add `fma(a, b, c)`.
    Fma = 7,
    /// Unary absolute value `abs(a)`.
    Abs = 8,
    /// Unary square root `sqrt(a)`.
    Sqrt = 9,
    /// Binary maximum `max(a, b)`.
    Max = 10,
    /// Binary minimum `min(a, b)`.
    Min = 11,
    /// Unary exponential `exp(a)`.
    Exp = 12,
    /// Binary power `pow(a, b)`.
    Pow = 13,
    /// Unary arctangent `atan(a)`.
    Atan = 14,
    /// Binary power-of-two scaling `ldexp(a, exp)`.
    Ldexp = 15,
    /// Unary natural logarithm `log(a)`.
    Log = 16,
    /// Unary sine `sin(a)`.
    Sin = 17,
    /// Unary cosine `cos(a)`.
    Cos = 18,
}

// - structures section                                                               - //

/// Immutable 16-byte DAG node matching `opgraph::Node` layout bit-for-bit.
#[derive(Clone, Copy, Debug)]
struct Node {
    /// First operand id, input label index, or constant low 32 bits.
    a: u32,
    /// Second operand id, constant high 32 bits, or `ldexp` exponent.
    b: u32,
    /// Third operand id (`Op::Fma` only).
    c: u32,
    /// Operation tag.
    op: Op,
}

const _: () = assert!(size_of::<Node>() == 16 && align_of::<Node>() == 4);

/// Structural 16-byte hash-consing key matching exact operand order and raw bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    /// First operand id or constant low 32 bits.
    a: u32,
    /// Second operand id, constant high 32 bits, or `ldexp` exponent.
    b: u32,
    /// Third operand id (`Op::Fma` only).
    c: u32,
    /// Operation tag.
    op: Op,
}

const _: () = assert!(size_of::<Key>() == 16 && align_of::<Key>() == 4);

/// 64-bit FNV-1a hasher for compact [`Key`] lookups.
struct FnvHasher(u64);

impl Default for FnvHasher {
    fn default() -> Self {
        Self(14_695_981_039_346_656_037_u64)
    }
}

impl Hasher for FnvHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(1_099_511_628_211_u64);
        }
        self.0 = h;
    }

    fn write_u8(&mut self, v: u8) {
        self.0 ^= u64::from(v);
        self.0 = self.0.wrapping_mul(1_099_511_628_211_u64);
    }

    fn write_u32(&mut self, v: u32) {
        self.0 ^= u64::from(v);
        self.0 = self.0.wrapping_mul(1_099_511_628_211_u64);
    }
}

/// Arena storing hash-consed symbolic expression DAGs.
#[derive(Default)]
pub struct DagArena {
    /// Append-only table of interned DAG nodes.
    nodes: Vec<Node>,
    /// Structural deduplication table.
    memo: HashMap<Key, u32, BuildHasherDefault<FnvHasher>>,
    /// Map from symbolic input label to node id.
    inputs: HashMap<Arc<str>, u32>,
    /// Side table of symbolic input labels indexed by `Node.a`.
    input_labels: Vec<Arc<str>>,
    /// Concatenated branch-decision trace (`<op><T|F>` pairs).
    branch_trace: String,
}

/// Symbolic `f64` carrying both concrete IEEE-754 value and canonical DAG node id.
#[derive(Clone, Copy, Debug)]
pub struct Real64 {
    /// Concrete IEEE-754 value used for branch decisions.
    pub val: f64,
    /// Canonical node id inside the process-global [`DagArena`].
    pub id: u32,
}

/// Output bundle of `xs_lookup_mirror` and `xs_lookup_hashed_mirror`.
#[derive(Debug)]
pub struct XsLookupOut {
    /// Interpolated total cross-section per lane.
    pub sigma_t: Vec<Real64>,
    /// Interpolated absorption cross-section per lane.
    pub sigma_a: Vec<Real64>,
    /// Interpolated fission cross-section per lane.
    pub sigma_f: Vec<Real64>,
    /// Bracket lower index per lane.
    pub lo: Vec<u32>,
    /// Normalized interpolation fraction per lane.
    pub t: Vec<Real64>,
    /// Output lane queue.
    pub queue_out: Vec<u32>,
    /// Per-lane status codes.
    pub status: Vec<u32>,
}

/// Output bundle of `advance_track_mirror`.
#[derive(Debug)]
pub struct AdvanceTrackOut {
    /// Updated X coordinates.
    pub x: Vec<Real64>,
    /// Updated Y coordinates.
    pub y: Vec<Real64>,
    /// Updated Z coordinates.
    pub z: Vec<Real64>,
    /// Flight distances.
    pub flight_dist: Vec<Real64>,
    /// Output routes.
    pub route: Vec<u32>,
    /// Updated RNG counters.
    pub rng_ctr: Vec<u64>,
    /// Per-lane status codes.
    pub status: Vec<u32>,
}

/// Output bundle of `surface_cross_mirror`.
#[derive(Debug)]
pub struct SurfaceCrossOut {
    /// Updated X coordinates.
    pub x: Vec<Real64>,
    /// Updated Y coordinates.
    pub y: Vec<Real64>,
    /// Updated Z coordinates.
    pub z: Vec<Real64>,
    /// Signed surface current contributions.
    pub current: Vec<Real64>,
    /// Entered cell IDs.
    pub cell: Vec<u32>,
    /// Entered material IDs.
    pub material: Vec<u32>,
    /// Updated crossing counts.
    pub crossings: Vec<u32>,
    /// Output routes.
    pub route: Vec<u32>,
    /// Leakage flags.
    pub leaked: Vec<u8>,
    /// Per-lane status codes.
    pub status: Vec<u32>,
}

/// Output bundle of `collision_mirror`.
#[derive(Debug)]
pub struct CollisionOut {
    /// Updated direction U components.
    pub u: Vec<Real64>,
    /// Updated direction V components.
    pub v: Vec<Real64>,
    /// Updated direction W components.
    pub w: Vec<Real64>,
    /// Collision estimator tally contributions.
    pub contrib: Vec<Real64>,
    /// Output routes.
    pub route: Vec<u32>,
    /// Sampled fission secondary counts.
    pub secondaries: Vec<u32>,
    /// Updated RNG counters.
    pub rng_ctr: Vec<u64>,
    /// Updated collision counts.
    pub collisions: Vec<u32>,
    /// Per-lane status codes.
    pub status: Vec<u32>,
}

/// Output bundle of `compact_queue_mirror`.
#[derive(Debug)]
pub struct CompactQueueOut {
    /// Compacted queue elements (`len == total_kept`).
    pub queue_out: Vec<u32>,
    /// Exclusive prefix-sum offsets (`len == n + 1`).
    pub offsets: Vec<u32>,
    /// Total number of kept entries.
    pub total_kept: u32,
}

// - arena implementations section                                                    - //

impl DagArena {
    /// Clears all recorded nodes, memoization entries, inputs, and branch trace.
    pub fn reset(&mut self) {
        self.nodes.clear();
        self.memo.clear();
        self.inputs.clear();
        self.input_labels.clear();
        self.branch_trace.clear();
    }

    /// Clears and releases backing heap memory.
    pub fn release(&mut self) {
        self.nodes.clear();
        self.nodes.shrink_to_fit();
        self.memo = HashMap::default();
        self.inputs = HashMap::default();
        self.input_labels.clear();
        self.input_labels.shrink_to_fit();
        self.branch_trace.clear();
        self.branch_trace.shrink_to_fit();
    }

    /// Records a single concrete comparison outcome (`op_tag` + `'T'`/`'F'`).
    fn record_branch(&mut self, op_tag: char, taken: bool) {
        self.branch_trace.push(op_tag);
        self.branch_trace.push(if taken { 'T' } else { 'F' });
    }

    /// Returns the concatenated branch-decision trace since the last reset.
    pub fn branch_trace(&self) -> String {
        self.branch_trace.clone()
    }

    /// Interns or fetches symbolic input leaf `label`.
    fn make_input(&mut self, label: &str) -> u32 {
        if let Some(&id) = self.inputs.get(label) {
            return id;
        }
        let id = u32::try_from(self.nodes.len()).unwrap_or(u32::MAX);
        let label_idx = u32::try_from(self.input_labels.len()).unwrap_or(u32::MAX);
        let interned: Arc<str> = Arc::from(label);
        self.input_labels.push(Arc::clone(&interned));
        self.nodes.push(Node {
            a: label_idx,
            b: 0,
            c: 0,
            op: Op::Input,
        });
        self.inputs.insert(interned, id);
        id
    }

    /// Interns a literal `f64` constant keyed strictly on its raw IEEE-754 bits.
    fn make_const(&mut self, v: f64) -> u32 {
        let bits = v.to_bits();
        let lo = u32::try_from(bits & 0xFFFF_FFFF).unwrap_or(0);
        let hi = u32::try_from(bits >> 32).unwrap_or(0);
        let key = Key {
            a: lo,
            b: hi,
            c: 0,
            op: Op::Const,
        };
        if let Some(&id) = self.memo.get(&key) {
            return id;
        }
        let id = u32::try_from(self.nodes.len()).unwrap_or(u32::MAX);
        self.nodes.push(Node {
            a: lo,
            b: hi,
            c: 0,
            op: Op::Const,
        });
        self.memo.insert(key, id);
        id
    }

    /// Interns an operation node strictly keyed on `(op, a, b, c)`.
    fn make_op(&mut self, op: Op, a: u32, b: u32, c: u32) -> u32 {
        let key = Key { a, b, c, op };
        if let Some(&id) = self.memo.get(&key) {
            return id;
        }
        let id = u32::try_from(self.nodes.len()).unwrap_or(u32::MAX);
        self.nodes.push(Node { a, b, c, op });
        self.memo.insert(key, id);
        id
    }

    /// Serializes node `id` into `out` matching `opgraph/cpp/expr_dag.h` byte-for-byte.
    pub fn sexpr_into(&self, id: u32, out: &mut String) {
        const UNVISITED: u32 = u32::MAX;
        out.clear();
        let est = self.nodes.len().saturating_mul(8).saturating_add(64);
        if out.capacity() < est {
            out.reserve(est - out.len());
        }
        let mut remap = vec![UNVISITED; self.nodes.len()];
        let mut next_local = 0_u32;

        #[allow(
            clippy::too_many_arguments,
            reason = "DAG emitter helper mirrors explicit node edge fields"
        )]
        fn emit(
            nodes: &[Node],
            input_labels: &[Arc<str>],
            remap: &mut [u32],
            next_local: &mut u32,
            out: &mut String,
            cur: u32,
        ) -> u32 {
            let idx = usize::try_from(cur).unwrap_or(usize::MAX);
            let Some(n) = nodes.get(idx) else {
                let lid = *next_local;
                *next_local = lid.saturating_add(1);
                let _ = write!(out, "#{lid}=(invalid);");
                return lid;
            };
            if remap[idx] != UNVISITED {
                return remap[idx];
            }
            let lid = match n.op {
                Op::Input => {
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let lidx = usize::try_from(n.a).unwrap_or(usize::MAX);
                    let lbl = input_labels.get(lidx).map_or("", AsRef::as_ref);
                    let _ = write!(out, "#{lid}={lbl};");
                    lid
                }
                Op::Const => {
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let bits = u64::from(n.a) | (u64::from(n.b) << 32);
                    let _ = write!(out, "#{lid}=(c {bits:#018x});");
                    lid
                }
                Op::Neg => {
                    emit_unary("neg", nodes, input_labels, remap, next_local, out, n.a)
                }
                Op::Abs => {
                    emit_unary("abs", nodes, input_labels, remap, next_local, out, n.a)
                }
                Op::Sqrt => {
                    emit_unary("sqrt", nodes, input_labels, remap, next_local, out, n.a)
                }
                Op::Exp => {
                    emit_unary("exp", nodes, input_labels, remap, next_local, out, n.a)
                }
                Op::Atan => {
                    emit_unary("atan", nodes, input_labels, remap, next_local, out, n.a)
                }
                Op::Log => {
                    emit_unary("log", nodes, input_labels, remap, next_local, out, n.a)
                }
                Op::Sin => {
                    emit_unary("sin", nodes, input_labels, remap, next_local, out, n.a)
                }
                Op::Cos => {
                    emit_unary("cos", nodes, input_labels, remap, next_local, out, n.a)
                }
                Op::Add => emit_binary(
                    "+",
                    nodes,
                    input_labels,
                    remap,
                    next_local,
                    out,
                    n.a,
                    n.b,
                ),
                Op::Sub => emit_binary(
                    "-",
                    nodes,
                    input_labels,
                    remap,
                    next_local,
                    out,
                    n.a,
                    n.b,
                ),
                Op::Mul => emit_binary(
                    "*",
                    nodes,
                    input_labels,
                    remap,
                    next_local,
                    out,
                    n.a,
                    n.b,
                ),
                Op::Div => emit_binary(
                    "/",
                    nodes,
                    input_labels,
                    remap,
                    next_local,
                    out,
                    n.a,
                    n.b,
                ),
                Op::Max => emit_binary(
                    "max",
                    nodes,
                    input_labels,
                    remap,
                    next_local,
                    out,
                    n.a,
                    n.b,
                ),
                Op::Min => emit_binary(
                    "min",
                    nodes,
                    input_labels,
                    remap,
                    next_local,
                    out,
                    n.a,
                    n.b,
                ),
                Op::Pow => emit_binary(
                    "pow",
                    nodes,
                    input_labels,
                    remap,
                    next_local,
                    out,
                    n.a,
                    n.b,
                ),
                Op::Fma => {
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lb = emit(nodes, input_labels, remap, next_local, out, n.b);
                    let lc = emit(nodes, input_labels, remap, next_local, out, n.c);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(fma #{la} #{lb} #{lc});");
                    lid
                }
                Op::Ldexp => {
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(ldexp #{la} {});", n.b.cast_signed());
                    lid
                }
            };
            remap[idx] = lid;
            lid
        }

        #[allow(
            clippy::too_many_arguments,
            reason = "unary op emitter helper carries trace metadata"
        )]
        fn emit_unary(
            name: &str,
            nodes: &[Node],
            input_labels: &[Arc<str>],
            remap: &mut [u32],
            next_local: &mut u32,
            out: &mut String,
            a: u32,
        ) -> u32 {
            let la = emit(nodes, input_labels, remap, next_local, out, a);
            let lid = *next_local;
            *next_local = lid.saturating_add(1);
            let _ = write!(out, "#{lid}=({name} #{la});");
            lid
        }

        #[allow(
            clippy::too_many_arguments,
            reason = "binary op emitter helper carries operand and trace metadata"
        )]
        fn emit_binary(
            name: &str,
            nodes: &[Node],
            input_labels: &[Arc<str>],
            remap: &mut [u32],
            next_local: &mut u32,
            out: &mut String,
            a: u32,
            b: u32,
        ) -> u32 {
            let la = emit(nodes, input_labels, remap, next_local, out, a);
            let lb = emit(nodes, input_labels, remap, next_local, out, b);
            let lid = *next_local;
            *next_local = lid.saturating_add(1);
            let _ = write!(out, "#{lid}=({name} #{la} #{lb});");
            lid
        }

        let root = emit(
            &self.nodes,
            &self.input_labels,
            &mut remap,
            &mut next_local,
            out,
            id,
        );
        let _ = write!(out, "root=#{root}");
    }

    /// Serializes node `id` as a canonical topological DAG dump.
    pub fn sexpr(&self, id: u32) -> String {
        let mut out = String::new();
        self.sexpr_into(id, &mut out);
        out
    }
}

// - real64 implementations section                                                   - //

impl Real64 {
    /// Creates a named symbolic input leaf carrying concrete value `val`.
    pub fn input(label: &str, val: f64) -> Self {
        let id = with_arena_mut(|a| a.make_input(label));
        Self { val, id }
    }

    /// Interns a literal constant `val` keyed on exact IEEE-754 bits.
    pub fn constant(val: f64) -> Self {
        let id = with_arena_mut(|a| a.make_const(val));
        Self { val, id }
    }

    /// Constructs a literal constant from raw IEEE-754 bits.
    pub fn from_bits(bits: u64) -> Self {
        Self::constant(f64::from_bits(bits))
    }

    /// Records unary `abs(self)`.
    pub fn abs(self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Abs, self.id, 0, 0));
        Self {
            val: self.val.abs(),
            id,
        }
    }

    /// Records unary `sqrt(self)`.
    pub fn sqrt(self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Sqrt, self.id, 0, 0));
        Self {
            val: self.val.sqrt(),
            id,
        }
    }

    /// Records unary natural logarithm `ln(self)`.
    pub fn ln(self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Log, self.id, 0, 0));
        Self {
            val: self.val.ln(),
            id,
        }
    }

    /// Records unary sine `sin(self)`.
    pub fn sin(self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Sin, self.id, 0, 0));
        Self {
            val: self.val.sin(),
            id,
        }
    }

    /// Records unary cosine `cos(self)`.
    pub fn cos(self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Cos, self.id, 0, 0));
        Self {
            val: self.val.cos(),
            id,
        }
    }

    /// Records ternary `fma(self, b, c)`.
    pub fn fma(self, b: Self, c: Self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Fma, self.id, b.id, c.id));
        Self {
            val: self.val.mul_add(b.val, c.val),
            id,
        }
    }

    /// Truncates concrete non-negative finite value to `u32` (matches C++ cast).
    pub fn to_u32(self) -> u32 {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "exact mirror of CUDA double-to-uint32 conversion"
        )]
        {
            self.val as u32
        }
    }

    /// Serializes the canonical topological DAG dump rooted at this value.
    pub fn sexpr(self) -> String {
        with_arena(|a| a.sexpr(self.id))
    }
}

impl PartialEq for Real64 {
    fn eq(&self, other: &Self) -> bool {
        let r = self.val == other.val;
        with_arena_mut(|a| a.record_branch('=', r));
        r
    }

    #[allow(
        clippy::partialeq_ne_impl,
        reason = "must record '!' branch token explicitly to match C++ operator!="
    )]
    fn ne(&self, other: &Self) -> bool {
        let r = self.val != other.val;
        with_arena_mut(|a| a.record_branch('!', r));
        r
    }
}

impl PartialEq<f64> for Real64 {
    fn eq(&self, other: &f64) -> bool {
        let r = self.val == *other;
        with_arena_mut(|a| a.record_branch('=', r));
        r
    }

    #[allow(
        clippy::partialeq_ne_impl,
        reason = "must record '!' branch token explicitly to match C++ operator!="
    )]
    fn ne(&self, other: &f64) -> bool {
        let r = self.val != *other;
        with_arena_mut(|a| a.record_branch('!', r));
        r
    }
}

impl PartialEq<Real64> for f64 {
    fn eq(&self, other: &Real64) -> bool {
        let r = *self == other.val;
        with_arena_mut(|a| a.record_branch('=', r));
        r
    }

    #[allow(
        clippy::partialeq_ne_impl,
        reason = "must record '!' branch token explicitly to match C++ operator!="
    )]
    fn ne(&self, other: &Real64) -> bool {
        let r = *self != other.val;
        with_arena_mut(|a| a.record_branch('!', r));
        r
    }
}

impl PartialOrd for Real64 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.val.partial_cmp(&other.val)
    }

    fn lt(&self, other: &Self) -> bool {
        let r = self.val < other.val;
        with_arena_mut(|a| a.record_branch('<', r));
        r
    }

    fn le(&self, other: &Self) -> bool {
        let r = self.val <= other.val;
        with_arena_mut(|a| a.record_branch('L', r));
        r
    }

    fn gt(&self, other: &Self) -> bool {
        let r = self.val > other.val;
        with_arena_mut(|a| a.record_branch('>', r));
        r
    }

    fn ge(&self, other: &Self) -> bool {
        let r = self.val >= other.val;
        with_arena_mut(|a| a.record_branch('G', r));
        r
    }
}

impl PartialOrd<f64> for Real64 {
    fn partial_cmp(&self, other: &f64) -> Option<Ordering> {
        self.val.partial_cmp(other)
    }

    fn lt(&self, other: &f64) -> bool {
        let r = self.val < *other;
        with_arena_mut(|a| a.record_branch('<', r));
        r
    }

    fn le(&self, other: &f64) -> bool {
        let r = self.val <= *other;
        with_arena_mut(|a| a.record_branch('L', r));
        r
    }

    fn gt(&self, other: &f64) -> bool {
        let r = self.val > *other;
        with_arena_mut(|a| a.record_branch('>', r));
        r
    }

    fn ge(&self, other: &f64) -> bool {
        let r = self.val >= *other;
        with_arena_mut(|a| a.record_branch('G', r));
        r
    }
}

impl PartialOrd<Real64> for f64 {
    fn partial_cmp(&self, other: &Real64) -> Option<Ordering> {
        self.partial_cmp(&other.val)
    }

    fn lt(&self, other: &Real64) -> bool {
        let r = *self < other.val;
        with_arena_mut(|a| a.record_branch('<', r));
        r
    }

    fn le(&self, other: &Real64) -> bool {
        let r = *self <= other.val;
        with_arena_mut(|a| a.record_branch('L', r));
        r
    }

    fn gt(&self, other: &Real64) -> bool {
        let r = *self > other.val;
        with_arena_mut(|a| a.record_branch('>', r));
        r
    }

    fn ge(&self, other: &Real64) -> bool {
        let r = *self >= other.val;
        with_arena_mut(|a| a.record_branch('G', r));
        r
    }
}

impl Neg for Real64 {
    type Output = Self;
    fn neg(self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Neg, self.id, 0, 0));
        Self { val: -self.val, id }
    }
}

impl Add for Real64 {
    type Output = Self;
    fn add(self, r: Self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Add, self.id, r.id, 0));
        Self {
            val: self.val + r.val,
            id,
        }
    }
}

impl Sub for Real64 {
    type Output = Self;
    fn sub(self, r: Self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Sub, self.id, r.id, 0));
        Self {
            val: self.val - r.val,
            id,
        }
    }
}

impl Mul for Real64 {
    type Output = Self;
    fn mul(self, r: Self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Mul, self.id, r.id, 0));
        Self {
            val: self.val * r.val,
            id,
        }
    }
}

impl Div for Real64 {
    type Output = Self;
    fn div(self, r: Self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Div, self.id, r.id, 0));
        Self {
            val: self.val / r.val,
            id,
        }
    }
}

impl AddAssign for Real64 {
    fn add_assign(&mut self, r: Self) {
        *self = *self + r;
    }
}

impl SubAssign for Real64 {
    fn sub_assign(&mut self, r: Self) {
        *self = *self - r;
    }
}

impl MulAssign for Real64 {
    fn mul_assign(&mut self, r: Self) {
        *self = *self * r;
    }
}

impl DivAssign for Real64 {
    fn div_assign(&mut self, r: Self) {
        *self = *self / r;
    }
}

// - arena helpers section                                                            - //

/// Process-global shared arena matching C++ `opgraph::arena()`.
fn global_arena() -> &'static Mutex<DagArena> {
    static ARENA: OnceLock<Mutex<DagArena>> = OnceLock::new();
    ARENA.get_or_init(|| Mutex::new(DagArena::default()))
}

/// Process-global session lock serializing `with_fresh_arena` across test threads.
fn session_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

/// Executes a read-only closure with the locked global [`DagArena`].
fn with_arena<R>(f: impl FnOnce(&DagArena) -> R) -> R {
    let guard = global_arena()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    f(&guard)
}

/// Executes a mutating closure with the locked global [`DagArena`].
fn with_arena_mut<R>(f: impl FnOnce(&mut DagArena) -> R) -> R {
    let mut guard = global_arena()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    f(&mut guard)
}

/// Returns the concatenated branch-decision trace since the last reset.
pub fn branch_trace() -> String {
    with_arena(DagArena::branch_trace)
}

/// Resets the global arena under a session lock and executes `f`.
pub fn with_fresh_arena<R>(f: impl FnOnce() -> R) -> R {
    let _sess = session_lock()
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    with_arena_mut(DagArena::reset);
    let out = f();
    with_arena_mut(DagArena::release);
    out
}

/// Exact SplitMix64 finalizer matching `atome_mc::splitmix64_mix`.
pub fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(K_SPLITMIX_MIX1);
    z = (z ^ (z >> 27)).wrapping_mul(K_SPLITMIX_MIX2);
    z ^ (z >> 31)
}

/// Exact SplitMix64 uniform draw matching `atome_mc::splitmix64_next_f64_origin`.
pub fn splitmix64_next_f64_origin(
    origin: u64,
    stride: u64,
    ctr: &mut u64,
) -> Option<Real64> {
    if *ctr >= stride {
        return None;
    }
    let next_ctr = ctr.wrapping_add(1);
    let state = origin.wrapping_add(next_ctr.wrapping_mul(K_SPLITMIX_GOLDEN));
    let word = splitmix64_mix(state);
    *ctr = next_ctr;
    Some(Real64::from_bits((word >> 12) | K_F64_ONE_BITS) - Real64::constant(1.0))
}

/// Clamps `x` to `[0, 1]` matching `collision.cu::clamp_unit`.
fn clamp_unit(x: Real64) -> Real64 {
    if x < 0.0 {
        Real64::constant(0.0)
    } else if x > 1.0 {
        Real64::constant(1.0)
    } else {
        x
    }
}

// - kernel mirrors section                                                           - //

/// Exact Rust mirror of `crates/atome-mc-cuda/kernels/xs_lookup.cu::xs_lookup`.
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact xs_lookup CUDA kernel parameter list"
)]
pub fn xs_lookup_mirror(
    queue_in: &[u32],
    bank_energy: &[Real64],
    bank_material: &[u32],
    union_grid: &[Real64],
    mat_sigma_t: &[Real64],
    mat_sigma_a: &[Real64],
    mat_sigma_f: &[Real64],
    n_materials: u32,
) -> XsLookupOut {
    let cap = bank_energy.len();
    let n_grid = union_grid.len();
    let mut out_st = vec![Real64::constant(0.0); cap];
    let mut out_sa = vec![Real64::constant(0.0); cap];
    let mut out_sf = vec![Real64::constant(0.0); cap];
    let mut out_lo = vec![0_u32; cap];
    let mut out_t = vec![Real64::constant(0.0); cap];
    let mut queue_out = vec![0_u32; queue_in.len()];
    let mut status = vec![99_u32; cap];

    for (tid, &lane_u32) in queue_in.iter().enumerate() {
        let lane = usize::try_from(lane_u32).unwrap_or(usize::MAX);
        if lane >= cap || n_grid < 2 {
            continue;
        }
        let last = n_grid - 1;
        let g_min = union_grid[0];
        let g_max = union_grid[last];
        let mat = bank_material[lane];
        if mat >= n_materials {
            status[lane] = 2;
            continue;
        }
        let energy = bank_energy[lane];
        if !g_min.val.is_finite()
            || !g_max.val.is_finite()
            || !(energy >= g_min && energy <= g_max)
        {
            status[lane] = 3;
            continue;
        }
        let mut lo = 0_usize;
        let mut hi = last;
        while hi - lo > 1 {
            let mid = lo + ((hi - lo) >> 1);
            let g = union_grid[mid];
            let le = g <= energy;
            if le {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let g0 = union_grid[lo];
        let g1 = union_grid[lo + 1];
        let span = g1 - g0;
        if !span.val.is_finite() || !(span > 0.0) {
            status[lane] = 1;
            continue;
        }
        let t0 = (energy - g0) / span;
        let t = if t0 < 0.0 {
            Real64::constant(0.0)
        } else if t0 > 1.0 {
            Real64::constant(1.0)
        } else {
            t0
        };
        let i0 = usize::try_from(mat).unwrap_or(0) * n_grid + lo;
        let st = mat_sigma_t[i0] + t * (mat_sigma_t[i0 + 1] - mat_sigma_t[i0]);
        let sa = mat_sigma_a[i0] + t * (mat_sigma_a[i0 + 1] - mat_sigma_a[i0]);
        let sf = mat_sigma_f[i0] + t * (mat_sigma_f[i0 + 1] - mat_sigma_f[i0]);
        if !st.val.is_finite() || !(0.0 <= sf && sf <= sa && sa <= st) {
            status[lane] = 4;
            continue;
        }
        out_st[lane] = st;
        out_sa[lane] = sa;
        out_sf[lane] = sf;
        out_lo[lane] = u32::try_from(lo).unwrap_or(u32::MAX);
        out_t[lane] = t;
        queue_out[tid] = lane_u32;
        status[lane] = K_OK;
    }

    XsLookupOut {
        sigma_t: out_st,
        sigma_a: out_sa,
        sigma_f: out_sf,
        lo: out_lo,
        t: out_t,
        queue_out,
        status,
    }
}

/// Exact Rust mirror of `crates/atome-mc-cuda/kernels/xs_lookup.cu::xs_lookup_hashed`.
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact xs_lookup_hashed CUDA kernel parameter list"
)]
pub fn xs_lookup_hashed_mirror(
    queue_in: &[u32],
    bank_energy: &[Real64],
    bank_material: &[u32],
    union_grid: &[Real64],
    hash_offsets: &[u32],
    mat_sigma_t: &[Real64],
    mat_sigma_a: &[Real64],
    mat_sigma_f: &[Real64],
    ln_e_min: Real64,
    inv_dln: Real64,
    n_bins: u32,
    n_materials: u32,
) -> XsLookupOut {
    let cap = bank_energy.len();
    let n_grid = union_grid.len();
    let mut out_st = vec![Real64::constant(0.0); cap];
    let mut out_sa = vec![Real64::constant(0.0); cap];
    let mut out_sf = vec![Real64::constant(0.0); cap];
    let mut out_lo = vec![0_u32; cap];
    let mut out_t = vec![Real64::constant(0.0); cap];
    let mut queue_out = vec![0_u32; queue_in.len()];
    let mut status = vec![99_u32; cap];

    for (tid, &lane_u32) in queue_in.iter().enumerate() {
        let lane = usize::try_from(lane_u32).unwrap_or(usize::MAX);
        if lane >= cap
            || n_grid < 2
            || n_bins == 0
            || !ln_e_min.val.is_finite()
            || !inv_dln.val.is_finite()
            || !(inv_dln > 0.0)
        {
            continue;
        }
        let last = n_grid - 1;
        let g_min = union_grid[0];
        let g_max = union_grid[last];
        if !g_min.val.is_finite() || !g_max.val.is_finite() || !(g_min > 0.0) {
            status[lane] = 1;
            continue;
        }
        let mat = bank_material[lane];
        if mat >= n_materials {
            status[lane] = 2;
            continue;
        }
        let energy = bank_energy[lane];
        if !(energy >= g_min && energy <= g_max) {
            status[lane] = 3;
            continue;
        }
        let raw = (energy.ln() - ln_e_min) * inv_dln;
        let mut bin = 0_usize;
        if raw > 0.0 {
            let max_b = Real64::constant(f64::from(n_bins - 1));
            let clamp = if raw >= max_b { max_b } else { raw };
            bin = usize::try_from(clamp.to_u32()).unwrap_or(0);
        }
        let mut lo = usize::try_from(hash_offsets[bin]).unwrap_or(0);
        let h1 = usize::try_from(hash_offsets[bin + 1]).unwrap_or(last);
        let mut hi = if h1 < last { h1 + 1 } else { last };
        if lo > last || union_grid[lo] > energy {
            lo = 0;
        }
        if hi > last || union_grid[hi] < energy {
            hi = last;
        } else if hi < last && union_grid[hi] <= energy {
            hi += 1;
        }
        if lo >= hi {
            if lo == last && hi == last {
                lo = last - 1;
            } else {
                lo = 0;
                hi = last;
            }
        }
        while hi - lo > 1 {
            let mid = lo + ((hi - lo) >> 1);
            let g = union_grid[mid];
            let le = g <= energy;
            if le {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let g0 = union_grid[lo];
        let g1 = union_grid[lo + 1];
        let span = g1 - g0;
        if !span.val.is_finite() || !(span > 0.0) {
            status[lane] = 1;
            continue;
        }
        let t0 = (energy - g0) / span;
        let t = if t0 < 0.0 {
            Real64::constant(0.0)
        } else if t0 > 1.0 {
            Real64::constant(1.0)
        } else {
            t0
        };
        let i0 = usize::try_from(mat).unwrap_or(0) * n_grid + lo;
        let st = mat_sigma_t[i0] + t * (mat_sigma_t[i0 + 1] - mat_sigma_t[i0]);
        let sa = mat_sigma_a[i0] + t * (mat_sigma_a[i0 + 1] - mat_sigma_a[i0]);
        let sf = mat_sigma_f[i0] + t * (mat_sigma_f[i0 + 1] - mat_sigma_f[i0]);
        if !st.val.is_finite() || !(0.0 <= sf && sf <= sa && sa <= st) {
            status[lane] = 4;
            continue;
        }
        out_st[lane] = st;
        out_sa[lane] = sa;
        out_sf[lane] = sf;
        out_lo[lane] = u32::try_from(lo).unwrap_or(u32::MAX);
        out_t[lane] = t;
        queue_out[tid] = lane_u32;
        status[lane] = K_OK;
    }

    XsLookupOut {
        sigma_t: out_st,
        sigma_a: out_sa,
        sigma_f: out_sf,
        lo: out_lo,
        t: out_t,
        queue_out,
        status,
    }
}

/// Exact Rust mirror of `crates/atome-mc-cuda/kernels/advance_track.cu::advance_track`.
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact advance_track CUDA kernel parameter list"
)]
pub fn advance_track_mirror(
    queue_in: &[u32],
    mut bx: Vec<Real64>,
    mut by: Vec<Real64>,
    mut bz: Vec<Real64>,
    bu: &[Real64],
    bv: &[Real64],
    bw: &[Real64],
    rng_base: &[u64],
    rng_stride: &[u64],
    mut rng_ctr: Vec<u64>,
    lane_zone: &[u8],
    lane_sigma_t: &[Real64],
    lane_sigma_maj: &[Real64],
    lane_dist_boundary: &[Real64],
    seed: u64,
) -> AdvanceTrackOut {
    let cap = bx.len();
    let mut out_dist = vec![Real64::constant(0.0); cap];
    let mut out_route = vec![99_u32; cap];
    let mut status = vec![99_u32; cap];

    for &lane_u32 in queue_in {
        let lane = usize::try_from(lane_u32).unwrap_or(usize::MAX);
        if lane >= cap {
            continue;
        }
        let zone = lane_zone[lane];
        let sigma_t = lane_sigma_t[lane];
        if !sigma_t.val.is_finite() || sigma_t < 0.0 {
            status[lane] = 11;
            continue;
        }
        let dist_b = lane_dist_boundary[lane];
        if zone == 0 {
            if sigma_t <= 0.0 {
                if dist_b.val.is_finite() && dist_b > 0.0 {
                    out_dist[lane] = dist_b;
                    out_route[lane] = K_ROUTE_SURFACE_CROSS;
                } else {
                    out_dist[lane] = Real64::constant(0.0);
                    out_route[lane] = K_ROUTE_TERMINATED;
                }
                status[lane] = K_OK;
                continue;
            }
            let origin =
                seed.wrapping_add(rng_base[lane].wrapping_mul(K_SPLITMIX_GOLDEN));
            let mut ctr = rng_ctr[lane];
            let Some(r) = splitmix64_next_f64_origin(origin, rng_stride[lane], &mut ctr)
            else {
                status[lane] = 5;
                continue;
            };
            let dist_c = -(Real64::constant(1.0) - r).ln() / sigma_t;
            rng_ctr[lane] = ctr;
            if dist_b.val.is_finite() && dist_b > 0.0 && dist_b < dist_c {
                out_dist[lane] = dist_b;
                out_route[lane] = K_ROUTE_SURFACE_CROSS;
            } else {
                bx[lane] += dist_c * bu[lane];
                by[lane] += dist_c * bv[lane];
                bz[lane] += dist_c * bw[lane];
                out_dist[lane] = dist_c;
                out_route[lane] = K_ROUTE_COLLISION;
            }
            status[lane] = K_OK;
            continue;
        }
        if zone == 1 {
            let sigma_maj = lane_sigma_maj[lane];
            if !sigma_maj.val.is_finite() || !(sigma_maj > 0.0) || sigma_t > sigma_maj {
                status[lane] = 6;
                continue;
            }
            let origin =
                seed.wrapping_add(rng_base[lane].wrapping_mul(K_SPLITMIX_GOLDEN));
            let mut ctr = rng_ctr[lane];
            let Some(r1) = splitmix64_next_f64_origin(origin, rng_stride[lane], &mut ctr)
            else {
                status[lane] = 5;
                continue;
            };
            let dist = -(Real64::constant(1.0) - r1).ln() / sigma_maj;
            if dist_b.val.is_finite() && dist_b >= 0.0 && dist_b <= dist {
                rng_ctr[lane] = ctr;
                out_dist[lane] = dist_b;
                out_route[lane] = K_ROUTE_SURFACE_CROSS;
                status[lane] = K_OK;
                continue;
            }
            let Some(r2) = splitmix64_next_f64_origin(origin, rng_stride[lane], &mut ctr)
            else {
                status[lane] = 5;
                continue;
            };
            rng_ctr[lane] = ctr;
            bx[lane] += dist * bu[lane];
            by[lane] += dist * bv[lane];
            bz[lane] += dist * bw[lane];
            out_dist[lane] = dist;
            let accepted = r2 < (sigma_t / sigma_maj);
            out_route[lane] = if accepted {
                K_ROUTE_COLLISION
            } else {
                K_ROUTE_XS_LOOKUP
            };
            status[lane] = K_OK;
            continue;
        }
        status[lane] = 7;
    }

    AdvanceTrackOut {
        x: bx,
        y: by,
        z: bz,
        flight_dist: out_dist,
        route: out_route,
        rng_ctr,
        status,
    }
}

/// Exact Rust mirror of `crates/atome-mc-cuda/kernels/surface_cross.cu::surface_cross`.
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact surface_cross CUDA kernel parameter list"
)]
pub fn surface_cross_mirror(
    queue_in: &[u32],
    mut bx: Vec<Real64>,
    mut by: Vec<Real64>,
    mut bz: Vec<Real64>,
    bu: &[Real64],
    bv: &[Real64],
    bw: &[Real64],
    weight: &[Real64],
    mut cell: Vec<u32>,
    mut material: Vec<u32>,
    mut crossings: Vec<u32>,
    hit_distance: &[Real64],
    hit_sense: &[u8],
    cxmin: &[Real64],
    cxmax: &[Real64],
    cymin: &[Real64],
    cymax: &[Real64],
    czmin: &[Real64],
    czmax: &[Real64],
    cmat: &[u32],
) -> SurfaceCrossOut {
    let cap = bx.len();
    let mut out_route = vec![99_u32; cap];
    let mut out_leaked = vec![99_u8; cap];
    let mut out_current = vec![Real64::constant(0.0); cap];
    let mut status = vec![99_u32; cap];

    for &lane_u32 in queue_in {
        let lane = usize::try_from(lane_u32).unwrap_or(usize::MAX);
        if lane >= cap {
            continue;
        }
        if crossings[lane] >= 10_000 {
            status[lane] = 8;
            continue;
        }
        let dist = hit_distance[lane];
        if !dist.val.is_finite() || !(dist > 0.0) {
            status[lane] = 9;
            continue;
        }
        let scale = if dist > 1.0 {
            dist
        } else {
            Real64::constant(1.0)
        };
        let eps = Real64::constant(K_SURFACE_EPS) * scale;
        let step = dist + eps;
        let nx = bx[lane] + step * bu[lane];
        let ny = by[lane] + step * bv[lane];
        let nz = bz[lane] + step * bw[lane];
        bx[lane] = nx;
        by[lane] = ny;
        bz[lane] = nz;
        crossings[lane] += 1;

        let wt = weight[lane];
        out_current[lane] = if wt.val.is_finite() && wt > 0.0 {
            if hit_sense[lane] != 0 { wt } else { -wt }
        } else {
            Real64::constant(0.0)
        };

        let mut found = None;
        for c in 0..cxmin.len() {
            if nx > cxmin[c]
                && nx < cxmax[c]
                && ny > cymin[c]
                && ny < cymax[c]
                && nz > czmin[c]
                && nz < czmax[c]
            {
                found = Some(c);
                break;
            }
        }
        if let Some(fc) = found {
            cell[lane] = u32::try_from(fc).unwrap_or(u32::MAX);
            material[lane] = cmat[fc];
            out_route[lane] = K_ROUTE_XS_LOOKUP;
            out_leaked[lane] = 0;
        } else {
            out_route[lane] = K_ROUTE_TERMINATED;
            out_leaked[lane] = 1;
        }
        status[lane] = K_OK;
    }

    SurfaceCrossOut {
        x: bx,
        y: by,
        z: bz,
        current: out_current,
        cell,
        material,
        crossings,
        route: out_route,
        leaked: out_leaked,
        status,
    }
}

/// Exact Rust mirror of `crates/atome-mc-cuda/kernels/collision.cu::collision`.
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact collision CUDA kernel parameter list"
)]
pub fn collision_mirror(
    queue_in: &[u32],
    mut bu: Vec<Real64>,
    mut bv: Vec<Real64>,
    mut bw: Vec<Real64>,
    weight: &[Real64],
    rng_base: &[u64],
    rng_stride: &[u64],
    mut rng_ctr: Vec<u64>,
    mut lane_collisions: Vec<u32>,
    lane_st: &[Real64],
    lane_sa: &[Real64],
    lane_sf: &[Real64],
    lane_rx: &[Real64],
    fission_nu: Real64,
    seed: u64,
) -> CollisionOut {
    let cap = bu.len();
    let mut out_route = vec![99_u32; cap];
    let mut out_sec = vec![99_u32; cap];
    let mut out_contrib = vec![Real64::constant(0.0); cap];
    let mut status = vec![99_u32; cap];

    for &lane_u32 in queue_in {
        let lane = usize::try_from(lane_u32).unwrap_or(usize::MAX);
        if lane >= cap {
            continue;
        }
        let st = lane_st[lane];
        let sa = lane_sa[lane];
        let sf = lane_sf[lane];
        let rx = lane_rx[lane];
        if !st.val.is_finite()
            || !rx.val.is_finite()
            || !(st > 0.0)
            || !(0.0 <= sf && sf <= sa && sa <= st)
            || !(rx >= 0.0)
        {
            status[lane] = 11;
            continue;
        }
        if !fission_nu.val.is_finite() || fission_nu > 16.0 {
            status[lane] = 12;
            continue;
        }
        let next_coll = lane_collisions[lane] + 1;
        if next_coll >= 10_000 {
            status[lane] = 10;
            continue;
        }
        let origin = seed.wrapping_add(rng_base[lane].wrapping_mul(K_SPLITMIX_GOLDEN));
        let mut ctr = rng_ctr[lane];
        let p_fission = clamp_unit(sf / st);
        let p_capture = clamp_unit((sa - sf) / st);
        let p_sum = p_fission + p_capture;
        let p_absorb = if p_sum < 1.0 {
            p_sum
        } else {
            Real64::constant(1.0)
        };
        let Some(draw) = splitmix64_next_f64_origin(origin, rng_stride[lane], &mut ctr)
        else {
            status[lane] = 5;
            continue;
        };
        let contrib = (weight[lane] * rx) / st;

        if draw < p_fission {
            if fission_nu < 0.0 {
                status[lane] = 13;
                continue;
            }
            if fission_nu == 0.0 {
                lane_collisions[lane] = next_coll;
                rng_ctr[lane] = ctr;
                out_contrib[lane] = contrib;
                out_sec[lane] = 0;
                out_route[lane] = K_ROUTE_TERMINATED;
                status[lane] = K_OK;
                continue;
            }
            let base_u = fission_nu.to_u32();
            let frac = fission_nu - Real64::constant(f64::from(base_u));
            let Some(r_nu) =
                splitmix64_next_f64_origin(origin, rng_stride[lane], &mut ctr)
            else {
                status[lane] = 5;
                continue;
            };
            let extra = u32::from(r_nu < frac);
            lane_collisions[lane] = next_coll;
            rng_ctr[lane] = ctr;
            out_contrib[lane] = contrib;
            out_sec[lane] = base_u + extra;
            out_route[lane] = K_ROUTE_FISSION_BANK;
            status[lane] = K_OK;
            continue;
        }
        if draw < p_absorb {
            lane_collisions[lane] = next_coll;
            rng_ctr[lane] = ctr;
            out_contrib[lane] = contrib;
            out_sec[lane] = 0;
            out_route[lane] = K_ROUTE_TERMINATED;
            status[lane] = K_OK;
            continue;
        }
        let Some(r_mu) = splitmix64_next_f64_origin(origin, rng_stride[lane], &mut ctr)
        else {
            status[lane] = 5;
            continue;
        };
        let Some(r_phi) = splitmix64_next_f64_origin(origin, rng_stride[lane], &mut ctr)
        else {
            status[lane] = 5;
            continue;
        };
        let mu = Real64::constant(2.0) * r_mu - Real64::constant(1.0);
        let phi = Real64::constant(K_TWO_PI) * r_phi;
        let sin_theta = (Real64::constant(1.0) - mu * mu).sqrt();
        let raw_u = sin_theta * phi.cos();
        let raw_v = sin_theta * phi.sin();
        let raw_w = mu;
        let norm = (raw_u * raw_u + raw_v * raw_v + raw_w * raw_w).sqrt();
        bu[lane] = raw_u / norm;
        bv[lane] = raw_v / norm;
        bw[lane] = raw_w / norm;
        lane_collisions[lane] = next_coll;
        rng_ctr[lane] = ctr;
        out_contrib[lane] = contrib;
        out_sec[lane] = 0;
        out_route[lane] = K_ROUTE_XS_LOOKUP;
        status[lane] = K_OK;
    }

    CollisionOut {
        u: bu,
        v: bv,
        w: bw,
        contrib: out_contrib,
        route: out_route,
        secondaries: out_sec,
        rng_ctr,
        collisions: lane_collisions,
        status,
    }
}

/// Exact Rust mirror of `crates/atome-mc-cuda/kernels/compact_queue.cu` (all 3 phases).
pub fn compact_queue_mirror(queue_in: &[u32], keep: &[u8]) -> CompactQueueOut {
    let n = queue_in.len();
    let mut offsets = vec![0_u32; n + 1];
    let mut acc = 0_u32;
    let mut queue_out = Vec::new();
    for i in 0..n {
        offsets[i] = acc;
        if keep[i] == 1 {
            queue_out.push(queue_in[i]);
            acc += 1;
        }
    }
    offsets[n] = acc;
    CompactQueueOut {
        queue_out,
        offsets,
        total_kept: acc,
    }
}

/// Exact Rust mirror of `crates/atome-mc-cuda/kernels/reduce_tallies.cu` (2 passes).
pub fn reduce_tallies_mirror(
    scratch: &[Real64],
    n_lanes: usize,
    n_tallies: usize,
) -> Vec<Real64> {
    let n_blocks = n_lanes.div_ceil(256);
    let mut out = Vec::with_capacity(n_tallies);
    for t in 0..n_tallies {
        let mut total = Real64::constant(0.0);
        for blk in 0..n_blocks {
            let base = blk * 256;
            let count = (n_lanes - base).min(256);
            let mut acc = Real64::constant(0.0);
            for i in 0..count {
                acc += scratch[t * n_lanes + base + i];
            }
            total += acc;
        }
        out.push(total);
    }
    out
}
