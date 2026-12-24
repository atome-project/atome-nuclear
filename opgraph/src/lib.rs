// SPDX-License-Identifier: MIT
//! Pure Rust symbolic `ExprDag` recorder mirroring `opgraph/cpp/expr_dag.h`
//! character-for-character so unmodified `.cu` kernels can be compared
//! structurally against Rust mirrors across shared threads and permuted CTA schedules.
//!
//! # Branching Limitation
//! Like the C++20 `opgraph::Real64` shim, comparisons (`PartialEq`, `PartialOrd`)
//! evaluate the concrete `.val` field. Therefore DAG equivalence holds for the
//! branch paths exercised by the given concrete inputs — not universally quantified
//! over all possible inputs.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use std::sync::{Mutex, OnceLock, PoisonError};

// - constants section                                                                - //

/// Constant asymptotic term `alpha_0` of the 16-pole CRAM IPF expansion
/// (exact IEEE-754 bit match with `cram16_batched.cu`).
const K_ALPHA0: f64 = 2.124_853_710_495_224e-16;

/// Real parts of the 8 upper-half-plane CRAM-16 poles `theta_k`.
const K_THETA_RE: [f64; 8] = [
    3.509_103_608_414_918e0,
    5.948_152_268_951_177e0,
    -5.264_971_343_442_647e0,
    1.419_375_897_185_666e0,
    6.416_177_699_099_435e0,
    4.993_174_737_717_997e0,
    -1.413_928_462_488_886e0,
    -1.084_391_707_869_699e1,
];

/// Imaginary parts of the 8 upper-half-plane CRAM-16 poles `theta_k`.
const K_THETA_IM: [f64; 8] = [
    8.436_198_985_884_374e0,
    3.587_457_362_018_322e0,
    1.622_022_147_316_793e1,
    1.092_536_348_449_672e1,
    1.194_122_393_370_139e0,
    5.996_881_713_603_942e0,
    1.349_772_569_889_275e1,
    1.927_744_616_718_165e1,
];

/// Real parts of the 8 CRAM-16 IPF residues `alpha_k`.
const K_ALPHA_IPF_RE: [f64; 8] = [
    5.464_930_576_870_21e3,
    9.045_112_476_907_548e1,
    2.344_818_070_467_641e2,
    9.453_304_067_358_312e1,
    7.283_792_954_673_409e2,
    3.648_229_059_594_851e1,
    2.547_321_630_156_819e1,
    2.394_538_338_734_709e1,
];

/// Imaginary parts of the 8 CRAM-16 IPF residues `alpha_k`.
const K_ALPHA_IPF_IM: [f64; 8] = [
    -3.797_983_575_308_356e4,
    -1.115_537_522_430_261e3,
    -4.228_020_157_070_496e2,
    -2.951_294_291_446_048e2,
    -1.205_646_080_220_011e5,
    -1.155_509_621_409_682e2,
    -2.639_500_283_021_502e1,
    -5.650_522_971_778_156e0,
];

// - enumerations section                                                             - //

/// Node operation tags (strict non-reassociating; all 15 ops match `opgraph::Op` in C++).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Op {
    /// Named symbolic input leaf.
    Input,
    /// Literal IEEE-754 `f64` constant (keyed strictly by raw bit pattern).
    Const,
    /// Binary addition `a + b` (non-commutative).
    Add,
    /// Binary subtraction `a - b`.
    Sub,
    /// Binary multiplication `a * b` (non-commutative).
    Mul,
    /// Binary division `a / b`.
    Div,
    /// Unary negation `-a`.
    Neg,
    /// Ternary fused multiply-add `a.mul_add(b, c)`.
    Fma,
    /// Unary absolute value `a.abs()`.
    Abs,
    /// Unary square root `a.sqrt()`.
    Sqrt,
    /// Binary maximum `a.max(b)`.
    Max,
    /// Binary minimum `a.min(b)`.
    Min,
    /// Unary exponential `a.exp()`.
    Exp,
    /// Binary power `a.powf(b)`.
    Pow,
    /// Unary arctangent `a.atan()`.
    Atan,
}

// - structures section                                                               - //

/// Single immutable node stored inside [`DagArena`].
#[derive(Clone, Debug)]
struct Node {
    /// Operation tag identifying node arity and serialization format.
    op: Op,
    /// First operand node id (`0` if unused).
    a: usize,
    /// Second operand node id (`0` if unused).
    b: usize,
    /// Third operand node id (`Op::Fma` only).
    c: usize,
    /// Exact IEEE-754 bit pattern (`Op::Const` only; preserves `-0.0` vs `+0.0`).
    bits: u64,
    /// Symbolic input name (`Op::Input` only).
    label: String,
}

/// Structural hash-consing key matching exact operand order and raw bits.
/// No commutativity or associativity normalization is applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    /// Operation tag.
    op: Op,
    /// First operand node id.
    a: usize,
    /// Second operand node id.
    b: usize,
    /// Third operand node id.
    c: usize,
    /// Exact IEEE-754 bit pattern for constants.
    bits: u64,
}

/// Arena storing hash-consed symbolic expression DAGs.
#[derive(Default)]
pub struct DagArena {
    /// Append-only table of interned DAG nodes.
    nodes: Vec<Node>,
    /// Structural deduplication map from [`Key`] to node id.
    memo: HashMap<Key, usize>,
    /// Interning map from symbolic input label to node id.
    inputs: HashMap<String, usize>,
    /// Concatenated concrete branch-decision trace (`<op_tag><T|F>` pairs).
    branch_trace: String,
}

/// Symbolic `f64` carrying both concrete IEEE-754 value and canonical DAG node id.
#[derive(Clone, Copy, Debug)]
pub struct Real64 {
    /// Concrete IEEE-754 value used to evaluate control-flow branches.
    pub val: f64,
    /// Canonical node id inside the process-global [`DagArena`].
    pub id: usize,
}

// - implementations section                                                          - //

impl DagArena {
    /// Clears all recorded nodes, memoization entries, input bindings, and the
    /// branch-decision trace.
    pub fn reset(&mut self) {
        self.nodes.clear();
        self.memo.clear();
        self.inputs.clear();
        self.branch_trace.clear();
    }

    /// Records a single concrete comparison outcome (`op_tag` + `'T'`/`'F'`).
    fn record_branch(&mut self, op_tag: char, taken: bool) {
        self.branch_trace.push(op_tag);
        self.branch_trace.push(if taken { 'T' } else { 'F' });
    }

    /// Returns the concatenated branch-decision trace recorded since the last reset.
    pub fn branch_trace(&self) -> String {
        self.branch_trace.clone()
    }

    /// Interns or fetches the symbolic input leaf node named `label`.
    fn make_input(&mut self, label: &str) -> usize {
        if let Some(&id) = self.inputs.get(label) {
            return id;
        }
        let id = self.nodes.len();
        self.nodes.push(Node {
            op: Op::Input,
            a: 0,
            b: 0,
            c: 0,
            bits: 0,
            label: label.to_owned(),
        });
        self.inputs.insert(label.to_owned(), id);
        id
    }

    /// Interns a literal `f64` constant keyed strictly on its raw IEEE-754 bit pattern
    /// so `-0.0` and `+0.0` remain distinct nodes.
    fn make_const(&mut self, v: f64) -> usize {
        let bits = v.to_bits();
        let key = Key {
            op: Op::Const,
            a: 0,
            b: 0,
            c: 0,
            bits,
        };
        if let Some(&id) = self.memo.get(&key) {
            return id;
        }
        let id = self.nodes.len();
        self.nodes.push(Node {
            op: Op::Const,
            a: 0,
            b: 0,
            c: 0,
            bits,
            label: String::new(),
        });
        self.memo.insert(key, id);
        id
    }

    /// Interns an operation node strictly keyed on `(op, a, b, c)` without algebraic
    /// simplification or operand reordering.
    fn make_op(&mut self, op: Op, a: usize, b: usize, c: usize) -> usize {
        let key = Key {
            op,
            a,
            b,
            c,
            bits: 0,
        };
        if let Some(&id) = self.memo.get(&key) {
            return id;
        }
        let id = self.nodes.len();
        self.nodes.push(Node {
            op,
            a,
            b,
            c,
            bits: 0,
            label: String::new(),
        });
        self.memo.insert(key, id);
        id
    }

    /// Serializes node `id` to the exact canonical topological DAG dump emitted by C++
    /// in `O(|DAG|)` time (preserving exact expression sharing and operand order).
    pub fn sexpr(&self, id: usize) -> String {
        let mut remap: HashMap<usize, usize> = HashMap::new();
        let mut out = String::new();
        fn emit(
            nodes: &[Node],
            remap: &mut HashMap<usize, usize>,
            out: &mut String,
            cur: usize,
        ) -> usize {
            if let Some(&lid) = remap.get(&cur) {
                return lid;
            }
            let Some(n) = nodes.get(cur) else {
                let lid = remap.len();
                remap.insert(cur, lid);
                let _ = write!(out, "#{lid}=(invalid);");
                return lid;
            };
            let rhs = match n.op {
                Op::Input => n.label.clone(),
                Op::Const => format!("(c {:#018x})", n.bits),
                Op::Neg => {
                    let la = emit(nodes, remap, out, n.a);
                    format!("(neg #{la})")
                }
                Op::Abs => {
                    let la = emit(nodes, remap, out, n.a);
                    format!("(abs #{la})")
                }
                Op::Sqrt => {
                    let la = emit(nodes, remap, out, n.a);
                    format!("(sqrt #{la})")
                }
                Op::Add => {
                    let la = emit(nodes, remap, out, n.a);
                    let lb = emit(nodes, remap, out, n.b);
                    format!("(+ #{la} #{lb})")
                }
                Op::Sub => {
                    let la = emit(nodes, remap, out, n.a);
                    let lb = emit(nodes, remap, out, n.b);
                    format!("(- #{la} #{lb})")
                }
                Op::Mul => {
                    let la = emit(nodes, remap, out, n.a);
                    let lb = emit(nodes, remap, out, n.b);
                    format!("(* #{la} #{lb})")
                }
                Op::Div => {
                    let la = emit(nodes, remap, out, n.a);
                    let lb = emit(nodes, remap, out, n.b);
                    format!("(/ #{la} #{lb})")
                }
                Op::Max => {
                    let la = emit(nodes, remap, out, n.a);
                    let lb = emit(nodes, remap, out, n.b);
                    format!("(max #{la} #{lb})")
                }
                Op::Min => {
                    let la = emit(nodes, remap, out, n.a);
                    let lb = emit(nodes, remap, out, n.b);
                    format!("(min #{la} #{lb})")
                }
                Op::Fma => {
                    let la = emit(nodes, remap, out, n.a);
                    let lb = emit(nodes, remap, out, n.b);
                    let lc = emit(nodes, remap, out, n.c);
                    format!("(fma #{la} #{lb} #{lc})")
                }
                Op::Exp => {
                    let la = emit(nodes, remap, out, n.a);
                    format!("(exp #{la})")
                }
                Op::Pow => {
                    let la = emit(nodes, remap, out, n.a);
                    let lb = emit(nodes, remap, out, n.b);
                    format!("(pow #{la} #{lb})")
                }
                Op::Atan => {
                    let la = emit(nodes, remap, out, n.a);
                    format!("(atan #{la})")
                }
            };
            let lid = remap.len();
            remap.insert(cur, lid);
            let _ = write!(out, "#{lid}={rhs};");
            lid
        }
        let root = emit(&self.nodes, &mut remap, &mut out, id);
        let _ = write!(out, "root=#{root}");
        out
    }
}

impl Real64 {
    /// Creates a named symbolic input leaf carrying concrete value `val`.
    pub fn input(label: &str, val: f64) -> Self {
        let id = with_arena_mut(|a| a.make_input(label));
        Self { val, id }
    }

    /// Interns a literal constant `val` keyed on its exact IEEE-754 bit pattern.
    pub fn constant(val: f64) -> Self {
        let id = with_arena_mut(|a| a.make_const(val));
        Self { val, id }
    }

    /// Records unary absolute value (`Op::Abs`).
    pub fn abs(self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Abs, self.id, 0, 0));
        Self {
            val: self.val.abs(),
            id,
        }
    }

    /// Records unary square root (`Op::Sqrt`).
    pub fn sqrt(self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Sqrt, self.id, 0, 0));
        Self {
            val: self.val.sqrt(),
            id,
        }
    }

    /// Records binary maximum (`Op::Max`) preserving operand order.
    pub fn max(self, rhs: Self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Max, self.id, rhs.id, 0));
        Self {
            val: self.val.max(rhs.val),
            id,
        }
    }

    /// Records binary minimum (`Op::Min`) preserving operand order.
    pub fn min(self, rhs: Self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Min, self.id, rhs.id, 0));
        Self {
            val: self.val.min(rhs.val),
            id,
        }
    }

    /// Records ternary fused multiply-add (`Op::Fma`: `self * b + c`).
    pub fn fma(self, b: Self, c: Self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Fma, self.id, b.id, c.id));
        Self {
            val: self.val.mul_add(b.val, c.val),
            id,
        }
    }

    /// Records unary exponential (`Op::Exp`).
    pub fn exp(self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Exp, self.id, 0, 0));
        Self {
            val: self.val.exp(),
            id,
        }
    }

    /// Records binary power (`Op::Pow`) preserving operand order.
    pub fn pow(self, rhs: Self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Pow, self.id, rhs.id, 0));
        Self {
            val: self.val.powf(rhs.val),
            id,
        }
    }

    /// Records unary arctangent (`Op::Atan`).
    pub fn atan(self) -> Self {
        let id = with_arena_mut(|a| a.make_op(Op::Atan, self.id, 0, 0));
        Self {
            val: self.val.atan(),
            id,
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

// - functions section                                                                - //

/// Process-global shared arena matching C++ `opgraph::arena()` (`std::mutex`), so node
/// IDs stay globally consistent across threads spawned inside a single recording session.
fn global_arena() -> &'static Mutex<DagArena> {
    static ARENA: OnceLock<Mutex<DagArena>> = OnceLock::new();
    ARENA.get_or_init(|| Mutex::new(DagArena::default()))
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

/// Resets the shared global arena. Callers running concurrent test sessions should use
/// [`with_fresh_arena`] so resets never collide across unrelated sessions.
pub fn reset_arena() {
    with_arena_mut(DagArena::reset);
}

/// Returns the concatenated branch-decision trace recorded in the global shared arena
/// since the last reset.
pub fn branch_trace() -> String {
    with_arena(DagArena::branch_trace)
}

/// Runs `f` inside an exclusive session over a freshly reset global shared arena.
/// Threads spawned *inside* `f` share the exact same [`DagArena`] safely via its mutex.
pub fn with_fresh_arena<R>(f: impl FnOnce() -> R) -> R {
    static SESSION: OnceLock<Mutex<()>> = OnceLock::new();
    let _session = SESSION
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    reset_arena();
    f()
}

/// Overflow-safe Smith complex division `(ar + i*ai) / (dr + i*di)` mirroring
/// `dev_cdiv_smith` in `cram16_batched.cu` (including exact guard evaluation order).
fn cdiv_smith(ar: Real64, ai: Real64, dr: Real64, di: Real64) -> (Real64, Real64) {
    let adr = dr.abs();
    let adi = di.abs();
    if !dr.val.is_finite() || !di.val.is_finite() || (adr == 0.0 && adi == 0.0) {
        return (Real64::constant(f64::NAN), Real64::constant(f64::NAN));
    }
    if adr >= adi {
        let ratio = di / dr;
        let denom = dr + di * ratio;
        if !denom.val.is_finite() || denom == 0.0 {
            return (Real64::constant(f64::NAN), Real64::constant(f64::NAN));
        }
        ((ar + ai * ratio) / denom, (ai - ar * ratio) / denom)
    } else {
        let ratio = dr / di;
        let denom = di + dr * ratio;
        if !denom.val.is_finite() || denom == 0.0 {
            return (Real64::constant(f64::NAN), Real64::constant(f64::NAN));
        }
        ((ar * ratio + ai) / denom, (ai * ratio - ar) / denom)
    }
}

/// Overflow-safe complex magnitude `hypot(re, im)` mirroring `cram16_batched.cu`.
fn cmag_safe(re: Real64, im: Real64) -> Real64 {
    let mut a = re.abs();
    let mut b = im.abs();
    if a < b {
        std::mem::swap(&mut a, &mut b);
    }
    if a == 0.0 {
        return Real64::constant(0.0);
    }
    let r = b / a;
    a * (Real64::constant(1.0) + r * r).sqrt()
}

/// Exact symbolic mirror of `cram16_batched_ipf_f64` from `cram16_batched.cu`
/// (single substep, single cycle).
#[allow(clippy::too_many_arguments)]
pub fn cram16_batched_ipf_mirror(
    n_zones: usize,
    n_rows: usize,
    nnz_per_zone: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    zone_vals: &[Real64],
    dt_s: &[Real64],
    n_init: &[Real64],
) -> Vec<Real64> {
    let mut n_out = n_init.to_vec();
    for z in 0..n_zones {
        let state = &mut n_out[z * n_rows..(z + 1) * n_rows];
        let a_vals = &zone_vals[z * nnz_per_zone..(z + 1) * nnz_per_zone];
        let h_s = dt_s[z] / Real64::constant(1.0);
        for pole in 0..8 {
            let theta_re = Real64::constant(K_THETA_RE[pole]);
            let theta_im = Real64::constant(K_THETA_IM[pole]);
            let mut w_re = vec![Real64::constant(0.0); n_rows * n_rows];
            let mut w_im = vec![Real64::constant(0.0); n_rows * n_rows];
            let mut rhs_re = vec![Real64::constant(0.0); n_rows];
            let mut rhs_im = vec![Real64::constant(0.0); n_rows];

            // Assemble shifted complex system `W = h_s * A - theta_k * I`.
            for r in 0..n_rows {
                for k in row_ptr[r]..row_ptr[r + 1] {
                    let c = col_idx[k];
                    w_re[r * n_rows + c] += h_s * a_vals[k];
                }
                w_re[r * n_rows + r] -= theta_re;
                w_im[r * n_rows + r] -= theta_im;
                rhs_re[r] = state[r];
                rhs_im[r] = Real64::constant(0.0);
            }

            // Complex Gaussian elimination with partial pivoting using `cmag_safe`.
            for k in 0..n_rows {
                let mut piv = k;
                let mut best = cmag_safe(w_re[k * n_rows + k], w_im[k * n_rows + k]);
                for r in (k + 1)..n_rows {
                    let mag = cmag_safe(w_re[r * n_rows + k], w_im[r * n_rows + k]);
                    if mag > best {
                        best = mag;
                        piv = r;
                    }
                }
                if piv != k {
                    for c in k..n_rows {
                        w_re.swap(k * n_rows + c, piv * n_rows + c);
                        w_im.swap(k * n_rows + c, piv * n_rows + c);
                    }
                    rhs_re.swap(k, piv);
                    rhs_im.swap(k, piv);
                }
                let dr = w_re[k * n_rows + k];
                let di = w_im[k * n_rows + k];
                if !dr.val.is_finite() || !di.val.is_finite() || (dr == 0.0 && di == 0.0)
                {
                    state.fill(Real64::constant(f64::NAN));
                    break;
                }
                let bk_re = rhs_re[k];
                let bk_im = rhs_im[k];
                for r in (k + 1)..n_rows {
                    let ar = w_re[r * n_rows + k];
                    let ai = w_im[r * n_rows + k];
                    if ar == 0.0 && ai == 0.0 {
                        continue;
                    }
                    let (f_re, f_im) = cdiv_smith(ar, ai, dr, di);
                    w_re[r * n_rows + k] = Real64::constant(0.0);
                    w_im[r * n_rows + k] = Real64::constant(0.0);
                    for c in (k + 1)..n_rows {
                        let kr = w_re[k * n_rows + c];
                        let ki = w_im[k * n_rows + c];
                        w_re[r * n_rows + c] -= f_re * kr - f_im * ki;
                        w_im[r * n_rows + c] -= f_re * ki + f_im * kr;
                    }
                    rhs_re[r] -= f_re * bk_re - f_im * bk_im;
                    rhs_im[r] -= f_re * bk_im + f_im * bk_re;
                }
            }

            // Back-substitution over the upper-triangular factor.
            for r in (0..n_rows).rev() {
                let mut sr = rhs_re[r];
                let mut si = rhs_im[r];
                for c in (r + 1)..n_rows {
                    let ar = w_re[r * n_rows + c];
                    let ai = w_im[r * n_rows + c];
                    let xcr = rhs_re[c];
                    let xci = rhs_im[c];
                    sr -= ar * xcr - ai * xci;
                    si -= ar * xci + ai * xcr;
                }
                let (qr, qi) =
                    cdiv_smith(sr, si, w_re[r * n_rows + r], w_im[r * n_rows + r]);
                rhs_re[r] = qr;
                rhs_im[r] = qi;
            }

            // Accumulate conjugate-pair pole contribution `2 * Re(alpha_k * x_k)`.
            let a_re = Real64::constant(K_ALPHA_IPF_RE[pole]);
            let a_im = Real64::constant(K_ALPHA_IPF_IM[pole]);
            for i in 0..n_rows {
                state[i] += Real64::constant(2.0) * (a_re * rhs_re[i] - a_im * rhs_im[i]);
            }
        }
        let a0 = Real64::constant(K_ALPHA0);
        for s in state.iter_mut() {
            *s *= a0;
        }
        for s in state.iter_mut() {
            if *s < 0.0 {
                *s = Real64::constant(0.0);
            }
        }
    }
    n_out
}

/// Exact symbolic mirror of `cmfd_fission_f64` from `cmfd_resident.cu`.
pub fn cmfd_fission_mirror(
    n_cells: usize,
    n_groups: usize,
    cell_volumes: &[Real64],
    prod_xs: &[Real64],
    emit_xs: &[Real64],
    x: &[Real64],
) -> Vec<Real64> {
    let mut y = vec![Real64::constant(0.0); 2 * n_cells * n_groups];
    for (i, &vol) in cell_volumes.iter().enumerate().take(n_cells) {
        let base = i * n_groups;
        let mut r = Real64::constant(0.0);
        for g in 0..n_groups {
            let off = 2 * (g * n_cells + i);
            let phi0 = x[off] - Real64::constant(2.0) * x[off + 1];
            r += prod_xs[base + g] * phi0;
        }
        r *= vol;
        for g in 0..n_groups {
            let off = 2 * (g * n_cells + i);
            let q = emit_xs[base + g] * r;
            y[off] = q;
            y[off + 1] = Real64::constant(-2.0) * q;
        }
    }
    y
}

/// Exact symbolic mirror of `cmfd_scale_copy_f64` (`dst[i] = alpha * src[i]`).
pub fn cmfd_scale_copy_mirror(alpha: Real64, src: &[Real64]) -> Vec<Real64> {
    src.iter().map(|&s| alpha * s).collect()
}

/// Exact symbolic mirror of in-place `cmfd_scale_f64` (`x[i] *= alpha`).
pub fn cmfd_scale_mirror(alpha: Real64, x: &mut [Real64]) {
    for v in x.iter_mut() {
        *v *= alpha;
    }
}

/// Exact symbolic mirror of `coarse_dot3_last_block` (ascending block order)
/// and the pure-Rust blocked triple dot-product reference.
pub fn blocked_dot3_mirror(a: &[Real64], b: &[Real64]) -> [Real64; 3] {
    const BLOCK: usize = 256;
    let n = a.len();
    let grid = n.div_ceil(BLOCK).max(1);
    let mut sum = [
        Real64::constant(0.0),
        Real64::constant(0.0),
        Real64::constant(0.0),
    ];
    for blk in 0..grid {
        // Per-thread accumulation mirroring one 256-thread CTA block.
        let mut s = [[Real64::constant(0.0); 3]; BLOCK];
        for (tid, slot) in s.iter_mut().enumerate() {
            let idx = blk * BLOCK + tid;
            if idx < n {
                let av = a[idx];
                let bv = b[idx];
                slot[0] += av * av;
                slot[1] += av * bv;
                slot[2] += bv * bv;
            }
        }
        // Shared-memory binary-tree reduction down to warp 0 (s = 128, 64, 32).
        let mut step = 128;
        while step >= 32 {
            for tid in 0..step {
                let hi = s[tid + step];
                s[tid][0] += hi[0];
                s[tid][1] += hi[1];
                s[tid][2] += hi[2];
            }
            step /= 2;
        }
        // Final warp-0 `__shfl_down_sync` binary tree (delta = 16, 8, 4, 2, 1).
        for delta in [16_usize, 8, 4, 2, 1] {
            let mut next = s;
            for lane in 0..32 {
                if lane + delta < 32 {
                    next[lane][0] += s[lane + delta][0];
                    next[lane][1] += s[lane + delta][1];
                    next[lane][2] += s[lane + delta][2];
                }
            }
            s = next;
        }
        // Deterministic ascending inter-block reduction matching the last-block pass.
        sum[0] += s[0][0];
        sum[1] += s[0][1];
        sum[2] += s[0][2];
    }
    sum
}

/// Mirror of `atome::subchannel::MoxKConsts` from `subchannel_th.cu`.
#[derive(Clone, Copy, Debug)]
pub struct SubchannelMoxKConsts {
    /// Linear phonon coefficient `a`.
    pub a: Real64,
    /// Temperature-slope phonon coefficient `c`.
    pub c: Real64,
    /// Porosity and optional scale multiplier `k_mult`.
    pub k_mult: Real64,
    /// Burnup-dependent Lucuta omega offset `omega_c`.
    pub omega_c: Real64,
    /// Burnup-dependent Lucuta sqrt(T) coefficient `inv_sqrt_b`.
    pub inv_sqrt_b: Real64,
    /// Precipitated fission-product factor `pfp_c`.
    pub pfp_c: Real64,
    /// Flag indicating whether burnup degradation is active (`0` or `1`).
    pub has_bu: i32,
}

/// Mirror of `atome::subchannel::RossStouteConsts` from `subchannel_th.cu`.
#[derive(Clone, Copy, Debug)]
pub struct SubchannelRossStouteConsts {
    /// Inverse gas/jump conductance denominator.
    pub inv_denom_f: Real64,
    /// Radiative conductance coefficient.
    pub rad_coeff: Real64,
    /// Radius ratio `r_fo / r_ci`.
    pub r_ratio: Real64,
    /// Outer fuel perimeter `2 * pi * r_fo`.
    pub two_pi_rfo: Real64,
    /// Outer clad perimeter `2 * pi * r_co`.
    pub two_pi_rco: Real64,
    /// Inverse fuel cross-sectional area.
    pub inv_area_fuel: Real64,
}

/// Exact symbolic mirror of `atome::subchannel::dev_make_mox_k_consts`.
pub fn subchannel_make_mox_k_consts_mirror(
    x_stoich: Real64,
    porosity: Real64,
    bu_gwd_thm: Real64,
    k_scale: Real64,
) -> SubchannelMoxKConsts {
    let f_por = (Real64::constant(1.0) - porosity)
        / (Real64::constant(1.0) + Real64::constant(2.0) * porosity);
    let a = Real64::constant(2.85) * x_stoich + Real64::constant(0.035);
    let c = Real64::constant(-7.15e-4) * x_stoich + Real64::constant(2.86e-4);
    let k_mult = if k_scale != 1.0 {
        f_por * k_scale
    } else {
        f_por
    };
    if bu_gwd_thm > 0.0 {
        let b_pct = bu_gwd_thm / Real64::constant(9.4);
        let cb = Real64::constant(0.019) * b_pct;
        SubchannelMoxKConsts {
            a,
            c,
            k_mult,
            omega_c: Real64::constant(1.09) / b_pct.pow(Real64::constant(3.265)),
            inv_sqrt_b: Real64::constant(0.0643) / b_pct.sqrt(),
            pfp_c: cb / (Real64::constant(3.0) - cb),
            has_bu: 1,
        }
    } else {
        SubchannelMoxKConsts {
            a,
            c,
            k_mult,
            omega_c: Real64::constant(0.0),
            inv_sqrt_b: Real64::constant(0.0),
            pfp_c: Real64::constant(0.0),
            has_bu: 0,
        }
    }
}

/// Exact symbolic mirror of `atome::subchannel::dev_mox_k_fast` (host C++20 path).
pub fn subchannel_mox_k_fast_mirror(
    t_k: Real64,
    mc: &SubchannelMoxKConsts,
    hold_above_3100: i32,
) -> Real64 {
    let t_eval = if hold_above_3100 != 0 && t_k > 3100.0 {
        Real64::constant(3100.0)
    } else {
        t_k
    };
    let inv_t = Real64::constant(1.0) / t_eval;
    let inv_sqrt_t = Real64::constant(1.0) / t_eval.sqrt();
    let k100 = Real64::constant(1.1579) / (mc.a + mc.c * t_eval)
        + Real64::constant(2.3434e11)
            * (Real64::constant(-16350.0) * inv_t).exp()
            * (inv_t * inv_t)
            * inv_sqrt_t;
    if mc.has_bu == 0 {
        return k100 * mc.k_mult;
    }
    let omega = mc.omega_c + mc.inv_sqrt_b * t_eval.sqrt();
    let f_d = if omega > 1.0e8 {
        Real64::constant(1.0)
            - (Real64::constant(1.0) / Real64::constant(3.0)) / (omega * omega)
    } else {
        omega * (Real64::constant(1.0) / omega).atan()
    };
    let sig = Real64::constant(1.0)
        / (Real64::constant(1.0)
            + (-(t_eval - Real64::constant(1200.0)) * Real64::constant(0.01)).exp());
    let f_pfp = Real64::constant(1.0) + mc.pfp_c * sig;
    let f_r = Real64::constant(1.0)
        - Real64::constant(0.2)
            / (Real64::constant(1.0)
                + ((t_eval - Real64::constant(900.0)) / Real64::constant(80.0)).exp());
    k100 * mc.k_mult * f_d * f_pfp * f_r
}

/// Exact symbolic mirror of `atome::subchannel::dev_clad_k`.
pub fn subchannel_clad_k_mirror(t_k: Real64) -> Real64 {
    Real64::constant(9.248) + Real64::constant(1.571e-2) * t_k
}

/// Exact symbolic mirror of `atome::subchannel::dev_make_ross_stoute_consts`.
pub fn subchannel_make_ross_stoute_consts_mirror(
    r_fo_m: Real64,
    r_ci_m: Real64,
    r_co_m: Real64,
    area_fuel_m2: Real64,
    delta_gap_m: Real64,
) -> SubchannelRossStouteConsts {
    let k_two_pi = Real64::constant(std::f64::consts::TAU);
    let denom_f = Real64::constant(1.98 * (2.0e-6 + 1.0e-6) + 1.0e-5) + delta_gap_m;
    let view_denom = Real64::constant(1.0 / 0.80)
        + (r_fo_m / r_ci_m) * Real64::constant(1.0 / 0.30 - 1.0);
    SubchannelRossStouteConsts {
        inv_denom_f: Real64::constant(1.0) / denom_f,
        rad_coeff: Real64::constant(5.670_374_419e-8) / view_denom,
        r_ratio: r_fo_m / r_ci_m,
        two_pi_rfo: k_two_pi * r_fo_m,
        two_pi_rco: k_two_pi * r_co_m,
        inv_area_fuel: Real64::constant(1.0) / area_fuel_m2,
    }
}

/// Exact symbolic mirror of `atome::subchannel::dev_ross_stoute_h_gap_fast`.
pub fn subchannel_ross_stoute_h_gap_fast_mirror(
    t_fo_k: Real64,
    t_ci_k: Real64,
    rc: &SubchannelRossStouteConsts,
) -> Real64 {
    let t_gas = Real64::constant(0.5) * (t_fo_k + t_ci_k);
    let h_f = (Real64::constant(2.639e-3) * t_gas.pow(Real64::constant(0.7085)))
        * rc.inv_denom_f;
    let h_r = rc.rad_coeff * (t_fo_k * t_fo_k + t_ci_k * t_ci_k) * (t_fo_k + t_ci_k);
    h_f + h_r
}

// ------------------------------------------------------------------------------------ //
// - tests section                                                                    - //
// ------------------------------------------------------------------------------------ //

#[cfg(test)]
mod tests {
    use super::*;

    /// Confirms two spawned threads record into one mutex-guarded global arena and
    /// preserve `fma`, `max`, `min`, `*=`, and `/=` DAG nodes.
    #[test]
    fn shared_global_arena_works_across_threads() {
        with_fresh_arena(|| {
            let t1 = std::thread::spawn(|| {
                let a = Real64::input("a", 2.0);
                let b = Real64::input("b", 3.0);
                let c = Real64::input("c", 5.0);
                a.fma(b, c)
            });
            let t2 = std::thread::spawn(|| {
                let x = Real64::input("x", 4.0);
                let y = Real64::input("y", 1.0);
                x.max(y).min(Real64::constant(10.0))
            });
            let r1 = t1.join().unwrap_or_else(|_| Real64::constant(0.0));
            let r2 = t2.join().unwrap_or_else(|_| Real64::constant(0.0));
            let mut combined = r1 + r2;
            combined *= Real64::constant(2.0);
            combined /= Real64::constant(4.0);
            assert_eq!(combined.val, (2.0_f64.mul_add(3.0, 5.0) + 4.0) * 2.0 / 4.0);
            let s = combined.sexpr();
            assert!(s.contains("(fma "), "missing fma node: {s}");
            assert!(s.contains("(max "), "missing max node: {s}");
            assert!(s.contains("(min "), "missing min node: {s}");
        });
    }

    /// Confirms `PartialEq` and `PartialOrd` compare concrete `.val` fields consistently
    /// with C++ `opgraph::Real64`.
    #[test]
    fn real64_comparisons_match_values() {
        with_fresh_arena(|| {
            let a = Real64::input("a", 1.5);
            let b = Real64::input("b", 2.5);
            assert!(a < b);
            assert!(b > a);
            assert!(a == 1.5);
            assert!(a <= 1.5);
            assert!(b >= 2.5);
        });
    }

    /// Confirms `branch_trace()` records all 6 comparison tags with exact `T`/`F` outcomes.
    #[test]
    fn branch_trace_records_all_comparison_tags() {
        with_fresh_arena(|| {
            let a = Real64::input("a", 1.5);
            let b = Real64::input("b", 2.5);
            assert!(a == 1.5);
            assert!(a != b);
            assert!(a < b);
            assert!(a <= b);
            assert!(b > a);
            assert!(a >= b || b >= a);
            assert_eq!(branch_trace(), "=T!T<TLT>TGFGT");
        });
    }
}
