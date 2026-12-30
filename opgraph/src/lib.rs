// SPDX-License-Identifier: MIT
//! Pure Rust symbolic `ExprDag` recorder mirroring `opgraph/cpp/expr_dag.h`
//! character-for-character so unmodified `.cu` kernels can be compared
//! structurally against Rust mirrors across shared threads and permuted CTA schedules.
//!
//! # Examples
//!
//! ```
//! use atome_opgraph::{Real64, branch_trace, with_fresh_arena};
//!
//! with_fresh_arena(|| {
//!     let x = Real64::input("x", 2.0);
//!     let y = Real64::input("y", 3.0);
//!     assert!(x < y);
//!     let sum = x + y;
//!     assert_eq!(sum.val, 5.0);
//!     assert_eq!(branch_trace(), "<T");
//!     assert!(sum.sexpr().contains("(+ "));
//! });
//! ```
//!
//! # Branching Limitation
//! Like the C++20 `opgraph::Real64` shim, comparisons (`PartialEq`, `PartialOrd`)
//! evaluate the concrete `.val` field. Therefore DAG equivalence holds for the
//! branch paths exercised by the given concrete inputs — not universally quantified
//! over all possible inputs.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt::Write as _;

// - errors section                                                                   - //

/// Zero-dependency error type for `atome-opgraph` Flocq Rocq export.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpgraphError {
    /// Referenced DAG node index does not exist or overflows `usize`.
    InvalidNode(u32),
    /// Reachable `f64` constant is NaN or infinite and has no exact dyadic encoding.
    NonFiniteConstant(u64),
    /// Postorder rendering failed to produce a term for a required node.
    MissingRenderedNode(u32),
}

impl std::fmt::Display for OpgraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidNode(id) => write!(f, "invalid DAG node id {id}"),
            Self::NonFiniteConstant(bits) => {
                write!(f, "non-finite f64 constant bits {bits:#018x}")
            }
            Self::MissingRenderedNode(id) => write!(f, "missing rendered node {id}"),
        }
    }
}

impl std::error::Error for OpgraphError {}
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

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

/// Node operation tags (strict non-reassociating; all 16 ops match `opgraph::Op` in C++).
#[repr(u8)]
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
    /// Binary power-of-two scaling `ldexp(a, exp)` (exponent stored in `bits`).
    Ldexp,
}

// - structures section                                                               - //

/// Single immutable 16-byte node stored inside [`DagArena`] (4 nodes per 64 B cache line,
/// bit-for-bit layout parity with `opgraph::Node` in `cpp/expr_dag.h`).
///
/// Storing symbolic input names in the separate `DagArena::input_labels` side table keeps
/// arithmetic nodes free of heap-string overhead, and splitting 64-bit IEEE-754 constants
/// across `(a, b)` avoids 8-byte alignment padding:
/// - `Op::Input`: `a` indexes `input_labels`.
/// - `Op::Const`: `(a, b)` stores raw `(lo32, hi32)` IEEE-754 bits.
/// - `Op::Ldexp`: `a` is operand node id, `b` is two's-complement `i32` exp.
/// - Other ops: `(a, b, c)` are operand node ids (`0` if unused).
#[derive(Clone, Copy, Debug)]
struct Node {
    /// First operand node id, input side-table index, or constant low 32 bits.
    a: u32,
    /// Second operand node id, constant high 32 bits, or `ldexp` exponent bits.
    b: u32,
    /// Third operand node id (`Op::Fma` only).
    c: u32,
    /// Operation tag identifying node arity and serialization format.
    op: Op,
}

const _: () = assert!(size_of::<Node>() == 16 && align_of::<Node>() == 4);

/// Structural 16-byte hash-consing key matching exact operand order and raw bits.
/// No commutativity or associativity normalization is applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct Key {
    /// First operand node id or constant low 32 bits.
    a: u32,
    /// Second operand node id, constant high 32 bits, or `ldexp` exponent bits.
    b: u32,
    /// Third operand node id (`Op::Fma` only).
    c: u32,
    /// Operation tag.
    op: Op,
}

const _: () = assert!(size_of::<Key>() == 16 && align_of::<Key>() == 4);

/// 64-bit FNV-1a hasher tailored for compact 16-byte [`Key`] lookups.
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
    /// Append-only table of interned 16-byte DAG nodes.
    nodes: Vec<Node>,
    /// Structural deduplication map from [`Key`] to node id.
    memo: HashMap<Key, u32, BuildHasherDefault<FnvHasher>>,
    /// Interning map from symbolic input label to node id.
    inputs: HashMap<Arc<str>, u32>,
    /// Side table of symbolic input names indexed by `Node.a` for `Op::Input`.
    input_labels: Vec<Arc<str>>,
    /// Concatenated concrete branch-decision trace (`<op_tag><T|F>` pairs).
    branch_trace: String,
}

/// Symbolic `f64` carrying both concrete IEEE-754 value and canonical DAG node id.
#[derive(Clone, Copy, Debug)]
pub struct Real64 {
    /// Concrete IEEE-754 value used to evaluate control-flow branches.
    pub val: f64,
    /// Canonical node id inside the process-global [`DagArena`].
    pub id: u32,
}

// - implementations section                                                          - //

impl DagArena {
    /// Clears all recorded nodes, memoization entries, input bindings, and the
    /// branch-decision trace while retaining allocated capacity for fast reuse.
    pub fn reset(&mut self) {
        self.nodes.clear();
        self.memo.clear();
        self.inputs.clear();
        self.input_labels.clear();
        self.branch_trace.clear();
    }

    /// Clears and releases all backing heap memory owned by this arena.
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

    /// Pre-allocates arena capacity to avoid mid-session growth and rehashing.
    pub fn reserve(&mut self, node_cap: usize, memo_cap: usize, input_cap: usize) {
        if node_cap > self.nodes.capacity() {
            self.nodes.reserve(node_cap - self.nodes.len());
        }
        if memo_cap > self.memo.capacity() {
            self.memo.reserve(memo_cap - self.memo.len());
        }
        if input_cap > self.inputs.capacity() {
            self.inputs.reserve(input_cap - self.inputs.len());
        }
        if input_cap > self.input_labels.capacity() {
            self.input_labels
                .reserve(input_cap - self.input_labels.len());
        }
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

    /// Interns a literal `f64` constant keyed strictly on its raw IEEE-754 bit pattern
    /// so `-0.0` and `+0.0` remain distinct nodes.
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

    /// Interns an operation node strictly keyed on `(op, a, b, c)` without algebraic
    /// simplification or operand reordering.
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

    /// Interns a power-of-two scaling node `ldexp(a, exp)` keyed strictly on
    /// `(Op::Ldexp, a, exp)`.
    fn make_ldexp(&mut self, a: u32, exp: i32) -> u32 {
        let ebits = exp.cast_unsigned();
        let key = Key {
            a,
            b: ebits,
            c: 0,
            op: Op::Ldexp,
        };
        if let Some(&id) = self.memo.get(&key) {
            return id;
        }
        let id = u32::try_from(self.nodes.len()).unwrap_or(u32::MAX);
        self.nodes.push(Node {
            a,
            b: ebits,
            c: 0,
            op: Op::Ldexp,
        });
        self.memo.insert(key, id);
        id
    }

    /// Serializes node `id` into reusable buffer `out` as the exact canonical
    /// topological DAG dump emitted by C++ in `O(|DAG|)` time using a flat remap table.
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
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(neg #{la});");
                    lid
                }
                Op::Abs => {
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(abs #{la});");
                    lid
                }
                Op::Sqrt => {
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(sqrt #{la});");
                    lid
                }
                Op::Add => {
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lb = emit(nodes, input_labels, remap, next_local, out, n.b);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(+ #{la} #{lb});");
                    lid
                }
                Op::Sub => {
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lb = emit(nodes, input_labels, remap, next_local, out, n.b);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(- #{la} #{lb});");
                    lid
                }
                Op::Mul => {
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lb = emit(nodes, input_labels, remap, next_local, out, n.b);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(* #{la} #{lb});");
                    lid
                }
                Op::Div => {
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lb = emit(nodes, input_labels, remap, next_local, out, n.b);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(/ #{la} #{lb});");
                    lid
                }
                Op::Max => {
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lb = emit(nodes, input_labels, remap, next_local, out, n.b);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(max #{la} #{lb});");
                    lid
                }
                Op::Min => {
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lb = emit(nodes, input_labels, remap, next_local, out, n.b);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(min #{la} #{lb});");
                    lid
                }
                Op::Fma => {
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lb = emit(nodes, input_labels, remap, next_local, out, n.b);
                    let lc = emit(nodes, input_labels, remap, next_local, out, n.c);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(fma #{la} #{lb} #{lc});");
                    lid
                }
                Op::Exp => {
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(exp #{la});");
                    lid
                }
                Op::Pow => {
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lb = emit(nodes, input_labels, remap, next_local, out, n.b);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(pow #{la} #{lb});");
                    lid
                }
                Op::Atan => {
                    let la = emit(nodes, input_labels, remap, next_local, out, n.a);
                    let lid = *next_local;
                    *next_local = lid.saturating_add(1);
                    let _ = write!(out, "#{lid}=(atan #{la});");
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

    /// Serializes node `id` to the exact canonical topological DAG dump emitted by C++
    /// in `O(|DAG|)` time (preserving exact expression sharing and operand order).
    pub fn sexpr(&self, id: u32) -> String {
        let mut out = String::new();
        self.sexpr_into(id, &mut out);
        out
    }

    /// Emits node `id` as a valid Rocq `op_expr` term using `let n0 := ... in ...`
    /// bindings for DAG nodes referenced more than once, encoding every constant as
    /// an exact IEEE-754 dyadic pair `(m, e)` satisfying `v = m * 2^e`.
    ///
    /// Returns [`OpgraphError`] if `id` is out of bounds or any reachable constant is
    /// non-finite.
    pub fn emit_flocq_rocq(&self, id: u32) -> Result<String, OpgraphError> {
        let n_nodes = self.nodes.len();
        let root_idx = usize::try_from(id).map_err(|_| OpgraphError::InvalidNode(id))?;
        if root_idx >= n_nodes {
            return Err(OpgraphError::InvalidNode(id));
        }

        // Iterative postorder traversal (children before parents) so every binding
        // precedes its uses and deep DAGs cannot overflow the stack.
        let mut visited = vec![false; n_nodes];
        let mut postorder = Vec::new();
        let mut stack: Vec<(usize, bool)> = vec![(root_idx, false)];
        while let Some((idx, expanded)) = stack.pop() {
            if expanded {
                postorder.push(idx);
                continue;
            }
            if visited[idx] {
                continue;
            }
            visited[idx] = true;
            stack.push((idx, true));
            let Some(node) = self.nodes.get(idx) else {
                return Err(OpgraphError::InvalidNode(
                    u32::try_from(idx).unwrap_or(u32::MAX),
                ));
            };
            for child_id in node_children(node) {
                let cidx = usize::try_from(child_id)
                    .map_err(|_| OpgraphError::InvalidNode(child_id))?;
                if cidx >= n_nodes {
                    return Err(OpgraphError::InvalidNode(child_id));
                }
                if !visited[cidx] {
                    stack.push((cidx, false));
                }
            }
        }

        // Count direct parent references among reachable nodes.
        let mut ref_count = vec![0_usize; n_nodes];
        for &idx in &postorder {
            if let Some(node) = self.nodes.get(idx) {
                for child_id in node_children(node) {
                    if let Ok(cidx) = usize::try_from(child_id)
                        && let Some(slot) = ref_count.get_mut(cidx)
                    {
                        *slot = slot.saturating_add(1);
                    }
                }
            }
        }

        let mut bound_name: Vec<Option<String>> = vec![None; n_nodes];
        let mut next_let = 0_usize;
        let mut bindings: Vec<String> = Vec::new();
        let mut rendered: Vec<Option<String>> = vec![None; n_nodes];

        for &idx in &postorder {
            let Some(node) = self.nodes.get(idx) else {
                return Err(OpgraphError::InvalidNode(
                    u32::try_from(idx).unwrap_or(u32::MAX),
                ));
            };
            let arg = |cid: u32| -> Result<String, OpgraphError> {
                let cidx =
                    usize::try_from(cid).map_err(|_| OpgraphError::InvalidNode(cid))?;
                if let Some(Some(name)) = bound_name.get(cidx) {
                    return Ok(name.clone());
                }
                let expr = rendered
                    .get(cidx)
                    .and_then(Option::as_ref)
                    .ok_or(OpgraphError::MissingRenderedNode(cid))?;
                Ok(format!("({expr})"))
            };
            let expr = match node.op {
                Op::Input => {
                    let lidx = usize::try_from(node.a).unwrap_or(usize::MAX);
                    let lbl = self.input_labels.get(lidx).map_or("", AsRef::as_ref);
                    let escaped = lbl.replace('\\', "\\\\").replace('"', "\\\"");
                    format!("EVar \"{escaped}\"%string")
                }
                Op::Const => {
                    let bits = u64::from(node.a) | (u64::from(node.b) << 32);
                    let val = f64::from_bits(bits);
                    let (m, e) = f64_to_exact_dyadic(val)
                        .ok_or(OpgraphError::NonFiniteConstant(bits))?;
                    format!(
                        "EConst {} {}",
                        fmt_rocq_z(i128::from(m)),
                        fmt_rocq_z(i128::from(e))
                    )
                }
                Op::Add => format!("EAdd {} {}", arg(node.a)?, arg(node.b)?),
                Op::Sub => format!("ESub {} {}", arg(node.a)?, arg(node.b)?),
                Op::Mul => format!("EMul {} {}", arg(node.a)?, arg(node.b)?),
                Op::Div => format!("EDiv {} {}", arg(node.a)?, arg(node.b)?),
                Op::Neg => format!("ENeg {}", arg(node.a)?),
                Op::Fma => {
                    format!("EFma {} {} {}", arg(node.a)?, arg(node.b)?, arg(node.c)?)
                }
                Op::Abs => format!("EAbs {}", arg(node.a)?),
                Op::Sqrt => format!("ESqrt {}", arg(node.a)?),
                Op::Max => format!("EMax {} {}", arg(node.a)?, arg(node.b)?),
                Op::Min => format!("EMin {} {}", arg(node.a)?, arg(node.b)?),
                Op::Exp => format!("EExp {}", arg(node.a)?),
                Op::Pow => format!("EPow {} {}", arg(node.a)?, arg(node.b)?),
                Op::Atan => format!("EAtan {}", arg(node.a)?),
                Op::Ldexp => {
                    let exp = i128::from(node.b.cast_signed());
                    format!("ELdexp {} {}", arg(node.a)?, fmt_rocq_z(exp))
                }
            };
            if idx != root_idx && ref_count.get(idx).copied().unwrap_or(0) > 1 {
                let name = format!("n{next_let}");
                next_let = next_let.saturating_add(1);
                bindings.push(format!("let {name} := {expr} in"));
                bound_name[idx] = Some(name);
            } else {
                rendered[idx] = Some(expr);
            }
        }

        let root_expr = rendered
            .get(root_idx)
            .and_then(Option::as_ref)
            .ok_or(OpgraphError::MissingRenderedNode(id))?;
        if bindings.is_empty() {
            Ok(root_expr.clone())
        } else {
            let mut out = String::new();
            for line in bindings {
                let _ = writeln!(out, "{line}");
            }
            out.push_str(root_expr);
            Ok(out)
        }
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

    /// Records binary power-of-two scaling (`Op::Ldexp`: `self * 2^exp`).
    pub fn ldexp(self, exp: i32) -> Self {
        let id = with_arena_mut(|a| a.make_ldexp(self.id, exp));
        Self {
            val: ldexp_f64(self.val, exp),
            id,
        }
    }

    /// Serializes the canonical topological DAG dump into reusable buffer `out`.
    pub fn sexpr_into(self, out: &mut String) {
        with_arena(|a| a.sexpr_into(self.id, out));
    }

    /// Serializes the canonical topological DAG dump rooted at this value.
    pub fn sexpr(self) -> String {
        with_arena(|a| a.sexpr(self.id))
    }

    /// Emits this value's symbolic DAG as a valid Rocq `op_expr` term with `let`
    /// sharing for multi-parent nodes and exact IEEE-754 dyadic constants.
    pub fn to_flocq_rocq(&self) -> Result<String, OpgraphError> {
        with_arena(|a| a.emit_flocq_rocq(self.id))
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

/// Decomposes any finite `f64` into exact integer `(m, e)` such that `v == m * 2^e`.
/// Returns `None` for non-finite values (`NaN`, `±Inf`) and `Some((0, 0))` for `±0.0`.
pub fn f64_to_exact_dyadic(v: f64) -> Option<(i64, i32)> {
    if !v.is_finite() {
        return None;
    }
    let bits = v.to_bits();
    let neg = (bits >> 63) != 0;
    let exp_bits = i32::try_from((bits >> 52) & 0x7ff).ok()?;
    let frac = bits & ((1_u64 << 52) - 1);
    if exp_bits == 0 {
        if frac == 0 {
            return Some((0, 0));
        }
        let mant = i64::try_from(frac).ok()?;
        Some((if neg { -mant } else { mant }, -1074))
    } else {
        let mant = i64::try_from((1_u64 << 52) | frac).ok()?;
        Some((if neg { -mant } else { mant }, exp_bits - 1023 - 52))
    }
}

/// Returns child node IDs referenced by `node` in canonical operand order.
fn node_children(node: &Node) -> Vec<u32> {
    match node.op {
        Op::Input | Op::Const => Vec::new(),
        Op::Neg | Op::Abs | Op::Sqrt | Op::Exp | Op::Atan | Op::Ldexp => vec![node.a],
        Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Max | Op::Min | Op::Pow => {
            vec![node.a, node.b]
        }
        Op::Fma => vec![node.a, node.b, node.c],
    }
}

/// Formats a signed integer as a Rocq `Z` literal, parenthesizing negative values.
fn fmt_rocq_z(v: i128) -> String {
    if v < 0 {
        format!("({v})")
    } else {
        format!("{v}")
    }
}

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

/// Clears and releases all backing heap memory owned by the shared global arena.
pub fn release_arena() {
    with_arena_mut(DagArena::release);
}

/// Returns the concatenated branch-decision trace recorded in the global shared arena
/// since the last reset.
pub fn branch_trace() -> String {
    with_arena(DagArena::branch_trace)
}

/// Runs `f` inside an exclusive session over a freshly reset global shared arena,
/// releasing arena buffers when the session completes.
/// Threads spawned *inside* `f` share the exact same [`DagArena`] safely via its mutex.
pub fn with_fresh_arena<R>(f: impl FnOnce() -> R) -> R {
    static SESSION: OnceLock<Mutex<()>> = OnceLock::new();
    let _session = SESSION
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    reset_arena();
    let out = f();
    release_arena();
    out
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
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact cram16_batched_ipf CUDA kernel parameter list"
)]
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
    let zero = Real64::constant(0.0);
    let mut w_re = vec![zero; n_rows * n_rows];
    let mut w_im = vec![zero; n_rows * n_rows];
    let mut rhs_re = vec![zero; n_rows];
    let mut rhs_im = vec![zero; n_rows];
    for z in 0..n_zones {
        let state = &mut n_out[z * n_rows..(z + 1) * n_rows];
        let a_vals = &zone_vals[z * nnz_per_zone..(z + 1) * nnz_per_zone];
        let h_s = dt_s[z] / Real64::constant(1.0);
        for pole in 0..8 {
            let theta_re = Real64::constant(K_THETA_RE[pole]);
            let theta_im = Real64::constant(K_THETA_IM[pole]);
            w_re.fill(zero);
            w_im.fill(zero);
            rhs_re.fill(zero);
            rhs_im.fill(zero);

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
///
/// # Examples
///
/// ```
/// use atome_opgraph::{Real64, cmfd_scale_copy_mirror, with_fresh_arena};
///
/// with_fresh_arena(|| {
///     let out = cmfd_scale_copy_mirror(
///         Real64::constant(3.0),
///         &[Real64::input("v0", 2.0), Real64::input("v1", -4.0)],
///     );
///     assert_eq!(out[0].val, 6.0);
///     assert_eq!(out[1].val, -12.0);
/// });
/// ```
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

/// Rust mirror of `atg_fp64_gemm_batched_ref` from `atg_int8_kernels.cu`.
/// Computes C[b][r][c] = sum_p A[b][r][p] * B[b][c][p] with symbolic `Real64`
/// arithmetic matching the CUDA kernel's exact operation order.
pub fn atg_fp64_gemm_batched_ref_mirror(
    batch: usize,
    m: usize,
    n: usize,
    k: usize,
    a_f64: &[Real64],
    b_t_f64: &[Real64],
) -> Vec<Real64> {
    let mut c_out = Vec::with_capacity(batch * m * n);
    for b in 0..batch {
        for r in 0..m {
            for c in 0..n {
                let a_off = (b * m + r) * k;
                let b_off = (b * n + c) * k;
                let mut sum = Real64::constant(0.0);
                for p in 0..k {
                    sum += a_f64[a_off + p] * b_t_f64[b_off + p];
                }
                c_out.push(sum);
            }
        }
    }
    c_out
}

/// Rust mirror of `sp3_vec_axpy_f64` from `sp3_bsr_kernels.cu`.
/// Computes `y[i] += alpha * x[i]` element-wise.
///
/// # Examples
///
/// ```
/// use atome_opgraph::{Real64, sp3_vec_axpy_f64_mirror, with_fresh_arena};
///
/// with_fresh_arena(|| {
///     let a = Real64::input("a", 2.0);
///     let x = [Real64::input("x0", 3.0)];
///     let mut y = [Real64::input("y0", 1.0)];
///     sp3_vec_axpy_f64_mirror(a, &x, &mut y);
///     assert_eq!(y[0].val, 7.0);
/// });
/// ```
pub fn sp3_vec_axpy_f64_mirror(alpha: Real64, x: &[Real64], y: &mut [Real64]) {
    for (yi, &xi) in y.iter_mut().zip(x.iter()) {
        *yi += alpha * xi;
    }
}

/// Rust mirror of `sp3_bsr2x2_spmv_f64` from `sp3_bsr_kernels.cu`.
/// Computes BSR 2x2 SpMV: for each row `i`, iterates over `row_ptr[i]..row_ptr[i + 1]`
/// accumulating 2x2 block products.
pub fn sp3_bsr2x2_spmv_f64_mirror(
    n_cells: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    vals: &[Real64],
    x: &[Real64],
) -> Vec<Real64> {
    let mut y = vec![Real64::constant(0.0); n_cells * 2];
    for i in 0..n_cells {
        let start = row_ptr[i];
        let end = row_ptr[i + 1];
        let mut acc0 = Real64::constant(0.0);
        let mut acc1 = Real64::constant(0.0);
        for k in start..end {
            let col2 = col_idx[k] * 2;
            let b = &vals[k * 4..k * 4 + 4];
            let x0 = x[col2];
            let x1 = x[col2 + 1];
            acc0 += b[0] * x0 + b[1] * x1;
            acc1 += b[2] * x0 + b[3] * x1;
        }
        y[i * 2] = acc0;
        y[i * 2 + 1] = acc1;
    }
    y
}

/// Pure-Rust IEEE-754 exact `ldexp(val, exp)` without `as` casts or `unsafe`.
fn ldexp_f64(mut val: f64, mut exp: i32) -> f64 {
    if !val.is_finite() || val == 0.0 || exp == 0 {
        return val;
    }
    let pow2_p512 = f64::from_bits(0x5ff0_0000_0000_0000);
    let pow2_m512 = f64::from_bits(0x1ff0_0000_0000_0000);
    exp = exp.clamp(-2098, 2098);
    while exp > 512 {
        val *= pow2_p512;
        exp -= 512;
    }
    while exp < -512 {
        val *= pow2_m512;
        exp += 512;
    }
    let biased = u64::try_from(1023 + exp).unwrap_or(0);
    val * f64::from_bits(biased << 52)
}

/// Exact 4-way signed INT8 dot product matching `atome::atg_int8::dev_dp4a_packed`.
fn dp4a_packed(pa: i32, pb: i32, mut acc: i32) -> i32 {
    let ua = pa.cast_unsigned();
    let ub = pb.cast_unsigned();
    for lane in 0..4_u32 {
        let sh = lane * 8;
        let ai = i32::from(u8::try_from((ua >> sh) & 0xff).unwrap_or(0).cast_signed());
        let bi = i32::from(u8::try_from((ub >> sh) & 0xff).unwrap_or(0).cast_signed());
        acc = acc.wrapping_add(ai * bi);
    }
    acc
}

/// Converts a bounded signed `i64` diagonal accumulator to `f64` without `as` casts.
fn diag_acc_to_f64(acc: i64) -> f64 {
    if let Ok(v) = i32::try_from(acc) {
        return f64::from(v);
    }
    let neg = acc.is_negative();
    let mag = acc.unsigned_abs();
    let hi = u32::try_from(mag >> 32).unwrap_or(u32::MAX);
    let lo = u32::try_from(mag & 0xffff_ffff).unwrap_or(u32::MAX);
    let val = f64::from(hi) * 4_294_967_296.0 + f64::from(lo);
    if neg { -val } else { val }
}

/// Rust mirror of `atg_ozaki_gemm_batched_s8_f64` (and tiled MMA variant) from
/// `atg_int8_kernels.cu`, returning `(c_out, max_acc_out)`.
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact atg_ozaki_gemm CUDA kernel parameter list"
)]
pub fn atg_ozaki_gemm_mirror(
    batch: usize,
    m: usize,
    n: usize,
    k_words: usize,
    n_slices: i32,
    a_packed: &[i32],
    b_packed: &[i32],
    exp_a: &[i32],
    exp_b: &[i32],
) -> (Vec<Real64>, Vec<i64>) {
    const K_SLICE_BITS: i32 = 7;
    const K_INV_127_SQ: f64 = 1.0 / (127.0 * 127.0);
    let n_slices_us = usize::try_from(n_slices).unwrap_or(0);
    let mut c_out = Vec::with_capacity(batch * m * n);
    let mut max_out = Vec::with_capacity(batch * m * n);
    for b in 0..batch {
        let a_batch_off = b * n_slices_us * m * k_words;
        let b_batch_off = b * n_slices_us * n * k_words;
        for r in 0..m {
            let ea = exp_a[b * m + r];
            for c in 0..n {
                let eb = exp_b[b * n + c];
                let mut sum = Real64::constant(0.0);
                let mut max_acc = 0_i64;
                for diag in (0..n_slices).rev() {
                    let mut diag_acc = 0_i64;
                    for sa in 0..=diag {
                        let sb = diag - sa;
                        let sa_us = usize::try_from(sa).unwrap_or(0);
                        let sb_us = usize::try_from(sb).unwrap_or(0);
                        let a_off = a_batch_off + (sa_us * m + r) * k_words;
                        let b_off = b_batch_off + (sb_us * n + c) * k_words;
                        let mut dot = 0_i32;
                        for w in 0..k_words {
                            dot = dp4a_packed(
                                a_packed[a_off + w],
                                b_packed[b_off + w],
                                dot,
                            );
                        }
                        diag_acc += i64::from(dot);
                    }
                    let abs_acc = diag_acc.abs();
                    if abs_acc > max_acc {
                        max_acc = abs_acc;
                    }
                    let shift = ea + eb - K_SLICE_BITS * diag;
                    let scale = Real64::constant(K_INV_127_SQ).ldexp(shift);
                    sum += Real64::constant(diag_acc_to_f64(diag_acc)) * scale;
                }
                c_out.push(sum);
                max_out.push(max_acc);
            }
        }
    }
    (c_out, max_out)
}

/// Rust mirror of `sp3_compact_spmv_f64` (`C18`) from `sp3_bsr_kernels.cu`.
pub fn sp3_compact_spmv_f64_mirror(
    n_cells: usize,
    off_ptr: &[usize],
    lower_end: &[usize],
    off_cols: &[usize],
    compact_vals: &[Real64],
    x: &[Real64],
) -> Vec<Real64> {
    let off_base = &compact_vals[n_cells * 4..];
    let mut y = vec![Real64::constant(0.0); n_cells * 2];
    for i in 0..n_cells {
        let s = off_ptr[i];
        let m = lower_end[i];
        let e = off_ptr[i + 1];
        let mut acc0 = Real64::constant(0.0);
        let mut acc1 = Real64::constant(0.0);
        for k in s..m {
            let col2 = off_cols[k] * 2;
            let v = &off_base[k * 2..k * 2 + 2];
            acc0 += v[0] * x[col2];
            acc1 += v[1] * x[col2 + 1];
        }
        let b = &compact_vals[i * 4..i * 4 + 4];
        let i2 = i * 2;
        let x0 = x[i2];
        let x1 = x[i2 + 1];
        acc0 += b[0] * x0 + b[1] * x1;
        acc1 += b[2] * x0 + b[3] * x1;
        for k in m..e {
            let col2 = off_cols[k] * 2;
            let v = &off_base[k * 2..k * 2 + 2];
            acc0 += v[0] * x[col2];
            acc1 += v[1] * x[col2 + 1];
        }
        y[i2] = acc0;
        y[i2 + 1] = acc1;
    }
    y
}

/// Rust mirror of `sp3_extract_diag_inv_f64` from `sp3_bsr_kernels.cu`.
pub fn sp3_extract_diag_inv_f64_mirror(
    n_cells: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    vals: &[Real64],
) -> Vec<Real64> {
    const K_TINY_DET: f64 = 1.0e-30;
    let mut diag_inv = vec![Real64::constant(0.0); n_cells * 4];
    for i in 0..n_cells {
        let mut b0 = Real64::constant(1.0);
        let mut b1 = Real64::constant(0.0);
        let mut b2 = Real64::constant(0.0);
        let mut b3 = Real64::constant(1.0);
        for (k, &col) in col_idx
            .iter()
            .enumerate()
            .take(row_ptr[i + 1])
            .skip(row_ptr[i])
        {
            if col == i {
                let off = k * 4;
                b0 = vals[off];
                b1 = vals[off + 1];
                b2 = vals[off + 2];
                b3 = vals[off + 3];
                break;
            }
        }
        let det = b0 * b3 - b1 * b2;
        let dst = i * 4;
        if !det.val.is_finite() || (det > -K_TINY_DET && det < K_TINY_DET) {
            diag_inv[dst] = Real64::constant(1.0);
            diag_inv[dst + 1] = Real64::constant(0.0);
            diag_inv[dst + 2] = Real64::constant(0.0);
            diag_inv[dst + 3] = Real64::constant(1.0);
        } else {
            let inv_det = Real64::constant(1.0) / det;
            diag_inv[dst] = b3 * inv_det;
            diag_inv[dst + 1] = -b1 * inv_det;
            diag_inv[dst + 2] = -b2 * inv_det;
            diag_inv[dst + 3] = b0 * inv_det;
        }
    }
    diag_inv
}

/// Rust mirror of `sp3_group_scatter_rhs_f64` from `sp3_bsr_kernels.cu`.
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact sp3_group_scatter_rhs_f64 CUDA kernel parameter list"
)]
pub fn sp3_group_scatter_rhs_f64_mirror(
    n_cells: usize,
    n_groups: usize,
    g: usize,
    rhs_all: &[Real64],
    cell_volumes: &[Real64],
    cell_mat_id: &[usize],
    mat_indptr: &[usize],
    mat_other: &[usize],
    mat_vals: &[Real64],
    phi0_cell: &[Real64],
) -> Vec<Real64> {
    let mut b_g = vec![Real64::constant(0.0); n_cells * 2];
    for (i, &vol) in cell_volumes.iter().enumerate().take(n_cells) {
        let off = (g * n_cells + i) * 2;
        let mut r0 = rhs_all[off];
        let mut r1 = rhs_all[off + 1];
        let row = cell_mat_id[i] * n_groups + g;
        let mut scat = Real64::constant(0.0);
        for k in mat_indptr[row]..mat_indptr[row + 1] {
            let og = mat_other[k];
            scat += mat_vals[k] * phi0_cell[og * n_cells + i];
        }
        if scat != 0.0 {
            let q = vol * scat;
            r0 += q;
            r1 += Real64::constant(-2.0) * q;
        }
        b_g[i * 2] = r0;
        b_g[i * 2 + 1] = r1;
    }
    b_g
}

/// Rust mirror of `sp3_reconstruct_pins_f64` from `sp3_bsr_kernels.cu`.
pub fn sp3_reconstruct_pins_f64_mirror(
    sa_pin_offsets: &[usize],
    sa_powers_w: &[Real64],
    pin_form_factors: &[Real64],
) -> Vec<Real64> {
    let total_pins = sa_pin_offsets.last().copied().unwrap_or(0);
    let mut pin_powers = vec![Real64::constant(0.0); total_pins];
    for (sa, &sa_pow) in sa_powers_w.iter().enumerate() {
        let p0 = sa_pin_offsets[sa];
        let p1 = sa_pin_offsets[sa + 1];
        if p1 <= p0 {
            continue;
        }
        let count_u32 = u32::try_from(p1 - p0).unwrap_or(u32::MAX);
        let avg_pin_w = sa_pow / Real64::constant(f64::from(count_u32));
        for dst in p0..p1 {
            pin_powers[dst] = avg_pin_w * pin_form_factors[dst];
        }
    }
    pin_powers
}

/// SP3 PCG scalar slot indices matching `atome::sp3::k_scalar_*`.
pub const K_SP3_SCALAR_RR: usize = 0;
/// SP3 PCG `<r, z>` slot index.
pub const K_SP3_SCALAR_RZ_CUR: usize = 1;
/// SP3 PCG previous `<r, z>` or `tol^2` slot index.
pub const K_SP3_SCALAR_RZ_PREV_TOL: usize = 2;
/// SP3 PCG `<p, A p>` slot index.
pub const K_SP3_SCALAR_PAP: usize = 3;
/// SP3 PCG step length `alpha` slot index.
pub const K_SP3_SCALAR_ALPHA: usize = 4;
/// SP3 PCG direction coefficient `beta` slot index.
pub const K_SP3_SCALAR_BETA: usize = 5;
/// SP3 PCG active iteration counter slot index.
pub const K_SP3_SCALAR_ACTIVE_ITERS: usize = 6;
/// SP3 PCG status flag slot index (`0`=run, `+1`=converged, `-1`=breakdown).
pub const K_SP3_SCALAR_DONE_FLAG: usize = 7;

const K_SP3_BLOCK: usize = 256;
const K_SP3_TOL_FLOOR: f64 = 1.0e-30;
const K_SP3_STATUS_RUN: f64 = 0.0;
const K_SP3_STATUS_CONVERGED: f64 = 1.0;
const K_SP3_STATUS_BREAKDOWN: f64 = -1.0;

/// Exact 256-thread binary-tree sum reduction mirroring `sp3_block_reduce_sum_256`.
pub fn sp3_block_reduce_sum_256_mirror(vals: &[Real64; K_SP3_BLOCK]) -> Real64 {
    let mut s = *vals;
    let mut step = 128;
    while step >= 32 {
        for tid in 0..step {
            let hi = s[tid + step];
            s[tid] += hi;
        }
        step /= 2;
    }
    for delta in [16_usize, 8, 4, 2, 1] {
        let mut next = s;
        for lane in 0..32 {
            if lane + delta < 32 {
                next[lane] += s[lane + delta];
            }
        }
        s = next;
    }
    s[0]
}

/// Exact 256-thread dual binary-tree reduction mirroring `sp3_block_reduce_sum2_256`.
fn sp3_block_reduce_sum2_256_mirror(
    v0: &[Real64; K_SP3_BLOCK],
    v1: &[Real64; K_SP3_BLOCK],
) -> (Real64, Real64) {
    (
        sp3_block_reduce_sum_256_mirror(v0),
        sp3_block_reduce_sum_256_mirror(v1),
    )
}

/// Exact 256-thread triple binary-tree reduction mirroring `sp3_block_reduce_sum3_256`.
fn sp3_block_reduce_sum3_256_mirror(
    v0: &[Real64; K_SP3_BLOCK],
    v1: &[Real64; K_SP3_BLOCK],
    v2: &[Real64; K_SP3_BLOCK],
) -> (Real64, Real64, Real64) {
    (
        sp3_block_reduce_sum_256_mirror(v0),
        sp3_block_reduce_sum_256_mirror(v1),
        sp3_block_reduce_sum_256_mirror(v2),
    )
}

/// Single-row BSR 2x2 matvec mirroring `atome::sp3::bsr2x2_row_spmv`.
fn sp3_bsr2x2_row_spmv_mirror(
    i: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    vals: &[Real64],
    x: &[Real64],
) -> (Real64, Real64) {
    let mut acc0 = Real64::constant(0.0);
    let mut acc1 = Real64::constant(0.0);
    for (k, &col) in col_idx
        .iter()
        .enumerate()
        .take(row_ptr[i + 1])
        .skip(row_ptr[i])
    {
        let col2 = col * 2;
        let b = &vals[k * 4..k * 4 + 4];
        let x0 = x[col2];
        let x1 = x[col2 + 1];
        acc0 += b[0] * x0 + b[1] * x1;
        acc1 += b[2] * x0 + b[3] * x1;
    }
    (acc0, acc1)
}

/// Single-row compact SP3 (C18) matvec mirroring `atome::sp3::compact_sp3_row_spmv`.
fn sp3_compact_row_spmv_mirror(
    i: usize,
    n_cells: usize,
    off_ptr: &[usize],
    lower_end: &[usize],
    off_cols: &[usize],
    compact_vals: &[Real64],
    x: &[Real64],
) -> (Real64, Real64) {
    let s = off_ptr[i];
    let m = lower_end[i];
    let e = off_ptr[i + 1];
    let off_base = &compact_vals[n_cells * 4..];
    let mut acc0 = Real64::constant(0.0);
    let mut acc1 = Real64::constant(0.0);
    for (k, &col) in off_cols.iter().enumerate().take(m).skip(s) {
        let col2 = col * 2;
        let v = &off_base[k * 2..k * 2 + 2];
        acc0 += v[0] * x[col2];
        acc1 += v[1] * x[col2 + 1];
    }
    let b = &compact_vals[i * 4..i * 4 + 4];
    let i2 = i * 2;
    let x0 = x[i2];
    let x1 = x[i2 + 1];
    acc0 += b[0] * x0 + b[1] * x1;
    acc1 += b[2] * x0 + b[3] * x1;
    for (k, &col) in off_cols.iter().enumerate().take(e).skip(m) {
        let col2 = col * 2;
        let v = &off_base[k * 2..k * 2 + 2];
        acc0 += v[0] * x[col2];
        acc1 += v[1] * x[col2 + 1];
    }
    (acc0, acc1)
}

/// 2x2 block-diagonal inverse preconditioner mirroring `diag_precond2x2<f64>`.
fn sp3_diag_precond2x2_f64_mirror(
    i: usize,
    diag_inv: &[Real64],
    r0: Real64,
    r1: Real64,
) -> (Real64, Real64) {
    let off = i * 4;
    let z0 = diag_inv[off] * r0 + diag_inv[off + 1] * r1;
    let z1 = diag_inv[off + 2] * r0 + diag_inv[off + 3] * r1;
    (z0, z1)
}

/// Records the `done_flag != 0.0` entry guard across `n_threads` threads for exact trace
/// parity with CUDA `__global__` kernels.
fn sp3_guard_running(scalars: &[Real64], n_threads: usize) -> bool {
    let mut running = true;
    for _ in 0..n_threads {
        if scalars[K_SP3_SCALAR_DONE_FLAG] != K_SP3_STATUS_RUN {
            running = false;
        }
    }
    running
}

/// Exact symbolic mirror of `sp3_pcg_init_res_precond_f64_f64`.
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact sp3_pcg_init_res_precond_f64_f64 CUDA kernel params"
)]
pub fn sp3_pcg_init_res_precond_f64_f64_mirror(
    n_cells: usize,
    cold_start: bool,
    grid: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    vals: &[Real64],
    diag_inv: &[Real64],
    b: &[Real64],
    x: &mut [Real64],
) -> (Vec<Real64>, Vec<Real64>, Vec<Real64>, Vec<Real64>) {
    let mut r = vec![Real64::constant(0.0); n_cells * 2];
    let mut z = vec![Real64::constant(0.0); n_cells * 2];
    let mut p = vec![Real64::constant(0.0); n_cells * 2];
    let mut partials = vec![Real64::constant(0.0); 3 * grid];
    let stride = grid * K_SP3_BLOCK;
    for blk in 0..grid {
        let mut s_bb = [Real64::constant(0.0); K_SP3_BLOCK];
        let mut s_rr = [Real64::constant(0.0); K_SP3_BLOCK];
        let mut s_rz = [Real64::constant(0.0); K_SP3_BLOCK];
        for tid in 0..K_SP3_BLOCK {
            let mut local_bb = Real64::constant(0.0);
            let mut local_rr = Real64::constant(0.0);
            let mut local_rz = Real64::constant(0.0);
            let mut i = blk * K_SP3_BLOCK + tid;
            while i < n_cells {
                let i2 = i * 2;
                let b0 = b[i2];
                let b1 = b[i2 + 1];
                local_bb += b0 * b0 + b1 * b1;
                let (r0, r1) = if cold_start {
                    x[i2] = Real64::constant(0.0);
                    x[i2 + 1] = Real64::constant(0.0);
                    (b0, b1)
                } else {
                    let (s0, s1) =
                        sp3_bsr2x2_row_spmv_mirror(i, row_ptr, col_idx, vals, x);
                    (b0 - s0, b1 - s1)
                };
                r[i2] = r0;
                r[i2 + 1] = r1;
                let (z0, z1) = sp3_diag_precond2x2_f64_mirror(i, diag_inv, r0, r1);
                z[i2] = z0;
                z[i2 + 1] = z1;
                p[i2] = z0;
                p[i2 + 1] = z1;
                local_rr += r0 * r0 + r1 * r1;
                local_rz += r0 * z0 + r1 * z1;
                i += stride;
            }
            s_bb[tid] = local_bb;
            s_rr[tid] = local_rr;
            s_rz[tid] = local_rz;
        }
        let (r_bb, r_rr, r_rz) = sp3_block_reduce_sum3_256_mirror(&s_bb, &s_rr, &s_rz);
        partials[blk] = r_bb;
        partials[grid + blk] = r_rr;
        partials[2 * grid + blk] = r_rz;
    }
    (r, z, p, partials)
}

/// Exact symbolic mirror of `sp3_pcg_init_scalars_tol_f64`.
pub fn sp3_pcg_init_scalars_tol_f64_mirror(
    n_blocks: usize,
    tol: Real64,
    partials: &[Real64],
) -> [Real64; 8] {
    let mut s_bb = [Real64::constant(0.0); K_SP3_BLOCK];
    let mut s_rr = [Real64::constant(0.0); K_SP3_BLOCK];
    let mut s_rz = [Real64::constant(0.0); K_SP3_BLOCK];
    for tid in 0..K_SP3_BLOCK {
        let mut local_bb = Real64::constant(0.0);
        let mut local_rr = Real64::constant(0.0);
        let mut local_rz = Real64::constant(0.0);
        let mut i = tid;
        while i < n_blocks {
            local_bb += partials[i];
            local_rr += partials[n_blocks + i];
            local_rz += partials[2 * n_blocks + i];
            i += K_SP3_BLOCK;
        }
        s_bb[tid] = local_bb;
        s_rr[tid] = local_rr;
        s_rz[tid] = local_rz;
    }
    let (bb, rr, rz) = sp3_block_reduce_sum3_256_mirror(&s_bb, &s_rr, &s_rz);
    let bn = (if bb > 0.0 { bb } else { Real64::constant(0.0) }).sqrt();
    let mut thr = tol * bn;
    if thr < K_SP3_TOL_FLOOR {
        thr = Real64::constant(K_SP3_TOL_FLOOR);
    }
    let tsq = thr * thr;
    let mut scalars = [Real64::constant(0.0); 8];
    scalars[K_SP3_SCALAR_RR] = rr;
    scalars[K_SP3_SCALAR_RZ_CUR] = rz;
    scalars[K_SP3_SCALAR_RZ_PREV_TOL] = tsq;
    if !bb.val.is_finite() || !rr.val.is_finite() || !rz.val.is_finite() {
        scalars[K_SP3_SCALAR_DONE_FLAG] = Real64::constant(K_SP3_STATUS_BREAKDOWN);
    } else if bb <= 0.0 || rr <= tsq {
        scalars[K_SP3_SCALAR_DONE_FLAG] = Real64::constant(K_SP3_STATUS_CONVERGED);
    } else if rz == 0.0 {
        scalars[K_SP3_SCALAR_DONE_FLAG] = Real64::constant(K_SP3_STATUS_BREAKDOWN);
    } else {
        scalars[K_SP3_SCALAR_DONE_FLAG] = Real64::constant(K_SP3_STATUS_RUN);
    }
    scalars
}

/// Exact symbolic mirror of `sp3_bsr2x2_spmv_and_dot_dev_f64`.
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact sp3_bsr2x2_spmv_and_dot_dev_f64 CUDA kernel params"
)]
pub fn sp3_bsr2x2_spmv_and_dot_dev_f64_mirror(
    n_cells: usize,
    grid: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    vals: &[Real64],
    x: &[Real64],
    scalars: &[Real64],
) -> (Vec<Real64>, Vec<Real64>) {
    let mut y = vec![Real64::constant(0.0); n_cells * 2];
    let mut partials = vec![Real64::constant(0.0); grid];
    if !sp3_guard_running(scalars, grid * K_SP3_BLOCK) {
        return (y, partials);
    }
    let stride = grid * K_SP3_BLOCK;
    for (blk, slot) in partials.iter_mut().enumerate().take(grid) {
        let mut sdata = [Real64::constant(0.0); K_SP3_BLOCK];
        for (tid, sd) in sdata.iter_mut().enumerate() {
            let mut local_dot = Real64::constant(0.0);
            let mut i = blk * K_SP3_BLOCK + tid;
            while i < n_cells {
                let (s0, s1) = sp3_bsr2x2_row_spmv_mirror(i, row_ptr, col_idx, vals, x);
                let i2 = i * 2;
                y[i2] = s0;
                y[i2 + 1] = s1;
                local_dot += x[i2] * s0 + x[i2 + 1] * s1;
                i += stride;
            }
            *sd = local_dot;
        }
        *slot = sp3_block_reduce_sum_256_mirror(&sdata);
    }
    (y, partials)
}

/// Exact symbolic mirror of `sp3_pcg_finalize_alpha_f64`.
pub fn sp3_pcg_finalize_alpha_f64_mirror(
    n_blocks: usize,
    partials: &[Real64],
    scalars: &mut [Real64],
) {
    if !sp3_guard_running(scalars, K_SP3_BLOCK) {
        return;
    }
    let mut sdata = [Real64::constant(0.0); K_SP3_BLOCK];
    for (tid, sd) in sdata.iter_mut().enumerate() {
        let mut local_sum = Real64::constant(0.0);
        let mut i = tid;
        while i < n_blocks {
            local_sum += partials[i];
            i += K_SP3_BLOCK;
        }
        *sd = local_sum;
    }
    let pap = sp3_block_reduce_sum_256_mirror(&sdata);
    scalars[K_SP3_SCALAR_PAP] = pap;
    if pap.val.is_finite() && pap > 0.0 {
        scalars[K_SP3_SCALAR_ALPHA] = scalars[K_SP3_SCALAR_RZ_CUR] / pap;
        scalars[K_SP3_SCALAR_ACTIVE_ITERS] += Real64::constant(1.0);
    } else {
        scalars[K_SP3_SCALAR_ALPHA] = Real64::constant(0.0);
        scalars[K_SP3_SCALAR_DONE_FLAG] = Real64::constant(K_SP3_STATUS_BREAKDOWN);
    }
}

/// Exact symbolic mirror of `sp3_bsr2x2_spmv_dot_alpha_f64` (canonical ascending last-block
/// reduction matching any permuted CTA arrival order).
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact sp3_bsr2x2_spmv_dot_alpha_f64 CUDA kernel params"
)]
pub fn sp3_bsr2x2_spmv_dot_alpha_f64_mirror(
    n_cells: usize,
    grid: usize,
    row_ptr: &[usize],
    col_idx: &[usize],
    vals: &[Real64],
    x: &[Real64],
    scalars: &mut [Real64],
) -> (Vec<Real64>, Vec<Real64>) {
    let (y, partials) = sp3_bsr2x2_spmv_and_dot_dev_f64_mirror(
        n_cells, grid, row_ptr, col_idx, vals, x, scalars,
    );
    if scalars[K_SP3_SCALAR_DONE_FLAG].val != K_SP3_STATUS_RUN {
        return (y, partials);
    }
    let mut sdata = [Real64::constant(0.0); K_SP3_BLOCK];
    for (tid, sd) in sdata.iter_mut().enumerate() {
        let mut local_sum = Real64::constant(0.0);
        let mut i = tid;
        while i < grid {
            local_sum += partials[i];
            i += K_SP3_BLOCK;
        }
        *sd = local_sum;
    }
    let pap = sp3_block_reduce_sum_256_mirror(&sdata);
    scalars[K_SP3_SCALAR_PAP] = pap;
    if pap.val.is_finite() && pap > 0.0 {
        scalars[K_SP3_SCALAR_ALPHA] = scalars[K_SP3_SCALAR_RZ_CUR] / pap;
        scalars[K_SP3_SCALAR_ACTIVE_ITERS] += Real64::constant(1.0);
    } else {
        scalars[K_SP3_SCALAR_ALPHA] = Real64::constant(0.0);
        scalars[K_SP3_SCALAR_DONE_FLAG] = Real64::constant(K_SP3_STATUS_BREAKDOWN);
    }
    (y, partials)
}

/// Exact symbolic mirror of `sp3_compact_spmv_dot_alpha_f64` (used per enabled lane by
/// `sp3_compact_spmv_dot_alpha_lanes_f64`).
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact sp3_compact_spmv_dot_alpha_f64 CUDA kernel params"
)]
pub fn sp3_compact_spmv_dot_alpha_f64_mirror(
    n_cells: usize,
    grid: usize,
    off_ptr: &[usize],
    lower_end: &[usize],
    off_cols: &[usize],
    compact_vals: &[Real64],
    x: &[Real64],
    scalars: &mut [Real64],
) -> (Vec<Real64>, Vec<Real64>) {
    let mut y = vec![Real64::constant(0.0); n_cells * 2];
    let mut partials = vec![Real64::constant(0.0); grid];
    if !sp3_guard_running(scalars, grid * K_SP3_BLOCK) {
        return (y, partials);
    }
    let stride = grid * K_SP3_BLOCK;
    for (blk, slot) in partials.iter_mut().enumerate().take(grid) {
        let mut sdata = [Real64::constant(0.0); K_SP3_BLOCK];
        for (tid, sd) in sdata.iter_mut().enumerate() {
            let mut local_dot = Real64::constant(0.0);
            let mut i = blk * K_SP3_BLOCK + tid;
            while i < n_cells {
                let (s0, s1) = sp3_compact_row_spmv_mirror(
                    i,
                    n_cells,
                    off_ptr,
                    lower_end,
                    off_cols,
                    compact_vals,
                    x,
                );
                let i2 = i * 2;
                y[i2] = s0;
                y[i2 + 1] = s1;
                local_dot += x[i2] * s0 + x[i2 + 1] * s1;
                i += stride;
            }
            *sd = local_dot;
        }
        *slot = sp3_block_reduce_sum_256_mirror(&sdata);
    }
    let mut sdata = [Real64::constant(0.0); K_SP3_BLOCK];
    for (tid, sd) in sdata.iter_mut().enumerate() {
        let mut local_sum = Real64::constant(0.0);
        let mut i = tid;
        while i < grid {
            local_sum += partials[i];
            i += K_SP3_BLOCK;
        }
        *sd = local_sum;
    }
    let pap = sp3_block_reduce_sum_256_mirror(&sdata);
    scalars[K_SP3_SCALAR_PAP] = pap;
    if pap.val.is_finite() && pap > 0.0 {
        scalars[K_SP3_SCALAR_ALPHA] = scalars[K_SP3_SCALAR_RZ_CUR] / pap;
        scalars[K_SP3_SCALAR_ACTIVE_ITERS] += Real64::constant(1.0);
    } else {
        scalars[K_SP3_SCALAR_ALPHA] = Real64::constant(0.0);
        scalars[K_SP3_SCALAR_DONE_FLAG] = Real64::constant(K_SP3_STATUS_BREAKDOWN);
    }
    (y, partials)
}

/// Exact symbolic mirror of `sp3_pcg_xr_precond_dots_beta_f64_f64`.
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact sp3_pcg_xr_precond_dots_beta_f64_f64 CUDA params"
)]
pub fn sp3_pcg_xr_precond_dots_beta_f64_f64_mirror(
    n_cells: usize,
    grid: usize,
    devtol: bool,
    thresh_sq: Real64,
    diag_inv: &[Real64],
    p: &[Real64],
    ap: &[Real64],
    scalars: &mut [Real64],
    x: &mut [Real64],
    r: &mut [Real64],
) -> (Vec<Real64>, Vec<Real64>) {
    let mut z = vec![Real64::constant(0.0); n_cells * 2];
    let mut partials = vec![Real64::constant(0.0); 2 * grid];
    if !sp3_guard_running(scalars, grid * K_SP3_BLOCK) {
        return (z, partials);
    }
    let alpha = scalars[K_SP3_SCALAR_ALPHA];
    let stride = grid * K_SP3_BLOCK;
    for blk in 0..grid {
        let mut s_rr = [Real64::constant(0.0); K_SP3_BLOCK];
        let mut s_rz = [Real64::constant(0.0); K_SP3_BLOCK];
        for tid in 0..K_SP3_BLOCK {
            let mut local_rr = Real64::constant(0.0);
            let mut local_rz = Real64::constant(0.0);
            let mut i = blk * K_SP3_BLOCK + tid;
            while i < n_cells {
                let i2 = i * 2;
                let p0 = p[i2];
                let p1 = p[i2 + 1];
                x[i2] += alpha * p0;
                x[i2 + 1] += alpha * p1;
                let r0 = r[i2] - alpha * ap[i2];
                let r1 = r[i2 + 1] - alpha * ap[i2 + 1];
                r[i2] = r0;
                r[i2 + 1] = r1;
                let (z0, z1) = sp3_diag_precond2x2_f64_mirror(i, diag_inv, r0, r1);
                z[i2] = z0;
                z[i2 + 1] = z1;
                local_rr += r0 * r0 + r1 * r1;
                local_rz += r0 * z0 + r1 * z1;
                i += stride;
            }
            s_rr[tid] = local_rr;
            s_rz[tid] = local_rz;
        }
        let (r_rr, r_rz) = sp3_block_reduce_sum2_256_mirror(&s_rr, &s_rz);
        partials[blk] = r_rr;
        partials[grid + blk] = r_rz;
    }
    sp3_finalize_beta_common(grid, devtol, thresh_sq, &partials, scalars);
    (z, partials)
}

/// Shared beta-finalization tail matching `sp3_pcg_finalize_beta_f64` and
/// `sp3_pcg_finalize_beta_devtol_f64`.
fn sp3_finalize_beta_common(
    n_blocks: usize,
    devtol: bool,
    thresh_sq: Real64,
    partials: &[Real64],
    scalars: &mut [Real64],
) {
    let mut s_rr = [Real64::constant(0.0); K_SP3_BLOCK];
    let mut s_rz = [Real64::constant(0.0); K_SP3_BLOCK];
    for tid in 0..K_SP3_BLOCK {
        let mut local_rr = Real64::constant(0.0);
        let mut local_rz = Real64::constant(0.0);
        let mut i = tid;
        while i < n_blocks {
            local_rr += partials[i];
            local_rz += partials[n_blocks + i];
            i += K_SP3_BLOCK;
        }
        s_rr[tid] = local_rr;
        s_rz[tid] = local_rz;
    }
    let (rr, rz_new) = sp3_block_reduce_sum2_256_mirror(&s_rr, &s_rz);
    let rz_prev = scalars[K_SP3_SCALAR_RZ_CUR];
    let tsq = if devtol {
        scalars[K_SP3_SCALAR_RZ_PREV_TOL]
    } else {
        thresh_sq
    };
    scalars[K_SP3_SCALAR_RR] = rr;
    if !rr.val.is_finite() || !rz_new.val.is_finite() {
        scalars[K_SP3_SCALAR_BETA] = Real64::constant(0.0);
        scalars[K_SP3_SCALAR_DONE_FLAG] = Real64::constant(K_SP3_STATUS_BREAKDOWN);
    } else if rr <= tsq {
        scalars[K_SP3_SCALAR_BETA] = Real64::constant(0.0);
        scalars[K_SP3_SCALAR_DONE_FLAG] = Real64::constant(K_SP3_STATUS_CONVERGED);
    } else if rz_prev == 0.0 || rz_new == 0.0 {
        scalars[K_SP3_SCALAR_BETA] = Real64::constant(0.0);
        scalars[K_SP3_SCALAR_DONE_FLAG] = Real64::constant(K_SP3_STATUS_BREAKDOWN);
    } else {
        scalars[K_SP3_SCALAR_BETA] = rz_new / rz_prev;
        if !devtol {
            scalars[K_SP3_SCALAR_RZ_PREV_TOL] = rz_prev;
        }
        scalars[K_SP3_SCALAR_RZ_CUR] = rz_new;
    }
}

/// Exact symbolic mirror of `sp3_pcg_finalize_beta_f64`.
pub fn sp3_pcg_finalize_beta_f64_mirror(
    n_blocks: usize,
    thresh_sq: Real64,
    partials: &[Real64],
    scalars: &mut [Real64],
) {
    if !sp3_guard_running(scalars, K_SP3_BLOCK) {
        return;
    }
    sp3_finalize_beta_common(n_blocks, false, thresh_sq, partials, scalars);
}

/// Exact symbolic mirror of `sp3_pcg_finalize_beta_devtol_f64`.
pub fn sp3_pcg_finalize_beta_devtol_f64_mirror(
    n_blocks: usize,
    partials: &[Real64],
    scalars: &mut [Real64],
) {
    if !sp3_guard_running(scalars, K_SP3_BLOCK) {
        return;
    }
    sp3_finalize_beta_common(n_blocks, true, Real64::constant(0.0), partials, scalars);
}

/// Exact symbolic mirror of `sp3_pcg_update_p_dev_f64`.
pub fn sp3_pcg_update_p_dev_f64_mirror(
    scalars: &[Real64],
    z: &[Real64],
    p: &mut [Real64],
) {
    if !sp3_guard_running(scalars, K_SP3_BLOCK) {
        return;
    }
    let beta = scalars[K_SP3_SCALAR_BETA];
    for (pi, &zi) in p.iter_mut().zip(z.iter()) {
        *pi = zi + beta * *pi;
    }
}

/// Exact symbolic mirror of `sp3_copy_lanes_f64` for one enabled lane.
pub fn sp3_copy_lane_f64_mirror(src: &[Real64], src_off: usize, n: usize) -> Vec<Real64> {
    src[src_off..src_off + n].to_vec()
}

/// Exact symbolic mirror of `sp3_update_phi0_group_f64` (and enabled lanes of
/// `sp3_update_phi0_group_lanes_f64`).
pub fn sp3_update_phi0_group_f64_mirror(
    n_cells: usize,
    g: usize,
    x_g: &[Real64],
    phi0_cell: &mut [Real64],
    x_all: &mut [Real64],
) {
    for i in 0..n_cells {
        let src = i * 2;
        let x0 = x_g[src];
        let x1 = x_g[src + 1];
        let g_cell = g * n_cells + i;
        phi0_cell[g_cell] = x0 - Real64::constant(2.0) * x1;
        let dst = g_cell * 2;
        x_all[dst] = x0;
        x_all[dst + 1] = x1;
    }
}

/// Exact symbolic mirror of `moc_sweep_ray_batch_f64` from `moc_2d_kernels.cu`
/// (covering both `tau > 0.0` attenuation and `tau == 0.0` void skip branches).
#[allow(
    clippy::too_many_arguments,
    reason = "matches exact moc_sweep_ray_batch_f64 CUDA kernel parameter list"
)]
pub fn moc_sweep_ray_batch_f64_mirror(
    ray_offsets: &[usize],
    seg_fsr_ids: &[usize],
    seg_lengths: &[Real64],
    ray_weights: &[Real64],
    fsr_sig_t: &[Real64],
    fsr_q_bar: &[Real64],
    inv_sin_theta: Real64,
    psi_in: &[Real64],
) -> (Vec<Real64>, Vec<Real64>) {
    let n_rays = ray_offsets.len().saturating_sub(1);
    let n_segs = seg_fsr_ids.len();
    let mut psi_out = vec![Real64::constant(0.0); n_rays];
    let mut seg_flux_delta = vec![Real64::constant(0.0); n_segs];
    for r in 0..n_rays {
        let start = ray_offsets[r];
        let end = ray_offsets[r + 1];
        let weight = ray_weights[r];
        let mut psi = psi_in[r];
        for k in start..end {
            let fsr = seg_fsr_ids[k];
            let seg_len = seg_lengths[k];
            let sig_t = fsr_sig_t[fsr];
            let q_bar = fsr_q_bar[fsr];
            let tau = sig_t * seg_len * inv_sin_theta;
            if tau > 0.0 {
                let one_minus_exp = Real64::constant(1.0) - (-tau).exp();
                let delta = psi - q_bar;
                let delta_psi = delta * one_minus_exp;
                psi -= delta_psi;
                seg_flux_delta[k] = (delta_psi * weight) / sig_t;
            } else {
                seg_flux_delta[k] = Real64::constant(0.0);
            }
        }
        psi_out[r] = psi;
    }
    (psi_out, seg_flux_delta)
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

    /// Confirms pure-Rust `ldexp_f64` matches exact IEEE-754 power-of-two scaling,
    /// including large exponents beyond `2^512` and subnormal/zero/non-finite edges.
    #[test]
    fn ldexp_f64_exact_powers_of_two() {
        let base = 1.0_f64 / (127.0 * 127.0);
        assert_eq!(ldexp_f64(1.5, 0), 1.5);
        assert_eq!(ldexp_f64(1.5, 3), 12.0);
        assert_eq!(ldexp_f64(1.5, -3), 0.1875);
        assert_eq!(ldexp_f64(0.0, 500), 0.0);
        assert!(ldexp_f64(f64::NAN, 10).is_nan());
        // `exp = 1030` stays finite on `1 / 127^2` (~6.2e-5 * 2^1030 ~ 6.9e305).
        let big = ldexp_f64(base, 1030);
        let expected = base
            * f64::from_bits((1023_u64 + 512) << 52)
            * f64::from_bits((1023_u64 + 512) << 52)
            * f64::from_bits((1023_u64 + 6) << 52);
        assert_eq!(big.to_bits(), expected.to_bits());
        assert_eq!(ldexp_f64(base, -1080), 0.0);
    }

    /// Confirms `f64_to_exact_dyadic` round-trips normals, subnormals, negatives, and
    /// signed zeros, and rejects `NaN` / `±Inf`.
    #[test]
    fn f64_to_exact_dyadic_roundtrip_and_edges() {
        assert_eq!(f64_to_exact_dyadic(0.0), Some((0, 0)));
        assert_eq!(f64_to_exact_dyadic(-0.0), Some((0, 0)));
        assert_eq!(f64_to_exact_dyadic(f64::NAN), None);
        assert_eq!(f64_to_exact_dyadic(f64::INFINITY), None);
        assert_eq!(f64_to_exact_dyadic(f64::NEG_INFINITY), None);

        let samples = [
            1.0_f64,
            -1.0_f64,
            0.5_f64,
            -3.25_f64,
            9.248_f64,
            1.571e-2_f64,
            f64::MIN_POSITIVE,
            -f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::from_bits((1_u64 << 63) | 42),
            f64::MAX,
            -f64::MAX,
        ];
        for v in samples {
            let (m, e) = f64_to_exact_dyadic(v).unwrap_or((0, 0));
            let recon = ldexp_f64(diag_acc_to_f64(m), e);
            assert_eq!(
                v.to_bits(),
                recon.to_bits(),
                "dyadic mismatch for {v:e}: ({m}, {e}) -> {recon:e}"
            );
            assert!(
                m.abs() < (1_i64 << 53),
                "mantissa out of binary64 range: {m}"
            );
            assert!((-1074..=971).contains(&e), "exp out of binary64 range: {e}");
        }
    }

    /// Confirms `to_flocq_rocq` emits valid `op_expr` AST syntax with `let` sharing for
    /// multi-parent nodes across `Add`, `Mul`, `Fma`, and `Const`.
    #[test]
    fn to_flocq_rocq_emits_expected_ast_and_sharing() {
        with_fresh_arena(|| {
            let a = Real64::input("alpha", 2.0);
            let x = Real64::input("x0", 3.0);
            let y = Real64::input("y0", 1.0);
            let axpy = y + a * x;
            let got_axpy = axpy.to_flocq_rocq().unwrap_or_default();
            assert_eq!(
                got_axpy,
                "EAdd (EVar \"y0\"%string) (EMul (EVar \"alpha\"%string) (EVar \"x0\"%string))"
            );

            let fma_expr = a.fma(x, Real64::constant(-2.5));
            let got_fma = fma_expr.to_flocq_rocq().unwrap_or_default();
            assert!(
                got_fma.starts_with("EFma (EVar \"alpha\"%string) "),
                "{got_fma}"
            );
            assert!(got_fma.contains("(EConst (-"), "{got_fma}");

            let shared = x * x;
            let dup = shared + shared;
            let got_dup = dup.to_flocq_rocq().unwrap_or_default();
            assert!(
                got_dup.contains("let n0 := EVar \"x0\"%string in"),
                "expected shared input binding: {got_dup}"
            );
            assert!(
                got_dup.contains("let n1 := EMul n0 n0 in"),
                "expected shared subexpression binding: {got_dup}"
            );
            assert!(got_dup.ends_with("EAdd n1 n1"), "{got_dup}");

            let nan_err = Real64::constant(f64::NAN).to_flocq_rocq();
            assert!(nan_err.is_err(), "non-finite const must return Err");
        });
    }
}
