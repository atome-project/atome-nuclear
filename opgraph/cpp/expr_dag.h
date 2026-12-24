// SPDX-License-Identifier: MIT
// Symbolic ExprDag recording scalar (`opgraph::Real64`) for local CUDA
// C++20 kernels (`cram16_batched.cu`, `cmfd_resident.cu`, `subchannel_th.cu`).
//
// Strict non-reassociation rule: hash-consing keys strictly on exact
// (op, lhs, rhs, aux, const_bits) -- zero commutativity or associativity
// folding! Lazy constant interning ensures `__constant__` static arrays
// survive `arena().reset()` across subcommands.
//
// Branching caveat: comparison operators evaluate the concrete `.val` field,
// so DAG equality covers the branch paths exercised by the concrete test
// inputs rather than quantifying universally over all possible inputs.

#ifndef ATOME_OPGRAPH_EXPR_DAG_H
#define ATOME_OPGRAPH_EXPR_DAG_H

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>


namespace opgraph {


// - enumerations section                                                  - //

// Operation tags for hash-consed symbolic expression DAG nodes.
// All 15 opcodes mirror `atome_opgraph::Op` in `opgraph/src/lib.rs` 1-to-1.
enum class Op : std::uint8_t {
    Input = 0,   // Symbolic named input leaf.
    Const = 1,   // Literal IEEE-754 binary64 constant (keyed by raw bits).
    Add   = 2,   // Binary addition `a + b` (non-commutative).
    Sub   = 3,   // Binary subtraction `a - b`.
    Mul   = 4,   // Binary multiplication `a * b` (non-commutative).
    Div   = 5,   // Binary division `a / b`.
    Neg   = 6,   // Unary negation `-a`.
    Fma   = 7,   // Ternary fused multiply-add `fma(a, b, c)`.
    Abs   = 8,   // Unary absolute value `fabs(a)`.
    Sqrt  = 9,   // Unary square root `sqrt(a)`.
    Max   = 10,  // Binary maximum `fmax(a, b)`.
    Min   = 11,  // Binary minimum `fmin(a, b)`.
    Exp   = 12,  // Unary exponential `exp(a)`.
    Pow   = 13,  // Binary power `pow(a, b)`.
    Atan  = 14,  // Unary arctangent `atan(a)`.
};


// - structures section                                                    - //

// Single immutable node inside `DagArena`.
struct Node {
    Op            op{};     // Node opcode tag.
    std::uint32_t a{0};     // First operand node id (0 if unused).
    std::uint32_t b{0};     // Second operand node id (0 if unused).
    std::uint32_t c{0};     // Third operand node id (`Op::Fma` only).
    std::uint64_t bits{0};  // Exact IEEE-754 bit pattern (`Op::Const` only).
    std::string   label{};  // Symbolic input name (`Op::Input` only).
};

// Structural hash-consing key matching exact operand order and raw bits.
// No commutativity or associativity normalization is applied.
struct Key {
    std::uint8_t  op{0};    // Encoded `Op` discriminant.
    std::uint32_t a{0};     // First operand node id.
    std::uint32_t b{0};     // Second operand node id.
    std::uint32_t c{0};     // Third operand node id.
    std::uint64_t bits{0};  // Exact IEEE-754 bit pattern for constants.

    bool operator==(const Key& o) const noexcept
    {
        return op == o.op && a == o.a && b == o.b && c == o.c
               && bits == o.bits;
    }
};

// 64-bit FNV-1a hasher over all fields of `Key`.
struct KeyHash {
    std::size_t operator()(const Key& k) const noexcept
    {
        std::uint64_t h   = 14695981039346656037ULL;
        auto          mix = [&](std::uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(k.op);
        mix(k.a);
        mix(k.b);
        mix(k.c);
        mix(k.bits);
        return static_cast<std::size_t>(h);
    }
};

// Thread-safe global arena storing hash-consed symbolic expression DAGs.
// Guarded by an internal mutex so multi-threaded CTA simulations record into
// one globally consistent node-id space matching Rust `atome_opgraph`.
class DagArena {
  public:
    // Returns the process-global singleton arena instance.
    static DagArena& instance()
    {
        static DagArena g_arena;
        return g_arena;
    }

    // Clears all recorded nodes, memoization entries, input bindings, and the
    // branch-decision trace.
    void reset()
    {
        std::lock_guard<std::mutex> lk(mu_);
        nodes_.clear();
        memo_.clear();
        input_ids_.clear();
        branch_trace_.clear();
    }

    // Records a single concrete comparison outcome (`op_tag` + 'T'/'F').
    void record_branch(const char op_tag, const bool taken)
    {
        std::lock_guard<std::mutex> lk(mu_);
        branch_trace_.push_back(op_tag);
        branch_trace_.push_back(taken ? 'T' : 'F');
    }

    // Returns the concatenated branch-decision trace since the last `reset()`.
    std::string branch_trace() const
    {
        std::lock_guard<std::mutex> lk(mu_);
        return branch_trace_;
    }

    // Interns or fetches the symbolic input leaf node named `label`.
    std::uint32_t make_input(const std::string& label)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = input_ids_.find(label); it != input_ids_.end()) {
            return it->second;
        }
        const auto id = static_cast<std::uint32_t>(nodes_.size());
        nodes_.push_back(Node{Op::Input, 0, 0, 0, 0, label});
        input_ids_.emplace(label, id);
        return id;
    }

    // Interns a literal `double` constant keyed strictly on its raw IEEE-754
    // bit pattern (preserving `-0.0` vs `+0.0`).
    std::uint32_t make_const(const double v)
    {
        const std::uint64_t         bits = f64_bits(v);
        std::lock_guard<std::mutex> lk(mu_);
        Key key{static_cast<std::uint8_t>(Op::Const), 0, 0, 0, bits};
        if (auto it = memo_.find(key); it != memo_.end()) {
            return it->second;
        }
        const auto id = static_cast<std::uint32_t>(nodes_.size());
        nodes_.push_back(Node{Op::Const, 0, 0, 0, bits, ""});
        memo_.emplace(key, id);
        return id;
    }

    // Interns an operation node strictly keyed on `(op, a, b, c)` without
    // algebraic simplification or operand reordering.
    std::uint32_t make_op(const Op            op,
                          const std::uint32_t a,
                          const std::uint32_t b = 0,
                          const std::uint32_t c = 0)
    {
        std::lock_guard<std::mutex> lk(mu_);
        Key key{static_cast<std::uint8_t>(op), a, b, c, 0};
        if (auto it = memo_.find(key); it != memo_.end()) {
            return it->second;
        }
        const auto id = static_cast<std::uint32_t>(nodes_.size());
        nodes_.push_back(Node{op, a, b, c, 0, ""});
        memo_.emplace(key, id);
        return id;
    }

    // Serializes node `id` as a canonical topological DAG dump in O(|DAG|)
    // time, preserving exact sharing and operand order across languages.
    std::string sexpr(const std::uint32_t id) const
    {
        std::lock_guard<std::mutex>                      lk(mu_);
        std::unordered_map<std::uint32_t, std::uint32_t> remap;
        std::string                                      out;
        auto emit = [&](auto&&              self,
                        const std::uint32_t cur) -> std::uint32_t {
            if (auto it = remap.find(cur); it != remap.end()) {
                return it->second;
            }
            if (cur >= nodes_.size()) {
                const auto local_id = static_cast<std::uint32_t>(remap.size());
                remap.emplace(cur, local_id);
                out += "#" + std::to_string(local_id) + "=(invalid);";
                return local_id;
            }
            const Node& n = nodes_[cur];
            std::string rhs;
            switch (n.op) {
            case Op::Input: rhs = n.label; break;
            case Op::Const: rhs = "(c " + hex16(n.bits) + ")"; break;
            case Op::Neg:
                rhs = "(neg #" + std::to_string(self(self, n.a)) + ")";
                break;
            case Op::Abs:
                rhs = "(abs #" + std::to_string(self(self, n.a)) + ")";
                break;
            case Op::Sqrt:
                rhs = "(sqrt #" + std::to_string(self(self, n.a)) + ")";
                break;
            case Op::Add: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                rhs = "(+ #" + std::to_string(la) + " #" + std::to_string(lb)
                      + ")";
                break;
            }
            case Op::Sub: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                rhs = "(- #" + std::to_string(la) + " #" + std::to_string(lb)
                      + ")";
                break;
            }
            case Op::Mul: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                rhs = "(* #" + std::to_string(la) + " #" + std::to_string(lb)
                      + ")";
                break;
            }
            case Op::Div: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                rhs = "(/ #" + std::to_string(la) + " #" + std::to_string(lb)
                      + ")";
                break;
            }
            case Op::Max: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                rhs = "(max #" + std::to_string(la) + " #" + std::to_string(lb)
                      + ")";
                break;
            }
            case Op::Min: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                rhs = "(min #" + std::to_string(la) + " #" + std::to_string(lb)
                      + ")";
                break;
            }
            case Op::Fma: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                const auto lc = self(self, n.c);
                rhs = "(fma #" + std::to_string(la) + " #" + std::to_string(lb)
                      + " #" + std::to_string(lc) + ")";
                break;
            }
            case Op::Exp:
                rhs = "(exp #" + std::to_string(self(self, n.a)) + ")";
                break;
            case Op::Pow: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                rhs = "(pow #" + std::to_string(la) + " #" + std::to_string(lb)
                      + ")";
                break;
            }
            case Op::Atan:
                rhs = "(atan #" + std::to_string(self(self, n.a)) + ")";
                break;
            }
            const auto local_id = static_cast<std::uint32_t>(remap.size());
            remap.emplace(cur, local_id);
            out += "#" + std::to_string(local_id) + "=" + rhs + ";";
            return local_id;
        };
        const auto root = emit(emit, id);
        out += "root=#" + std::to_string(root);
        return out;
    }

  private:
    // Reinterprets `v` as raw IEEE-754 bits, preserving `-0.0` vs `+0.0`.
    static std::uint64_t f64_bits(const double v)
    {
        std::uint64_t b = 0;
        std::memcpy(&b, &v, sizeof(b));
        return b;
    }

    // Formats a 64-bit word as fixed-width lowercase `0x` + 16 hex digits.
    static std::string hex16(const std::uint64_t b)
    {
        static constexpr char kHex[] = "0123456789abcdef";
        std::string           s(16, '0');
        std::uint64_t         x = b;
        for (int i = 15; i >= 0; --i) {
            s[static_cast<std::size_t>(i)] = kHex[x & 0xfU];
            x >>= 4U;
        }
        return "0x" + s;
    }

    mutable std::mutex                              mu_{};
    std::vector<Node>                               nodes_{};
    std::unordered_map<Key, std::uint32_t, KeyHash> memo_{};
    std::unordered_map<std::string, std::uint32_t>  input_ids_{};
    std::string                                     branch_trace_{};
};

// Drop-in replacement for `atome::f64` that records every arithmetic
// operation into `DagArena::instance()` alongside its concrete value.
// Constants stay lazily uninterned (`kUninternedConst`) so static
// `__constant__` tables survive arena resets across subcommands.
struct Real64 {
    static constexpr std::uint32_t kUninternedConst = 0xffffffffU;

    double        val{0.0};
    std::uint32_t id{kUninternedConst};

    constexpr Real64() noexcept = default;
    constexpr Real64(const double v) noexcept : val(v), id(kUninternedConst) {}
    constexpr Real64(const int v) noexcept
        : val(static_cast<double>(v)), id(kUninternedConst)
    {
    }
    constexpr Real64(const long long v) noexcept
        : val(static_cast<double>(v)), id(kUninternedConst)
    {
    }
    constexpr Real64(const double v, const std::uint32_t node_id) noexcept
        : val(v), id(node_id)
    {
    }

    // Creates a named symbolic input leaf carrying concrete value `v`.
    static Real64 input(const std::string& label, const double v)
    {
        return Real64(v, DagArena::instance().make_input(label));
    }

    // Returns the node id, lazily interning literal constants on first use.
    std::uint32_t node_id() const
    {
        return (id == kUninternedConst) ? DagArena::instance().make_const(val)
                                        : id;
    }

    // Returns the canonical topological DAG dump rooted at this value.
    std::string sexpr() const
    {
        return DagArena::instance().sexpr(node_id());
    }

    explicit operator double() const noexcept
    {
        return val;
    }

    // Unary negation recording `Op::Neg`.
    Real64 operator-() const
    {
        return Real64(-val, DagArena::instance().make_op(Op::Neg, node_id()));
    }

    // Compound assignments capturing left-hand node id before updating `val`.
    Real64& operator+=(const Real64& r)
    {
        const std::uint32_t lid = node_id();
        const std::uint32_t rid = r.node_id();
        val += r.val;
        id = DagArena::instance().make_op(Op::Add, lid, rid);
        return *this;
    }

    Real64& operator-=(const Real64& r)
    {
        const std::uint32_t lid = node_id();
        const std::uint32_t rid = r.node_id();
        val -= r.val;
        id = DagArena::instance().make_op(Op::Sub, lid, rid);
        return *this;
    }

    Real64& operator*=(const Real64& r)
    {
        const std::uint32_t lid = node_id();
        const std::uint32_t rid = r.node_id();
        val *= r.val;
        id = DagArena::instance().make_op(Op::Mul, lid, rid);
        return *this;
    }

    Real64& operator/=(const Real64& r)
    {
        const std::uint32_t lid = node_id();
        const std::uint32_t rid = r.node_id();
        val /= r.val;
        id = DagArena::instance().make_op(Op::Div, lid, rid);
        return *this;
    }
};


// - functions section                                                     - //

// Convenience accessor returning the global recording arena.
inline DagArena& arena()
{
    return DagArena::instance();
}

// Binary arithmetic operators preserving exact operand order.
inline Real64 operator+(const Real64& a, const Real64& b)
{
    return Real64(a.val + b.val,
                  arena().make_op(Op::Add, a.node_id(), b.node_id()));
}
inline Real64 operator-(const Real64& a, const Real64& b)
{
    return Real64(a.val - b.val,
                  arena().make_op(Op::Sub, a.node_id(), b.node_id()));
}
inline Real64 operator*(const Real64& a, const Real64& b)
{
    return Real64(a.val * b.val,
                  arena().make_op(Op::Mul, a.node_id(), b.node_id()));
}
inline Real64 operator/(const Real64& a, const Real64& b)
{
    return Real64(a.val / b.val,
                  arena().make_op(Op::Div, a.node_id(), b.node_id()));
}

// Mixed `double` / `Real64` overloads lazily wrapping the literal side.
inline Real64 operator+(const double a, const Real64& b)
{
    return Real64(a) + b;
}
inline Real64 operator-(const double a, const Real64& b)
{
    return Real64(a) - b;
}
inline Real64 operator*(const double a, const Real64& b)
{
    return Real64(a) * b;
}
inline Real64 operator/(const double a, const Real64& b)
{
    return Real64(a) / b;
}
inline Real64 operator+(const Real64& a, const double b)
{
    return a + Real64(b);
}
inline Real64 operator-(const Real64& a, const double b)
{
    return a - Real64(b);
}
inline Real64 operator*(const Real64& a, const double b)
{
    return a * Real64(b);
}
inline Real64 operator/(const Real64& a, const double b)
{
    return a / Real64(b);
}

// Value comparisons driving control-flow branches on concrete `.val`,
// recording every branch outcome into `DagArena::instance()` for C++ <-> Rust
// trace parity verification.
inline bool operator==(const Real64& a, const Real64& b)
{
    const bool r = (a.val == b.val);
    arena().record_branch('=', r);
    return r;
}
inline bool operator!=(const Real64& a, const Real64& b)
{
    const bool r = (a.val != b.val);
    arena().record_branch('!', r);
    return r;
}
inline bool operator<(const Real64& a, const Real64& b)
{
    const bool r = (a.val < b.val);
    arena().record_branch('<', r);
    return r;
}
inline bool operator<=(const Real64& a, const Real64& b)
{
    const bool r = (a.val <= b.val);
    arena().record_branch('L', r);
    return r;
}
inline bool operator>(const Real64& a, const Real64& b)
{
    const bool r = (a.val > b.val);
    arena().record_branch('>', r);
    return r;
}
inline bool operator>=(const Real64& a, const Real64& b)
{
    const bool r = (a.val >= b.val);
    arena().record_branch('G', r);
    return r;
}

inline bool operator==(const Real64& a, const double b)
{
    const bool r = (a.val == b);
    arena().record_branch('=', r);
    return r;
}
inline bool operator!=(const Real64& a, const double b)
{
    const bool r = (a.val != b);
    arena().record_branch('!', r);
    return r;
}
inline bool operator<(const Real64& a, const double b)
{
    const bool r = (a.val < b);
    arena().record_branch('<', r);
    return r;
}
inline bool operator<=(const Real64& a, const double b)
{
    const bool r = (a.val <= b);
    arena().record_branch('L', r);
    return r;
}
inline bool operator>(const Real64& a, const double b)
{
    const bool r = (a.val > b);
    arena().record_branch('>', r);
    return r;
}
inline bool operator>=(const Real64& a, const double b)
{
    const bool r = (a.val >= b);
    arena().record_branch('G', r);
    return r;
}

// Recording wrappers for IEEE-754 math intrinsics used inside `.cu` kernels.
inline Real64 fabs(const Real64& a)
{
    return Real64(std::fabs(a.val), arena().make_op(Op::Abs, a.node_id()));
}
inline Real64 sqrt(const Real64& a)
{
    return Real64(std::sqrt(a.val), arena().make_op(Op::Sqrt, a.node_id()));
}
inline Real64 fmax(const Real64& a, const Real64& b)
{
    return Real64(std::fmax(a.val, b.val),
                  arena().make_op(Op::Max, a.node_id(), b.node_id()));
}
inline Real64 fmin(const Real64& a, const Real64& b)
{
    return Real64(std::fmin(a.val, b.val),
                  arena().make_op(Op::Min, a.node_id(), b.node_id()));
}
inline Real64 fma(const Real64& a, const Real64& b, const Real64& c)
{
    return Real64(
        std::fma(a.val, b.val, c.val),
        arena().make_op(Op::Fma, a.node_id(), b.node_id(), c.node_id()));
}
inline Real64 exp(const Real64& a)
{
    return Real64(std::exp(a.val), arena().make_op(Op::Exp, a.node_id()));
}
inline Real64 atan(const Real64& a)
{
    return Real64(std::atan(a.val), arena().make_op(Op::Atan, a.node_id()));
}
inline Real64 pow(const Real64& a, const Real64& b)
{
    return Real64(std::pow(a.val, b.val),
                  arena().make_op(Op::Pow, a.node_id(), b.node_id()));
}
inline Real64 pow(const Real64& a, const double b)
{
    return pow(a, Real64(b));
}
inline Real64 pow(const double a, const Real64& b)
{
    return pow(Real64(a), b);
}
inline bool isfinite(const Real64& a) noexcept
{
    return std::isfinite(a.val);
}

}  // namespace opgraph

// Global unqualified wrappers matching NVRTC device math calls inside `.cu`
// files.
using opgraph::atan;
using opgraph::exp;
using opgraph::fabs;
using opgraph::fma;
using opgraph::fmax;
using opgraph::fmin;
using opgraph::isfinite;
using opgraph::pow;
using opgraph::sqrt;

#endif  // ATOME_OPGRAPH_EXPR_DAG_H
