// SPDX-License-Identifier: MIT
// Symbolic ExprDag recording scalar (`opgraph::Real64`) for local atome-mc
// CUDA C++20 kernels (`xs_lookup.cu`, `advance_track.cu`, `surface_cross.cu`,
// `collision.cu`, `compact_queue.cu`, `reduce_tallies.cu`).
//
// Strict non-reassociation rule: hash-consing keys strictly on exact
// (op, lhs, rhs, aux, const_bits) -- zero commutativity or associativity
// folding! Lazy constant interning ensures static constexpr constants survive
// `arena().reset()` across subcommands.
//
// Branching caveat: comparison operators evaluate the concrete `.val` field,
// so DAG equality covers the branch paths exercised by the concrete test
// inputs rather than quantifying universally over all possible inputs.

#ifndef ATOME_MC_OPGRAPH_EXPR_DAG_H
#define ATOME_MC_OPGRAPH_EXPR_DAG_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>


namespace opgraph {


// - enumerations section                                                  - //

// Operation tags for hash-consed symbolic expression DAG nodes.
// All 19 opcodes mirror `atome_mc_opgraph::Op` in `opgraph/src/lib.rs` 1-to-1.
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
    Ldexp = 15,  // Binary power-of-two scaling `ldexp(a, exp)`.
    Log   = 16,  // Unary natural logarithm `log(a)`.
    Sin   = 17,  // Unary sine `sin(a)`.
    Cos   = 18,  // Unary cosine `cos(a)`.
};


// - structures section                                                    - //

// Single immutable 16-byte node inside `DagArena` (4 nodes per 64 B cache
// line). Input names live in `input_labels_` to avoid heap strings inside
// arithmetic nodes:
// - `Op::Input`: `a` indexes `input_labels_`.
// - `Op::Const`: `(a, b)` packs raw `(lo32, hi32)` IEEE-754 bits.
// - `Op::Ldexp`: `a` is operand node id, `b` is two's-complement `int` exp.
// - Other ops: `(a, b, c)` are operand node ids (`0` if unused).
struct Node {
    std::uint32_t a{0};  // First operand / input slot / const lo32.
    std::uint32_t b{0};  // Second operand / const hi32 / ldexp exp.
    std::uint32_t c{0};  // Third operand node id (`Op::Fma` only).
    Op            op{};  // Node opcode tag (1 byte + 3 bytes tail pad).
};

static_assert(sizeof(Node) == 16 && alignof(Node) == 4,
              "opgraph::Node must stay 16 bytes / align 4");

// Structural 16-byte hash-consing key matching exact operand order and bits.
// No commutativity or associativity normalization is applied.
struct Key {
    std::uint32_t a{0};   // First operand / const lo32.
    std::uint32_t b{0};   // Second operand / const hi32 / ldexp exp.
    std::uint32_t c{0};   // Third operand node id (`Op::Fma` only).
    std::uint8_t  op{0};  // Encoded `Op` discriminant.

    bool operator==(const Key& o) const noexcept
    {
        return op == o.op && a == o.a && b == o.b && c == o.c;
    }
};

static_assert(sizeof(Key) == 16 && alignof(Key) == 4,
              "opgraph::Key must stay 16 bytes / align 4");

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
        return static_cast<std::size_t>(h);
    }
};

// Flat open-addressing hash-consing table avoiding per-node heap allocations
// under `DagArena::mu_`.
class FlatKeyMap {
  public:
    static constexpr std::uint32_t kEmpty = 0xffffffffU;

    void clear()
    {
        std::fill(slots_.begin(), slots_.end(), Slot{});
        size_ = 0;
    }

    void release()
    {
        std::vector<Slot>().swap(slots_);
        size_ = 0;
    }

    void reserve(const std::size_t expected)
    {
        const std::size_t need = expected * 2U;
        if (slots_.size() >= need) {
            return;
        }
        std::size_t cap = 64U;
        while (cap < need) {
            cap <<= 1U;
        }
        rehash(cap);
    }

    std::uint32_t find_or_insert(const Key& key, const std::uint32_t next_id)
    {
        if (slots_.empty()) {
            rehash(64U);
        } else if ((size_ + 1U) * 10U >= slots_.size() * 7U) {
            rehash(slots_.size() * 2U);
        }
        const std::size_t mask = slots_.size() - 1U;
        std::size_t       pos  = KeyHash{}(key) & mask;
        for (;;) {
            Slot& s = slots_[pos];
            if (s.id == kEmpty) {
                s.key = key;
                s.id  = next_id;
                ++size_;
                return kEmpty;
            }
            if (s.key == key) {
                return s.id;
            }
            pos = (pos + 1U) & mask;
        }
    }

  private:
    struct Slot {
        Key           key{};
        std::uint32_t id{kEmpty};
    };

    void rehash(const std::size_t new_cap)
    {
        std::vector<Slot> next(new_cap);
        const std::size_t mask = new_cap - 1U;
        for (const Slot& s : slots_) {
            if (s.id == kEmpty) {
                continue;
            }
            std::size_t pos = KeyHash{}(s.key) & mask;
            while (next[pos].id != kEmpty) {
                pos = (pos + 1U) & mask;
            }
            next[pos] = s;
        }
        slots_.swap(next);
    }

    std::vector<Slot> slots_{};
    std::size_t       size_{0};
};

// Thread-safe global arena storing hash-consed symbolic expression DAGs.
class DagArena {
  public:
    static DagArena& instance()
    {
        static DagArena g_arena;
        return g_arena;
    }

    void reset()
    {
        std::lock_guard<std::mutex> lk(mu_);
        nodes_.clear();
        memo_.clear();
        input_ids_.clear();
        input_labels_.clear();
        branch_trace_.clear();
    }

    void reserve(const std::size_t node_cap,
                 const std::size_t memo_cap  = 0,
                 const std::size_t input_cap = 0)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (node_cap > nodes_.capacity()) {
            nodes_.reserve(node_cap);
        }
        if (memo_cap > 0) {
            memo_.reserve(memo_cap);
        }
        if (input_cap > 0) {
            input_ids_.reserve(input_cap);
            input_labels_.reserve(input_cap);
        }
    }

    void release()
    {
        std::lock_guard<std::mutex> lk(mu_);
        nodes_.clear();
        nodes_.shrink_to_fit();
        memo_.release();
        std::unordered_map<std::string, std::uint32_t>().swap(input_ids_);
        input_labels_.clear();
        input_labels_.shrink_to_fit();
        branch_trace_.clear();
        branch_trace_.shrink_to_fit();
        remap_.clear();
        remap_.shrink_to_fit();
    }

    void record_branch(const char op_tag, const bool taken)
    {
        std::lock_guard<std::mutex> lk(mu_);
        branch_trace_.push_back(op_tag);
        branch_trace_.push_back(taken ? 'T' : 'F');
    }

    std::string branch_trace() const
    {
        std::lock_guard<std::mutex> lk(mu_);
        return branch_trace_;
    }

    std::uint32_t make_input(const std::string& label)
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (auto it = input_ids_.find(label); it != input_ids_.end()) {
            return it->second;
        }
        const auto id        = static_cast<std::uint32_t>(nodes_.size());
        const auto label_idx = static_cast<std::uint32_t>(
            input_labels_.size());
        auto [it, inserted] = input_ids_.emplace(label, id);
        (void)inserted;
        input_labels_.push_back(it->first);
        nodes_.push_back(Node{label_idx, 0, 0, Op::Input});
        return id;
    }

    std::uint32_t make_const(const double v)
    {
        const std::uint64_t bits = f64_bits(v);
        const auto          lo   = static_cast<std::uint32_t>(bits);
        const auto          hi   = static_cast<std::uint32_t>(bits >> 32U);
        std::lock_guard<std::mutex> lk(mu_);
        const Key  key{lo, hi, 0, static_cast<std::uint8_t>(Op::Const)};
        const auto next_id      = static_cast<std::uint32_t>(nodes_.size());
        const std::uint32_t hit = memo_.find_or_insert(key, next_id);
        if (hit != FlatKeyMap::kEmpty) {
            return hit;
        }
        nodes_.push_back(Node{lo, hi, 0, Op::Const});
        return next_id;
    }

    std::uint32_t make_op(const Op            op,
                          const std::uint32_t a,
                          const std::uint32_t b = 0,
                          const std::uint32_t c = 0)
    {
        std::lock_guard<std::mutex> lk(mu_);
        const Key  key{a, b, c, static_cast<std::uint8_t>(op)};
        const auto next_id      = static_cast<std::uint32_t>(nodes_.size());
        const std::uint32_t hit = memo_.find_or_insert(key, next_id);
        if (hit != FlatKeyMap::kEmpty) {
            return hit;
        }
        nodes_.push_back(Node{a, b, c, op});
        return next_id;
    }

    std::uint32_t make_ldexp(const std::uint32_t a, const int exp)
    {
        const auto ebits = static_cast<std::uint32_t>(
            static_cast<std::int32_t>(exp));
        std::lock_guard<std::mutex> lk(mu_);
        const Key  key{a, ebits, 0, static_cast<std::uint8_t>(Op::Ldexp)};
        const auto next_id      = static_cast<std::uint32_t>(nodes_.size());
        const std::uint32_t hit = memo_.find_or_insert(key, next_id);
        if (hit != FlatKeyMap::kEmpty) {
            return hit;
        }
        nodes_.push_back(Node{a, ebits, 0, Op::Ldexp});
        return next_id;
    }

    void sexpr_into(const std::uint32_t id, std::string& out) const
    {
        static constexpr std::uint32_t kUnvisited = 0xffffffffU;
        std::lock_guard<std::mutex>    lk(mu_);
        out.clear();
        const std::size_t target = nodes_.size() * 8U + 64U;
        if (out.capacity() < target) {
            out.reserve(target);
        }
        remap_.assign(nodes_.size(), kUnvisited);
        std::uint32_t next_local = 0;

        auto emit_head = [&](const std::uint32_t lid) {
            out.push_back('#');
            append_u32(out, lid);
            out.push_back('=');
        };
        auto emit_unary = [&](const char*         op_name,
                              const std::uint32_t la,
                              const std::uint32_t lid) {
            emit_head(lid);
            out.push_back('(');
            out.append(op_name);
            out.append(" #");
            append_u32(out, la);
            out.append(");");
        };
        auto emit_binary = [&](const char*         op_name,
                               const std::uint32_t la,
                               const std::uint32_t lb,
                               const std::uint32_t lid) {
            emit_head(lid);
            out.push_back('(');
            out.append(op_name);
            out.append(" #");
            append_u32(out, la);
            out.append(" #");
            append_u32(out, lb);
            out.append(");");
        };

        auto emit = [&](auto&&              self,
                        const std::uint32_t cur) -> std::uint32_t {
            if (cur >= nodes_.size()) {
                const auto lid = next_local++;
                emit_head(lid);
                out.append("(invalid);");
                return lid;
            }
            if (remap_[cur] != kUnvisited) {
                return remap_[cur];
            }
            const Node&   n   = nodes_[cur];
            std::uint32_t lid = 0;
            switch (n.op) {
            case Op::Input:
                lid = next_local++;
                emit_head(lid);
                if (n.a < input_labels_.size()) {
                    out.append(input_labels_[n.a]);
                }
                out.push_back(';');
                break;
            case Op::Const: {
                const std::uint64_t bits = static_cast<std::uint64_t>(n.a)
                                           | (static_cast<std::uint64_t>(n.b)
                                              << 32U);
                lid                      = next_local++;
                emit_head(lid);
                out.append("(c ");
                append_hex16(out, bits);
                out.append(");");
                break;
            }
            case Op::Neg: {
                const auto la = self(self, n.a);
                lid           = next_local++;
                emit_unary("neg", la, lid);
                break;
            }
            case Op::Abs: {
                const auto la = self(self, n.a);
                lid           = next_local++;
                emit_unary("abs", la, lid);
                break;
            }
            case Op::Sqrt: {
                const auto la = self(self, n.a);
                lid           = next_local++;
                emit_unary("sqrt", la, lid);
                break;
            }
            case Op::Add: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                lid           = next_local++;
                emit_binary("+", la, lb, lid);
                break;
            }
            case Op::Sub: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                lid           = next_local++;
                emit_binary("-", la, lb, lid);
                break;
            }
            case Op::Mul: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                lid           = next_local++;
                emit_binary("*", la, lb, lid);
                break;
            }
            case Op::Div: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                lid           = next_local++;
                emit_binary("/", la, lb, lid);
                break;
            }
            case Op::Max: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                lid           = next_local++;
                emit_binary("max", la, lb, lid);
                break;
            }
            case Op::Min: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                lid           = next_local++;
                emit_binary("min", la, lb, lid);
                break;
            }
            case Op::Fma: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                const auto lc = self(self, n.c);
                lid           = next_local++;
                emit_head(lid);
                out.append("(fma #");
                append_u32(out, la);
                out.append(" #");
                append_u32(out, lb);
                out.append(" #");
                append_u32(out, lc);
                out.append(");");
                break;
            }
            case Op::Exp: {
                const auto la = self(self, n.a);
                lid           = next_local++;
                emit_unary("exp", la, lid);
                break;
            }
            case Op::Pow: {
                const auto la = self(self, n.a);
                const auto lb = self(self, n.b);
                lid           = next_local++;
                emit_binary("pow", la, lb, lid);
                break;
            }
            case Op::Atan: {
                const auto la = self(self, n.a);
                lid           = next_local++;
                emit_unary("atan", la, lid);
                break;
            }
            case Op::Ldexp: {
                const auto la = self(self, n.a);
                lid           = next_local++;
                emit_head(lid);
                out.append("(ldexp #");
                append_u32(out, la);
                out.push_back(' ');
                append_i64(
                    out,
                    static_cast<std::int64_t>(static_cast<std::int32_t>(n.b)));
                out.append(");");
                break;
            }
            case Op::Log: {
                const auto la = self(self, n.a);
                lid           = next_local++;
                emit_unary("log", la, lid);
                break;
            }
            case Op::Sin: {
                const auto la = self(self, n.a);
                lid           = next_local++;
                emit_unary("sin", la, lid);
                break;
            }
            case Op::Cos: {
                const auto la = self(self, n.a);
                lid           = next_local++;
                emit_unary("cos", la, lid);
                break;
            }
            }
            remap_[cur] = lid;
            return lid;
        };
        const auto root = emit(emit, id);
        out.append("root=#");
        append_u32(out, root);
    }

    std::string sexpr(const std::uint32_t id) const
    {
        std::string out;
        sexpr_into(id, out);
        return out;
    }

  private:
    static std::uint64_t f64_bits(const double v)
    {
        std::uint64_t b = 0;
        std::memcpy(&b, &v, sizeof(b));
        return b;
    }

    static void append_u32(std::string& out, std::uint32_t v)
    {
        char buf[16];
        int  len = 0;
        do {
            buf[len++] = static_cast<char>('0' + (v % 10U));
            v /= 10U;
        } while (v != 0U);
        std::reverse(buf, buf + len);
        out.append(buf, static_cast<std::size_t>(len));
    }

    static void append_i64(std::string& out, std::int64_t v)
    {
        if (v < 0) {
            out.push_back('-');
            const std::uint64_t mag = static_cast<std::uint64_t>(-(v + 1))
                                      + 1ULL;
            char                buf[24];
            int                 len = 0;
            std::uint64_t       x   = mag;
            do {
                buf[len++] = static_cast<char>('0' + (x % 10ULL));
                x /= 10ULL;
            } while (x != 0ULL);
            std::reverse(buf, buf + len);
            out.append(buf, static_cast<std::size_t>(len));
            return;
        }
        char          buf[24];
        int           len = 0;
        std::uint64_t x   = static_cast<std::uint64_t>(v);
        do {
            buf[len++] = static_cast<char>('0' + (x % 10ULL));
            x /= 10ULL;
        } while (x != 0ULL);
        std::reverse(buf, buf + len);
        out.append(buf, static_cast<std::size_t>(len));
    }

    static void append_hex16(std::string& out, const std::uint64_t b)
    {
        static constexpr char kHex[] = "0123456789abcdef";
        char                  buf[18];
        buf[0]          = '0';
        buf[1]          = 'x';
        std::uint64_t x = b;
        for (int i = 17; i >= 2; --i) {
            buf[i] = kHex[x & 0xfU];
            x >>= 4U;
        }
        out.append(buf, 18U);
    }

    mutable std::mutex                             mu_{};
    std::vector<Node>                              nodes_{};
    FlatKeyMap                                     memo_{};
    std::unordered_map<std::string, std::uint32_t> input_ids_{};
    std::vector<std::string_view>                  input_labels_{};
    std::string                                    branch_trace_{};
    mutable std::vector<std::uint32_t>             remap_{};
};

// Drop-in replacement for `atome_mc::f64` recording every arithmetic operation
// into `DagArena::instance()` alongside its concrete binary64 value.
struct Real64 {
    static constexpr std::uint32_t kUninternedConst = 0xffffffffU;

    double        val{0.0};
    std::uint32_t id{kUninternedConst};

    constexpr Real64() noexcept = default;
    constexpr Real64(const double v) noexcept : val(v), id(kUninternedConst) {}
    constexpr Real64(const float v) noexcept
        : val(static_cast<double>(v)), id(kUninternedConst)
    {
    }
    constexpr Real64(const int v) noexcept
        : val(static_cast<double>(v)), id(kUninternedConst)
    {
    }
    constexpr Real64(const unsigned int v) noexcept
        : val(static_cast<double>(v)), id(kUninternedConst)
    {
    }
    constexpr Real64(const long long v) noexcept
        : val(static_cast<double>(v)), id(kUninternedConst)
    {
    }
    constexpr Real64(const unsigned long long v) noexcept
        : val(static_cast<double>(v)), id(kUninternedConst)
    {
    }
    constexpr Real64(const double v, const std::uint32_t node_id) noexcept
        : val(v), id(node_id)
    {
    }

    static Real64 input(const std::string& label, const double v)
    {
        return Real64(v, DagArena::instance().make_input(label));
    }

    static Real64 from_bits(const std::uint64_t bits) noexcept
    {
        double v = 0.0;
        std::memcpy(&v, &bits, sizeof(v));
        return Real64(v);
    }

    std::uint32_t node_id() const
    {
        return (id == kUninternedConst) ? DagArena::instance().make_const(val)
                                        : id;
    }

    void sexpr_into(std::string& out) const
    {
        DagArena::instance().sexpr_into(node_id(), out);
    }

    std::string sexpr() const
    {
        return DagArena::instance().sexpr(node_id());
    }

    explicit operator double() const noexcept
    {
        return val;
    }
    explicit operator float() const noexcept
    {
        return static_cast<float>(val);
    }
    explicit operator unsigned int() const noexcept
    {
        return static_cast<unsigned int>(val);
    }

    Real64 operator-() const
    {
        return Real64(-val, DagArena::instance().make_op(Op::Neg, node_id()));
    }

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

inline DagArena& arena()
{
    return DagArena::instance();
}

// Binary arithmetic preserving exact operand order.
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

// Value comparisons driving control-flow branches on concrete `.val` and
// recording branch outcomes into `DagArena::instance()`.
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

inline bool operator==(const double a, const Real64& b)
{
    const bool r = (a == b.val);
    arena().record_branch('=', r);
    return r;
}
inline bool operator!=(const double a, const Real64& b)
{
    const bool r = (a != b.val);
    arena().record_branch('!', r);
    return r;
}
inline bool operator<(const double a, const Real64& b)
{
    const bool r = (a < b.val);
    arena().record_branch('<', r);
    return r;
}
inline bool operator<=(const double a, const Real64& b)
{
    const bool r = (a <= b.val);
    arena().record_branch('L', r);
    return r;
}
inline bool operator>(const double a, const Real64& b)
{
    const bool r = (a > b.val);
    arena().record_branch('>', r);
    return r;
}
inline bool operator>=(const double a, const Real64& b)
{
    const bool r = (a >= b.val);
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
inline Real64 ldexp(const Real64& x, const int e)
{
    return Real64(std::ldexp(x.val, e), arena().make_ldexp(x.node_id(), e));
}
inline Real64 log(const Real64& a)
{
    return Real64(std::log(a.val), arena().make_op(Op::Log, a.node_id()));
}
inline Real64 sin(const Real64& a)
{
    return Real64(std::sin(a.val), arena().make_op(Op::Sin, a.node_id()));
}
inline Real64 cos(const Real64& a)
{
    return Real64(std::cos(a.val), arena().make_op(Op::Cos, a.node_id()));
}
inline bool isfinite(const Real64& a) noexcept
{
    return std::isfinite(a.val);
}

}  // namespace opgraph

#endif  // ATOME_MC_OPGRAPH_EXPR_DAG_H
