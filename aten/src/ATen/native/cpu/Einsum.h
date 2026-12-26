#pragma once

// ============================================================================
// Einstein Summation (einsum) — full implementation
// ----------------------------------------------------------------------------
// Supports:
//   - Arbitrary number of operands (greedy pairwise contraction).
//   - Ellipsis notation "..." for broadcast/batch dims.
//   - Implicit output (omit "->").
//   - Repeated labels within one operand (diagonal extraction).
//   - Labels that are summed out, carried forward (free), or batched.
// ============================================================================

// NOTE: this header depends on symbols (bmm, permute, mm) that come from
// LinearAlgebra.h and ShapeOps.h. To avoid a circular include with
// LinearAlgebra.h (which pulls in Einsum.h at its tail), we intentionally do
// NOT re-include LinearAlgebra.h here. Callers must always reach Einsum.h
// through LinearAlgebra.h (or through ATen.h, which includes it).
#include "aten/src/ATen/OpsApi.h"
#include "aten/src/ATen/native/HostFallback.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "aten/src/ATen/native/cpu/ReduceOps.h"
#include "aten/src/ATen/native/cpu/MathOps.h"
#include "aten/src/ATen/native/cpu/ShapeOps.h"

#include <algorithm>
#include <map>
#include <numeric>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace at {
namespace native {
namespace einsum_full {

// We use `char` labels for user-provided subscripts (a-zA-Z) and an internal
// "extended" alphabet of wider integers to represent expanded ellipsis dims.
// Strategy: convert each operand's subscript string into a std::vector<int>
// where user labels map to their char value (>0) and ellipsis dims map to
// negative sentinels (-1, -2, ...) that are unique per logical ellipsis
// position (so each ellipsis axis becomes its own label, shared across the
// equation in left-to-right aligned broadcast order).
//
// This lets the rest of the algorithm treat ellipsis axes identically to
// regular labels (same permute / reshape / bmm machinery).

using Label = int;

struct Parsed {
    std::vector<std::vector<Label>> inputs;   // per-operand label lists
    std::vector<Label>              output;   // output label list
    std::unordered_map<Label, int64_t> sizes; // label -> dim size
};

// Parse "ab,bc->ac" style (with optional ellipsis). `shapes` is needed to
// resolve how many axes each `...` covers on each operand.
inline Parsed parse(const std::string& eq_in,
                    const std::vector<std::vector<int64_t>>& shapes) {
    // Strip whitespace.
    std::string eq;
    eq.reserve(eq_in.size());
    for (char c : eq_in) if (c != ' ' && c != '\t') eq.push_back(c);

    // Split lhs / rhs on "->".
    std::string lhs, rhs;
    bool has_arrow = false;
    auto arrow = eq.find("->");
    if (arrow != std::string::npos) {
        lhs = eq.substr(0, arrow);
        rhs = eq.substr(arrow + 2);
        has_arrow = true;
    } else {
        lhs = eq;
    }

    // Split lhs on "," into operand subscripts (raw strings, still contain "...").
    std::vector<std::string> raw_ops;
    {
        std::string cur;
        for (char c : lhs) {
            if (c == ',') { raw_ops.push_back(cur); cur.clear(); }
            else cur.push_back(c);
        }
        raw_ops.push_back(cur);
    }
    PT_CHECK_MSG(raw_ops.size() == shapes.size(),
        "einsum: number of subscripts (", raw_ops.size(),
        ") does not match number of operands (", shapes.size(), ")");

    // Determine ellipsis width: max axes covered by "..." across operands.
    int64_t ell_width = 0;
    std::vector<int> ell_count_per_op(raw_ops.size(), 0);
    std::vector<int> named_count_per_op(raw_ops.size(), 0);
    for (size_t i = 0; i < raw_ops.size(); ++i) {
        int named = 0;
        int dots = 0;
        for (size_t p = 0; p < raw_ops[i].size(); ) {
            if (p + 2 < raw_ops[i].size() && raw_ops[i].compare(p, 3, "...") == 0) {
                dots++;
                p += 3;
            } else {
                named++;
                p += 1;
            }
        }
        PT_CHECK_MSG(dots <= 1, "einsum: operand ", i, " has more than one ellipsis");
        ell_count_per_op[i] = dots;
        named_count_per_op[i] = named;
        int64_t rank = (int64_t)shapes[i].size();
        if (dots == 1) {
            int64_t cover = rank - named;
            PT_CHECK_MSG(cover >= 0,
                "einsum: operand ", i, " rank ", rank,
                " too small for subscript with ", named, " named axes");
            ell_width = std::max(ell_width, cover);
        } else {
            PT_CHECK_MSG((int64_t)named == rank,
                "einsum: operand ", i, " subscript has ", named,
                " labels but tensor has rank ", rank);
        }
    }

    // Assign sentinel labels -1, -2, ... for ellipsis axes (right-aligned),
    // i.e. last ellipsis axis = -1, second-to-last = -2, etc.
    // All operands share these sentinels for broadcast matching.
    auto ellipsis_label = [&](int64_t idx_from_right) -> Label {
        return -(Label)(idx_from_right + 1); // idx 0 -> -1, idx 1 -> -2, ...
    };

    Parsed out;
    out.inputs.resize(raw_ops.size());

    // Build per-operand label lists and register sizes.
    for (size_t i = 0; i < raw_ops.size(); ++i) {
        int64_t rank = (int64_t)shapes[i].size();
        int64_t cover = (ell_count_per_op[i] == 1)
                        ? (rank - named_count_per_op[i]) : 0;

        std::vector<Label>& labs = out.inputs[i];
        labs.reserve(rank);

        // Walk raw_ops[i] and expand ellipsis into `ell_width` sentinel labels.
        // Leading ellipsis axes align to the RIGHT side of ell_width window,
        // so if cover < ell_width, the operand broadcasts over the leftmost
        // (ell_width - cover) ellipsis positions. We skip those (they don't
        // exist in this operand).
        size_t p = 0;
        int axis = 0;
        while (p < raw_ops[i].size()) {
            if (p + 2 < raw_ops[i].size() && raw_ops[i].compare(p, 3, "...") == 0) {
                // Expand `cover` ellipsis axes using rightmost sentinels.
                for (int64_t k = 0; k < cover; ++k) {
                    int64_t idx_from_right = cover - 1 - k;
                    labs.push_back(ellipsis_label(idx_from_right));
                    axis++;
                }
                p += 3;
            } else {
                Label L = (Label)(unsigned char)raw_ops[i][p];
                labs.push_back(L);
                axis++;
                p += 1;
            }
        }
        PT_CHECK_MSG((int64_t)labs.size() == rank,
            "einsum: operand ", i, " label count != rank after expansion");

        // Register sizes, check consistency.
        for (int64_t d = 0; d < rank; ++d) {
            Label L = labs[d];
            int64_t sz = shapes[i][d];
            auto it = out.sizes.find(L);
            if (it == out.sizes.end()) {
                out.sizes[L] = sz;
            } else {
                // Broadcasting: allow size-1 to match any size (like PyTorch).
                if (it->second == 1)      it->second = sz;
                else if (sz == 1)         { /* ok */ }
                else PT_CHECK_MSG(it->second == sz,
                    "einsum: size mismatch for label (dim size ",
                    it->second, " vs ", sz, ")");
            }
        }
    }

    // Output labels.
    if (has_arrow) {
        // Parse rhs.
        int rhs_dots = 0, rhs_named = 0;
        for (size_t p = 0; p < rhs.size(); ) {
            if (p + 2 < rhs.size() && rhs.compare(p, 3, "...") == 0) {
                rhs_dots++;
                p += 3;
            } else {
                rhs_named++;
                p += 1;
            }
        }
        PT_CHECK_MSG(rhs_dots <= 1, "einsum: output has more than one ellipsis");

        size_t p = 0;
        while (p < rhs.size()) {
            if (p + 2 < rhs.size() && rhs.compare(p, 3, "...") == 0) {
                for (int64_t k = 0; k < ell_width; ++k) {
                    int64_t idx_from_right = ell_width - 1 - k;
                    out.output.push_back(ellipsis_label(idx_from_right));
                }
                p += 3;
            } else {
                out.output.push_back((Label)(unsigned char)rhs[p]);
                p += 1;
            }
        }
    } else {
        // Implicit output: ellipsis axes first (left-to-right), then named
        // labels appearing exactly once across all inputs, in alphabetic order.
        for (int64_t k = 0; k < ell_width; ++k) {
            out.output.push_back(ellipsis_label(ell_width - 1 - k));
        }
        // A02 fix: count EVERY occurrence, including repeats inside one operand (PyTorch/numpy
        // rule: implicit output = labels appearing exactly once in the whole equation). Counting
        // once per operand made einsum("ii", A) return the diagonal instead of the trace.
        std::map<Label, int> count; // sorted by label value -> alphabetic
        for (const auto& labs : out.inputs) {
            for (Label L : labs) {
                if (L < 0) continue; // ellipsis handled above
                count[L]++;
            }
        }
        for (auto& kv : count) {
            if (kv.second == 1) out.output.push_back(kv.first);
        }
    }

    return out;
}
PT_OPS_API Tensor collapse_diagonals(Tensor t, std::vector<Label>& labs);
PT_OPS_API Tensor sum_out_labels(Tensor t, std::vector<Label>& labs,
                             const std::unordered_set<Label>& to_sum);
PT_OPS_API Tensor broadcast_add_labels(Tensor t, std::vector<Label>& labs,
                                   const std::vector<Label>& missing,
                                   const std::unordered_map<Label, int64_t>& sizes);
PT_OPS_API std::pair<Tensor, std::vector<Label>> pair_contract(
        Tensor A, std::vector<Label> lA,
        Tensor B, std::vector<Label> lB,
        const std::unordered_set<Label>& keep_labels,
        const std::unordered_map<Label, int64_t>& sizes);

} // namespace einsum_full
PT_OPS_API Tensor einsum_impl(const std::string& equation,
                          const std::vector<Tensor>& operands);

} // namespace native
PT_OPS_API Tensor einsum(const std::string& equation,
                     const std::vector<Tensor>& operands);

} // namespace at

#if !defined(PT_PREBUILT_OPS)
#include "aten/src/ATen/native/cpu/Einsum-inl.h"
#endif
