#pragma once

// Function bodies of Einsum.h. Compiled once into the library (PT_PREBUILT_OPS), or included by
// that header in header-only builds.

#include "aten/src/ATen/native/cpu/Einsum.h"
#include "aten/src/ATen/native/cpu/LinearAlgebra.h"

namespace at {
namespace native {
namespace einsum_full {

// Given a tensor `t` with labels `labs` (may contain repeats -> diagonal),
// produce a tensor whose label list has no duplicates. Repeated labels are
// collapsed by taking the diagonal over those axes.
PT_OPS_API Tensor collapse_diagonals(Tensor t, std::vector<Label>& labs) {
    while (true) {
        // Find first duplicate.
        int dup_first = -1, dup_second = -1;
        for (size_t i = 0; i < labs.size() && dup_first < 0; ++i) {
            for (size_t j = i + 1; j < labs.size(); ++j) {
                if (labs[i] == labs[j]) { dup_first = (int)i; dup_second = (int)j; break; }
            }
        }
        if (dup_first < 0) break;

        // Take diagonal over (dup_first, dup_second).
        // Implementation: permute so these two dims come last, reshape to
        // (rest..., N, N), then gather diagonal.
        int64_t rank = (int64_t)labs.size();
        PT_CHECK_MSG(t.size(dup_first) == t.size(dup_second),
            "einsum: repeated label requires equal axis sizes");

        std::vector<int64_t> perm;
        std::vector<Label> new_labs;
        for (int64_t d = 0; d < rank; ++d) {
            if (d != dup_first && d != dup_second) {
                perm.push_back(d);
                new_labs.push_back(labs[d]);
            }
        }
        perm.push_back(dup_first);
        perm.push_back(dup_second);

        Tensor p = permute(t, perm).contiguous();
        // shape now: [rest..., N, N]
        int64_t N = p.size(rank - 1);
        int64_t rest = 1;
        for (int64_t d = 0; d < rank - 2; ++d) rest *= p.size(d);

        // Extract diagonal: result shape [rest..., N]
        // Simple loop (correctness over speed; rarely used path).
        std::vector<int64_t> out_shape;
        for (int64_t d = 0; d < rank - 2; ++d) out_shape.push_back(p.size(d));
        out_shape.push_back(N);
        Tensor diag_t = at::empty(out_shape, TensorOptions().dtype(p.dtype()).device(p.device()));

        PT_DISPATCH_FLOATING_TYPES(p.dtype(), "einsum_diag", [&] {
            const scalar_t* src = p.data_ptr<scalar_t>();
            scalar_t* dst = diag_t.mutable_data_ptr<scalar_t>();
            for (int64_t r = 0; r < rest; ++r) {
                for (int64_t i = 0; i < N; ++i) {
                    dst[r * N + i] = src[r * N * N + i * N + i];
                }
            }
        });

        new_labs.push_back(labs[dup_first]);
        t = diag_t;
        labs = new_labs;
    }
    return t;
}

// Sum out labels in `to_sum` from `t` whose labels are `labs`. Returns the
// reduced tensor and updates `labs` in-place.
PT_OPS_API Tensor sum_out_labels(Tensor t, std::vector<Label>& labs,
                             const std::unordered_set<Label>& to_sum) {
    // Collect dims to sum (from HIGHEST index to lowest so removal is stable).
    std::vector<int64_t> dims;
    for (int64_t d = (int64_t)labs.size() - 1; d >= 0; --d) {
        if (to_sum.count(labs[d])) dims.push_back(d);
    }
    if (dims.empty()) return t;

    Tensor cur = t;
    std::vector<Label> new_labs = labs;
    for (int64_t d : dims) {
        cur = at::native::sum(cur, d, /*keepdim=*/false);
        new_labs.erase(new_labs.begin() + d);
    }
    labs = new_labs;
    return cur;
}

// Broadcast `t` with labels `labs` to also include `missing` labels (size
// known via `sizes`), by inserting unsqueeze(1) then expand. The new labels
// are appended at the end.
PT_OPS_API Tensor broadcast_add_labels(Tensor t, std::vector<Label>& labs,
                                   const std::vector<Label>& missing,
                                   const std::unordered_map<Label, int64_t>& sizes) {
    for (Label L : missing) {
        // Unsqueeze at end.
        t = unsqueeze(t, (int64_t)labs.size());
        labs.push_back(L);
    }
    // Build target shape.
    std::vector<int64_t> target;
    for (Label L : labs) target.push_back(sizes.at(L));
    t = expand(t, target).contiguous();
    return t;
}

// Pair-contract two tensors with their label lists. Returns (result, result_labels).
// `output_labels_set` tells us which labels must survive (free), the rest of
// shared labels can be summed.
PT_OPS_API std::pair<Tensor, std::vector<Label>> pair_contract(
        Tensor A, std::vector<Label> lA,
        Tensor B, std::vector<Label> lB,
        const std::unordered_set<Label>& keep_labels,
        const std::unordered_map<Label, int64_t>& sizes) {

    // Classify labels.
    std::unordered_set<Label> setA(lA.begin(), lA.end());
    std::unordered_set<Label> setB(lB.begin(), lB.end());

    std::vector<Label> batch_labels;   // in both, in keep
    std::vector<Label> sum_labels;     // in both, not in keep
    std::vector<Label> freeA;          // only in A
    std::vector<Label> freeB;          // only in B

    for (Label L : lA) {
        if (setB.count(L)) {
            if (keep_labels.count(L)) {
                if (std::find(batch_labels.begin(), batch_labels.end(), L) == batch_labels.end())
                    batch_labels.push_back(L);
            } else {
                if (std::find(sum_labels.begin(), sum_labels.end(), L) == sum_labels.end())
                    sum_labels.push_back(L);
            }
        } else {
            freeA.push_back(L);
        }
    }
    for (Label L : lB) {
        if (!setA.count(L)) freeB.push_back(L);
    }

    // Permute A to [batch..., freeA..., sum...].
    auto make_perm = [](const std::vector<Label>& src,
                        const std::vector<std::vector<Label>*>& order) {
        std::vector<int64_t> perm;
        for (auto* grp : order) {
            for (Label L : *grp) {
                auto it = std::find(src.begin(), src.end(), L);
                if (it != src.end()) perm.push_back((int64_t)(it - src.begin()));
            }
        }
        return perm;
    };

    std::vector<Label> freeA_m = freeA, freeB_m = freeB;
    std::vector<Label> batch_m = batch_labels, sum_m = sum_labels;

    auto permA = make_perm(lA, {&batch_m, &freeA_m, &sum_m});
    auto permB = make_perm(lB, {&batch_m, &sum_m, &freeB_m});

    Tensor Ap = permute(A, permA).contiguous();
    Tensor Bp = permute(B, permB).contiguous();

    int64_t bnum = 1;
    for (Label L : batch_m) bnum *= sizes.at(L);
    int64_t fa = 1;
    for (Label L : freeA_m) fa *= sizes.at(L);
    int64_t fb = 1;
    for (Label L : freeB_m) fb *= sizes.at(L);
    int64_t sn = 1;
    for (Label L : sum_m)  sn *= sizes.at(L);

    // Broadcast: if any batch label actually had size 1 in one operand but
    // >1 in the other, permute+contiguous already placed it at the correct
    // position. We still need to expand along batch axis so shapes match
    // before reshape-to-3D.
    // Build expected batched shape.
    std::vector<int64_t> Ap_target, Bp_target;
    for (Label L : batch_m) { Ap_target.push_back(sizes.at(L)); Bp_target.push_back(sizes.at(L)); }
    for (Label L : freeA_m) Ap_target.push_back(sizes.at(L));
    for (Label L : sum_m)   Ap_target.push_back(sizes.at(L));
    for (Label L : sum_m)   Bp_target.push_back(sizes.at(L));
    for (Label L : freeB_m) Bp_target.push_back(sizes.at(L));
    if (Ap.sizes().vec() != Ap_target) Ap = expand(Ap, Ap_target).contiguous();
    if (Bp.sizes().vec() != Bp_target) Bp = expand(Bp, Bp_target).contiguous();

    Tensor A3 = Ap.reshape({bnum, fa, sn});
    Tensor B3 = Bp.reshape({bnum, sn, fb});

    Tensor C3 = bmm(A3, B3); // (bnum, fa, fb)

    // Reshape to [batch_dims..., freeA_dims..., freeB_dims...].
    std::vector<int64_t> out_shape;
    std::vector<Label> out_labels;
    for (Label L : batch_m) { out_shape.push_back(sizes.at(L)); out_labels.push_back(L); }
    for (Label L : freeA_m) { out_shape.push_back(sizes.at(L)); out_labels.push_back(L); }
    for (Label L : freeB_m) { out_shape.push_back(sizes.at(L)); out_labels.push_back(L); }
    if (out_shape.empty()) out_shape.push_back(1); // scalar-ish guard

    Tensor C = C3.reshape(out_shape);
    return {C, out_labels};
}
} // namespace einsum_full

// ============================================================================
// Public entry point.
// ============================================================================

PT_OPS_API Tensor einsum_impl(const std::string& equation,
                          const std::vector<Tensor>& operands) {
    using namespace einsum_full;
    PT_CHECK_MSG(!operands.empty(), "einsum: requires at least one operand");
    // A02: operands are combined through one scalar_t in bmm/mm (a narrower operand was read
    // past its buffer). PyTorch requires one dtype for all einsum operands.
    for (size_t k = 1; k < operands.size(); ++k) {
        PT_CHECK_MSG(operands[k].dtype() == operands[0].dtype(),
            "einsum: expected scalar type ", c10::toString(operands[0].dtype()),
            " but found ", c10::toString(operands[k].dtype()));
    }

    // Gather shapes.
    std::vector<std::vector<int64_t>> shapes;
    shapes.reserve(operands.size());
    for (const auto& t : operands) shapes.push_back(t.sizes().vec());

    Parsed p = parse(equation, shapes);

    // Step 1: for each operand, collapse repeated labels via diagonal.
    std::vector<Tensor> tensors = operands;
    std::vector<std::vector<Label>> tlabs = p.inputs;
    for (size_t i = 0; i < tensors.size(); ++i) {
        tensors[i] = collapse_diagonals(tensors[i], tlabs[i]);
        // Sizes table may need refresh after diagonal collapse (unchanged sizes).
        for (size_t d = 0; d < tlabs[i].size(); ++d) {
            p.sizes[tlabs[i][d]] = tensors[i].size(d);
        }
    }

    // Step 2: for each operand, sum out labels that appear ONLY in that
    // operand and NOT in the output. This shrinks tensors cheaply before
    // combining.
    std::unordered_set<Label> output_set(p.output.begin(), p.output.end());
    // Count label occurrences across all operands.
    std::unordered_map<Label, int> label_op_count;
    for (const auto& labs : tlabs) {
        std::unordered_set<Label> seen;
        for (Label L : labs) if (seen.insert(L).second) label_op_count[L]++;
    }
    for (size_t i = 0; i < tensors.size(); ++i) {
        std::unordered_set<Label> to_sum;
        for (Label L : tlabs[i]) {
            if (!output_set.count(L) && label_op_count[L] == 1)
                to_sum.insert(L);
        }
        if (!to_sum.empty()) {
            tensors[i] = sum_out_labels(tensors[i], tlabs[i], to_sum);
            // Rebuild op counts (these labels disappeared entirely).
            for (Label L : to_sum) label_op_count.erase(L);
        }
    }

    // Step 3: iteratively pair-contract. Greedy: pick the pair with the most
    // shared labels (not strictly optimal but fine for <= ~8 operands).
    while (tensors.size() > 1) {
        size_t best_i = 0, best_j = 1;
        int best_shared = -1;
        for (size_t i = 0; i < tensors.size(); ++i) {
            std::unordered_set<Label> si(tlabs[i].begin(), tlabs[i].end());
            for (size_t j = i + 1; j < tensors.size(); ++j) {
                int shared = 0;
                std::unordered_set<Label> seen;
                for (Label L : tlabs[j])
                    if (si.count(L) && seen.insert(L).second) shared++;
                if (shared > best_shared) {
                    best_shared = shared; best_i = i; best_j = j;
                }
            }
        }

        // For the contraction, "keep" labels are: output labels, plus any
        // label that still appears in OTHER remaining operands (not just the
        // pair we're contracting). Otherwise we'd wrongly sum them now.
        std::unordered_set<Label> keep = output_set;
        for (size_t k = 0; k < tensors.size(); ++k) {
            if (k == best_i || k == best_j) continue;
            for (Label L : tlabs[k]) keep.insert(L);
        }

        auto [C, clabs] = pair_contract(
            tensors[best_i], tlabs[best_i],
            tensors[best_j], tlabs[best_j],
            keep, p.sizes);

        // Remove the two, append result.
        // Remove j first (higher index) to keep i valid.
        tensors.erase(tensors.begin() + best_j);
        tlabs.erase(tlabs.begin() + best_j);
        tensors.erase(tensors.begin() + best_i);
        tlabs.erase(tlabs.begin() + best_i);
        tensors.push_back(C);
        tlabs.push_back(clabs);

        // Refresh op counts.
        label_op_count.clear();
        for (const auto& labs : tlabs) {
            std::unordered_set<Label> seen;
            for (Label L : labs) if (seen.insert(L).second) label_op_count[L]++;
        }
    }

    // Step 4: final tensor — sum out any remaining non-output labels, then
    // permute to output order (broadcasting missing output labels if any).
    Tensor R = tensors[0];
    std::vector<Label> rlabs = tlabs[0];

    std::unordered_set<Label> to_sum;
    for (Label L : rlabs) if (!output_set.count(L)) to_sum.insert(L);
    if (!to_sum.empty()) R = sum_out_labels(R, rlabs, to_sum);

    // Broadcast any output labels not yet present (e.g. "i,j->ij" done in a
    // way that left some free label orphan).
    std::vector<Label> missing;
    std::unordered_set<Label> rset(rlabs.begin(), rlabs.end());
    for (Label L : p.output) if (!rset.count(L)) missing.push_back(L);
    if (!missing.empty()) R = broadcast_add_labels(R, rlabs, missing, p.sizes);

    // Permute to output order.
    if (rlabs != p.output) {
        std::vector<int64_t> perm;
        perm.reserve(p.output.size());
        for (Label L : p.output) {
            auto it = std::find(rlabs.begin(), rlabs.end(), L);
            PT_CHECK_MSG(it != rlabs.end(), "einsum: internal label mismatch");
            perm.push_back((int64_t)(it - rlabs.begin()));
        }
        R = permute(R, perm).contiguous();
    }

    // Scalar output: if output label list is empty, ensure rank-0 tensor.
    if (p.output.empty() && R.dim() > 0 && R.numel() == 1) {
        R = R.reshape({});
    }

    return R;
}
} // namespace native

// Top-level at::einsum (matches PyTorch API).
PT_OPS_API Tensor einsum(const std::string& equation,
                     const std::vector<Tensor>& operands) {
    PT_HOST_FALLBACK(einsum, equation, operands);
    return at::native::einsum_impl(equation, operands);
}
} // namespace at
