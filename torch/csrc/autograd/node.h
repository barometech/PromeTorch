#pragma once

#include "torch/csrc/autograd/edge.h"
#include "torch/csrc/autograd/grad_mode.h"
#include "aten/src/ATen/core/Tensor.h"
#include "torch/csrc/autograd/autograd_meta.h"
#include <vector>
#include <memory>
#include <string>
#include <atomic>
#include <functional>
#include <mutex>
#include <iostream>
#include <algorithm>
#include <cassert>
#include <cstdint>

namespace torch {
namespace autograd {

using at::Tensor;
using variable_list = std::vector<Tensor>;
using edge_list = std::vector<Edge>;

// ============================================================================
// SmallEdgeList - Inline storage for edges (avoids heap allocation)
// ============================================================================
// Most autograd nodes have 1-3 input edges (unary ops: 1, binary ops: 2,
// ternary: 3). This stores up to N edges inline without malloc.
// Falls back to heap vector only for rare cases with > N edges.
// On Elbrus E2K, each avoided malloc saves a syscall + VLIW pipeline stall.

template<size_t InlineCapacity = 4>
class SmallEdgeList {
    Edge inline_storage_[InlineCapacity];
    uint8_t size_ = 0;
    uint8_t using_heap_ = 0;  // 0 = inline, 1 = heap
    std::vector<Edge>* heap_ = nullptr;

public:
    SmallEdgeList() = default;

    ~SmallEdgeList() {
        if (using_heap_ && heap_) {
            delete heap_;
        }
    }

    // Move constructor
    SmallEdgeList(SmallEdgeList&& other) noexcept
        : size_(other.size_), using_heap_(other.using_heap_) {
        if (using_heap_) {
            heap_ = other.heap_;
            other.heap_ = nullptr;
            other.using_heap_ = 0;
            other.size_ = 0;
        } else {
            for (uint8_t i = 0; i < size_; ++i) {
                inline_storage_[i] = std::move(other.inline_storage_[i]);
            }
            other.size_ = 0;
        }
    }

    // Move assignment
    SmallEdgeList& operator=(SmallEdgeList&& other) noexcept {
        if (this != &other) {
            clear();
            size_ = other.size_;
            using_heap_ = other.using_heap_;
            if (using_heap_) {
                heap_ = other.heap_;
                other.heap_ = nullptr;
                other.using_heap_ = 0;
                other.size_ = 0;
            } else {
                for (uint8_t i = 0; i < size_; ++i) {
                    inline_storage_[i] = std::move(other.inline_storage_[i]);
                }
                other.size_ = 0;
            }
        }
        return *this;
    }

    // No copy (edges contain shared_ptr, copying is expensive)
    SmallEdgeList(const SmallEdgeList&) = delete;
    SmallEdgeList& operator=(const SmallEdgeList&) = delete;

    size_t size() const { return using_heap_ ? heap_->size() : size_; }
    bool empty() const { return size() == 0; }

    void push_back(Edge edge) {
        if (using_heap_) {
            heap_->push_back(std::move(edge));
        } else if (size_ < InlineCapacity) {
            inline_storage_[size_++] = std::move(edge);
        } else {
            // Spill to heap
            heap_ = new std::vector<Edge>();
            heap_->reserve(size_ + 4);
            for (uint8_t i = 0; i < size_; ++i) {
                heap_->push_back(std::move(inline_storage_[i]));
            }
            heap_->push_back(std::move(edge));
            using_heap_ = 1;
        }
    }

    template<typename... Args>
    void emplace_back(Args&&... args) {
        push_back(Edge(std::forward<Args>(args)...));
    }

    const Edge& operator[](size_t i) const {
        return using_heap_ ? (*heap_)[i] : inline_storage_[i];
    }

    Edge& operator[](size_t i) {
        return using_heap_ ? (*heap_)[i] : inline_storage_[i];
    }

    const Edge& at(size_t i) const {
        if (i >= size()) throw std::out_of_range("SmallEdgeList::at");
        return (*this)[i];
    }

    Edge& at(size_t i) {
        if (i >= size()) throw std::out_of_range("SmallEdgeList::at");
        return (*this)[i];
    }

    void resize(size_t n) {
        if (using_heap_) {
            heap_->resize(n);
        } else if (n <= InlineCapacity) {
            // Clear edges beyond new size
            for (size_t i = n; i < size_; ++i) {
                inline_storage_[i] = Edge();
            }
            size_ = static_cast<uint8_t>(n);
        } else {
            // Spill to heap
            heap_ = new std::vector<Edge>(n);
            for (uint8_t i = 0; i < size_; ++i) {
                (*heap_)[i] = std::move(inline_storage_[i]);
            }
            using_heap_ = 1;
        }
    }

    void clear() {
        if (using_heap_) {
            delete heap_;
            heap_ = nullptr;
            using_heap_ = 0;
        } else {
            for (uint8_t i = 0; i < size_; ++i) {
                inline_storage_[i] = Edge();
            }
        }
        size_ = 0;
    }

    void reserve(size_t n) {
        if (n > InlineCapacity && !using_heap_) {
            // Pre-spill to heap if we know we'll need it
            heap_ = new std::vector<Edge>();
            heap_->reserve(n);
            for (uint8_t i = 0; i < size_; ++i) {
                heap_->push_back(std::move(inline_storage_[i]));
            }
            using_heap_ = 1;
        } else if (using_heap_) {
            heap_->reserve(n);
        }
    }

    // Iterator support (for range-based for loops)
    const Edge* begin() const { return using_heap_ ? heap_->data() : inline_storage_; }
    const Edge* end() const { return begin() + size(); }
    Edge* begin() { return using_heap_ ? heap_->data() : inline_storage_; }
    Edge* end() { return begin() + size(); }

    // Convert to edge_list (for compatibility with existing code)
    edge_list to_vector() const {
        edge_list result;
        result.reserve(size());
        for (size_t i = 0; i < size(); ++i) {
            result.push_back((*this)[i]);
        }
        return result;
    }
};

// ============================================================================
// SavedTensor - a tensor a node keeps for its backward
// ============================================================================
// Remembers the storage version at the time of saving. The engine compares the versions before
// apply(): an in-place write in between would silently give a wrong gradient, so it is an error.

inline uint32_t storage_version(const Tensor& t) {
    return t.defined() && t.storage().unsafeGetStorageImpl() ? t.storage().unsafeGetStorageImpl()->version() : 0;
}

class SavedTensor : public Tensor {
public:
    SavedTensor() = default;
    SavedTensor(const Tensor& t) : Tensor(t), version_(storage_version(t)) {}
    SavedTensor(Tensor&& t) : Tensor(std::move(t)), version_(storage_version(*this)) {}
    SavedTensor& operator=(const Tensor& t) { return *this = SavedTensor(t); }
    SavedTensor& operator=(Tensor&& t) { return *this = SavedTensor(std::move(t)); }
    bool modified() const { return defined() && storage_version(*this) != version_; }
private:
    uint32_t version_ = 0;
};

inline bool saved_modified(const SavedTensor& t) { return t.modified(); }
inline bool saved_modified(const std::vector<SavedTensor>& v) {
    return std::any_of(v.begin(), v.end(), [](const SavedTensor& t) { return t.modified(); });
}
inline void release_saved(SavedTensor& t) { t = SavedTensor(); }
template <typename T> bool saved_modified(const std::vector<T>&) { return false; }
template <typename T> void release_saved(std::vector<T>& v) { v.clear(); }

// Lists the SavedTensor members of a node.
#define PT_SAVED_TENSORS(...)                                                              \
    template <typename... Ts> static void pt_release_all(Ts&... t) { (::torch::autograd::release_saved(t), ...); } \
    template <typename... Ts> static bool pt_any_modified(const Ts&... t) { return (::torch::autograd::saved_modified(t) || ...); } \
    void release_saved_tensors() override { pt_release_all(__VA_ARGS__); }                 \
    bool saved_tensors_modified() const override { return pt_any_modified(__VA_ARGS__); }

// DEBUG: Global counters for tracking Node lifecycle
inline std::atomic<int64_t> g_nodes_created{0};
inline std::atomic<int64_t> g_nodes_destroyed{0};
inline std::atomic<int64_t> g_nodes_released{0};
inline std::atomic<int64_t> g_accum_grad_created{0};
inline std::atomic<int64_t> g_accum_grad_destroyed{0};

inline void print_node_stats() {
    std::cout << "[NODE STATS] created=" << g_nodes_created.load()
              << " destroyed=" << g_nodes_destroyed.load()
              << " released=" << g_nodes_released.load()
              << " alive=" << (g_nodes_created.load() - g_nodes_destroyed.load())
              << " | AccumGrad: created=" << g_accum_grad_created.load()
              << " destroyed=" << g_accum_grad_destroyed.load()
              << " alive=" << (g_accum_grad_created.load() - g_accum_grad_destroyed.load())
              << std::endl;
}

// ============================================================================
// Node - Base Class for Autograd Functions
// ============================================================================
// A Node represents an operation in the computational graph. During the
// forward pass, operations create Nodes that remember how to compute
// gradients. During backward, the Engine calls each Node's apply() method
// to compute gradients with respect to its inputs.
//
// PyTorch calls this "Function" but we use "Node" to be consistent with
// the computational graph terminology.

struct Node : std::enable_shared_from_this<Node> {
protected:
    // Edges to the next functions in the backward graph
    // Uses SmallEdgeList: stores up to 4 edges inline (no malloc).
    // Most ops have 1-3 edges (unary=1, binary=2), so this covers 99%+ cases.
    SmallEdgeList<4> next_edges_;

    // Unique sequence number for topological ordering
    uint64_t sequence_nr_;

    // Static counter for sequence numbers
    static std::atomic<uint64_t> sequence_nr_counter_;

    // Mutex for thread-safe operations
    mutable std::mutex mutex_;

public:
    // ========================================================================
    // Graph traversal state (stored IN node, not in unordered_map)
    // Eliminates hash table overhead during backward pass.
    // The state belongs to the GraphTask whose id is in graph_task_id_
    // (0 = no running backward owns it). A nested backward on the same thread
    // (e.g. gradient checkpointing) that reaches a node owned by the enclosing
    // task stashes the enclosing state and restores it when it finishes.
    // ========================================================================
    int dependency_count_ = 0;           // how many times this node needs input
    variable_list accumulated_grad_;     // accumulated gradients from multiple paths
    bool visited_ = false;               // owned by a running GraphTask
    uint64_t graph_task_id_ = 0;         // id of the GraphTask that owns this state
    bool needed_ = true;                 // grad(): node lies on a path to a requested input
    bool exec_needed_ = true;            // grad(): apply() must run (a child is needed)
    bool capture_target_ = false;        // grad(): a requested gradient is read at this node
    uint8_t dfs_state_ = 0;              // grad(): pruning DFS bookkeeping

    // release() was called (retain_graph=false backward or clear_autograd_graph):
    // saved tensors and next edges are gone, the node must not run again.
    bool released_ = false;

    struct StashedTraversalState {
        uint64_t graph_task_id;
        int dependency_count;
        variable_list accumulated_grad;
        bool visited, needed, exec_needed, capture_target;
        uint8_t dfs_state;
    };
    std::vector<StashedTraversalState> traversal_stash_;

    // Hooks registered on a NON-leaf tensor whose grad_fn is this node
    // (torch::autograd::register_hook / retain_grad). Keyed by the node input
    // slot == the tensor's output_nr. Run before apply(), in registration order.
    using TensorPreHookFn = std::function<Tensor(const Tensor&)>;
    std::vector<std::pair<uint32_t, std::shared_ptr<TensorPreHookFn>>> tensor_pre_hooks_;
    std::vector<std::pair<uint32_t, std::weak_ptr<c10::TensorImpl>>> retain_grad_targets_;

    // Forward-creation stack for AnomalyMode diagnostics.
    // Populated by the op that constructs the node if AnomalyMode is enabled.
    // Empty when AnomalyMode is off (zero overhead).
    std::vector<std::string> anomaly_stack_;

    void reset_graph_state() {
        if (!traversal_stash_.empty()) {
            // Restore the state of the enclosing (outer) GraphTask.
            StashedTraversalState s = std::move(traversal_stash_.back());
            traversal_stash_.pop_back();
            graph_task_id_ = s.graph_task_id;
            dependency_count_ = s.dependency_count;
            accumulated_grad_ = std::move(s.accumulated_grad);
            visited_ = s.visited;
            needed_ = s.needed;
            exec_needed_ = s.exec_needed;
            capture_target_ = s.capture_target;
            dfs_state_ = s.dfs_state;
            return;
        }
        dependency_count_ = 0;
        accumulated_grad_.clear();
        visited_ = false;
        graph_task_id_ = 0;
        needed_ = true;
        exec_needed_ = true;
        capture_target_ = false;
        dfs_state_ = 0;
    }

    // Take ownership of the traversal state for GraphTask `task_id`,
    // stashing the state of an enclosing task that still owns this node.
    void claim_graph_state(uint64_t task_id) {
        if (graph_task_id_ != 0 && graph_task_id_ != task_id) {
            traversal_stash_.push_back(StashedTraversalState{
                graph_task_id_, dependency_count_, std::move(accumulated_grad_),
                visited_, needed_, exec_needed_, capture_target_, dfs_state_});
        }
        graph_task_id_ = task_id;
        dependency_count_ = 0;
        accumulated_grad_.clear();
        visited_ = true;
        needed_ = true;
        exec_needed_ = true;
        capture_target_ = false;
        dfs_state_ = 0;
    }
    Node() : sequence_nr_(sequence_nr_counter_++) {
        g_nodes_created++;
    }

    virtual ~Node() {
        g_nodes_destroyed++;
    }

    // ========================================================================
    // Core Interface
    // ========================================================================

    // Compute gradients with respect to inputs given gradients of outputs
    // This is the main method that subclasses must implement
    virtual variable_list apply(variable_list&& grads) = 0;

    // Name of this node for debugging/visualization
    virtual std::string name() const {
        return "Node";
    }

    // ========================================================================
    // Edge Management
    // ========================================================================

    // Get the number of inputs this function had
    size_t num_inputs() const {
        return next_edges_.size();
    }

    // Get the number of outputs this function produces
    virtual size_t num_outputs() const {
        return 1;
    }

    // Double-backward (create_graph=true) contract of apply():
    //   kSupported    - the formula records a complete derivative graph for the
    //                   gradients it returns (written with dbl:: ops);
    //   kLinearInGrad - the returned gradients depend only on the incoming
    //                   gradients (no saved forward values), so a graph is needed
    //                   only when an incoming gradient carries one;
    //   kUnsupported  - (default) no complete derivative graph is built.
    // Under create_graph the engine attaches an error node to gradients whose
    // derivative graph would be missing/incomplete, so differentiating them
    // raises instead of silently returning a wrong second derivative.
    enum class DoubleBackward : uint8_t { kUnsupported = 0, kLinearInGrad = 1, kSupported = 2 };
    virtual DoubleBackward double_backward() const {
        return DoubleBackward::kUnsupported;
    }

    // Get next edge at index
    const Edge& next_edge(size_t index) const {
        return next_edges_.at(index);
    }

    Edge& next_edge(size_t index) {
        return next_edges_.at(index);
    }

    // Get all next edges (returns SmallEdgeList reference)
    const SmallEdgeList<4>& next_edges() const noexcept {
        return next_edges_;
    }

    SmallEdgeList<4>& next_edges() noexcept {
        return next_edges_;
    }

    // Add a next edge
    void add_next_edge(Edge edge) {
        next_edges_.push_back(std::move(edge));
    }

    // Release all resources (call after backward with retain_graph=false)
    // This breaks circular references and allows memory to be freed
    // Subclasses should override release_saved_tensors() to clear their saved tensors
    virtual void release() {
        g_nodes_released++;
        next_edges_.clear();
        release_saved_tensors();  // Also clear saved tensors
        released_ = true;         // a later backward through this node must fail loudly
    }

    // Override this in subclasses to release saved tensors
    virtual void release_saved_tensors() {
        // Default implementation does nothing
    }

    // True when a tensor saved by the forward was written in place since. See SavedTensor.
    virtual bool saved_tensors_modified() const { return false; }

    // Drop every reference a dead node still holds before it is parked in a
    // NodePool free list (called by PooledDeleter): edges, hooks (a hook may
    // capture tensors) and per-backward state. A parked node must not keep
    // other nodes or tensors alive until it is reused.
    void clear_for_pool() {
        next_edges_.clear();
        tensor_pre_hooks_.clear();
        retain_grad_targets_.clear();
        accumulated_grad_.clear();
        traversal_stash_.clear();
    }

    // Set next edge at index
    void set_next_edge(size_t index, Edge edge) {
        if (index >= next_edges_.size()) {
            next_edges_.resize(index + 1);
        }
        next_edges_[index] = std::move(edge);
    }

    // Add input metadata (creates edge from input tensor's grad_fn)
    void add_input_metadata(const Tensor& tensor);

    // Saved OUTPUT of this node (exp(x) for ExpBackward, ...). The output's
    // grad_fn is this node, so a node holding its own output strongly formed a
    // shared_ptr cycle node -> output -> AutogradMeta -> node: every graph
    // dropped without backward (or after retain_graph=true) leaked (audit A03).
    // Such outputs are saved as detached aliases (detail::saved_output_alias(),
    // same storage, no autograd meta) and read through saved_output(): with
    // grad mode on (create_graph) it re-attaches this node (weak_from_this) as
    // grad_fn of the alias, so double backward still differentiates through
    // the saved output. Defined in autograd.h (needs set_grad_fn).
    Tensor saved_output(const Tensor& alias, uint32_t output_nr = 0) const;

    // ========================================================================
    // Sequence Number
    // ========================================================================

    uint64_t sequence_nr() const noexcept {
        return sequence_nr_;
    }

    // Set sequence number (used by engine for ordering)
    void set_sequence_nr(uint64_t sequence_nr) {
        sequence_nr_ = sequence_nr;
    }

    // ========================================================================
    // Operator() - Convenience wrapper for apply()
    // ========================================================================

    variable_list operator()(variable_list&& inputs) {
        return apply(std::move(inputs));
    }

    // ========================================================================
    // Utility
    // ========================================================================

    // Check if this node should be executed (has valid next edges)
    bool should_compute_output(size_t output_idx) const {
        if (output_idx >= next_edges_.size()) {
            return false;
        }
        return next_edges_[output_idx].is_valid();
    }

    // Create an edge pointing to this node's output
    Edge make_edge(uint32_t output_nr = 0) {
        return Edge(shared_from_this(), output_nr);
    }
};

// Initialize static counter
inline std::atomic<uint64_t> Node::sequence_nr_counter_{0};

// ============================================================================
// AccumulateGrad - Accumulates gradients for leaf tensors
// ============================================================================
// This is a special Node that accumulates gradients into a leaf tensor's
// grad field. It's the terminal node in the backward graph for leaf
// variables that require gradients.

struct AccumulateGrad : public Node {
private:
    // Weak reference to the tensor we're accumulating gradients for
    // We use weak_ptr to avoid preventing the tensor from being freed
    std::weak_ptr<c10::TensorImpl> weak_impl_;

public:
    explicit AccumulateGrad(const Tensor& tensor)
        : weak_impl_(tensor.getIntrusivePtr()) {
        g_accum_grad_created++;
    }

    ~AccumulateGrad() {
        g_accum_grad_destroyed++;
    }

    variable_list apply(variable_list&& grads) override;

    std::string name() const override {
        return "AccumulateGrad";
    }

    size_t num_outputs() const override {
        return 0;  // AccumulateGrad doesn't produce outputs
    }

    // The accumulator of a leaf is shared by every graph that uses the leaf and
    // holds no saved state, so a finished backward must not mark it released.
    void release() override {
        g_nodes_released++;
    }

    // Returns no gradients; .grad accumulation is graph-recording under
    // create_graph (see AccumulateGrad::apply).
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

// ============================================================================
// Utility Functions
// ============================================================================

// Collect the next edges from a list of tensors
inline edge_list collect_next_edges(const variable_list& tensors) {
    edge_list edges;
    edges.reserve(tensors.size());

    for (const auto& tensor : tensors) {
        if (tensor.defined() && tensor.requires_grad()) {
            // Uses type tag (not dynamic_cast) to check for AutogradMetaImpl
            auto* meta = get_autograd_meta(tensor);
            if (meta && meta->grad_fn) {
                edges.emplace_back(meta->grad_fn, meta->output_nr_);
            } else {
                // Leaf tensor or base AutogradMeta - needs AccumulateGrad
                edges.emplace_back(nullptr, 0);
            }
        } else {
            edges.emplace_back(nullptr, 0);
        }
    }

    return edges;
}

// Check if any tensor in the list requires grad
inline bool any_requires_grad(const variable_list& tensors) {
    for (const auto& t : tensors) {
        if (t.defined() && t.requires_grad()) {
            return true;
        }
    }
    return false;
}

// Compute requires_grad for output based on inputs
// IMPORTANT: Returns false if GradMode is disabled!
inline bool compute_requires_grad(const variable_list& inputs) {
    if (!GradMode::is_enabled()) return false;
    return any_requires_grad(inputs);
}

inline bool compute_requires_grad(const Tensor& a) {
    if (!GradMode::is_enabled()) return false;
    return a.defined() && a.requires_grad();
}

inline bool compute_requires_grad(const Tensor& a, const Tensor& b) {
    if (!GradMode::is_enabled()) return false;
    return (a.defined() && a.requires_grad()) || (b.defined() && b.requires_grad());
}

} // namespace autograd
} // namespace torch
