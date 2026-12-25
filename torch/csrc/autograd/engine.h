#pragma once

#include "torch/csrc/autograd/node.h"
#include "torch/csrc/autograd/edge.h"
#include "torch/csrc/autograd/autograd_meta.h"
#include "torch/csrc/autograd/anomaly_mode.h"
#include "aten/src/ATen/core/Tensor.h"
#include "aten/src/ATen/core/TensorFactory.h"
#include "aten/src/ATen/native/cpu/hot_loops.h"
#include <algorithm>
#include <atomic>
#include <queue>
#include <string>
#include <vector>
#include <memory>
#include <functional>
#include <stdexcept>
#include <utility>
#include <mutex>

namespace torch {
namespace autograd {

using at::Tensor;

// ============================================================================
// GraphTask - Represents a single backward pass
// ============================================================================

struct GraphTask {
    std::vector<Edge> output_edges;
    variable_list output_grads;
    bool retain_graph = false;
    bool create_graph = false;

    // Unique id of this backward pass. Node traversal state is tagged with it
    // (Node::graph_task_id_), so a nested backward on the same thread
    // (gradient checkpointing) cannot clobber the state of the enclosing pass.
    uint64_t id = 0;

    // grad() mode: gradients are captured at the requested inputs instead of
    // being accumulated into leaf .grad; only nodes on a path to a requested
    // input are executed.
    bool capture_mode = false;
    struct Capture {
        Node* node;
        uint32_t input_nr;
        size_t out_index;
    };
    std::vector<Capture> captures;
    variable_list captured;

    // All nodes visited during this backward pass (for cleanup).
    // FIX (CUDA use-after-free): hold shared_ptr, not raw Node*. Node::release()
    // clears next_edges_ during the backward loop, which can drop the last
    // shared_ptr to a child node and free it; a raw pointer here would then
    // dangle when reset() touches it. Holding shared_ptr keeps nodes alive
    // until reset() clears the vector.
    std::vector<std::shared_ptr<Node>> all_nodes;

    void reset() {
        output_edges.clear();
        output_grads.clear();
        retain_graph = false;
        create_graph = false;
        // Reset graph state on all visited nodes (restores an enclosing task's
        // state for nodes shared with it). Reverse order is irrelevant for
        // correctness but keeps LIFO symmetry with claim_graph_state().
        for (auto it = all_nodes.rbegin(); it != all_nodes.rend(); ++it) {
            (*it)->reset_graph_state();
        }
        all_nodes.clear();
        captures.clear();
    }
};

// Resets the traversal state of every node touched by a GraphTask when the
// backward pass ends — normally OR by exception (throwing hook, AnomalyMode,
// out-of-memory, ...). Without it a failed backward leaves visited/dependency
// counts/partial gradients on the nodes and the next backward over the same
// graph silently computes nothing (audit A03, E07).
struct GraphTaskResetGuard {
    GraphTask& task;
    explicit GraphTaskResetGuard(GraphTask& t) : task(t) {}
    ~GraphTaskResetGuard() { task.reset(); }
    GraphTaskResetGuard(const GraphTaskResetGuard&) = delete;
    GraphTaskResetGuard& operator=(const GraphTaskResetGuard&) = delete;
};

// ============================================================================
// NodeTask - A node to be executed in the backward pass
// ============================================================================

struct NodeTask {
    std::shared_ptr<Node> fn;
    variable_list inputs;

    NodeTask(std::shared_ptr<Node> fn_, variable_list inputs_)
        : fn(std::move(fn_)), inputs(std::move(inputs_)) {}

    // For priority queue ordering (by sequence number)
    bool operator<(const NodeTask& other) const {
        // Higher sequence numbers should be processed first (reverse topo order)
        return fn->sequence_nr() < other.fn->sequence_nr();
    }
};

// ============================================================================
// DelayedErrorBackward - grad_fn of a gradient without a derivative graph
// ============================================================================
// Under create_graph=true a node whose backward formula does not record a
// complete derivative graph (Node::double_backward() != kSupported) used to
// return gradients that silently lacked (part of) their graph: the second
// derivative came out as zero or wrong without any error (audit A03, E06).
// The engine now attaches this node to such gradients; differentiating them
// raises. First-order results (the gradient values) are unaffected.
struct DelayedErrorBackward : public Node {
    std::string msg_;
    explicit DelayedErrorBackward(std::string msg) : msg_(std::move(msg)) {}
    variable_list apply(variable_list&&) override {
        throw std::runtime_error(msg_);
    }
    std::string name() const override { return "DelayedErrorBackward"; }
};

// grad_fn of the dense copy the engine makes of a non-contiguous incoming
// gradient under create_graph (identity backward, keeps the graph).
struct GradContiguousBackward : public Node {
    variable_list apply(variable_list&& grads) override {
        return {grads.empty() ? Tensor() : grads[0]};
    }
    std::string name() const override { return "GradContiguousBackward"; }
    DoubleBackward double_backward() const override { return DoubleBackward::kSupported; }
};

namespace detail {

// A tensor may be mutated in place by gradient accumulation only when nobody
// else can observe it: no other Tensor handle shares its TensorImpl and no
// other TensorImpl (view) shares its Storage. Backward formulas routinely
// forward the incoming gradient unchanged (AddBackward, CloneBackward, views),
// and user-provided grad_outputs are passed in by reference, so an in-place
// add into a shared tensor silently corrupts another gradient slot, another
// leaf's .grad or the caller's tensor (audit A03, E07).
inline bool exclusively_owned(const Tensor& t) {
    if (!t.defined()) return false;
    if (t.getIntrusivePtr().use_count() != 1) return false;
    return t.storage().use_count() == 1;
}

inline bool float_cpu_contiguous(const Tensor& t) {
    return t.is_cpu() && t.dtype() == c10::ScalarType::Float && t.is_contiguous();
}

inline std::string shape_str(const Tensor& t) {
    std::string s = "[";
    for (int64_t i = 0; i < t.dim(); ++i) {
        if (i) s += ", ";
        s += std::to_string(t.size(i));
    }
    return s + "]";
}

} // namespace detail

// ============================================================================
// Engine - The Backward Execution Engine
// ============================================================================
// The Engine is responsible for executing the backward pass. It traverses
// the computational graph in reverse topological order, calling each node's
// apply() method to compute gradients.
//
// The algorithm:
// 1. Count dependencies for all nodes reachable from outputs
// 2. Start with output nodes (grads provided by user)
// 3. Use a priority queue to process nodes in reverse topological order
// 4. For each node, call apply() and propagate gradients to next nodes
// 5. Accumulate gradients when multiple paths lead to the same node
//
// backward() mode (inputs empty): every reachable node runs, leaf gradients
// are accumulated into .grad by AccumulateGrad.
// grad() mode (inputs given): the gradient flowing into each requested input
// is captured and returned; only nodes lying on a path to a requested input
// run, AccumulateGrad nodes of the inputs are not executed, so no .grad is
// modified (PyTorch torch.autograd.grad contract).

class Engine {
public:
    static Engine& get_default_engine() {
        static Engine engine;
        return engine;
    }

    // Execute backward pass
    // outputs: tensors to differentiate
    // grad_outputs: gradients with respect to outputs
    // retain_graph: whether to retain computation graph for future backward
    // create_graph: whether to create graph of backward pass
    // inputs: when non-empty, capture and return d(roots)/d(inputs) instead of
    //         accumulating into .grad (undefined entry = input not reached)
    variable_list execute(
        const edge_list& roots,
        const variable_list& grad_outputs,
        bool retain_graph = false,
        bool create_graph = false,
        const edge_list& inputs = {}
    );

    // Simplified backward for a single tensor
    void backward(
        const Tensor& output,
        const Tensor& grad_output,
        bool retain_graph = false,
        bool create_graph = false
    );

    // Compute gradients for specific inputs
    variable_list grad(
        const variable_list& outputs,
        const variable_list& inputs,
        const variable_list& grad_outputs,
        bool retain_graph = false,
        bool create_graph = false,
        bool allow_unused = false
    );

    // True while the calling thread is inside an Engine::execute() that runs in
    // grad() (capture) mode. Reentrant nodes (gradient checkpointing) use it to
    // refuse grad(): their nested backward would write leaf .grad.
    static bool in_capture_mode() { return current_capture_depth() > 0; }

private:
    Engine() = default;

    static int& current_capture_depth() {
        static thread_local int depth = 0;
        return depth;
    }

    static uint64_t next_task_id() {
        static std::atomic<uint64_t> counter{1};
        return counter.fetch_add(1, std::memory_order_relaxed);
    }

    // FIX 1.2: removed cached_task_ member — data race on singleton.
    // Now thread_local in execute().

    // Engine — singleton (get_default_engine). execute() мутирует ПОЛЯ
    // самих Node (visited_/dependency_count_/accumulated_grad_), которые
    // живут на разделяемом графе, не на Engine. Два параллельных
    // loss.backward() из разных потоков → гонка на этих полях → silently
    // НЕВЕРНЫЕ градиенты (audit 2026-06-02 _critical_followup #A, без
    // симптома). Сериализуем backward: lock на входе execute(). Это не даёт
    // параллельный backward (как per-GraphTask state в PyTorch), но делает
    // конкурентный backward КОРРЕКТНЫМ. Для нас обучение single-thread на
    // процесс (multi-process через Local SGD) — сериализация безопасна.
    // Recursive: allows same-thread nested backward (e.g. gradient checkpointing
    // recomputes a block and backprops through it from inside the outer backward).
    // Cross-thread concurrent backward is still serialized.
    std::recursive_mutex execute_mutex_;

    // Count dependencies for all nodes
    void compute_dependencies(
        GraphTask& task,
        const edge_list& roots
    );

    // grad() mode: mark capture targets and prune nodes that do not lead to
    // any requested input.
    void init_capture(
        GraphTask& task,
        const edge_list& roots,
        const edge_list& inputs
    );

    // Validate inputs before execution
    void validate_inputs(
        const edge_list& roots,
        const variable_list& grad_outputs
    );

    // Execute a single node
    void execute_node(
        GraphTask& task,
        NodeTask& node_task,
        std::priority_queue<NodeTask>& ready_queue
    );

    // Accumulate gradient for a node
    void accumulate_grad(
        GraphTask& task,
        Node* node,
        size_t input_nr,
        Tensor grad
    );

    // create_graph=true: make gradients produced by a node without (complete)
    // double-backward support raise when differentiated.
    // incoming_edges: gradient edges of the node's incoming gradients that
    // carry a graph (the dependencies a kLinearInGrad node may have dropped).
    static void guard_double_backward(
        const Node& fn,
        variable_list& grads,
        const edge_list& incoming_edges
    );

    // Check if a node is ready to execute
    bool is_ready(GraphTask& task, Node* node);
};

// ============================================================================
// Implementation
// ============================================================================

inline void Engine::compute_dependencies(
    GraphTask& task,
    const edge_list& roots
) {
    // BFS using Node-internal state (no hash maps!)
    std::queue<Node*> queue;

    for (const auto& root : roots) {
        if (root.function) {
            Node* n = root.function.get();
            if (n->graph_task_id_ != task.id) {
                n->claim_graph_state(task.id);
                task.all_nodes.push_back(root.function);
                queue.push(n);
            }
        }
    }

    while (!queue.empty()) {
        Node* fn = queue.front();
        queue.pop();

        for (const auto& edge : fn->next_edges()) {
            if (edge.function) {
                Node* next = edge.function.get();
                if (next->graph_task_id_ != task.id) {
                    next->claim_graph_state(task.id);
                    task.all_nodes.push_back(edge.function);
                    queue.push(next);
                }
                next->dependency_count_++;
            }
        }
    }
}

inline void Engine::init_capture(
    GraphTask& task,
    const edge_list& roots,
    const edge_list& inputs
) {
    task.capture_mode = true;
    task.captured.assign(inputs.size(), Tensor());
    for (size_t k = 0; k < inputs.size(); ++k) {
        Node* fn = inputs[k].function.get();
        // Not reachable from the roots -> gradient stays undefined (unused input).
        if (!fn || fn->graph_task_id_ != task.id) continue;
        fn->capture_target_ = true;
        task.captures.push_back({fn, inputs[k].input_nr, k});
    }

    // Post-order DFS from the roots over the reachable DAG (dfs_state_ was
    // zeroed by claim_graph_state for every node of this task):
    //   needed_      = capture target OR some child is needed
    //   exec_needed_ = some child is needed (apply() has to run)
    std::vector<std::pair<Node*, size_t>> stack;
    for (const auto& root : roots) {
        Node* r = root.function.get();
        if (!r || r->dfs_state_ != 0) continue;
        r->dfs_state_ = 1;
        stack.emplace_back(r, 0);
        while (!stack.empty()) {
            Node* n = stack.back().first;
            size_t& i = stack.back().second;
            const auto& edges = n->next_edges();
            if (i < edges.size()) {
                Node* c = edges[i++].function.get();
                if (c && c->dfs_state_ == 0) {
                    c->dfs_state_ = 1;
                    stack.emplace_back(c, 0);
                }
                continue;
            }
            bool child_needed = false;
            for (const auto& e : edges) {
                if (e.function && e.function->needed_) { child_needed = true; break; }
            }
            n->exec_needed_ = child_needed;
            n->needed_ = child_needed || n->capture_target_;
            n->dfs_state_ = 2;
            stack.pop_back();
        }
    }
}

inline void Engine::validate_inputs(
    const edge_list& roots,
    const variable_list& grad_outputs
) {
    if (roots.size() != grad_outputs.size()) {
        throw std::runtime_error(
            "backward: Number of gradients doesn't match number of outputs"
        );
    }
}

inline void Engine::accumulate_grad(
    GraphTask& task,
    Node* node,
    size_t input_nr,
    Tensor grad
) {
    if (!grad.defined()) {
        return;
    }

    auto& grads = node->accumulated_grad_;
    if (grads.size() <= input_nr) {
        grads.resize(std::max(node->num_inputs(), input_nr + 1));
    }

    if (!grads[input_nr].defined()) {
        // First gradient — just move, no copy, no allocation
        grads[input_nr] = std::move(grad);
        return;
    }

    auto& existing = grads[input_nr];

    if (task.create_graph) {
        // Double backward: the sum must stay differentiable w.r.t. BOTH
        // contributions. Out-of-place graph-recording add (Tensor::add wires
        // TensorAddBackward); never hot::add_inplace here — an in-place add
        // keeps only the first contribution's derivative graph (audit A03, E06).
        EnableGradGuard enable;
        existing = existing.add(grad);
        return;
    }

    NoGradGuard no_grad;
    const int64_t n = existing.numel();
    if (n != grad.numel() || !existing.is_contiguous()) {
        // Shape-mismatched contributions (broadcast leftovers), or a stored
        // gradient that is a view: backward formulas return transposed views
        // (T/Transpose) and expand()ed views whose elements share one memory
        // location (SumDim/MeanDim/Expand). An in-place add into an expanded
        // view wrote several sums to the same location, e.g.
        // sum(x*d) + sum(sum(x,1)*c) gave a wrong x.grad (audit A03).
        // Out-of-place add() returns a dense tensor.
        existing = existing.add(grad);
        return;
    }
    if (detail::exclusively_owned(existing)) {
        // In-place accumulate using hot::add_inplace — bypasses Tensor dispatch.
        // Avoids: add_ -> operator overload -> type check -> allocate result.
        // On Elbrus E2K, each tensor allocation = malloc syscall.
        if (detail::float_cpu_contiguous(existing) && detail::float_cpu_contiguous(grad)) {
            // FIX Bug3: only float32 fast-path
            // FIX (CUDA): CPU-only raw-pointer path — device tensors must dispatch
            // to add_() (device pointers can't be dereferenced on host).
            at::native::hot::add_inplace(
                existing.mutable_data_ptr<float>(),
                grad.data_ptr<float>(), n);
        } else {
            existing.add_(grad);
        }
    } else if (detail::exclusively_owned(grad)) {
        // The stored gradient is shared (e.g. forwarded unchanged by the
        // producer, or the caller's grad_output) but the incoming one is not:
        // accumulate into the incoming buffer and keep that one.
        if (detail::float_cpu_contiguous(existing) && detail::float_cpu_contiguous(grad)) {
            at::native::hot::add_inplace(
                grad.mutable_data_ptr<float>(),
                existing.data_ptr<float>(), n);
            existing = std::move(grad);
        } else {
            existing = existing.add(grad);
        }
    } else {
        // Both are observable elsewhere: out-of-place.
        existing = existing.add(grad);
    }
}

inline bool Engine::is_ready(GraphTask& /*task*/, Node* node) {
    return node->dependency_count_ <= 0;
}

inline void Engine::guard_double_backward(
    const Node& fn,
    variable_list& grads,
    const edge_list& incoming_edges
) {
    const auto kind = fn.double_backward();
    if (kind == Node::DoubleBackward::kSupported) return;
    if (kind == Node::DoubleBackward::kLinearInGrad && incoming_edges.empty()) {
        // Depends only on the incoming gradients, which are constants here:
        // the derivative of the result is exactly zero, nothing is lost.
        return;
    }
    // The error node is wired to everything the lost derivative depends on
    // (the incoming gradients' graphs and, unless the formula is linear in the
    // gradient, the node's own forward inputs), so a later backward/grad()
    // that needs any of them reaches it and raises; grad() pruning would skip
    // an unwired error node and silently return zero (audit A03, E06).
    edge_list deps = incoming_edges;
    if (kind == Node::DoubleBackward::kUnsupported) {
        for (const auto& e : fn.next_edges()) {
            if (e.function) deps.push_back(e);
        }
    }
    for (auto& g : grads) {
        if (!g.defined()) continue;
        if (kind == Node::DoubleBackward::kLinearInGrad && g.requires_grad()) {
            continue;  // formula kept the incoming gradient's graph
        }
        Tensor alias = g.detach();
        auto err = std::make_shared<DelayedErrorBackward>(
            "double backward is not supported through " + fn.name() +
            ": this gradient was computed under create_graph=true by a backward "
            "formula that does not record its own derivative, so differentiating "
            "it again would silently give a wrong/zero result. Use "
            "create_graph=false, or build the function from ops with double-"
            "backward support (Node::double_backward() == kSupported).");
        for (const auto& e : deps) err->add_next_edge(e);
        std::shared_ptr<Node> err_node = err;
        set_grad_fn(alias, err_node);
        g = std::move(alias);
    }
}

inline void Engine::execute_node(
    GraphTask& task,
    NodeTask& node_task,
    std::priority_queue<NodeTask>& ready_queue
) {
    auto& fn = node_task.fn;

    if (fn->released_) {
        throw std::runtime_error(
            "Trying to backward through the graph a second time (or directly "
            "access saved tensors after they have already been freed). Saved "
            "intermediate values of the graph are freed when you call backward() "
            "or grad() with retain_graph=false. Specify retain_graph=true if you "
            "need to backward through the graph a second time. Node: " + fn->name());
    }

    variable_list& inputs = node_task.inputs;

    // Every node receives at least one gradient slot (possibly undefined): a
    // node whose incoming contributions were all undefined used to get an
    // EMPTY list and read grads[0] out of bounds.
    if (inputs.empty()) inputs.resize(1);

    // Backward formulas read gradients through raw data pointers as dense
    // row-major buffers (ReluBackward, FusedLinearBackward, activations,
    // conv/norm/loss nodes, ...). SumDim/MeanDim backward return expand()ed
    // stride-0 views and T/Transpose backward return transposed views, so the
    // next node used to read the wrong elements — and past the end of an
    // expanded buffer (audit A03: relu(x).sum(1) and Linear->sum(1) gave wrong
    // gradients). Densify every incoming gradient; free when already dense.
    for (auto& t : inputs) {
        if (!t.defined() || t.is_contiguous()) continue;
        Tensor dense;
        {
            NoGradGuard ng;
            dense = t.contiguous();
        }
        if (task.create_graph && t.requires_grad()) {
            std::shared_ptr<Node> id = std::make_shared<GradContiguousBackward>();
            id->add_next_edge(gradient_edge(t));
            set_grad_fn(dense, id);
        }
        t = std::move(dense);
    }

    // Hooks registered on non-leaf tensors (register_hook / retain_grad): they
    // see and may replace the gradient of the tensor produced by this node.
    if (!fn->tensor_pre_hooks_.empty()) {
        for (auto& slot_hook : fn->tensor_pre_hooks_) {
            const uint32_t slot = slot_hook.first;
            auto& hook = slot_hook.second;
            if (!hook || !*hook || slot >= inputs.size() || !inputs[slot].defined()) continue;
            Tensor replaced = (*hook)(inputs[slot]);
            if (replaced.defined()) inputs[slot] = std::move(replaced);
        }
    }
    if (!task.capture_mode && !fn->retain_grad_targets_.empty()) {
        for (auto& target : fn->retain_grad_targets_) {
            const uint32_t slot = target.first;
            auto impl = target.second.lock();
            if (!impl || slot >= inputs.size() || !inputs[slot].defined()) continue;
            auto* meta = impl->autograd_meta();
            if (!meta) continue;
            if (!meta->grad_) {
                if (task.create_graph) {
                    meta->grad_ = inputs[slot].getIntrusivePtr();
                } else {
                    NoGradGuard ng;
                    meta->grad_ = inputs[slot].clone().getIntrusivePtr();
                }
            } else {
                // Out-of-place, like PyTorch's retain_grad hook: after a
                // create_graph backward .grad is a graph tensor shared with
                // that backward's buffers and must not be mutated in place.
                Tensor existing(meta->grad_);
                if (task.create_graph) {
                    EnableGradGuard eg;
                    meta->grad_ = existing.add(inputs[slot]).getIntrusivePtr();
                } else {
                    NoGradGuard ng;
                    meta->grad_ = existing.detach().add(inputs[slot]).getIntrusivePtr();
                }
            }
        }
    }

    // grad() mode: read the requested gradients (complete at this point:
    // every contribution to this node has arrived).
    if (task.capture_mode && fn->capture_target_) {
        for (const auto& c : task.captures) {
            if (c.node == fn.get() && c.input_nr < inputs.size()) {
                task.captured[c.out_index] = inputs[c.input_nr];
            }
        }
    }
    if (task.capture_mode && !fn->exec_needed_) {
        // Pure capture target (e.g. the AccumulateGrad of a requested leaf):
        // nothing downstream needs it, and running it would write .grad.
        return;
    }

    // AnomalyMode: validate input gradients before apply().
    // Throws std::runtime_error on NaN/Inf.
    const bool anomaly_on = AnomalyMode::is_enabled();
    if (anomaly_on) {
        validate_no_nan_or_inf(inputs, fn->name(),
                               fn->anomaly_stack_, "input");
    }

    // create_graph=true: leave autograd enabled inside apply() so that gradient
    // tensors produced by backward also carry grad_fn and can be differentiated
    // again (double backward).  create_graph=false (default): run under
    // NoGradGuard so interior ops (mul, add) don't spawn spurious autograd nodes.
    // The inputs are moved into apply() so the node (e.g. AccumulateGrad) holds
    // the only reference and can tell whether a gradient buffer is shared.
    variable_list grads;
    if (task.create_graph) {
        edge_list incoming_edges;
        for (const auto& t : inputs) {
            if (t.defined() && t.requires_grad()) {
                Edge e = gradient_edge(t);
                if (e.function) incoming_edges.push_back(std::move(e));
            }
        }
        {
            EnableGradGuard enable;
            grads = fn->apply(std::move(inputs));
        }
        guard_double_backward(*fn, grads, incoming_edges);
    } else {
        NoGradGuard no_grad;
        grads = fn->apply(std::move(inputs));
    }
    inputs.clear();

    // AnomalyMode: validate output gradients produced by this node.
    if (anomaly_on) {
        validate_no_nan_or_inf(grads, fn->name(), fn->anomaly_stack_, "output");
    }

    // Gradient tensors produced by backward are float32 contiguous CPU — mark trusted
    for (auto& g : grads) {
        if (g.defined() && g.is_cpu() && g.dtype() == c10::ScalarType::Float && g.is_contiguous()) {
            g.set_trusted(true);
        }
    }

    // Propagate gradients to next nodes. Every valid edge is decremented, even
    // when apply() returned fewer gradients than there are edges (a short
    // return used to leave the child's dependency count > 0 forever, silently
    // dropping every gradient behind it).
    const auto& edges = fn->next_edges();
    const size_t n_edges = edges.size();
    for (size_t i = 0; i < n_edges; ++i) {
        const auto& edge = edges[i];
        if (!edge.function) {
            continue;
        }
        Node* next_node = edge.function.get();
        if (task.capture_mode && !next_node->needed_) {
            continue;  // pruned: leads to no requested input
        }

        if (i < grads.size() && grads[i].defined()) {
            accumulate_grad(task, next_node, edge.input_nr, std::move(grads[i]));
        }

        // Decrement dependency count (Node-internal, no hash lookup!)
        next_node->dependency_count_--;

        // If all dependencies satisfied, add to ready queue
        if (next_node->dependency_count_ == 0) {
            ready_queue.emplace(edge.function, std::move(next_node->accumulated_grad_));
            next_node->accumulated_grad_.clear();
        }
    }

    // CRITICAL: Release node resources if not retaining graph
    // This breaks circular references and allows memory to be freed
    if (!task.retain_graph) {
        fn->release();
    }
}

inline variable_list Engine::execute(
    const edge_list& roots,
    const variable_list& grad_outputs,
    bool retain_graph,
    bool create_graph,
    const edge_list& inputs
) {
    // Сериализуем backward (см. execute_mutex_ комментарий) — конкурентные
    // backward не должны переплетать мутацию Node-полей. recursive_mutex:
    // вложенный backward того же потока (checkpoint) допускается; его
    // состояние узлов изолировано через Node::graph_task_id_.
    std::lock_guard<std::recursive_mutex> _engine_lock(execute_mutex_);

    validate_inputs(roots, grad_outputs);

    // FIX: stack-local GraphTask (thread_local broke re-entrancy for double backward)
    GraphTask task;
    task.id = next_task_id();
    task.retain_graph = retain_graph;
    task.create_graph = create_graph;
    GraphTaskResetGuard reset_guard(task);

    struct CaptureDepthGuard {
        bool on;
        explicit CaptureDepthGuard(bool o) : on(o) { if (on) ++current_capture_depth(); }
        ~CaptureDepthGuard() { if (on) --current_capture_depth(); }
    } capture_depth_guard(!inputs.empty());

    // Compute dependencies
    compute_dependencies(task, roots);
    if (!inputs.empty()) {
        init_capture(task, roots, inputs);
    }

    // Seed the roots: accumulate every root gradient first (the same node may
    // appear several times, or be reachable from another root), then enqueue
    // each ready root node exactly once. Enqueuing per root ran a repeated
    // root twice; the second run found its edges already released and the
    // second seed was silently lost (audit A03, R03).
    for (size_t i = 0; i < roots.size(); ++i) {
        Node* fn = roots[i].function.get();
        if (!fn) continue;
        if (task.capture_mode && !fn->needed_) continue;
        accumulate_grad(task, fn, roots[i].input_nr, grad_outputs[i]);
    }

    std::priority_queue<NodeTask> ready_queue;
    std::vector<Node*> seeded;
    for (size_t i = 0; i < roots.size(); ++i) {
        const auto& fn = roots[i].function;
        if (!fn) continue;
        if (task.capture_mode && !fn->needed_) continue;
        if (std::find(seeded.begin(), seeded.end(), fn.get()) != seeded.end()) continue;
        seeded.push_back(fn.get());
        if (is_ready(task, fn.get())) {
            ready_queue.emplace(fn, std::move(fn->accumulated_grad_));
            fn->accumulated_grad_.clear();
        }
    }

    // Process nodes in reverse topological order
    while (!ready_queue.empty()) {
        NodeTask node_task = std::move(const_cast<NodeTask&>(ready_queue.top()));
        ready_queue.pop();
        execute_node(task, node_task, ready_queue);
    }

    variable_list result;
    if (task.capture_mode) {
        result = std::move(task.captured);
    }
    return result;  // reset_guard cleans node state
}

inline void Engine::backward(
    const Tensor& output,
    const Tensor& grad_output,
    bool retain_graph,
    bool create_graph
) {
    edge_list roots;
    variable_list grads;

    auto edge = gradient_edge(output);
    if (!edge.function) {
        throw std::runtime_error(
            "element 0 of tensors does not require grad and does not have a grad_fn");
    }
    roots.push_back(edge);
    if (grad_output.defined()) {
        if (grad_output.numel() != output.numel()) {
            throw std::runtime_error(
                "backward: Mismatch in shape: grad_output has a shape of " +
                detail::shape_str(grad_output) + " and output has a shape of " +
                detail::shape_str(output));
        }
        grads.push_back(grad_output);
    } else {
        if (output.numel() != 1) {
            throw std::runtime_error("grad can be implicitly created only for scalar outputs");
        }
        // Create ones tensor on same device (and dtype) as output
        Tensor ones = at::ones(output.sizes(), at::TensorOptions().dtype(output.dtype()));
#ifdef PT_USE_NMCARD
        if (output.is_nmcard()) {
            ones = at::to_nmcard(ones);
        }
#endif
#ifdef PT_USE_CUDA
        if (output.is_cuda()) {
            ones = at::to_cuda_like(ones, output);
        }
#endif
        grads.push_back(ones);
    }

    execute(roots, grads, retain_graph, create_graph);
}

inline variable_list Engine::grad(
    const variable_list& outputs,
    const variable_list& inputs,
    const variable_list& grad_outputs,
    bool retain_graph,
    bool create_graph,
    bool allow_unused
) {
    if (outputs.empty()) {
        throw std::runtime_error("grad requires at least one output");
    }
    if (inputs.empty()) {
        throw std::runtime_error("grad requires non-empty inputs");
    }
    if (!grad_outputs.empty() && grad_outputs.size() != outputs.size()) {
        throw std::runtime_error(
            "grad: got " + std::to_string(grad_outputs.size()) + " grad_outputs for " +
            std::to_string(outputs.size()) + " outputs");
    }

    edge_list roots;
    variable_list grads;

    for (size_t i = 0; i < outputs.size(); ++i) {
        auto edge = gradient_edge(outputs[i]);
        if (!edge.function) {
            throw std::runtime_error(
                "element " + std::to_string(i) +
                " of tensors does not require grad and does not have a grad_fn");
        }
        roots.push_back(edge);
        if (i < grad_outputs.size() && grad_outputs[i].defined()) {
            if (grad_outputs[i].numel() != outputs[i].numel()) {
                throw std::runtime_error(
                    "grad: Mismatch in shape: grad_output[" + std::to_string(i) +
                    "] has a shape of " + detail::shape_str(grad_outputs[i]) +
                    " and output[" + std::to_string(i) + "] has a shape of " +
                    detail::shape_str(outputs[i]));
            }
            grads.push_back(grad_outputs[i]);
        } else {
            if (outputs[i].numel() != 1) {
                throw std::runtime_error("grad can be implicitly created only for scalar outputs");
            }
            // Create ones tensor on same device (and dtype) as output
            Tensor ones = at::ones(outputs[i].sizes(),
                                   at::TensorOptions().dtype(outputs[i].dtype()));
#ifdef PT_USE_NMCARD
            if (outputs[i].is_nmcard()) {
                ones = at::to_nmcard(ones);
            }
#endif
#ifdef PT_USE_CUDA
            if (outputs[i].is_cuda()) {
                ones = at::to_cuda_like(ones, outputs[i]);
            }
#endif
            grads.push_back(ones);
        }
    }

    edge_list input_edges;
    for (size_t k = 0; k < inputs.size(); ++k) {
        const auto& input = inputs[k];
        if (!input.defined() || !input.requires_grad()) {
            throw std::runtime_error(
                "One of the differentiated Tensors does not require grad (input " +
                std::to_string(k) + ")");
        }
        input_edges.push_back(gradient_edge(input));
    }

    variable_list result = execute(roots, grads, retain_graph, create_graph, input_edges);

    if (!allow_unused) {
        for (size_t k = 0; k < result.size(); ++k) {
            if (!result[k].defined()) {
                throw std::runtime_error(
                    "One of the differentiated Tensors appears to not have been used "
                    "in the graph (input " + std::to_string(k) + "). Set "
                    "allow_unused=true if this is the desired behavior.");
            }
        }
    }
    return result;
}

// ============================================================================
// Free functions for backward
// ============================================================================

inline void backward(
    const variable_list& tensors,
    const variable_list& grad_tensors = {},
    bool retain_graph = false,
    bool create_graph = false
) {
    edge_list roots;
    variable_list grads;

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto edge = gradient_edge(tensors[i]);
        if (!edge.function) {
            // PyTorch contract: backward through a tensor without a graph is an
            // error, not a silent no-op (a no-op hid dropped graphs, e.g. results
            // of non-recording Tensor methods, and trained nothing).
            throw std::runtime_error(
                "element " + std::to_string(i) +
                " of tensors does not require grad and does not have a grad_fn");
        }
        roots.push_back(edge);
        if (i < grad_tensors.size() && grad_tensors[i].defined()) {
            if (grad_tensors[i].numel() != tensors[i].numel()) {
                throw std::runtime_error(
                    "backward: Mismatch in shape: grad_tensors[" + std::to_string(i) +
                    "] has a shape of " + detail::shape_str(grad_tensors[i]) +
                    " and tensors[" + std::to_string(i) + "] has a shape of " +
                    detail::shape_str(tensors[i]));
            }
            grads.push_back(grad_tensors[i]);
        } else {
            if (tensors[i].numel() != 1) {
                throw std::runtime_error("grad can be implicitly created only for scalar outputs");
            }
            // Create ones tensor on same device (and dtype) as output
            Tensor ones = at::ones(tensors[i].sizes(),
                                   at::TensorOptions().dtype(tensors[i].dtype()));
#ifdef PT_USE_NMCARD
            if (tensors[i].is_nmcard()) {
                ones = at::to_nmcard(ones);
            }
#endif
#ifdef PT_USE_CUDA
            if (tensors[i].is_cuda()) {
                ones = at::to_cuda_like(ones, tensors[i]);
            }
#endif
            grads.push_back(ones);
        }
    }

    Engine::get_default_engine().execute(roots, grads, retain_graph, create_graph);
}

inline variable_list grad(
    const variable_list& outputs,
    const variable_list& inputs,
    const variable_list& grad_outputs = {},
    bool retain_graph = false,
    bool create_graph = false,
    bool allow_unused = false
) {
    return Engine::get_default_engine().grad(
        outputs, inputs, grad_outputs, retain_graph, create_graph, allow_unused
    );
}

} // namespace autograd
} // namespace torch
