#pragma once

#include "aten/src/ATen/OpsApi.h"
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
PT_OPS_API bool exclusively_owned(const Tensor& t);
PT_OPS_API bool float_cpu_contiguous(const Tensor& t);
PT_OPS_API std::string shape_str(const Tensor& t);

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
PT_OPS_API void backward(
    const variable_list& tensors,
    const variable_list& grad_tensors = {},
    bool retain_graph = false,
    bool create_graph = false
);
PT_OPS_API variable_list grad(
    const variable_list& outputs,
    const variable_list& inputs,
    const variable_list& grad_outputs = {},
    bool retain_graph = false,
    bool create_graph = false,
    bool allow_unused = false
);

} // namespace autograd
} // namespace torch

#if !defined(PT_PREBUILT_OPS)
#include "torch/csrc/autograd/engine-inl.h"
#endif
