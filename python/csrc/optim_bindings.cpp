// ============================================================================
// PromeTorch Python Bindings - Optimizers
// ============================================================================

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/functional.h>

#include <algorithm>
#include <cmath>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "aten/src/ATen/ATen.h"
#include "torch/nn/nn.h"
#include "torch/optim/optim.h"
#include "torch/serialization.h"

#include "py_fp.h"

namespace py = pybind11;

// ============================================================================
// Per-optimizer parameter storage
// ============================================================================
// Instead of a global static vector that leaks forever, each optimizer gets
// its own shared container of Parameters. The container is co-owned by the
// shared_ptr<Optimizer> returned to Python, so it is destroyed when the
// optimizer is garbage-collected.

using ParamStorage = std::vector<std::unique_ptr<torch::nn::Parameter>>;

struct ParamsAndPtrs {
    std::shared_ptr<ParamStorage> storage;
    std::vector<torch::nn::Parameter*> ptrs;
};

ParamsAndPtrs params_from_tensors(py::list tensors) {
    ParamsAndPtrs result;
    result.storage = std::make_shared<ParamStorage>();
    result.storage->reserve(tensors.size());
    for (auto& t : tensors) {
        auto tensor = t.cast<at::Tensor>();
        // torch.optim refuses non-leaf tensors: the in-place update would
        // silently rewrite a value that is part of a recorded graph.
        if (!tensor.is_leaf()) throw py::value_error("can't optimize a non-leaf Tensor");
        // Keep the tensor's own requires_grad. Parameter(tensor, true) switched it
        // on, so a parameter frozen with requires_grad_(False) was unfrozen by the
        // optimizer constructor and trained again (audit PT-AUDIT-A07-026).
        auto param = std::make_unique<torch::nn::Parameter>(tensor, tensor.requires_grad());
        result.ptrs.push_back(param.get());
        result.storage->push_back(std::move(param));
    }
    return result;
}

// Helper: wrap an optimizer shared_ptr so that it co-owns the param storage.
// When Python releases the optimizer, both the optimizer and param storage
// are freed (in that order, since the custom deleter releases optimizer first).
template<typename OptimizerT>
std::shared_ptr<OptimizerT> make_optimizer_with_params(
    std::shared_ptr<OptimizerT> optimizer,
    std::shared_ptr<ParamStorage> param_storage)
{
    // Create an aliasing shared_ptr: points to the same optimizer object,
    // but the control block now also prevents param_storage from being freed.
    // We capture param_storage in the deleter.
    auto* raw = optimizer.get();
    return std::shared_ptr<OptimizerT>(raw,
        [opt = std::move(optimizer), params = std::move(param_storage)](OptimizerT*) mutable {
            // Destroy optimizer first (it references params), then params
            opt.reset();
            params.reset();
        });
}

// ============================================================================
// Optimizer state_dict / load_state_dict  (audit PT-AUDIT-A07-024)
// ============================================================================
// The baseline state_dict() returned only {"lr": ...} and load_state_dict()
// restored only the learning rate: Adam/AdamW moments and step counters,
// SGD momentum buffers and RMSprop averages were silently dropped, so a run
// resumed from a checkpoint diverged from the uninterrupted run.
//
// Layout (as torch.optim.Optimizer.state_dict()):
//   {"state":        {param_id: {name: Tensor, ...}, ...},
//    "param_groups": [{<hyper-parameters>, "params": [param_id, ...]}, ...]}
// Hyper-parameters are the EFFECTIVE values step() uses. Tensors are returned
// as copies (a snapshot; torch returns aliases of the live buffers).
//
// load_state_dict() validates everything before it mutates the optimizer:
// state tensors must have the parameter's dtype, device and shape (the fused
// CPU kernels index them with the parameter's numel), and the state must be
// complete for the hyper-parameters in effect after the load (a partial Adam state made step() dereference an undefined
// buffer). A state that is loaded replaces the previous state entirely,
// parameters without saved state start fresh (torch semantics).
namespace optim_state {

namespace optim = torch::optim;
using at::Tensor;
using HParams = std::map<std::string, double>;

// Effective hyper-parameters exactly as {SGD,Adam,AdamW,RMSprop}::step()
// resolves them. Written against both ParamGroup layouts: plain double fields
// with "> 0" fallbacks for lr / weight_decay (1fe1c4a) and std::optional
// overrides with resolve_lr()/resolve_weight_decay() (optimizer fixes of the
// A06 audit card). Writing a value into the group AND, for single-group
// optimizers, into the options makes it effective under either rule.
template <class G>
auto eff_lr_impl(const G& g, double fb, int) -> decltype(g.resolve_lr(fb)) { return g.resolve_lr(fb); }
template <class G>
double eff_lr_impl(const G& g, double fb, long) { return g.lr > 0 ? g.lr : fb; }
inline double eff_lr(const optim::ParamGroup& g, double opt_lr) { return eff_lr_impl(g, opt_lr, 0); }

inline double eff_wd_field(double v, double fb) { return v > 0 ? v : fb; }
inline double eff_wd_field(const std::optional<double>& v, double fb) { return v.value_or(fb); }
inline double eff_wd(const optim::ParamGroup& g, double opt_wd) { return eff_wd_field(g.weight_decay, opt_wd); }

template <class OptT> struct Traits;

template <> struct Traits<optim::SGD> {
    static const char* name() { return "SGD"; }
    static std::vector<std::string> buffers() { return {"momentum_buffer"}; }
    static bool has_step() { return false; }
    static std::vector<std::string> option_only() { return {"dampening", "nesterov"}; }
    static HParams get(const optim::SGD& o, const optim::ParamGroup& g) {
        const auto& op = o.options();
        return {{"lr", eff_lr(g, op.lr)},
                {"momentum", g.resolve_momentum(op.momentum)},
                {"dampening", op.dampening},
                {"weight_decay", eff_wd(g, op.weight_decay)},
                {"nesterov", op.nesterov ? 1.0 : 0.0}};
    }
    static void set(optim::SGD& o, optim::ParamGroup& g, const HParams& h, bool single) {
        auto& op = o.options();
        const double lr = h.at("lr"), wd = h.at("weight_decay"), mom = h.at("momentum");
        g.lr = lr;
        g.weight_decay = wd;
        g.momentum = mom;
        if (single) { op.lr = lr; op.weight_decay = wd; op.momentum = mom; }
        op.dampening = h.at("dampening");
        op.nesterov = h.at("nesterov") != 0.0;
    }
    // momentum_buffer is optional: without it the next step initialises it (torch semantics)
    static std::string missing(const std::set<std::string>&, const HParams&) { return {}; }
};

template <class OptT> struct AdamLikeTraits {
    static std::vector<std::string> buffers() { return {"exp_avg", "exp_avg_sq", "max_exp_avg_sq"}; }
    static bool has_step() { return true; }
    static std::vector<std::string> option_only() { return {}; }
    static HParams get(const OptT& o, const optim::ParamGroup& g) {
        const auto& op = o.options();
        return {{"lr", eff_lr(g, op.lr)},
                {"beta1", g.resolve_beta1(op.beta1)},
                {"beta2", g.resolve_beta2(op.beta2)},
                {"eps", g.resolve_eps(op.eps)},
                {"weight_decay", eff_wd(g, op.weight_decay)},
                {"amsgrad", g.resolve_amsgrad(op.amsgrad) ? 1.0 : 0.0}};
    }
    static void set(OptT& o, optim::ParamGroup& g, const HParams& h, bool single) {
        auto& op = o.options();
        const double lr = h.at("lr"), wd = h.at("weight_decay"), b1 = h.at("beta1"), b2 = h.at("beta2"),
                     eps = h.at("eps");
        const bool ams = h.at("amsgrad") != 0.0;
        g.lr = lr;
        g.weight_decay = wd;
        g.betas[0] = b1;
        g.betas[1] = b2;
        g.eps = eps;
        g.amsgrad = ams ? 1 : 0;
        if (single) {
            op.lr = lr; op.weight_decay = wd; op.beta1 = b1; op.beta2 = b2; op.eps = eps; op.amsgrad = ams;
        }
    }
    // step() only initialises the moments when exp_avg is undefined, so a
    // partially restored state would feed undefined buffers to the fused kernel.
    static std::string missing(const std::set<std::string>& have, const HParams& h) {
        if (have.empty()) return {};
        for (const char* k : {"step", "exp_avg", "exp_avg_sq"})
            if (!have.count(k)) return k;
        if (h.at("amsgrad") != 0.0 && !have.count("max_exp_avg_sq")) return "max_exp_avg_sq";
        return {};
    }
};
template <> struct Traits<optim::Adam> : AdamLikeTraits<optim::Adam> {
    static const char* name() { return "Adam"; }
};
template <> struct Traits<optim::AdamW> : AdamLikeTraits<optim::AdamW> {
    static const char* name() { return "AdamW"; }
};

template <> struct Traits<optim::RMSprop> {
    static const char* name() { return "RMSprop"; }
    static std::vector<std::string> buffers() { return {"square_avg", "grad_avg", "momentum_buffer"}; }
    static bool has_step() { return false; }
    static std::vector<std::string> option_only() { return {"alpha", "centered"}; }
    static HParams get(const optim::RMSprop& o, const optim::ParamGroup& g) {
        const auto& op = o.options();
        return {{"lr", eff_lr(g, op.lr)},
                {"alpha", op.alpha},
                {"eps", g.resolve_eps(op.eps)},
                {"weight_decay", eff_wd(g, op.weight_decay)},
                {"momentum", g.resolve_momentum(op.momentum)},
                {"centered", op.centered ? 1.0 : 0.0}};
    }
    static void set(optim::RMSprop& o, optim::ParamGroup& g, const HParams& h, bool single) {
        auto& op = o.options();
        const double lr = h.at("lr"), wd = h.at("weight_decay"), eps = h.at("eps"), mom = h.at("momentum");
        g.lr = lr;
        g.weight_decay = wd;
        g.eps = eps;
        g.momentum = mom;
        if (single) { op.lr = lr; op.weight_decay = wd; op.eps = eps; op.momentum = mom; }
        op.alpha = h.at("alpha");
        op.centered = h.at("centered") != 0.0;
    }
    // step() creates grad_avg / momentum_buffer only together with square_avg
    static std::string missing(const std::set<std::string>& have, const HParams& h) {
        if (have.empty()) return {};
        if (!have.count("square_avg")) return "square_avg";
        if (h.at("centered") != 0.0 && !have.count("grad_avg")) return "grad_avg";
        if (h.at("momentum") > 0.0 && !have.count("momentum_buffer")) return "momentum_buffer";
        return {};
    }
};

// Runs f on the concrete optimizer type (the per-type traits need it).
template <class F>
auto dispatch(optim::Optimizer& o, F&& f) {
    if (auto* p = dynamic_cast<optim::SGD*>(&o)) return f(*p);
    if (auto* p = dynamic_cast<optim::Adam*>(&o)) return f(*p);
    if (auto* p = dynamic_cast<optim::AdamW*>(&o)) return f(*p);
    if (auto* p = dynamic_cast<optim::RMSprop*>(&o)) return f(*p);
    throw py::type_error("optimizer state (de)serialization is implemented for SGD, Adam, AdamW and RMSprop");
}

inline bool is_bool_hparam(const std::string& k) {
    return k == "nesterov" || k == "amsgrad" || k == "centered";
}

inline py::dict hparams_to_py(const HParams& h) {
    py::dict d;
    for (const auto& [k, v] : h) {
        if (k == "beta1" || k == "beta2") continue;
        if (is_bool_hparam(k)) d[py::str(k)] = py::bool_(v != 0.0);
        else d[py::str(k)] = py::float_(v);
    }
    const bool b1 = h.count("beta1") != 0, b2 = h.count("beta2") != 0;
    if (b1 != b2) throw py::value_error("optimizer checkpoint: 'beta1' and 'beta2' must be stored together");
    if (b1) d["betas"] = py::make_tuple(h.at("beta1"), h.at("beta2"));
    return d;
}

// Overwrites the entries of `h` (pre-filled with the optimizer's current values)
// with the ones stored in a saved param group. Unknown keys are an error.
inline void hparams_from_py(const char* opt_name, const py::dict& g, HParams& h) {
    static const std::set<std::string> ignored = {"params", "initial_lr", "foreach", "capturable",
                                                  "differentiable", "fused"};
    for (auto item : g) {
        const std::string k = py::str(item.first);
        if (ignored.count(k)) continue;
        if (k == "maximize") {
            if (item.second.cast<bool>())
                throw py::value_error("load_state_dict: maximize=True is not supported by prometorch optimizers");
            continue;
        }
        if (k == "betas") {
            if (!h.count("beta1"))
                throw py::value_error(std::string("load_state_dict: unknown hyper-parameter 'betas' for ") + opt_name);
            const auto b = item.second.cast<std::vector<double>>();
            if (b.size() != 2 || !pyfp::is_finite(b[0]) || !pyfp::is_finite(b[1]))
                throw py::value_error("load_state_dict: 'betas' must be two finite numbers");
            h["beta1"] = b[0];
            h["beta2"] = b[1];
            continue;
        }
        auto it = h.find(k);
        if (it == h.end() || k == "beta1" || k == "beta2")
            throw py::value_error("load_state_dict: unknown hyper-parameter '" + k + "' for " + opt_name);
        const double v = is_bool_hparam(k) ? (item.second.cast<bool>() ? 1.0 : 0.0) : item.second.cast<double>();
        if (!pyfp::is_finite(v))  // not std::isfinite: folded under -ffast-math (E2K)
            throw py::value_error("load_state_dict: hyper-parameter '" + k + "' is not finite");
        it->second = v;
    }
}

inline long long as_param_id(py::handle h) {
    if (!PyLong_Check(h.ptr()) || PyBool_Check(h.ptr()))
        throw py::type_error("load_state_dict: parameter ids must be ints (torch.optim layout)");
    return h.cast<long long>();
}

inline std::string shape_str(c10::IntArrayRef s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); ++i) r += (i ? ", " : "") + std::to_string(s[i]);
    return r + "]";
}

// 'step' is a 0-dim float32 tensor in the C++ state (torch >= 1.12 layout);
// older torch checkpoints store a Python int.
inline Tensor step_tensor(py::handle v, long long id) {
    double s;
    if (py::isinstance<Tensor>(v)) {
        const Tensor t = v.cast<Tensor>();
        if (t.numel() != 1)
            throw py::value_error("load_state_dict: 'step' of parameter " + std::to_string(id) +
                                  " must hold a single value");
        s = t.item().toDouble();
    } else {
        s = v.cast<double>();
    }
    if (!pyfp::is_finite(s) || s < 0 || s != std::floor(s))
        throw py::value_error("load_state_dict: 'step' of parameter " + std::to_string(id) +
                              " must be a non-negative integer");
    Tensor out = at::zeros({});
    out.mutable_data_ptr<float>()[0] = static_cast<float>(s);
    return out;
}

template <class OptT>
py::dict state_dict(const OptT& opt) {
    using T = Traits<OptT>;
    const auto osd = opt.state_dict();
    const size_t n = opt.all_params().size();
    py::dict state;
    for (size_t i = 0; i < n; ++i) {
        auto it = osd.param_states.find(std::to_string(i));
        if (it == osd.param_states.end()) continue;
        py::dict e;
        for (const auto& [k, t] : it->second) e[py::str(k)] = t.clone();
        state[py::int_(i)] = e;
    }
    py::list groups;
    size_t linear = 0;
    for (const auto& g : opt.param_groups()) {
        py::dict d = hparams_to_py(T::get(opt, g));
        py::list ids;
        for (size_t j = 0; j < g.params.size(); ++j) ids.append(py::int_(linear++));
        d["params"] = ids;
        groups.append(d);
    }
    py::dict out;
    out["state"] = state;
    out["param_groups"] = groups;
    return out;
}

template <class OptT>
void load_state_dict(OptT& opt, const py::dict& sd) {
    using T = Traits<OptT>;
    auto& groups = opt.param_groups();

    if (!sd.contains("state") && !sd.contains("param_groups")) {
        // layout written by the old bindings: {"lr": x} and nothing else
        if (sd.contains("lr") && py::len(sd) == 1) {
            if (PyErr_WarnEx(PyExc_UserWarning,
                             "load_state_dict: legacy {'lr'} optimizer checkpoint - only the learning rate is "
                             "restored; the optimizer state (moments, step counters) was never saved in this "
                             "format, so the resumed run is not equivalent to an uninterrupted one", 1) < 0)
                throw py::error_already_set();
            opt.set_lr(sd["lr"].cast<double>());
            return;
        }
        throw py::value_error("load_state_dict: expected {'state': {...}, 'param_groups': [...]} "
                              "(the layout returned by state_dict())");
    }
    if (!sd.contains("state") || !sd.contains("param_groups"))
        throw py::value_error("load_state_dict: both 'state' and 'param_groups' are required");

    const py::object pg_obj = sd["param_groups"];
    if (!py::isinstance<py::list>(pg_obj) && !py::isinstance<py::tuple>(pg_obj))
        throw py::type_error("load_state_dict: 'param_groups' must be a list");
    const py::list saved_groups(pg_obj);
    if (py::len(saved_groups) != groups.size())
        throw py::value_error("load_state_dict: loaded state dict has a different number of parameter groups (" +
                              std::to_string(py::len(saved_groups)) + " vs " + std::to_string(groups.size()) + ")");

    const auto params = opt.all_params();
    std::map<long long, size_t> id_map;       // saved id -> linear parameter index
    std::vector<size_t> group_of(params.size(), 0);
    std::vector<HParams> hp(groups.size());
    size_t linear = 0;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        const py::object go = saved_groups[gi];
        if (!py::isinstance<py::dict>(go)) throw py::type_error("load_state_dict: each param group must be a dict");
        const py::dict g = go.cast<py::dict>();
        if (!g.contains("params")) throw py::value_error("load_state_dict: param group without 'params'");
        const py::object ids_obj = g["params"];
        if (!py::isinstance<py::list>(ids_obj) && !py::isinstance<py::tuple>(ids_obj))
            throw py::type_error("load_state_dict: 'params' of a param group must be a list of ints");
        const py::list ids(ids_obj);
        if (py::len(ids) != groups[gi].params.size())
            throw py::value_error("load_state_dict: loaded state dict contains a parameter group that doesn't "
                                  "match the size of optimizer's group");
        for (auto id : ids) {
            if (!id_map.emplace(as_param_id(id), linear).second)
                throw py::value_error("load_state_dict: duplicate parameter id in 'param_groups'");
            group_of[linear++] = gi;
        }
        hp[gi] = T::get(opt, groups[gi]);
        hparams_from_py(T::name(), g, hp[gi]);
    }
    if (groups.size() > 1) {
        for (const auto& k : T::option_only())
            for (size_t gi = 1; gi < groups.size(); ++gi)
                if (hp[gi].at(k) != hp[0].at(k))
                    throw py::value_error("load_state_dict: '" + k + "' is an optimizer-wide option in " +
                                          T::name() + " and must be equal in all param groups");
    }

    const py::object st_obj = sd["state"];
    if (!py::isinstance<py::dict>(st_obj)) throw py::type_error("load_state_dict: 'state' must be a dict");
    const auto bufs = T::buffers();
    std::map<size_t, std::unordered_map<std::string, Tensor>> new_state;
    for (auto item : st_obj.cast<py::dict>()) {
        const long long id = as_param_id(item.first);
        const auto it = id_map.find(id);
        if (it == id_map.end())
            throw py::value_error("load_state_dict: state for parameter id " + std::to_string(id) +
                                  " which is not listed in any param group");
        const size_t idx = it->second;
        const Tensor pdata = params[idx]->data();
        if (!py::isinstance<py::dict>(item.second))
            throw py::type_error("load_state_dict: per-parameter state must be a dict");
        std::unordered_map<std::string, Tensor> m;
        std::set<std::string> have;
        for (auto kv : item.second.cast<py::dict>()) {
            const std::string nm = py::str(kv.first);
            if (nm == "step" && T::has_step()) {
                m[nm] = step_tensor(kv.second, id);
                have.insert(nm);
                continue;
            }
            if (std::find(bufs.begin(), bufs.end(), nm) == bufs.end())
                throw py::value_error("load_state_dict: unexpected state entry '" + nm + "' for " + T::name());
            if (!py::isinstance<Tensor>(kv.second))
                throw py::type_error("load_state_dict: state entry '" + nm + "' must be a Tensor");
            const Tensor t = kv.second.cast<Tensor>();
            if (t.dtype() != pdata.dtype())
                throw py::type_error("load_state_dict: state entry '" + nm + "' has dtype " +
                                     std::string(c10::toString(t.dtype())) + ", its parameter " +
                                     std::string(c10::toString(pdata.dtype())));
            if (t.device().type() != pdata.device().type())
                throw py::value_error("load_state_dict: state entry '" + nm + "' is on a different device "
                                      "than its parameter");
            if (t.sizes().vec() != pdata.sizes().vec())
                throw py::value_error("load_state_dict: state entry '" + nm + "' of parameter " + std::to_string(id) +
                                      " has shape " + shape_str(t.sizes()) + ", the parameter has shape " +
                                      shape_str(pdata.sizes()));
            m[nm] = t.contiguous().clone();   // independent of the caller's tensor
            have.insert(nm);
        }
        const std::string miss = T::missing(have, hp[group_of[idx]]);
        if (!miss.empty())
            throw py::value_error("load_state_dict: incomplete " + std::string(T::name()) + " state for parameter " +
                                  std::to_string(id) + ": '" + miss + "' is missing");
        new_state[idx] = std::move(m);
    }

    // ---- everything validated: apply -------------------------------------
    for (size_t gi = 0; gi < groups.size(); ++gi) T::set(opt, groups[gi], hp[gi], groups.size() == 1);
    for (auto* p : params) opt.template set_state<optim::OptimizerParamState>(p, nullptr);
    optim::OptimizerStateDict osd;
    for (auto& [idx, m] : new_state)
        if (!m.empty()) osd.param_states[std::to_string(idx)] = std::move(m);
    opt.load_state_dict(osd);
}

// File checkpoints: the C++ PTOR layout of Optimizer::save_optimizer_state()
// ("state.<i>.<name>") plus the hyper-parameters as float64 scalars
// ("param_groups.<g>.<name>", ignored by the C++ loader). Files written by
// C++ load here (current hyper-parameters are kept), and files written here
// load in C++.
template <class OptT>
void save_state_file(const OptT& opt, const std::string& path) {
    auto flat = opt.state_dict().flatten();
    const auto& groups = opt.param_groups();
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        for (const auto& [k, v] : Traits<OptT>::get(opt, groups[gi])) {
            Tensor t = at::zeros(std::vector<int64_t>{}, at::TensorOptions().dtype(c10::ScalarType::Double));
            t.mutable_data_ptr<double>()[0] = v;
            flat["param_groups." + std::to_string(gi) + "." + k] = t;
        }
    }
    torch::save_state_dict(flat, path);
}

inline size_t parse_index(const std::string& s, const std::string& key) {
    if (s.empty() || s.size() > 12 || s.find_first_not_of("0123456789") != std::string::npos)
        throw py::value_error("optimizer checkpoint: malformed key '" + key + "'");
    return static_cast<size_t>(std::stoull(s));
}

template <class OptT>
void load_state_file(OptT& opt, const std::string& path) {
    const auto flat = torch::load_state_dict(path);
    const auto& groups = opt.param_groups();
    py::dict state;
    std::vector<HParams> ghp(groups.size());
    for (const auto& [key, t] : flat) {
        const bool is_state = key.rfind("state.", 0) == 0;
        const bool is_group = key.rfind("param_groups.", 0) == 0;
        if (!is_state && !is_group)
            throw py::value_error("optimizer checkpoint: unexpected key '" + key + "'");
        const std::string rest = key.substr(is_state ? 6 : 13);
        const auto dot = rest.find('.');
        if (dot == std::string::npos || dot + 1 >= rest.size())
            throw py::value_error("optimizer checkpoint: malformed key '" + key + "'");
        const size_t idx = parse_index(rest.substr(0, dot), key);
        const std::string nm = rest.substr(dot + 1);
        if (is_state) {
            const py::int_ id(idx);
            if (!state.contains(id)) state[id] = py::dict();
            state[id].cast<py::dict>()[py::str(nm)] = t;
        } else {
            if (idx >= groups.size())
                throw py::value_error("optimizer checkpoint: param group " + std::to_string(idx) + " does not exist");
            if (t.numel() != 1) throw py::value_error("optimizer checkpoint: '" + key + "' must be a scalar");
            ghp[idx][nm] = t.item().toDouble();
        }
    }
    py::list pgs;
    size_t linear = 0;
    for (size_t gi = 0; gi < groups.size(); ++gi) {
        py::dict g = hparams_to_py(ghp[gi]);
        py::list ids;
        for (size_t j = 0; j < groups[gi].params.size(); ++j) ids.append(py::int_(linear++));
        g["params"] = ids;
        pgs.append(g);
    }
    py::dict sd;
    sd["state"] = state;
    sd["param_groups"] = pgs;
    optim_state::load_state_dict(opt, sd);
}

}  // namespace optim_state

// ============================================================================
// Optimizer Bindings
// ============================================================================

void init_optim_bindings(py::module& m) {

    // Optimizer base class
    py::class_<torch::optim::Optimizer, std::shared_ptr<torch::optim::Optimizer>>(m, "Optimizer")
        .def("step", &torch::optim::Optimizer::step)
        .def("zero_grad", [](torch::optim::Optimizer& self, bool set_to_none) {
            self.zero_grad(set_to_none);
        }, py::arg("set_to_none") = false)
        .def("get_lr", &torch::optim::Optimizer::get_lr)
        .def("set_lr", &torch::optim::Optimizer::set_lr, py::arg("lr"))
        .def_property("lr",
            &torch::optim::Optimizer::get_lr,
            &torch::optim::Optimizer::set_lr)
        .def("state_dict", [](torch::optim::Optimizer& self) {
            return optim_state::dispatch(self, [](auto& o) { return optim_state::state_dict(o); });
        }, "Optimizer state as {'state': {id: {name: Tensor}}, 'param_groups': [...]} "
           "(torch.optim layout; tensors are copies).")
        .def("load_state_dict", [](torch::optim::Optimizer& self, py::dict state_dict) {
            optim_state::dispatch(self, [&](auto& o) { optim_state::load_state_dict(o, state_dict); return 0; });
        }, py::arg("state_dict"),
           "Restore the state returned by state_dict(); validated before anything is changed.")
        .def("save_state", [](torch::optim::Optimizer& self, const std::string& path) {
            optim_state::dispatch(self, [&](auto& o) { optim_state::save_state_file(o, path); return 0; });
        }, py::arg("path"),
           "Write the optimizer state to a PTOR file (readable by C++ Optimizer::load_optimizer_state).")
        .def("load_state", [](torch::optim::Optimizer& self, const std::string& path) {
            optim_state::dispatch(self, [&](auto& o) { optim_state::load_state_file(o, path); return 0; });
        }, py::arg("path"),
           "Read a PTOR optimizer checkpoint (also those written by C++ Optimizer::save_optimizer_state).");

    // SGDOptions
    py::class_<torch::optim::SGDOptions>(m, "SGDOptions")
        .def(py::init<double>(), py::arg("lr") = 0.01)
        .def_readwrite("lr", &torch::optim::SGDOptions::lr)
        .def_readwrite("momentum", &torch::optim::SGDOptions::momentum)
        .def_readwrite("dampening", &torch::optim::SGDOptions::dampening)
        .def_readwrite("weight_decay", &torch::optim::SGDOptions::weight_decay)
        .def_readwrite("nesterov", &torch::optim::SGDOptions::nesterov);

    // SGD
    py::class_<torch::optim::SGD, torch::optim::Optimizer, std::shared_ptr<torch::optim::SGD>>(m, "SGD")
        .def(py::init([](py::list params, double lr, double momentum, double dampening,
                        double weight_decay, bool nesterov) {
            auto pp = params_from_tensors(params);
            torch::optim::SGDOptions opts(lr);
            opts.momentum = momentum;
            opts.dampening = dampening;
            opts.weight_decay = weight_decay;
            opts.nesterov = nesterov;
            auto opt = std::make_shared<torch::optim::SGD>(pp.ptrs, opts);
            return make_optimizer_with_params(std::move(opt), std::move(pp.storage));
        }), py::arg("params"), py::arg("lr") = 0.01, py::arg("momentum") = 0.0,
           py::arg("dampening") = 0.0, py::arg("weight_decay") = 0.0, py::arg("nesterov") = false)
        .def("step", &torch::optim::SGD::step)
        .def("zero_grad", [](torch::optim::SGD& self, bool set_to_none) {
            self.zero_grad(set_to_none);
        }, py::arg("set_to_none") = false);

    // AdamOptions
    py::class_<torch::optim::AdamOptions>(m, "AdamOptions")
        .def(py::init<double>(), py::arg("lr") = 0.001)
        .def_readwrite("lr", &torch::optim::AdamOptions::lr)
        .def_readwrite("beta1", &torch::optim::AdamOptions::beta1)
        .def_readwrite("beta2", &torch::optim::AdamOptions::beta2)
        .def_readwrite("eps", &torch::optim::AdamOptions::eps)
        .def_readwrite("weight_decay", &torch::optim::AdamOptions::weight_decay)
        .def_readwrite("amsgrad", &torch::optim::AdamOptions::amsgrad);

    // Adam
    py::class_<torch::optim::Adam, torch::optim::Optimizer, std::shared_ptr<torch::optim::Adam>>(m, "Adam")
        .def(py::init([](py::list params, double lr, py::tuple betas,
                        double eps, double weight_decay, bool amsgrad) {
            double beta1 = betas[0].cast<double>();
            double beta2 = betas[1].cast<double>();
            auto pp = params_from_tensors(params);
            torch::optim::AdamOptions opts(lr);
            opts.beta1 = beta1;
            opts.beta2 = beta2;
            opts.eps = eps;
            opts.weight_decay = weight_decay;
            opts.amsgrad = amsgrad;
            auto opt = std::make_shared<torch::optim::Adam>(pp.ptrs, opts);
            return make_optimizer_with_params(std::move(opt), std::move(pp.storage));
        }), py::arg("params"), py::arg("lr") = 0.001, py::arg("betas") = py::make_tuple(0.9, 0.999),
           py::arg("eps") = 1e-8, py::arg("weight_decay") = 0.0, py::arg("amsgrad") = false)
        .def("step", &torch::optim::Adam::step)
        .def("zero_grad", [](torch::optim::Adam& self, bool set_to_none) {
            self.zero_grad(set_to_none);
        }, py::arg("set_to_none") = false);

    // AdamWOptions
    py::class_<torch::optim::AdamWOptions>(m, "AdamWOptions")
        .def(py::init<double>(), py::arg("lr") = 0.001)
        .def_readwrite("lr", &torch::optim::AdamWOptions::lr)
        .def_readwrite("beta1", &torch::optim::AdamWOptions::beta1)
        .def_readwrite("beta2", &torch::optim::AdamWOptions::beta2)
        .def_readwrite("eps", &torch::optim::AdamWOptions::eps)
        .def_readwrite("weight_decay", &torch::optim::AdamWOptions::weight_decay)
        .def_readwrite("amsgrad", &torch::optim::AdamWOptions::amsgrad);

    // AdamW
    py::class_<torch::optim::AdamW, torch::optim::Optimizer, std::shared_ptr<torch::optim::AdamW>>(m, "AdamW")
        .def(py::init([](py::list params, double lr, py::tuple betas,
                        double eps, double weight_decay, bool amsgrad) {
            double beta1 = betas[0].cast<double>();
            double beta2 = betas[1].cast<double>();
            auto pp = params_from_tensors(params);
            torch::optim::AdamWOptions opts(lr);
            opts.beta1 = beta1;
            opts.beta2 = beta2;
            opts.eps = eps;
            opts.weight_decay = weight_decay;
            opts.amsgrad = amsgrad;
            auto opt = std::make_shared<torch::optim::AdamW>(pp.ptrs, opts);
            return make_optimizer_with_params(std::move(opt), std::move(pp.storage));
        }), py::arg("params"), py::arg("lr") = 0.001, py::arg("betas") = py::make_tuple(0.9, 0.999),
           py::arg("eps") = 1e-8, py::arg("weight_decay") = 0.01, py::arg("amsgrad") = false)
        .def("step", &torch::optim::AdamW::step)
        .def("zero_grad", [](torch::optim::AdamW& self, bool set_to_none) {
            self.zero_grad(set_to_none);
        }, py::arg("set_to_none") = false);

    // RMSpropOptions
    py::class_<torch::optim::RMSpropOptions>(m, "RMSpropOptions")
        .def(py::init<double>(), py::arg("lr") = 0.01)
        .def_readwrite("lr", &torch::optim::RMSpropOptions::lr)
        .def_readwrite("alpha", &torch::optim::RMSpropOptions::alpha)
        .def_readwrite("eps", &torch::optim::RMSpropOptions::eps)
        .def_readwrite("weight_decay", &torch::optim::RMSpropOptions::weight_decay)
        .def_readwrite("momentum", &torch::optim::RMSpropOptions::momentum)
        .def_readwrite("centered", &torch::optim::RMSpropOptions::centered);

    // RMSprop
    py::class_<torch::optim::RMSprop, torch::optim::Optimizer, std::shared_ptr<torch::optim::RMSprop>>(m, "RMSprop")
        .def(py::init([](py::list params, double lr, double alpha, double eps,
                        double weight_decay, double momentum, bool centered) {
            auto pp = params_from_tensors(params);
            torch::optim::RMSpropOptions opts(lr);
            opts.alpha = alpha;
            opts.eps = eps;
            opts.weight_decay = weight_decay;
            opts.momentum = momentum;
            opts.centered = centered;
            auto opt = std::make_shared<torch::optim::RMSprop>(pp.ptrs, opts);
            return make_optimizer_with_params(std::move(opt), std::move(pp.storage));
        }), py::arg("params"), py::arg("lr") = 0.01, py::arg("alpha") = 0.99,
           py::arg("eps") = 1e-8, py::arg("weight_decay") = 0.0,
           py::arg("momentum") = 0.0, py::arg("centered") = false)
        .def("step", &torch::optim::RMSprop::step)
        .def("zero_grad", [](torch::optim::RMSprop& self, bool set_to_none) {
            self.zero_grad(set_to_none);
        }, py::arg("set_to_none") = false);

    // ========================================================================
    // Learning Rate Schedulers
    // ========================================================================
    // Every scheduler stores a raw Optimizer* (torch/optim/lr_scheduler.h).
    // py::keep_alive<1, 2>() ties the optimizer's lifetime to the scheduler:
    // without it `StepLR(SGD(params, 0.1), 1)` (or any scheduler that outlives
    // its optimizer) dereferenced a freed optimizer on step()
    // (heap-use-after-free, audit PT-AUDIT-A07-025).

    py::module lr_scheduler = m.def_submodule("lr_scheduler", "Learning rate schedulers");

    // LRScheduler base class
    py::class_<torch::optim::LRScheduler, std::shared_ptr<torch::optim::LRScheduler>>(lr_scheduler, "LRScheduler")
        .def("step", [](torch::optim::LRScheduler& self) { self.step(); })
        .def("get_lr", &torch::optim::LRScheduler::get_lr)
        .def("get_last_lr", &torch::optim::LRScheduler::get_last_lr);

    // StepLR - takes Optimizer& reference
    py::class_<torch::optim::StepLR, torch::optim::LRScheduler, std::shared_ptr<torch::optim::StepLR>>(lr_scheduler, "StepLR")
        .def(py::init([](torch::optim::Optimizer& optimizer, int64_t step_size, double gamma) {
            return std::make_shared<torch::optim::StepLR>(optimizer, step_size, gamma);
        }), py::keep_alive<1, 2>(), py::arg("optimizer"), py::arg("step_size"), py::arg("gamma") = 0.1)
        .def("step", [](torch::optim::StepLR& self) { self.step(); });

    // ExponentialLR
    py::class_<torch::optim::ExponentialLR, torch::optim::LRScheduler, std::shared_ptr<torch::optim::ExponentialLR>>(lr_scheduler, "ExponentialLR")
        .def(py::init([](torch::optim::Optimizer& optimizer, double gamma) {
            return std::make_shared<torch::optim::ExponentialLR>(optimizer, gamma);
        }), py::keep_alive<1, 2>(), py::arg("optimizer"), py::arg("gamma"))
        .def("step", [](torch::optim::ExponentialLR& self) { self.step(); });

    // CosineAnnealingLR
    py::class_<torch::optim::CosineAnnealingLR, torch::optim::LRScheduler, std::shared_ptr<torch::optim::CosineAnnealingLR>>(lr_scheduler, "CosineAnnealingLR")
        .def(py::init([](torch::optim::Optimizer& optimizer, int64_t T_max, double eta_min) {
            return std::make_shared<torch::optim::CosineAnnealingLR>(optimizer, T_max, eta_min);
        }), py::keep_alive<1, 2>(), py::arg("optimizer"), py::arg("T_max"), py::arg("eta_min") = 0.0)
        .def("step", [](torch::optim::CosineAnnealingLR& self) { self.step(); });

    // MultiStepLR
    py::class_<torch::optim::MultiStepLR, torch::optim::LRScheduler, std::shared_ptr<torch::optim::MultiStepLR>>(lr_scheduler, "MultiStepLR")
        .def(py::init([](torch::optim::Optimizer& optimizer, std::vector<int64_t> milestones, double gamma) {
            return std::make_shared<torch::optim::MultiStepLR>(optimizer, milestones, gamma);
        }), py::keep_alive<1, 2>(), py::arg("optimizer"), py::arg("milestones"), py::arg("gamma") = 0.1)
        .def("step", [](torch::optim::MultiStepLR& self) { self.step(); });

    // LinearLR
    py::class_<torch::optim::LinearLR, torch::optim::LRScheduler, std::shared_ptr<torch::optim::LinearLR>>(lr_scheduler, "LinearLR")
        .def(py::init([](torch::optim::Optimizer& optimizer, double start_factor, double end_factor, int64_t total_iters) {
            return std::make_shared<torch::optim::LinearLR>(optimizer, start_factor, end_factor, total_iters);
        }), py::keep_alive<1, 2>(), py::arg("optimizer"), py::arg("start_factor") = 1.0/3.0, py::arg("end_factor") = 1.0, py::arg("total_iters") = 5)
        .def("step", [](torch::optim::LinearLR& self) { self.step(); });

    // ReduceLROnPlateau (not derived from LRScheduler, separate class)
    py::class_<torch::optim::ReduceLROnPlateau>(lr_scheduler, "ReduceLROnPlateau")
        .def(py::init([](torch::optim::Optimizer& optimizer, const std::string& mode, double factor,
                        int64_t patience, double threshold, double min_lr) {
            auto m = (mode == "max") ? torch::optim::ReduceLROnPlateau::Mode::Max
                                     : torch::optim::ReduceLROnPlateau::Mode::Min;
            return torch::optim::ReduceLROnPlateau(optimizer, m, factor, patience, threshold, min_lr);
        }), py::keep_alive<1, 2>(), py::arg("optimizer"), py::arg("mode") = "min", py::arg("factor") = 0.1,
           py::arg("patience") = 10, py::arg("threshold") = 1e-4, py::arg("min_lr") = 0.0)
        .def("step", &torch::optim::ReduceLROnPlateau::step, py::arg("metric"))
        .def("get_last_lr", &torch::optim::ReduceLROnPlateau::get_last_lr);

    // OneCycleLR (also separate class)
    py::class_<torch::optim::OneCycleLR>(lr_scheduler, "OneCycleLR")
        .def(py::init([](torch::optim::Optimizer& optimizer, double max_lr, int64_t total_steps,
                        double pct_start, double div_factor, double final_div_factor) {
            return torch::optim::OneCycleLR(optimizer, max_lr, total_steps, pct_start, div_factor, final_div_factor);
        }), py::keep_alive<1, 2>(), py::arg("optimizer"), py::arg("max_lr"), py::arg("total_steps"),
           py::arg("pct_start") = 0.3, py::arg("div_factor") = 25.0, py::arg("final_div_factor") = 1e4)
        .def("step", &torch::optim::OneCycleLR::step)
        .def("get_last_lr", &torch::optim::OneCycleLR::get_last_lr);
}
