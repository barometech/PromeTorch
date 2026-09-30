"""
PromeTorch Neural Network Module
"""

from .._C.nn import (
    # C++ modules (used internally)
    Module as _CppModule,

    # Containers
    Sequential as _CppSequential,
    ModuleList as _CppModuleList,

    # Linear
    Linear as _CppLinear,

    # Activations
    ReLU as _CppReLU,
    ReLU6,
    LeakyReLU,
    PReLU,
    ELU,
    SELU,
    Sigmoid as _CppSigmoid,
    Tanh as _CppTanh,
    GELU as _CppGELU,
    SiLU as _CppSiLU,
    Mish,
    Softmax as _CppSoftmax,
    LogSoftmax,
    Softplus,
    Softsign,
    Hardtanh,
    Hardsigmoid,
    Hardswish,

    # Normalization
    BatchNorm1d as _CppBatchNorm1d,
    BatchNorm2d,
    LayerNorm as _CppLayerNorm,

    # Dropout
    Dropout as _CppDropout,

    # Convolution
    Conv2d,

    # Pooling
    MaxPool2d,
    AvgPool2d,

    # Sparse
    Embedding as _CppEmbedding,

    # Recurrent
    RNN,
    LSTM,
    GRU,

    # Loss
    MSELoss,
    CrossEntropyLoss,
    NLLLoss,
    BCELoss,
    L1Loss,

    # Reduction enum
    Reduction,

    # Submodules
    functional,
    utils,

    # Init functions (exposed via nn.init below)
    zeros_ as _zeros,
    ones_ as _ones,
    uniform_ as _uniform,
    normal_ as _normal,
    xavier_uniform_ as _xavier_uniform,
    kaiming_uniform_ as _kaiming_uniform,
    orthogonal_ as _orthogonal,
)

# Alias for functional
import prometorch.nn.functional as F


def _no_grad_ctx():
    """no_grad() context if available, else a null context (for in-place copy_)."""
    try:
        import prometorch as _pt
        return _pt.no_grad()
    except Exception:
        import contextlib
        return contextlib.nullcontext()


# ============================================================================
# Pure-Python Module base class
# ============================================================================
# The C++ Module can't track Python-level submodules/parameters,
# so we provide a pure-Python Module that PIR and other Python models use.

class Module:
    """
    Pure-Python nn.Module compatible with PromeTorch tensors.
    Supports parameters(), named_parameters(), children(), train/eval, etc.
    """
    def __init__(self):
        self._parameters = {}    # name -> Parameter or Tensor
        self._modules = {}       # name -> Module
        self._buffers = {}       # name -> Tensor (non-parameter)
        self._training = True

    def __setattr__(self, name, value):
        if name.startswith('_'):
            object.__setattr__(self, name, value)
            return

        # Check if it's a Parameter
        if isinstance(value, Parameter):
            self._parameters[name] = value
            object.__setattr__(self, name, value)
            return

        # Check if it's a Module (Python or C++), including ModuleList/ModuleDict
        if isinstance(value, (Module, _CppModule)):
            self._modules[name] = value
            object.__setattr__(self, name, value)
            return

        # Regular attribute
        object.__setattr__(self, name, value)

    def __getattr__(self, name):
        # Only called when normal lookup fails. torch exposes every registered
        # parameter as an attribute; the wrappers of C++ modules defined only
        # some of them by hand, so e.g. LayerNorm.weight / Conv2d.bias raised
        # AttributeError (audit PT-AUDIT-A07-027).
        if not name.startswith('_'):
            cpp = self.__dict__.get('_cpp')
            if cpp is not None and hasattr(cpp, 'named_parameters'):
                for pname, p in cpp.named_parameters():
                    if pname == name:
                        return p
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")

    def register_parameter(self, name, param):
        """Register a parameter with this module."""
        if param is not None and not isinstance(param, Parameter):
            raise TypeError(f"Expected Parameter or None, got {type(param)}")
        self._parameters[name] = param
        object.__setattr__(self, name, param)

    def register_buffer(self, name, tensor):
        """Register a buffer (non-parameter tensor)."""
        self._buffers[name] = tensor
        object.__setattr__(self, name, tensor)

    def parameters(self):
        """Return all parameters (recursively)."""
        params = []
        for name, p in self._parameters.items():
            if p is None:
                continue
            if isinstance(p, Parameter):
                params.append(p.data)
            else:
                params.append(p)

        for name, m in self._modules.items():
            if isinstance(m, Module):
                # Module subclasses (including ModuleList, ModuleDict) have their own parameters()
                params.extend(m.parameters())
            elif isinstance(m, _CppModule):
                for pp in m.parameters():
                    params.append(pp)
        return params

    def named_parameters(self, prefix=''):
        """Return all named parameters (recursively)."""
        result = []
        for name, p in self._parameters.items():
            if p is None:
                continue
            full_name = f"{prefix}{name}" if not prefix else f"{prefix}.{name}"
            if isinstance(p, Parameter):
                result.append((full_name, p.data))
            else:
                result.append((full_name, p))

        for name, m in self._modules.items():
            child_prefix = f"{prefix}{name}" if not prefix else f"{prefix}.{name}"
            if isinstance(m, Module):
                # Module subclasses (including ModuleList, ModuleDict) have their own named_parameters()
                result.extend(m.named_parameters(child_prefix))
            elif isinstance(m, _CppModule):
                for np_pair in m.named_parameters():
                    result.append((f"{child_prefix}.{np_pair[0]}", np_pair[1]))
        return result

    def children(self):
        """Return immediate child modules."""
        return list(self._modules.values())

    def named_children(self):
        """Return immediate named child modules."""
        return list(self._modules.items())

    def train(self, mode=True):
        """Set training mode."""
        self._training = mode
        for m in self._modules.values():
            if hasattr(m, 'train'):
                m.train(mode)
        return self

    def eval(self):
        """Set evaluation mode."""
        return self.train(False)

    def is_training(self):
        return self._training

    def zero_grad(self):
        """Zero all parameter gradients."""
        for p in self.parameters():
            # p.grad is now None until a gradient exists (no undefined sentinel),
            # and Tensor no longer exposes a .defined() attribute — a plain
            # None check is the correct guard (audit PT-AUDIT-A07-018).
            g = getattr(p, 'grad', None)
            if g is not None:
                g.zero_()

    def apply(self, fn):
        """Apply a function recursively to every submodule (including self)."""
        for name, m in self._modules.items():
            if hasattr(m, 'apply'):
                m.apply(fn)
        fn(self)
        return self

    def num_parameters(self, only_trainable=False):
        """Count total number of parameters."""
        total = 0
        for p in self.parameters():
            if only_trainable and hasattr(p, 'requires_grad') and not p.requires_grad:
                continue
            total += p.numel if isinstance(p.numel, int) else p.numel()
        return total

    def to(self, device_or_dtype):
        """Move all parameters and buffers to device/dtype."""
        for name, p in self._parameters.items():
            if isinstance(p, Parameter):
                p._data = p._data.to(device_or_dtype)
            else:
                self._parameters[name] = p.to(device_or_dtype)
        for name, buf in self._buffers.items():
            self._buffers[name] = buf.to(device_or_dtype)
            object.__setattr__(self, name, self._buffers[name])
        for m in self._modules.values():
            if hasattr(m, 'to'):
                m.to(device_or_dtype)
        return self

    def state_dict(self):
        """Return state dict."""
        state = {}
        # Wrappers around a C++ module (nn.LayerNorm, ...) keep their tensors in
        # self._cpp, which is not a registered child: without this the state
        # dict was empty and checkpoints silently lost those weights
        # (audit PT-AUDIT-A07-022).
        cpp = self.__dict__.get('_cpp')
        if cpp is not None and hasattr(cpp, 'state_dict'):
            state.update(cpp.state_dict())
        for name, p in self._parameters.items():
            if p is None:
                continue
            if isinstance(p, Parameter):
                state[name] = p.data
            else:
                state[name] = p
        for name, buf in self._buffers.items():
            state[name] = buf
        for mod_name, m in self._modules.items():
            if hasattr(m, 'state_dict'):
                child_state = m.state_dict()
                for k, v in child_state.items():
                    state[f"{mod_name}.{k}"] = v
        return state

    def _get_direct_parameter(self, name):
        """Get a direct reference to a parameter tensor that supports in-place update.

        For Python Parameters, returns the underlying _data tensor.
        For C++ modules, uses load_state_dict on the C++ module directly.
        Returns None if not found at this level.
        """
        if name in self._parameters:
            p = self._parameters[name]
            if isinstance(p, Parameter):
                return p._data
            return p
        if name in self._buffers:
            return self._buffers[name]
        return None

    def load_state_dict(self, state_dict, strict=True):
        """Load state dict, correctly updating C++ sub-module parameters."""
        # Split state_dict into own params and child params
        child_states = {}  # mod_name -> {param_name -> tensor}
        own_keys_loaded = set()

        # Tensors owned by a wrapped C++ module (see state_dict): hand them to
        # it.  Previously nn.Linear / nn.Embedding could not load their own
        # state_dict ("Missing key(s)") (audit PT-AUDIT-A07-022).
        cpp = self.__dict__.get('_cpp')
        if cpp is not None and hasattr(cpp, 'load_state_dict'):
            cpp_keys = set(cpp.state_dict().keys())
            cpp_sd = {k: v for k, v in state_dict.items() if k in cpp_keys}
            if strict and cpp_keys - set(cpp_sd):
                raise RuntimeError(f"Missing key(s) in state_dict: {sorted(cpp_keys - set(cpp_sd))}")
            if cpp_sd:
                cpp.load_state_dict(cpp_sd, strict)
            own_keys_loaded.update(cpp_sd.keys())

        for name, param in state_dict.items():
            if name in own_keys_loaded:
                continue
            # Check if this is a direct parameter/buffer of ours
            direct = self._get_direct_parameter(name)
            if direct is not None:
                direct.copy_(param)
                own_keys_loaded.add(name)
                continue

            # Otherwise it belongs to a child module: split "child.rest"
            parts = name.split('.', 1)
            if len(parts) == 2:
                child_name, rest = parts
                if child_name not in child_states:
                    child_states[child_name] = {}
                child_states[child_name][rest] = param
                own_keys_loaded.add(name)

        # Dispatch to child modules
        for child_name, child_sd in child_states.items():
            if child_name in self._modules:
                m = self._modules[child_name]
                if isinstance(m, Module):
                    m.load_state_dict(child_sd, strict=strict)
                elif isinstance(m, _CppModule):
                    # C++ modules have their own load_state_dict
                    m.load_state_dict(child_sd, strict)

        if strict:
            own_state = self.state_dict()
            missing = set(own_state.keys()) - own_keys_loaded
            unexpected = set(state_dict.keys()) - own_keys_loaded
            if missing:
                raise RuntimeError(f"Missing key(s) in state_dict: {missing}")
            if unexpected:
                raise RuntimeError(f"Unexpected key(s) in state_dict: {unexpected}")

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    def __repr__(self):
        lines = [f"{self.__class__.__name__}("]
        for name, m in self._modules.items():
            lines.append(f"  ({name}): {repr(m)}")
        lines.append(")")
        return "\n".join(lines)


# ============================================================================
# nn.Parameter — wraps a Tensor to mark it as a learnable parameter
# ============================================================================

class Parameter:
    """A Tensor that is a module parameter (requires_grad=True by default)."""
    def __init__(self, data, requires_grad=True):
        if requires_grad:
            data.requires_grad_(True)
        self._data = data
        self._requires_grad = requires_grad

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, value):
        self._data = value

    @property
    def requires_grad(self):
        return self._data.requires_grad

    @property
    def grad(self):
        return self._data.grad

    @property
    def shape(self):
        return self._data.shape

    @property
    def dtype(self):
        return self._data.dtype

    @property
    def device(self):
        return self._data.device

    def numel(self):
        return self._data.numel

    def dim(self):
        return self._data.dim

    def size(self, *args, **kwargs):
        return self._data.size(*args, **kwargs)

    def __repr__(self):
        return f"Parameter containing:\n{repr(self._data)}"

    # Delegate attribute access to the underlying tensor
    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        return getattr(self._data, name)


# ============================================================================
# nn.Identity — pass-through module
# ============================================================================

class Identity(Module):
    """A module that returns its input unchanged."""
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, x):
        return x


# ============================================================================
# Python-wrapped C++ modules (to work with our Python Module)
# ============================================================================

class Linear(Module):
    """Linear layer wrapping the C++ implementation."""
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self._cpp = _CppLinear(in_features, out_features, bias)
        # Expose weight/bias as module attributes for nn.init access
        self._in_features = in_features
        self._out_features = out_features

    @property
    def weight(self):
        return self._cpp.weight

    @weight.setter
    def weight(self, value):
        # The C++ Linear owns its weight storage, so true tying (shared storage)
        # is not expressible here.  The old setter silently dropped the
        # assignment (audit PT-AUDIT-A07-017): `head.weight = emb.weight` left
        # head.weight unchanged.  Copy the values in so the assignment is not a
        # silent no-op, and make clear it is a value copy, not a shared view.
        src = value.data if hasattr(value, "data") and not hasattr(value, "numpy") else value
        dst = self._cpp.weight
        if tuple(dst.shape) != tuple(src.shape):
            raise ValueError(
                f"cannot assign weight of shape {tuple(src.shape)} to Linear "
                f"weight of shape {tuple(dst.shape)}")
        import warnings as _w
        _w.warn("Linear.weight assignment copies values into the C++ weight storage; "
                "it does NOT create a shared (tied) parameter. Gradients/updates will "
                "not stay synchronised between the two modules.", stacklevel=2)
        with _no_grad_ctx():
            dst.copy_(src if tuple(src.shape) == tuple(dst.shape) else src)

    @property
    def bias(self):
        # torch: the bias Parameter, or None for Linear(..., bias=False)
        # (the wrapper had no `bias` attribute at all, audit PT-AUDIT-A07-027)
        return self._cpp.bias

    @property
    def in_features(self):
        return self._in_features

    @property
    def out_features(self):
        return self._out_features

    def forward(self, x):
        return self._cpp.forward(x)

    def parameters(self):
        return list(self._cpp.parameters())

    def named_parameters(self, prefix=''):
        result = []
        for name, p in self._cpp.named_parameters():
            full_name = f"{prefix}.{name}" if prefix else name
            result.append((full_name, p))
        return result

    def to(self, device_or_dtype):
        self._cpp.to(device_or_dtype)
        return self

    def train(self, mode=True):
        self._cpp.train(mode)
        return self

    def eval(self):
        self._cpp.eval()
        return self

    def state_dict(self):
        return self._cpp.state_dict()

    def __repr__(self):
        return f"Linear(in_features={self._in_features}, out_features={self._out_features})"


class Embedding(Module):
    """Embedding layer wrapping the C++ implementation."""
    def __init__(self, num_embeddings, embedding_dim, padding_idx=-1, max_norm=0.0, sparse=False):
        super().__init__()
        self._cpp = _CppEmbedding(num_embeddings, embedding_dim, padding_idx, max_norm, sparse)

    @property
    def weight(self):
        return self._cpp.weight

    def forward(self, x):
        return self._cpp.forward(x)

    def parameters(self):
        return list(self._cpp.parameters())

    def named_parameters(self, prefix=''):
        result = []
        for name, p in self._cpp.named_parameters():
            full_name = f"{prefix}.{name}" if prefix else name
            result.append((full_name, p))
        return result

    def to(self, device_or_dtype):
        self._cpp.to(device_or_dtype)
        return self

    def state_dict(self):
        return self._cpp.state_dict()


class LayerNorm(Module):
    """LayerNorm wrapping C++ implementation."""
    def __init__(self, normalized_shape, eps=1e-5, elementwise_affine=True):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = [normalized_shape]
        self._cpp = _CppLayerNorm(normalized_shape, eps, elementwise_affine)

    def forward(self, x):
        return self._cpp.forward(x)

    def parameters(self):
        return list(self._cpp.parameters())

    def named_parameters(self, prefix=''):
        result = []
        for name, p in self._cpp.named_parameters():
            full_name = f"{prefix}.{name}" if prefix else name
            result.append((full_name, p))
        return result

    def to(self, device_or_dtype):
        self._cpp.to(device_or_dtype)
        return self


class Dropout(Module):
    """Dropout wrapping C++ implementation."""
    def __init__(self, p=0.5, inplace=False):
        super().__init__()
        self._cpp = _CppDropout(p, inplace)

    def forward(self, x):
        return self._cpp.forward(x)

    def parameters(self):
        return []

    def named_parameters(self, prefix=''):
        return []

    def train(self, mode=True):
        self._cpp.train(mode)
        return self

    def eval(self):
        self._cpp.eval()
        return self


class ModuleList(Module):
    """Python ModuleList that tracks child modules."""
    def __init__(self, modules=None):
        super().__init__()
        self._module_list = []
        if modules is not None:
            for m in modules:
                self.append(m)

    def append(self, module):
        idx = len(self._module_list)
        self._module_list.append(module)
        self._modules[str(idx)] = module

    def __len__(self):
        return len(self._module_list)

    def __getitem__(self, idx):
        return self._module_list[idx]

    def __iter__(self):
        return iter(self._module_list)

    def parameters(self):
        params = []
        for m in self._module_list:
            if hasattr(m, 'parameters'):
                params.extend(m.parameters())
        return params

    def named_parameters(self, prefix=''):
        result = []
        for i, m in enumerate(self._module_list):
            child_prefix = f"{prefix}.{i}" if prefix else str(i)
            if hasattr(m, 'named_parameters'):
                result.extend(m.named_parameters(child_prefix))
        return result

    def to(self, device_or_dtype):
        for m in self._module_list:
            if hasattr(m, 'to'):
                m.to(device_or_dtype)
        return self

    def train(self, mode=True):
        for m in self._module_list:
            if hasattr(m, 'train'):
                m.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def state_dict(self):
        state = {}
        for i, m in enumerate(self._module_list):
            if hasattr(m, 'state_dict'):
                child_state = m.state_dict()
                for k, v in child_state.items():
                    state[f"{i}.{k}"] = v
        return state

    def apply(self, fn):
        """Apply a function recursively to every submodule."""
        for m in self._module_list:
            if hasattr(m, 'apply'):
                m.apply(fn)
        fn(self)
        return self

    def load_state_dict(self, state_dict, strict=True):
        """Load state dict into child modules."""
        child_states = {}
        for name, param in state_dict.items():
            parts = name.split('.', 1)
            if len(parts) == 2:
                idx_str, rest = parts
            else:
                idx_str, rest = name, None

            if idx_str not in child_states:
                child_states[idx_str] = {}
            if rest is not None:
                child_states[idx_str][rest] = param
            else:
                child_states[idx_str] = param

        for idx_str, child_sd in child_states.items():
            idx = int(idx_str)
            if idx < len(self._module_list):
                m = self._module_list[idx]
                if isinstance(child_sd, dict) and hasattr(m, 'load_state_dict'):
                    m.load_state_dict(child_sd, strict=strict)

    def __repr__(self):
        lines = ["ModuleList("]
        for i, m in enumerate(self._module_list):
            lines.append(f"  ({i}): {repr(m)}")
        lines.append(")")
        return "\n".join(lines)


# ============================================================================
# ModuleDict — dict-like container for modules
# ============================================================================

class ModuleDict(Module):
    """Dict-like container that tracks child modules by string keys."""
    def __init__(self, modules=None):
        super().__init__()
        if modules is not None:
            if isinstance(modules, dict):
                for key, mod in modules.items():
                    self[key] = mod
            else:
                for key, mod in modules:
                    self[key] = mod

    def __getitem__(self, key):
        return self._modules[key]

    def __setitem__(self, key, module):
        self._modules[key] = module

    def __delitem__(self, key):
        del self._modules[key]

    def __contains__(self, key):
        return key in self._modules

    def __len__(self):
        return len(self._modules)

    def __iter__(self):
        return iter(self._modules)

    def keys(self):
        return self._modules.keys()

    def values(self):
        return self._modules.values()

    def items(self):
        return self._modules.items()

    def update(self, modules):
        if isinstance(modules, dict):
            for key, mod in modules.items():
                self[key] = mod
        else:
            for key, mod in modules:
                self[key] = mod

    def pop(self, key, *args):
        return self._modules.pop(key, *args)

    def parameters(self):
        params = []
        for m in self._modules.values():
            if hasattr(m, 'parameters'):
                params.extend(m.parameters())
        return params

    def named_parameters(self, prefix=''):
        result = []
        for key, m in self._modules.items():
            child_prefix = f"{prefix}.{key}" if prefix else key
            if hasattr(m, 'named_parameters'):
                result.extend(m.named_parameters(child_prefix))
        return result

    def to(self, device_or_dtype):
        for m in self._modules.values():
            if hasattr(m, 'to'):
                m.to(device_or_dtype)
        return self

    def train(self, mode=True):
        for m in self._modules.values():
            if hasattr(m, 'train'):
                m.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def state_dict(self):
        state = {}
        for key, m in self._modules.items():
            if hasattr(m, 'state_dict'):
                child_state = m.state_dict()
                for k, v in child_state.items():
                    state[f"{key}.{k}"] = v
        return state

    def load_state_dict(self, state_dict, strict=True):
        child_states = {}
        for name, param in state_dict.items():
            parts = name.split('.', 1)
            if len(parts) == 2:
                child_name, rest = parts
            else:
                child_name, rest = name, None
            if child_name not in child_states:
                child_states[child_name] = {}
            if rest is not None:
                child_states[child_name][rest] = param

        for child_name, child_sd in child_states.items():
            if child_name in self._modules:
                m = self._modules[child_name]
                if isinstance(child_sd, dict) and hasattr(m, 'load_state_dict'):
                    m.load_state_dict(child_sd, strict=strict)

    def __repr__(self):
        lines = ["ModuleDict("]
        for key, m in self._modules.items():
            lines.append(f"  ({key}): {repr(m)}")
        lines.append(")")
        return "\n".join(lines)


# ============================================================================
# nn.init — initialization functions
# ============================================================================

class _InitModule:
    """nn.init namespace with initialization functions."""

    @staticmethod
    def orthogonal_(tensor, gain=1.0):
        """Orthogonal initialization."""
        return _orthogonal(tensor, gain)

    @staticmethod
    def normal_(tensor, mean=0.0, std=1.0):
        """Normal initialization."""
        return _normal(tensor, mean, std)

    @staticmethod
    def uniform_(tensor, a=0.0, b=1.0):
        """Uniform initialization."""
        return _uniform(tensor, a, b)

    @staticmethod
    def zeros_(tensor):
        """Fill with zeros."""
        return _zeros(tensor)

    @staticmethod
    def ones_(tensor):
        """Fill with ones."""
        return _ones(tensor)

    @staticmethod
    def xavier_uniform_(tensor, gain=1.0):
        """Xavier uniform initialization."""
        return _xavier_uniform(tensor, gain)

    @staticmethod
    def kaiming_uniform_(tensor, a=0.0, mode='fan_in', nonlinearity='leaky_relu'):
        """Kaiming uniform initialization."""
        return _kaiming_uniform(tensor, a, mode, nonlinearity)

init = _InitModule()


# Re-export activation modules as simple wrappers
class ReLU(Module):
    def __init__(self, inplace=False):
        super().__init__()
        self._cpp = _CppReLU(inplace)
    def forward(self, x):
        return self._cpp.forward(x)
    def parameters(self):
        return []
    def named_parameters(self, prefix=''):
        return []

class Sigmoid(Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x.sigmoid()
    def parameters(self):
        return []
    def named_parameters(self, prefix=''):
        return []

class Tanh(Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x.tanh()
    def parameters(self):
        return []
    def named_parameters(self, prefix=''):
        return []

class GELU(Module):
    def __init__(self, approximate='none'):
        super().__init__()
        self._cpp = _CppGELU(approximate)
    def forward(self, x):
        return self._cpp.forward(x)
    def parameters(self):
        return []
    def named_parameters(self, prefix=''):
        return []

class SiLU(Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        return x * x.sigmoid()
    def parameters(self):
        return []
    def named_parameters(self, prefix=''):
        return []

class Softmax(Module):
    def __init__(self, dim=-1):
        super().__init__()
        self._dim = dim
        self._cpp = _CppSoftmax(dim)
    def forward(self, x):
        return self._cpp.forward(x)
    def parameters(self):
        return []
    def named_parameters(self, prefix=''):
        return []


class BatchNorm1d(Module):
    """BatchNorm1d wrapping C++ implementation."""
    def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True, track_running_stats=True):
        super().__init__()
        self._cpp = _CppBatchNorm1d(num_features, eps, momentum, affine, track_running_stats)

    def forward(self, x):
        return self._cpp.forward(x)

    def parameters(self):
        return list(self._cpp.parameters())

    def named_parameters(self, prefix=''):
        result = []
        for name, p in self._cpp.named_parameters():
            full_name = f"{prefix}.{name}" if prefix else name
            result.append((full_name, p))
        return result

    def to(self, device_or_dtype):
        self._cpp.to(device_or_dtype)
        return self

    def train(self, mode=True):
        self._cpp.train(mode)
        return self

    def eval(self):
        self._cpp.eval()
        return self

    def state_dict(self):
        return self._cpp.state_dict()

    def __repr__(self):
        return repr(self._cpp)


# Export Sequential that works with our Python Module
class Sequential(Module):
    def __init__(self, *modules):
        super().__init__()
        for i, m in enumerate(modules):
            self._modules[str(i)] = m
        self._module_list = list(modules)

    def forward(self, x):
        for m in self._module_list:
            x = m(x)
        return x

    def parameters(self):
        params = []
        for m in self._module_list:
            if hasattr(m, 'parameters'):
                params.extend(m.parameters())
        return params


__all__ = [
    'Module',
    'Sequential',
    'ModuleList',
    'Linear',
    'ReLU',
    'ReLU6',
    'LeakyReLU',
    'PReLU',
    'ELU',
    'SELU',
    'Sigmoid',
    'Tanh',
    'GELU',
    'SiLU',
    'Mish',
    'Softmax',
    'LogSoftmax',
    'Softplus',
    'Softsign',
    'Hardtanh',
    'Hardsigmoid',
    'Hardswish',
    'BatchNorm1d',
    'BatchNorm2d',
    'LayerNorm',
    'Dropout',
    'Conv2d',
    'MaxPool2d',
    'AvgPool2d',
    'Embedding',
    'RNN',
    'LSTM',
    'GRU',
    'MSELoss',
    'CrossEntropyLoss',
    'NLLLoss',
    'BCELoss',
    'L1Loss',
    'Reduction',
    'functional',
    'utils',
    'F',
    'Parameter',
    'Identity',
    'ModuleDict',
    'init',
]
