"""
PromeTorch: A PyTorch-like Deep Learning Framework
"""

# Локальный fallback версии — не зависит от _C, чтобы `pip show prometorch`
# и базовый `import prometorch` работали даже когда _C extension падает
# на module-init bug.
__version__ = "0.1.0a1"

# Список символов которые мы expose'им из _C extension. Если _C не загрузится,
# каждый получит stub'ы что-то типа: вызов = понятное RuntimeError.
_C_SYMBOLS = (
    # Types
    "Tensor", "device", "DeviceType", "dtype", "TensorOptions",
    # Factory
    "tensor", "empty", "zeros", "ones", "full", "rand", "randn", "randint",
    "arange", "linspace", "eye",
    # Ops
    "cat", "stack", "split", "chunk", "mm", "bmm", "matmul", "dot",
    "sum", "mean", "max", "min", "sqrt", "exp", "log", "sin", "cos",
    "tanh", "sigmoid", "relu", "softmax", "clamp", "where",
    "cumsum", "rsqrt", "norm", "topk", "sort", "zeros_like", "ones_like",
    "from_numpy", "nan_to_num", "isinf", "isnan", "isfinite",
    "multinomial", "einsum",
    # Same ops as the Tensor methods / operators, all autograd-aware (audit A07).
    # (`abs`/`pow` and builtin-named dtype aliases are served by the module
    # __getattr__ below so they do not shadow Python builtins inside this file.)
    "add", "sub", "mul", "div", "neg", "mv",
    "reshape", "flatten", "transpose", "permute", "unsqueeze", "squeeze",
    "var", "std", "argmax", "argmin", "log_softmax",
    "gather", "scatter", "masked_fill",
    # dtypes
    "float32", "float64", "float16", "bfloat16", "int8", "int16", "int32",
    "int64", "uint8", "complex64", "complex128",
    # Autograd
    "is_grad_enabled", "set_grad_enabled", "backward", "grad",
    # Serialization
    "save", "load", "save_state_dict", "load_state_dict",
    # CUDA
    "cuda_is_available", "cuda_device_count",
    "set_float32_matmul_precision", "get_float32_matmul_precision",
)

# Defensive import: _C может упасть с RuntimeError на module-init из-за
# pre-existing bug в pybind11 bindings (Tensor.h:190 Check failed: defined()).
# В этом случае выдаём warning, но НЕ роняем `import prometorch` — pure-Python
# части пакета остаются доступны.
_C_AVAILABLE = False
_C_ERROR = None


def _check_cpu():
    """The x86-64 extension uses AVX2 and FMA: say so instead of dying with an illegal instruction."""
    import platform
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return
    try:
        if platform.system() == "Linux":
            with open("/proc/cpuinfo") as f:
                flags = next((line.split() for line in f if line.startswith("flags")), None)
            enough = flags is None or ("avx2" in flags and "fma" in flags)
        elif platform.system() == "Windows":
            import ctypes
            old_windows = int(platform.version().split(".")[0]) < 10   # does not know about feature 40
            enough = old_windows or bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))
        else:
            return
    except OSError:
        return
    if not enough:
        raise ImportError("this processor has no AVX2/FMA, which this build of prometorch requires")


try:
    _check_cpu()
    from . import _C as _C_module  # noqa: F401
    # Pull all symbols into prometorch namespace
    for _sym in _C_SYMBOLS:
        if hasattr(_C_module, _sym):
            globals()[_sym] = getattr(_C_module, _sym)
    # Override __version__ from _C if it has one (canonical source)
    if hasattr(_C_module, "__version__"):
        __version__ = _C_module.__version__
    # Internal aliases for grad context managers (Python wrappers ниже)
    _CppNoGrad = getattr(_C_module, "no_grad", None)
    _CppEnableGrad = getattr(_C_module, "enable_grad", None)
    _C_AVAILABLE = True
except (ImportError, RuntimeError) as _err:
    _C_ERROR = str(_err)
    import warnings as _w
    import sys as _sys
    import types as _types
    _w.warn(
        f"prometorch._C C++ extension failed to load: {_err}\n"
        f"Pure-Python parts of prometorch остаются доступны, но операции "
        f"над тензорами (prometorch.tensor, prometorch.zeros и т.д.) "
        f"бросят RuntimeError при вызове. Чтобы починить — пересобери wheel:\n"
        f"  pip install --force-reinstall --no-binary prometorch prometorch",
        stacklevel=2,
    )
    # КРИТИЧНО: пометить prometorch._C как загруженный stub'ом в sys.modules.
    # Без этого submodules (prometorch.nn, .optim, .data) сами будут делать
    # `from prometorch._C import ...`, Python не находит модуль в кэше,
    # пытается load снова → pybind11 видит уже зарегистрированные типы
    # (DeviceType, Tensor) после частичного init и кричит
    # "DeviceType already registered!". Подменяем stub'ом чтобы reload не
    # происходил.
    _C_stub = _types.ModuleType("prometorch._C")
    _C_stub.__doc__ = f"PromeTorch _C stub (failed to load: {_err})"
    _sys.modules["prometorch._C"] = _C_stub
    # Stub'ы для всех _C symbols так чтобы `from prometorch import tensor`
    # давало доступный объект который при вызове сообщает понятное сообщение.
    def _make_stub(_name):
        def _stub(*_a, **_kw):
            raise RuntimeError(
                f"prometorch.{_name}: _C extension недоступен ({_C_ERROR}). "
                f"Пересобери wheel или ставь через `pip install --no-binary prometorch prometorch`."
            )
        _stub.__name__ = _name
        return _stub
    for _sym in _C_SYMBOLS:
        globals().setdefault(_sym, _make_stub(_sym))
    # Минимально нужны для остального кода файла
    is_grad_enabled = globals().get("is_grad_enabled", lambda: False)
    set_grad_enabled = globals().get("set_grad_enabled", lambda _x: None)
    cuda_is_available = globals().get("cuda_is_available", lambda: False)
    cuda_device_count = globals().get("cuda_device_count", lambda: 0)
    _CppNoGrad = None
    _CppEnableGrad = None


# Names that would shadow Python builtins if placed in this module's globals
# (torch.bool / torch.float / torch.abs ...) are resolved lazily (PEP 562).
_BUILTIN_NAMED_ALIASES = {
    "bool": "bool", "float": "float", "double": "double", "half": "half",
    "long": "long", "int": "int32", "short": "int16", "abs": "abs", "pow": "pow",
}


def __getattr__(name):
    target = _BUILTIN_NAMED_ALIASES.get(name)
    if target is not None:
        _cm = globals().get("_C_module")
        if _cm is not None and hasattr(_cm, target):
            return getattr(_cm, target)
    raise AttributeError(f"module 'prometorch' has no attribute '{name}'")


# PyTorch-compatible .pt/.pth (ZIP+pickle) save/load — optional.
try:
    from ._pytorch_io import save_pytorch, load_pytorch
except ImportError:
    def save_pytorch(*_a, **_k):
        raise RuntimeError("save_pytorch: _C extension lacks this binding; rebuild.")
    def load_pytorch(*_a, **_k):
        raise RuntimeError("load_pytorch: _C extension lacks this binding; rebuild.")

# Import submodules. These may fail on stale builds where the C extension is
# missing newer symbols (e.g. BatchNorm1d). We swallow the error so that
# core ops and helpers like ``prometorch.transformers_compat`` remain
# usable; ``prometorch.nn`` will simply be unavailable until the C
# extension is rebuilt.
try:
    from . import nn
except ImportError as _e:
    import warnings as _w
    _w.warn(f"prometorch.nn unavailable: {_e}. Rebuild the _C extension.")
try:
    from . import optim
except ImportError as _e:
    import warnings as _w
    _w.warn(f"prometorch.optim unavailable: {_e}. Rebuild the _C extension.")
try:
    from . import data
except ImportError as _e:
    import warnings as _w
    _w.warn(f"prometorch.data unavailable: {_e}. Rebuild the _C extension.")

# ----------------------------------------------------------------------------
# New submodules: lazy imports so a pre-existing _C.pyd without
# bindings_new.cpp still lets `import prometorch` succeed. Each submodule
# provides its own Python-level fallback for the missing C++ symbols.
# ----------------------------------------------------------------------------
def _lazy_import(_name: str):
    import importlib as _il
    try:
        return _il.import_module(f"prometorch.{_name}")
    except Exception as _e:
        import warnings as _w
        _w.warn(f"prometorch.{_name} unavailable: {_e}")
        return None

# Eagerly attach each as an attribute so `pt.nn.parallel` etc. work without
# the caller doing a separate `import`.
for _sub in ("distributed", "trainer", "onnx", "mlir", "mobile",
             "jit", "vision", "quantization", "serve"):
    _mod = _lazy_import(_sub)
    if _mod is not None:
        globals()[_sub] = _mod

# nn.parallel attaches to the nn submodule. On stale _C builds where
# prometorch.nn's own __init__.py fails, create a lightweight placeholder
# module so pt.nn.parallel remains accessible.
try:
    import importlib as _il
    import types as _types
    import sys as _sys
    if "nn" not in globals() or globals().get("nn") is None:
        _nn_stub = _types.ModuleType("prometorch.nn")
        _nn_stub.__path__ = [__import__('os').path.join(
            __import__('os').path.dirname(__file__), "nn")]
        _sys.modules.setdefault("prometorch.nn", _nn_stub)
        globals()["nn"] = _nn_stub
    try:
        _parallel = _il.import_module("prometorch.nn.parallel")
        setattr(globals()["nn"], "parallel", _parallel)
    except Exception as _pe:
        import warnings as _w
        _w.warn(f"prometorch.nn.parallel unavailable: {_pe}")
except Exception as _e:
    import warnings as _w
    _w.warn(f"prometorch.nn.parallel setup failed: {_e}")

# Replace the base `autograd` namespace with the new submodule that offers
# jvp / vmap / forward-mode AD alongside the existing backward helpers.
try:
    import importlib as _il
    autograd = _il.import_module("prometorch.autograd")
    # Re-expose low-level backward/grad for convenience.
    from ._C import backward as _cpp_backward, grad as _cpp_grad  # noqa: F401
    setattr(autograd, "backward", _cpp_backward)
    setattr(autograd, "grad", _cpp_grad)
except Exception as _e:
    import warnings as _w
    _w.warn(f"prometorch.autograd extended API unavailable: {_e}")

# Convenience
cuda = type('cuda', (), {
    'is_available': staticmethod(cuda_is_available),
    'device_count': staticmethod(cuda_device_count),
})()

# ============================================================================
# Autograd grad-mode context managers / decorators (BUG-C9 fix)
# ============================================================================
# These talk to the C++ singleton torch::autograd::GradMode via the
# `set_grad_enabled` / `is_grad_enabled` pybind module-level functions, which
# in turn flip the same thread_local flag that every `*_autograd` wrapper in
# torch/csrc/autograd/autograd.h consults through `compute_requires_grad()`
# (see torch/csrc/autograd/node.h:463-476). When grad mode is off, no
# Function node is attached, so no graph is built — exactly matching PyTorch.
#
# THREAD-SAFETY NOTE: GradMode storage is `static thread_local bool` in
# torch/csrc/autograd/grad_mode.cpp:18, so each *C++* thread sees its own
# flag. Python threads are 1:1 with OS threads on CPython, so spawning a
# `threading.Thread` inside a `with no_grad():` block will NOT inherit the
# disabled state — the new thread starts with grad enabled. This matches
# PyTorch's documented semantics. If you need a no_grad block to cover code
# that crosses threads, re-enter the context inside the worker.

_cpp_set_grad_enabled = set_grad_enabled  # the C++ function (or the stub)


class _GradModeContextDecorator:
    """Base for no_grad / enable_grad: works as both context manager and
    decorator. Stack-safe (each __enter__ saves the previous state and
    __exit__ restores it), so nesting `with no_grad(): with enable_grad(): ...`
    behaves correctly."""

    _target_mode: bool = False  # subclasses override

    def __init__(self):
        # Use a list as a stack so a single instance can be reused multiple
        # times (`g = no_grad(); with g: ...; with g: ...`) — matches PyTorch.
        self._prev_stack = []

    def __enter__(self):
        self._prev_stack.append(is_grad_enabled())
        _cpp_set_grad_enabled(self._target_mode)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._prev_stack:
            _cpp_set_grad_enabled(self._prev_stack.pop())
        return False  # do not suppress exceptions

    def __call__(self, func):
        """Allow usage as @no_grad() / @enable_grad() decorator."""
        import functools
        cls = type(self)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            # Build a fresh instance per-call so concurrent calls of the
            # decorated function don't share the prev-stack.
            with cls():
                return func(*args, **kwargs)
        return wrapper


class no_grad(_GradModeContextDecorator):
    """Context-manager / decorator that disables autograd graph construction.

    Inside a ``with no_grad():`` block, every C++ ``*_autograd`` wrapper
    short-circuits via ``compute_requires_grad()`` (which checks
    ``GradMode::is_enabled()``) and skips attaching a backward Function. The
    resulting tensors have no grad_fn and no requires_grad flag, so no
    graph memory is held.

    Examples::

        with prometorch.no_grad():
            y = model(x)            # no graph built

        @prometorch.no_grad()
        def predict(model, x):
            return model(x)
    """
    _target_mode = False


class enable_grad(_GradModeContextDecorator):
    """Context-manager / decorator that (re-)enables autograd graph
    construction. Useful for forcing grad inside an outer ``no_grad`` scope.

    Example::

        with prometorch.no_grad():
            with prometorch.enable_grad():
                y = model(x)        # graph IS built here
    """
    _target_mode = True


class set_grad_enabled:  # noqa: N801 (torch name)
    """``set_grad_enabled(mode)`` as in torch: applies ``mode`` immediately
    (plain call) and, used as ``with set_grad_enabled(mode):``, restores the
    previous mode on exit. The bare C++ function returned None, so the context
    manager form raised TypeError (audit PT-AUDIT-A07-048)."""

    def __init__(self, mode):
        self._prev = bool(is_grad_enabled())
        _cpp_set_grad_enabled(bool(mode))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        _cpp_set_grad_enabled(self._prev)
        return False

def compile(model, **kwargs):  # no-op if _C doesn't support it
    """Compile a model for fast inference using PromePile JIT.

    Traces the model's forward pass on first call and then executes via
    pre-allocated buffers with fused ops. No autograd overhead.

    Supported layers: Linear, ReLU, Sigmoid, Tanh, GELU, SiLU, Softmax,
    BatchNorm1d, Sequential containers.

    Usage::

        model = torch.nn.Sequential(
            torch.nn.Linear(784, 256),
            torch.nn.ReLU(),
            torch.nn.Linear(256, 10),
        )
        compiled = torch.compile(model)
        output = compiled(input_tensor)  # first call traces, subsequent calls are fast

    Args:
        model: An nn.Module to compile.
        **kwargs: Optional compilation hints (currently unused, reserved for future).

    Returns:
        A CompiledModule wrapper. Calling it with a tensor traces on the first
        invocation and then executes the optimized graph on subsequent calls
        with the same input shape.
    """
    try:
        from ._C import compile as _compile_raw
        return _compile_raw(model, **kwargs)
    except ImportError:
        return model  # no-op fallback


def manual_seed(seed: int):
    """Set the random seed for reproducibility.

    Seeds Python's ``random``, the C++ default generator (rand/randn/randint)
    and the C library ``rand()`` used by ``nn.init`` / ``multinomial``.
    Previously only Python's ``random`` was seeded, so ``manual_seed`` had no
    effect on any prometorch tensor (audit PT-AUDIT-A07-012).
    """
    import random
    random.seed(seed)
    _cm = globals().get("_C_module")
    if _cm is not None and hasattr(_cm, "manual_seed"):
        _cm.manual_seed(int(seed))


# ============================================================================
# AMP (Automatic Mixed Precision) — thin wrappers over the C++ torch::amp
# ============================================================================
# prometorch.amp.autocast switches the same thread-local state that the C++
# Linear / Conv2d autocast preamble reads (python/csrc/amp_bindings.cpp);
# prometorch.amp.GradScaler is torch::amp::GradScaler: real loss scaling,
# per-optimizer inf/nan skip, dynamic backoff/growth, state_dict.
# Limitation (explicit, not silent): PromeTorch has no Half/BFloat16 compute
# kernels for Linear/Conv2d, so ops reached under an enabled lower-precision
# autocast raise instead of quietly running in FP32.

def _amp_c():
    _mod = globals().get("_C_module")
    if not _C_AVAILABLE or _mod is None or not hasattr(_mod, "amp"):
        raise RuntimeError(
            "prometorch.amp requires the _C extension with AMP bindings "
            f"(_C error: {_C_ERROR or 'amp bindings missing, rebuild _C'})")
    return _mod.amp


def _amp_device_type(device_type):
    if isinstance(device_type, str):
        name = device_type.split(":", 1)[0].strip().lower()
    else:
        dev_t = getattr(device_type, "type", device_type)   # prometorch.device -> DeviceType
        name = str(getattr(dev_t, "name", dev_t)).lower()
    if name not in ("cuda", "cpu"):
        raise RuntimeError(
            f"User specified an unsupported autocast device_type '{device_type}' "
            "(supported: 'cuda', 'cpu')")
    return name


def _amp_lowp_dtypes():
    _amp_c()                                   # raises without _C
    _dt = globals()["_C_module"].dtype
    return {"float16": _dt.float16, "half": _dt.float16, "bfloat16": _dt.bfloat16}


class _AutocastContext:
    """``prometorch.amp.autocast(device_type, dtype=None, enabled=True, cache_enabled=None)``

    Context manager / decorator mirroring ``torch.autocast``: on entry it saves
    and sets the C++ thread-local autocast state of ``device_type`` ('cuda' or
    'cpu'), on exit (also on exceptions) it restores it. Default dtype is
    float16 for 'cuda' and bfloat16 for 'cpu'; any other dtype disables autocast
    with a warning, as in PyTorch. ``cache_enabled`` is accepted for API
    compatibility (there is no cast cache).
    """

    def __init__(self, device_type='cuda', dtype=None, enabled=True, cache_enabled=None):
        import warnings as _w
        amp_c = _amp_c()                        # fail loudly without _C: never a silent no-op
        self.device = _amp_device_type(device_type)
        lowp = _amp_lowp_dtypes()
        if dtype is None:
            dtype = lowp["float16"] if self.device == "cuda" else lowp["bfloat16"]
        elif isinstance(dtype, str):
            if dtype not in lowp:
                raise ValueError(f"autocast: unknown dtype name '{dtype}'")
            dtype = lowp[dtype]
        self.fast_dtype = dtype
        self._enabled = bool(enabled)
        if self._enabled and dtype not in (lowp["float16"], lowp["bfloat16"]):
            _w.warn(f"In {self.device} autocast, but the target dtype {dtype} is not supported. "
                    "Disabling autocast (supported: float16, bfloat16).", stacklevel=2)
            self._enabled = False
        if self._enabled and self.device == "cuda" and not cuda_is_available():
            _w.warn("User provided device_type of 'cuda', but CUDA is not available. Disabling",
                    stacklevel=2)
            self._enabled = False
        self._amp_c = amp_c
        self._prev = []

    def __enter__(self):
        c = self._amp_c
        self._prev.append((c.is_autocast_enabled(self.device), c.get_autocast_dtype(self.device)))
        c.set_autocast_dtype(self.device, self.fast_dtype)
        c.set_autocast_enabled(self.device, self._enabled)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._prev:
            enabled, dtype = self._prev.pop()
            self._amp_c.set_autocast_dtype(self.device, dtype)
            self._amp_c.set_autocast_enabled(self.device, enabled)
        return False  # never swallow exceptions

    def __call__(self, func):
        import functools
        device, dtype, enabled = self.device, self.fast_dtype, self._enabled

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            with _AutocastContext(device, dtype=dtype, enabled=enabled):
                return func(*args, **kwargs)
        return wrapper


class _GradScaler:
    """``prometorch.amp.GradScaler`` — the C++ ``torch::amp::GradScaler``.

    ``scale(loss)`` multiplies by the current scale (graph preserved);
    ``unscale_(opt)`` divides the optimizer's gradients by the scale in place of
    ``param.grad`` and records inf/nan per optimizer; ``step(opt)`` skips
    ``opt.step()`` when that optimizer's gradients are not finite;
    ``update()`` backs off if any optimizer overflowed, else grows after
    ``growth_interval`` finite iterations. Works for gradients on CPU (Float,
    Double, Half, BFloat16) and CUDA (Float). ``device`` is accepted for API
    compatibility; the scaler follows the device of each gradient.
    """

    def __init__(self, device='cuda', init_scale=2.0 ** 16, growth_factor=2.0,
                 backoff_factor=0.5, growth_interval=2000, enabled=True):
        self._device = device
        self._enabled = bool(enabled)
        self._impl = _amp_c().GradScaler(float(init_scale), float(growth_factor),
                                         float(backoff_factor), int(growth_interval),
                                         self._enabled)

    def scale(self, outputs):
        if isinstance(outputs, (list, tuple)):
            return type(outputs)(self.scale(o) for o in outputs)
        return self._impl.scale(outputs)

    def unscale_(self, optimizer):
        self._impl.unscale_(optimizer)

    def step(self, optimizer, *args, **kwargs):
        if args or kwargs:
            raise TypeError("GradScaler.step: optimizer closures/arguments are not supported "
                            "by prometorch optimizers")
        self._impl.step(optimizer)
        return None

    def update(self, new_scale=None):
        if new_scale is not None and not isinstance(new_scale, (int, float)):
            new_scale = float(new_scale.item()) if hasattr(new_scale, "item") else float(new_scale)
        self._impl.update(new_scale)

    def get_scale(self):
        return self._impl.get_scale() if self._enabled else 1.0

    def is_enabled(self):
        return self._enabled

    def found_inf(self):
        return self._impl.found_inf()

    def get_growth_factor(self):
        return self._impl.get_growth_factor()

    def set_growth_factor(self, new_factor):
        self._impl.set_growth_factor(float(new_factor))

    def get_backoff_factor(self):
        return self._impl.get_backoff_factor()

    def set_backoff_factor(self, new_factor):
        self._impl.set_backoff_factor(float(new_factor))

    def get_growth_interval(self):
        return self._impl.get_growth_interval()

    def set_growth_interval(self, new_interval):
        self._impl.set_growth_interval(int(new_interval))

    def state_dict(self):
        return dict(self._impl.state_dict()) if self._enabled else {}

    def load_state_dict(self, state_dict):
        if not self._enabled:
            return
        if len(state_dict) == 0:
            raise RuntimeError("The source state dict is empty, possibly because it was saved "
                               "from a disabled instance of GradScaler.")
        self._impl.load_state_dict(dict(state_dict))


def _amp_is_autocast_enabled(device_type='cuda'):
    return _amp_c().is_autocast_enabled(_amp_device_type(device_type))


def _amp_get_autocast_dtype(device_type='cuda'):
    return _amp_c().get_autocast_dtype(_amp_device_type(device_type))


# Create amp submodule
class _AmpModule:
    autocast = _AutocastContext
    GradScaler = _GradScaler
    is_autocast_enabled = staticmethod(_amp_is_autocast_enabled)
    get_autocast_dtype = staticmethod(_amp_get_autocast_dtype)

amp = _AmpModule()


__all__ = [
    # Core
    'Tensor',
    'device',
    'DeviceType',
    'dtype',
    'TensorOptions',

    # Factory
    'tensor',
    'empty',
    'zeros',
    'ones',
    'full',
    'rand',
    'randn',
    'randint',
    'arange',
    'linspace',
    'eye',

    # Ops
    'cat',
    'stack',
    'split',
    'chunk',
    'mm',
    'bmm',
    'matmul',
    'dot',
    'sum',
    'mean',
    'max',
    'min',
    'sqrt',
    'exp',
    'log',
    'sin',
    'cos',
    'tanh',
    'sigmoid',
    'relu',
    'softmax',
    'clamp',
    'where',

    # New ops
    'cumsum',
    'rsqrt',
    'norm',
    'topk',
    'sort',
    'zeros_like',
    'ones_like',
    'from_numpy',
    'nan_to_num',
    'isinf',
    'isnan',
    'isfinite',
    'multinomial',
    'einsum',
    'compile',
    # 'CompiledModule',  # requires rebuilt _C.so

    # Autograd
    'no_grad',
    'enable_grad',
    'is_grad_enabled',
    'set_grad_enabled',
    'backward',
    'grad',

    # Serialization
    'save',
    'load',
    'save_state_dict',
    'load_state_dict',
    'save_pytorch',
    'load_pytorch',

    # CUDA
    'cuda',

    # AMP
    'amp',

    # Submodules
    'nn',
    'optim',
    'data',
    'distributed',
    'trainer',
    'onnx',
    'mlir',
    'mobile',
    'jit',
    'vision',
    'quantization',
    'autograd',
    'serve',

    # Utils
    'manual_seed',
    '__version__',
]
