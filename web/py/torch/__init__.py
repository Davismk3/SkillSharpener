"""A small stand-in for PyTorch, built on NumPy, for the web app's code runner (real PyTorch can't run in the
browser). Tensors, autograd (.backward()), einsum, common nn layers, losses and optimizers behave like torch
on the CPU. Not everything is here: when something is missing you get an error saying so.

Copied to web/py/torch/ by tools/build_web.py. The desktop app uses the real torch."""
import builtins
import collections
import math
import pickle
import string

import numpy as np

__version__ = "2.0-standin"
_py_float, _py_int, _py_bool = builtins.float, builtins.int, builtins.bool


# ---------------------------------------------------------------- dtypes, devices, sizes

class dtype:
    def __init__(self, name, np_type):
        self.name, self.np = name, np.dtype(np_type)
        self.is_floating_point = self.np.kind == "f"
        self.is_complex = False
        self.itemsize = self.np.itemsize

    def __repr__(self):
        return "torch." + self.name


float32 = dtype("float32", np.float32)
float64 = dtype("float64", np.float64)
float16 = dtype("float16", np.float16)
bfloat16 = float32  # NumPy has no bfloat16; close enough for trying things
int64 = dtype("int64", np.int64)
int32 = dtype("int32", np.int32)
int16 = dtype("int16", np.int16)
int8 = dtype("int8", np.int8)
uint8 = dtype("uint8", np.uint8)
bool = dtype("bool", np.bool_)  # noqa: A001  (torch.bool)
float, double, half = float32, float64, float16  # noqa: A001
long, int, short = int64, int32, int16  # noqa: A001
_DTYPES = {d.np: d for d in (float32, float64, float16, int64, int32, int16, int8, uint8, bool)}


def _torch_dtype(np_dtype):
    np_dtype = np.dtype(np_dtype)
    if np_dtype in _DTYPES:
        return _DTYPES[np_dtype]
    return float32 if np_dtype.kind == "f" else int64


def _np_dtype(d):
    if d is None:
        return None
    if isinstance(d, dtype):
        return d.np
    if d is builtins.float:
        return np.dtype(np.float32)
    if d is builtins.int:
        return np.dtype(np.int64)
    if d is builtins.bool:
        return np.dtype(np.bool_)
    return np.dtype(d)


class device:
    def __init__(self, type="cpu", index=None):  # noqa: A002
        if isinstance(type, device):
            type, index = type.type, type.index
        if ":" in str(type):
            type, index = str(type).split(":")
            index = _py_int(index)
        self.type, self.index = str(type), index

    def __repr__(self):
        return f"device(type='{self.type}')" if self.index is None else f"device(type='{self.type}', index={self.index})"

    def __str__(self):
        return self.type if self.index is None else f"{self.type}:{self.index}"

    def __eq__(self, other):
        return str(self) == str(device(other)) if isinstance(other, (str, device)) else NotImplemented

    def __hash__(self):
        return hash(str(self))


_CPU = device("cpu")


def _check_device(d):
    if d is None:
        return
    name = str(d.type if isinstance(d, device) else d).split(":")[0]
    if name != "cpu":
        raise RuntimeError(f"no '{name}' device in the browser: this stand-in only runs on the CPU "
                           "(use: device = 'cuda' if torch.cuda.is_available() else 'cpu')")


class Size(tuple):
    def __repr__(self):
        return f"torch.Size({list(self)})"

    def numel(self):
        return _py_int(np.prod(self, dtype=np.int64))

    def __getitem__(self, key):
        result = tuple.__getitem__(self, key)
        return Size(result) if isinstance(key, slice) else result


class _Namespace:
    def __init__(self, **items):
        self.__dict__.update(items)


cuda = _Namespace(is_available=lambda: False, device_count=lambda: 0, manual_seed=lambda seed: None,
                  manual_seed_all=lambda seed: None, empty_cache=lambda: None)
backends = _Namespace(mps=_Namespace(is_available=lambda: False, is_built=lambda: False),
                      cudnn=_Namespace(benchmark=False, deterministic=False, enabled=False))
pi, e, inf, nan = math.pi, math.e, math.inf, math.nan


def finfo(d=None):
    info = np.finfo(_np_dtype(d or float32))
    return _Namespace(eps=_py_float(info.eps), max=_py_float(info.max), min=_py_float(info.min),
                      tiny=_py_float(info.tiny), bits=info.bits, dtype=str(info.dtype))


def iinfo(d):
    info = np.iinfo(_np_dtype(d))
    return _Namespace(max=_py_int(info.max), min=_py_int(info.min), bits=info.bits, dtype=str(info.dtype))


def get_default_dtype():
    return float32


def set_default_dtype(d):
    if d is not float32:
        raise NotImplementedError("the browser stand-in only supports float32 as the default dtype")


# ---------------------------------------------------------------- grad mode

_grad_enabled = [True]


class _GradMode:
    def __init__(self, enabled):
        self.enabled = enabled

    def __enter__(self):
        self.prev = _grad_enabled[0]
        _grad_enabled[0] = self.enabled

    def __exit__(self, *exc):
        _grad_enabled[0] = self.prev
        return False

    def __call__(self, function):  # used as a decorator
        def wrapper(*args, **kwargs):
            with _GradMode(self.enabled):
                return function(*args, **kwargs)
        wrapper.__name__ = getattr(function, "__name__", "wrapper")
        return wrapper


def no_grad(function=None):
    return _GradMode(False)(function) if callable(function) else _GradMode(False)


def enable_grad(function=None):
    return _GradMode(True)(function) if callable(function) else _GradMode(True)


def inference_mode(mode=True):
    if callable(mode):
        return _GradMode(False)(mode)
    return _GradMode(not mode)


def set_grad_enabled(mode):
    _grad_enabled[0] = _py_bool(mode)
    return _GradMode(_py_bool(mode))


def is_grad_enabled():
    return _grad_enabled[0]


# ---------------------------------------------------------------- random numbers

_rng = [np.random.default_rng()]


class Generator:
    def __init__(self, device="cpu"):  # noqa: A002
        self.rng = np.random.default_rng()

    def manual_seed(self, seed):
        self.rng = np.random.default_rng(seed)
        return self


def manual_seed(seed):
    _rng[0] = np.random.default_rng(seed)
    return Generator().manual_seed(seed)


def seed():
    _rng[0] = np.random.default_rng()


def _gen(generator):
    return generator.rng if generator is not None else _rng[0]


# ---------------------------------------------------------------- helpers

def _fix(result, *inputs):
    """NumPy turns int64 * float into float64; torch keeps float32 unless an input was float64."""
    result = np.asarray(result)
    if result.dtype == np.float64 and not builtins.any(isinstance(a, np.ndarray) and a.dtype == np.float64 for a in inputs):
        return result.astype(np.float32)
    return result


def _float_of(a):
    """Float version of an array (int tensors become float32 for things like exp)."""
    return a if a.dtype.kind == "f" else a.astype(np.float32)


def _unbroadcast(g, shape):
    """Sum a gradient back down to the shape of an input that was broadcast."""
    g = np.asarray(g)
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and g.shape[axis] != 1:
            g = g.sum(axis=axis, keepdims=True)
    return g.reshape(shape)


def _size_args(args):
    if len(args) == 1 and isinstance(args[0], (tuple, list, Size)):
        return tuple(_py_int(n) for n in args[0])
    return tuple(_py_int(n) for n in args)


def _dims(dim, ndim):
    if dim is None:
        return None
    dims = dim if isinstance(dim, (tuple, list)) else (dim,)
    out = []
    for d in dims:
        d = _py_int(d)
        if not -builtins.max(ndim, 1) <= d < builtins.max(ndim, 1):
            raise IndexError(f"Dimension out of range (expected to be in range of [{-builtins.max(ndim, 1)}, "
                             f"{builtins.max(ndim, 1) - 1}], but got {d})")
        out.append(d % ndim if ndim else 0)
    return tuple(out)


def _as(x, like=None):
    """Anything -> Tensor (no grad). A plain number next to a tensor takes that tensor's dtype."""
    if isinstance(x, Tensor):
        return x
    if like is not None and isinstance(x, (_py_int, _py_float, np.number)) and not isinstance(x, _py_bool):
        return _wrap(np.asarray(x, dtype=like._a.dtype if like._a.dtype.kind == "f" else None))
    return tensor(x)


def _arr(x):
    return x._a if isinstance(x, Tensor) else x


def _wrap(a, requires_grad=False):
    t = Tensor.__new__(Tensor)
    t._a = np.asarray(a)
    t.requires_grad = requires_grad
    t.grad = None
    t._ctx = None
    t._retain = False
    return t


def _make(a, parents, backward, name):
    """A new tensor from an operation; remembers how to send gradients back to its parents."""
    out = _wrap(a)
    if _grad_enabled[0] and builtins.any(isinstance(p, Tensor) and p.requires_grad for p in parents):
        out.requires_grad = True
        out._ctx = (parents, backward, name)
    return out


class _GradFn:
    def __init__(self, name, ctx):
        self.name = name
        self._ctx = ctx

    def name_(self):
        return self.name

    def __repr__(self):
        return f"<{self.name}Backward0 object>"

    @property
    def next_functions(self):
        return tuple((_GradFn(p._ctx[2], p._ctx) if isinstance(p, Tensor) and p._ctx else None, 0)
                     for p in self._ctx[0])


def _leaf_check(t):
    if _grad_enabled[0] and t.requires_grad and t._ctx is None:
        raise RuntimeError("a leaf Variable that requires grad is being used in an in-place operation. "
                           "(wrap it in: with torch.no_grad():)")


# ---------------------------------------------------------------- autograd engine

def _topo(roots):
    """Every tensor the roots depend on, each listed after all of its inputs."""
    order, seen, stack = [], set(), [(root, False) for root in roots]
    while stack:
        node, done = stack.pop()
        if done:
            order.append(node)
            continue
        if id(node) in seen:
            continue
        seen.add(id(node))
        stack.append((node, True))
        if node._ctx:
            for parent in node._ctx[0]:
                if isinstance(parent, Tensor) and parent.requires_grad and id(parent) not in seen:
                    stack.append((parent, False))
    return order


def _run_backward(roots, grads, targets=None):
    """Push gradients from roots back through the graph. targets: tensors to collect gradients for instead of
    filling in .grad."""
    pending = {}
    for root, g in zip(roots, grads):
        pending[id(root)] = pending[id(root)] + g if id(root) in pending else g
    wanted = {id(t) for t in targets} if targets is not None else None
    found = {}
    for node in reversed(_topo(roots)):
        g = pending.pop(id(node), None)
        if g is None:
            continue
        if wanted is not None and id(node) in wanted:
            found[id(node)] = found[id(node)] + g if id(node) in found else g
        if node._ctx is None or node._retain:
            if wanted is None:
                g_store = np.asarray(g, dtype=node._a.dtype if node._a.dtype.kind == "f" else np.float32)
                g_store = np.broadcast_to(g_store, node._a.shape).copy()
                node.grad = _wrap(g_store) if node.grad is None else _wrap(node.grad._a + g_store)
            if node._ctx is None:
                continue
        parents, backward, _ = node._ctx
        for parent, pg in zip(parents, backward(np.asarray(g))):
            if isinstance(parent, Tensor) and parent.requires_grad and pg is not None:
                pg = np.asarray(pg)
                pending[id(parent)] = pending[id(parent)] + pg if id(parent) in pending else pg
    return found


# ---------------------------------------------------------------- the Tensor

class Tensor:
    __array_priority__ = 1000  # numpy scalars defer to us: np.float32(2) * t -> Tensor

    def __init__(self, *args):  # torch.Tensor(2, 3) / torch.Tensor([1, 2])
        if len(args) == 1 and not isinstance(args[0], (_py_int, np.integer)):
            a = np.asarray(_unwrap(args[0]), dtype=np.float32)
        else:
            a = np.zeros(_size_args(args), dtype=np.float32)
        self._a, self.requires_grad, self.grad, self._ctx, self._retain = a, False, None, None, False

    # ----- pickling (torch.save): just the numbers
    def __getstate__(self):
        return {"_a": self._a, "requires_grad": self.requires_grad}

    def __setstate__(self, state):
        self._a, self.requires_grad = state["_a"], state["requires_grad"]
        self.grad, self._ctx, self._retain = None, None, False

    # ----- basic facts
    @property
    def shape(self):
        return Size(self._a.shape)

    def size(self, dim=None):
        return self.shape if dim is None else self._a.shape[_dims(dim, self._a.ndim)[0]]

    def dim(self):
        return self._a.ndim

    ndim = property(dim)

    def ndimension(self):
        return self._a.ndim

    def numel(self):
        return _py_int(self._a.size)

    nelement = numel

    def element_size(self):
        return self._a.itemsize

    @property
    def dtype(self):
        return _torch_dtype(self._a.dtype)

    @property
    def device(self):
        return _CPU

    is_cuda = False
    is_sparse = False

    @property
    def is_leaf(self):
        return self._ctx is None

    @property
    def grad_fn(self):
        return _GradFn(self._ctx[2], self._ctx) if self._ctx else None

    def is_floating_point(self):
        return self._a.dtype.kind == "f"

    def is_contiguous(self):
        return True

    @property
    def data(self):
        return _wrap(self._a)

    @data.setter
    def data(self, value):
        self._a = _arr(value)

    @property
    def T(self):  # noqa: N802
        return self.permute(*reversed(range(self._a.ndim)))

    @property
    def mT(self):  # noqa: N802
        return self.transpose(-2, -1)

    def __hash__(self):
        return id(self)

    def __len__(self):
        if self._a.ndim == 0:
            raise TypeError("len() of a 0-d tensor")
        return self._a.shape[0]

    def __iter__(self):
        if self._a.ndim == 0:
            raise TypeError("iteration over a 0-d tensor")
        return (self[i] for i in range(self._a.shape[0]))

    def __bool__(self):
        if self._a.size != 1:
            raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")
        return _py_bool(self._a.reshape(-1)[0])

    def __float__(self):
        return _py_float(self.item())

    def __int__(self):
        return _py_int(self.item())

    def __index__(self):
        if self._a.dtype.kind not in "iub" or self._a.size != 1:
            raise TypeError("only integer tensors of a single element can be converted to an index")
        return _py_int(self._a.reshape(-1)[0])

    def __format__(self, spec):
        return format(self.item(), spec) if self._a.ndim == 0 else format(repr(self), spec)

    def __array__(self, dtype=None, copy=None):
        return self._a if dtype is None else self._a.astype(dtype)

    def item(self):
        if self._a.size != 1:
            raise RuntimeError(f"a Tensor with {self._a.size} elements cannot be converted to Scalar")
        return self._a.reshape(-1)[0].item()

    def tolist(self):
        return self._a.tolist()

    def numpy(self, force=False):
        if self.requires_grad and not force:
            raise RuntimeError("Can't call numpy() on Tensor that requires grad. Use tensor.detach().numpy() instead.")
        return self._a

    # ----- printing
    def __repr__(self):
        a = self._a
        if a.dtype.kind == "f":
            finite = a[np.isfinite(a)]
            if finite.size and np.all(finite == np.round(finite)) and np.abs(finite).max() < 1e8:
                width = builtins.max(len(_int_float(v)) for v in a.reshape(-1))
                body = np.array2string(a, separator=", ", prefix="tensor(",
                                       formatter={"float_kind": lambda v: _int_float(v).rjust(width)})
            else:
                body = np.array2string(a, separator=", ", prefix="tensor(", precision=_print_precision[0],
                                       floatmode="fixed", suppress_small=True)
        else:
            body = np.array2string(a, separator=", ", prefix="tensor(")
        if a.size == 0:
            body = "[]" if a.ndim == 1 else body
        extras = []
        if a.dtype not in (np.float32, np.int64, np.bool_) or (a.size == 0 and a.dtype != np.float32):
            extras.append(f"dtype={self.dtype}")
        if self._ctx:
            extras.append(f"grad_fn=<{self._ctx[2]}Backward0>")
        elif self.requires_grad:
            extras.append("requires_grad=True")
        return "tensor(" + body + "".join(", " + extra for extra in extras) + ")"

    __str__ = __repr__

    # ----- autograd
    def backward(self, gradient=None, retain_graph=None, create_graph=False, inputs=None):
        if not self.requires_grad:
            raise RuntimeError("element 0 of tensors does not require grad and does not have a grad_fn")
        if gradient is None:
            if self._a.size != 1:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            g = np.ones_like(self._a, dtype=_float_of(self._a).dtype)
        else:
            g = np.asarray(_arr(gradient), dtype=_float_of(self._a).dtype)
        _run_backward([self], [g])

    def retain_grad(self):
        self._retain = True

    def requires_grad_(self, requires_grad=True):
        if requires_grad and self._a.dtype.kind != "f":
            raise RuntimeError("only Tensors of floating point dtype can require gradients")
        self.requires_grad = requires_grad
        return self

    def detach(self):
        return _wrap(self._a)

    def detach_(self):
        self._ctx, self.requires_grad = None, False
        return self

    def clone(self, memory_format=None):
        return _make(self._a.copy(), (self,), lambda g: [g], "Clone")

    def contiguous(self, memory_format=None):
        return self

    # ----- devices and dtypes
    def to(self, *args, **kwargs):
        target = kwargs.get("dtype")
        for arg in list(args) + [kwargs.get("device")]:
            if isinstance(arg, dtype):
                target = arg
            elif isinstance(arg, Tensor):
                target = arg.dtype
            elif arg is not None and not isinstance(arg, _py_bool):
                _check_device(arg)
        return self if target is None else self.type(target)

    def cpu(self):
        return self

    def cuda(self, *args, **kwargs):
        _check_device("cuda")

    def type(self, d=None):
        if d is None:
            return {np.float32: "torch.FloatTensor", np.float64: "torch.DoubleTensor", np.int64: "torch.LongTensor",
                    np.int32: "torch.IntTensor", np.bool_: "torch.BoolTensor"}.get(self._a.dtype.type, "torch.Tensor")
        target = _np_dtype(d)
        if target == self._a.dtype:
            return self
        source = self._a.dtype
        if target.kind == "f" and source.kind == "f":
            return _make(self._a.astype(target), (self,), lambda g: [g.astype(source)], "ToCopy")
        return _wrap(self._a.astype(target))

    def type_as(self, other):
        return self.type(other.dtype)

    def float(self):
        return self.type(float32)

    def double(self):
        return self.type(float64)

    def half(self):
        return self.type(float16)

    def long(self):
        return self.type(int64)

    def int(self):
        return self.type(int32)

    def bool(self):
        return self.type(bool)

    def new_zeros(self, *size, dtype=None, **kwargs):
        return _wrap(np.zeros(_size_args(size), dtype=_np_dtype(dtype) or self._a.dtype))

    def new_ones(self, *size, dtype=None, **kwargs):
        return _wrap(np.ones(_size_args(size), dtype=_np_dtype(dtype) or self._a.dtype))

    def new_full(self, size, fill_value, dtype=None, **kwargs):
        return _wrap(np.full(_size_args((size,)), fill_value, dtype=_np_dtype(dtype) or self._a.dtype))

    def new_tensor(self, data, dtype=None, **kwargs):
        return tensor(data, dtype=dtype or self.dtype)

    # ----- arithmetic
    def _binary(self, other, forward, grads, name, reverse=False):
        a, b = (other, self) if reverse else (self, other)
        A, B = _arr(a), _arr(b)
        out = _fix(forward(A, B), A, B)

        def backward(g):
            ga, gb = grads(g, A, B, out)
            return [None if ga is None or not isinstance(a, Tensor) else _unbroadcast(ga, np.shape(A)),
                    None if gb is None or not isinstance(b, Tensor) else _unbroadcast(gb, np.shape(B))]
        return _make(out, (a, b), backward, name)

    def add(self, other, alpha=1):
        if alpha != 1:
            other = other * alpha
        return self._binary(other, np.add, lambda g, A, B, o: (g, g), "Add")

    def sub(self, other, alpha=1):
        if alpha != 1:
            other = other * alpha
        return self._binary(other, np.subtract, lambda g, A, B, o: (g, -g), "Sub")

    def mul(self, other):
        return self._binary(other, np.multiply, lambda g, A, B, o: (g * B, g * A), "Mul")

    def div(self, other, rounding_mode=None):
        if rounding_mode == "floor":
            return self // other
        if rounding_mode == "trunc":
            return _wrap(_fix(np.trunc(np.true_divide(self._a, _arr(other))), self._a, _arr(other)))
        return self._binary(other, np.true_divide, lambda g, A, B, o: (g / B, -g * A / (B * B)), "Div")

    def pow(self, exponent):
        return self._binary(exponent, np.power,
                            lambda g, A, B, o: (g * B * np.power(A, B - 1) if np.ndim(B) or B != 0 else g * 0,
                                                g * o * np.log(np.where(A > 0, A, 1))), "Pow")

    def __add__(self, other):
        return self.add(other)

    def __radd__(self, other):
        return self._binary(other, np.add, lambda g, A, B, o: (g, g), "Add", reverse=True)

    def __sub__(self, other):
        return self.sub(other)

    def __rsub__(self, other):
        return self._binary(other, np.subtract, lambda g, A, B, o: (g, -g), "Sub", reverse=True)

    def __mul__(self, other):
        return self.mul(other)

    def __rmul__(self, other):
        return self._binary(other, np.multiply, lambda g, A, B, o: (g * B, g * A), "Mul", reverse=True)

    def __truediv__(self, other):
        return self.div(other)

    def __rtruediv__(self, other):
        return self._binary(other, np.true_divide, lambda g, A, B, o: (g / B, -g * A / (B * B)), "Div", reverse=True)

    def __floordiv__(self, other):
        return _wrap(_fix(np.floor_divide(self._a, _arr(other)), self._a, _arr(other)))

    def __rfloordiv__(self, other):
        return _wrap(_fix(np.floor_divide(_arr(other), self._a), self._a, _arr(other)))

    def __mod__(self, other):
        return _wrap(_fix(np.mod(self._a, _arr(other)), self._a, _arr(other)))

    remainder = fmod = __mod__

    def __pow__(self, other):
        return self.pow(other)

    def __rpow__(self, other):
        return self._binary(other, np.power, lambda g, A, B, o: (None, g * o * math.log(A) if np.ndim(A) == 0
                                                                  else g * o * np.log(A)), "Pow", reverse=True)

    def __neg__(self):
        return self.mul(-1)

    neg = negative = __neg__

    def __pos__(self):
        return self

    def __abs__(self):
        return self.abs()

    def __matmul__(self, other):
        return matmul(self, other)

    def __rmatmul__(self, other):
        return matmul(_as(other), self)

    def matmul(self, other):
        return matmul(self, other)

    def mm(self, other):
        return mm(self, other)

    def bmm(self, other):
        return bmm(self, other)

    def dot(self, other):
        return dot(self, other)

    # ----- comparisons and logic (no gradients)
    def _compare(self, other, f):
        return _wrap(f(self._a, _arr(other)))

    def __eq__(self, other):
        return self._compare(other, np.equal)

    def __ne__(self, other):
        return self._compare(other, np.not_equal)

    def __lt__(self, other):
        return self._compare(other, np.less)

    def __le__(self, other):
        return self._compare(other, np.less_equal)

    def __gt__(self, other):
        return self._compare(other, np.greater)

    def __ge__(self, other):
        return self._compare(other, np.greater_equal)

    eq, ne, lt, le, gt, ge = __eq__, __ne__, __lt__, __le__, __gt__, __ge__

    def __and__(self, other):
        return self._compare(other, np.bitwise_and)

    def __or__(self, other):
        return self._compare(other, np.bitwise_or)

    def __xor__(self, other):
        return self._compare(other, np.bitwise_xor)

    __rand__, __ror__, __rxor__ = __and__, __or__, __xor__

    def __invert__(self):
        return _wrap(~self._a)

    logical_not = __invert__

    def logical_and(self, other):
        return _wrap(np.logical_and(self._a, _arr(other)))

    def logical_or(self, other):
        return _wrap(np.logical_or(self._a, _arr(other)))

    def isnan(self):
        return _wrap(np.isnan(self._a))

    def isinf(self):
        return _wrap(np.isinf(self._a))

    def isfinite(self):
        return _wrap(np.isfinite(self._a))

    def all(self, dim=None, keepdim=False):
        return _wrap(np.all(self._a, axis=_dims(dim, self._a.ndim), keepdims=keepdim))

    def any(self, dim=None, keepdim=False):
        return _wrap(np.any(self._a, axis=_dims(dim, self._a.ndim), keepdims=keepdim))

    def allclose(self, other, rtol=1e-5, atol=1e-8, equal_nan=False):
        return _py_bool(np.allclose(self._a, _arr(other), rtol=rtol, atol=atol, equal_nan=equal_nan))

    def equal(self, other):
        return self._a.shape == _arr(other).shape and _py_bool(np.all(self._a == _arr(other)))

    def sign(self):
        return _wrap(np.sign(self._a))

    def floor(self):
        return _make(np.floor(self._a), (self,), lambda g: [g * 0], "Floor")

    def ceil(self):
        return _make(np.ceil(self._a), (self,), lambda g: [g * 0], "Ceil")

    def round(self, decimals=0):
        return _make(np.round(self._a, decimals), (self,), lambda g: [g * 0], "Round")

    def trunc(self):
        return _make(np.trunc(self._a), (self,), lambda g: [g * 0], "Trunc")

    # ----- in-place (on the numbers; a leaf that needs grad must be inside torch.no_grad())
    def _inplace(self, value):
        _leaf_check(self)
        value = np.asarray(_arr(value))
        if self._ctx is not None and _grad_enabled[0]:
            raise RuntimeError("the browser stand-in can't do in-place changes on a tensor that is part of a "
                               "graph: use the out-of-place version (x = x + 1, not x += 1)")
        np.copyto(self._a, np.broadcast_to(value, self._a.shape).astype(self._a.dtype, copy=False))
        return self

    def add_(self, other, alpha=1):
        return self._inplace(self._a + alpha * _arr(other))

    def sub_(self, other, alpha=1):
        return self._inplace(self._a - alpha * _arr(other))

    def mul_(self, other):
        return self._inplace(self._a * _arr(other))

    def div_(self, other):
        return self._inplace(self._a / _arr(other))

    def pow_(self, other):
        return self._inplace(self._a ** _arr(other))

    def addcmul_(self, t1, t2, value=1):
        return self._inplace(self._a + value * _arr(t1) * _arr(t2))

    def addcdiv_(self, t1, t2, value=1):
        return self._inplace(self._a + value * _arr(t1) / _arr(t2))

    def lerp_(self, end, weight):
        return self._inplace(self._a + _arr(weight) * (_arr(end) - self._a))

    def zero_(self):
        return self._inplace(0)

    def fill_(self, value):
        return self._inplace(_arr(value))

    def copy_(self, src, non_blocking=False):
        return self._inplace(_arr(src))

    def clamp_(self, min=None, max=None):  # noqa: A002
        return self._inplace(np.clip(self._a, min, max))

    clip_ = clamp_

    def masked_fill_(self, mask, value):
        return self._inplace(np.where(_arr(mask), _arr(value), self._a))

    def normal_(self, mean=0.0, std=1.0, generator=None):
        return self._inplace(_gen(generator).normal(mean, std, self._a.shape))

    def uniform_(self, a=0.0, b=1.0, generator=None):
        return self._inplace(_gen(generator).uniform(a, b, self._a.shape))

    def exponential_(self, lambd=1.0, generator=None):
        return self._inplace(_gen(generator).exponential(1 / lambd, self._a.shape))

    def bernoulli_(self, p=0.5, generator=None):
        return self._inplace(_gen(generator).random(self._a.shape) < _arr(p))

    def random_(self, low=0, high=None, generator=None):
        if high is None:
            low, high = 0, low
        return self._inplace(_gen(generator).integers(low, high, self._a.shape))

    def scatter_(self, dim, index, src, reduce=None):
        dim = _dims(dim, self._a.ndim)[0]
        idx = _arr(index)
        src_a = np.broadcast_to(_arr(src), idx.shape) if np.ndim(_arr(src)) == 0 else _arr(src)[
            tuple(slice(0, n) for n in idx.shape)]
        grid = list(np.indices(idx.shape, sparse=True))
        grid[dim] = idx
        new = self._a.copy()
        if reduce == "add":
            np.add.at(new, tuple(grid), src_a)
        else:
            new[tuple(grid)] = src_a
        return self._inplace(new)

    def scatter_add_(self, dim, index, src):
        return self.scatter_(dim, index, src, reduce="add")

    def index_fill_(self, dim, index, value):
        key = [slice(None)] * self._a.ndim
        key[_dims(dim, self._a.ndim)[0]] = _arr(index)
        new = self._a.copy()
        new[tuple(key)] = _arr(value)
        return self._inplace(new)

    def __iadd__(self, other):
        return self.add_(other) if self._can_inplace() else self + other

    def __isub__(self, other):
        return self.sub_(other) if self._can_inplace() else self - other

    def __imul__(self, other):
        return self.mul_(other) if self._can_inplace() else self * other

    def __itruediv__(self, other):
        return self.div_(other) if self._can_inplace() else self / other

    def _can_inplace(self):
        if self._ctx is None:
            _leaf_check(self)
            return True
        return not _grad_enabled[0]

    def __setitem__(self, key, value):
        _leaf_check(self)
        self._a[_key(key)] = np.asarray(_arr(value)).astype(self._a.dtype, copy=False)

    # ----- indexing and reshaping
    def __getitem__(self, key):
        k = _key(key)
        out = self._a[k]
        basic = not _is_advanced(k)
        shape, kind = self._a.shape, _float_of(self._a).dtype

        def backward(g):
            z = np.zeros(shape, dtype=kind)
            if basic:
                z[k] += g
            else:
                np.add.at(z, _expand_bool(k), g)
            return [z]
        return _make(out if not basic else out, (self,), backward, "Index")

    def view(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], dtype):
            return _wrap(self._a.view(shape[0].np))
        return self.reshape(*shape)

    def reshape(self, *shape):
        shape = _size_args(shape)
        try:
            out = self._a.reshape(shape)
        except ValueError:
            raise RuntimeError(f"shape '{list(shape)}' is invalid for input of size {self._a.size}") from None
        original = self._a.shape
        return _make(out, (self,), lambda g: [g.reshape(original)], "View")

    def view_as(self, other):
        return self.reshape(other.shape)

    reshape_as = view_as

    def flatten(self, start_dim=0, end_dim=-1):
        if self._a.ndim == 0:
            return self.reshape(1)
        s, e = _dims((start_dim, end_dim), self._a.ndim)
        shape = self._a.shape
        return self.reshape(shape[:s] + (-1,) + shape[e + 1:]) if s <= e else self

    def unflatten(self, dim, sizes):
        d = _dims(dim, self._a.ndim)[0]
        return self.reshape(self._a.shape[:d] + tuple(sizes) + self._a.shape[d + 1:])

    def permute(self, *dims):
        dims = _dims(_size_args(dims), self._a.ndim)
        if sorted(dims) != list(range(self._a.ndim)):
            raise RuntimeError(f"permute(sparse_coo): number of dimensions in the tensor input does not match the "
                               f"length of the desired ordering of dimensions i.e. input.dim() = {self._a.ndim} is not "
                               f"equal to len(dims) = {len(dims)}")
        inverse = tuple(np.argsort(dims))
        return _make(self._a.transpose(dims), (self,), lambda g: [g.transpose(inverse)], "Permute")

    def transpose(self, dim0, dim1):
        perm = list(range(self._a.ndim))
        a, b = _dims((dim0, dim1), self._a.ndim) if self._a.ndim else (0, 0)
        perm[a], perm[b] = perm[b], perm[a]
        return self.permute(*perm) if self._a.ndim else self

    swapaxes = swapdims = transpose

    def t(self):
        if self._a.ndim > 2:
            raise RuntimeError(f"t() expects a tensor with <= 2 dimensions, but self is {self._a.ndim}D")
        return self.transpose(0, 1) if self._a.ndim == 2 else self

    def movedim(self, source, destination):
        src, dst = _dims(source, self._a.ndim), _dims(destination, self._a.ndim)
        order = [d for d in range(self._a.ndim) if d not in src]
        for d, s in sorted(zip(dst, src)):
            order.insert(d, s)
        return self.permute(*order)

    moveaxis = movedim

    def unsqueeze(self, dim):
        d = _dims(dim, self._a.ndim + 1)[0]
        return self.reshape(self._a.shape[:d] + (1,) + self._a.shape[d:])

    def squeeze(self, dim=None):
        if dim is None:
            return self.reshape(tuple(n for n in self._a.shape if n != 1))
        if self._a.ndim == 0:
            return self
        dims = _dims(dim, self._a.ndim)
        return self.reshape(tuple(n for i, n in enumerate(self._a.shape) if not (i in dims and n == 1)))

    def expand(self, *sizes):
        sizes = _size_args(sizes)
        if len(sizes) < self._a.ndim:
            raise RuntimeError(f"expand({self.type()}{{{list(self._a.shape)}}}, size={list(sizes)}): the number of "
                               f"sizes provided ({len(sizes)}) must be greater or equal to the number of dimensions in "
                               f"the tensor ({self._a.ndim})")
        lead = len(sizes) - self._a.ndim
        target = tuple(self._a.shape[i - lead] if n == -1 else n for i, n in enumerate(sizes))
        try:
            out = np.broadcast_to(self._a, target)
        except ValueError:
            raise RuntimeError(f"The expanded size of the tensor must match the existing size at non-singleton "
                               f"dimension. Target sizes: {list(sizes)}. Tensor sizes: {list(self._a.shape)}") from None
        shape = self._a.shape
        return _make(out, (self,), lambda g: [_unbroadcast(g, shape)], "Expand")

    def expand_as(self, other):
        return self.expand(other.shape)

    broadcast_to = expand

    def repeat(self, *sizes):
        sizes = _size_args(sizes)
        shape = (1,) * (len(sizes) - self._a.ndim) + self._a.shape
        out = np.tile(self._a.reshape(shape), sizes)
        original = self._a.shape

        def backward(g):
            split = []
            for r, n in zip(sizes, shape):
                split += [r, n]
            return [g.reshape(split).sum(axis=tuple(range(0, len(split), 2))).reshape(original)]
        return _make(out, (self,), backward, "Repeat")

    def repeat_interleave(self, repeats, dim=None):
        if dim is None:
            return self.flatten().repeat_interleave(repeats, 0)
        d = _dims(dim, self._a.ndim)[0]
        index = np.repeat(np.arange(self._a.shape[d]), _arr(repeats))
        return self.index_select(d, _wrap(index))

    def index_select(self, dim, index):
        key = [slice(None)] * self._a.ndim
        key[_dims(dim, self._a.ndim)[0]] = _arr(index)
        return self[tuple(key)]

    def flip(self, *dims):
        dims = _dims(_size_args(dims), self._a.ndim)
        return _make(np.flip(self._a, dims), (self,), lambda g: [np.flip(g, dims)], "Flip")

    def roll(self, shifts, dims=None):
        out = np.roll(self._a, shifts, dims)
        back = tuple(-s for s in shifts) if isinstance(shifts, (tuple, list)) else -shifts
        return _make(out, (self,), lambda g: [np.roll(g, back, dims)], "Roll")

    def chunk(self, chunks, dim=0):
        d = _dims(dim, self._a.ndim)[0]
        step = -(-self._a.shape[d] // chunks)
        return self.split(step, d)

    def split(self, split_size, dim=0):
        d = _dims(dim, self._a.ndim)[0]
        n = self._a.shape[d]
        sizes = [split_size] * (n // split_size) + ([n % split_size] if n % split_size else []) \
            if isinstance(split_size, (_py_int, np.integer)) else list(split_size)
        if builtins.sum(sizes) != n:
            raise RuntimeError(f"split_with_sizes expects split_sizes to sum exactly to {n} (input tensor's size at "
                               f"dimension {d}), but got split_sizes={sizes}")
        out, start = [], 0
        for size in sizes:
            key = [slice(None)] * self._a.ndim
            key[d] = slice(start, start + size)
            out.append(self[tuple(key)])
            start += size
        return tuple(out)

    def unbind(self, dim=0):
        d = _dims(dim, self._a.ndim)[0]
        return tuple(self.select(d, i) for i in range(self._a.shape[d]))

    def select(self, dim, index):
        key = [slice(None)] * self._a.ndim
        key[_dims(dim, self._a.ndim)[0]] = index
        return self[tuple(key)]

    def narrow(self, dim, start, length):
        key = [slice(None)] * self._a.ndim
        key[_dims(dim, self._a.ndim)[0]] = slice(start, start + length)
        return self[tuple(key)]

    def unfold(self, dimension, size, step):
        d = _dims(dimension, self._a.ndim)[0]
        count = (self._a.shape[d] - size) // step + 1
        return stack([self.narrow(d, i * step, size).movedim(d, -1) for i in range(count)], d)

    def gather(self, dim, index):
        d = _dims(dim, self._a.ndim)[0]
        idx = _arr(index)
        if idx.dtype.kind not in "iu":
            raise RuntimeError("gather(): Expected dtype int64 for index")
        out = np.take_along_axis(self._a, idx, axis=d)
        shape, kind = self._a.shape, _float_of(self._a).dtype

        def backward(g):
            z = np.zeros(shape, dtype=kind)
            grid = list(np.indices(idx.shape, sparse=True))
            grid[d] = idx
            np.add.at(z, tuple(grid), g)
            return [z]
        return _make(out, (self,), backward, "Gather")

    def take_along_dim(self, indices, dim):
        return self.gather(dim, indices)

    def masked_fill(self, mask, value):
        return where(_as(mask), _as(value, self), self)

    def masked_select(self, mask):
        return self[_as(mask).expand(self.shape)]

    def where(self, condition, other):
        return where(condition, self, other)

    def tril(self, diagonal=0):
        mask = np.tril(np.ones(self._a.shape[-2:], dtype=np.bool_), diagonal)
        zero = np.zeros((), dtype=self._a.dtype)
        return _make(np.where(mask, self._a, zero), (self,), lambda g: [np.where(mask, g, 0)], "Tril")

    def triu(self, diagonal=0):
        mask = np.triu(np.ones(self._a.shape[-2:], dtype=np.bool_), diagonal)
        zero = np.zeros((), dtype=self._a.dtype)
        return _make(np.where(mask, self._a, zero), (self,), lambda g: [np.where(mask, g, 0)], "Triu")

    def diagonal(self, offset=0, dim1=0, dim2=1):
        if self._a.ndim == 2 and offset == 0:
            return einsum("ii->i", self)
        return _wrap(np.diagonal(self._a, offset, dim1, dim2))

    def cross(self, other, dim=None):
        return cross(self, other, dim)

    def diag(self, diagonal=0):
        return diag(self, diagonal)

    def trace(self):
        return einsum("ii->", self)

    # ----- element-wise math
    def _unary(self, name, f, df):
        x = _float_of(self._a)
        out = f(x)
        return _make(out, (self,), lambda g: [g * df(x, out)], name)

    def exp(self):
        return self._unary("Exp", np.exp, lambda x, o: o)

    def log(self):
        return self._unary("Log", np.log, lambda x, o: 1 / x)

    def log2(self):
        return self._unary("Log2", np.log2, lambda x, o: 1 / (x * math.log(2)))

    def log10(self):
        return self._unary("Log10", np.log10, lambda x, o: 1 / (x * math.log(10)))

    def log1p(self):
        return self._unary("Log1P", np.log1p, lambda x, o: 1 / (1 + x))

    def expm1(self):
        return self._unary("Expm1", np.expm1, lambda x, o: o + 1)

    def sqrt(self):
        return self._unary("Sqrt", np.sqrt, lambda x, o: 0.5 / o)

    def rsqrt(self):
        return self._unary("Rsqrt", lambda x: 1 / np.sqrt(x), lambda x, o: -0.5 * o ** 3)

    def square(self):
        return self * self

    def reciprocal(self):
        return self._unary("Reciprocal", lambda x: 1 / x, lambda x, o: -o * o)

    def abs(self):
        if self._a.dtype.kind != "f":
            return _wrap(np.abs(self._a))
        return self._unary("Abs", np.abs, lambda x, o: np.sign(x))

    absolute = abs

    def sin(self):
        return self._unary("Sin", np.sin, lambda x, o: np.cos(x))

    def cos(self):
        return self._unary("Cos", np.cos, lambda x, o: -np.sin(x))

    def tan(self):
        return self._unary("Tan", np.tan, lambda x, o: 1 + o * o)

    def tanh(self):
        return self._unary("Tanh", np.tanh, lambda x, o: 1 - o * o)

    def sinh(self):
        return self._unary("Sinh", np.sinh, lambda x, o: np.cosh(x))

    def cosh(self):
        return self._unary("Cosh", np.cosh, lambda x, o: np.sinh(x))

    def atan(self):
        return self._unary("Atan", np.arctan, lambda x, o: 1 / (1 + x * x))

    arctan = atan

    def asin(self):
        return self._unary("Asin", np.arcsin, lambda x, o: 1 / np.sqrt(1 - x * x))

    def acos(self):
        return self._unary("Acos", np.arccos, lambda x, o: -1 / np.sqrt(1 - x * x))

    def sigmoid(self):
        def f(x):
            out = np.empty_like(x)
            pos = x >= 0
            out[pos] = 1 / (1 + np.exp(-x[pos]))
            ex = np.exp(x[~pos])
            out[~pos] = ex / (1 + ex)
            return out
        return self._unary("Sigmoid", f, lambda x, o: o * (1 - o))

    def relu(self):
        if self._a.dtype.kind != "f":
            return _wrap(np.maximum(self._a, 0))
        return self._unary("Relu", lambda x: np.maximum(x, 0), lambda x, o: (x > 0).astype(x.dtype))

    def erf(self):
        return self._unary("Erf", _erf, lambda x, o: 2 / math.sqrt(math.pi) * np.exp(-x * x))

    def clamp(self, min=None, max=None):  # noqa: A002
        lo, hi = _arr(min), _arr(max)
        if lo is None and hi is None:
            raise RuntimeError("torch.clamp: At least one of 'min' or 'max' must not be None")
        out = np.clip(self._a, lo, hi)

        def backward(g):
            keep = np.ones(self._a.shape, dtype=np.bool_)
            if lo is not None:
                keep &= self._a >= lo
            if hi is not None:
                keep &= self._a <= hi
            return [g * keep]
        return _make(out, (self,), backward, "Clamp")

    clip = clamp

    def clamp_min(self, value):
        return self.clamp(min=value)

    def clamp_max(self, value):
        return self.clamp(max=value)

    def maximum(self, other):
        return self._binary(other, np.maximum, lambda g, A, B, o: (g * (A >= B), g * (B > A)), "Maximum")

    def minimum(self, other):
        return self._binary(other, np.minimum, lambda g, A, B, o: (g * (A <= B), g * (B < A)), "Minimum")

    def lerp(self, end, weight):
        return self + weight * (end - self)

    def nan_to_num(self, nan=0.0, posinf=None, neginf=None):
        return _wrap(np.nan_to_num(self._a, nan=nan, posinf=posinf, neginf=neginf))

    # ----- reductions
    def _reduce_grad(self, g, axes, keepdim):
        if axes is not None and not keepdim:
            g = np.expand_dims(g, axes)
        return np.broadcast_to(g, self._a.shape)

    def sum(self, dim=None, keepdim=False, dtype=None):
        axes = _dims(dim, self._a.ndim)
        a = self._a.astype(_np_dtype(dtype)) if dtype else self._a
        if a.dtype == np.bool_ or a.dtype.kind in "iu" and a.dtype != np.uint64:
            a = a.astype(np.int64)
        return _make(np.sum(a, axis=axes, keepdims=keepdim), (self,),
                     lambda g: [self._reduce_grad(g, axes, keepdim)], "Sum")

    def nansum(self, dim=None, keepdim=False):
        return self.nan_to_num().sum(dim, keepdim)

    def mean(self, dim=None, keepdim=False, dtype=None):
        if self._a.dtype.kind != "f" and dtype is None:
            raise RuntimeError(f"mean(): could not infer output dtype. Input dtype must be either a floating point "
                               f"or complex dtype. Got: {self.dtype.name.capitalize()}"
                               .replace("Int64", "Long"))
        axes = _dims(dim, self._a.ndim)
        count = self._a.size if axes is None else _py_int(np.prod([self._a.shape[d] for d in axes]))
        return self.sum(dim, keepdim, dtype) / count

    def prod(self, dim=None, keepdim=False):
        axes = _dims(dim, self._a.ndim)
        out = np.prod(self._a, axis=axes, keepdims=keepdim)

        def backward(g):
            full = np.prod(self._a, axis=axes, keepdims=True)
            return [self._reduce_grad(g, axes, keepdim) * full / np.where(self._a == 0, 1, self._a)]
        return _make(out, (self,), backward, "Prod")

    def var(self, dim=None, unbiased=None, keepdim=False, correction=None):
        if correction is None:
            correction = 0 if unbiased is False else 1
        axes = _dims(dim, self._a.ndim)
        count = self._a.size if axes is None else _py_int(np.prod([self._a.shape[d] for d in axes]))
        diff = self - self.mean(dim, keepdim=True)
        return (diff * diff).sum(dim, keepdim) / builtins.max(count - correction, 0)

    def std(self, dim=None, unbiased=None, keepdim=False, correction=None):
        return self.var(dim, unbiased, keepdim, correction).sqrt()

    def _extreme(self, dim, keepdim, arg, name):
        if dim is None:
            value = np.max(self._a) if name == "Max" else np.min(self._a)

            def backward(g):
                mask = self._a == value
                return [g * mask / mask.sum()]
            return _make(np.asarray(value), (self,), backward, name)
        d = _dims(dim, self._a.ndim)[0]
        indices = np.expand_dims(arg(self._a, axis=d), d)
        values = self.gather(d, _wrap(indices))
        if not keepdim:
            values, indices = values.squeeze(d), indices.squeeze(d)
        return _ValuesIndices(values, _wrap(indices.astype(np.int64)))

    def max(self, dim=None, keepdim=False):
        if isinstance(dim, Tensor):
            return self.maximum(dim)
        return self._extreme(dim, keepdim, np.argmax, "Max")

    def min(self, dim=None, keepdim=False):
        if isinstance(dim, Tensor):
            return self.minimum(dim)
        return self._extreme(dim, keepdim, np.argmin, "Min")

    def amax(self, dim=(), keepdim=False):
        axes = _dims(dim, self._a.ndim) or None
        value = np.max(self._a, axis=axes, keepdims=True)

        def backward(g):
            mask = self._a == value
            return [self._reduce_grad(g, axes, keepdim) * mask / mask.sum(axis=axes, keepdims=True)]
        return _make(np.max(self._a, axis=axes, keepdims=keepdim), (self,), backward, "Amax")

    def amin(self, dim=(), keepdim=False):
        return -((-self).amax(dim, keepdim))

    def argmax(self, dim=None, keepdim=False):
        if dim is None:
            return _wrap(np.asarray(np.argmax(self._a), dtype=np.int64))
        d = _dims(dim, self._a.ndim)[0]
        out = np.argmax(self._a, axis=d)
        return _wrap((np.expand_dims(out, d) if keepdim else out).astype(np.int64))

    def argmin(self, dim=None, keepdim=False):
        if dim is None:
            return _wrap(np.asarray(np.argmin(self._a), dtype=np.int64))
        d = _dims(dim, self._a.ndim)[0]
        out = np.argmin(self._a, axis=d)
        return _wrap((np.expand_dims(out, d) if keepdim else out).astype(np.int64))

    def logsumexp(self, dim, keepdim=False):
        top = _wrap(np.max(self._a, axis=_dims(dim, self._a.ndim), keepdims=True))
        out = (self - top).exp().sum(dim, keepdim=True).log() + top
        return out if keepdim else out.squeeze(dim)

    def norm(self, p="fro", dim=None, keepdim=False):
        if p in ("fro", 2, 2.0):
            return (self * self).sum(dim, keepdim).sqrt()
        if p in (1, 1.0):
            return self.abs().sum(dim, keepdim)
        if p == math.inf:
            return self.abs().amax(dim if dim is not None else (), keepdim)
        return (self.abs() ** p).sum(dim, keepdim) ** (1 / p)

    def cumsum(self, dim):
        d = _dims(dim, self._a.ndim)[0]
        return _make(np.cumsum(self._a, axis=d), (self,),
                     lambda g: [np.flip(np.cumsum(np.flip(g, d), axis=d), d)], "Cumsum")

    def cumprod(self, dim):
        d = _dims(dim, self._a.ndim)[0]
        out = np.cumprod(self._a, axis=d)
        return _make(out, (self,), lambda g: [np.flip(np.cumsum(np.flip(g * out, d), axis=d), d) /
                                              np.where(self._a == 0, 1, self._a)], "Cumprod")

    def softmax(self, dim):
        shifted = self - _wrap(np.max(self._a, axis=_dims(dim, self._a.ndim), keepdims=True))
        e = shifted.exp()
        return e / e.sum(dim, keepdim=True)

    def log_softmax(self, dim):
        shifted = self - _wrap(np.max(self._a, axis=_dims(dim, self._a.ndim), keepdims=True))
        return shifted - shifted.exp().sum(dim, keepdim=True).log()

    def topk(self, k, dim=-1, largest=True, sorted=True):  # noqa: A002
        d = _dims(dim, self._a.ndim)[0]
        if k > self._a.shape[d]:
            raise RuntimeError("selected index k out of range")
        order = np.argsort(-self._a if largest else self._a, axis=d, kind="stable")
        idx = np.take(order, np.arange(k), axis=d)
        return _ValuesIndices(self.gather(d, _wrap(idx)), _wrap(idx.astype(np.int64)), "topk")

    def sort(self, dim=-1, descending=False, stable=False):
        d = _dims(dim, self._a.ndim)[0]
        idx = np.argsort(-self._a if descending else self._a, axis=d, kind="stable")
        return _ValuesIndices(self.gather(d, _wrap(idx)), _wrap(idx.astype(np.int64)), "sort")

    def argsort(self, dim=-1, descending=False, stable=False):
        return self.sort(dim, descending).indices

    def unique(self, sorted=True, return_inverse=False, return_counts=False, dim=None):  # noqa: A002
        values, inverse, counts = np.unique(self._a, return_inverse=True, return_counts=True)
        out = [_wrap(values)]
        if return_inverse:
            out.append(_wrap(inverse.reshape(self._a.shape).astype(np.int64)))
        if return_counts:
            out.append(_wrap(counts.astype(np.int64)))
        return out[0] if len(out) == 1 else tuple(out)

    def nonzero(self, as_tuple=False):
        found = np.nonzero(self._a)
        if as_tuple:
            return tuple(_wrap(i.astype(np.int64)) for i in found)
        return _wrap(np.stack(found, axis=-1).astype(np.int64))

    def count_nonzero(self, dim=None):
        return _wrap(np.asarray(np.count_nonzero(self._a, axis=_dims(dim, self._a.ndim)), dtype=np.int64))

    def bincount(self, weights=None, minlength=0):
        return _wrap(np.bincount(self._a, _arr(weights), minlength))

    # ----- functions also on tensors
    def apply_(self, function):
        self._a[...] = np.vectorize(function)(self._a)
        return self

    def register_hook(self, hook):
        raise NotImplementedError("register_hook isn't in the browser stand-in")


def _int_float(value):
    if not np.isfinite(value):
        return str(value)
    return f"{value:.0f}."


_print_precision = [4]


def set_printoptions(precision=None, threshold=None, edgeitems=None, linewidth=None, profile=None, sci_mode=None):
    if precision is not None:
        _print_precision[0] = precision
    np.set_printoptions(threshold=threshold or 1000, edgeitems=edgeitems or 3, linewidth=linewidth or 80)


def _erf(x):
    """Abramowitz & Stegun 7.1.26 (error < 1.5e-7); NumPy has no erf."""
    sign = np.sign(x)
    x = np.abs(x)
    t = 1 / (1 + 0.3275911 * x)
    y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t \
        * np.exp(-x * x)
    return (sign * y).astype(x.dtype)


class _ValuesIndices(tuple):
    """torch.return_types.max etc.: a (values, indices) pair."""

    def __new__(cls, values, indices, name="max"):
        result = tuple.__new__(cls, (values, indices))
        result.name = name
        return result

    values = property(lambda self: self[0])
    indices = property(lambda self: self[1])

    def __repr__(self):
        return f"torch.return_types.{self.name}(\nvalues={self[0]!r},\nindices={self[1]!r})"


def _unwrap(data):
    if isinstance(data, Tensor):
        return data._a
    if isinstance(data, (list, tuple)):
        return [_unwrap(item) for item in data]
    return data


def _key(key):
    if isinstance(key, Tensor):
        return key._a
    if isinstance(key, tuple):
        return tuple(k._a if isinstance(k, Tensor) else k for k in key)
    return key


def _is_advanced(key):
    parts = key if isinstance(key, tuple) else (key,)
    return builtins.any(isinstance(k, (np.ndarray, list)) for k in parts)


def _expand_bool(key):
    parts = key if isinstance(key, tuple) else (key,)
    out = []
    for k in parts:
        if isinstance(k, np.ndarray) and k.dtype == np.bool_:
            out.extend(np.nonzero(k))
        else:
            out.append(k)
    return tuple(out)


# ---------------------------------------------------------------- creating tensors

def tensor(data, dtype=None, device=None, requires_grad=False, pin_memory=False):
    _check_device(device)
    is_array = isinstance(data, (np.ndarray, Tensor))
    a = np.array(_unwrap(data))
    if dtype is not None:
        a = a.astype(_np_dtype(dtype))
    elif not is_array:
        if a.dtype.kind == "f":
            a = a.astype(np.float32)
        elif a.dtype.kind in "iu":
            a = a.astype(np.int64)
        elif a.dtype == object:
            raise TypeError("can't make a tensor from this data (lists must be rectangular and hold numbers)")
    if requires_grad and a.dtype.kind != "f":
        raise RuntimeError("Only Tensors of floating point and complex dtype can require gradients")
    return _wrap(a, requires_grad)


def as_tensor(data, dtype=None, device=None):
    if isinstance(data, Tensor) and dtype is None:
        return data
    if isinstance(data, np.ndarray):
        return _wrap(data if dtype is None else data.astype(_np_dtype(dtype)))
    return tensor(data, dtype=dtype)


def from_numpy(array):
    return _wrap(array)


def _creator(fill):
    def create(*size, dtype=None, device=None, requires_grad=False, generator=None, out=None, layout=None,
               pin_memory=False):
        _check_device(device)
        shape = _size_args(size)
        a = fill(shape, generator)
        if dtype is not None:
            a = a.astype(_np_dtype(dtype))
        elif a.dtype == np.float64:
            a = a.astype(np.float32)
        return _wrap(a, requires_grad)
    return create


zeros = _creator(lambda shape, g: np.zeros(shape, dtype=np.float32))
ones = _creator(lambda shape, g: np.ones(shape, dtype=np.float32))
empty = _creator(lambda shape, g: np.zeros(shape, dtype=np.float32))
rand = _creator(lambda shape, g: _gen(g).random(shape))
randn = _creator(lambda shape, g: _gen(g).standard_normal(shape))


def full(size, fill_value, dtype=None, device=None, requires_grad=False):
    _check_device(device)
    if dtype is None:
        dtype = bool if isinstance(fill_value, _py_bool) else int64 if isinstance(fill_value, _py_int) else float32
    return _wrap(np.full(_size_args((size,)), _arr(fill_value), dtype=_np_dtype(dtype)), requires_grad)


def _like(maker):
    def create(t, dtype=None, device=None, requires_grad=False, memory_format=None):
        return maker(t.shape, dtype=dtype or t.dtype, requires_grad=requires_grad)
    return create


zeros_like, ones_like, empty_like, rand_like, randn_like = map(_like, (zeros, ones, empty, rand, randn))


def full_like(t, fill_value, dtype=None, device=None, requires_grad=False):
    return full(t.shape, fill_value, dtype=dtype or t.dtype, requires_grad=requires_grad)


def randint(low=0, high=None, size=None, dtype=None, device=None, generator=None, requires_grad=False):
    if size is None:  # randint(high, size)
        low, high, size = 0, low, high
    elif high is None:  # randint(high, size=...)
        low, high = 0, low
    a = _gen(generator).integers(low, high, _size_args((size,)))
    return _wrap(a.astype(_np_dtype(dtype) or np.int64))


def randint_like(t, low=0, high=None, dtype=None):
    if high is None:
        low, high = 0, low
    return randint(low, high, t.shape, dtype=dtype or t.dtype)


def randperm(n, dtype=None, device=None, generator=None):
    return _wrap(_gen(generator).permutation(n).astype(_np_dtype(dtype) or np.int64))


def normal(mean=0.0, std=1.0, size=None, generator=None, dtype=None):
    shape = _size_args((size,)) if size is not None else np.broadcast(_arr(mean), _arr(std)).shape
    return _wrap(_gen(generator).normal(_arr(mean), _arr(std), shape).astype(_np_dtype(dtype) or np.float32))


def bernoulli(p, generator=None):
    p = _arr(p)
    return _wrap((_gen(generator).random(np.shape(p)) < p).astype(p.dtype))


def multinomial(probs, num_samples, replacement=False, generator=None):
    p = _float_of(_arr(probs)).astype(np.float64)
    rng = _gen(generator)
    rows = p.reshape(-1, p.shape[-1])
    out = np.stack([rng.choice(p.shape[-1], num_samples, replace=replacement, p=row / row.sum()) for row in rows])
    return _wrap(out.reshape(p.shape[:-1] + (num_samples,)).astype(np.int64))


def arange(start=0, end=None, step=1, dtype=None, device=None, requires_grad=False):
    _check_device(device)
    if end is None:
        start, end = 0, start
    is_float = builtins.any(isinstance(v, (_py_float, np.floating)) for v in (start, end, step))
    a = np.arange(_arr(start), _arr(end), _arr(step))
    a = a.astype(_np_dtype(dtype) or (np.float32 if is_float else np.int64))
    return _wrap(a, requires_grad)


def linspace(start, end, steps, dtype=None, device=None, requires_grad=False):
    return _wrap(np.linspace(start, end, steps).astype(_np_dtype(dtype) or np.float32), requires_grad)


def logspace(start, end, steps, base=10.0, dtype=None, device=None):
    return _wrap(np.logspace(start, end, steps, base=base).astype(_np_dtype(dtype) or np.float32))


def eye(n, m=None, dtype=None, device=None, requires_grad=False):
    return _wrap(np.eye(n, m, dtype=_np_dtype(dtype) or np.float32), requires_grad)


def is_tensor(x):
    return isinstance(x, Tensor)


def is_floating_point(x):
    return x.is_floating_point()


def numel(x):
    return x.numel()


# ---------------------------------------------------------------- combining tensors

def cat(tensors, dim=0, out=None):
    tensors = [_as(t) for t in tensors]
    tensors = [t for t in tensors if not (t._a.ndim == 1 and t._a.size == 0)] or tensors
    d = _dims(dim, tensors[0]._a.ndim)[0]
    for number, t in enumerate(tensors[1:], 1):
        if t._a.ndim != tensors[0]._a.ndim:
            raise RuntimeError(f"Tensors must have same number of dimensions: got {tensors[0]._a.ndim} and "
                               f"{t._a.ndim}")
        for axis, (a, b) in enumerate(zip(tensors[0]._a.shape, t._a.shape)):
            if axis != d and a != b:
                raise RuntimeError(f"Sizes of tensors must match except in dimension {d}. Expected size {a} but got "
                                   f"size {b} for tensor number {number} in the list.")
    arrays = [t._a for t in tensors]
    out = _fix(np.concatenate(arrays, axis=d), *arrays)
    cuts = np.cumsum([a.shape[d] for a in arrays])[:-1]
    return _make(out, tuple(tensors), lambda g: np.split(g, cuts, axis=d), "Cat")


concat = concatenate = cat


def stack(tensors, dim=0, out=None):
    tensors = [_as(t) for t in tensors]
    shapes = {t._a.shape for t in tensors}
    if len(shapes) > 1:
        first, other = tensors[0]._a.shape, next(t._a.shape for t in tensors if t._a.shape != tensors[0]._a.shape)
        raise RuntimeError(f"stack expects each tensor to be equal size, but got {list(first)} at entry 0 and "
                           f"{list(other)} at entry {[t._a.shape for t in tensors].index(other)}")
    d = _dims(dim, tensors[0]._a.ndim + 1)[0]
    return cat([t.unsqueeze(d) for t in tensors], d)


def hstack(tensors):
    return cat(tensors, 0 if tensors[0].dim() == 1 else 1)


def vstack(tensors):
    return cat([t.unsqueeze(0) if t.dim() == 1 else t for t in tensors], 0)


def where(condition, input=None, other=None):  # noqa: A002
    if input is None:
        return _as(condition).nonzero(as_tuple=True)
    cond = _arr(condition)
    a, b = _as(input), _as(other)
    if not isinstance(input, Tensor) and isinstance(other, Tensor):
        a = _as(input, other)
    if not isinstance(other, Tensor) and isinstance(input, Tensor):
        b = _as(other, input)
    out = _fix(np.where(cond, a._a, b._a), a._a, b._a)
    return _make(out, (a, b), lambda g: [_unbroadcast(np.where(cond, g, 0), a._a.shape),
                                         _unbroadcast(np.where(cond, 0, g), b._a.shape)], "Where")


def meshgrid(*tensors, indexing="ij"):
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
        tensors = tensors[0]
    return tuple(_wrap(a) for a in np.meshgrid(*[t._a for t in tensors], indexing=indexing))


def diag(t, diagonal=0):
    a = _arr(t)
    if a.ndim == 1:
        n = a.shape[0] + builtins.abs(diagonal)
        out = np.zeros((n, n), dtype=a.dtype)
        rows = np.arange(a.shape[0]) + builtins.max(-diagonal, 0)
        cols = np.arange(a.shape[0]) + builtins.max(diagonal, 0)
        out[rows, cols] = a
        return _make(out, (t,), lambda g: [g[rows, cols]], "Diag")
    return t.diagonal(diagonal)


def diag_embed(t):
    return _wrap(np.einsum("...i,ij->...ij", t._a, np.eye(t._a.shape[-1], dtype=t._a.dtype)))


def cross(input, other, dim=None):  # noqa: A002
    """Cross product of 3-vectors along dim (default: the first dim of size 3, like torch)."""
    a, b = broadcast_tensors(_as(input), _as(other))
    if dim is None:
        dim = next((i for i, n in enumerate(a.shape) if n == 3), None)
        if dim is None:
            raise RuntimeError("no dimension of size 3 in input")
    d = _dims(dim, a.dim())[0]
    if a.shape[d] != 3:
        raise RuntimeError(f"linalg.cross: inputs dimension {d} must have length 3. Got {a.shape[d]} and "
                           f"{b.shape[d]}")
    a1, a2, a3 = a.unbind(d)
    b1, b2, b3 = b.unbind(d)
    return stack([a2 * b3 - a3 * b2, a3 * b1 - a1 * b3, a1 * b2 - a2 * b1], d)


def outer(a, b):
    return a.unsqueeze(-1) * b.unsqueeze(0)


ger = outer


def dot(a, b):
    if a.dim() != 1 or b.dim() != 1:
        raise RuntimeError(f"1D tensors expected, but got {a.dim()}D and {b.dim()}D tensors")
    if a.shape[0] != b.shape[0]:
        raise RuntimeError(f"inconsistent tensor size, expected tensor [{a.shape[0]}] and src [{b.shape[0]}] to have "
                           f"the same number of elements, but got {a.shape[0]} and {b.shape[0]} elements respectively")
    return (a * b).sum()


def matmul(a, b):
    a, b = _as(a), _as(b)
    if a.dim() == 0 or b.dim() == 0:
        raise RuntimeError(f"both arguments to matmul need to be at least 1D, but they are {a.dim()}D and {b.dim()}D")
    if a.dim() == 1 and b.dim() == 1:
        return dot(a, b)
    squeeze_a, squeeze_b = a.dim() == 1, b.dim() == 1
    if squeeze_a:
        a = a.unsqueeze(0)
    if squeeze_b:
        b = b.unsqueeze(-1)
    if a._a.shape[-1] != b._a.shape[-2]:
        rows = _py_int(np.prod(a._a.shape[:-1]))
        raise RuntimeError(f"mat1 and mat2 shapes cannot be multiplied ({rows}x{a._a.shape[-1]} and "
                           f"{b._a.shape[-2]}x{b._a.shape[-1]})")
    A, B = a._a, b._a
    try:
        out = _fix(np.matmul(A, B), A, B)
    except ValueError:
        raise RuntimeError(f"Expected batch dimensions to broadcast: got {list(A.shape)} and {list(B.shape)}") from None
    out = _make(out, (a, b), lambda g: [_unbroadcast(np.matmul(g, np.swapaxes(B, -1, -2)), A.shape),
                                        _unbroadcast(np.matmul(np.swapaxes(A, -1, -2), g), B.shape)], "Mm")
    if squeeze_a:
        out = out.squeeze(-2)
    if squeeze_b:
        out = out.squeeze(-1)
    return out


def mm(a, b):
    if a.dim() != 2 or b.dim() != 2:
        raise RuntimeError(f"mm expects 2D tensors (got {a.dim()}D and {b.dim()}D): use matmul or bmm")
    return matmul(a, b)


def bmm(a, b):
    if a.dim() != 3 or b.dim() != 3:
        raise RuntimeError(f"batch1 must be a 3D tensor" if a.dim() != 3 else "batch2 must be a 3D tensor")
    if a.shape[0] != b.shape[0]:
        raise RuntimeError(f"Expected size for first two dimensions of batch2 tensor to be: [{a.shape[0]}, "
                           f"{a.shape[2]}] but got: [{b.shape[0]}, {b.shape[1]}].")
    return matmul(a, b)


def baddbmm(input, batch1, batch2, beta=1, alpha=1):  # noqa: A002
    return beta * input + alpha * bmm(batch1, batch2)


def addmm(input, mat1, mat2, beta=1, alpha=1):  # noqa: A002
    return beta * input + alpha * mm(mat1, mat2)


# ---------------------------------------------------------------- einsum

def einsum(equation, *operands):
    """torch.einsum, with gradients for every operand."""
    if len(operands) == 1 and isinstance(operands[0], (list, tuple)):
        operands = operands[0]
    tensors = [_as(t) for t in operands]
    arrays = [t._a for t in tensors]
    equation = equation.replace(" ", "")
    inputs, arrow, output = equation.partition("->")
    specs = inputs.split(",")
    if len(specs) != len(arrays):
        raise RuntimeError(f"einsum(): more operands were provided than specified in the equation"
                           if len(arrays) > len(specs) else
                           "einsum(): fewer operands were provided than specified in the equation")
    for spec, a in zip(specs, arrays):
        letters = len(spec.replace("...", ""))
        if ("..." not in spec and letters != a.ndim) or ("..." in spec and letters > a.ndim):
            raise RuntimeError(f"einsum(): the number of subscripts in the equation ({letters}) does not match the "
                               f"number of dimensions ({a.ndim}) for operand {specs.index(spec)}"
                               + (" and no ellipsis was given" if "..." not in spec else ""))
    seen = {}
    for number, (spec, a) in enumerate(zip(specs, arrays)):
        if "..." in spec:
            continue
        for letter, size in zip(spec, a.shape):
            if letter in seen and size != seen[letter] and 1 not in (size, seen[letter]):
                raise RuntimeError(f"einsum(): subscript {letter} has size {size} for operand {number} which does not "
                                   f"broadcast with previously seen size {seen[letter]}")
            seen.setdefault(letter, size)
    try:
        out = np.einsum(equation, *arrays)
    except ValueError as error:
        raise RuntimeError(f"einsum(): {error}") from None
    out = _fix(out, *arrays)
    if not arrow:  # implicit output (no "->"): letters used once, in alphabetical order
        counts = collections.Counter(c for c in inputs if c.isalpha())
        output = ("..." if "..." in inputs else "") + "".join(sorted(c for c in counts if counts[c] == 1))

    def backward(g):
        used = set(c for c in equation if c.isalpha())
        free = [c for c in string.ascii_letters if c not in used]
        n_ell = builtins.max([a.ndim - len(s.replace("...", "")) for s, a in zip(specs, arrays) if "..." in s],
                             default=0)
        ellipsis = "".join(free[:n_ell])

        def expand(spec, ndim):
            if "..." not in spec:
                return spec
            k = ndim - (len(spec) - 3)
            return spec.replace("...", ellipsis[n_ell - k:] if k else "")
        ins = [expand(s, a.ndim) for s, a in zip(specs, arrays)]
        out_spec = output.replace("...", ellipsis)
        sizes = {}
        for s, a in zip(ins, arrays):
            for c, n in zip(s, a.shape):
                sizes[c] = builtins.max(sizes.get(c, 1), n)
        full_arrays = [np.broadcast_to(a, [sizes[c] for c in s]) for s, a in zip(ins, arrays)]
        grads = []
        for k, (spec, a) in enumerate(zip(ins, arrays)):
            if not tensors[k].requires_grad:
                grads.append(None)
                continue
            others = [(ins[j], full_arrays[j]) for j in range(len(ins)) if j != k]
            available = set(out_spec) | set("".join(s for s, _ in others))
            unique = "".join(dict.fromkeys(spec))
            target = "".join(c for c in unique if c in available)
            gk = np.einsum(",".join([out_spec] + [s for s, _ in others]) + "->" + target,
                           g, *[f for _, f in others])
            gk = np.broadcast_to(gk.reshape([sizes[c] if c in target else 1 for c in unique]),
                                 [sizes[c] for c in unique])
            if len(unique) != len(spec):  # repeated letter (a diagonal, like "ii->i"): put it back on the diagonal
                z = np.zeros([sizes[c] for c in spec], dtype=gk.dtype)
                np.einsum(spec + "->" + unique, z)[...] = gk
                gk = z
            grads.append(_unbroadcast(gk, a.shape))
        return grads
    return _make(out, tuple(tensors), backward, "Einsum")


# ---------------------------------------------------------------- torch.* versions of tensor methods

def _function(name):
    def call(input, *args, **kwargs):  # noqa: A002
        return getattr(_as(input), name)(*args, **kwargs)
    call.__name__ = name
    return call


for _name in ("abs absolute exp log log2 log10 log1p expm1 sqrt rsqrt square sin cos tan tanh sinh cosh atan arctan asin "
              "acos sigmoid relu erf clamp clip clamp_min clamp_max reciprocal neg negative sign floor ceil round trunc "
              "sum nansum mean prod var std max min amax amin argmax argmin logsumexp norm cumsum cumprod softmax "
              "log_softmax topk sort argsort unique nonzero count_nonzero bincount reshape flatten unflatten permute "
              "transpose swapaxes swapdims t movedim moveaxis unsqueeze squeeze chunk split unbind select narrow gather "
              "take_along_dim masked_fill masked_select tril triu diagonal trace flip roll repeat_interleave "
              "index_select isnan isinf isfinite all any allclose equal nan_to_num maximum minimum lerp "
              "add sub mul div pow remainder fmod eq ne lt le gt ge logical_not logical_and logical_or "
              "broadcast_to clone detach numel").split():
    globals()[_name] = _function(_name)
subtract, multiply, divide, true_divide = sub, mul, div, div  # noqa: F821
greater, less, greater_equal, less_equal, not_equal = gt, lt, ge, le, ne  # noqa: F821


def broadcast_tensors(*tensors):
    shape = np.broadcast_shapes(*[t._a.shape for t in tensors])
    return tuple(t.expand(shape) for t in tensors)


def cdist(x1, x2, p=2.0):
    diff = x1.unsqueeze(-2) - x2.unsqueeze(-3)
    return diff.norm(p, dim=-1)


def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    return (x1 * x2).sum(dim) / (x1.norm(dim=dim).clamp_min(eps) * x2.norm(dim=dim).clamp_min(eps))


def tensordot(a, b, dims=2):
    return _wrap(np.tensordot(a._a, b._a, dims)) if not (a.requires_grad or b.requires_grad) else \
        _tensordot_grad(a, b, dims)


def _tensordot_grad(a, b, dims):
    letters = iter(string.ascii_letters)
    sa = [next(letters) for _ in range(a.dim())]
    sb = [next(letters) for _ in range(b.dim())]
    if isinstance(dims, _py_int):
        for i in range(dims):
            sb[i] = sa[a.dim() - dims + i]
        out = sa[:a.dim() - dims] + sb[dims:]
    else:
        for i, j in zip(*dims):
            sb[j] = sa[i]
        out = [c for c in sa if c not in sb] + [c for c in sb if c not in sa]
    return einsum("".join(sa) + "," + "".join(sb) + "->" + "".join(out), a, b)


# ---------------------------------------------------------------- saving

def save(obj, f, **kwargs):
    if hasattr(f, "write"):
        pickle.dump(obj, f)
    else:
        with open(f, "wb") as file:
            pickle.dump(obj, file)


def load(f, map_location=None, weights_only=None, **kwargs):
    if hasattr(f, "read"):
        return pickle.load(f)
    with open(f, "rb") as file:
        return pickle.load(file)


def compile(model=None, **kwargs):  # noqa: A001  (torch.compile: nothing to compile here)
    return model if model is not None else (lambda m: m)


FloatTensor = DoubleTensor = LongTensor = IntTensor = BoolTensor = Tensor

from . import autograd, linalg, nn, optim, utils  # noqa: E402,F401
