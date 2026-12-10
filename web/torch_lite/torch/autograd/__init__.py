"""torch.autograd for the browser stand-in: grad() and custom Functions."""
import numpy as np

import torch
from torch import Tensor, _make, _run_backward, _wrap


class Variable(Tensor):  # old API: Variable(t) is just t
    def __new__(cls, data, requires_grad=False):
        return _wrap(data._a, requires_grad)


def backward(tensors, grad_tensors=None, retain_graph=None, create_graph=False, inputs=None):
    tensors = [tensors] if isinstance(tensors, Tensor) else list(tensors)
    grads = grad_tensors if grad_tensors is not None else [None] * len(tensors)
    grads = [grads] if isinstance(grads, Tensor) else grads
    for t, g in zip(tensors, grads):
        t.backward(g)


def grad(outputs, inputs, grad_outputs=None, retain_graph=None, create_graph=False, allow_unused=None,
         materialize_grads=False):
    outputs = [outputs] if isinstance(outputs, Tensor) else list(outputs)
    single = isinstance(inputs, Tensor)
    inputs = [inputs] if single else list(inputs)
    if grad_outputs is None:
        grad_outputs = [None] * len(outputs)
    elif isinstance(grad_outputs, Tensor):
        grad_outputs = [grad_outputs]
    roots, seeds = [], []
    for out, g in zip(outputs, grad_outputs):
        if not out.requires_grad:
            raise RuntimeError("element 0 of tensors does not require grad and does not have a grad_fn")
        if g is None:
            if out.numel() != 1:
                raise RuntimeError("grad can be implicitly created only for scalar outputs")
            g = np.ones_like(out._a)
        roots.append(out)
        seeds.append(np.asarray(g._a if isinstance(g, Tensor) else g, dtype=out._a.dtype))
    found = _run_backward(roots, seeds, targets=inputs)
    result = []
    for t in inputs:
        g = found.get(id(t))
        if g is None and not (allow_unused or materialize_grads):
            raise RuntimeError("One of the differentiated Tensors appears to not have been used in the graph. "
                               "Set allow_unused=True if this is the desired behavior.")
        if g is None and materialize_grads:
            g = np.zeros_like(t._a)
        if g is None:
            result.append(None)
            continue
        g = np.broadcast_to(g, t._a.shape).astype(t._a.dtype)
        if create_graph:
            # the values are right, and the result stays part of the graph, but backpropagating through it
            # (a second derivative) isn't supported here
            result.append(_make(g, tuple(inputs) + tuple(roots), _no_second_derivative, "AutogradGrad"))
        else:
            result.append(_wrap(g))
    return tuple(result)


def _no_second_derivative(g):
    raise NotImplementedError("backpropagating through torch.autograd.grad(..., create_graph=True) (second "
                              "derivatives) isn't in the browser's stand-in torch; the desktop app has the real torch")


class _Context:
    def __init__(self):
        self.saved_tensors = ()
        self.needs_input_grad = ()

    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors

    def mark_non_differentiable(self, *tensors):
        pass

    def mark_dirty(self, *tensors):
        pass

    def set_materialize_grads(self, value):
        pass


class Function:
    """class MyFn(torch.autograd.Function): @staticmethod forward(ctx, ...) / backward(ctx, grad_output)."""

    @classmethod
    def apply(cls, *args):
        ctx = _Context()
        ctx.needs_input_grad = tuple(isinstance(a, Tensor) and a.requires_grad for a in args)
        with torch.no_grad():
            out = cls.forward(ctx, *args)
        tensor_args = tuple(a for a in args if isinstance(a, Tensor))
        positions = [i for i, a in enumerate(args) if isinstance(a, Tensor)]
        many = isinstance(out, tuple)
        outs = out if many else (out,)

        def backward_for(index):
            def backward(g):
                grads = [np.zeros_like(o._a) for o in outs]
                grads[index] = g
                result = cls.backward(ctx, *[_wrap(x) for x in grads])
                result = result if isinstance(result, tuple) else (result,)
                if len(result) != len(args):
                    raise RuntimeError(f"function {cls.__name__}Backward returned an incorrect number of gradients "
                                       f"(expected {len(args)}, got {len(result)})")
                return [None if result[i] is None else torch._arr(result[i]) for i in positions]
            return backward
        made = tuple(_make(o._a, tensor_args, backward_for(i), cls.__name__) for i, o in enumerate(outs))
        return made if many else made[0]

    @staticmethod
    def forward(ctx, *args):
        raise NotImplementedError("You must implement the forward function for custom autograd.Function.")

    @staticmethod
    def backward(ctx, *grad_outputs):
        raise NotImplementedError("You must implement the backward function for custom autograd.Function.")


class _Functional:
    @staticmethod
    def jacobian(func, inputs):
        out = func(inputs)
        rows = []
        for i in range(out.numel()):
            seed = np.zeros(out.numel(), dtype=out._a.dtype)
            seed[i] = 1
            rows.append(grad(out, inputs, torch.tensor(seed.reshape(out.shape)), allow_unused=True)[0])
        return torch.stack(rows).reshape(tuple(out.shape) + tuple(inputs.shape))


functional = _Functional()
