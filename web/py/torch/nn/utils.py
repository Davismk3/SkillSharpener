"""torch.nn.utils for the browser stand-in."""
import math

import numpy as np

import torch


def _grads(parameters):
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    return [p for p in parameters if p.grad is not None]


def clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None):
    params = _grads(parameters)
    if not params:
        return torch.tensor(0.0)
    if norm_type == math.inf:
        total = max(float(np.abs(p.grad._a).max()) for p in params)
    else:
        total = sum(float((np.abs(p.grad._a) ** norm_type).sum()) for p in params) ** (1 / norm_type)
    if error_if_nonfinite and not math.isfinite(total):
        raise RuntimeError(f"The total norm of order {norm_type} for gradients from `parameters` is non-finite")
    scale = max_norm / (total + 1e-6)
    if scale < 1:
        for p in params:
            p.grad._a = (p.grad._a * scale).astype(p.grad._a.dtype)
    return torch.tensor(total)


def clip_grad_value_(parameters, clip_value, foreach=None):
    for p in _grads(parameters):
        p.grad._a = np.clip(p.grad._a, -clip_value, clip_value)


def parameters_to_vector(parameters):
    return torch.cat([p.reshape(-1) for p in parameters])


def vector_to_parameters(vec, parameters):
    start = 0
    for p in parameters:
        n = p.numel()
        p._a[...] = vec._a[start:start + n].reshape(p._a.shape)
        start += n
