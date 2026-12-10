"""torch.optim for the browser stand-in: SGD, Adam, AdamW, RMSprop, Adagrad and a few schedulers."""
import math

import numpy as np

import torch

from . import lr_scheduler  # noqa: F401


class Optimizer:
    def __init__(self, params, defaults):
        self.defaults = defaults
        if isinstance(params, torch.Tensor):
            raise TypeError("params argument given to the optimizer should be an iterable of Tensors or dicts, but "
                            "got torch.FloatTensor")
        params = list(params)
        if not params:
            raise ValueError("optimizer got an empty parameter list")
        groups = params if isinstance(params[0], dict) else [{"params": params}]
        self.param_groups = []
        for group in groups:
            group = dict(group)
            group["params"] = list(group["params"])
            for key, value in defaults.items():
                group.setdefault(key, value)
            self.param_groups.append(group)
        self.state = {}

    def zero_grad(self, set_to_none=True):
        for group in self.param_groups:
            for p in group["params"]:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad._a[...] = 0

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state.setdefault(id(p), {"step": 0})
                state["step"] += 1
                new = self._update(p._a, p.grad._a.astype(p._a.dtype), state, group)
                p._a[...] = new.astype(p._a.dtype)
        return loss

    def add_param_group(self, group):
        group = dict(group)
        group["params"] = list(group["params"])
        for key, value in self.defaults.items():
            group.setdefault(key, value)
        self.param_groups.append(group)

    def state_dict(self):
        return {"state": dict(self.state), "param_groups": [{k: v for k, v in g.items() if k != "params"}
                                                           for g in self.param_groups]}

    def load_state_dict(self, state_dict):
        for group, saved in zip(self.param_groups, state_dict["param_groups"]):
            group.update(saved)

    def __repr__(self):
        lines = [type(self).__name__ + " ("]
        for i, group in enumerate(self.param_groups):
            lines.append(f"Parameter Group {i}")
            for key in sorted(k for k in group if k != "params"):
                lines.append(f"    {key}: {group[key]}")
        return "\n".join(lines) + "\n)"


class SGD(Optimizer):
    def __init__(self, params, lr=1e-3, momentum=0, dampening=0, weight_decay=0, nesterov=False, maximize=False):
        super().__init__(params, dict(lr=lr, momentum=momentum, dampening=dampening, weight_decay=weight_decay,
                                      nesterov=nesterov, maximize=maximize))

    def _update(self, p, g, state, group):
        if group["maximize"]:
            g = -g
        if group["weight_decay"]:
            g = g + group["weight_decay"] * p
        if group["momentum"]:
            buf = state.get("momentum_buffer")
            buf = g.copy() if buf is None else group["momentum"] * buf + (1 - group["dampening"]) * g
            state["momentum_buffer"] = buf
            g = g + group["momentum"] * buf if group["nesterov"] else buf
        return p - group["lr"] * g


class Adam(Optimizer):
    decoupled = False

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0, amsgrad=False, maximize=False):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, amsgrad=amsgrad,
                                      maximize=maximize))

    def _update(self, p, g, state, group):
        if group["maximize"]:
            g = -g
        lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
        if wd and self.decoupled:
            p = p * (1 - lr * wd)
        elif wd:
            g = g + wd * p
        m = state.get("exp_avg", np.zeros_like(p))
        v = state.get("exp_avg_sq", np.zeros_like(p))
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        state["exp_avg"], state["exp_avg_sq"] = m, v
        t = state["step"]
        m_hat = m / (1 - b1 ** t)
        if group["amsgrad"]:
            state["max_exp_avg_sq"] = np.maximum(state.get("max_exp_avg_sq", v), v)
            v = state["max_exp_avg_sq"]
        v_hat = v / (1 - b2 ** t)
        return p - lr * m_hat / (np.sqrt(v_hat) + eps)


class AdamW(Adam):
    decoupled = True

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2, amsgrad=False,
                 maximize=False):
        super().__init__(params, lr, betas, eps, weight_decay, amsgrad, maximize)


class RMSprop(Optimizer):
    def __init__(self, params, lr=1e-2, alpha=0.99, eps=1e-8, weight_decay=0, momentum=0, centered=False):
        super().__init__(params, dict(lr=lr, alpha=alpha, eps=eps, weight_decay=weight_decay, momentum=momentum,
                                      centered=centered))

    def _update(self, p, g, state, group):
        if group["weight_decay"]:
            g = g + group["weight_decay"] * p
        sq = group["alpha"] * state.get("square_avg", np.zeros_like(p)) + (1 - group["alpha"]) * g * g
        state["square_avg"] = sq
        avg = sq
        if group["centered"]:
            mean = group["alpha"] * state.get("grad_avg", np.zeros_like(p)) + (1 - group["alpha"]) * g
            state["grad_avg"] = mean
            avg = sq - mean * mean
        step = g / (np.sqrt(avg) + group["eps"])
        if group["momentum"]:
            buf = group["momentum"] * state.get("momentum_buffer", np.zeros_like(p)) + step
            state["momentum_buffer"] = buf
            step = buf
        return p - group["lr"] * step


class Adagrad(Optimizer):
    def __init__(self, params, lr=1e-2, lr_decay=0, weight_decay=0, initial_accumulator_value=0, eps=1e-10):
        super().__init__(params, dict(lr=lr, lr_decay=lr_decay, weight_decay=weight_decay, eps=eps,
                                      initial_accumulator_value=initial_accumulator_value))

    def _update(self, p, g, state, group):
        if group["weight_decay"]:
            g = g + group["weight_decay"] * p
        total = state.get("sum", np.full_like(p, group["initial_accumulator_value"])) + g * g
        state["sum"] = total
        lr = group["lr"] / (1 + (state["step"] - 1) * group["lr_decay"])
        return p - lr * g / (np.sqrt(total) + group["eps"])


del math
