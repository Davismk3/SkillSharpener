"""Long PyTorch questions that run your code: whole training scripts, loss functions, and physics losses.

Graded by running the answer with torch (the real one on the desktop; the NumPy stand-in in web/torch_lite in the
browser) and checking what it produced: how well the trained model fits, the fitted parameters, or the loss value
on test tensors. Every model answer passes in both."""
import ast
import io
import math
import random
import re
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from coding import TookTooLong, call_limited, with_reveal
from question import CORRECT, INCORRECT, RETRY, Question
from rich import code_block


def load_torch():
    try:
        import torch
    except ImportError:  # no real torch installed: use the stand-in the web app uses
        sys.path.insert(0, str(Path(__file__).resolve().parent / "web" / "torch_lite"))
        import torch
    return torch


def with_stand_ins(model, stand_ins):
    """The model answer with the stand-in data lines added after its imports."""
    lines = model.strip("\n").split("\n")
    after = max((i + 1 for i, line in enumerate(lines) if line.startswith(("import ", "from "))), default=0)
    block = [f"{name} = {value}" for name, value in stand_ins.items()]
    width = max(len(line) for line in block) + 2
    block = [f"{line:<{width}}# stand-in data: grading swaps in the real {name}"
             for line, name in zip(block, stand_ins)]
    return "\n" + "\n".join(lines[:after] + [""] + block + lines[after:]) + "\n"


def drop_stand_ins(tree, names):
    """Remove top-level assignments to the stand-in names; returns the names that were assigned."""
    def targets(node):
        if isinstance(node, ast.Name):
            return [node.id]
        if isinstance(node, (ast.Tuple, ast.List)):
            return [name for element in node.elts for name in targets(element)]
        return [None]
    kept, assigned = [], set()
    for statement in tree.body:
        if isinstance(statement, (ast.Assign, ast.AnnAssign)) and statement.value is not None:
            found = [name for target in (statement.targets if isinstance(statement, ast.Assign) else [statement.target])
                     for name in targets(target)]
            if found and all(name in names for name in found):
                assigned.update(found)
                continue
        kept.append(statement)
    tree.body = kept
    return assigned


def torch_code_question(task, check, model, why="", hint=None, setup=None, require=(), forbid=(), seconds=15,
                        script=True, stand_ins=None):
    """
    task:    what to write
    check:   function(namespace, given, torch) -> True / ("ok", detail) when it worked, or a string saying what's wrong
    model:   a model answer (commented), shown after grading
    setup:   function(torch) -> dict of the data (keys starting with _ are hidden answers)
    stand_ins: {name: expression}: the script starts by defining the data with these (ones / zeros of the right
             shape) so it runs on its own; grading drops those lines and runs it on the real data instead
    require: [(regex, message)] the technique the question is about; forbid: [(regex, message)] shortcuts ruled out
    """
    kind = "a complete script" if script else "the function; a few lines"
    stand_ins = stand_ins or {}
    if stand_ins:
        lines = "\n".join(f"{name} = {value}" for name, value in stand_ins.items())
        task += ("\nStart your script with stand-in data of the right shape (grading swaps these lines for the real "
                 f"data):\n{code_block(lines, 'python')}")
        model = with_stand_ins(model, stand_ins)
    prompt = f"{task}\n(write PyTorch: {kind})\n= ?: "
    wrong_tail = f"\n\nModel answer:\n{code_block(model, 'python')}"
    note = f"\n{why}" if why else ""

    def grade(response):
        code = response.strip("\n")
        if not code.strip():
            return RETRY, "Write some code."
        try:
            tree = ast.parse(code, "<your answer>")
        except SyntaxError as e:
            return RETRY, f"Syntax error (line {e.lineno}): {e.msg}. Fix it and submit again."
        assigned = drop_stand_ins(tree, stand_ins)
        missing = [name for name in stand_ins if name not in assigned]
        if missing:
            needed = "; ".join(f"{name} = {stand_ins[name]}" for name in missing)
            return RETRY, (f"Start the script by defining the stand-in data: {needed} (grading swaps it for the real "
                           "data). Add it and submit again.")
        compiled = compile(tree, "<your answer>", "exec")
        bare = re.sub(r"#.*", "", code)
        for regex, message in forbid:
            if re.search(regex, bare):
                return RETRY, f"{message} Change it and submit again."
        for regex, message in require:
            if not re.search(regex, bare):
                return RETRY, f"{message} Change it and submit again."
        torch = load_torch()
        import torch.nn as nn
        import torch.nn.functional as F
        torch.set_grad_enabled(True)
        torch.manual_seed(0)
        random.seed(0)
        given = setup(torch) if setup else {}  # keys starting with _ are the hidden answers, not given to the code
        visible = {k: v for k, v in given.items() if not k.startswith("_")}
        namespace = {"__name__": "__main__", "torch": torch, "nn": nn, "F": F, "math": math, **visible}
        try:
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                call_limited(exec, compiled, namespace, limit=10_000_000, seconds=seconds, only_file="<your answer>")
        except TookTooLong:
            return INCORRECT, ("Incorrect: it ran too long. Train for fewer steps (a few thousand is plenty here) or "
                               f"check for an endless loop.{wrong_tail}")
        except Exception as e:
            return INCORRECT, f"Incorrect, your code raised {type(e).__name__}: {e}{wrong_tail}"
        finally:
            torch.set_grad_enabled(True)
        try:
            with redirect_stdout(io.StringIO()):
                result = check(namespace, given, torch)
        except Exception as e:
            return INCORRECT, f"Incorrect: checking your answer raised {type(e).__name__}: {e}{wrong_tail}"
        if isinstance(result, str):
            return INCORRECT, f"Incorrect: {result}{note}{wrong_tail}"
        detail = f" ({result[1]})" if isinstance(result, tuple) else ""
        return CORRECT, f"Correct!{detail}{note}\n\nAlternative approach:\n{code_block(model, 'python')}"

    question = with_reveal(Question(prompt, grade, hint, multiline=True), model, "python")
    question.needs_torch = True  # the web app loads NumPy (for the stand-in torch) before grading
    return question


# ---------------------------------------------------------------- checks

TRAINS = [(r"\.backward \(", "Call loss.backward() to compute the gradients."),
          (r"\.step \(", "Call optimizer.step() to update the parameters."),
          (r"zero_grad \(", "Clear the old gradients each step with optimizer.zero_grad().")]
TRAINS = [(regex.replace(" ", r"\s*"), message) for regex, message in TRAINS]


def get_model(ns, torch, name="model"):
    model = ns.get(name)
    if not isinstance(model, torch.nn.Module):
        return None, f"define `{name}`, an nn.Module (for example an nn.Sequential), and train it"
    model.eval()
    return model, None


def fit_check(inputs, target, tolerance, label):
    """The trained `model` must be within tolerance of target(x) at every training input."""
    def check(ns, given, torch):
        model, problem = get_model(ns, torch)
        if problem:
            return problem
        x = inputs(torch)
        with torch.no_grad():
            pred = model(x)
        if pred.numel() != x.shape[0]:
            return f"model(x) for x of shape {tuple(x.shape)} should give {(x.shape[0], 1)}, but it gave {tuple(pred.shape)}"
        err = (pred.reshape(-1) - target(torch, x).reshape(-1)).abs()
        worst = int(err.argmax())
        if float(err.max()) > tolerance:
            point = ", ".join(f"{float(v):.2f}" for v in x[worst].reshape(-1))
            return (f"after training, model(x) is off by {float(err.max()):.3f} at x = ({point}); it must be within "
                    f"{tolerance} of {label} everywhere. Train for more steps, raise the learning rate, or widen the "
                    "hidden layer.")
        return "ok", f"largest error after training: {float(err.max()):.4f}"
    return check


def close(a, b, rel=1e-3, abs_=1e-5):
    return abs(a - b) <= abs_ + rel * abs(b)


def params_check(*names, tolerance=0.01):
    """Fitted values: names of (expression in the namespace, key of the true value in `given`)."""
    def check(ns, given, torch):
        for expression, key in names:
            try:
                value = float(eval(expression, dict(ns)))
            except NameError as e:
                return f"your code needs to define {str(e).split(chr(39))[1]!r}"
            except Exception as e:
                return f"couldn't read {expression}: {type(e).__name__}: {e}"
            if abs(value - given[key]) > tolerance:
                return (f"after training, {expression} is {value:.4f} but the data was made with {given[key]:.4f} "
                        f"(it must be within {tolerance}). Train longer or raise the learning rate.")
        return "ok", ", ".join(f"{expression} = {float(eval(expression, dict(ns))):.4f}" for expression, _ in names)
    return check


def function_check(name, cases, reference, grads=True, rel=1e-3):
    """Call the answer's function on fresh test inputs and compare with the reference value."""
    def check(ns, given, torch):
        function = ns.get(name)
        if not callable(function):
            return f"define a function `{name}`"
        for make in cases:
            args = make(torch)
            with torch.no_grad():
                copies = [a.detach().clone() if isinstance(a, torch.Tensor) else a for a in args]
            expected = float(reference(torch, *copies))
            got = function(*args)
            if not isinstance(got, torch.Tensor):
                return (f"`{name}` should return a tensor (it returned {type(got).__name__}): keep it a tensor so "
                        "loss.backward() can flow through it")
            if got.numel() != 1:
                return f"`{name}` should return one number (a 0-d tensor), but it returned shape {tuple(got.shape)}"
            value = float(got.detach().reshape(-1)[0])
            if not math.isfinite(value):
                return f"`{name}` returned {value} for the test inputs (overflow? see the hint)"
            if not close(value, expected, rel):
                return f"for the test inputs, `{name}` returned {value:.5g}, but the right value is {expected:.5g}"
            needs = any(isinstance(a, torch.Tensor) and a.requires_grad for a in args) or any(
                isinstance(a, torch.nn.Module) and any(p.requires_grad for p in a.parameters()) for a in args)
            if grads and needs and not got.requires_grad:
                return (f"the value is right, but it carries no gradient, so training can't use it (avoid .item(), "
                        f"float(), NumPy, and .detach() inside the loss{grads if isinstance(grads, str) else ''})")
        return "ok", f"matches on {len(cases)} test input{'s' * (len(cases) != 1)}"
    return check


def rand(torch, *shape, grad=False, scale=1.0):
    t = torch.randn(*shape) * scale
    return t.requires_grad_(grad)


# ---------------------------------------------------------------- training scripts

def sin_question():
    return torch_code_question(
        "Write a complete script that trains a small neural network to learn `sin(x)` at the inputs "
        "`x = [0, 0.25, 0.5, 0.75, 1.0]`. Make `x` a `(5, 1)` float tensor and `y = torch.sin(x)`, build `model` "
        "(maps `(N, 1)` to `(N, 1)`), and train it with an optimizer and an MSE loss. When your script ends, "
        "`model(x)` must be within 0.02 of `sin(x)` at every input.",
        fit_check(lambda torch: torch.tensor([[0.0], [0.25], [0.5], [0.75], [1.0]]),
                  lambda torch, x: torch.sin(x), 0.02, "sin(x)"),
        r'''
import torch                      # tensors and autograd
import torch.nn as nn             # layers (nn.Linear, ...) and losses (nn.MSELoss)

# the 5 inputs as a column, shape (5, 1): 5 samples with 1 feature each
x = torch.tensor([[0.0], [0.25], [0.5], [0.75], [1.0]])
# the targets, also (5, 1): sin of each input
y = torch.sin(x)

# a small MLP: 1 input -> 32 hidden units -> 1 output; Tanh is smooth, like sin
model = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 1))
# Adam adapts each parameter's step size; lr=0.01 trains this in a few hundred steps
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
# mean squared error between the predictions and the targets
loss_fn = nn.MSELoss()

for step in range(2000):          # 2000 full-batch training steps
    optimizer.zero_grad()         # clear the gradients left over from the last step
    loss = loss_fn(model(x), y)   # forward pass, then the loss
    loss.backward()               # backprop: fills p.grad for every parameter
    optimizer.step()              # move every parameter against its gradient

print(loss.item())                # tiny by now (around 1e-6)
''',
        "The loop is the same for almost every model: zero_grad, forward, loss, backward, step. Five points are easy to "
        "fit exactly; learning sin between them would need more points.",
        "x = torch.tensor([[0.0], [0.25], ...]); a Linear-Tanh-Linear model; Adam(lr=0.01); loop: zero_grad, loss, "
        "backward, step.",
        require=TRAINS)


def square_question():
    return torch_code_question(
        "Write a script that trains `model` to approximate `y = x**2` on 21 evenly spaced points from -1 to 1 "
        "(`x = torch.linspace(-1, 1, 21).unsqueeze(1)`, shape `(21, 1)`). When it ends, `model(x)` must be within "
        "0.03 of `x**2` at every point.",
        fit_check(lambda torch: torch.linspace(-1, 1, 21).unsqueeze(1), lambda torch, x: x ** 2, 0.03, "x**2"),
        r'''
import torch                      # tensors and autograd
import torch.nn as nn             # layers and losses

# 21 points from -1 to 1; unsqueeze(1) turns shape (21,) into a column (21, 1)
x = torch.linspace(-1, 1, 21).unsqueeze(1)
# the targets: x squared, same (21, 1) shape
y = x ** 2

# 1 -> 32 -> 32 -> 1 with Tanh between the layers
model = nn.Sequential(nn.Linear(1, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 1))
# Adam with a moderate learning rate
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for step in range(2000):          # full-batch steps over all 21 points
    optimizer.zero_grad()         # reset the accumulated gradients
    loss = ((model(x) - y) ** 2).mean()   # MSE written out by hand
    loss.backward()               # gradients of the loss for every weight
    optimizer.step()              # one Adam update
''',
        "A curve needs a nonlinearity (Tanh or ReLU) between the Linear layers: without one, any stack of Linear layers "
        "is still a straight line.",
        "linspace + unsqueeze for x, a small MLP with Tanh, Adam, and the usual training loop.",
        require=TRAINS)


def product_question():
    return torch_code_question(
        "Write a script that trains `model` to learn the 2-input function `f(a, b) = a * b` on a 10 x 10 grid over "
        "`[-1, 1] x [-1, 1]`: build `X` with shape `(100, 2)` (every pair of grid values) and `y = X[:, 0] * X[:, 1]` "
        "(make it `(100, 1)` to match the model's output). When it ends, `model(X)` must be within 0.05 of `a * b` "
        "at every grid point.",
        fit_check(lambda torch: torch.stack(torch.meshgrid(torch.linspace(-1, 1, 10), torch.linspace(-1, 1, 10),
                                                           indexing="ij"), -1).reshape(-1, 2),
                  lambda torch, X: X[:, 0] * X[:, 1], 0.05, "a * b"),
        r'''
import torch                      # tensors and autograd
import torch.nn as nn             # layers

# 10 evenly spaced values in [-1, 1] for each input
g = torch.linspace(-1, 1, 10)
# meshgrid pairs every a with every b; stack -> (10, 10, 2); reshape -> (100, 2)
X = torch.stack(torch.meshgrid(g, g, indexing="ij"), dim=-1).reshape(-1, 2)
# the target a*b for every row, as a (100, 1) column
y = (X[:, 0] * X[:, 1]).unsqueeze(1)

# 2 inputs -> 64 hidden -> 1 output
model = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 1))
# Adam, a common default for small regression problems
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
# mean squared error
loss_fn = nn.MSELoss()

for step in range(3000):          # full-batch steps over all 100 points
    optimizer.zero_grad()         # clear old gradients
    loss = loss_fn(model(X), y)   # forward pass + loss
    loss.backward()               # backprop
    optimizer.step()              # update
''',
        "The output must be (100, 1) like y: comparing (100, 1) with (100,) would broadcast to (100, 100) and train "
        "on the wrong thing (PyTorch warns about it).",
        "torch.meshgrid(g, g, indexing='ij') then stack and reshape(-1, 2) for the inputs.",
        require=TRAINS)


def line_question():
    a, b = round(random.uniform(-3, 3), 2), round(random.uniform(-2, 2), 2)

    def setup(torch):
        X = torch.linspace(-1, 1, 50).unsqueeze(1)
        return {"X": X, "Y": a * X + b, "_slope": a, "_intercept": b}
    return torch_code_question(
        "The data: `X` and `Y`, both `(50, 1)`, points on a straight line `Y = a*X + b` (you don't know `a` or `b`). "
        "Fit them with `model = nn.Linear(1, 1)` using gradient descent (`torch.optim.SGD`). When your script ends, "
        "`model.weight` and `model.bias` must match `a` and `b` to within 0.01.",
        params_check(("model.weight.item()", "_slope"), ("model.bias.item()", "_intercept")),
        r'''
import torch                      # tensors and autograd
import torch.nn as nn             # nn.Linear and nn.MSELoss

# one weight and one bias: model(X) = X @ weight.T + bias
model = nn.Linear(1, 1)
# plain gradient descent; lr=0.1 is stable because X is in [-1, 1]
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
# mean squared error
loss_fn = nn.MSELoss()

for step in range(1000):          # full-batch gradient descent steps
    optimizer.zero_grad()         # forget the last step's gradients
    loss = loss_fn(model(X), Y)   # how far the line is from the points
    loss.backward()               # d(loss)/d(weight) and d(loss)/d(bias)
    optimizer.step()              # weight -= lr * grad, bias -= lr * grad

print(model.weight.item(), model.bias.item())   # the fitted a and b
''',
        "This is linear regression trained the neural-network way; the same loop trains any model. (The exact answer "
        "also comes from least squares: torch.linalg.lstsq.)",
        "model = nn.Linear(1, 1); SGD(model.parameters(), lr=0.1); 1000 steps of the usual loop.",
        setup=setup, stand_ins={'X': 'torch.ones(50, 1)', 'Y': 'torch.zeros(50, 1)'}, require=TRAINS)


def loader_question():
    a, b = round(random.uniform(-3, 3), 2), round(random.uniform(-2, 2), 2)

    def setup(torch):
        X = torch.rand(64, 1) * 2 - 1
        return {"X": X, "Y": a * X + b, "_slope": a, "_intercept": b}
    return torch_code_question(
        "The data: `X` and `Y`, both `(64, 1)`, with `Y = a*X + b`. Train `model = nn.Linear(1, 1)` in mini-batches: "
        "wrap them in a `TensorDataset`, loop over a `DataLoader(..., batch_size=16, shuffle=True)` for several epochs, "
        "and take one optimizer step per batch. At the end `model.weight` and `model.bias` must match `a` and `b` "
        "to within 0.01.",
        params_check(("model.weight.item()", "_slope"), ("model.bias.item()", "_intercept")),
        r'''
import torch                                          # tensors and autograd
import torch.nn as nn                                 # nn.Linear and losses
from torch.utils.data import DataLoader, TensorDataset   # batching utilities

# pairs (X[i], Y[i]); indexing the dataset gives one pair
dataset = TensorDataset(X, Y)
# yields shuffled batches of 16 pairs, stacked: xb (16, 1), yb (16, 1)
loader = DataLoader(dataset, batch_size=16, shuffle=True)

# the line to fit: one weight and one bias
model = nn.Linear(1, 1)
# SGD over mini-batches: each step sees 16 points
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
# mean squared error
loss_fn = nn.MSELoss()

for epoch in range(200):                              # one epoch = one pass over all 64 points
    for xb, yb in loader:                             # 4 batches per epoch
        optimizer.zero_grad()                         # clear gradients from the last batch
        loss = loss_fn(model(xb), yb)                 # loss on this batch only
        loss.backward()                               # gradients from this batch
        optimizer.step()                              # one update per batch
''',
        "Mini-batches make each step cheaper and noisier; with shuffle=True every epoch sees the data in a new order.",
        "TensorDataset(X, Y) -> DataLoader(dataset, batch_size=16, shuffle=True); two nested loops: epochs, batches.",
        setup=setup, stand_ins={'X': 'torch.ones(64, 1)', 'Y': 'torch.zeros(64, 1)'},
        require=TRAINS + [(r"DataLoader\s*\(", "Use a DataLoader for the mini-batches."),
                          (r"TensorDataset\s*\(", "Wrap X and Y in a TensorDataset.")])


def xor_check(ns, given, torch):
    model, problem = get_model(ns, torch)
    if problem:
        return problem
    X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    with torch.no_grad():
        logits = model(X).reshape(-1)
    if logits.numel() != 4:
        return f"model(X) should give one logit per row (shape (4, 1)), but it gave {tuple(model(X).shape)}"
    got = [int(v > 0) for v in logits.tolist()]
    if got != [0, 1, 1, 0]:
        return (f"after training, (model(X) > 0) gives {got} instead of [0, 1, 1, 0]. Use a hidden layer with a "
                "nonlinearity, and train longer.")
    return "ok", "logits " + ", ".join(f"{v:+.2f}" for v in logits.tolist())


def xor_question():
    return torch_code_question(
        "Write a script that trains `model` to compute XOR. Inputs `X = [[0, 0], [0, 1], [1, 0], [1, 1]]` (float, "
        "shape `(4, 2)`), targets `[0, 1, 1, 0]` (float, shape `(4, 1)`). The model outputs one logit per row; use "
        "`nn.BCEWithLogitsLoss`. At the end, `model(X) > 0` must be true exactly for the rows whose XOR is 1.",
        xor_check,
        r'''
import torch                      # tensors and autograd
import torch.nn as nn             # layers and losses

# the four input pairs, one per row: shape (4, 2)
X = torch.tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
# XOR of each pair, as floats in a (4, 1) column (BCE needs float targets)
y = torch.tensor([[0.0], [1.0], [1.0], [0.0]])

# XOR isn't linearly separable, so a hidden layer + nonlinearity is required
model = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
# Adam with a fairly high learning rate: only 4 points
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
# sigmoid + binary cross-entropy in one numerically stable step
loss_fn = nn.BCEWithLogitsLoss()

for step in range(1000):          # full-batch steps
    optimizer.zero_grad()         # clear old gradients
    loss = loss_fn(model(X), y)   # raw logits in; the loss applies the sigmoid
    loss.backward()               # backprop
    optimizer.step()              # update

print((model(X) > 0).int().flatten())   # tensor([0, 1, 1, 0], dtype=torch.int32)
''',
        "A single Linear layer draws one straight line, and no line separates XOR's 1s from its 0s: that's the classic "
        "reason hidden layers exist. BCEWithLogitsLoss takes raw logits (no sigmoid in the model).",
        "nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1)), BCEWithLogitsLoss, Adam(lr=0.05).",
        require=TRAINS)


def map_question():
    """Learn an arbitrary mapping: given rows of A, produce the matching rows of B."""
    n, d_in, d_out = random.randint(4, 6), random.randint(2, 3), random.randint(1, 2)
    rows = random.sample([[a, b, c][:d_in] for a in range(-2, 3) for b in range(-2, 3) for c in range(-2, 3)], n)
    A = [[float(v) for v in row] for row in rows]
    B = [[round(random.uniform(-1, 1), 1) for _ in range(d_out)] for _ in range(n)]

    def check(ns, given, torch):
        model, problem = get_model(ns, torch)
        if problem:
            return problem
        with torch.no_grad():
            pred = model(torch.tensor(A))
        if tuple(pred.shape) != (n, d_out):
            return f"model(A) should have shape {(n, d_out)}, but it has {tuple(pred.shape)}"
        err = float((pred - torch.tensor(B)).abs().max())
        if err > 0.05:
            return (f"after training, model(A) is up to {err:.3f} away from B; it must be within 0.05 everywhere. "
                    "Train longer or use a wider hidden layer.")
        return "ok", f"largest error: {err:.4f}"

    def rows_text(m):
        return "[" + ",\n     ".join("[" + ", ".join(f"{v:g}" for v in row) + "]" for row in m) + "]"
    return torch_code_question(
        f"Train `model` to map each row of `A` to the same row of `B`:\n"
        + code_block(f"A = {rows_text(A)}\nB = {rows_text(B)}", "python")
        + f"\n`model(A)` (A as a float tensor, shape `({n}, {d_in})`) must come within 0.05 of `B` (shape "
          f"`({n}, {d_out})`) in every entry.",
        check,
        f'''
import torch                      # tensors and autograd
import torch.nn as nn             # layers

A = torch.tensor({[[v for v in row] for row in A]})   # ({n}, {d_in}) inputs
B = torch.tensor({B})   # ({n}, {d_out}) targets

# B isn't a linear function of A, so give the model a hidden layer to bend with
model = nn.Sequential(nn.Linear({d_in}, 32), nn.Tanh(), nn.Linear(32, {d_out}))
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

for step in range(2000):          # full batch: all {n} rows every step
    optimizer.zero_grad()         # clear old gradients
    loss = ((model(A) - B) ** 2).mean()   # mean squared error
    loss.backward()               # gradients for every weight
    optimizer.step()              # update
''',
        "With only a few points, a small network can fit any mapping: the hidden layer's nonlinearity lets it bend "
        "away from a straight line. (On real data, fitting the training rows this exactly would be overfitting.)",
        "nn.Sequential(nn.Linear(d_in, 32), nn.Tanh(), nn.Linear(32, d_out)), MSE loss, Adam(lr=0.01), ~2000 steps.",
        require=TRAINS)


def clusters_setup(torch):
    centers = [(0.0, 2.0), (-2.0, -1.0), (2.0, -1.0)]
    points, labels = [], []
    rng = random.Random(7)
    for label, (cx, cy) in enumerate(centers):
        for _ in range(30):
            points.append([cx + rng.gauss(0, 0.5), cy + rng.gauss(0, 0.5)])
            labels.append(label)
    return {"X": torch.tensor(points), "labels": torch.tensor(labels)}


def clusters_check(ns, given, torch):
    model, problem = get_model(ns, torch)
    if problem:
        return problem
    with torch.no_grad():
        logits = model(given["X"])
    if tuple(logits.shape) != (90, 3):
        return f"model(X) should give (90, 3) logits (one score per class), but it gave {tuple(logits.shape)}"
    accuracy = float((logits.argmax(1) == given["labels"]).float().mean())
    if accuracy < 0.97:
        return f"after training, only {accuracy:.0%} of the points are classified right (needs 97%)"
    return "ok", f"training accuracy {accuracy:.0%}"


def clusters_question():
    return torch_code_question(
        "`X` (shape `(90, 2)`, float) holds 2-D points from three clusters, and `labels` (shape `(90,)`, long) holds "
        "each point's class, 0, 1 or 2. Write a script that trains `model` (2 inputs, 3 output logits) with "
        "`nn.CrossEntropyLoss`. At the end, `model(X).argmax(1)` must match `labels` for at least 97% of the points.",
        clusters_check,
        r'''
import torch                      # tensors and autograd
import torch.nn as nn             # layers and losses

# 2 features in, one logit per class out (no softmax: the loss does it)
model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 3))
# Adam
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
# log-softmax + negative log-likelihood; targets are class indices (long)
loss_fn = nn.CrossEntropyLoss()

for step in range(500):           # full-batch steps
    optimizer.zero_grad()         # clear old gradients
    loss = loss_fn(model(X), labels)   # logits (90, 3) vs class ids (90,)
    loss.backward()               # backprop
    optimizer.step()              # update

# the predicted class is the largest logit; compare with the labels
accuracy = (model(X).argmax(dim=1) == labels).float().mean()
print(accuracy.item())            # 1.0 for these well-separated clusters
''',
        "CrossEntropyLoss wants raw logits (N, C) and integer class ids (N,), not one-hot vectors and not softmax "
        "outputs.",
        "The last layer is nn.Linear(hidden, 3); loss = nn.CrossEntropyLoss()(model(X), labels).",
        setup=clusters_setup, stand_ins={'X': 'torch.ones(90, 2)', 'labels': 'torch.zeros(90, dtype=torch.long)'}, require=TRAINS)


def decay_question():
    A, k = round(random.uniform(1, 5), 2), round(random.uniform(0.5, 2.0), 2)

    def setup(torch):
        t = torch.linspace(0, 2, 20)
        return {"t": t, "y": A * torch.exp(-k * t), "_A": A, "_k": k}
    return torch_code_question(
        "Measurements of radioactive decay: `t` (shape `(20,)`, times from 0 to 2) and `y` (shape `(20,)`) with "
        "`y = A * exp(-k * t)`, where `A` and `k` are unknown. Fit them by gradient descent: make `A` and `k` scalar "
        "tensors with `requires_grad=True` (start both at 1.0), minimize the MSE between `A * torch.exp(-k * t)` and "
        "`y` with an optimizer. When your script ends, `A` and `k` must be within 0.01 of the true values.",
        params_check(("A", "_A"), ("k", "_k")),
        r'''
import torch                      # tensors and autograd

# the two unknowns, as leaf tensors that autograd tracks
A = torch.tensor(1.0, requires_grad=True)
k = torch.tensor(1.0, requires_grad=True)
# the optimizer takes any list of tensors that require grad, not just model.parameters()
optimizer = torch.optim.Adam([A, k], lr=0.05)

for step in range(2000):          # gradient descent on the two numbers
    optimizer.zero_grad()         # clear A.grad and k.grad
    prediction = A * torch.exp(-k * t)        # the model: (20,) predictions
    loss = ((prediction - y) ** 2).mean()     # mean squared error
    loss.backward()               # fills A.grad and k.grad
    optimizer.step()              # updates A and k in place

print(A.item(), k.item())         # the fitted amplitude and decay rate
''',
        "Gradient descent fits any differentiable formula, not just neural networks: the parameters can be the "
        "physical constants themselves.",
        "A = torch.tensor(1.0, requires_grad=True), same for k; torch.optim.Adam([A, k], lr=0.05).",
        setup=setup, stand_ins={'t': 'torch.ones(20)', 'y': 'torch.zeros(20)'}, require=TRAINS)


def spring_question():
    k = round(random.uniform(1, 10), 2)

    def setup(torch):
        x = torch.linspace(-0.5, 0.5, 30)
        return {"x": x, "force": -k * x, "_k": k}
    return torch_code_question(
        "Hooke's law: a spring pulls back with force `F = -k x`. `x` (displacements, shape `(30,)`) and `force` "
        "(measured forces, shape `(30,)`) are the data; `k` is unknown. Write `class Spring(nn.Module)` with one learnable "
        "parameter `self.k` (start it at 1.0) and a `forward(self, x)` that returns `-self.k * x`. Then make "
        "`model = Spring()` and train it on `x`, `force`. At the end `model.k` must be within 0.01 of the true `k`.",
        params_check(("model.k", "_k")),
        r'''
import torch                      # tensors and autograd
import torch.nn as nn             # nn.Module and nn.Parameter


class Spring(nn.Module):          # a "physics model" with one learnable constant
    def __init__(self):
        super().__init__()        # sets up the parameter registry first
        # nn.Parameter registers k: it appears in model.parameters()
        self.k = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        return -self.k * x        # Hooke's law: the force for each displacement


model = Spring()                  # k starts at 1.0
# SGD; the loss is a parabola in k, so plain gradient descent converges
optimizer = torch.optim.SGD(model.parameters(), lr=0.5)

for step in range(500):           # full-batch steps
    optimizer.zero_grad()         # clear k.grad
    loss = ((model(x) - force) ** 2).mean()   # MSE between predicted and measured forces
    loss.backward()               # d(loss)/dk
    optimizer.step()              # k -= lr * d(loss)/dk

print(model.k.item())             # the fitted spring constant
''',
        "Wrapping physical constants in an nn.Module gives you parameters(), state_dict() and the usual training loop "
        "for free.",
        "self.k = nn.Parameter(torch.tensor(1.0)); forward returns -self.k * x; train with SGD.",
        setup=setup, stand_ins={'x': 'torch.ones(30)', 'force': 'torch.zeros(30)'}, require=TRAINS + [(r"class\s+Spring\s*\(\s*(nn|torch\.nn)\.Module\s*\)",
                                               "Define class Spring(nn.Module)."),
                                              (r"nn\.Parameter\s*\(", "Make k an nn.Parameter.")])


# ---------------------------------------------------------------- loss functions

def batch(torch, n=8, d=3, grad=True):
    return rand(torch, n, d, grad=grad), rand(torch, n, d)


def loss_question(task, name, cases, reference, model, why, hint, forbid=(), grads=True):
    return torch_code_question(task, function_check(name, cases, reference, grads), model, why, hint,
                               forbid=forbid, script=False)


BUILTIN_MSE = [(r"mse_loss|MSELoss", "Write it with tensor operations, not F.mse_loss / nn.MSELoss.")]


def mse_question():
    return loss_question(
        "Write `mse(pred, target)`: the mean squared error, the average of `(pred - target)**2` over every element, "
        "for tensors of any (matching) shape. Return a 0-d tensor; don't use `F.mse_loss`.",
        "mse", [lambda torch: batch(torch), lambda torch: (rand(torch, 5, grad=True), rand(torch, 5))],
        lambda torch, p, t: ((p - t) ** 2).mean(),
        r'''
def mse(pred, target):
    # element-wise difference, squared, then averaged over every element;
    # the result is a 0-d tensor that keeps the autograd graph
    return ((pred - target) ** 2).mean()
''',
        "mean() over everything gives the same value as F.mse_loss's default reduction='mean'.",
        "Square the difference, then .mean().", forbid=BUILTIN_MSE)


def huber_question():
    return loss_question(
        "Write `huber(pred, target, delta=1.0)`: with `e = |pred - target|`, each element's loss is `0.5 * e**2` where "
        "`e < delta`, and `delta * (e - 0.5 * delta)` otherwise; return the mean. Don't use `F.huber_loss`.",
        "huber", [lambda torch: (rand(torch, 20, grad=True, scale=2), rand(torch, 20)),
                  lambda torch: (rand(torch, 4, 5, grad=True, scale=3), rand(torch, 4, 5), 0.5)],
        lambda torch, p, t, delta=1.0: torch.where((p - t).abs() < delta, 0.5 * (p - t) ** 2,
                                                   delta * ((p - t).abs() - 0.5 * delta)).mean(),
        r'''
def huber(pred, target, delta=1.0):
    e = (pred - target).abs()                 # absolute error per element
    quadratic = 0.5 * e ** 2                  # small errors: like MSE (smooth at 0)
    linear = delta * (e - 0.5 * delta)        # big errors: grow linearly (outliers count less)
    # pick per element; both branches meet smoothly at e == delta
    return torch.where(e < delta, quadratic, linear).mean()
''',
        "Huber is MSE near zero and L1 far away, so a few outliers can't dominate the gradient.",
        "torch.where(e < delta, ..., ...) chooses between the two formulas element by element.",
        forbid=[(r"huber_loss|HuberLoss|smooth_l1", "Write it yourself, not with the built-in Huber loss.")])


def bce_question():
    return loss_question(
        "Write `bce_with_logits(logits, targets)`: binary cross-entropy on raw logits `z` with targets `t` in [0, 1]. "
        "Per element it's `-(t * log(sigmoid(z)) + (1 - t) * log(1 - sigmoid(z)))`; return the mean. It must stay "
        "finite for huge logits like +-100 (the naive formula takes log(0) there). Don't use the built-in losses.",
        "bce_with_logits",
        [lambda torch: (rand(torch, 10, grad=True, scale=3), (torch.rand(10) > 0.5).float()),
         lambda torch: (torch.tensor([100.0, -100.0, 50.0, -3.0], requires_grad=True), torch.tensor([0.0, 1.0, 1.0, 0.0]))],
        lambda torch, z, t: (z.clamp(min=0) - z * t + (-z.abs()).exp().log1p()).mean(),
        r'''
def bce_with_logits(logits, targets):
    z, t = logits, targets
    # the same formula rearranged so nothing overflows:
    #   max(z, 0) - z*t + log(1 + exp(-|z|))
    # exp(-|z|) is always <= 1, and log1p is accurate when it's tiny
    return (z.clamp(min=0) - z * t + torch.log1p(torch.exp(-z.abs()))).mean()
''',
        "sigmoid(100) rounds to exactly 1.0 in float32, so log(1 - sigmoid(z)) = log(0) = -inf. Rewriting with "
        "log-sum-exp algebra avoids it; this is what F.binary_cross_entropy_with_logits does.",
        "log(sigmoid(z)) = -log(1 + exp(-z)); the stable form is max(z, 0) - z*t + log1p(exp(-|z|)).",
        forbid=[(r"binary_cross_entropy|BCEWithLogitsLoss|BCELoss", "Write it yourself, not with the built-in BCE.")])


def cross_entropy_question():
    def case(torch, scale):
        return rand(torch, 6, 5, grad=True, scale=scale), torch.randint(0, 5, (6,))
    return loss_question(
        "Write `cross_entropy(logits, labels)`: `logits` is `(N, C)`, `labels` is `(N,)` class ids (long). For each row "
        "the loss is `-log(softmax(row)[label])`; return the mean over rows. It must not overflow for logits around "
        "1000. Don't use `F.cross_entropy` / `nn.CrossEntropyLoss` / `F.nll_loss`.",
        "cross_entropy", [lambda torch: case(torch, 2), lambda torch: case(torch, 1000)],
        lambda torch, z, y: (z.logsumexp(1) - z[torch.arange(z.shape[0]), y]).mean(),
        r'''
def cross_entropy(logits, labels):
    # log_softmax subtracts each row's max before exp, so huge logits are fine
    log_probs = torch.log_softmax(logits, dim=1)          # (N, C)
    # pick each row's entry at its label: row i, column labels[i]
    picked = log_probs[torch.arange(len(labels)), labels]  # (N,)
    return -picked.mean()                                  # average negative log-likelihood
''',
        "softmax(z)[y] = exp(z_y) / sum(exp(z)), so -log of it is logsumexp(z) - z_y: no exp of a huge number ever "
        "happens. Gathering with [arange(N), labels] (or .gather) picks one entry per row.",
        "torch.log_softmax(logits, dim=1), then index [torch.arange(N), labels].",
        forbid=[(r"F\.cross_entropy|functional\.cross_entropy|CrossEntropyLoss|nll_loss|NLLLoss",
                 "Write it yourself, not with the built-in loss.")])


def weighted_question():
    return loss_question(
        "Write `weighted_mse(pred, target, w)`: `pred` and `target` are `(N, D)`, `w` is `(N,)` per-sample weights. "
        "Each sample's error is the mean over its `D` values of `(pred - target)**2`; return the weighted average "
        "`sum(w * error) / sum(w)`.",
        "weighted_mse",
        [lambda torch: (rand(torch, 6, 4, grad=True), rand(torch, 6, 4), torch.rand(6) + 0.1)],
        lambda torch, p, t, w: (w * ((p - t) ** 2).mean(1)).sum() / w.sum(),
        r'''
def weighted_mse(pred, target, w):
    per_sample = ((pred - target) ** 2).mean(dim=1)   # (N,): one error per sample
    # weight each sample's error, then normalize by the total weight
    return (w * per_sample).sum() / w.sum()
''',
        "Reducing over dim=1 first gives one number per sample, so the (N,) weights line up without broadcasting "
        "surprises.",
        "((pred - target) ** 2).mean(dim=1) gives (N,); then a weighted average.")


class _Tiny:
    @staticmethod
    def make(torch):
        torch.manual_seed(3)
        return torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Tanh(), torch.nn.Linear(4, 2))


def l2_question():
    return loss_question(
        "Write `regularized(loss, model, lam)`: return `loss` plus `lam` times the sum of the squares of every "
        "parameter of `model` (weights and biases). `loss` is a 0-d tensor.",
        "regularized",
        [lambda torch: (rand(torch, 3, grad=True).sum(), _Tiny.make(torch), 0.01)],
        lambda torch, loss, model, lam: loss + lam * sum((p ** 2).sum() for p in model.parameters()),
        r'''
def regularized(loss, model, lam):
    # sum of squares of every weight and bias, as one 0-d tensor
    penalty = sum((p ** 2).sum() for p in model.parameters())
    # adding it pulls every parameter toward 0 by 2*lam*p each step (weight decay)
    return loss + lam * penalty
''',
        "This is L2 regularization; optimizers' weight_decay= does the same thing to the gradient without computing "
        "the penalty.",
        "Loop over model.parameters() and add up (p ** 2).sum().")


def cosine_question():
    return loss_question(
        "Write `cosine_loss(a, b)`: `a` and `b` are `(N, D)` batches of vectors. For each row compute the cosine "
        "similarity `(a . b) / (|a| |b|)`, and return the mean over rows of `1 - similarity`. Don't use "
        "`F.cosine_similarity`.",
        "cosine_loss", [lambda torch: (rand(torch, 7, 5, grad=True), rand(torch, 7, 5))],
        lambda torch, a, b: (1 - (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1))).mean(),
        r'''
def cosine_loss(a, b):
    dot = (a * b).sum(dim=1)                  # (N,): row-wise dot products
    norms = a.norm(dim=1) * b.norm(dim=1)     # (N,): |a_i| * |b_i|
    # similarity is 1 for parallel rows, 0 for perpendicular, -1 for opposite
    return (1 - dot / norms).mean()
''',
        "Cosine loss ignores length and only compares direction, which is why it's used for embeddings.",
        "(a * b).sum(dim=1) is the row-wise dot product; .norm(dim=1) the row lengths.",
        forbid=[(r"cosine_similarity|CosineSimilarity|CosineEmbedding", "Write the formula yourself.")])


def hinge_question():
    return loss_question(
        "Write `hinge(scores, y)`: `scores` is `(N,)` raw classifier outputs and `y` is `(N,)` labels that are -1 or "
        "+1. The loss per sample is `max(0, 1 - y * score)`; return the mean.",
        "hinge", [lambda torch: (rand(torch, 12, grad=True, scale=2), torch.randint(0, 2, (12,)).float() * 2 - 1)],
        lambda torch, s, y: (1 - y * s).clamp(min=0).mean(),
        r'''
def hinge(scores, y):
    # y * score > 1 means "right side, with margin": no loss there
    return (1 - y * scores).clamp(min=0).mean()
''',
        "This is the SVM loss: once a sample is classified with margin 1, it stops contributing gradient.",
        "clamp(min=0) is max(0, ...) element-wise.")


def kl_question():
    def case(torch):
        return (torch.rand(5, 4) + 0.05).softmax(1).requires_grad_(), (torch.rand(5, 4) + 0.05).softmax(1)
    return loss_question(
        "Write `kl(p, q)`: `p` and `q` are `(N, C)` rows of probabilities (each row sums to 1, all entries > 0). "
        "Return the mean over rows of the KL divergence `KL(p || q) = sum_c p_c * log(p_c / q_c)`.",
        "kl", [case],
        lambda torch, p, q: (p * (p / q).log()).sum(1).mean(),
        r'''
def kl(p, q):
    # per row: sum over classes of p * log(p / q); then average the rows
    return (p * torch.log(p / q)).sum(dim=1).mean()
''',
        "KL(p || q) is 0 only when the distributions match, and it isn't symmetric: KL(p || q) != KL(q || p).",
        "Sum over dim=1 for each row's divergence, then .mean().")


# ---------------------------------------------------------------- physics losses

def div_grid_reference(torch, u, v, h):
    du_dx = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * h)
    dv_dy = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * h)
    return ((du_dx + dv_dy) ** 2).mean()


def div_grid_question():
    def case(torch):
        return rand(torch, 8, 9, grad=True), rand(torch, 8, 9), 0.1
    return loss_question(
        "Incompressible flow has `div(u) = du/dx + dv/dy = 0`. `u` and `v` are the velocity components on a grid, "
        "both `(H, W)`, where rows are y and columns are x, with spacing `h`. Write `div_loss(u, v, h)` that uses "
        "central differences at the interior points, `du/dx[i, j] = (u[i, j+1] - u[i, j-1]) / (2h)` and "
        "`dv/dy[i, j] = (v[i+1, j] - v[i-1, j]) / (2h)`, and returns the mean of `div**2` over the interior "
        "(`(H-2, W-2)` points). No loops.",
        "div_loss", [case, case], div_grid_reference,
        r'''
def div_loss(u, v, h):
    # neighbors to the right/left of every interior point, as shifted slices:
    # columns 2: and :-2 are j+1 and j-1 for interior j = 1..W-2
    du_dx = (u[1:-1, 2:] - u[1:-1, :-2]) / (2 * h)
    # rows 2: and :-2 are i+1 and i-1 for interior i = 1..H-2
    dv_dy = (v[2:, 1:-1] - v[:-2, 1:-1]) / (2 * h)
    div = du_dx + dv_dy                       # (H-2, W-2) divergence
    return (div ** 2).mean()                  # zero for a divergence-free field
''',
        "Shifted slices compute a finite difference everywhere at once; both terms are (H-2, W-2), so they line up. "
        "Adding this to a model's loss pushes its predicted flow toward mass conservation.",
        "du/dx uses u[1:-1, 2:] and u[1:-1, :-2]; dv/dy uses v[2:, 1:-1] and v[:-2, 1:-1].",
        forbid=[(r"\bfor\b", "Use slicing, not a loop.")])


def _field_module(torch, kind):
    class Field(torch.nn.Module):
        def forward(self, xy):
            x, y = xy[:, 0], xy[:, 1]
            if kind == 0:  # divergence-free and curl-ful
                u, v = x ** 2 * y + torch.sin(y), -x * y ** 2
            else:
                u, v = x ** 3 + y ** 2, x * y + torch.sin(x)
            return torch.stack([u, v], dim=1)
    field = Field()
    field.kind = kind
    return field


def _field_derivatives(torch, kind, xy):
    x, y = xy[:, 0], xy[:, 1]
    if kind == 0:
        return 2 * x * y, x ** 2 + torch.cos(y), -y ** 2, -2 * x * y  # du/dx, du/dy, dv/dx, dv/dy
    return 3 * x ** 2, 2 * y, y + torch.cos(x), x


def _field_case(kind):
    def case(torch):
        return _field_module(torch, kind), torch.rand(16, 2).mul(2).sub(1).requires_grad_()
    return case


NEEDS_GRAPH = "; in torch.autograd.grad pass create_graph=True so the loss itself can be backpropagated"


def div_autograd_question():
    def ref(torch, model, xy):
        du_dx, du_dy, dv_dx, dv_dy = _field_derivatives(torch, model.kind, xy)
        return ((du_dx + dv_dy) ** 2).mean()

    cases = [_field_case(0), _field_case(1)]
    return torch_code_question(
        "A physics-informed network `model` maps points `xy` (shape `(N, 2)`, columns x and y, already "
        "`requires_grad=True`) to velocities `(N, 2)` (columns u and v). Write `div_loss(model, xy)` that computes "
        "`div = du/dx + dv/dy` at every point with `torch.autograd.grad`, and returns the mean of `div**2`. The loss "
        "will be used for training, so it must stay differentiable.",
        function_check("div_loss", cases, ref, grads=NEEDS_GRAPH),
        r'''
def div_loss(model, xy):
    out = model(xy)                           # (N, 2) velocities
    u, v = out[:, 0], out[:, 1]               # (N,) each
    # gradient of u with respect to the inputs: one (N, 2) row [du/dx, du/dy] per point;
    # grad_outputs=ones sums over the N points (each u_i depends only on its own xy_i);
    # create_graph=True keeps the result differentiable, so the loss can be trained
    grad_u = torch.autograd.grad(u, xy, grad_outputs=torch.ones_like(u), create_graph=True)[0]
    grad_v = torch.autograd.grad(v, xy, grad_outputs=torch.ones_like(v), create_graph=True)[0]
    div = grad_u[:, 0] + grad_v[:, 1]         # du/dx + dv/dy
    return (div ** 2).mean()                  # penalize any compression or expansion
''',
        "This is the PINN way: derivatives of the network's output with respect to its input come from autograd, "
        "exactly, at any points, with no grid. Without create_graph=True the derivative is a constant and the loss "
        "can't train the network.",
        "torch.autograd.grad(u, xy, grad_outputs=torch.ones_like(u), create_graph=True)[0] gives [du/dx, du/dy] "
        "per row.",
        require=[(r"autograd\.grad\s*\(", "Use torch.autograd.grad for the derivatives.")], script=False)


def curl_question():
    def ref(torch, model, xy):
        du_dx, du_dy, dv_dx, dv_dy = _field_derivatives(torch, model.kind, xy)
        return ((dv_dx - du_dy) ** 2).mean()
    return torch_code_question(
        "Irrotational flow has zero curl: in 2-D, `curl = dv/dx - du/dy = 0`. `model` maps `xy` (shape `(N, 2)`, "
        "already `requires_grad=True`) to velocities `(N, 2)` = (u, v). Write `curl_loss(model, xy)` returning the mean "
        "of `curl**2`, with the derivatives from `torch.autograd.grad` (keep the loss differentiable).",
        function_check("curl_loss", [_field_case(0), _field_case(1)], ref, grads=NEEDS_GRAPH),
        r'''
def curl_loss(model, xy):
    out = model(xy)                           # (N, 2): u and v at each point
    u, v = out[:, 0], out[:, 1]               # split the components
    # [du/dx, du/dy] and [dv/dx, dv/dy] for every point; create_graph keeps them trainable
    grad_u = torch.autograd.grad(u, xy, torch.ones_like(u), create_graph=True)[0]
    grad_v = torch.autograd.grad(v, xy, torch.ones_like(v), create_graph=True)[0]
    curl = grad_v[:, 0] - grad_u[:, 1]        # dv/dx - du/dy
    return (curl ** 2).mean()                 # zero for a potential (curl-free) flow
''',
        "Column 0 of each gradient is d/dx and column 1 is d/dy, because xy's columns are x and y.",
        "grad_v[:, 0] is dv/dx and grad_u[:, 1] is du/dy.",
        require=[(r"autograd\.grad\s*\(", "Use torch.autograd.grad for the derivatives.")], script=False)


def lorentz_question():
    def case(torch):
        return (rand(torch, 6, 3, grad=True), torch.rand(6) + 0.5, rand(torch, 6, 3), rand(torch, 6, 3),
                rand(torch, 6, 3))
    return loss_question(
        "A model predicts the force on charged particles. Physics says `F = q (E + v x B)` (Lorentz force; `x` is the "
        "cross product). Write `lorentz_loss(F_pred, q, E, v, B)`: `F_pred`, `E`, `v`, `B` are `(N, 3)`, `q` is `(N,)` "
        "charges. Return the mean over particles of the squared length of `F_pred - q (E + v x B)`.",
        "lorentz_loss", [case, case],
        lambda torch, F_pred, q, E, v, B: ((F_pred - q[:, None] * (E + torch.cross(v, B, dim=1))) ** 2).sum(1).mean(),
        r'''
def lorentz_loss(F_pred, q, E, v, B):
    # cross product of each row of v with the same row of B: (N, 3)
    v_cross_B = torch.linalg.cross(v, B, dim=1)
    # q is (N,); q[:, None] is (N, 1), so it scales each particle's 3-vector
    F_true = q[:, None] * (E + v_cross_B)
    # squared length of each residual vector (sum over xyz), then the mean over particles
    return ((F_pred - F_true) ** 2).sum(dim=1).mean()
''',
        "torch.linalg.cross (or torch.cross with dim=1) works row by row on (N, 3) batches. Without the [:, None], "
        "q (N,) against (N, 3) wouldn't broadcast (or would, wrongly, when N == 3).",
        "torch.linalg.cross(v, B, dim=1); reshape q to (N, 1) with q[:, None] before multiplying.")


def rigid_question():
    def case(torch):
        return rand(torch, 10, 3, grad=True), rand(torch, 3), rand(torch, 10, 3)
    return loss_question(
        "Every point of a spinning rigid body moves with velocity `v = w x r` (angular velocity `w` crossed with the "
        "position `r`). Write `rigid_loss(v_pred, omega, r)`: `v_pred` and `r` are `(N, 3)`, `omega` is a single "
        "`(3,)` vector. Return the mean over points of the squared length of `v_pred - omega x r`.",
        "rigid_loss", [case, case],
        lambda torch, v_pred, omega, r: ((v_pred - torch.cross(omega.expand_as(r), r, dim=1)) ** 2).sum(1).mean(),
        r'''
def rigid_loss(v_pred, omega, r):
    # copy omega to every row so it pairs with each r_i, then cross row by row: (N, 3)
    v_true = torch.linalg.cross(omega.expand_as(r), r, dim=1)
    # squared residual length per point, averaged
    return ((v_pred - v_true) ** 2).sum(dim=1).mean()
''',
        "Order matters: w x r = -(r x w). expand_as makes a broadcast view, so nothing is copied.",
        "omega.expand_as(r) (or omega[None, :]) lines omega up with every row of r.")


def angular_momentum_question():
    def case(torch):
        return rand(torch, 5, 4, 3, grad=True), rand(torch, 5, 4, 3), torch.rand(4) + 0.5
    return loss_question(
        "A model predicts a trajectory of `N` particles: positions `r` and velocities `v`, both `(T, N, 3)` (time, "
        "particle, xyz), with masses `m` `(N,)`. With no outside torque, the total angular momentum "
        "`L(t) = sum over particles of m_i (r_i x v_i)` must stay constant. Write `angular_momentum_loss(r, v, m)` "
        "returning the mean over time of the squared length of `L(t) - L(0)`.",
        "angular_momentum_loss", [case, case],
        lambda torch, r, v, m: ((lambda L: ((L - L[0]) ** 2).sum(1).mean())(
            (m[None, :, None] * torch.cross(r, v, dim=2)).sum(1))),
        r'''
def angular_momentum_loss(r, v, m):
    # r_i x v_i for every particle at every time: (T, N, 3)
    r_cross_v = torch.linalg.cross(r, v, dim=-1)
    # weight by mass (m reshaped to (1, N, 1)) and sum over particles: L is (T, 3)
    L = (m[None, :, None] * r_cross_v).sum(dim=1)
    # change since t = 0 (L[0] is (3,) and broadcasts over time), squared length, mean over time
    return ((L - L[0]) ** 2).sum(dim=1).mean()
''',
        "Conservation laws make good extra losses: they need no labels, only the model's own predictions.",
        "torch.linalg.cross(r, v, dim=-1), then multiply by m[None, :, None] and sum over dim=1.")


def energy_question():
    def case(torch):
        return rand(torch, 30, grad=True), rand(torch, 30, grad=True), 2.0, 5.0
    return loss_question(
        "A model predicts a mass-spring oscillator's position `x` and velocity `v`, both `(T,)` over time. Its energy "
        "`E = 0.5 * m * v**2 + 0.5 * k * x**2` should stay constant. Write `energy_loss(x, v, m, k)` returning the "
        "mean over time of `(E(t) - E(0))**2`.",
        "energy_loss", [case],
        lambda torch, x, v, m, k: ((lambda E: ((E - E[0]) ** 2).mean())(0.5 * m * v ** 2 + 0.5 * k * x ** 2)),
        r'''
def energy_loss(x, v, m, k):
    E = 0.5 * m * v ** 2 + 0.5 * k * x ** 2   # kinetic + spring energy at every time, (T,)
    return ((E - E[0]) ** 2).mean()           # any drift from the starting energy is penalized
''',
        "E[0] is a 0-d tensor, so E - E[0] broadcasts over time; gradients flow into both E(t) and E(0).",
        "Compute E for every time step at once, then compare with E[0].")


def heat_question():
    def case(torch):
        return rand(torch, 6, 10, grad=True), 0.01, 0.1, 0.5
    return loss_question(
        "The 1-D heat equation is `du/dt = alpha * d2u/dx2`. `u` is `(T, N)`: row `n` is time step `n`, column `i` "
        "is position `i`, with spacings `dt` and `dx`. Write `heat_loss(u, dt, dx, alpha)`: for every `n < T-1` and "
        "interior `i` (1 to N-2), the residual is `(u[n+1, i] - u[n, i]) / dt - alpha * (u[n, i+1] - 2 u[n, i] + "
        "u[n, i-1]) / dx**2`. Return the mean of the squared residuals. No loops.",
        "heat_loss", [case, case],
        lambda torch, u, dt, dx, a: (((u[1:, 1:-1] - u[:-1, 1:-1]) / dt
                                      - a * (u[:-1, 2:] - 2 * u[:-1, 1:-1] + u[:-1, :-2]) / dx ** 2) ** 2).mean(),
        r'''
def heat_loss(u, dt, dx, alpha):
    # forward difference in time at interior points: rows 1: minus rows :-1
    u_t = (u[1:, 1:-1] - u[:-1, 1:-1]) / dt                                 # (T-1, N-2)
    # second difference in space at the same (earlier) time rows
    u_xx = (u[:-1, 2:] - 2 * u[:-1, 1:-1] + u[:-1, :-2]) / dx ** 2          # (T-1, N-2)
    residual = u_t - alpha * u_xx             # zero where the heat equation holds
    return (residual ** 2).mean()
''',
        "Both terms are evaluated on the same (T-1, N-2) block of points, so they subtract element by element.",
        "u[1:, 1:-1] - u[:-1, 1:-1] for the time step; u[:-1, 2:] - 2*u[:-1, 1:-1] + u[:-1, :-2] in space.",
        forbid=[(r"\bfor\b", "Use slicing, not a loop.")])


def boundary_question():
    def case(torch):
        torch.manual_seed(5)
        return torch.nn.Sequential(torch.nn.Linear(1, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1)), 0.0, 1.0
    return loss_question(
        "A network `model` maps `(N, 1)` positions to `(N, 1)` temperatures. The boundary conditions are `u(0) = a` and "
        "`u(1) = b`. Write `boundary_loss(model, a, b)` that evaluates the model at x = 0 and x = 1 and returns "
        "`(u(0) - a)**2 + (u(1) - b)**2`.",
        "boundary_loss", [case],
        lambda torch, model, a, b: ((model(torch.tensor([[0.0], [1.0]])).reshape(-1)
                                     - torch.tensor([a, b])) ** 2).sum(),
        r'''
def boundary_loss(model, a, b):
    ends = torch.tensor([[0.0], [1.0]])       # the two boundary points as a (2, 1) batch
    u = model(ends).reshape(-1)               # (2,): u(0) and u(1)
    # squared misses at both ends, added (the PDE residual loss handles the inside)
    return (u[0] - a) ** 2 + (u[1] - b) ** 2
''',
        "A physics-informed loss is usually the PDE residual at points inside the domain plus terms like this one "
        "pinning the boundary.",
        "Evaluate both ends in one call: model(torch.tensor([[0.0], [1.0]])).")


# ---------------------------------------------------------------- models from scratch (raw tensors, no nn layers)

NO_LINEAR = [(r"nn\.Linear|nn\.Sequential", "Build it from raw tensors: no nn.Linear / nn.Sequential.")]


def tensor_check(*names, tolerance=0.02):
    """Fitted tensors must match the hidden ones: names of (variable, key of the true values in `given`)."""
    def check(ns, given, torch):
        report = []
        for name, key in names:
            if name not in ns:
                return f"your code needs to define `{name}`"
            value = ns[name]
            if not isinstance(value, torch.Tensor):
                return f"`{name}` should be a tensor"
            true = torch.tensor(given[key])
            got = value.detach().float().reshape(-1)
            if got.numel() != true.numel():
                return f"`{name}` should have {true.numel()} numbers (shape {tuple(true.shape)}), not {tuple(value.shape)}"
            err = float((got - true.reshape(-1)).abs().max())
            if err > tolerance:
                shown = ", ".join(f"{v:.3f}" for v in got.tolist())
                truth = ", ".join(f"{v:.3f}" for v in true.reshape(-1).tolist())
                return (f"after training, {name} = [{shown}] but the data was made with [{truth}] (each must be "
                        f"within {tolerance}). Train for more epochs or raise the learning rate.")
            report.append(f"{name} off by at most {err:.4f}")
        return "ok", "; ".join(report)
    return check


def accuracy_check(logits_of, needed=0.97):
    """logits_of(ns, given, torch) -> predictions to compare with given["labels"] (or a message)."""
    def check(ns, given, torch):
        try:
            with torch.no_grad():
                pred = logits_of(ns, given, torch)
        except KeyError as e:
            return f"your code needs to define `{e.args[0]}`"
        if isinstance(pred, str):
            return pred
        accuracy = float((pred == given["labels"]).float().mean())
        if accuracy < needed:
            return f"after training, only {accuracy:.0%} of the points are classified right (needs {needed:.0%})"
        return "ok", f"training accuracy {accuracy:.0%}"
    return check


def einsum_dot_question():
    w_true = [round(random.uniform(-2, 2), 2) for _ in range(3)]
    b_true = round(random.uniform(-1, 1), 2)

    def setup(torch):
        xs = torch.randn(100, 3)
        targets = xs @ torch.tensor(w_true) + b_true
        return {"data": [(xs[i], targets[i]) for i in range(100)], "_w": w_true, "_b": [b_true]}
    return torch_code_question(
        "`data` is a list of 100 `(x, target)` pairs: `x` is a `(3,)` tensor and `target` a 0-d tensor, made with "
        "`target = w . x + b` for a weight vector and bias you don't know. Learn them from scratch with raw tensors "
        "(no `nn.Linear`): `w` of shape `(3,)` from `torch.randn` and `b` = zeros of shape `(1,)`, both with "
        "`requires_grad=True`, and `opt = torch.optim.SGD([w, b], lr=1e-2)`. Loop over `data` one pair at a time "
        "(for several epochs): predict with `torch.einsum`, take the squared error, `backward()`, `step()`. At the "
        "end `w` and `b` must be within 0.02 of the true values.",
        tensor_check(("w", "_w"), ("b", "_b")),
        r"""
import torch                            # tensors, autograd and optimizers

w = torch.randn(3, requires_grad=True)  # the weights: random start, tracked by autograd
b = torch.zeros(1, requires_grad=True)  # the bias: start at 0, also tracked
opt = torch.optim.SGD([w, b], lr=1e-2)  # SGD updates exactly the tensors in this list

for epoch in range(20):                 # 20 passes over the data
    for x, target in data:              # one (x, target) pair per step: "stochastic" GD
        opt.zero_grad()                     # clear previous .grad values
        pred = torch.einsum("i,i->", w, x) + b   # dot product: sum over i of w[i]*x[i], plus b -> (1,)
        loss = (pred - target).pow(2).mean()     # squared error (mean makes it a 0-d tensor)
        loss.backward()                     # populates w.grad, b.grad
        opt.step()                          # w -= lr * w.grad; b -= lr * b.grad
""",
        "\"i,i->\" means: both inputs share index i, and i is missing from the output, so it's summed: a dot "
        "product. A model is just tensors with requires_grad=True plus the formula that uses them; nn.Linear only "
        "packages the same thing.",
        "Two nested loops: epochs, then `for x, target in data:`; inside, the usual zero_grad / loss / backward / "
        "step.",
        setup=setup, stand_ins={'data': '[(torch.ones(3), torch.zeros(())) for _ in range(100)]'},
        require=TRAINS + [(r"einsum\s*\(", "Compute the prediction with torch.einsum."),
                          (r"requires_grad\s*=\s*True", "Make w and b with requires_grad=True.")],
        forbid=NO_LINEAR)


def matrix_regression_question():
    W_true = [[round(random.uniform(-2, 2), 2) for _ in range(2)] for _ in range(3)]
    b_true = [round(random.uniform(-1, 1), 2) for _ in range(2)]

    def setup(torch):
        X = torch.randn(64, 3)
        return {"X": X, "Y": X @ torch.tensor(W_true) + torch.tensor(b_true), "_W": W_true, "_b": b_true}
    return torch_code_question(
        "`X` is `(64, 3)` and `Y` is `(64, 2)`, made with `Y = X W + b` for an unknown `W` `(3, 2)` and `b` `(2,)`. "
        "Learn them from scratch: raw tensors `W` (random, `(3, 2)`) and `b` (zeros, `(2,)`) with "
        "`requires_grad=True`, predictions for the whole batch with `torch.einsum` (or `@`), an MSE loss, and an "
        "optimizer over `[W, b]`. At the end `W` and `b` must be within 0.02 of the true values.",
        tensor_check(("W", "_W"), ("b", "_b")),
        r"""
import torch                                  # tensors, autograd and optimizers

W = torch.randn(3, 2, requires_grad=True)     # 3 inputs -> 2 outputs
b = torch.zeros(2, requires_grad=True)        # one bias per output
opt = torch.optim.SGD([W, b], lr=0.1)         # full-batch gradient descent on both

for step in range(500):                       # every step sees all 64 rows
    opt.zero_grad()                           # clear W.grad and b.grad
    # "ni,io->no": for each row n and output o, sum over input i of X[n,i]*W[i,o]
    # (the same as X @ W); b (2,) broadcasts over the 64 rows
    pred = torch.einsum("ni,io->no", X, W) + b
    loss = ((pred - Y) ** 2).mean()           # mean over all 64 x 2 entries
    loss.backward()                           # fills W.grad (3, 2) and b.grad (2,)
    opt.step()                                # one update
""",
        "Batching is just one more index: n runs over the rows, and the einsum (or @) handles all of them at once, "
        "which is far faster than looping in Python.",
        "pred = torch.einsum(\"ni,io->no\", X, W) + b gives (64, 2).",
        setup=setup, stand_ins={'X': 'torch.ones(64, 3)', 'Y': 'torch.zeros(64, 2)'},
        require=TRAINS + [(r"einsum\s*\(|@|matmul", "Compute the predictions with torch.einsum (or @)."),
                          (r"requires_grad\s*=\s*True", "Make W and b with requires_grad=True.")],
        forbid=NO_LINEAR)


def blobs_setup(torch):
    rng = random.Random(11)
    points, labels = [], []
    for label, (cx, cy) in enumerate([(-1.5, -1.5), (1.5, 1.5)]):
        for _ in range(50):
            points.append([cx + rng.gauss(0, 0.6), cy + rng.gauss(0, 0.6)])
            labels.append(label)
    return {"X": torch.tensor(points), "y": torch.tensor(labels, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.float32)}


def logistic_question():
    def predict(ns, given, torch):
        w, b = ns["w"], ns["b"]
        z = (given["X"] @ w.detach().reshape(-1) + b.detach().reshape(-1)).reshape(-1)
        return (z > 0).float()
    return torch_code_question(
        "Logistic regression from scratch. `X` is `(100, 2)` (points in two clouds) and `y` is `(100,)` with 0.0 or "
        "1.0 for each point's cloud. Make raw parameters `w` `(2,)` and `b` `(1,)` with `requires_grad=True`; the "
        "logit for each point is `X @ w + b` (shape `(100,)`); train with binary cross-entropy on the logits (write "
        "it out, or use `F.binary_cross_entropy_with_logits`). At the end, `(X @ w + b > 0)` must match `y` for at "
        "least 97% of the points.",
        accuracy_check(predict),
        r"""
import torch                                   # tensors and autograd
import torch.nn.functional as F                # the stable BCE-on-logits function

w = torch.zeros(2, requires_grad=True)         # one weight per feature
b = torch.zeros(1, requires_grad=True)         # the bias (shifts the boundary line)
opt = torch.optim.SGD([w, b], lr=0.1)          # plain gradient descent

for step in range(500):                        # full-batch steps
    opt.zero_grad()                            # clear old gradients
    logits = X @ w + b                         # (100, 2) @ (2,) -> (100,); b broadcasts
    # sigmoid + binary cross-entropy in one numerically stable step
    loss = F.binary_cross_entropy_with_logits(logits, y)
    loss.backward()                            # gradients for w and b
    opt.step()                                 # update

accuracy = ((X @ w + b > 0).float() == y).float().mean()   # fraction on the right side
print(accuracy.item())                         # 1.0 for these well-separated clouds
""",
        "The model is one line, w . x + b = 0, splitting the plane; training rotates and shifts it until the clouds "
        "fall on opposite sides. sigmoid(logit) is the predicted probability of class 1.",
        "logits = X @ w + b; loss = F.binary_cross_entropy_with_logits(logits, y).",
        setup=blobs_setup, stand_ins={'X': 'torch.ones(100, 2)', 'y': 'torch.zeros(100)'},
        require=TRAINS + [(r"requires_grad\s*=\s*True", "Make w and b with requires_grad=True.")],
        forbid=NO_LINEAR)


def manual_mlp_question():
    def check(ns, given, torch):
        for name, shape in (("W1", (1, 16)), ("b1", (16,)), ("W2", (16, 1)), ("b2", (1,))):
            if name not in ns or not isinstance(ns[name], torch.Tensor):
                return f"your code needs to define the tensor `{name}` with shape {shape}"
            if tuple(ns[name].shape) != shape:
                return f"`{name}` should have shape {shape}, not {tuple(ns[name].shape)}"
        x = torch.linspace(-2, 2, 21).unsqueeze(1)
        with torch.no_grad():
            pred = torch.tanh(x @ ns["W1"] + ns["b1"]) @ ns["W2"] + ns["b2"]
        err = float((pred - torch.sin(x)).abs().max())
        if err > 0.05:
            return (f"after training, tanh(x @ W1 + b1) @ W2 + b2 is off from sin(x) by up to {err:.3f} (needs 0.05). "
                    "Train longer or use a larger learning rate.")
        return "ok", f"largest error after training: {err:.4f}"
    return torch_code_question(
        "A two-layer network with hand-written gradient descent (no `torch.optim`, no `nn` layers). Fit `sin(x)` at "
        "`x = torch.linspace(-2, 2, 21).unsqueeze(1)` `(21, 1)`. Parameters: `W1` `(1, 16)`, `b1` `(16,)`, `W2` "
        "`(16, 1)`, `b2` `(1,)`, all with `requires_grad=True`; the model is `tanh(x @ W1 + b1) @ W2 + b2`. Each step: "
        "compute the MSE, call `backward()`, then inside `torch.no_grad()` subtract `lr * p.grad` from every parameter "
        "and reset its gradient. At the end the model must be within 0.05 of `sin(x)` at every point.",
        check,
        r"""
import torch                                        # tensors and autograd

x = torch.linspace(-2, 2, 21).unsqueeze(1)          # (21, 1) inputs
y = torch.sin(x)                                    # (21, 1) targets

W1 = (torch.randn(1, 16) * 0.5).requires_grad_()    # input -> 16 hidden units (scaled start)
b1 = torch.zeros(16, requires_grad=True)            # hidden biases
W2 = (torch.randn(16, 1) * 0.5).requires_grad_()    # 16 hidden units -> output
b2 = torch.zeros(1, requires_grad=True)             # output bias
params = [W1, b1, W2, b2]                           # everything gradient descent updates
lr = 0.1                                            # step size

for step in range(5000):                            # full-batch gradient descent
    hidden = torch.tanh(x @ W1 + b1)                # (21, 16) hidden activations
    pred = hidden @ W2 + b2                         # (21, 1) predictions
    loss = ((pred - y) ** 2).mean()                 # MSE
    loss.backward()                                 # fills p.grad for all four tensors
    with torch.no_grad():                           # the update itself must not be recorded
        for p in params:                            # what optimizer.step() does for SGD
            p -= lr * p.grad                        # in place, so p stays the same leaf tensor
            p.grad.zero_()                          # what optimizer.zero_grad() does
""",
        "This is all torch.optim.SGD does. The update has to happen under no_grad (otherwise autograd would try to "
        "track it), and in place (p -= ...), because p = p - ... would make a new, non-leaf tensor. "
        "(torch.randn(...) * 0.5 is a computed tensor, so .requires_grad_() is applied after scaling.)",
        "with torch.no_grad(): for p in params: p -= lr * p.grad; p.grad.zero_()",
        require=[(r"\.backward\s*\(", "Call loss.backward() to compute the gradients."),
                 (r"no_grad", "Update the parameters inside torch.no_grad()."),
                 (r"\.grad\.zero_\s*\(|\.grad\s*=\s*None", "Reset the gradients each step (p.grad.zero_()).")],
        forbid=NO_LINEAR + [(r"torch\.optim|optim\.", "Write the update yourself: no torch.optim.")])


def softmax_regression_question():
    def predict(ns, given, torch):
        W, b = ns["W"], ns["b"]
        if tuple(W.shape) != (2, 3):
            return f"`W` should be (2, 3) (2 features in, 3 classes out), not {tuple(W.shape)}"
        return (given["X"] @ W + b).argmax(1)
    return torch_code_question(
        "Softmax regression from scratch. `X` is `(90, 2)` (points from three clusters) and `labels` `(90,)` holds "
        "class ids 0-2 (long). Make raw parameters `W` `(2, 3)` and `b` `(3,)` with `requires_grad=True`, compute "
        "the logits with `torch.einsum` (`(90, 3)`), train with cross-entropy and an optimizer. At the end the "
        "largest logit must give the right class for at least 97% of the points.",
        accuracy_check(predict),
        r"""
import torch                                       # tensors and autograd
import torch.nn.functional as F                    # cross_entropy

W = torch.zeros(2, 3, requires_grad=True)          # 2 features -> one score per class
b = torch.zeros(3, requires_grad=True)             # one bias per class
opt = torch.optim.Adam([W, b], lr=0.05)            # Adam on the two raw tensors

for step in range(300):                            # full-batch steps
    opt.zero_grad()                                # clear old gradients
    # "nd,dc->nc": for each point n and class c, sum over features d of X[n,d]*W[d,c]
    logits = torch.einsum("nd,dc->nc", X, W) + b   # (90, 3)
    loss = F.cross_entropy(logits, labels)         # log-softmax + NLL, averaged
    loss.backward()                                # gradients for W and b
    opt.step()                                     # update

pred = (torch.einsum("nd,dc->nc", X, W) + b).argmax(dim=1)   # predicted class per point
print((pred == labels).float().mean().item())      # 1.0 here
""",
        "It's logistic regression with one weight column per class: each class gets a linear score, and softmax "
        "turns the 3 scores into probabilities.",
        "logits = torch.einsum(\"nd,dc->nc\", X, W) + b, then F.cross_entropy(logits, labels).",
        setup=clusters_setup, stand_ins={'X': 'torch.ones(90, 2)', 'labels': 'torch.zeros(90, dtype=torch.long)'},
        require=TRAINS + [(r"einsum\s*\(", "Compute the logits with torch.einsum."),
                          (r"requires_grad\s*=\s*True", "Make W and b with requires_grad=True.")],
        forbid=NO_LINEAR)


def bilinear_question():
    A_true = [[round(random.uniform(-2, 2), 2) for _ in range(2)] for _ in range(2)]

    def setup(torch):
        xs, ys = torch.randn(200, 2), torch.randn(200, 2)
        targets = torch.einsum("ni,ij,nj->n", xs, torch.tensor(A_true), ys)
        return {"data": [(xs[i], ys[i], targets[i]) for i in range(200)], "_A": A_true}
    return torch_code_question(
        "`data` is a list of 200 `(x, y, target)` triples: `x` and `y` are `(2,)` tensors and `target` is the 0-d "
        "bilinear form `x^T A y` for an unknown `(2, 2)` matrix `A`. Learn `A` from scratch: a raw `(2, 2)` tensor "
        "`A` of zeros with `requires_grad=True`, an SGD optimizer on `[A]`, and a loop over the triples (for several "
        "epochs) predicting with a single three-operand `torch.einsum`. At the end `A` must be within 0.02 of the "
        "true matrix.",
        tensor_check(("A", "_A")),
        r"""
import torch                                        # tensors, autograd and optimizers

A = torch.zeros(2, 2, requires_grad=True)           # the matrix to learn, starting at 0
opt = torch.optim.SGD([A], lr=0.05)                 # SGD on that one tensor

for epoch in range(10):                             # 10 passes over the 200 triples
    for x, y, target in data:                       # one triple per step
        opt.zero_grad()                             # clear A.grad
        # "i,ij,j->": sum over i and j of x[i] * A[i,j] * y[j], i.e. x^T A y, a 0-d tensor
        pred = torch.einsum("i,ij,j->", x, A, y)
        loss = (pred - target) ** 2                 # squared error for this triple
        loss.backward()                             # A.grad = 2 * (pred - target) * outer(x, y)
        opt.step()                                  # A -= lr * A.grad
""",
        "einsum takes any number of operands: every index that's missing from the output is summed. The gradient of "
        "x^T A y with respect to A is the outer product of x and y, so each step nudges A toward the data.",
        "pred = torch.einsum(\"i,ij,j->\", x, A, y)",
        setup=setup, stand_ins={'data': '[(torch.ones(2), torch.ones(2), torch.zeros(())) for _ in range(200)]'},
        require=TRAINS + [(r"einsum\s*\(", "Predict with torch.einsum."),
                          (r"requires_grad\s*=\s*True", "Make A with requires_grad=True.")],
        forbid=NO_LINEAR)



TRAIN = [sin_question, square_question, product_question, line_question, loader_question, xor_question, map_question,
         clusters_question, decay_question, spring_question]
LOSSES = [mse_question, huber_question, bce_question, cross_entropy_question, weighted_question, l2_question,
          cosine_question, hinge_question, kl_question]
PHYSICS = [div_grid_question, div_autograd_question, curl_question, lorentz_question, rigid_question,
           angular_momentum_question, energy_question, heat_question, boundary_question]
SCRATCH = [einsum_dot_question, matrix_regression_question, logistic_question, manual_mlp_question,
           softmax_regression_question, bilinear_question]
ALL = TRAIN + LOSSES + PHYSICS + SCRATCH
