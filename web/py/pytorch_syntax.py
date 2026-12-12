"""PyTorch mode's quick questions: one line of PyTorch for a small task ("stack these two tensors", "random
integers below 10 with shape (3, 4)", "reshape with .view").

Graded by running the line (real torch on the desktop, the NumPy stand-in in the browser) and comparing what it
gives with the model answer's result: same shape and values (and dtype when the task names one). Random results
are checked for their shape, dtype and range instead."""
import ast
import io
import math
import random
from contextlib import redirect_stdout

from coding import TookTooLong, call_limited
from question import CORRECT, INCORRECT, RETRY, Question
from rich import code_block


def _torch():
    from pytorch_scripts import load_torch
    return load_torch()


def _run_line(line, setup, torch):
    """Run setup, then the one line; returns its value. "y = ..." gives y."""
    import torch.nn.functional as F
    namespace = {"torch": torch, "F": F, "nn": torch.nn, "math": math}
    exec(setup, namespace)
    tree = ast.parse(line.strip(), "<your answer>")
    statement = tree.body[0]
    if isinstance(statement, ast.Expr):
        code = compile(ast.Expression(statement.value), "<your answer>", "eval")
        return call_limited(eval, code, namespace, limit=2_000_000, seconds=5, only_file="<your answer>")
    code = compile(tree, "<your answer>", "exec")
    call_limited(exec, code, namespace, limit=2_000_000, seconds=5, only_file="<your answer>")
    target = statement.targets[0] if isinstance(statement, ast.Assign) else statement.target
    return namespace[target.id]


def _describe(value, torch):
    if isinstance(value, torch.Tensor):
        shown = ", ".join(map(str, value.shape))
        return f"a tensor of shape ({shown}{',' if value.dim() == 1 else ''}) and dtype {str(value.dtype).replace('torch.', '')}"
    if isinstance(value, (tuple, list)):
        return f"a {type(value).__name__} of {len(value)}"
    return f"{type(value).__name__} {value!r}"


def _same(got, want, torch, dtype):
    """None if got matches want, else what's different."""
    if isinstance(want, torch.Tensor):
        if not isinstance(got, torch.Tensor):
            return f"it gave {_describe(got, torch)}, not a tensor"
        if tuple(got.shape) != tuple(want.shape):
            return f"it gave shape {tuple(got.shape)}, not {tuple(want.shape)}"
        if dtype and got.dtype != want.dtype:
            return f"its dtype is {got.dtype}, not {want.dtype}"
        if want.dtype == torch.bool or got.dtype == torch.bool:
            ok = bool((got.bool() == want.bool()).all())
        else:
            ok = bool(torch.allclose(got.double(), want.double(), atol=1e-5, rtol=1e-4))
        return None if ok else "the shape is right but the values aren't"
    if isinstance(want, (tuple, list)):
        if not isinstance(got, (tuple, list)) or len(got) != len(want):
            return f"it gave {_describe(got, torch)}, not {len(want)} tensors"
        for g, w in zip(got, want):
            problem = _same(g, w, torch, dtype)
            if problem:
                return problem
        return None
    if isinstance(got, torch.Tensor):
        return "it gave a tensor; get a plain Python value"
    return None if got == want or (isinstance(want, float) and abs(got - want) < 1e-5) else f"it gave {got!r}"


def one_liner(task, model, setup="", check=None, dtype=False, require=(), why=""):
    """
    task:  what the line should give (markdown with `code`)
    model: a model answer (one line); its value is what the answer must match
    setup: code that defines the inputs (shown above the task)
    check: function(value, torch) -> None or a problem, for random results (instead of matching the model)
    dtype: the dtype must match too
    require: [(regex, message)] when the task asks for a particular function (e.g. .view)
    """
    import re
    prompt = (code_block(setup.strip(), "python") + "\n" if setup.strip() else "") + f"{task}\n(one line of PyTorch)\n= ?: "
    note = f" {why}" if why else ""

    def grade(response):
        line = response.strip()
        if not line:
            return RETRY, "Write one line of PyTorch."
        try:
            tree = ast.parse(line)
        except SyntaxError as e:
            return RETRY, f"Syntax error: {e.msg}. Fix it and submit again."
        if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.Expr, ast.Assign, ast.AnnAssign)) or (
                not isinstance(tree.body[0], ast.Expr) and not isinstance(
                    (tree.body[0].targets[0] if isinstance(tree.body[0], ast.Assign) else tree.body[0].target), ast.Name)):
            return RETRY, "Answer with a single expression (or `name = expression`) on one line."
        for regex, message in require:
            if not re.search(regex, line):
                return RETRY, f"{message} Change it and submit again."
        torch = _torch()
        torch.manual_seed(0)  # the same setup tensors for the answer and the model answer
        try:
            with redirect_stdout(io.StringIO()):
                got = _run_line(line, setup, torch)
        except TookTooLong:
            return INCORRECT, f"Incorrect: it ran too long. One answer: `{model}`"
        except Exception as e:
            return INCORRECT, f"Incorrect, it raised {type(e).__name__}: {e}. One answer: `{model}`"
        if check:
            problem = check(got, torch)
        else:
            torch.manual_seed(0)
            want = _run_line(model, setup, torch)
            problem = _same(got, want, torch, dtype)
        if problem:
            return INCORRECT, f"Incorrect: {problem}. One answer: `{model}`.{note}"
        same = re.sub(r"\s", "", line) == re.sub(r"\s", "", model)
        return CORRECT, "Correct!" + ("" if same else f" Another way: `{model}`") + note

    question = Question(prompt, grade)
    question.code_input = True
    question.needs_torch = True  # the web app loads NumPy (for the stand-in torch) before grading
    question.model_line = model
    return question


# ---------- the questions ----------

def shape_text(shape):
    return "(" + ", ".join(map(str, shape)) + ("," if len(shape) == 1 else "") + ")"


def two_matrices():
    r, c = random.randint(2, 4), random.randint(2, 4)
    return r, c, f"a = torch.arange({r * c}).reshape({r}, {c})\nb = torch.arange({r * c}, {2 * r * c}).reshape({r}, {c})"


def stack():
    r, c, setup = two_matrices()
    d = random.choice([0, 1, 2])
    shape = [r, c]
    shape.insert(d, 2)
    return one_liner(f"Stack `a` and `b` along a new dimension {d}, giving shape `{shape_text(shape)}`.",
                     f"torch.stack([a, b], dim={d})", setup,
                     why="stack adds a new dimension; cat joins along an existing one.")


def concatenate():
    r, c, setup = two_matrices()
    d = random.choice([0, 1])
    shape = [2 * r, c] if d == 0 else [r, 2 * c]
    return one_liner(f"Concatenate `a` and `b` along dimension {d}, giving shape `{shape_text(shape)}`.",
                     f"torch.cat([a, b], dim={d})", setup,
                     why="cat joins along an existing dimension, so every other dimension must match.")


def random_integers():
    shape = tuple(random.randint(2, 6) for _ in range(random.choice([1, 2, 2, 3])))
    if random.random() < 0.5:
        high = random.choice([2, 5, 10, 20, 100])

        def check(value, torch):
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
                return f"it gave {_describe(value, torch)}; the shape should be {shape}"
            if value.is_floating_point():
                return "the values should be integers (dtype int64)"
            if int(value.min()) < 0 or int(value.max()) >= high:
                return f"the values should be from 0 to {high - 1}"
        return one_liner(f"A tensor of random integers from 0 up to {high} (not including {high}) with shape "
                         f"`{shape_text(shape)}`.", f"torch.randint({high}, {shape_text(shape)})", check=check,
                         why="torch.randint(high, size) or torch.randint(low, high, size): high is excluded.")
    low = random.randint(-10, 5)
    high = low + random.randint(3, 20)

    def check(value, torch):
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            return f"it gave {_describe(value, torch)}; the shape should be {shape}"
        if value.is_floating_point():
            return "the values should be integers"
        if int(value.min()) < low or int(value.max()) > high:
            return f"the values should be from {low} to {high}"
    return one_liner(f"A tensor of random integers between {low} and {high}, both included, with shape "
                     f"`{shape_text(shape)}`.", f"torch.randint({low}, {high + 1}, {shape_text(shape)})", check=check,
                     why=f"The upper bound is excluded, so it's {high} + 1.")


def random_floats():
    shape = tuple(random.randint(2, 6) for _ in range(random.choice([1, 2, 3])))
    normal = random.random() < 0.5

    def check(value, torch):
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape:
            return f"it gave {_describe(value, torch)}; the shape should be {shape}"
        if not value.is_floating_point():
            return "the values should be floats"
        if value.numel() > 1 and float(value.std()) == 0:
            return "the values should be random"
        if not normal and (float(value.min()) < 0 or float(value.max()) >= 1):
            return "the values should be in [0, 1)"
    if normal:
        return one_liner(f"A tensor with shape `{shape_text(shape)}` of samples from the standard normal distribution "
                         "(mean 0, standard deviation 1).", f"torch.randn{shape_text(shape)}", check=check,
                         why="randn: normal; rand: uniform on [0, 1).")
    return one_liner(f"A tensor with shape `{shape_text(shape)}` of random values spread evenly over [0, 1).",
                     f"torch.rand{shape_text(shape)}", check=check, why="rand: uniform on [0, 1); randn: normal.")


def view():
    a, b = random.sample([2, 3, 4, 6], 2)
    n = a * b
    options = [(c, n // c) for c in (2, 3, 4, 6, 8, 12) if n % c == 0 and (c, n // c) != (a, b) and 1 < n // c]
    shape = random.choice(options)
    if random.random() < 0.5:
        return one_liner(f"Use `.view` to reshape `x` into shape `{shape_text(shape)}`.",
                         f"x.view({shape[0]}, {shape[1]})", f"x = torch.arange({n}).reshape({a}, {b})",
                         require=[(r"\.view\s*\(", "Use .view.")],
                         why="view keeps the same data in the same order, read row by row.")
    return one_liner(f"Use `.view` with `-1` to reshape `x` into `{shape[0]}` rows (letting PyTorch work out the "
                     "number of columns).", f"x.view({shape[0]}, -1)", f"x = torch.arange({n})",
                     require=[(r"\.view\s*\(", "Use .view."), (r"-1", "Let -1 stand for the size PyTorch works out.")],
                     why="-1 means: whatever size makes the total number of elements match.")


def flatten_batch():
    b, c, h, w = random.randint(2, 4), random.randint(1, 3), random.randint(2, 4), random.randint(2, 4)
    return one_liner(f"`x` is a batch of images. Flatten each one, keeping the batch dimension, with `.view` and "
                     f"`-1` (giving shape `({b}, {c * h * w})`).", "x.view(x.shape[0], -1)",
                     f"x = torch.rand({b}, {c}, {h}, {w})",
                     require=[(r"\.view\s*\(", "Use .view."), (r"-1", "Use -1 for the flattened size.")],
                     why="x.view(x.size(0), -1) is the classic step before a Linear layer. (torch.flatten(x, 1) "
                         "works too.)")


def filled():
    shape = tuple(random.randint(2, 5) for _ in range(random.choice([1, 2, 3])))
    kind = random.choice(["zeros", "ones", "full", "int zeros"])
    if kind == "full":
        value = random.choice([7, -1, 3.5, 0.5])
        return one_liner(f"A tensor of shape `{shape_text(shape)}` where every element is `{value}`.",
                         f"torch.full({shape_text(shape)}, {value})")
    if kind == "int zeros":
        return one_liner(f"A tensor of zeros with shape `{shape_text(shape)}` and dtype `int64`.",
                         f"torch.zeros({shape_text(shape)}, dtype=torch.int64)", dtype=True,
                         why="torch.long is the same dtype as torch.int64.")
    return one_liner(f"A tensor of {kind} with shape `{shape_text(shape)}`.", f"torch.{kind}{shape_text(shape)}")


def like():
    shape = (random.randint(2, 4), random.randint(2, 5))
    kind = random.choice(["zeros", "ones"])
    return one_liner(f"A tensor of {kind} with the same shape and dtype as `x`.", f"torch.{kind}_like(x)",
                     f"x = torch.rand{shape_text(shape)}", dtype=True)


def arange():
    start, step = random.randint(0, 10), random.choice([1, 2, 3, 5])
    end = start + step * random.randint(3, 7)
    if step == 1:
        return one_liner(f"A 1-D tensor of the integers {start}, {start + 1}, ..., {end} ({end} included).",
                         f"torch.arange({start}, {end + 1})", why="arange stops before its end value.")
    return one_liner(f"A 1-D tensor of {start}, {start + step}, {start + 2 * step}, ..., {end} (counting by {step}, "
                     f"{end} included).", f"torch.arange({start}, {end + 1}, {step})",
                     why="arange(start, end, step) stops before end.")


def linspace():
    a, b, n = random.randint(-5, 0), random.randint(1, 10), random.choice([5, 6, 11, 21])
    return one_liner(f"{n} evenly spaced values from {a} to {b}, both ends included.", f"torch.linspace({a}, {b}, {n})",
                     why="linspace(start, end, steps) includes both ends.")


def eye():
    n = random.randint(2, 6)
    return one_liner(f"A {n}×{n} identity matrix.", f"torch.eye({n})")


def permute():
    shape = random.sample(range(2, 7), 3)
    order = random.choice([[2, 0, 1], [1, 2, 0], [0, 2, 1], [2, 1, 0], [1, 0, 2]])
    new = [shape[i] for i in order]
    return one_liner(f"`x` has shape `{shape_text(shape)}`. Reorder its dimensions to give shape `{shape_text(new)}`.",
                     f"x.permute({', '.join(map(str, order))})", f"x = torch.rand{shape_text(shape)}",
                     why="permute takes the old dimension numbers in their new order.")


def transpose():
    shape = random.sample(range(2, 7), 3)
    return one_liner("Swap the last two dimensions of `x`.", "x.transpose(-2, -1)", f"x = torch.rand{shape_text(shape)}",
                     why="transpose swaps exactly two dimensions (x.mT also works for the last two).")


def unsqueeze():
    shape = random.sample(range(2, 7), 2)
    p = random.choice([0, 1, 2])
    new = list(shape)
    new.insert(p, 1)
    return one_liner(f"`x` has shape `{shape_text(shape)}`. Add a dimension of size 1 to get shape `{shape_text(new)}`.",
                     f"x.unsqueeze({p})", f"x = torch.rand{shape_text(shape)}",
                     why="unsqueeze(d) inserts a size-1 dimension at position d.")


def squeeze():
    a, b = random.sample(range(2, 7), 2)
    return one_liner(f"`x` has shape `(1, {a}, 1, {b})`. Remove all its size-1 dimensions.", "x.squeeze()",
                     f"x = torch.rand(1, {a}, 1, {b})", why="squeeze() with no argument drops every size-1 dimension.")


def reduce():
    r, c = random.randint(2, 4), random.randint(2, 5)
    setup = f"x = torch.arange({r * c}, dtype=torch.float32).reshape({r}, {c})"
    task, model = random.choice([
        (f"The sum of each row of `x`, keeping it 2-D (shape `({r}, 1)`).", "x.sum(dim=1, keepdim=True)"),
        (f"The mean of each column of `x` (shape `({c},)`).", "x.mean(dim=0)"),
        (f"The largest value in each column of `x` (shape `({c},)`).", "x.max(dim=0).values"),
        ("The sum of every element of `x`, as a 0-d tensor.", "x.sum()"),
    ])
    return one_liner(task, model, setup, why="dim is the dimension that gets reduced away (keepdim=True keeps it as size 1).")


def argmax():
    r, c = random.randint(2, 4), random.randint(3, 5)
    rows = [random.sample(range(-9, 10), c) for _ in range(r)]
    return one_liner("The index of the largest value in each row of `x`.", "x.argmax(dim=1)",
                     f"x = torch.tensor({rows})")


def indexing():
    r, c = random.randint(4, 6), random.randint(4, 6)
    setup = f"x = torch.arange({r * c}).reshape({r}, {c})"
    i, j = random.randrange(r), random.randrange(c)
    task, model = random.choice([
        ("The last column of `x` (a 1-D tensor).", "x[:, -1]"),
        ("The first row of `x` (a 1-D tensor).", "x[0]"),
        ("Every other row of `x`, starting with the first.", "x[::2]"),
        ("Rows 1 and 2 of `x` (counting from 0).", "x[1:3]"),
        (f"The element in row {i}, column {j} of `x` (counting from 0), as a 0-d tensor.", f"x[{i}, {j}]"),
        ("Columns 1 to 3 of `x` (counting from 0; all rows).", "x[:, 1:4]"),
        ("`x` with its rows in reverse order.", "x.flip(0)"),
    ])
    return one_liner(task, model, setup)


def masks():
    values = random.sample(range(-9, 10), 8)
    k = random.choice([0, 2, -3, 4])
    setup = f"x = torch.tensor({values})"
    task, model = random.choice([
        (f"All the elements of `x` greater than {k}, as a 1-D tensor.", f"x[x > {k}]"),
        ("`x` with every negative value replaced by 0.", "x.clamp(min=0)"),
        (f"`x` with every element less than {k} replaced by {k}.", f"torch.where(x < {k}, {k}, x)"),
        (f"A boolean tensor: True where `x` is even.", "x % 2 == 0"),
        (f"How many elements of `x` are greater than {k}, as a Python int.", f"int((x > {k}).sum())"),
    ])
    return one_liner(task, model, setup)


def products():
    r, k, c = random.randint(2, 4), random.randint(2, 4), random.randint(2, 4)
    kind = random.choice(["matmul", "elementwise", "broadcast", "outer", "dot"])
    if kind == "matmul":
        return one_liner(f"The matrix product of `a` `({r}, {k})` and `b` `({k}, {c})`.", "a @ b",
                         f"a = torch.rand({r}, {k})\nb = torch.rand({k}, {c})")
    if kind == "elementwise":
        return one_liner("The element-by-element product of `a` and `b`.", "a * b",
                         f"a = torch.rand({r}, {c})\nb = torch.rand({r}, {c})", why="* multiplies elementwise; @ is matmul.")
    if kind == "broadcast":
        return one_liner("Add the row vector `v` to every row of `x`.", "x + v",
                         f"x = torch.rand({r}, {c})\nv = torch.rand({c})", why="v (c,) broadcasts across the rows.")
    if kind == "outer":
        return one_liner(f"The outer product of `u` and `v` (shape `({r}, {c})`).", "torch.outer(u, v)", f"u = torch.rand({r})\nv = torch.rand({c})",
                         why="u[:, None] * v[None, :] gives the same thing.")
    return one_liner("The dot product of `u` and `v` (a 0-d tensor).", "torch.dot(u, v)",
                     f"u = torch.rand({c})\nv = torch.rand({c})", why="(u * v).sum() and u @ v work too.")


def chunk():
    k = random.choice([2, 3])
    n = k * random.randint(2, 3)
    return one_liner(f"Split `x` into {k} equal pieces along dimension 0.", f"x.chunk({k}, dim=0)",
                     f"x = torch.arange({n * 2}).reshape({n}, 2)",
                     why=f"chunk({k}) makes {k} pieces; split({n // k}) makes pieces of {n // k} rows.")


def from_list():
    rows = [[random.randint(-5, 9) for _ in range(2)] for _ in range(2)]
    if random.random() < 0.5:
        return one_liner(f"A float32 tensor holding the matrix `{rows}`.", f"torch.tensor({rows}, dtype=torch.float32)",
                         dtype=True, why="torch.tensor of whole numbers gives int64 unless you set the dtype.")
    return one_liner("`x` holds integers. Make a float32 copy of it.", "x.float()", f"x = torch.tensor({rows})",
                     dtype=True, why="x.float() is x.to(torch.float32).")


def repeat():
    n, k = random.randint(2, 4), random.randint(2, 4)
    return one_liner(f"`v` has shape `({n},)`. Repeat it {k} times as the rows of a `({k}, {n})` tensor.",
                     f"v.repeat({k}, 1)", f"v = torch.arange({n})",
                     why="v.expand(k, n) gives the same values without copying.")


def flatten():
    shape = [random.randint(2, 4) for _ in range(3)]
    return one_liner("Flatten `x` into a 1-D tensor.", "x.flatten()", f"x = torch.rand{shape_text(shape)}",
                     why="x.reshape(-1) and x.view(-1) work too.")


def one_hot():
    classes = random.randint(3, 6)
    labels = [random.randrange(classes) for _ in range(random.randint(3, 6))]
    return one_liner(f"One-hot encode `labels` with {classes} classes.", f"F.one_hot(labels, {classes})",
                     f"import torch.nn.functional as F\nlabels = torch.tensor({labels})")


def softmax():
    r, c = random.randint(2, 4), random.randint(3, 5)
    return one_liner("The softmax of `logits` over the last dimension (each row sums to 1).",
                     "logits.softmax(dim=-1)", f"logits = torch.randn({r}, {c})",
                     why="torch.softmax(logits, dim=-1) and F.softmax(logits, dim=-1) work too.")


def top_values():
    values = random.sample(range(-20, 30), 7)
    k = random.randint(2, 4)
    if random.random() < 0.5:
        return one_liner(f"The {k} largest values of `v`, largest first.", f"v.topk({k}).values",
                         f"v = torch.tensor({values})")
    return one_liner("`v` sorted from largest to smallest.", "v.sort(descending=True).values",
                     f"v = torch.tensor({values})", why="sort returns (values, indices).")


def item():
    return one_liner("`loss` is a 0-d tensor. Get its value as a plain Python float.", "loss.item()",
                     f"loss = torch.tensor({random.randint(1, 99) / 10})")


def autograd():
    n = random.randint(2, 5)
    kind = random.choice(["requires", "detach"])
    if kind == "requires":
        def check(value, torch):
            if not isinstance(value, torch.Tensor) or tuple(value.shape) != (n,) or bool(value.any()):
                return f"it gave {_describe(value, torch)}; it should be {n} zeros"
            if not value.requires_grad:
                return "autograd doesn't track it: set requires_grad=True"
        return one_liner(f"A tensor of {n} zeros that autograd tracks (so its gradient gets computed).",
                         f"torch.zeros({n}, requires_grad=True)", check=check)

    def check(value, torch):
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != (n,):
            return f"it gave {_describe(value, torch)}"
        if value.requires_grad:
            return "autograd still tracks it: detach it"
    return one_liner("`w` is tracked by autograd. Get a copy of it that isn't.", "w.detach().clone()",
                     f"w = torch.rand({n}, requires_grad=True)", check=check,
                     why="detach() cuts it from the graph; clone() gives it its own memory.")


def misc():
    n = random.randint(3, 5)
    task, model, setup = random.choice([
        ("The running total of `v` (each element is the sum of everything up to it).", "v.cumsum(dim=0)",
         f"v = torch.tensor({random.sample(range(1, 10), n)})"),
        ("The lower-triangular part of `x` (zeros above the diagonal).", "x.tril()",
         f"x = torch.arange({n * n}).reshape({n}, {n})"),
        ("The number of elements in `x`, as a Python int.", "x.numel()", f"x = torch.rand({n}, {n + 1}, 2)"),
        ("The transpose of the 2-D tensor `x`.", "x.T", f"x = torch.arange({n * 2}).reshape({n}, 2)"),
        (f"`x` with every element equal to 0 replaced by -1.", "x.masked_fill(x == 0, -1)",
         f"x = torch.tensor({[random.choice([0, 0, 1, 2, 3]) for _ in range(6)]})"),
    ])
    return one_liner(task, model, setup)


ONE_LINERS = [stack, stack, concatenate, concatenate, random_integers, random_integers, random_floats, view, view,
              flatten_batch, filled, like, arange, linspace, eye, permute, transpose, unsqueeze, squeeze, reduce,
              argmax, indexing, indexing, masks, masks, products, chunk, from_list, repeat, flatten, one_hot,
              softmax, top_values, item, autograd, misc]


def one_liner_question():
    return random.choice(ONE_LINERS)()
