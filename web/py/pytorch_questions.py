"""PyTorch mode: randomized shape drills (transpose, permute, view, einsum, broadcasting, ...), find the bug,
write a few lines (checked for the key pieces), and general knowledge.

PyTorch itself isn't needed: shapes are computed here with PyTorch's rules."""
import math
import random
import re

from coding import bug_question, choice_question, pattern_code_question, pick, short_question
from rich import code_block
from question import CORRECT, INCORRECT, RETRY, Question, ask_in_terminal

ERROR = "error"


# ---------- shape drills ----------

def show(shape):
    return "(" + ", ".join(map(str, shape)) + ("," if len(shape) == 1 else "") + ")"


def sizes(rank, lo=2, hi=9):
    """Distinct sizes, so you can't get it right by accident."""
    return random.sample(range(lo, hi + 1), rank)


def shape_question(setup, expr, answer, why, hint=None):
    """answer: a tuple, or ERROR if PyTorch would raise."""
    prompt = f"{code_block(setup + chr(10) + expr)}\n= ?: "
    shown = "error" if answer == ERROR else show(answer)

    def grade(response):
        r = response.strip().lower()
        if not r:
            return RETRY, "Type the shape, e.g. (2, 4, 3), or 'error'."
        if "err" in r:
            ok = answer == ERROR
        else:
            ok = answer != ERROR and tuple(int(n) for n in re.findall(r"-?\d+", r)) == tuple(answer)
        return (CORRECT, f"Correct! {why}") if ok else (INCORRECT, f"Incorrect ({shown}). {why}")

    return Question(prompt, grade, hint)


def norm_dim(d, rank):
    return d + rank if d < 0 else d


def shape_transpose():
    rank = random.choice([3, 3, 4])
    s = sizes(rank)
    d1, d2 = random.sample(range(-rank, rank), 2)
    while norm_dim(d1, rank) == norm_dim(d2, rank):
        d1, d2 = random.sample(range(-rank, rank), 2)
    out = list(s)
    a, b = norm_dim(d1, rank), norm_dim(d2, rank)
    out[a], out[b] = out[b], out[a]
    return shape_question(f"x = torch.randn{show(s)}", f"x.transpose({d1}, {d2}).shape", tuple(out),
                          "transpose(a, b) swaps exactly those two dims; negative dims count from the end (-1 = last).",
                          "Write the dims as indexes 0..n-1 first, then swap the two named ones.")


def shape_permute():
    rank = random.choice([3, 4])
    s = sizes(rank)
    order = list(range(rank))
    while order == list(range(rank)):
        random.shuffle(order)
    return shape_question(f"x = torch.randn{show(s)}", f"x.permute{show(order)}.shape", tuple(s[i] for i in order),
                          "permute(order): output dim i is input dim order[i]. "
                          "e.g. images (N, H, W, C).permute(0, 3, 1, 2) -> (N, C, H, W).",
                          "Read the order left to right: which old dim goes in each new slot?")


def shape_view():
    s = sizes(3, 2, 6)
    total = math.prod(s)
    options = [
        (f"x.view({s[0]}, -1)", (s[0], s[1] * s[2])),
        (f"x.view(-1, {s[2]})", (s[0] * s[1], s[2])),
        (f"x.reshape({s[0] * s[1]}, -1)", (s[0] * s[1], s[2])),
        ("x.view(-1)", (total,)),
        (f"x.reshape(-1, {s[1]}, {s[2]})", tuple(s)),
        (f"x.view({s[1]}, -1)", (s[1], total // s[1])),
    ]
    bad = random.choice([d for d in range(4, 11) if total % d])
    options.append((f"x.view({bad}, -1)", ERROR))
    expr, out = random.choice(options)
    return shape_question(f"x = torch.randn{show(s)}   # {total} elements", expr + ".shape", out,
                          "-1 means 'whatever makes the element count match' (only one -1 allowed). "
                          "The new shape must have the same number of elements, or it's an error.",
                          "Multiply out the sizes, then divide by the given ones.")


def shape_unsqueeze():
    rank = random.choice([2, 3])
    s = sizes(rank)
    d = random.randint(-rank - 1, rank)
    out = list(s)
    out.insert(d + rank + 1 if d < 0 else d, 1)
    style = random.choice(["unsqueeze", "unsqueeze", "none"])
    if style == "none" and d in (0, rank, -1):
        expr = "x[None]" if d == 0 else "x[..., None]"
        out = [1] + list(s) if d == 0 else list(s) + [1]
    else:
        expr = f"x.unsqueeze({d})"
    return shape_question(f"x = torch.randn{show(s)}", expr + ".shape", tuple(out),
                          "unsqueeze(d) inserts a size-1 dim so it ends up at index d of the result "
                          "(negative d counts from the end of the result). x[None] adds one in front, x[..., None] at the end.")


def shape_squeeze():
    s = sizes(3)
    s.insert(random.randint(0, 3), 1)
    if random.random() < 0.5:
        s.insert(random.randint(0, 4), 1)
    if random.random() < 0.5:
        return shape_question(f"x = torch.randn{show(s)}", "x.squeeze().shape", tuple(v for v in s if v != 1),
                              "squeeze() with no argument removes every size-1 dim (careful: a batch of 1 disappears too).")
    d = random.randrange(len(s))
    out = list(s)
    if s[d] == 1:
        out.pop(d)
    return shape_question(f"x = torch.randn{show(s)}", f"x.squeeze({d}).shape", tuple(out),
                          "squeeze(d) removes dim d only if its size is 1; otherwise it does nothing (no error).")


def shape_reduce():
    rank = random.choice([2, 3, 3, 4])
    s = sizes(rank)
    op = random.choice(["sum", "mean", "max", "amax", "argmax", "softmax"])
    d = random.randint(-rank, rank - 1)
    keep = random.random() < 0.35 and op not in ("max", "softmax")
    out = list(s)
    if op == "softmax":
        expr = f"x.softmax(dim={d})"
        why = "softmax keeps the shape; it normalizes along dim so each slice along it sums to 1."
    else:
        if keep:
            out[norm_dim(d, rank)] = 1
        else:
            out.pop(norm_dim(d, rank))
        expr = f"x.{op}(dim={d}{', keepdim=True' if keep else ''})"
        why = (f"Reducing over a dim removes it (keepdim=True keeps it as size 1, handy for broadcasting back). "
               + ("x.max(dim=...) returns a (values, indices) pair; both have this shape." if op == "max" else ""))
        if op == "max":
            expr = f"x.max(dim={d}).values"
    return shape_question(f"x = torch.randn{show(s)}", expr + ".shape", tuple(out), why.strip())


def shape_matmul():
    b, n, m, p, q = sizes(5)
    cases = [
        (f"a = torch.randn({n}, {m})\nb = torch.randn({m}, {p})", "(a @ b).shape", (n, p),
         "(n, m) @ (m, p) -> (n, p): inner sizes must match."),
        (f"a = torch.randn({b}, {n}, {m})\nb = torch.randn({b}, {m}, {p})", "(a @ b).shape", (b, n, p),
         "Batched matmul: leading dims are batch dims; the last two do the matrix multiply."),
        (f"a = torch.randn({b}, {n}, {m})\nw = torch.randn({m}, {p})", "(a @ w).shape", (b, n, p),
         "The 2-D operand broadcasts over the batch dim."),
        (f"a = torch.randn({n}, {m})\nb = torch.randn({n}, {p})", "(a @ b).shape", ERROR,
         f"Inner sizes {m} and {n} don't match. a.T @ b would work: ({m}, {n}) @ ({n}, {p})."),
        (f"a = torch.randn({b}, {n}, {m})\nb = torch.randn({b}, {n}, {m})", "(a @ b.transpose(-2, -1)).shape", (b, n, n),
         "Like attention scores q @ k^T: transposing the last two dims of b makes the inner sizes match."),
        (f"v = torch.randn({m})\nA = torch.randn({n}, {m})", "(A @ v).shape", (n,),
         "Matrix @ vector: the 1-D operand acts as a column, and that dim is dropped from the result."),
        (f"a = torch.randn({q}, 1, {n}, {m})\nb = torch.randn({b}, {m}, {p})", "(a @ b).shape", (q, b, n, p),
         "Batch dims broadcast like elementwise ops: (q, 1) with (b) -> (q, b)."),
    ]
    setup, expr, out, why = random.choice(cases)
    return shape_question(setup, expr, out, why, "Last two dims do the matrix multiply; everything before them is batch.")


def shape_cat_stack():
    rank = random.choice([2, 3])
    s = sizes(rank)
    d = random.randint(-rank, rank - 1)
    k = random.choice([2, 3])
    if random.random() < 0.5:
        out = list(s)
        out[norm_dim(d, rank)] *= k
        names = ", ".join("abc"[:k])
        return shape_question(f"{names} = (torch.randn{show(s)} for _ in range({k}))",
                              f"torch.cat([{names}], dim={d}).shape", tuple(out),
                              "cat joins along an existing dim (that dim's sizes add up); stack creates a new dim.")
    sd = random.randint(-rank - 1, rank)
    out = list(s)
    out.insert(sd + rank + 1 if sd < 0 else sd, k)
    names = ", ".join("abc"[:k])
    return shape_question(f"{names} = (torch.randn{show(s)} for _ in range({k}))",
                          f"torch.stack([{names}], dim={sd}).shape", tuple(out),
                          "stack adds a new dim of size (number of tensors) at position dim; all inputs must have the same shape.")


EINSUMS = [
    ("ij,jk->ik", "matrix multiply"),
    ("bij,bjk->bik", "batched matrix multiply"),
    ("ij->ji", "transpose"),
    ("ii->i", "diagonal"),
    ("ii->", "trace"),
    ("i,i->", "dot product"),
    ("i,j->ij", "outer product"),
    ("ij,j->i", "matrix-vector product"),
    ("bi,bi->b", "row-wise dot products"),
    ("bhqd,bhkd->bhqk", "attention scores (q @ k^T per batch and head)"),
    ("bhqk,bhkd->bhqd", "attention-weighted sum of values"),
    ("ij->", "sum of all elements"),
    ("ij->j", "column sums"),
    ("bnd,de->bne", "applying a weight matrix to every position"),
]


def shape_einsum():
    spec, meaning = random.choice(EINSUMS)
    ins, out = spec.split("->")
    letters = sorted(set(ins.replace(",", "")))
    dim = dict(zip(letters, random.sample(range(2, 10), len(letters))))
    operands = ins.split(",")
    names = ["a", "b"][:len(operands)]
    setup = "\n".join(f"{n} = torch.randn{show([dim[c] for c in op])}" for n, op in zip(names, operands))
    return shape_question(setup, f"torch.einsum('{spec}', {', '.join(names)}).shape", tuple(dim[c] for c in out),
                          f"'{spec}' is {meaning}. Each letter labels a dim; letters after -> are kept in that order, "
                          "letters that disappear are summed over.",
                          "Give every letter its size from the inputs, then read off the letters after ->.")


def broadcast(a, b):
    out = []
    for x, y in zip([1] * (len(b) - len(a)) + list(a), [1] * (len(a) - len(b)) + list(b)):
        if x != y and 1 not in (x, y):
            return ERROR
        out.append(max(x, y))
    return tuple(out)


def shape_broadcast():
    n, m, p = sizes(3)
    pairs = [((n, 1, p), (m, p)), ((n, m), (m,)), ((n, m), (n, 1)), ((1, m), (n, 1)), ((n, m), (n,)),
             ((n, m, p), (m, 1)), ((n, 1, p), (1, m, 1)), ((n, m), (p, m)), ((p,), (n, 1))]
    a, b = random.choice(pairs)
    return shape_question(f"a = torch.randn{show(a)}\nb = torch.randn{show(b)}", "(a + b).shape", broadcast(a, b),
                          "Broadcasting: line the shapes up from the right; each pair must be equal or one of them 1 "
                          "(missing dims count as 1). The result takes the bigger size.",
                          "Right-align the two shapes and compare column by column.")


def shape_index():
    n, m, p, q = sizes(4, 4, 9)  # at least 4, so slices like 1:3 and index 2 exist
    cases = [
        ("x[:, 0]", (n, p)), ("x[0]", (m, p)), ("x[..., -1]", (n, m)), ("x[:, None]", (n, 1, m, p)),
        ("x[0, :, 1:3]", (m, 2)), ("x[:, ::2]", (n, (m + 1) // 2, p)), ("x[:, :, [0, 2]]", (n, m, 2)),
        ("x[-1:]", (1, m, p)), ("x[:, 1:-1]", (n, m - 2, p))
    ]
    expr, out = random.choice(cases)
    return shape_question(f"x = torch.randn({n}, {m}, {p})", f"{expr}.shape", out,
                          "An integer index removes that dim; a slice keeps it (with the sliced length); None adds a size-1 dim; "
                          "... stands for all the dims in between; a list of indexes keeps the dim with that many entries.")


def shape_layers():
    B, T, D, O, V = random.choice([2, 4, 8]), random.choice([5, 10, 16]), random.choice([32, 64, 128]), \
        random.choice([10, 16, 256]), random.choice([1000, 5000])
    H = random.choice([2, 4, 8])
    cases = [
        (f"lin = nn.Linear({D}, {O})", "lin.weight.shape", (O, D),
         "nn.Linear(in, out) stores weight as (out, in) and computes x @ W.T + b."),
        (f"lin = nn.Linear({D}, {O})\nx = torch.randn({B}, {T}, {D})", "lin(x).shape", (B, T, O),
         "Linear acts on the last dim only; every leading dim is treated as batch."),
        (f"emb = nn.Embedding({V}, {D})\nidx = torch.randint(0, {V}, ({B}, {T}))", "emb(idx).shape", (B, T, D),
         "Embedding replaces each integer index with a vector of size embedding_dim, so it appends a dim."),
        (f"x = torch.randn({B}, {T}, {D})   # (batch, time, d_model), {H} heads",
         f"x.view({B}, {T}, {H}, {D // H}).transpose(1, 2).shape", (B, H, T, D // H),
         "The standard multi-head split: (B, T, D) -> (B, T, heads, D/heads) -> transpose(1, 2) -> (B, heads, T, D/heads)."),
        (f"x = torch.randn({B}, 3, 32, 32)", "x.flatten(1).shape", (B, 3 * 32 * 32),
         "flatten(start_dim=1) keeps the batch dim and merges the rest: what you do before a Linear layer."),
        (f"logits = torch.randn({B}, {O})", "logits.argmax(dim=1).shape", (B,),
         "One predicted class index per example."),
        (f"x = torch.randn({B}, {O})", "x.topk(3, dim=1).values.shape", (B, 3),
         "topk keeps the dim with k entries; .values and .indices have the same shape."),
        (f"x = torch.randn({B}, {D})", "x.chunk(4, dim=1)[0].shape", (B, D // 4),
         "chunk(n, dim) splits into n pieces along dim; this is the first piece."),
        (f"x = torch.randn({T}, {D})", "x.T.shape", (D, T), "x.T transposes a 2-D tensor (for batched tensors use x.mT or transpose(-2, -1))."),
        (f"x = torch.randn({B}, 1, {D})", f"x.expand(-1, {T}, -1).shape", (B, T, D),
         "expand turns size-1 dims into bigger sizes without copying memory (-1 means keep)."),
        (f"x = torch.randn({B}, {D})", "x.repeat(2, 3).shape", (2 * B, 3 * D),
         "repeat(r0, r1) tiles: each dim's size is multiplied by its repeat count (it copies memory)."),
    ]
    setup, expr, out, why = random.choice(cases)
    return shape_question(setup, expr, out, why)


def shape_conv():
    N, C, Hin = random.choice([1, 8, 16]), random.choice([1, 3]), random.choice([28, 32, 64])
    out_ch, k, stride, pad = random.choice([16, 32, 64]), random.choice([3, 5, 7]), random.choice([1, 1, 2]), random.choice([0, 1, 2])
    H = (Hin + 2 * pad - k) // stride + 1
    return shape_question(f"conv = nn.Conv2d({C}, {out_ch}, kernel_size={k}, stride={stride}, padding={pad})\n"
                          f"x = torch.randn({N}, {C}, {Hin}, {Hin})", "conv(x).shape", (N, out_ch, H, H),
                          "Conv2d output: (N, out_channels, H_out, W_out) with H_out = floor((H + 2*padding - kernel) / stride) + 1.",
                          "H_out = (H + 2p - k) // s + 1")


SHAPES = [shape_transpose, shape_transpose, shape_permute, shape_view, shape_unsqueeze, shape_squeeze, shape_reduce,
          shape_matmul, shape_matmul, shape_cat_stack, shape_einsum, shape_einsum, shape_broadcast, shape_index,
          shape_layers, shape_layers, shape_conv]


# ---------- autograd numbers ----------

def grad_question():
    a = random.randint(2, 5)
    xs = random.sample([-2.0, -1.0, 1.0, 2.0, 3.0], 3)
    kind = random.choice(["square", "cube", "accumulate"])
    if kind == "square":
        code = f"x = torch.tensor({xs}, requires_grad=True)\ny = ({a} * x ** 2).sum()\ny.backward()"
        ans = [2 * a * v for v in xs]
        why = f"d/dx of {a}x^2 is {2 * a}x, applied elementwise (.sum() just adds the pieces up)."
    elif kind == "cube":
        code = f"x = torch.tensor({xs[0]}, requires_grad=True)\ny = {a} * x ** 3\ny.backward()"
        ans = [3 * a * xs[0] ** 2]
        why = f"dy/dx = {3 * a}x^2."
    else:
        code = (f"x = torch.tensor({xs[0]}, requires_grad=True)\nfor _ in range(2):\n    y = {a} * x ** 2\n    y.backward()")
        ans = [2 * (2 * a * xs[0])]
        why = "Gradients accumulate: backward() adds into x.grad, it doesn't overwrite. That's why you call optimizer.zero_grad()."
    prompt = f"{code_block(code)}\n`x.grad` = ?: "
    shown = ", ".join(f"{v:g}" for v in ans)

    def grade(response):
        nums = [float(n) for n in re.findall(r"-?\d+(?:\.\d+)?", response)]
        if not nums:
            return RETRY, "Type the number(s), e.g. 12 or [4, -8, 12]."
        ok = len(nums) == len(ans) and all(abs(u - v) < 1e-6 for u, v in zip(nums, ans))
        return (CORRECT, f"Correct! {why}") if ok else (INCORRECT, f"Incorrect ({shown}). {why}")

    return Question(prompt, grade, "x.grad holds d(y)/d(x) after y.backward().")


# ---------- find the bug ----------

BUGS = [
    ('''
for x, y in loader:
    pred = model(x)
    loss = loss_fn(pred, y)
    optimizer.step()  @@
    loss.backward()
    optimizer.zero_grad()
''', "step() runs before backward(), so it uses the previous batch's gradients. Order: zero_grad(), forward, loss, backward(), step().",
     "What does step() need to exist first?"),

    ('''
for x, y in loader:
    pred = model(x)
    loss = loss_fn(pred, y)
    loss.backward()  @@
    optimizer.step()
''', "No optimizer.zero_grad(): gradients accumulate across batches, so each step uses the sum of all past gradients. "
     "Call optimizer.zero_grad() before backward().", "Do gradients reset by themselves?"),

    ('''
logits = model(x)                    # (B, num_classes)
probs = F.softmax(logits, dim=1)
loss = nn.CrossEntropyLoss()(probs, y)  @@
''', "CrossEntropyLoss applies log-softmax itself, so it wants raw logits. Passing probabilities softmaxes twice "
     "and trains badly. Use loss_fn(logits, y).", "What input does CrossEntropyLoss expect?"),

    ('''
x = torch.randn(8, 16, 32)
y = x.transpose(1, 2)
z = y.view(8, -1)  @@
''', "After transpose the tensor isn't contiguous in memory, so view() raises an error. "
     "Use y.reshape(8, -1) or y.contiguous().view(8, -1).", "What does view require of memory layout?"),

    ('''
total_loss = 0
for x, y in loader:
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step(); optimizer.zero_grad()
    total_loss += loss  @@
''', "Adding the loss tensor keeps every batch's autograd graph alive (memory grows). "
     "Use total_loss += loss.item() to add a plain Python number.", "Tensor or number?"),

    ('''
class Net(nn.Module):
    def __init__(self):
        self.fc = nn.Linear(10, 2)  @@
    def forward(self, x):
        return self.fc(x)
''', "Missing super().__init__(): nn.Module must be set up before assigning layers "
     "(you get 'cannot assign module before Module.__init__() call').", "What has to run first in __init__?"),

    ('''
logits = model(x)                 # (batch, classes)
probs = logits.softmax(dim=0)  @@
pred = probs.argmax(dim=1)
''', "dim=0 normalizes across the batch instead of across classes. Use softmax(dim=1) (or dim=-1).",
     "Which dim holds the classes?"),

    ('''
q = torch.randn(B, T, D)
k = torch.randn(B, T, D)
scores = q @ k.transpose(0, 1)  @@
weights = scores.softmax(dim=-1)
''', "transpose(0, 1) swaps batch and time. For q @ k^T you need to swap the last two dims: k.transpose(-2, -1) (or k.mT).",
     "Which two dims of k should swap?"),

    ('''
device = "cuda"
model = Net().to(device)
for x, y in loader:
    x = x.to(device)
    loss = loss_fn(model(x), y)  @@
''', "y is still on the CPU while the predictions are on the GPU: 'Expected all tensors to be on the same device'. "
     "Move it too: y = y.to(device).", "Where does each tensor live?"),

    ('''
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(28 * 28, 10)
    def forward(self, x):          # x: (B, 1, 28, 28)
        return self.fc(x)  @@
''', "The Linear layer expects (B, 784) but gets (B, 1, 28, 28). Flatten first: self.fc(x.flatten(1)).",
     "What shape reaches the Linear layer?"),

    ('''
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = [nn.Linear(64, 64) for _ in range(3)]  @@
    def forward(self, x):
        for layer in self.layers:
            x = layer(x).relu()
        return x
''', "A plain Python list hides the layers from PyTorch: model.parameters() won't include them, .to(device) won't move them, "
     "and the optimizer won't train them. Use nn.ModuleList([...]).", "Does model.parameters() see these?"),

    ('''
def evaluate(model, loader):
    model.train()  @@
    correct = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
    return correct
''', "Evaluation should call model.eval(): in train mode dropout stays on and batchnorm uses batch stats (and updates them).",
     "Which mode should dropout/batchnorm be in?"),

    ('''
pred = model(x)          # shape (B, 1)
target = y               # shape (B,)
loss = F.mse_loss(pred, target)  @@
''', "(B, 1) and (B,) broadcast to (B, B), so the loss compares every prediction with every target. "
     "Match the shapes: pred.squeeze(1) or target.unsqueeze(1). (PyTorch only warns.)", "What do (B, 1) and (B,) broadcast to?"),

    ('''
scores = q @ k.transpose(-2, -1)
scores = scores / d_k  @@
weights = scores.softmax(dim=-1)
out = weights @ v
''', "Scaled dot-product attention divides by sqrt(d_k), not d_k: scores / math.sqrt(d_k).",
     "What's the scaling factor in attention?"),

    ('''
w = torch.randn(3, requires_grad=True)
w += 1  @@
loss = (w * 2).sum()
''', "In-place update of a leaf tensor that requires grad raises an error. Do it under torch.no_grad() "
     "(that's how optimizers update weights), or create w with the right values in the first place.",
     "Can autograd track an in-place change to a leaf?"),

    ('''
x = torch.randn(4, 3, device="cuda")
arr = x.numpy()  @@
''', "numpy() only works on CPU tensors (and ones that don't require grad). Use x.detach().cpu().numpy().",
     "Where does NumPy's memory live?"),

    ('''
loss_fn = nn.CrossEntropyLoss()
logits = model(x)            # (B, 10)
y = y.float()  @@
loss = loss_fn(logits, y)
''', "With class-index targets, CrossEntropyLoss wants integer (long) labels of shape (B,). "
     "Leave y as torch.long (y.long() if needed).", "What dtype are class labels?"),

    ('''
model.eval()
for x, y in test_loader:
    pred = model(x)  @@
    acc += (pred.argmax(1) == y).float().mean()
''', "No torch.no_grad(): every forward pass builds an autograd graph you'll never use, wasting memory and time. "
     "Wrap the loop in `with torch.no_grad():` (eval() alone doesn't turn off gradients).", "Does eval() stop gradient tracking?"),

    ('''
lstm = nn.LSTM(input_size=32, hidden_size=64)
x = torch.randn(batch, seq_len, 32)
out, (h, c) = lstm(x)  @@
''', "nn.LSTM defaults to (seq_len, batch, features). With (batch, seq_len, features) input, create it with batch_first=True.",
     "What input layout does nn.LSTM assume by default?"),

]


def bug():
    code, why, hint = random.choice(BUGS)
    return bug_question(code, why, hint)


# ---------- write code (checked for the key pieces) ----------

W = []


def write(task, requirements, model, why="", hint=None, forbid=()):
    W.append(lambda: pattern_code_question(task, requirements, model, why, hint, forbid=forbid))


write("Make a 3x4 tensor of zeros on the GPU.",
      [(r"torch\.zeros \(", "torch.zeros(...)"), ([r"3 , 4", r"\( 3 , 4 \)"], "the size 3, 4"), (r"cuda", "putting it on the GPU (cuda)")],
      'x = torch.zeros(3, 4, device="cuda")', "Creating it directly on the device avoids a CPU->GPU copy.")
write("x has shape (B, T, D). Swap the last two dims to get (B, D, T).",
      [([r"\.transpose \( (-2|1) , (-1|2) \)", r"\.transpose \( (-1|2) , (-2|1) \)", r"\.mT\b", r"\.permute \( 0 , 2 , 1 \)",
         r"\.swapaxes \( (-2|1) , (-1|2) \)"], "swapping dims 1 and 2 (e.g. x.transpose(1, 2))")],
      "y = x.transpose(1, 2)   # or x.transpose(-2, -1), or x.mT", "transpose(a, b) swaps two dims; -2, -1 works for any number of batch dims.")
write("img has shape (3, 224, 224). Add a batch dimension in front to get (1, 3, 224, 224).",
      [([r"\.unsqueeze \( 0 \)", r"\[ None", r"\.view \( 1 , 3 , 224 , 224 \)", r"\.reshape \( 1 ,", r"\.unsqueeze \( dim = 0 \)"],
        "adding a size-1 dim at position 0")],
      "batch = img.unsqueeze(0)   # or img[None]")
write("Run model on x without tracking gradients (inference).",
      [(r"with torch\.(no_grad|inference_mode) \( \) :", "a `with torch.no_grad():` block"), (r"model \( x \)", "calling model(x)")],
      "with torch.no_grad():\n    out = model(x)", "torch.inference_mode() is an even faster alternative.")
write("Write the three lines of a training step after `loss = loss_fn(model(x), y)`.",
      [(r"\.zero_grad \( \)", "optimizer.zero_grad()"), (r"loss\.backward \( \)", "loss.backward()"), (r"\.step \( \)", "optimizer.step()")],
      "optimizer.zero_grad()\nloss.backward()\noptimizer.step()",
      "zero_grad can go first or last; backward must come before step.",
      forbid=[(r"\.step \( \)[\s\S]*loss\.backward", "step() comes before backward(), so it uses stale gradients")])
write("Pick the device: \"cuda\" if a GPU is available, else \"cpu\", and move model to it.",
      [(r"torch\.cuda\.is_available \( \)", "torch.cuda.is_available()"), (r"\.to \( ", "model.to(device)")],
      'device = "cuda" if torch.cuda.is_available() else "cpu"\nmodel = model.to(device)')
write("q and k have shape (B, T, D). Compute attention scores (B, T, T), scaled by sqrt(D).",
      [([r"q @ k\.transpose \( -2 , -1 \)", r"q @ k\.transpose \( 1 , 2 \)", r"q @ k\.mT", r"q @ k\.transpose \( -1 , -2 \)",
         r"q @ k\.transpose \( 2 , 1 \)", r"matmul \( q , k\.(transpose|mT)", r"einsum \( ['\"](\w)(\w)(\w) , \1(\w)\3 -> \1\2\4['\"]"],
        "q @ k with its last two dims swapped"),
       ([r"sqrt", r"\*\* 0\.5", r"\*\* \( 0\.5 \)", r"\*\* \.5"], "dividing by sqrt(D)")],
      "scores = q @ k.transpose(-2, -1) / math.sqrt(D)")
write("Count the trainable parameters of model.",
      [(r"\.numel \( \)", "p.numel() for each parameter"), (r"\.parameters \( \)", "model.parameters()"),
       (r"requires_grad", "only those with requires_grad")],
      "n = sum(p.numel() for p in model.parameters() if p.requires_grad)")
write("Save model's weights to \"model.pt\", then load them back into model.",
      [(r"torch\.save \( model\.state_dict \( \)", "torch.save(model.state_dict(), ...)"),
       (r"load_state_dict \( torch\.load \(", "model.load_state_dict(torch.load(...))")],
      'torch.save(model.state_dict(), "model.pt")\nmodel.load_state_dict(torch.load("model.pt"))',
      "Save the state_dict (just the tensors), not the whole model object.")
write("Make a fully connected layer from 128 features to 10, and apply it to x.",
      [(r"nn\.Linear \( 128 , 10 \)|nn\.Linear \( in_features = 128 , out_features = 10 \)", "nn.Linear(128, 10)"),
       (r"\( x \)", "calling the layer on x")],
      "fc = nn.Linear(128, 10)\nout = fc(x)")
write("a is (B, N, M), b is (B, M, P). Do the batched matrix multiply with torch.einsum.",
      [(r"einsum \( ['\"](\w)(\w)(\w) , \1\3(\w) -> \1\2\4['\"] , a , b \)", "einsum('bnm,bmp->bnp', a, b)")],
      "c = torch.einsum('bnm,bmp->bnp', a, b)", "Shared letters are matched; letters missing from the output (m) are summed over.")
write("logits has shape (B, C). Get the predicted class for each example.",
      [([r"logits\.argmax \( (dim = )?(1|-1) \)", r"torch\.argmax \( logits , (dim = )?(1|-1) \)", r"logits\.max \( (dim = )?(1|-1) \)"],
        "argmax over the class dim (dim=1)")],
      "pred = logits.argmax(dim=1)")
write("x is a CUDA tensor that requires grad. Turn it into a NumPy array.",
      [(r"\.detach \( \)", ".detach() (drop the graph)"), (r"\.cpu \( \)", ".cpu() (NumPy needs CPU memory)"), (r"\.numpy \( \)", ".numpy()")],
      "arr = x.detach().cpu().numpy()")
write("Make a DataLoader over dataset with batches of 32, shuffled.",
      [(r"DataLoader \( dataset", "DataLoader(dataset, ...)"), (r"batch_size = 32", "batch_size=32"), (r"shuffle = True", "shuffle=True")],
      "loader = DataLoader(dataset, batch_size=32, shuffle=True)")
write("y holds class indices (B,). One-hot encode it with 10 classes.",
      [([r"one_hot \( y , (num_classes = )?10 \)"], "F.one_hot(y, num_classes=10)")],
      "y_onehot = F.one_hot(y, num_classes=10)   # import torch.nn.functional as F")
write("Make the results reproducible: seed PyTorch's random number generator with 0.",
      [(r"torch\.manual_seed \( 0 \)", "torch.manual_seed(0)")], "torch.manual_seed(0)")
write("Make a (2, 3) tensor of samples from a standard normal distribution, and one of uniform [0, 1) samples.",
      [(r"torch\.randn \( (2 , 3|\( 2 , 3 \))", "torch.randn(2, 3)"), (r"torch\.rand \( (2 , 3|\( 2 , 3 \))", "torch.rand(2, 3)")],
      "a = torch.randn(2, 3)\nb = torch.rand(2, 3)", "randn = normal, rand = uniform [0, 1).")
write("x is (B, D). Normalize each row to unit length (L2).",
      [([r"F\.normalize \( x , (p = 2 , )?dim = (1|-1)", r"x / x\.norm \( dim = (1|-1) , keepdim = True \)",
         r"x / torch\.linalg\.norm \( x , dim = (1|-1) , keepdim = True \)", r"x / x\.norm \( (p = )?2 , dim = (1|-1) , keepdim = True \)"],
        "dividing by the row norms (keepdim=True so it broadcasts)")],
      "x = F.normalize(x, dim=1)\n# or: x / x.norm(dim=1, keepdim=True)",
      "Without keepdim=True the norms have shape (B,), which won't broadcast against (B, D).")
write("Freeze all of model's parameters (so they don't train).",
      [(r"\.parameters \( \)", "looping over model.parameters()"), (r"requires_grad = False|requires_grad_ \( False \)", "requires_grad = False")],
      "for p in model.parameters():\n    p.requires_grad = False\n# or: model.requires_grad_(False)")
write("x is (N, D). Get the 3 largest values in each row and their column indexes.",
      [([r"\.topk \( 3 , (dim = )?(1|-1) \)", r"torch\.topk \( x , 3 , (dim = )?(1|-1) \)", r"\.topk \( 3 \)", r"torch\.topk \( x , 3 \)"],
        "x.topk(3, dim=1)")],
      "values, indices = x.topk(3, dim=1)", "topk returns (values, indices); dim defaults to the last one.")

WRITE = W


# ---------- general knowledge ----------

def k(question, right, wrongs, why, hint=None):
    return lambda: choice_question(question, right, wrongs, why, hint)


def s(question, answers, why, hint=None):
    return lambda: short_question(question, answers, why, hint)


KNOWLEDGE = [
    k("What exactly does `x.shape` return?", "A torch.Size, which is a subclass of tuple (so it unpacks and indexes like one)",
      ["A Python list", "A tensor of ints", "A NumPy array"], "B, T, D = x.shape works; x.shape[-1] is the last dim; x.size() returns the same thing."),
    k("`view` vs `reshape`?", "view never copies and needs compatible (e.g. contiguous) memory; reshape copies when it has to",
      ["They're identical", "reshape never copies", "view always copies"],
      "If view complains about memory layout (e.g. after transpose), use reshape or .contiguous().view()."),
    k("What does `x.transpose(1, 2)` do to the data?", "Nothing is copied; it returns a view with dims 1 and 2 swapped (strides swapped)",
      ["Copies the data into a new layout", "Reverses the order of dims 1 and 2", "Transposes every 2-D slice in place"],
      "That's why the result is non-contiguous; .contiguous() makes the actual copy."),
    k("What does `.detach()` do?", "Returns a tensor sharing the same data but cut off from the autograd graph",
      ["Copies the tensor to the CPU", "Deletes the gradient", "Moves the tensor out of the model"],
      "Use it to stop gradients flowing back, or before .numpy()."),
    k("What does `.item()` return?", "A plain Python number from a one-element tensor", ["A 0-d tensor", "The first element of any tensor", "A NumPy scalar"],
      "Use it for logging losses/accuracy; it also syncs with the GPU."),
    s("`torch.tensor([1, 2, 3]).dtype` = ?", ["torch.int64", "int64", "torch.long", "long"],
      "Python ints become int64 (long); Python floats become float32 (the default float dtype)."),
    s("`torch.tensor([1.0, 2.0]).dtype` = ?", ["torch.float32", "float32", "torch.float", "float"],
      "The default floating dtype is float32 (not float64 like NumPy)."),
    k("What does `model.eval()` change?", "Layers like dropout and batchnorm switch to inference behavior",
      ["It turns off gradient tracking", "It freezes the weights", "It moves the model to the CPU"],
      "Pair it with torch.no_grad() for evaluation; eval() alone still tracks gradients."),
    k("`nn.CrossEntropyLoss` expects…", "raw logits (B, C) and integer class indices (B,)",
      ["softmax probabilities and one-hot targets", "log-probabilities and float targets", "sigmoid outputs and 0/1 targets"],
      "It combines log_softmax + NLLLoss internally. (It also accepts class probabilities as targets in newer versions.)"),
    k("`x.expand(...)` vs `x.repeat(...)`?", "expand makes a view without copying (only size-1 dims); repeat copies the data",
      ["Both copy", "Both are views", "expand copies; repeat is a view"], "Prefer expand (or plain broadcasting) when you don't need to write to the result."),
    k("For a 3-D tensor (B, N, M), how do you transpose each matrix?", "`x.transpose(-2, -1)` or `x.mT`",
      ["`x.T`", "`x.transpose(0, 1)`", "`x.permute(2, 1, 0)`"], "x.T reverses all dims (and is deprecated for non-2-D tensors)."),
    s("`torch.einsum('ii->', A)` computes the…", ["trace", "the trace"], "Repeated index on one operand = diagonal; dropping it from the output sums it."),
    s("`torch.einsum('i,j->ij', a, b)` computes the…", ["outer product", "the outer product", "outer"], "No shared letters, nothing summed: every pair multiplied."),
    s("`torch.einsum('i,i->', a, b)` computes the…", ["dot product", "the dot product", "inner product", "dot"], "Shared letter i is multiplied pairwise, then summed (it's not in the output)."),
    k("In `torch.einsum('bij,bjk->bik', a, b)`, what happens to `j`?", "It's summed over, because it doesn't appear after ->",
      ["It's kept as a new dim", "It must be size 1", "It's broadcast"], "That's a batched matrix multiply; b appears in the output so it's a batch dim."),
    k("Why call `optimizer.zero_grad()` every step?", "backward() adds into .grad instead of overwriting it",
      ["It resets the learning rate", "It deletes the computation graph", "It's needed to move to the GPU"],
      "Accumulation is a feature: you can sum gradients over several mini-batches on purpose."),
    k("`model.parameters()` vs `model.state_dict()`?", "parameters() yields the trainable tensors; state_dict() maps names to all saved tensors (incl. buffers like batchnorm stats)",
      ["They're identical", "state_dict() only has gradients", "parameters() includes buffers too"],
      "Give the optimizer parameters(); save and load state_dict()."),
    k("`torch.cat` vs `torch.stack`?", "cat joins along an existing dim; stack adds a new dim", ["stack joins along an existing dim; cat adds a new one",
      "They're aliases", "cat only works on 1-D tensors"], "Stacking 3 tensors of (4, 5) on dim 0 gives (3, 4, 5); cat gives (12, 5)."),
    k("What does `dim=-1` mean?", "The last dimension", ["All dimensions", "No dimension (reduce everything)", "The first dimension"],
      "Negative dims count from the end, so code works for any number of leading batch dims."),
    k("What does a trailing underscore mean, as in `x.add_(1)`?", "It's in-place: it modifies x itself", ["It's private", "It returns a copy", "It runs on the GPU"],
      "In-place ops save memory but can break autograd if the old value was needed for backward."),
    k("Why wrap a tensor in `nn.Parameter` inside a `Module`?", "So it's registered: it shows up in parameters(), moves with .to(), and gets saved",
      ["To make it require no gradient", "To make it constant", "To put it on the GPU"], "A plain tensor attribute isn't trained (use register_buffer for non-trained state)."),
    k("What does `torch.no_grad()` do?", "Turns off graph building inside the block (no .grad, less memory)", ["Sets all gradients to zero",
      "Switches dropout off", "Freezes the optimizer"], "Use it for inference and for manual weight updates."),
    k("What does `keepdim=True` do in `x.sum(dim=1, keepdim=True)`?", "Keeps the summed dim as size 1 so the result broadcasts against x",
      ["Keeps the original values", "Sums but doesn't remove anything", "Keeps the gradient"], "e.g. x / x.sum(dim=1, keepdim=True) normalizes rows."),
    s(code_block("x = torch.arange(6).reshape(2, 3)") + "\n`x[1]` = ?", ["tensor([3, 4, 5])", "[3, 4, 5]", "3 4 5", "3, 4, 5"],
      "arange(6) is 0..5; reshaped row by row, so row 1 is 3, 4, 5."),
    s(code_block("x = torch.arange(6).reshape(2, 3)") + "\n`x[:, 1]` = ?", ["tensor([1, 4])", "[1, 4]", "1 4", "1, 4"], "Column 1 of [[0, 1, 2], [3, 4, 5]]."),
    s(code_block("x = torch.arange(6).reshape(2, 3)") + "\n`x.T.reshape(-1)` = ?", ["tensor([0, 3, 1, 4, 2, 5])", "[0, 3, 1, 4, 2, 5]", "0 3 1 4 2 5", "0, 3, 1, 4, 2, 5"],
      "x.T is [[0, 3], [1, 4], [2, 5]]; reshape reads it row by row (and has to copy, since x.T isn't contiguous)."),
    k("Which is the default layout for images in PyTorch?", "(N, C, H, W)", ["(N, H, W, C)", "(H, W, C)", "(C, N, H, W)"],
      "Channels first. Convert from NumPy/PIL's (H, W, C) with permute(2, 0, 1)."),
]


# ---------- mode entry point ----------

def pytorch_question():
    kind = random.choices(["shape", "grad", "bug", "write", "knowledge"], weights=[5, 1, 3, 3, 3])[0]
    if kind == "shape":
        return pick(SHAPES)
    if kind == "grad":
        return grad_question()
    if kind == "bug":
        return bug()
    if kind == "write":
        return pick(WRITE)
    return pick(KNOWLEDGE)


def pytorch_mode():
    ask_in_terminal(pytorch_question())
