"""In-depth PyTorch write questions: parameters, buffers, and whole custom layers (nn.Module subclasses).

Checked for the key pieces, like the other PyTorch write questions; the model answer is always shown after.
Every model answer was run against real PyTorch (shapes and gradients)."""
import random

from coding import pattern_code_question

PARAM = r"(nn|torch\.nn)\.Parameter \("
MODULE = r"\((nn|torch\.nn)\.Module\)"
SUPER = (r"super \( (\w+ , self )?\)\.__init__ \( \)", "super().__init__() first in __init__")


def write(task, requirements, model, why="", hint=None, forbid=()):
    return lambda: pattern_code_question(task, requirements, model, why, hint, forbid=forbid)


MODULES = [
    write("Inside an `nn.Module`'s `__init__`, add a learnable parameter `self.scale`: a vector of `dim` ones.",
          [(r"self\.scale = " + PARAM, "self.scale = nn.Parameter(...)"), (r"torch\.ones \( \(? ?dim", "torch.ones(dim)")],
          "self.scale = nn.Parameter(torch.ones(dim))",
          "Assigning an nn.Parameter to a module attribute registers it: it shows up in model.parameters(), so the optimizer "
          "trains it, and in state_dict(), so it's saved. A plain tensor attribute is neither.",
          "Wrap the tensor so the module knows it's trainable."),
    write("Inside `__init__`, add a learnable scalar `self.temperature` that starts at 1.0.",
          [(r"self\.temperature = " + PARAM, "nn.Parameter(...)"), (r"torch\.tensor \( 1(\.0?)? ?\)|torch\.ones \( (1|\(\)|\( \)) \)", "torch.tensor(1.0)")],
          "self.temperature = nn.Parameter(torch.tensor(1.0))",
          "A 0-d parameter works like any other; use it as logits / self.temperature. (torch.tensor(1) would be an int, and ints can't have gradients.)",
          forbid=[(r"torch\.tensor \( 1 \)", "torch.tensor(1) is an integer tensor; parameters need a float dtype (1.0)")]),
    write("Write `MyLinear(nn.Module)` from scratch (no `nn.Linear`): `__init__(self, in_features, out_features)` makes a "
          "weight `(out_features, in_features)` and a bias `(out_features,)` as parameters; `forward(self, x)` computes "
          "`x W^T + b`.",
          [(r"class MyLinear " + MODULE, "class MyLinear(nn.Module)"), SUPER,
           (r"self\.weight = " + PARAM, "self.weight = nn.Parameter(...)"), (r"self\.bias = " + PARAM, "self.bias = nn.Parameter(...)"),
           (r"out_features , in_features", "the weight shape (out_features, in_features)"),
           (r"def forward \( self , x \)", "def forward(self, x)"),
           ([r"x @ self\.weight\.(T|t \( \)|mT|transpose \( (0 , 1|1 , 0|-1 , -2|-2 , -1) \))", r"F\.linear \( x , self\.weight",
             r"torch\.matmul \( x , self\.weight\.", r"self\.weight @ x"], "x @ self.weight.T"),
           (r"\+ self\.bias|self\.bias \+|F\.linear \( x , self\.weight , self\.bias", "adding self.bias")],
          "class MyLinear(nn.Module):\n    def __init__(self, in_features, out_features):\n        super().__init__()\n"
          "        self.weight = nn.Parameter(torch.randn(out_features, in_features) / in_features ** 0.5)\n"
          "        self.bias = nn.Parameter(torch.zeros(out_features))\n\n    def forward(self, x):\n"
          "        return x @ self.weight.T + self.bias",
          "The weight is stored (out, in), like nn.Linear's, so forward uses its transpose. x can have any number of leading "
          "batch dims: @ works on the last one. Scaling the init by 1/sqrt(in_features) keeps activations from blowing up.",
          "Two nn.Parameters in __init__; a matmul plus bias in forward.",
          forbid=[(r"nn\.Linear \(", "the point is to build it without nn.Linear")]),
    write("Write `MyLayerNorm(nn.Module)` with `__init__(self, dim, eps=1e-5)`: learnable `gamma` (ones) and `beta` (zeros). "
          "`forward(self, x)` normalizes over the last dim to mean 0, variance 1, then scales by `gamma` and shifts by `beta`.",
          [(r"class MyLayerNorm " + MODULE, "class MyLayerNorm(nn.Module)"), SUPER,
           (r"self\.gamma = " + PARAM + r"torch\.ones", "gamma = nn.Parameter(torch.ones(dim))"),
           (r"self\.beta = " + PARAM + r"torch\.zeros", "beta = nn.Parameter(torch.zeros(dim))"),
           (r"\.mean \( (dim = )?-1 , keepdim = True \)", "the mean over the last dim, keepdim=True"),
           ([r"\.var \(.*keepdim = True", r"\.std \(.*keepdim = True", r"\*\* 2\)?\.mean \( (dim = )?-1 , keepdim = True",
             r"\.pow \( 2 \)\.mean \( (dim = )?-1 , keepdim = True"], "the variance over the last dim, keepdim=True"),
           (r"eps", "adding eps before the square root"), (r"sqrt|rsqrt|\*\* 0\.5|\.std \(", "a square root")],
          "class MyLayerNorm(nn.Module):\n    def __init__(self, dim, eps=1e-5):\n        super().__init__()\n"
          "        self.gamma = nn.Parameter(torch.ones(dim))\n        self.beta = nn.Parameter(torch.zeros(dim))\n        self.eps = eps\n\n"
          "    def forward(self, x):\n        mean = x.mean(dim=-1, keepdim=True)\n        var = x.var(dim=-1, keepdim=True, unbiased=False)\n"
          "        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta",
          "keepdim=True keeps the reduced dim as size 1 so (x - mean) broadcasts. LayerNorm uses the biased variance "
          "(unbiased=False); eps avoids dividing by zero.",
          "Reduce over dim=-1 with keepdim=True, so the stats broadcast back against x."),
    write("Write `Residual(nn.Module)`: `__init__(self, dim)` makes one `nn.Linear(dim, dim)`; `forward(self, x)` returns "
          "`x` plus `relu` of the layer applied to `x` (a skip connection).",
          [(r"class Residual " + MODULE, "class Residual(nn.Module)"), SUPER, (r"nn\.Linear \( dim , dim \)", "nn.Linear(dim, dim)"),
           (r"def forward \( self , x \)", "def forward(self, x)"), (r"relu", "a ReLU"),
           ([r"return x \+", r"\+ x\b"], "adding x back (the skip connection)")],
          "class Residual(nn.Module):\n    def __init__(self, dim):\n        super().__init__()\n        self.fc = nn.Linear(dim, dim)\n\n"
          "    def forward(self, x):\n        return x + torch.relu(self.fc(x))",
          "The skip path gives gradients a direct route backward, which is what lets very deep networks train. "
          "The block's output must have x's shape, hence Linear(dim, dim)."),
    write("In `__init__`, make `self.net`: an MLP from `in_dim` to `hidden` to `out_dim` with a ReLU in between, using `nn.Sequential`.",
          [(r"self\.net = (nn|torch\.nn)\.Sequential \(", "self.net = nn.Sequential(...)"), (r"nn\.Linear \( in_dim , hidden \)", "nn.Linear(in_dim, hidden)"),
           (r"nn\.(ReLU|GELU) \( \)", "nn.ReLU()"), (r"nn\.Linear \( hidden , out_dim \)", "nn.Linear(hidden, out_dim)")],
          "self.net = nn.Sequential(\n    nn.Linear(in_dim, hidden),\n    nn.ReLU(),\n    nn.Linear(hidden, out_dim),\n)",
          "Sequential calls its modules in order, so forward is just self.net(x). Use nn.ReLU() (a module) here, not torch.relu.",
          forbid=[(r"Sequential \([^)]*torch\.relu|F\.relu \)?,", "inside Sequential you need the module nn.ReLU(), not the function")]),
    write("In `__init__`, add `running_mean`: a `(dim,)` tensor of zeros that is NOT trained, but still moves with `.to(device)` "
          "and is saved in `state_dict()`.",
          [(r"self\.register_buffer \( ['\"]running_mean['\"] , torch\.zeros \( \(? ?dim", "self.register_buffer(\"running_mean\", torch.zeros(dim))")],
          'self.register_buffer("running_mean", torch.zeros(dim))',
          "Buffers are module state that isn't a parameter (BatchNorm's running stats are buffers). A plain attribute wouldn't "
          "move with .to() or be saved; an nn.Parameter would get trained.",
          forbid=[(PARAM, "an nn.Parameter would be trained by the optimizer")]),
    write("Write the `forward(self, x)` of a dropout layer by hand (`self.p` is the drop probability): in training, zero each "
          "element with probability `p` and scale the rest by `1 / (1 - p)`; in eval, return `x` unchanged.",
          [(r"def forward \( self , x \)", "def forward(self, x)"), (r"self\.training", "checking self.training"),
           ([r"torch\.rand_like \( x \)", r"torch\.rand \( x\.shape", r"torch\.rand \( \*x\.shape", r"torch\.bernoulli", r"\.bernoulli_ \("], "a random mask the shape of x"),
           ([r"/ \( 1 - self\.p \)", r"\* \( 1 / \( 1 - self\.p \) \)", r"/ \( 1\.0 - self\.p \)"], "scaling by 1 / (1 - p)")],
          "def forward(self, x):\n    if not self.training:\n        return x\n    keep = (torch.rand_like(x) > self.p).float()\n"
          "    return x * keep / (1 - self.p)",
          "Inverted dropout: scaling the kept values during training keeps the expected activation the same, so eval needs no change. "
          "model.train() / model.eval() set self.training on every submodule."),
    write("Write `SelfAttention(nn.Module)` (one head): `__init__(self, d)` makes linear layers `q`, `k`, `v` (each d -> d). "
          "`forward(self, x)` with `x` of shape `(B, T, d)` returns `softmax(Q K^T / sqrt(d)) V`, shape `(B, T, d)`.",
          [(r"class SelfAttention " + MODULE, "class SelfAttention(nn.Module)"), SUPER,
           (r"nn\.Linear \( d , d \)[\s\S]*nn\.Linear \( d , d \)[\s\S]*nn\.Linear \( d , d \)", "three nn.Linear(d, d) layers"),
           (r"def forward \( self , x \)", "def forward(self, x)"),
           ([r"\.transpose \( (-2 , -1|-1 , -2|1 , 2|2 , 1) \)", r"\.mT\b", r"einsum"], "transposing K's last two dims"),
           ([r"sqrt", r"\*\* 0\.5", r"\*\* -0\.5"], "scaling by sqrt(d)"),
           ([r"softmax \(.*(dim = )?-1", r"softmax \(.*(dim = )?2"], "softmax over the last dim"),
           ([r"@ ?(self\.)?v\b", r"matmul \(.*v", r"einsum", r"@ ?self\.v \( x \)"], "multiplying the weights by V")],
          "class SelfAttention(nn.Module):\n    def __init__(self, d):\n        super().__init__()\n"
          "        self.q = nn.Linear(d, d)\n        self.k = nn.Linear(d, d)\n        self.v = nn.Linear(d, d)\n\n"
          "    def forward(self, x):                                   # (B, T, d)\n"
          "        q, k, v = self.q(x), self.k(x), self.v(x)\n"
          "        scores = q @ k.transpose(-2, -1) / x.shape[-1] ** 0.5   # (B, T, T)\n"
          "        return torch.softmax(scores, dim=-1) @ v                # (B, T, d)",
          "Row i of scores says how much position i attends to each position j; softmax over the last dim makes each row sum to 1. "
          "Dividing by sqrt(d) keeps the dot products from saturating the softmax. (F.scaled_dot_product_attention does all of this.)",
          "scores = q @ k.transpose(-2, -1) has shape (B, T, T)."),
    write("`scores` has shape `(B, T, T)`. Make it causal: set every entry where key position j > query position i to -inf "
          "(so softmax gives it 0 weight).",
          [([r"torch\.triu \(.*diagonal = 1", r"torch\.tril \(", r"triu \(.*, 1 \)"], "a triangular mask (torch.triu(..., diagonal=1))"),
           ([r"masked_fill(_)? \(", r"\[ ?~?mask ?\] = ", r"torch\.where \("], "masked_fill(mask, ...)"),
           ([r"float \( ['\"]-inf['\"] \)", r"-float \( ['\"]inf['\"] \)", r"-torch\.inf", r"-math\.inf", r"float\(['\"]-inf"], "-inf")],
          "T = scores.shape[-1]\nmask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=scores.device), diagonal=1)\n"
          "scores = scores.masked_fill(mask, float(\"-inf\"))",
          "triu with diagonal=1 is True strictly above the diagonal (j > i): the future. The (T, T) mask broadcasts over B. "
          "Use -inf, not 0: softmax of 0 still gives weight."),
    write("`self.fc = nn.Linear(256, 128)` already exists. Initialize its weight with Xavier (Glorot) uniform and its bias with zeros.",
          [(r"nn\.init\.xavier_uniform_ \( self\.fc\.weight", "nn.init.xavier_uniform_(self.fc.weight)"),
           ([r"nn\.init\.zeros_ \( self\.fc\.bias", r"nn\.init\.constant_ \( self\.fc\.bias , 0", r"self\.fc\.bias\.(data\.)?zero_ \( \)"], "nn.init.zeros_(self.fc.bias)")],
          "nn.init.xavier_uniform_(self.fc.weight)\nnn.init.zeros_(self.fc.bias)",
          "The trailing _ means in-place: these overwrite the existing parameters (inside torch.no_grad(), so it isn't tracked)."),
    write("Write `Stack(nn.Module)`: `__init__(self, dim, n)` holds `n` separate `nn.Linear(dim, dim)` layers; `forward(self, x)` "
          "applies each one followed by ReLU, in order.",
          [(r"class Stack " + MODULE, "class Stack(nn.Module)"), SUPER,
           (r"nn\.ModuleList \(", "nn.ModuleList (a plain list hides the layers from PyTorch)"),
           (r"for \w+ in range \( n \)", "making n layers"), (r"for \w+ in self\.\w+ ?:", "looping over the layers in forward"), (r"relu", "ReLU")],
          "class Stack(nn.Module):\n    def __init__(self, dim, n):\n        super().__init__()\n"
          "        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n)])\n\n    def forward(self, x):\n"
          "        for layer in self.layers:\n            x = torch.relu(layer(x))\n        return x",
          "ModuleList registers each layer, so their weights are in parameters() and move with .to(). "
          "[nn.Linear(dim, dim)] * n would be the SAME layer n times (shared weights)."),
    write("Write `BagOfWords(nn.Module)`: `__init__(self, vocab_size, dim)` makes an embedding table; `forward(self, tokens)` takes "
          "token ids `(B, T)` and returns the average embedding per example, `(B, dim)`.",
          [(r"class BagOfWords " + MODULE, "class BagOfWords(nn.Module)"), SUPER,
           (r"nn\.Embedding \( vocab_size , dim \)", "nn.Embedding(vocab_size, dim)"),
           (r"def forward \( self , tokens \)", "def forward(self, tokens)"),
           (r"\.mean \( (dim = )?1 \)|\.mean \( 1 \)|\.mean \( (dim = )?-2 \)|\.sum \( (dim = )?1 \) / ", "averaging over T (dim=1)")],
          "class BagOfWords(nn.Module):\n    def __init__(self, vocab_size, dim):\n        super().__init__()\n"
          "        self.emb = nn.Embedding(vocab_size, dim)\n\n    def forward(self, tokens):      # (B, T) ints\n"
          "        return self.emb(tokens).mean(dim=1)   # (B, T, dim) -> (B, dim)",
          "nn.Embedding is a lookup table: integer ids in, rows of a learnable (vocab_size, dim) matrix out."),
    write("Write `TokenEmbedding(nn.Module)`: `__init__(self, vocab_size, dim)` creates an embedding table; "
          "`forward(self, token_ids)` takes integer ids of shape `(B, T)` and returns their embeddings, shape `(B, T, dim)`.",
          [(r"class TokenEmbedding " + MODULE, "class TokenEmbedding(nn.Module)"), SUPER,
           (r"nn\.Embedding \( vocab_size , dim \)", "nn.Embedding(vocab_size, dim)"),
           (r"def forward \( self , token_ids \)", "def forward(self, token_ids)"),
           (r"self\.embedding \( token_ids \)|self\.emb \( token_ids \)", "looking up each token id in the embedding table")],
          "class TokenEmbedding(nn.Module):\n    def __init__(self, vocab_size, dim):\n        super().__init__()\n"
          "        self.embedding = nn.Embedding(vocab_size, dim)\n\n    def forward(self, token_ids):\n"
          "        return self.embedding(token_ids)",
          "The input contains integer ids, not one-hot vectors. Embedding replaces the last id dimension with `dim`, "
          "so `(B, T)` becomes `(B, T, dim)`."),
    write("Write `TokenPositionEmbedding(nn.Module)`: `__init__(self, vocab_size, max_len, dim)` creates separate "
          "token and position embedding tables. `forward(self, token_ids)` adds the matching position embedding to "
          "each token embedding. Input `(B, T)` returns `(B, T, dim)`; assume `T <= max_len`.",
          [(r"class TokenPositionEmbedding " + MODULE, "class TokenPositionEmbedding(nn.Module)"), SUPER,
           (r"self\.token_embedding = nn\.Embedding \( vocab_size , dim \)", "token embedding table"),
           (r"self\.position_embedding = nn\.Embedding \( max_len , dim \)", "position embedding table"),
           (r"def forward \( self , token_ids \)", "def forward(self, token_ids)"),
           (r"torch\.arange \(", "integer positions 0 through T - 1"),
           (r"self\.token_embedding \( token_ids \)", "token lookup"),
           (r"self\.position_embedding \(", "position lookup"),
           ([r"\+ self\.position_embedding", r"self\.position_embedding \([^\n]*\) \+"], "adding token and position vectors")],
          "class TokenPositionEmbedding(nn.Module):\n"
          "    def __init__(self, vocab_size, max_len, dim):\n        super().__init__()\n"
          "        self.token_embedding = nn.Embedding(vocab_size, dim)\n"
          "        self.position_embedding = nn.Embedding(max_len, dim)\n\n"
          "    def forward(self, token_ids):\n        T = token_ids.shape[1]\n"
          "        positions = torch.arange(T, device=token_ids.device)\n"
          "        return self.token_embedding(token_ids) + self.position_embedding(positions)",
          "The token lookup has shape `(B, T, dim)`. Position ids have shape `(T,)`, so their `(T, dim)` "
          "embeddings broadcast across the batch when added."),
    write("In `__init__`, make `self.block`: `Conv2d` from 3 to 16 channels (3x3 kernel, same spatial size), then `BatchNorm2d`, then ReLU, "
          "with `nn.Sequential`.",
          [(r"nn\.Sequential \(", "nn.Sequential"), (r"nn\.Conv2d \( 3 , 16 , (kernel_size = )?3", "nn.Conv2d(3, 16, kernel_size=3, ...)"),
           ([r"padding = 1", r"padding = ['\"]same['\"]", r"3 , 1 , 1 \)"], "padding=1 (keeps H and W)"),
           (r"nn\.BatchNorm2d \( 16 \)", "nn.BatchNorm2d(16)"), (r"nn\.ReLU \(", "nn.ReLU()")],
          "self.block = nn.Sequential(\n    nn.Conv2d(3, 16, kernel_size=3, padding=1),\n    nn.BatchNorm2d(16),\n    nn.ReLU(),\n)",
          "A 3x3 kernel with padding 1 keeps H and W. BatchNorm2d takes the channel count. "
          "(Conv2d(..., bias=False) is common before BatchNorm, since BN's shift makes the conv bias redundant.)"),
    write("Write a training step for `model` (after computing `loss`) that clips the gradient norm to 1.0 before the optimizer update.",
          [(r"\.zero_grad \( \)", "optimizer.zero_grad()"), (r"loss\.backward \( \)", "loss.backward()"),
           (r"clip_grad_norm_ \( model\.parameters \( \) , (max_norm = )?1(\.0)? ?\)", "clip_grad_norm_(model.parameters(), 1.0)"),
           (r"\.step \( \)", "optimizer.step()")],
          "optimizer.zero_grad()\nloss.backward()\ntorch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\noptimizer.step()",
          "Clipping has to happen after backward() (so the gradients exist) and before step() (so the update uses the clipped ones).",
          forbid=[(r"clip_grad_norm_[\s\S]*loss\.backward", "clipping before backward() clips nothing (the gradients aren't computed yet)"),
                  (r"\.step \( \)[\s\S]*clip_grad_norm_", "clipping after step() is too late: the update already used the raw gradients")]),
    write("Write a custom autograd function `Square(torch.autograd.Function)`: `forward` returns `x * x` and saves what backward needs; "
          "`backward` returns the gradient with respect to `x`.",
          [(r"class Square \( torch\.autograd\.Function \)", "class Square(torch.autograd.Function)"),
           (r"@staticmethod[\s\S]*@staticmethod", "@staticmethod on both methods"),
           (r"def forward \( ctx , \w+ \)", "def forward(ctx, x)"), (r"ctx\.save_for_backward \(", "ctx.save_for_backward(x)"),
           (r"def backward \( ctx , \w+ \)", "def backward(ctx, grad_output)"), (r"ctx\.saved_tensors", "ctx.saved_tensors"),
           (r"2 \* \w+ \* \w+|\w+ \* 2 \* \w+|\w+ \* \w+ \* 2|2 \* \w+ \* \w+|\* \( 2 \* \w+ \)|\* 2", "grad_output * 2 * x (the chain rule)")],
          "class Square(torch.autograd.Function):\n    @staticmethod\n    def forward(ctx, x):\n        ctx.save_for_backward(x)\n"
          "        return x * x\n\n    @staticmethod\n    def backward(ctx, grad_output):\n        (x,) = ctx.saved_tensors\n"
          "        return grad_output * 2 * x\n\n# use it: y = Square.apply(x)",
          "backward gets dLoss/dOutput and returns dLoss/dInput: the chain rule, grad_output * d(x^2)/dx. "
          "Call it with Square.apply(x), not Square()(x).",
          "What's the derivative of x^2, and what does the chain rule multiply it by?"),
    write("Write `RMSELoss(nn.Module)` whose `forward(self, pred, target)` returns the root mean squared error (a scalar).",
          [(r"class RMSELoss " + MODULE, "class RMSELoss(nn.Module)"), (r"def forward \( self , pred , target \)", "def forward(self, pred, target)"),
           ([r"sqrt", r"\*\* 0\.5"], "a square root"),
           ([r"mse_loss \( pred , target \)", r"MSELoss", r"\( pred - target \) \*\* 2\)?\.mean", r"\.pow \( 2 \)\.mean", r"torch\.mean \(.*\*\* 2"], "the mean of squared errors")],
          "class RMSELoss(nn.Module):\n    def forward(self, pred, target):\n        return torch.sqrt(F.mse_loss(pred, target))",
          "A module with no parameters doesn't need __init__. (Add a small eps inside the sqrt if the error can be exactly 0: "
          "sqrt's gradient at 0 is infinite.)"),
    write("Make an Adam optimizer that trains only `model.head` (the rest of `model` stays as is), with learning rate 1e-3.",
          [(r"(torch\.)?optim\.Adam \( model\.head\.parameters \( \)", "Adam(model.head.parameters(), ...)"),
           (r"lr = (1e-3|0\.001)", "lr=1e-3")],
          "optimizer = torch.optim.Adam(model.head.parameters(), lr=1e-3)",
          "The optimizer only updates what you give it. (To also skip computing the other gradients, set requires_grad=False on them.)"),
    write("Make one AdamW optimizer with two parameter groups: `model.backbone` at lr 1e-5 and `model.head` at lr 1e-3.",
          [(r"(torch\.)?optim\.AdamW \( \[", "AdamW([...groups...])"),
           (r"['\"]params['\"] : model\.backbone\.parameters \( \)", "{\"params\": model.backbone.parameters(), ...}"),
           (r"['\"]params['\"] : model\.head\.parameters \( \)", "{\"params\": model.head.parameters(), ...}"),
           (r"['\"]lr['\"] : (1e-5|0\.00001)", "lr 1e-5 for the backbone"), (r"['\"]lr['\"] : (1e-3|0\.001)", "lr 1e-3 for the head")],
          "optimizer = torch.optim.AdamW([\n    {\"params\": model.backbone.parameters(), \"lr\": 1e-5},\n"
          "    {\"params\": model.head.parameters(), \"lr\": 1e-3},\n])",
          "Each group is a dict; keys you leave out (like weight_decay) fall back to the optimizer's defaults. "
          "Common when fine-tuning: small lr for pretrained layers, bigger for the new head."),
    write("Write `PositionalEmbedding(nn.Module)`: `__init__(self, max_len, dim)` makes a learnable `(1, max_len, dim)` table of zeros; "
          "`forward(self, x)` with `x` of shape `(B, T, dim)` (T <= max_len) adds the first `T` positions to `x`.",
          [(r"class PositionalEmbedding " + MODULE, "class PositionalEmbedding(nn.Module)"), SUPER,
           (PARAM + r"torch\.zeros \( \(? ?1 , max_len , dim", "nn.Parameter(torch.zeros(1, max_len, dim))"),
           (r"def forward \( self , x \)", "def forward(self, x)"),
           ([r"\[ ?: ?, ?: ?(x\.shape\[1\]|x\.size \( 1 \)|T) ?\]", r"\[ ?: ?, ?: ?x\.shape \[ 1 \] ?\]"], "slicing the first T positions: [:, :T]"),
           (r"x \+|\+ x\b", "adding to x")],
          "class PositionalEmbedding(nn.Module):\n    def __init__(self, max_len, dim):\n        super().__init__()\n"
          "        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))\n\n    def forward(self, x):   # (B, T, dim)\n"
          "        T = x.shape[1]\n        return x + self.pos[:, :T]",
          "The leading 1 broadcasts over the batch; slicing [:, :T] handles sequences shorter than max_len."),
]


def module_question():
    return random.choice(MODULES)()
