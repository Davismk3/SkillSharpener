"""Model answers for the PyTorch write-code questions, with a comment explaining every line.

coding.annotate() matches these to the questions by their code (comments ignored), so the code lines here must
stay identical to the model answers in pytorch_questions.py and pytorch_modules.py."""

ANNOTATED = [
    # ---------- pytorch_questions.py ----------
    r"""
# torch.zeros(3, 4) makes a 3-row, 4-column tensor filled with 0.0
# (float32 by default); device="cuda" allocates it directly in GPU memory,
# which avoids building it on the CPU and copying it over afterwards
x = torch.zeros(3, 4, device="cuda")
""",
    r"""
# transpose(1, 2) swaps dims 1 and 2: (B, T, D) -> (B, D, T); it returns a
# view (no data is copied, only the strides change), so the result is
# usually non-contiguous; -2, -1 names the last two dims for any rank
y = x.transpose(1, 2)   # or x.transpose(-2, -1), or x.mT
""",
    r"""
# unsqueeze(0) inserts a new dimension of size 1 at position 0:
# (3, 224, 224) -> (1, 3, 224, 224), a "batch" of one image; it's a view,
# so no data is copied (img[None] does the same thing)
batch = img.unsqueeze(0)   # or img[None]
""",
    r"""
# inside this block autograd records nothing: no graph is built, so it
# uses less memory and runs faster, and outputs have requires_grad=False
with torch.no_grad():
    # the forward pass; nothing here can be backpropagated through
    out = model(x)
""",
    r"""
# gradients add up (+=) in each parameter's .grad across backward() calls,
# so clear last step's gradients first
optimizer.zero_grad()
# backpropagate: compute d(loss)/d(parameter) for every parameter that
# requires grad, and store it in that parameter's .grad
loss.backward()
# update every parameter using its .grad (for SGD: p -= lr * p.grad)
optimizer.step()
""",
    r"""
# torch.cuda.is_available() is True when PyTorch can see an NVIDIA GPU;
# the conditional expression picks the device name string
device = "cuda" if torch.cuda.is_available() else "cpu"
# .to(device) moves every parameter and buffer of the model to that device
# (for a module it's in place and also returns the model)
model = model.to(device)
""",
    r"""
# k.transpose(-2, -1) turns k from (B, T, D) into (B, D, T); q @ that is a
# batched matmul (B, T, D) @ (B, D, T) -> (B, T, T): entry [b, i, j] is the
# dot product of query i and key j; dividing by sqrt(D) keeps the scores'
# scale from growing with D, so the later softmax doesn't saturate
scores = q @ k.transpose(-2, -1) / math.sqrt(D)
""",
    r"""
# model.parameters() yields every parameter tensor; keep the ones with
# requires_grad (the trainable ones); p.numel() is its number of elements
# (product of its shape); sum() adds them all up
n = sum(p.numel() for p in model.parameters() if p.requires_grad)
""",
    r"""
# state_dict() is an ordered dict: parameter/buffer name -> tensor;
# torch.save serializes it (with pickle) to the file "model.pt"
torch.save(model.state_dict(), "model.pt")
# torch.load reads the dict back; load_state_dict copies each saved tensor
# into the parameter of the same name (the model must have the same layout)
model.load_state_dict(torch.load("model.pt"))
""",
    r"""
# nn.Linear(in_features, out_features): a fully connected layer computing
# y = x @ W.T + b, with a learnable weight W of shape (10, 128) and bias b
# of shape (10,); it maps the last dim from 128 to 10
fc = nn.Linear(128, 10)
# calling the module runs its forward: x (..., 128) -> out (..., 10)
out = fc(x)
""",
    r"""
# einsum labels each dim with a letter: a is 'bnm', b is 'bmp'; letters
# that appear in the output 'bnp' are kept, and m, which doesn't, is summed
# over: c[b, n, p] = sum over m of a[b, n, m] * b[b, m, p]
c = torch.einsum('bnm,bmp->bnp', a, b)
""",
    r"""
# argmax(dim=1) returns, for each row (example), the index of its largest
# logit, i.e. the predicted class; the class dim is removed: (B, C) -> (B,)
pred = logits.argmax(dim=1)
""",
    r"""
# .detach() gives a tensor that shares the data but isn't part of the
# autograd graph (NumPy can't track gradients); .cpu() copies it from the
# GPU into CPU memory (NumPy can only see CPU memory); .numpy() wraps that
# CPU memory as a NumPy array without copying
arr = x.detach().cpu().numpy()
""",
    r"""
# DataLoader(dataset, batch_size, shuffle) wraps a Dataset: iterating it
# yields batches of 32 samples stacked into tensors; shuffle=True reorders
# the samples randomly at the start of every epoch
loader = DataLoader(dataset, batch_size=32, shuffle=True)
""",
    r"""
# F.one_hot(y, num_classes) turns integer class indexes (B,) into a (B, 10)
# tensor with a 1 in each row at that row's class and 0 elsewhere; y must
# be an integer (long) tensor, and the result is also integer typed
y_onehot = F.one_hot(y, num_classes=10)   # import torch.nn.functional as F
""",
    r"""
# seeds PyTorch's random number generators (CPU and all GPUs) so random
# tensors, weight initialization, dropout, shuffling, ... repeat exactly
# from run to run (fully deterministic GPU results need more settings)
torch.manual_seed(0)
""",
    r"""
# torch.randn(2, 3): a (2, 3) tensor of samples from the standard normal
# distribution (mean 0, standard deviation 1)
a = torch.randn(2, 3)
# torch.rand(2, 3): a (2, 3) tensor of samples uniform on [0, 1)
b = torch.rand(2, 3)
""",
    r"""
# F.normalize divides each vector along dim=1 (each row) by its L2 norm,
# so every row gets length 1; it adds a tiny eps so a zero row doesn't
# cause a division by zero
x = F.normalize(x, dim=1)
# the manual version: norm(dim=1, keepdim=True) has shape (B, 1), which
# broadcasts against (B, D); without keepdim it would be (B,) and fail
# or: x / x.norm(dim=1, keepdim=True)
""",
    r"""
# model.parameters() yields every parameter tensor of every submodule
for p in model.parameters():
    # autograd stops computing gradients for p, so the optimizer leaves it
    # alone (its .grad stays None)
    p.requires_grad = False
# the one-line version: requires_grad_ sets it on every parameter in place
# or: model.requires_grad_(False)
""",
    r"""
# topk(3, dim=1) finds the 3 largest entries of each row, sorted largest
# first, and returns two (N, 3) tensors: the values and their column indexes
values, indices = x.topk(3, dim=1)
""",

    # ---------- pytorch_modules.py ----------
    r"""
# torch.ones(dim) makes a vector of dim ones (so the scale starts as
# "multiply by 1", changing nothing); wrapping it in nn.Parameter marks it
# trainable, and assigning it to self registers it with the module: it
# appears in parameters() and state_dict(), and moves with .to(device)
self.scale = nn.Parameter(torch.ones(dim))
""",
    r"""
# torch.tensor(1.0) is a 0-d float tensor holding 1.0 (a float, because only
# float tensors can have gradients); nn.Parameter makes it a learnable
# scalar registered with the module, like any other weight
self.temperature = nn.Parameter(torch.tensor(1.0))
""",
    r"""
# a custom layer: subclass nn.Module so PyTorch can track its parameters
class MyLinear(nn.Module):
    # the constructor: in_features -> out_features
    def __init__(self, in_features, out_features):
        # nn.Module's own setup must run before any parameter is assigned
        super().__init__()
        # the weight, stored (out, in) like nn.Linear's; randn draws from
        # N(0, 1) and dividing by sqrt(in_features) keeps outputs ~unit size
        self.weight = nn.Parameter(torch.randn(out_features, in_features) / in_features ** 0.5)
        # one bias per output feature, starting at 0
        self.bias = nn.Parameter(torch.zeros(out_features))

    # forward runs when you call the module: layer(x)
    def forward(self, x):
        # (..., in) @ (in, out) -> (..., out), plus a bias that broadcasts
        # over every leading (batch) dim
        return x @ self.weight.T + self.bias
""",
    r"""
# LayerNorm by hand: normalize each feature vector, then scale and shift
class MyLayerNorm(nn.Module):
    # dim: size of the last dimension; eps: guards against dividing by 0
    def __init__(self, dim, eps=1e-5):
        # set up nn.Module before assigning parameters
        super().__init__()
        # learnable per-feature scale, starting at 1 (no change)
        self.gamma = nn.Parameter(torch.ones(dim))
        # learnable per-feature shift, starting at 0 (no change)
        self.beta = nn.Parameter(torch.zeros(dim))
        # a plain float, not a parameter: it isn't trained
        self.eps = eps

    # x: (..., dim)
    def forward(self, x):
        # mean over the last dim; keepdim=True keeps it as size 1,
        # (..., 1), so it broadcasts back against x
        mean = x.mean(dim=-1, keepdim=True)
        # variance over the last dim; unbiased=False divides by N, not
        # N - 1, which is what LayerNorm uses
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        # center, divide by the standard deviation (eps keeps the sqrt
        # away from 0), then apply the learned scale and shift
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta
""",
    r"""
# a residual (skip-connection) block
class Residual(nn.Module):
    # dim: the feature size, kept the same in and out
    def __init__(self, dim):
        # set up nn.Module first
        super().__init__()
        # nn.Linear(in_features, out_features): a learnable affine map
        # (weight (dim, dim) plus bias (dim,)); in == out so the output
        # has x's shape and can be added to it
        self.fc = nn.Linear(dim, dim)

    # x: (..., dim)
    def forward(self, x):
        # the layer learns only a correction, added to the untouched input;
        # the skip path gives gradients a direct route back through deep nets
        return x + torch.relu(self.fc(x))
""",
    r"""
# nn.Sequential holds modules and calls them in order: self.net(x) runs
# x through each one, feeding every output into the next
self.net = nn.Sequential(
    # Linear(in_features, out_features): in_dim features -> hidden features
    nn.Linear(in_dim, hidden),
    # ReLU module: max(0, x) elementwise, the non-linearity between layers
    # (without it, two Linear layers would collapse into one)
    nn.ReLU(),
    # Linear(in_features, out_features): hidden features -> out_dim outputs
    nn.Linear(hidden, out_dim),
)
""",
    r"""
# register_buffer(name, tensor) stores module state that is NOT trained:
# it isn't in parameters() (the optimizer ignores it) but it is in
# state_dict() (saved and loaded) and moves with .to(device); this one is a
# (dim,) vector of zeros, reachable as self.running_mean
self.register_buffer("running_mean", torch.zeros(dim))
""",
    r"""
# dropout's forward pass, written by hand; self.p is the drop probability
def forward(self, x):
    # self.training is True after model.train(), False after model.eval()
    if not self.training:
        # at evaluation time dropout does nothing
        return x
    # rand_like(x): uniform [0, 1) noise with x's shape, device and dtype;
    # > self.p is True with probability 1 - p (keep); .float() makes it 0/1
    keep = (torch.rand_like(x) > self.p).float()
    # zero the dropped elements and scale up the kept ones by 1 / (1 - p),
    # so the expected value of each element is unchanged
    return x * keep / (1 - self.p)
""",
    r"""
# single-head self-attention
class SelfAttention(nn.Module):
    # d: the model (feature) dimension
    def __init__(self, d):
        # set up nn.Module first
        super().__init__()
        # Linear(in_features=d, out_features=d) projecting x to queries
        self.q = nn.Linear(d, d)
        # Linear(d, d) projecting x to keys
        self.k = nn.Linear(d, d)
        # Linear(d, d) projecting x to values
        self.v = nn.Linear(d, d)

    # x: (batch B, sequence length T, features d)
    def forward(self, x):                                   # (B, T, d)
        # three different learned views of the same input, each (B, T, d)
        q, k, v = self.q(x), self.k(x), self.v(x)
        # how much each position i attends to each position j: query·key
        # dot products, (B, T, d) @ (B, d, T) -> (B, T, T), scaled by sqrt(d)
        scores = q @ k.transpose(-2, -1) / x.shape[-1] ** 0.5   # (B, T, T)
        # softmax over the last dim turns each row into weights summing to
        # 1; (B, T, T) @ (B, T, d) mixes the values with those weights
        return torch.softmax(scores, dim=-1) @ v                # (B, T, d)
""",
    r"""
# T: the sequence length (scores is (B, T, T): queries x keys)
T = scores.shape[-1]
# torch.ones(T, T, dtype=bool) is all True; triu(..., diagonal=1) keeps only
# the part strictly above the main diagonal: True where key j > query i,
# i.e. the future positions; device= puts the mask where scores lives
mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=scores.device), diagonal=1)
# masked_fill writes -inf wherever mask is True (the (T, T) mask broadcasts
# over the batch dim); softmax turns -inf into exactly 0 weight
scores = scores.masked_fill(mask, float("-inf"))
""",
    r"""
# Xavier/Glorot uniform: fills the weight in place (trailing _) with values
# from U(-a, a), a = sqrt(6 / (fan_in + fan_out)) = sqrt(6 / (256 + 128)),
# which keeps the activation variance about the same from layer to layer
nn.init.xavier_uniform_(self.fc.weight)
# sets every bias entry to 0, in place
nn.init.zeros_(self.fc.bias)
""",
    r"""
# n stacked Linear layers, each followed by ReLU
class Stack(nn.Module):
    # dim: feature size; n: how many layers
    def __init__(self, dim, n):
        # set up nn.Module first
        super().__init__()
        # ModuleList is a list that registers each module it holds, so all
        # n layers' weights are in parameters() and move with .to(); the
        # comprehension builds n separate Linear(dim, dim) layers
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(n)])

    # x: (..., dim)
    def forward(self, x):
        # apply the layers in order
        for layer in self.layers:
            # each layer, then the ReLU non-linearity
            x = torch.relu(layer(x))
        # same shape as the input
        return x
""",
    r"""
# average the embeddings of the tokens in each example
class BagOfWords(nn.Module):
    # vocab_size: how many different token ids; dim: embedding size
    def __init__(self, vocab_size, dim):
        # set up nn.Module first
        super().__init__()
        # nn.Embedding(num_embeddings, embedding_dim): a learnable lookup
        # table with vocab_size rows of length dim; token id i -> row i
        self.emb = nn.Embedding(vocab_size, dim)

    # tokens: (B, T) integer ids
    def forward(self, tokens):      # (B, T) ints
        # look up every id -> (B, T, dim), then average over the T tokens
        # (dim=1), giving one vector per example
        return self.emb(tokens).mean(dim=1)   # (B, T, dim) -> (B, dim)
""",
    r"""
# nn.Sequential runs the three modules in order: conv -> batchnorm -> relu
self.block = nn.Sequential(
    # nn.Conv2d(in_channels, out_channels, kernel_size, stride=1, padding=0)
    # is a 2-D convolution layer: it slides out_channels learnable filters
    # over the image; each filter covers all in_channels and a
    # kernel_size x kernel_size patch, and its dot product with the patch
    # (plus a bias) becomes one output pixel of that filter's channel.
    # input (N, C_in, H, W) -> output (N, C_out, H_out, W_out).
    #   in_channels=3   : channels of the input (3 = an RGB image)
    #   out_channels=16 : number of filters = channels of the output
    #   kernel_size=3   : each filter looks at a 3x3 neighborhood
    #   padding=1       : one row/column of zeros around the border, so
    #                     H_out = (H + 2*padding - kernel_size) / stride + 1
    #                     = H (the size is unchanged, "same" padding)
    #   stride (default 1): the filter moves one pixel at a time
    # weight shape (16, 3, 3, 3), bias shape (16,)
    nn.Conv2d(3, 16, kernel_size=3, padding=1),
    # nn.BatchNorm2d(num_features): normalizes each of the 16 channels to
    # mean 0, variance 1 over the batch and spatial positions, then applies
    # a learnable per-channel scale and shift; num_features must equal the
    # conv's out_channels (16); it keeps running stats for eval mode
    nn.BatchNorm2d(16),
    # nn.ReLU(): max(0, x) elementwise, the non-linearity
    nn.ReLU(),
)
""",
    r"""
# clear the gradients left over from the previous step
optimizer.zero_grad()
# compute fresh gradients for every trainable parameter
loss.backward()
# if the total L2 norm of all gradients (as one long vector) is above 1.0,
# scale them all down so it equals 1.0; this stops one huge gradient from
# wrecking training; it must come after backward() and before step()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
# update the parameters with the (possibly clipped) gradients
optimizer.step()
""",
    r"""
# a custom autograd op: you write the forward and its derivative yourself
class Square(torch.autograd.Function):
    # Function methods are static: state goes through ctx, not self
    @staticmethod
    # ctx is a context object for passing things from forward to backward
    def forward(ctx, x):
        # keep x: the derivative of x^2 needs it
        ctx.save_for_backward(x)
        # the actual computation
        return x * x

    # static again
    @staticmethod
    # grad_output is d(loss)/d(output), handed in by autograd
    def backward(ctx, grad_output):
        # get back what forward saved (a tuple, so unpack its one item)
        (x,) = ctx.saved_tensors
        # chain rule: d(loss)/dx = d(loss)/d(out) * d(x^2)/dx = grad * 2x
        return grad_output * 2 * x

# call it through .apply, never Square()(x)
# use it: y = Square.apply(x)
""",
    r"""
# a loss written as a module (no parameters, so no __init__ is needed)
class RMSELoss(nn.Module):
    # pred and target have the same shape
    def forward(self, pred, target):
        # F.mse_loss averages (pred - target)^2 over every element; the
        # square root turns that into RMSE, back in the original units
        return torch.sqrt(F.mse_loss(pred, target))
""",
    r"""
# torch.optim.Adam(params, lr): Adam updates only the tensors it's given;
# passing model.head.parameters() means the rest of the model never
# changes; lr=1e-3 is the learning rate (step size)
optimizer = torch.optim.Adam(model.head.parameters(), lr=1e-3)
""",
    r"""
# AdamW takes a list of parameter groups, each a dict with its own settings;
# keys a group leaves out (weight_decay, betas, ...) use AdamW's defaults
optimizer = torch.optim.AdamW([
    # group 1: the (pretrained) backbone, trained gently at lr 1e-5
    {"params": model.backbone.parameters(), "lr": 1e-5},
    # group 2: the new head, trained faster at lr 1e-3
    {"params": model.head.parameters(), "lr": 1e-3},
])
""",
    r"""
# a learned embedding for each position in the sequence
class PositionalEmbedding(nn.Module):
    # max_len: the longest sequence supported; dim: feature size
    def __init__(self, max_len, dim):
        # set up nn.Module first
        super().__init__()
        # one learnable vector per position, starting at zero; the leading 1
        # lets it broadcast over the batch dimension
        self.pos = nn.Parameter(torch.zeros(1, max_len, dim))

    # x: (B, T, dim) with T <= max_len
    def forward(self, x):   # (B, T, dim)
        # the actual sequence length of this batch
        T = x.shape[1]
        # take the first T position vectors, (1, T, dim), and add them;
        # they broadcast over B
        return x + self.pos[:, :T]
""",
]

# ---------- pytorch_questions.py: concept questions ----------
ANNOTATED += [
    r"""
# x.shape is a torch.Size, a subclass of tuple, so it unpacks like one:
# the four dims (batch, channels, height, width) land in four names
N, C, H, W = x.shape
""",
    r"""
# reshape returns a view when the memory layout allows it and copies when
# it doesn't; y isn't contiguous (it's a transpose), so y.view(-1) would
# raise an error, but reshape copies; -1 means "work this size out"
flat = y.reshape(-1)
""",
    r"""
# transpose(1, 2) swaps dims 1 and 2 by swapping strides (no data moves,
# so it's not contiguous); .contiguous() copies the data into the new
# order, after which .view(...) works
y = x.transpose(1, 2).contiguous()
""",
    r"""
# target_out.detach() is the same values cut off from the autograd graph,
# so backward() sends gradients into out only; F.mse_loss averages the
# squared differences
loss = F.mse_loss(out, target_out.detach())
""",
    r"""
# .item() converts a one-element tensor to a plain Python float; storing
# the tensor would keep its autograd graph (and GPU memory) alive
history.append(loss.item())
""",
    r"""
# evaluation mode: dropout stops dropping, batchnorm uses its running stats
model.eval()
# separately, stop autograd building a graph (faster, less memory)
with torch.no_grad():
    # the forward pass in inference mode
    out = model(x)
# back to training behavior for the next training step
model.train()
""",
    r"""
# F.cross_entropy takes raw logits (B, C) and integer class indexes (B,);
# it applies log-softmax itself and averages the negative log-likelihood
# of the right class over the batch
loss = F.cross_entropy(logits, y)
""",
    r"""
# expand(B, -1) makes a (B, D) view of v without copying: the size-1 dim
# gets stride 0, so every row reads the same memory; -1 keeps D as is
# (v.repeat(B, 1) would copy the data B times)
big = v.expand(B, -1)
""",
    r"""
# transpose(-2, -1) swaps the last two dims of every matrix: (B, M, N);
# @ multiplies batch by batch: (B, M, N) @ (B, N, M) -> (B, M, M)
g = x.transpose(-2, -1) @ x   # or x.mT @ x
""",
    r"""
# 'bd,bd->b': both inputs share labels b and d; b is kept in the output and
# d isn't, so d is summed over: dots[b] = sum over d of a[b, d] * b[b, d]
dots = torch.einsum('bd,bd->b', a, b)
""",
    r"""
# divide by 4 so the 4 accumulated gradients add up to their average
loss = loss_fn(model(x), y) / 4
# backward() ADDS into each .grad, so gradients pile up across batches
loss.backward()
# i counts from 0, so batches 3, 7, 11, ... finish a group of 4
if (i + 1) % 4 == 0:
    # update the weights with the accumulated gradient
    optimizer.step()
    # start the next group from zero
    optimizer.zero_grad()
""",
    r"""
# state_dict() has every parameter AND buffer (e.g. batchnorm running
# stats) by name; load_state_dict copies each into the tensor with the
# same name in ema_model
ema_model.load_state_dict(model.state_dict())
""",
    r"""
# stack adds a NEW dim at position 1 and lays the T tensors along it:
# T x (B, D) -> (B, T, D); all inputs must have the same shape
out = torch.stack(xs, dim=1)
""",
    r"""
# cat joins along an EXISTING dim (dim=1, the features): (B, D1) and
# (B, D2) -> (B, D1 + D2); every other dim must match
c = torch.cat([a, b], dim=1)
""",
    r"""
# softmax over dim=-1 (always the last dim, whatever the rank): exponentiate
# and divide by the sum, so each slice along that dim sums to 1
probs = torch.softmax(scores, dim=-1)
""",
    r"""
# the trailing underscore means in-place: clamp_ overwrites x's own
# memory, setting values below 0 to 0 and above 1 to 1
x.clamp_(0, 1)
""",
    r"""
# a (3,) tensor of zeros that autograd tracks: it's a leaf (created
# directly, not computed from other tensors), so backward() fills w.grad
w = torch.zeros(3, requires_grad=True)
""",
    r"""
# the update itself must not be recorded in the graph
with torch.no_grad():
    # in-place SGD step: change w's own memory (w = w - ... would make a new
    # tensor that's no longer the leaf being trained)
    w -= lr * w.grad
# reset the gradient so the next backward() doesn't add to this one
w.grad.zero_()
""",
    r"""
# x.sum(dim=1, keepdim=True) is each row's total with shape (B, 1); it
# broadcasts across the D columns, so every row is divided by its own sum
x = x / x.sum(dim=1, keepdim=True)
""",
    r"""
# permute(2, 0, 1) reorders the dims (H, W, C) -> (C, H, W), channels
# first as PyTorch layers expect; unsqueeze(0) adds the batch dim in front:
# (1, C, H, W)
batch = img.permute(2, 0, 1).unsqueeze(0)
""",
]
