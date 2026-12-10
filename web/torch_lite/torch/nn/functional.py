"""torch.nn.functional for the browser stand-in."""
import builtins
import math

import numpy as np

import torch
from torch import Tensor, _arr, _as, _make, _wrap


def _pair(value, n=2):
    if isinstance(value, (tuple, list)):
        return tuple(value)
    return (value,) * n


# ---------------------------------------------------------------- activations

def relu(input, inplace=False):  # noqa: A002
    return input.relu()


def relu6(input, inplace=False):  # noqa: A002
    return input.clamp(0, 6)


def leaky_relu(input, negative_slope=0.01, inplace=False):  # noqa: A002
    return torch.where(input > 0, input, input * negative_slope)


def elu(input, alpha=1.0, inplace=False):  # noqa: A002
    return torch.where(input > 0, input, alpha * (input.exp() - 1))


def gelu(input, approximate="none"):  # noqa: A002
    if approximate == "tanh":
        return 0.5 * input * (1 + (math.sqrt(2 / math.pi) * (input + 0.044715 * input ** 3)).tanh())
    return 0.5 * input * (1 + (input / math.sqrt(2)).erf())


def silu(input, inplace=False):  # noqa: A002
    return input * input.sigmoid()


def mish(input, inplace=False):  # noqa: A002
    return input * softplus(input).tanh()


def softplus(input, beta=1.0, threshold=20.0):  # noqa: A002
    """log(1 + exp(beta x)) / beta, computed stably; its gradient is sigmoid(beta x) (0.5 at x = 0)."""
    x = input._a * beta
    out = np.where(x > threshold, input._a, (np.maximum(x, 0) + np.log1p(np.exp(-np.abs(x)))) / beta)
    slope = np.where(x > threshold, 1.0, 1 / (1 + np.exp(-x))).astype(input._a.dtype)
    return _make(out.astype(input._a.dtype), (input,), lambda g: [g * slope], "Softplus")


def sigmoid(input):  # noqa: A002
    return input.sigmoid()


def tanh(input):  # noqa: A002
    return input.tanh()


def hardtanh(input, min_val=-1.0, max_val=1.0, inplace=False):  # noqa: A002
    return input.clamp(min_val, max_val)


def softmax(input, dim=None, dtype=None):  # noqa: A002
    if dim is None:
        dim = 0 if input.dim() in (0, 1, 3) else 1
    return input.softmax(dim)


def log_softmax(input, dim=None, dtype=None):  # noqa: A002
    if dim is None:
        dim = 0 if input.dim() in (0, 1, 3) else 1
    return input.log_softmax(dim)


def softmin(input, dim=None):  # noqa: A002
    return softmax(-input, dim)


def glu(input, dim=-1):  # noqa: A002
    a, b = input.chunk(2, dim)
    return a * b.sigmoid()


def dropout(input, p=0.5, training=True, inplace=False):  # noqa: A002
    if not 0 <= p <= 1:
        raise ValueError(f"dropout probability has to be between 0 and 1, but got {p}")
    if not training or p == 0:
        return input
    if p == 1:
        return input * 0
    keep = (torch._gen(None).random(input.shape) >= p).astype(input._a.dtype) / (1 - p)
    return input * _wrap(keep)


# ---------------------------------------------------------------- layers as functions

def linear(input, weight, bias=None):  # noqa: A002
    if input.shape[-1] != weight.shape[-1]:
        rows = int(np.prod(input.shape[:-1]))
        raise RuntimeError(f"mat1 and mat2 shapes cannot be multiplied ({rows}x{input.shape[-1]} and "
                           f"{weight.shape[-1]}x{weight.shape[0]})")
    out = input.matmul(weight.t())
    return out + bias if bias is not None else out


def bilinear(input1, input2, weight, bias=None):
    out = torch.einsum("...i,oij,...j->...o", input1, weight, input2)
    return out + bias if bias is not None else out


def _patches(x, kernel, stride, dilation):
    """(N, C, H, W) -> (N, C, kh, kw, oh, ow): every kernel position's view of the input."""
    n, c, h, w = x.shape
    (kh, kw), (sh, sw), (dh, dw) = kernel, stride, dilation
    oh = (h - dh * (kh - 1) - 1) // sh + 1
    ow = (w - dw * (kw - 1) - 1) // sw + 1
    if oh <= 0 or ow <= 0:
        raise RuntimeError(f"Calculated output size: ({max(oh, 0)}x{max(ow, 0)}). Output size is too small "
                           f"(input {h}x{w} is smaller than the kernel {kh}x{kw} after padding)")
    out = np.empty((n, c, kh, kw, oh, ow), dtype=x.dtype)
    for i in range(kh):
        for j in range(kw):
            out[:, :, i, j] = x[:, :, i * dh: i * dh + sh * (oh - 1) + 1: sh, j * dw: j * dw + sw * (ow - 1) + 1: sw]
    return out


def _unpatch(g, shape, kernel, stride, dilation):
    """The reverse of _patches for gradients: add each kernel position's piece back where it came from."""
    z = np.zeros(shape, dtype=g.dtype)
    (kh, kw), (sh, sw), (dh, dw) = kernel, stride, dilation
    oh, ow = g.shape[-2:]
    for i in range(kh):
        for j in range(kw):
            z[:, :, i * dh: i * dh + sh * (oh - 1) + 1: sh, j * dw: j * dw + sw * (ow - 1) + 1: sw] += g[:, :, i, j]
    return z


def _padding(padding, kernel, dilation, stride):
    if padding == "valid":
        return ((0, 0), (0, 0))
    if padding == "same":
        if any(s != 1 for s in stride):
            raise RuntimeError("padding='same' is not supported for strided convolutions")
        out = []
        for k, d in zip(kernel, dilation):
            total = d * (k - 1)
            out.append((total // 2, total - total // 2))
        return tuple(out)
    ph, pw = _pair(padding)
    return ((ph, ph), (pw, pw))


def _batched(input, dims, name):  # noqa: A002
    if input.dim() == dims - 1:
        return input.unsqueeze(0), True
    if input.dim() != dims:
        shape = list(input.shape)
        raise RuntimeError(f"Expected {dims - 1}D (unbatched) or {dims}D (batched) input to {name}, but got input of "
                           f"size: {shape}")
    return input, False


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):  # noqa: A002
    x, unbatched = _batched(input, 4, "conv2d")
    stride, dilation = _pair(stride), _pair(dilation)
    out_channels, per_group, kh, kw = weight.shape
    if x.shape[1] != per_group * groups:
        raise RuntimeError(f"Given groups={groups}, weight of size {list(weight.shape)}, expected input{list(x.shape)} "
                           f"to have {per_group * groups} channels, but got {x.shape[1]} channels instead")
    pads = _padding(padding, (kh, kw), dilation, stride)
    xp = np.pad(x._a, ((0, 0), (0, 0)) + pads)
    patches = _patches(xp, (kh, kw), stride, dilation)  # N, C, kh, kw, oh, ow
    n, _, _, _, oh, ow = patches.shape
    og = out_channels // groups
    P = patches.reshape(n, groups, per_group, kh, kw, oh, ow)
    W = weight._a.reshape(groups, og, per_group, kh, kw)
    out = np.einsum("ngcijhw,gocij->ngohw", P, W, optimize=True).reshape(n, out_channels, oh, ow)

    def backward(g):
        G = g.reshape(n, groups, og, oh, ow)
        gW = np.einsum("ngohw,ngcijhw->gocij", G, P, optimize=True).reshape(weight.shape)
        gP = np.einsum("ngohw,gocij->ngcijhw", G, W, optimize=True).reshape(patches.shape)
        gx = _unpatch(gP, xp.shape, (kh, kw), stride, dilation)
        gx = gx[:, :, pads[0][0]: gx.shape[2] - pads[0][1], pads[1][0]: gx.shape[3] - pads[1][1]]
        return [gx, gW]
    result = _make(out.astype(x._a.dtype), (x, weight), backward, "Convolution")
    if bias is not None:
        result = result + bias.reshape(1, -1, 1, 1)
    return result.squeeze(0) if unbatched else result


def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):  # noqa: A002
    x, unbatched = _batched(input, 3, "conv1d")
    pad = padding if isinstance(padding, str) else (0, _pair(padding, 1)[0])
    out = conv2d(x.unsqueeze(2), weight.unsqueeze(2), bias, (1, _pair(stride, 1)[0]), pad,
                 (1, _pair(dilation, 1)[0]), groups).squeeze(2)
    return out.squeeze(0) if unbatched else out


def conv_transpose2d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):  # noqa: A002
    """Transposed convolution = the gradient of a convolution with respect to its input."""
    x, unbatched = _batched(input, 4, "conv_transpose2d")
    if groups != 1:
        raise NotImplementedError("conv_transpose2d with groups isn't in the browser stand-in")
    (sh, sw), (ph, pw), (oph, opw), (dh, dw) = _pair(stride), _pair(padding), _pair(output_padding), _pair(dilation)
    n, cin, h, w = x.shape
    _, cout, kh, kw = weight.shape
    H = (h - 1) * sh - 2 * ph + dh * (kh - 1) + oph + 1
    W_ = (w - 1) * sw - 2 * pw + dw * (kw - 1) + opw + 1
    full = (n, cout, H + 2 * ph, W_ + 2 * pw)

    def forward(xa, wa):
        gP = np.einsum("nihw,iokl->noklhw", xa, wa, optimize=True)
        z = _unpatch(gP, full, (kh, kw), (sh, sw), (dh, dw))
        return z[:, :, ph: ph + H, pw: pw + W_]
    out = forward(x._a, weight._a)

    def backward(g):
        gp = np.pad(g, ((0, 0), (0, 0), (ph, full[2] - H - ph), (pw, full[3] - W_ - pw)))
        P = _patches(gp, (kh, kw), (sh, sw), (dh, dw))[..., :h, :w]
        return [np.einsum("noklhw,iokl->nihw", P, weight._a, optimize=True),
                np.einsum("noklhw,nihw->iokl", P, x._a, optimize=True)]
    result = _make(out.astype(x._a.dtype), (x, weight), backward, "ConvolutionBackward")
    if bias is not None:
        result = result + bias.reshape(1, -1, 1, 1)
    return result.squeeze(0) if unbatched else result


def _pool(input, kernel_size, stride, padding, dilation, kind, name, ceil_mode=False, count_include_pad=True):  # noqa: A002
    x, unbatched = _batched(input, 4, name)
    kernel = _pair(kernel_size)
    stride = _pair(stride) if stride not in (None, []) else kernel
    dilation = _pair(dilation)
    ph, pw = _pair(padding)
    fill = -np.inf if kind == "max" else 0
    xp = np.pad(x._a, ((0, 0), (0, 0), (ph, ph), (pw, pw)), constant_values=fill)
    patches = _patches(xp, kernel, stride, dilation)
    shape = xp.shape
    if kind == "max":
        out = patches.max(axis=(2, 3))
        flat = patches.reshape(patches.shape[:2] + (-1,) + patches.shape[4:])
        first = flat.argmax(axis=2)
        mask = np.zeros_like(flat, dtype=bool)
        np.put_along_axis(mask, first[:, :, None], True, axis=2)
        mask = mask.reshape(patches.shape)

        def backward(g):
            gx = _unpatch(mask * g[:, :, None, None], shape, kernel, stride, dilation)
            return [gx[:, :, ph: shape[2] - ph, pw: shape[3] - pw]]
    else:
        count = kernel[0] * kernel[1]
        out = patches.sum(axis=(2, 3)) / count

        def backward(g):
            spread = np.broadcast_to(g[:, :, None, None] / count, patches.shape)
            gx = _unpatch(np.ascontiguousarray(spread), shape, kernel, stride, dilation)
            return [gx[:, :, ph: shape[2] - ph, pw: shape[3] - pw]]
    result = _make(out.astype(x._a.dtype), (x,), backward, "MaxPool2DWithIndices" if kind == "max" else "AvgPool2D")
    return result.squeeze(0) if unbatched else result


def max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):  # noqa: A002
    return _pool(input, kernel_size, stride, padding, dilation, "max", "max_pool2d")


def avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True,  # noqa: A002
               divisor_override=None):
    return _pool(input, kernel_size, stride, padding, 1, "avg", "avg_pool2d")


def max_pool1d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False):  # noqa: A002
    stride = kernel_size if stride is None else stride
    return max_pool2d(input.unsqueeze(-2), (1, _pair(kernel_size, 1)[0]), (1, _pair(stride, 1)[0]),
                      (0, _pair(padding, 1)[0]), (1, _pair(dilation, 1)[0])).squeeze(-2)


def avg_pool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True):  # noqa: A002
    stride = kernel_size if stride is None else stride
    return avg_pool2d(input.unsqueeze(-2), (1, _pair(kernel_size, 1)[0]), (1, _pair(stride, 1)[0]),
                      (0, _pair(padding, 1)[0])).squeeze(-2)


def _adaptive(input, output_size, reduce, dims):  # noqa: A002
    sizes = _pair(output_size, dims)
    sizes = tuple(input.shape[-dims + i] if s is None else s for i, s in enumerate(sizes))
    x = input
    for axis, out_size in zip(range(-dims, 0), sizes):
        n = x.shape[axis]
        pieces = []
        for i in range(out_size):
            start, end = (i * n) // out_size, -(-((i + 1) * n) // out_size)
            pieces.append(reduce(x.narrow(axis, start, end - start), axis))
        x = torch.stack(pieces, axis)
    return x


def adaptive_avg_pool2d(input, output_size):  # noqa: A002
    return _adaptive(input, output_size, lambda t, d: t.mean(d), 2)


def adaptive_max_pool2d(input, output_size, return_indices=False):  # noqa: A002
    return _adaptive(input, output_size, lambda t, d: t.amax(d), 2)


def adaptive_avg_pool1d(input, output_size):  # noqa: A002
    return _adaptive(input, output_size, lambda t, d: t.mean(d), 1)


def adaptive_max_pool1d(input, output_size, return_indices=False):  # noqa: A002
    return _adaptive(input, output_size, lambda t, d: t.amax(d), 1)


def pad(input, pad, mode="constant", value=None):  # noqa: A002
    if len(pad) % 2:
        raise RuntimeError("Padding length must be divisible by 2")
    widths = [(0, 0)] * input.dim()
    for i in range(len(pad) // 2):
        widths[input.dim() - 1 - i] = (pad[2 * i], pad[2 * i + 1])
    if any(a < 0 or b < 0 for a, b in widths):
        raise NotImplementedError("negative padding isn't in the browser stand-in")
    if mode == "constant":
        out = np.pad(input._a, widths, constant_values=0 if value is None else value)
    else:
        if input.requires_grad:
            raise NotImplementedError(f"pad mode '{mode}' with gradients isn't in the browser stand-in")
        out = np.pad(input._a, widths, mode={"reflect": "reflect", "replicate": "edge", "circular": "wrap"}[mode])
    key = tuple(slice(a, a + n) for (a, _), n in zip(widths, input.shape))
    return _make(out, (input,), lambda g: [g[key]], "ConstantPadNd")


def embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False,  # noqa: A002
              sparse=False):
    idx = _arr(input)
    if idx.dtype.kind not in "iu":
        raise RuntimeError("Expected tensor for argument #1 'indices' to have one of the following scalar types: "
                           f"Long, Int; but got {_as(input).type()} instead (while checking arguments for embedding)")
    if idx.size and (idx.max() >= weight.shape[0] or idx.min() < 0):
        raise IndexError("index out of range in self")
    if padding_idx is None:
        return weight[_as(input)]

    def backward(g):  # the padding row never learns
        z = np.zeros(weight.shape, dtype=g.dtype)
        np.add.at(z, idx, g)
        z[padding_idx] = 0
        return [z]
    return _make(weight._a[idx], (weight,), backward, "Embedding")


def one_hot(tensor, num_classes=-1):
    a = _arr(tensor)
    if a.dtype.kind not in "iu":
        raise RuntimeError("one_hot is only applicable to index tensor of type LongTensor.")
    if num_classes == -1:
        num_classes = int(a.max()) + 1
    if a.size and (a.max() >= num_classes or a.min() < 0):
        raise RuntimeError("Class values must be smaller than num_classes.")
    return _wrap(np.eye(num_classes, dtype=np.int64)[a])


def normalize(input, p=2.0, dim=1, eps=1e-12):  # noqa: A002
    return input / input.norm(p, dim, keepdim=True).clamp_min(eps)


def cosine_similarity(x1, x2, dim=1, eps=1e-8):
    return torch.cosine_similarity(x1, x2, dim, eps)


def pairwise_distance(x1, x2, p=2.0, eps=1e-6, keepdim=False):
    return (x1 - x2 + eps).norm(p, dim=-1, keepdim=keepdim)


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):  # noqa: A002
    shape = tuple(normalized_shape) if isinstance(normalized_shape, (tuple, list)) else (normalized_shape,)
    if tuple(input.shape[-len(shape):]) != shape:
        raise RuntimeError(f"Given normalized_shape={list(shape)}, expected input with shape [*, "
                           f"{', '.join(map(str, shape))}], but got input of size{list(input.shape)}")
    dims = tuple(range(-len(shape), 0))
    mean = input.mean(dims, keepdim=True)
    var = input.var(dims, unbiased=False, keepdim=True)
    out = (input - mean) / (var + eps).sqrt()
    if weight is not None:
        out = out * weight
    if bias is not None:
        out = out + bias
    return out


def rms_norm(input, normalized_shape, weight=None, eps=None):  # noqa: A002
    shape = tuple(normalized_shape) if isinstance(normalized_shape, (tuple, list)) else (normalized_shape,)
    dims = tuple(range(-len(shape), 0))
    eps = torch.finfo(input.dtype).eps if eps is None else eps
    out = input / ((input * input).mean(dims, keepdim=True) + eps).sqrt()
    return out * weight if weight is not None else out


def group_norm(input, num_groups, weight=None, bias=None, eps=1e-5):  # noqa: A002
    n, c = input.shape[:2]
    x = input.reshape(n, num_groups, -1)
    x = (x - x.mean(-1, keepdim=True)) / (x.var(-1, unbiased=False, keepdim=True) + eps).sqrt()
    x = x.reshape(input.shape)
    view = (1, c) + (1,) * (input.dim() - 2)
    if weight is not None:
        x = x * weight.reshape(view)
    if bias is not None:
        x = x + bias.reshape(view)
    return x


def batch_norm(input, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1,  # noqa: A002
               eps=1e-5):
    dims = (0,) + tuple(range(2, input.dim()))
    view = (1, input.shape[1]) + (1,) * (input.dim() - 2)
    if training:
        count = input.numel() // input.shape[1]
        if count <= 1:
            raise ValueError(f"Expected more than 1 value per channel when training, got input size "
                             f"{input.shape}")
        mean = input.mean(dims, keepdim=True)
        var = input.var(dims, unbiased=False, keepdim=True)
        if running_mean is not None:
            with torch.no_grad():
                running_mean.mul_(1 - momentum).add_(mean.reshape(-1) * momentum)
                running_var.mul_(1 - momentum).add_(var.reshape(-1) * (momentum * count / (count - 1)))
    else:
        mean, var = running_mean.reshape(view), running_var.reshape(view)
    out = (input - mean) / (var + eps).sqrt()
    if weight is not None:
        out = out * weight.reshape(view)
    if bias is not None:
        out = out + bias.reshape(view)
    return out


def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None,
                                 enable_gqa=False):
    scale = 1 / math.sqrt(query.shape[-1]) if scale is None else scale
    scores = query.matmul(key.transpose(-2, -1)) * scale
    if is_causal:
        L, S = query.shape[-2], key.shape[-2]
        scores = scores.masked_fill(~torch.ones(L, S, dtype=torch.bool).tril(), float("-inf"))
    if attn_mask is not None:
        if attn_mask.dtype is torch.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        else:
            scores = scores + attn_mask
    weights = scores.softmax(-1)
    if dropout_p:
        weights = dropout(weights, dropout_p)
    return weights.matmul(value)


def interpolate(input, size=None, scale_factor=None, mode="nearest", align_corners=None):  # noqa: A002
    if mode != "nearest":
        raise NotImplementedError(f"interpolate mode '{mode}' isn't in the browser stand-in (only 'nearest')")
    spatial = input.shape[2:]
    if size is None:
        factors = _pair(scale_factor, len(spatial))
        size = tuple(int(n * f) for n, f in zip(spatial, factors))
    size = _pair(size, len(spatial))
    x = input
    for axis, (n, m) in enumerate(zip(spatial, size)):
        idx = np.floor(np.arange(m) * n / m).astype(np.int64)
        x = x.index_select(axis + 2, _wrap(idx))
    return x


def unfold(input, kernel_size, dilation=1, padding=0, stride=1):  # noqa: A002
    kernel, dilation, stride = _pair(kernel_size), _pair(dilation), _pair(stride)
    ph, pw = _pair(padding)
    xp = pad(input, (pw, pw, ph, ph))
    shape = xp.shape
    patches = _patches(xp._a, kernel, stride, dilation)
    n, c, kh, kw, oh, ow = patches.shape

    def backward(g):
        return [_unpatch(g.reshape(patches.shape), shape, kernel, stride, dilation)]
    return _make(patches.reshape(n, c * kh * kw, oh * ow), (xp,), backward, "Im2Col")


def pixel_shuffle(input, upscale_factor):  # noqa: A002
    n, c, h, w = input.shape
    r = upscale_factor
    return input.reshape(n, c // (r * r), r, r, h, w).permute(0, 1, 4, 2, 5, 3).reshape(n, c // (r * r), h * r, w * r)


# ---------------------------------------------------------------- losses

def _reduce(loss, reduction):
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"{reduction} is not a valid value for reduction")


def _same_shape(input, target, name):  # noqa: A002
    if tuple(input.shape) != tuple(target.shape):
        import warnings
        warnings.warn(f"Using a target size ({target.shape}) that is different to the input size ({input.shape}). "
                      "This will likely lead to incorrect results due to broadcasting. Please ensure they have the "
                      "same size.")


def mse_loss(input, target, size_average=None, reduce=None, reduction="mean"):  # noqa: A002
    _same_shape(input, target, "mse_loss")
    diff = input - target
    return _reduce(diff * diff, reduction)


def l1_loss(input, target, size_average=None, reduce=None, reduction="mean"):  # noqa: A002
    _same_shape(input, target, "l1_loss")
    return _reduce((input - target).abs(), reduction)


def smooth_l1_loss(input, target, size_average=None, reduce=None, reduction="mean", beta=1.0):  # noqa: A002
    diff = (input - target).abs()
    return _reduce(torch.where(diff < beta, 0.5 * diff * diff / beta, diff - 0.5 * beta), reduction)


def huber_loss(input, target, reduction="mean", delta=1.0):  # noqa: A002
    diff = (input - target).abs()
    return _reduce(torch.where(diff < delta, 0.5 * diff * diff, delta * (diff - 0.5 * delta)), reduction)


def nll_loss(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean"):  # noqa: A002
    return _class_loss(input, target, weight, ignore_index, reduction, 0.0, log_probs=True)


def cross_entropy(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None,  # noqa: A002
                  reduction="mean", label_smoothing=0.0):
    target = _as(target)
    if target.is_floating_point():  # class probabilities
        if tuple(target.shape) != tuple(input.shape):
            raise RuntimeError(f"Expected target size {list(input.shape)}, got {list(target.shape)}")
        dim = 0 if input.dim() == 1 else 1
        logp = input.log_softmax(dim)
        if label_smoothing:
            target = target * (1 - label_smoothing) + label_smoothing / input.shape[dim]
        if weight is not None:
            logp = logp * weight.reshape((-1,) + (1,) * (input.dim() - dim - 1))
        loss = -(target * logp).sum(dim)
        return _reduce(loss, reduction) if reduction != "mean" else loss.sum() / (loss.numel() or 1)
    return _class_loss(input, target, weight, ignore_index, reduction, label_smoothing, log_probs=False)


def _class_loss(input, target, weight, ignore_index, reduction, label_smoothing, log_probs):  # noqa: A002
    target = _as(target)
    if target.dtype not in (torch.int64, torch.int32, torch.uint8, torch.int16, torch.int8):
        raise RuntimeError(f"expected scalar type Long but found {str(target.dtype).replace('torch.', '').title()}")
    if input.dim() == 1:  # one unbatched sample
        input, target = input.unsqueeze(0), target.reshape(1)
    if input.dim() > 2:  # (N, C, d1, ...) -> (N * d1 * ..., C)
        c = input.shape[1]
        if tuple(target.shape) != (input.shape[0],) + tuple(input.shape[2:]):
            raise RuntimeError(f"Expected target size {[input.shape[0]] + list(input.shape[2:])}, got "
                               f"{list(target.shape)}")
        out_shape = target.shape
        input = input.movedim(1, -1).reshape(-1, c)
        target = target.reshape(-1)
    else:
        out_shape = target.shape
    n, c = input.shape
    if target.dim() != 1 or target.shape[0] != n:
        raise ValueError(f"Expected input batch_size ({n}) to match target batch_size ({target.numel()}).")
    t = target._a.astype(np.int64)
    valid = t != ignore_index
    bad = t[valid & ((t < 0) | (t >= c))]
    if bad.size:
        raise IndexError(f"Target {bad[0]} is out of bounds.")
    safe = np.where(valid, t, 0)
    logp = input if log_probs else input.log_softmax(1)
    picked = logp[_wrap(np.arange(n)), _wrap(safe)]
    w = weight._a[safe] if weight is not None else np.ones(n, dtype=input._a.dtype)
    w = _wrap((w * valid).astype(input._a.dtype))
    loss = -picked * w
    if label_smoothing:
        smooth = -(logp * (weight.reshape(1, -1) if weight is not None else 1)).mean(1) * _wrap(valid.astype(
            input._a.dtype))
        loss = (1 - label_smoothing) * loss + label_smoothing * smooth
    if reduction == "mean":
        return loss.sum() / w.sum()
    if reduction == "none":
        return loss.reshape(out_shape)
    return _reduce(loss, reduction)


def binary_cross_entropy(input, target, weight=None, size_average=None, reduce=None, reduction="mean"):  # noqa: A002
    if tuple(input.shape) != tuple(target.shape):
        raise ValueError(f"Using a target size ({target.shape}) that is different to the input size ({input.shape}) "
                         "is deprecated. Please ensure they have the same size.")
    if (input._a < 0).any() or (input._a > 1).any():
        raise RuntimeError("all elements of input should be between 0 and 1 (did you mean "
                           "binary_cross_entropy_with_logits?)")
    loss = -(target * input.log().clamp_min(-100) + (1 - target) * (1 - input).log().clamp_min(-100))
    if weight is not None:
        loss = loss * weight
    return _reduce(loss, reduction)


def binary_cross_entropy_with_logits(input, target, weight=None, size_average=None, reduce=None,  # noqa: A002
                                     reduction="mean", pos_weight=None):
    if tuple(input.shape) != tuple(target.shape):
        raise ValueError(f"Target size ({target.shape}) must be the same as input size ({input.shape})")
    log_sig = -softplus(-input)  # log(sigmoid(x))
    log_one_minus = -softplus(input)  # log(1 - sigmoid(x))
    if pos_weight is not None:
        loss = -(pos_weight * target * log_sig + (1 - target) * log_one_minus)
    else:
        loss = -(target * log_sig + (1 - target) * log_one_minus)
    if weight is not None:
        loss = loss * weight
    return _reduce(loss, reduction)


def kl_div(input, target, size_average=None, reduce=None, reduction="mean", log_target=False):  # noqa: A002
    loss = (target.exp() * (target - input)) if log_target else \
        torch.where(target > 0, target * (target.clamp_min(1e-38).log() - input), target * 0)
    if reduction == "batchmean":
        return loss.sum() / input.shape[0]
    return _reduce(loss, reduction)


def cosine_embedding_loss(input1, input2, target, margin=0.0, reduction="mean"):
    cos = cosine_similarity(input1, input2, dim=-1)
    return _reduce(torch.where(target > 0, 1 - cos, (cos - margin).clamp_min(0)), reduction)


def triplet_margin_loss(anchor, positive, negative, margin=1.0, p=2.0, eps=1e-6, swap=False, reduction="mean"):
    d_pos = pairwise_distance(anchor, positive, p, eps)
    d_neg = pairwise_distance(anchor, negative, p, eps)
    return _reduce((d_pos - d_neg + margin).clamp_min(0), reduction)


del builtins, Tensor
