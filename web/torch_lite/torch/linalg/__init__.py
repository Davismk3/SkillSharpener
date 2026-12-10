"""torch.linalg for the browser stand-in."""
import numpy as np

import torch
from torch import _make, _wrap


def cross(input, other, dim=-1):  # noqa: A002
    return torch.cross(input, other, dim)


def vector_norm(x, ord=2, dim=None, keepdim=False, dtype=None):  # noqa: A002
    if ord in (2, 2.0):
        return (x * x).sum(dim, keepdim).sqrt()
    if ord == float("inf"):
        return x.abs().amax(dim if dim is not None else (), keepdim)
    if ord == 0:
        return (x != 0).float().sum(dim, keepdim)
    return (x.abs() ** ord).sum(dim, keepdim) ** (1 / ord)


def norm(x, ord=None, dim=None, keepdim=False, dtype=None):  # noqa: A002
    """Vector norms (and the Frobenius norm of a matrix, the default)."""
    if ord == "nuc" or (ord not in (None, "fro") and x.dim() == 2 and dim is None):
        raise NotImplementedError(f"linalg.norm with ord={ord!r} on a matrix isn't in the browser stand-in")
    return vector_norm(x, 2 if ord in (None, "fro") else ord, dim, keepdim)


def matrix_norm(x, ord="fro", dim=(-2, -1), keepdim=False):
    if ord != "fro":
        raise NotImplementedError(f"matrix_norm with ord={ord!r} isn't in the browser stand-in")
    return vector_norm(x, 2, dim, keepdim)


def inv(A):
    out = np.linalg.inv(A._a)
    return _make(out, (A,), lambda g: [-np.swapaxes(out, -1, -2) @ g @ np.swapaxes(out, -1, -2)], "LinalgInv")


def det(A):
    out = np.linalg.det(A._a)
    return _make(out.astype(A._a.dtype), (A,), lambda g: [(g * out)[..., None, None] *
                                                          np.swapaxes(np.linalg.inv(A._a), -1, -2)], "LinalgDet")


def solve(A, B):
    return inv(A).matmul(B)


def eigh(A, UPLO="L"):  # noqa: N803
    w, v = np.linalg.eigh(A._a)
    return _wrap(w), _wrap(v)


def svd(A, full_matrices=True):
    u, s, vh = np.linalg.svd(A._a, full_matrices=full_matrices)
    return _wrap(u), _wrap(s), _wrap(vh)


def qr(A, mode="reduced"):
    q, r = np.linalg.qr(A._a, mode=mode)
    return _wrap(q), _wrap(r)


def matrix_rank(A):
    return _wrap(np.asarray(np.linalg.matrix_rank(A._a), dtype=np.int64))
