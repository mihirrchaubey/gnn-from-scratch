import numpy as np

from .graph import degrees, laplacian


def safe_power(d, p):
    out = np.zeros_like(d, dtype=np.float64)
    nonzero = d > 0
    out[nonzero] = d[nonzero] ** p
    return out


def add_self_loops(A):
    return A + np.eye(A.shape[0])


def row_normalize(A):
    return safe_power(degrees(A), -1.0)[:, None] * A


def symmetric_normalize(A):
    s = safe_power(degrees(A), -0.5)
    return s[:, None] * A * s[None, :]


def gcn_normalize(A):
    return symmetric_normalize(add_self_loops(A))


def normalized_laplacian(A):
    s = safe_power(degrees(A), -0.5)
    return s[:, None] * laplacian(A) * s[None, :]
