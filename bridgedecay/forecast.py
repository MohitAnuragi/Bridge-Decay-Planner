import numpy as np


def forecast(model, dist0, age0, lt, T, U=None):
    """Propagate (B, S) distributions T years. U = optional maintenance matrix (S, S)."""
    dist, out = dist0.copy(), []
    for y in range(T):
        P = model.step_matrices(np.asarray(age0, float) + y, lt)
        dist = np.einsum("bs,bst->bt", dist, P)
        if U is not None:
            dist = dist @ U
        out.append(dist.copy())
    return out
