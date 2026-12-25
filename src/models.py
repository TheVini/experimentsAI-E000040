import numpy as np

UNITS = 300


def _sparse(rng, units, density):
    return rng.random((units, units)) < density


def reservoir_features(u, hp, kind, seed, units=UNITS):
    """Leaky reservoirs with 300 units and density 0.1. Returns the (T, units) states.
    tanh / relu : x <- (1-a) x + a f(Win u + W x), W uniform(-1,1) rescaled to spectral radius rho.
    maxplus     : x <- (1-a) x + a max( max_j (W_ij + x_j), (Win u)_i ), W_ij = -wscale * uniform(0,1) on the 10% present edges and -inf elsewhere
                  (a max-plus matrix with non-positive entries is non-expansive, so states stay bounded; the input enters linearly and is combined by max)."""
    rng = np.random.default_rng(seed)
    T, din = u.shape
    a = hp["leak"]
    Win = rng.uniform(-1, 1, (units, din)) * hp["in_scale"]
    mask = _sparse(rng, units, 0.1)
    x = np.zeros(units)
    out = np.zeros((T, units))
    if kind == "maxplus":
        W = np.where(mask, -hp["wscale"] * rng.random((units, units)), -np.inf)
        for t in range(T):
            z = np.maximum((W + x[None, :]).max(1), Win @ u[t])
            x = (1 - a) * x + a * z
            out[t] = x
    else:
        W = rng.uniform(-1, 1, (units, units)) * mask
        rad = np.max(np.abs(np.linalg.eigvals(W))) if W.any() else 1.0
        W = W * (hp["rho"] / max(rad, 1e-6))
        f = np.tanh if kind == "tanh" else (lambda v: np.maximum(v, 0.0))
        for t in range(T):
            x = (1 - a) * x + a * f(Win @ u[t] + W @ x)
            out[t] = x
    return out


def random_features(u, hp, seed, units=UNITS):
    """No recurrence: tanh of a random projection of the last `window` inputs (delay embedding). Control for 'any nonlinear expansion at equal size'."""
    rng = np.random.default_rng(seed)
    T, din = u.shape
    w = int(round(hp["window"]))
    pad = np.concatenate([np.zeros((w - 1, din)), u], 0)
    emb = np.stack([pad[t:t + w].reshape(-1) for t in range(T)])                # (T, w*din)
    P = rng.uniform(-1, 1, (w * din, units)) * hp["in_scale"] / np.sqrt(w * din)
    b = rng.uniform(-1, 1, units) * hp["bias"]
    return np.tanh(emb @ P + b)


def ridge_readout(F, y, split, washout, lam):
    X = np.concatenate([F, np.ones((len(F), 1))], 1)
    Xt, yt = X[washout:split], y[washout:split]
    w = np.linalg.solve(Xt.T @ Xt + lam * np.eye(X.shape[1]), Xt.T @ yt)
    return X @ w, X.shape[1]
