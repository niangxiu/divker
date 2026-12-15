"""Section 6.2, Figure 4. Lorenz 96 with a fixed initial state (Theorem 15)."""

import numpy as np
from plots import plot_lorenz

M, T, dt = 40, 0.3, 0.002
# Each column is one path. The indices are cyclic.
I = np.arange(M)
I1, I2 = np.roll(I, -1), np.roll(I, -2)
Im1, Im2 = np.roll(I, 1), np.roll(I, 2)


def drift(x):
    return x[Im1] * (x[I1] - x[Im2]) - x + 8


def sigma(x):
    # The full diffusion coefficient is 1 + sigma(x).
    return np.exp(-np.sum((x - 1)**2, axis=0) / 160)


def step(x, nu, t, db):
    # Compute (grad F)^T nu using the four nonzero diagonals. div F = -M.
    FxTnu = ((x[I2] - x[Im1])*nu[I1] + x[Im2]*nu[Im1]
             - x[I1]*nu[I2] - nu)

    # Only Hessian-vector products and the Laplacian are needed.
    r = x - 1
    sig = sigma(x)
    sigx = -sig * r / 80
    lapsig = sig / 80 * (np.sum(r*r, axis=0) / 80 - M)

    def hessian_times(v):
        return sig / 80 * (r * np.sum(r*v, axis=0) / 80 - v)

    # Euler step for the covector and state, both evaluated at the left endpoint.
    nu += ((sigx * np.sum(sigx*nu, axis=0) - FxTnu
            + t/T * (hessian_times(sigx) + lapsig*sigx)) * dt
           - sigx * np.sum(nu*db, axis=0) - t/T * hessian_times(db)
           - db / (T * (1 + sig)))
    x += drift(x)*dt + (1 + sig)*db
    return x, nu


def simulate(seed):
    rng = np.random.default_rng(seed)
    deviation = np.empty(10_000)
    diffusion = np.empty(10_000)
    # Use the same blocks of 256 paths as in the paper.
    for start in range(0, 10_000, 256):
        block = slice(start, min(start + 256, 10_000))
        x = np.ones((M, block.stop - block.start))
        nu = np.zeros_like(x)
        for n in range(round(T/dt)):
            db = rng.normal(scale=np.sqrt(dt), size=x.shape)
            x, nu = step(x, nu, n*dt, db)
        # Phi is the coordinate mean and v_T is the vector of ones.
        deviation[block] = 1 + x.mean(axis=0) * nu.sum(axis=0)
        diffusion[block] = 1 + sigma(x)
    return deviation, diffusion


if __name__ == '__main__':
    seeds = np.random.SeedSequence(20261209).spawn(20)
    deviation, diffusion = np.hstack([simulate(seed) for seed in seeds])
    print('Mean deviation and standard error:', deviation.mean(),
          deviation.std(ddof=1) / np.sqrt(deviation.size))
    print('Diffusion percentiles:', np.percentile(diffusion, [5, 95]))

    # A separate sample path runs to time 3 for the left panel.
    rng = np.random.default_rng(20261211)
    path = np.ones((round(3/dt) + 1, M))
    for n, x in enumerate(path[:-1]):
        db = rng.normal(scale=np.sqrt(dt), size=M)
        path[n+1] = x + drift(x)*dt + (1 + sigma(x))*db
    plot_lorenz(path, deviation)
