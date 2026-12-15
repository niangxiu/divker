"""Section 6.1, Figures 1-3. Scores for the one-dimensional cubic drift."""

import numpy as np
from plots import plot_1d

L, dt = 10_000, 0.002


def simulate(T, method, rng):
    # Each entry of x and nu corresponds to one path.
    x = rng.normal(size=L)
    nu = np.zeros(L) if method == 'ker' else -x
    alpha = 10 if method == 'divker' else 0

    for n in range(round(T/dt)):
        t = n*dt
        db = rng.normal(scale=np.sqrt(dt), size=L)
        F, Fp, Fpp = -x**3, -3*x**2, -6*x

        if method == 'ker':
            # Theorem 11 with beta_t = t/T and additive noise.
            sig = 1
            nu += (t*Fp - 1) * db / T
        else:
            # Theorem 14 for alpha = 0, Theorem 1 for alpha = 10.
            exp_term = np.exp(-x**2)
            sig = 0.5 + exp_term
            sigp = -2*x * exp_term
            sigpp = (4*x**2 - 2) * exp_term
            nu += (((sigp**2 - Fp - alpha)*nu - Fpp + 2*sigp*sigpp) * dt
                   - (sigp*nu + sigpp + alpha/sig) * db)
        x += F*dt + sig*db
    return x, nu


def draw(T, method, rng):
    x, nu = simulate(T, method, rng)
    edges = np.linspace(-1.8, 1.8, 10)
    # Estimate the density from all paths and the score from ten per bin.
    bins = [nu[(left <= x) & (x < right)] for left, right in zip(edges[:-1], edges[1:])]
    counts = np.array([len(values) for values in bins])
    logh = np.log(counts / (L * (edges[1] - edges[0])))
    score = np.array([values[:10].mean() for values in bins])
    plot_1d(edges, logh, score, f'1d_{method}_T{T}.png')


if __name__ == '__main__':
    rng = np.random.default_rng(20261209)
    draw(3, 'ker', rng)
    draw(0.1, 'div', rng)
    draw(3, 'div', rng)
    draw(3, 'divker', rng)
