"""Section 6.3, Figures 5-6. Theorem 15 with automatic differentiation."""

import jax
import jax.numpy as jnp
import numpy as np
from plots import plot_2d

jax.config.update('jax_enable_x64', True)
L, T, dt = 100_000, 1.0, 0.002
a = jnp.array([5, 5])


def get_F(x, t):
    return -(1 + 10*t) * (x-a) / (1 + jnp.dot(x-a, x-a))


def get_sig(x, t):
    return jnp.sqrt(1 + 10*t) / jnp.sqrt(1 + jnp.dot(x-a, x-a))


def get_divF(x, t):
    return jnp.trace(jax.jacfwd(get_F)(x, t))


def step(x, nu, t, db):
    # Differentiate in x only, holding t fixed.
    Fx = jax.jacfwd(get_F)(x, t)
    divFx = jax.grad(get_divF)(x, t)
    sig = get_sig(x, t)
    sigx = jax.grad(get_sig)(x, t)
    sigxx = jax.hessian(get_sig)(x, t)
    lapsig = jnp.trace(sigxx)

    nu += (((sigx @ nu)*sigx - Fx.T @ nu
            + t/T * (sigxx @ sigx + lapsig*sigx - divFx)) * dt
           - sigx*(nu @ db) - t/T*(sigxx @ db) - db/(T*sig))
    x += get_F(x, t)*dt + sig*db
    return x, nu


def simulate():
    # Apply the same Euler step to every path, one path per row.
    rng = np.random.default_rng(20261209)
    x = jnp.zeros((L, 2))
    nu = jnp.zeros_like(x)
    step_all = jax.jit(jax.vmap(step, in_axes=(0, 0, None, 0)))
    for n in range(round(T/dt)):
        db = rng.normal(scale=np.sqrt(dt), size=x.shape)
        x, nu = step_all(x, nu, n*dt, db)
    return np.asarray(x), np.asarray(nu)


def sample_orbit():
    rng = np.random.default_rng(20261218)
    path = np.zeros((round(T/dt) + 1, 2))
    for n, x in enumerate(path[:-1]):
        t = n*dt
        db = rng.normal(scale=np.sqrt(dt), size=2)
        path[n+1] = x + get_F(x, t)*dt + get_sig(x, t)*db
    return path


def bin_scores(xT, nuT, edges):
    # Rows index x^1 and columns index x^0. Average nu_T within each square.
    def histogram(weights=None):
        return np.histogram2d(xT[:, 1], xT[:, 0], bins=edges, weights=weights)[0]

    count = histogram()
    area = (edges[1] - edges[0])**2
    log_density = np.log(np.where(count > 0, count, np.nan) / (len(xT)*area))
    score = [histogram(component) / np.where(count >= 3, count, np.nan) for component in nuT.T]
    print(int(count.sum()), 'endpoints in', np.count_nonzero(count), 'occupied squares')
    return log_density, score


if __name__ == '__main__':
    xT, nuT = simulate()
    diffusion = jax.vmap(get_sig, in_axes=(0, None))(xT, T)
    print('Diffusion percentiles:', np.percentile(diffusion, [5, 95]))
    edges = np.linspace(-1, 2, 9)
    log_density, score = bin_scores(xT, nuT, edges)
    plot_2d(sample_orbit(), edges, log_density, score)
