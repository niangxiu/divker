# Divergence-kernel formulas for scores of random dynamical systems

Python examples for [Angxiu Ni's paper](https://arxiv.org/abs/2507.04035).

Start with `simulate` in [1d.py](1d.py). Each path carries a state `x` and a
covector `nu`. Both Euler updates use the same Brownian increment `db` and
the values at the start of the step. Averaging the terminal covectors over
paths ending in the same bin estimates the score in that bin.

| Script | Example | Figures |
| --- | --- | --- |
| [1d.py](1d.py) | Cubic drift with the kernel, divergence, and divergence-kernel formulas | 1–3 |
| [lorenz.py](lorenz.py) | Lorenz 96 in 40 dimensions, with explicit spatial derivatives | 4 |
| [2dad.py](2dad.py) | Time-dependent coefficients in two dimensions, with JAX automatic differentiation | 5–6 |

The last two examples implement Theorem 15 in `step`. Both start from a
fixed state with `nu = 0`. The Lorenz example tests the integrated identity
by averaging the deviation over 200,000 paths.

## Run

```sh
python -m pip install numpy matplotlib jax
python 1d.py
python lorenz.py
python 2dad.py
```

You can also run all three with `make`. Only `2dad.py` needs JAX.
[plots.py](plots.py) saves the panels in `figs/`.

The scripts use fixed seeds. Figures 1–3 use new random draws because the
original seeds were not recorded. For Figure 4 the mean deviation is about
0.0125. For Figures 5–6, 99,950 of 100,000 paths end in the grid.

Tested on CPU with Python 3.14.2, NumPy 2.3.5, Matplotlib 3.10.8, and JAX 0.8.1.
