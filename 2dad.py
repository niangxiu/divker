# 2d example with automatic differentiation
from __future__ import division
import shutil
import sys
import os
import time
import pickle
import itertools
import numpy as np
from numpy import newaxis, sin, cos, pi, tanh, cosh, sqrt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from multiprocessing import Pool, current_process
from pdb import set_trace
from misc import nanarray
from numpy.linalg import norm
import jax
import jax.numpy as jnp


plt.rc('axes', labelsize='xx-large',  labelpad=12)
plt.rc('xtick', labelsize='xx-large')
plt.rc('ytick', labelsize='xx-large')
plt.rc('legend', fontsize='xx-large')
plt.rc('font', family='sans-serif')
plt.rc('axes', titlesize='xx-large')


L = 100000
M = 2
dt = 0.002 # we use Euler forward
# n_thread = 1
n_thread = os.cpu_count()-1
a = jnp.array([5,5])


def get_beta(t):
    return 1+10*t

def get_sig(x):
    return jnp.sqrt( (1 + jnp.dot(x-a, x-a))**-0.5 )

@jax.jit
def get_sig_all(x, b, t):
    sig = get_sig(x)
    get_sigx = jax.grad(get_sig)
    sigx = get_sigx(x)

    _, sigxxsigx = jax.jvp(get_sigx, (x,), (sigx,))
    _, sigxxb    = jax.jvp(get_sigx, (x,), (b,))

    n = x.shape[0]
    E = jnp.eye(n)
    def diag_from_basis(ei_i):
        ei, i = ei_i
        _, hv = jax.jvp(get_sigx, (x,), (ei,)) 
        return hv[i] 

    idx = jnp.arange(n)
    lapsig = jax.vmap(diag_from_basis)((E, idx)).sum()
    A = jnp.sqrt(get_beta(t))
    # A = 1
    return A*sig, A*sigx, A*sigxxsigx, A*sigxxb, A*lapsig 

# x = np.ones(M)
# b = np.ones(M)
# t = np.array(1)
# print(get_sig_all(x, b, t))
# set_trace()


def get_F(x):
    return (x-a) / (1 + jnp.dot(x-a, x-a))

@jax.jit
def get_F_all(x, t):
    def get_divF(x):
        n = x.shape[0]
        I = np.eye(n)
        def diag_i(ei):
            # Jei = Jv(x, ei)   # column i of J
            _, Jei = jax.jvp(get_F, (x,), (ei,))
            i = jnp.argmax(ei)      # index of this basis vector
            return Jei[i]           # pick diagonal element
        vdiag = jax.vmap(diag_i, (0,))
        return vdiag(I).sum()
    get_divFx = jax.grad(get_divF)
    get_Fx = jax.jacobian(get_F)
    
    F = get_F(x)
    Fx = get_Fx(x)
    divFx = get_divFx(x)
    A = - get_beta(t)
    # A = -1
    return A*F, A*Fx, A*divFx


def step_ker(x, v, t, T):
    db = np.random.normal(size=M, scale=dt**0.5)
    F, Fx, divFx = get_F_all(x,t) 
    sig = 1
    x += F * dt + sig * db 
    v += Fx.T @ db * t / T / sig  - db / T / sig 
    return x, v


alpha = 10
def step_divker(x, v, t, T):
    db = np.random.normal(size=M, scale=dt**0.5)
    F, Fx, divFx = get_F_all(x,t) 
    sig, sigx, sigxxsigx, sigxxb, lapsig = get_sig_all(x, db, t)
    x += F * dt + sig * db 
    v += (  (sigx@v)*sigx - Fx.T@v - alpha*v \
            + sigxxsigx + lapsig*sigx - divFx  ) * dt \
            - sigx*(v@db) - sigxxb - db*alpha/sig
    return x, v


def step_divker_noh0(x, v, t, T):
    db = np.random.normal(size=M, scale=dt**0.5)
    F, Fx, divFx = get_F_all(x, t) 
    sig, sigx, sigxxsigx, sigxxb, lapsig = get_sig_all(x, db, t)
    x += F * dt + sig * db 
    v += (  (sigx@v)*sigx - Fx.T@v \
            + t/T*(sigxxsigx + lapsig*sigx - divFx)  ) * dt \
            - sigx*(v@db) - t/T*sigxxb - db/T/sig
    return x, v


def getxvTs(T, step_method, counter):
    if counter%10==0: 
        print(counter)
    N_T = int(T/dt)
    np.random.seed()

    if step_method == step_ker or step_divker_noh0:
        x = np.zeros(M)
        v = np.zeros(M)
    else: 
        x = np.random.normal(size=M, scale = 1)
        v = -x
    for n in range(N_T):
        x, v = step_method(x, v, n*dt, T) 
    return x, v


def draw(T, step_method, string):
    try:
        results = pickle.load(open(string+".p", "rb"))
    except FileNotFoundError:
        if n_thread == 1:
            results = []
            for l in range(L):
                results.append(getxvTs(T, step_method, l))
        else: 
            arguments = zip([T]*L, [step_method]*L, range(L))
            with Pool(processes=n_thread) as pool:
                results = pool.starmap(getxvTs, arguments)
        pickle.dump((results), open(string+".p", "wb"))
    xTs, vTs = zip(*results)
    xTs, vTs = np.array([xTs, vTs])

    nx = 10
    ny = 7
    xedges, yedges = [np.linspace(-1, 2, nx+1), np.linspace(-1, 2, ny+1)]

    # Bin centers and grid for plotting
    xcenters = 0.5 * (xedges[:-1] + xedges[1:])
    ycenters = 0.5 * (yedges[:-1] + yedges[1:])
    Xc, Yc = np.meshgrid(xcenters, ycenters, indexing="xy")  # (ny, nx)

    # --- assign each point to a bin ---
    ix = np.searchsorted(xedges, xTs[:, 0], side="right") - 1
    iy = np.searchsorted(yedges, xTs[:, 1], side="right") - 1
    valid = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    ix, iy = ix[valid], iy[valid]
    u = vTs[valid, 0]
    v = vTs[valid, 1]

    # --- accumulate sums and counts per bin ---
    sumU = np.zeros((ny, nx), dtype=float)
    sumV = np.zeros((ny, nx), dtype=float)
    count = np.zeros((ny, nx), dtype=int)
    np.add.at(sumU, (iy, ix), u)
    np.add.at(sumV, (iy, ix), v)
    np.add.at(count, (iy, ix), 1)

    # --- compute per-bin mean vectors ---
    meanU = np.zeros_like(sumU)
    meanV = np.zeros_like(sumV)
    nonzero = count > 0
    meanU[nonzero] = sumU[nonzero] / count[nonzero]
    meanV[nonzero] = sumV[nonzero] / count[nonzero]
    # Require at least k points to draw an arrow (tune as needed)
    min_count = 3
    mask = count >= min_count
    # --- plot: contours of counts + quiver of mean vectors ---
    fig, ax = plt.subplots(figsize=[6,6])
    CS = ax.contourf(Xc, Yc, np.log(count.astype(float)))#, levels=8)
    ax.quiver(
        Xc[mask], Yc[mask],            # arrow anchors at bin centers
        meanU[mask], meanV[mask],      # averaged vectors per bin
        angles="xy", scale_units="xy", scale=5, pivot="mid", width=0.003
    )
    ax.set_aspect('equal', adjustable='box') 
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    cbar = fig.colorbar(CS, cax=cax)
    cbar.set_label("log (count in each sub-region)")

    ax.set_xlabel("$x^0$")
    ax.set_ylabel("$x^1$")
    fig.savefig("2d_contour.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # line
    print('the least number of paths in a bin: ', count.min())
    h = np.log(count.astype(float))
    stepsize = (xcenters[1] - xcenters[0]) / 2.2
    plt.figure(figsize=[6,5])
    for i in range(ny):
        plt.plot(xcenters, h[i], marker='o', linestyle='-', markersize=6)
        A = stepsize / 2 
        for x, y, slope in zip(xcenters, h[i], meanU[i]):
            AA = A / ((1+slope**2)**0.2)
            plt.plot([x-AA, x+AA], [y-slope*AA, y+slope*AA], color='black', linestyle='-')

    plt.ylabel('$\log h$')
    plt.xlabel('$x^0$')
    plt.savefig("2d_lines_changex.png", dpi=150, bbox_inches="tight")
    plt.close()

    stepsize = (ycenters[1] - ycenters[0]) / 2.2
    plt.figure(figsize=[6,5])
    for i in range(nx):
        plt.plot(ycenters, h[:,i], marker='o', linestyle='-', markersize=6)
        A = stepsize / 2 
        for x, y, slope in zip(ycenters, h[:,i], meanV[:,i]):
            AA = A / ((1+slope**2)**0.2)
            plt.plot([x-AA, x+AA], [y-slope*AA, y+slope*AA], color='black', linestyle='-')

    plt.ylabel('$\log h$')
    plt.xlabel('$x^1$')
    plt.savefig("2d_lines_changey.png", dpi=150, bbox_inches="tight")
    plt.close()
    

def orbit(T):
    np.random.seed()
    N_T = int(T/dt)
    x = nanarray([N_T+1, M])
    x[0] = np.zeros(M)
    for n in range(N_T):
        db = np.random.normal(size=M, scale=dt**0.5)
        F, _, _ = get_F_all(x[n], n*dt) 
        sig, _, _, _, _ = get_sig_all(x[n], db, n*dt)
        x[n+1] = x[n] + F * dt + sig * db 
    fig, ax = plt.subplots(figsize=[6,6])
    plt.plot(x[:,0], x[:,1], 'k-')
    plt.ylabel('$x^1$')
    plt.xlabel('$x^0$')
    ax.set_aspect('equal', adjustable='box') 
    ax.set_box_aspect(1)  
    fig.savefig("2d_orbit.png", dpi=150, bbox_inches="tight")
    plt.close()
  

# draw(1, step_ker, '2d_ker_T3')
# draw(0.3, step_divker, '2d_divker_T0.3_h0')
draw(1, step_divker_noh0, '2d_divker_T1_noh0')
orbit(1)
