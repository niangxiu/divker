# the no-propagate algorithm for finite T, section 3.1 in paper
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
from multiprocessing import Pool, current_process
from pdb import set_trace
from misc import nanarray
from numpy.linalg import norm

plt.rc('axes', labelsize='xx-large',  labelpad=12)
plt.rc('xtick', labelsize='xx-large')
plt.rc('ytick', labelsize='xx-large')
plt.rc('legend', fontsize='xx-large')
plt.rc('font', family='sans-serif')
plt.rc('axes', titlesize='xx-large')


L = 10000
M = 40
dt = 0.002 # we use Euler forward
# n_thread = 1
n_thread = os.cpu_count()-1


# subscript management
I = np.arange(M)
I1 = np.roll(I, -1) # [1,2,...,0]
Im1 = np.roll(I, 1) # [-1,0,...,]
Im2 = np.roll(I, 2) # [-2,-1,...,]


def getF(x):
    F = x[Im1]*(x[I1]-x[Im2]) - x[I] + 8 - 0.01*x**2
    Fx = np.zeros([M,M]) # the first axis labels components of f
    Fx[I,Im1] = x[I1]-x[Im2]
    Fx[I,I1] = x[Im1]
    Fx[I,Im2] = -x[Im1]
    Fx[I,I] = -1 - 0.02*x
    divFx = -0.02*np.ones(M) #!!
    return F, Fx, divFx


def getsig(x, b):
    sig = np.exp(- x@x / 2)
    sigx = - sig * x
    sigxxsigx = sig**2 * (x -  (x@x) * x)
    sigxxb = sig * ((x@b) * x - b)
    lapsig = sig * (x@x - M)
    return sig+1, sigx, sigxxsigx, sigxxb, lapsig


def step_ker(x, v, t, T):
    db = np.random.normal(size=M, scale=dt**0.5)
    F, Fx, divFx = getF(x) 
    sig = 1
    x += F * dt + sig * db 
    v += Fx.T @ db * t / T / sig  - db / T / sig 
    return x, v


def step_div(x, v, t, T):
    db = np.random.normal(size=M, scale=dt**0.5)
    F, Fp, Fpp, sig, sigp, sigpp = getFsig(x)
    x += F * dt + sig * db 
    v += ((sigp**2-Fp)*v - Fpp + 2*sigp*sigpp) * dt - (sigp*v + sigpp) * db
    return x, v


alpha = 10
def step_divker(x, v, t, T):
    db = np.random.normal(size=M, scale=dt**0.5)
    F, Fx, divFx = getF(x) 
    sig, sigx, sigxxsigx, sigxxb, lapsig = getsig(x, db)
    x += F * dt + sig * db 
    v += (  (sigx@v)*sigx - Fx.T@v - alpha*v \
            + sigxxsigx + lapsig*sigx - divFx  ) * dt \
            - sigx*(v@db) - sigxxb - db*alpha/sig
    return x, v


def step_divker_noh0(x, v, t, T):
    db = np.random.normal(size=M, scale=dt**0.5)
    F, Fx, divFx = getF(x) 
    sig, sigx, sigxxsigx, sigxxb, lapsig = getsig(x, db)
    x += F * dt + sig * db 
    v += (  (sigx@v)*sigx - Fx.T@v \
            + t/T*(sigxxsigx + lapsig*sigx - divFx)  ) * dt \
            - sigx*(v@db) - t/T*sigxxb - db/T/sig
    return x, v


def get_Phi(x): return x.mean()


def getxvT(T, step_method, counter):
    if counter%1000==0: print(counter)
    N_T = int(T/dt)
    # print('total steps: ', N_T)
    np.random.seed()

    if step_method == step_ker or step_divker_noh0:
        x = np.ones(M)
        v = np.zeros(M)
    else: 
        x = np.random.normal(size=M, scale = 1)
        v = -x

    for n in range(N_T):
        x, v = step_method(x, v, n*dt, T) 

    return v.sum()*get_Phi(x), np.linalg.norm(v)


def draw(T, step_method, string):
    try:
        results = pickle.load(open(string+".p", "rb"))
    except FileNotFoundError:
        if n_thread == 1:
            results = []
            for l in range(L):
                results.append(getxvT(T, step_method, l))
        else: 
            arguments = zip([T]*L, [step_method]*L, range(L))
            with Pool(processes=n_thread) as pool:
                results = pool.starmap(getxvT, arguments)
        pickle.dump((results), open(string+".p", "wb"))

    grad, vnorm = zip(*results)
    deviation = np.array(grad) + 1
    plt.figure(figsize=[6,5])
    plt.hist(deviation, density = True, alpha=0.5, label='deviation')
    plt.xlabel('mean deviation = {:.2f}'.format(deviation.mean()))
    plt.legend()
    plt.tight_layout()
    plt.savefig(string+'_lorenz_deviation_histogram.png')
    plt.close()

    vnorm = np.array(vnorm)
    plt.figure(figsize=[6,5])
    plt.hist(vnorm, density = True, alpha=0.5, label='nu norm')
    plt.xlabel('mean $|\\nu|$ = {:.2f}'.format(vnorm.mean()))
    plt.legend()
    plt.tight_layout()
    plt.savefig(string+'_nu_norm_histogram.png')
    plt.close()
    


def orbit(T):
    np.random.seed()
    N_T = int(T/dt)
    x = nanarray([N_T+1, M])
    x[0] = np.ones(M)
    # x[0] = np.random.normal(size=M, scale = 1)
    for n in range(N_T):
        db = np.random.normal(size=M, scale=dt**0.5)
        F, Fx, divFx = getF(x[n]) 
        sig, sigx, sigxxsigx, sigxxb, lapsig = getsig(x[n], db)
        x[n+1] = x[n] + F * dt + sig * db 
    fig = plt.figure(figsize=(6,5))
    plt.plot(x[:,0], x[:,1], 'k-')
    plt.ylabel('$x^1$')
    plt.xlabel('$x^0$')
    plt.tight_layout()
    plt.savefig('lorenz_orbit.png')
    plt.close()
  

# draw(1, step_ker, 'lorenz_ker_T3')
# draw(0.1, step_div, 'lorenz_div_T0.1')
# draw(10, step_divker, 'lorenz_T10_h0')
draw(0.3, step_divker_noh0, 'lorenz_T0.3_noh0')
# draw(0.3, step_divker, 'lorenz_T0.3_h0')
# draw(0.1, step_divker, 'lorenz_T0.1')
orbit(2)
