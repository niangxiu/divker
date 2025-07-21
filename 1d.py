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

N_thread = min(5, os.cpu_count()-1)
L = 10000
dt = 0.002 # we use Euler forward


a = 1
def getFsig(x):
    F = - x**3
    Fp = - 3*(x**2)
    Fpp = - 6*x
    sig = 0.5 + a*np.exp(-x**2)
    sigp = a * np.exp(-x**2) * -2 * x
    sigpp = a * np.exp(-x**2) * (4*x**2 -2)
    return F, Fp, Fpp, sig, sigp, sigpp 
    
    
def step_ker(x, v, t, T):
    db = np.random.normal(scale = dt**0.5)
    F, Fp, Fpp, sig, sigp, sigpp = getFsig(x)
    sig = 1
    x += F*dt + sig * db 
    v += (t * Fp - 1) / T / sig * db
    return x, v


def step_div(x, v, t, T):
    db = np.random.normal(scale = dt**0.5)
    F, Fp, Fpp, sig, sigp, sigpp = getFsig(x)
    x += F*dt + sig * db 
    v += ((sigp**2-Fp)*v - Fpp + 2*sigp*sigpp) * dt - (sigp*v + sigpp) * db
    return x, v


alpha = 10 # constant alpha
def step_divker(x, v, t, T):
    db = np.random.normal(scale = dt**0.5)
    F, Fp, Fpp, sig, sigp, sigpp = getFsig(x)
    x += F * dt + sig * db 
    v += ((sigp**2-Fp-alpha)*v - Fpp + 2*sigp*sigpp) * dt - (sigp*v + sigpp + alpha/sig) * db
    return x, v


def getxvT(T, step_method):
    N_T = int(T/dt)
    np.random.seed()
    xT, vT = nanarray([2, L])
    for l in range(L):
        x = np.random.normal(scale = 1)
        if step_method == step_ker:
            v = 0
        else: 
            v = -x
        for n in range(N_T):
            # if abs(v)>200:
                # print(n, x, v)
                # set_trace()
            x, v = step_method(x, v, n*dt, T) 
        xT[l], vT[l] = x, v
    return xT, vT


def draw(T, step_method, string):
    NN = 9 # number of xs
    xleft = -1.8
    xright = 1.8
    stepsize = (xright-xleft) / NN
    xx = xleft + (np.arange(NN)+0.5)*stepsize # center of each bin
    try:
        xT, vT = pickle.load(open(string+".p", "rb"))
    except FileNotFoundError:
        xT, vT = getxvT(T, step_method)
        pickle.dump((xT, vT,), open(string+".p", "wb"))

    plt.figure(figsize=[6,6])
    plt.hist(xT, bins = np.linspace(3*xleft,3*xright,NN+1), density = True)
    plt.xlabel('x hist')
    plt.tight_layout()
    plt.savefig(string+'x hist.png')
    plt.close()

    # put xT into bins
    loghT, score = nanarray([2,NN])
    for i in range(NN):
        I = abs(xT - xx[i]) <= stepsize/2
        loghT[i] = np.log(xT[I].size / L / stepsize)
        score[i] = (vT[I])[:10].mean()

    plt.figure(figsize=[6,4])
    plt.plot(xx, loghT, marker='o', color='black', linestyle='None', markersize=6)
    A = stepsize / 2 # short line length in the plot
    for x, y, grad in zip(xx, loghT, score):
        AA = A / ((1+grad**2)**0.2)
        plt.plot([x-AA, x+AA], [y-grad*AA, y+grad*AA], color='black', linestyle='-')
    plt.ylabel('log $h_T $')
    plt.xlabel('$x$')
    plt.tight_layout()
    
    plt.savefig(string+".png")
    plt.close()


# draw(3, step_ker, '1d_ker_T3')
# draw(0.1, step_div, '1d_div_T0.1')
# draw(3, step_div, '1d_div_T3')
draw(3, step_divker, '1d_divker_T3')
