"""Plots for the three examples."""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable

plt.rc('axes', labelsize='xx-large', labelpad=12)
plt.rc('xtick', labelsize='xx-large')
plt.rc('ytick', labelsize='xx-large')
plt.rc('legend', fontsize='xx-large')


def save(fig, name, **kwargs):
    Path('figs').mkdir(exist_ok=True)
    fig.savefig(Path('figs') / name, **kwargs)
    plt.close(fig)


def plot_1d(edges, logh, score, name):
    centers = (edges[1:] + edges[:-1]) / 2
    dx = (edges[1] - edges[0]) / (2 * (1 + score**2)**0.2)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(centers, logh, 'ko')
    ax.plot([centers-dx, centers+dx], [logh-score*dx, logh+score*dx], 'k-')
    ax.set(xlabel='$x$', ylabel=r'$\log h_T$')
    fig.tight_layout()
    save(fig, name)


def plot_lorenz(path, deviation):
    plt.rc('figure.subplot', left=127/600, right=578/600, bottom=93/500, top=0.97)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(path[:, -1], path[:, 0], 'k-')  # x^0 = x^M
    ax.set(xlabel=r'$x^0$', ylabel=r'$x^1$')
    save(fig, 'lorenz_orbit.png')

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.hist(deviation, bins=10, density=True, alpha=0.5, label='deviation')
    ax.set_xlabel(f'mean deviation = {deviation.mean():.2f}')
    ax.legend(loc='upper left')
    save(fig, 'lorenz_T0.3_noh0_lorenz_deviation_histogram.png')


def plot_slices(centers, fixed_centers, log_density, score, axis, output):
    fig, ax = plt.subplots(figsize=(6, 5))
    half_length = (centers[1] - centers[0]) / 4.4
    for fixed, heights, slopes in zip(fixed_centers, log_density, score):
        label = rf'$x^{1-axis}={fixed:.2f}$'
        ax.plot(centers, heights, 'o-', markersize=6, label=label)
        for x, y, slope in zip(centers, heights, slopes):
            if np.isfinite(slope):
                dx = half_length / (1 + slope**2)**0.2
                ax.plot([x-dx, x+dx], [y-slope*dx, y+slope*dx], 'k-')
    ax.set(xlabel=rf'$x^{axis}$', ylabel=r'$\log h_T$')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3,
              frameon=False, fontsize=12, handlelength=1.4, columnspacing=1.1)
    save(fig, output, dpi=150, bbox_inches='tight')


def plot_2d(path, edges, log_density, score):
    centers = (edges[:-1] + edges[1:]) / 2

    fig, ax = plt.subplots(figsize=(6, 6))
    contours = ax.contourf(centers, centers, log_density)
    ax.quiver(centers, centers, score[0], score[1], angles='xy',
              scale_units='xy', scale=40, pivot='mid', width=0.003)
    ax.set(xlabel=r'$x^0$', ylabel=r'$x^1$', aspect='equal',
           xlim=(edges[0], edges[-1]), ylim=(edges[0], edges[-1]))
    ax.vlines(edges, edges[0], edges[-1], color='0.55', linewidth=0.4, alpha=0.45)
    ax.hlines(edges, edges[0], edges[-1], color='0.55', linewidth=0.4, alpha=0.45)
    cax = make_axes_locatable(ax).append_axes('right', size='5%', pad=0.1)
    fig.colorbar(contours, cax=cax, label=r'$\log h_T$')
    fig.canvas.draw()
    contour_frame = ax.get_position()
    save(fig, '2d_contour.png', dpi=150, bbox_inches='tight')

    # Use the contour plot's frame and keep equal coordinate scales on the orbit.
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_axes(contour_frame)
    ax.plot(path[:, 0], path[:, 1], 'k-')
    ax.set(xlabel=r'$x^0$', ylabel=r'$x^1$')
    ax.set_aspect('equal', adjustable='datalim')
    save(fig, '2d_orbit.png', dpi=150, bbox_inches='tight')

    # Plot the same seven bin centers for all three slices in each panel.
    fixed = [2, 4, 6]
    plot_slices(centers[1:], centers[fixed], log_density[fixed, 1:], score[0][fixed, 1:], 0,
                '2d_lines_changex.png')
    plot_slices(centers[1:], centers[fixed], log_density.T[fixed, 1:], score[1].T[fixed, 1:], 1,
                '2d_lines_changey.png')
