"""Redraw the audit figures from source data and the 4 µs fields."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from audit_checks import read_series
from fig8_plot import CUTS, pdf_images, read_run, sample_paper


COLORS = {'mos': '#11748a', 'jfet': '#a84137'}
LABELS = {'mos': 'SiC MOSFET', 'jfet': 'HV SiC JFET'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.labelcolor': '#152640', 'text.color': '#16273e',
                     'pdf.fonttype': 42, 'axes.titleweight': 'bold', 'axes.grid': False})


def transient_figure(run, fig7, output):
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.85), layout='constrained')
    with fig7.open() as stream:
        reference = {r['device']: r for r in csv.DictReader(stream)}
    time = run['t_us']
    for device in ('mos', 'jfet'):
        color, ref = COLORS[device], reference[device]
        j = run[f'{device}_jdrain']
        t = run[f'{device}_thermal_peak_K'] - 273.15
        axs[0].plot(time, j / j.max(), color=color, lw=1.8, label=LABELS[device])
        axs[1].plot(time, t, color=color, lw=1.8)
        axs[0].scatter([float(ref['approximate_peak_time_us']), 4.],
                       [1., float(ref['end_over_peak'])], marker='D', facecolors='white',
                       edgecolors=color, linewidth=1.35, s=26, zorder=3, clip_on=False)
        axs[1].scatter([4.], [float(ref['approximate_peak_lattice_C'])], marker='D', facecolors='white',
                       edgecolors=color, linewidth=1.35, s=26, zorder=3)
    axs[0].set(title='(a) Current waveform', ylabel=r'Current / own peak', ylim=(0, 1.08))
    axs[1].set(title='(b) Peak lattice temperature', ylabel='Peak temperature (°C)', ylim=(0, 1120))
    axs[0].legend(loc='lower left', frameon=False, fontsize=8, borderaxespad=.4)
    axs[1].scatter([], [], facecolors='white', edgecolors='#25364c', marker='D', label='Wu et al. Fig. 7')
    axs[1].legend(loc='upper left', frameon=False, fontsize=8, borderaxespad=.4)
    for ax in axs:
        ax.set(xlim=(0., 4.12), xticks=[0, 1, 2, 3, 4], xlabel='Time (µs)')
        ax.grid(axis='y', alpha=.27, lw=.6)
    fig.savefig(output)
    plt.close(fig)


def neck_cut_figure(run, original, output):
    fig, ax = plt.subplots(figsize=(7.1, 2.55), layout='constrained')
    _, kind, x, y, _, _, _ = CUTS[1]
    field = run[kind]
    log_interp = RegularGridInterpolator((field['y'], field['x']), np.log10(field['Jabs']))
    model = 10**log_interp(np.column_stack([y, x]))
    paper, status = sample_paper(pdf_images(original)['jfet'], kind, x, y)
    paired = (status == 0) & (model > 1.)
    excluded = (status == 0) & (model <= 1.)
    floor = status == 1
    ax.semilogy(x, model, color='#11748a', lw=1.7, label='Reconstructed cut')
    ax.scatter(x[paired], 10**paper[paired], facecolors='white', edgecolors='#a84137', s=19,
               label='Included in ratio')
    ax.scatter(x[excluded], 10**paper[excluded], marker='x', color='#a84137', s=25,
               label='Reconstruction ≤ 1 A/cm²')
    floor_x = x[floor][::3]
    ax.scatter(floor_x, np.full_like(floor_x, 1.25),
               marker='v', color='#557385', alpha=.75, s=14, label='Reference at floor (every third point)')
    ax.set(xlim=(.08, 3.12), ylim=(.7, 8e4), xlabel='Lateral position (µm)',
           ylabel='Current density (A/cm²)')
    ax.grid(axis='y', which='major', alpha=.22, lw=.6)
    ax.legend(loc='upper left', frameon=False, fontsize=7.2, labelspacing=.32)
    fig.savefig(output)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--fig7', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    transient_figure(read_series(args.base), args.fig7, args.out / 'waveform_audit.pdf')
    neck_cut_figure(read_run(args.base), args.reference, args.out / 'neck_cut_audit.pdf')
