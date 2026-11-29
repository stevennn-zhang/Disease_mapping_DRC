"""Alternative figure style ("journal"): white background, Arial 7 pt, black axes with outward ticks, no grid, lowercase bold
panel letters, Okabe-Ito color-blind-safe palette, 180 mm (double-column) width. Used by the *_journal.py figure scripts,
which write to figures/ (American spelling in all labels).
"""
import os
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

MM = 1 / 25.4
WIDTH = 180 * MM
OI = {'orange': '#E69F00', 'sky': '#56B4E9', 'green': '#009E73', 'yellow': '#F0E442', 'blue': '#0072B2', 'vermilion': '#D55E00',
      'purple': '#CC79A7', 'black': '#000000', 'gray': '#999999'}
MAPSTYLE = {'official_2019': ('Official (Ministry of Health)', OI['black'], 'o'),
            'worldpop_1km_2019': ('WorldPop 1 km', OI['orange'], 's'),
            'worldpop_constrained_2020': ('WorldPop constrained', OI['sky'], 'D'),
            'ghs_pop_2020': ('GHS-POP', OI['green'], '^'),
            'meta_hrsl_2020': ('Meta high-resolution', OI['purple'], 'v'),
            'worldpop_bottomup_2023': ('WorldPop bottom-up', OI['blue'], 'P'),
            'ours_embeddings': ('Census-free: AlphaEarth', OI['vermilion'], 'X'),
            'ours_covariates': ('Census-free: buildings + lights', OI['yellow'], 'h'),
            'equal': ('Equal population (no map)', OI['gray'], 'o')}

plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'font.size': 7,
    'axes.titlesize': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5, 'legend.fontsize': 6.5,
    'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
    'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4, 'xtick.direction': 'out', 'ytick.direction': 'out',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': False,
    'axes.edgecolor': 'black', 'axes.labelcolor': 'black', 'xtick.color': 'black', 'ytick.color': 'black', 'text.color': 'black',
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white', 'savefig.dpi': 300,
    'legend.frameon': False, 'lines.linewidth': 1.0, 'mathtext.default': 'regular', 'pdf.fonttype': 42})


def panel(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')


def outdir(root):
    d = os.path.join(root, 'figures'); os.makedirs(d, exist_ok=True); return d
