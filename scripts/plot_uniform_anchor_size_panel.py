"""Render matched cohort-size comparisons from the completed panel."""
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/uniform_anchor_size_panel_v1.json'
METRICS = (
    ('nAP_full', 'Full-ranking nAP'),
    ('nAP_1e-04', r'nAP after $10^{-4}$ cutoff'),
    ('auroc_full', 'Full-ranking AUROC'),
    ('mse', 'Held-out MSE'),
)
STYLES = (
    ('variance_intercept', 'SmallRegNet', '#004C6D', 'o', '-', -0.07),
    ('uniform_intercept', 'Uniform anchor', '#B84C21', 's', '--', 0.07),
)


def main():
    cfg = json.loads(CONFIG.read_text())
    out = ROOT / cfg['output']
    with (out / 'aggregate.csv').open() as handle:
        summary = {(r['tissue'], int(r['n']), r['method'], r['metric']): r
                   for r in csv.DictReader(handle)}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
                         'pdf.fonttype': 42, 'axes.spines.right': False, 'axes.spines.top': False})
    fig, axes = plt.subplots(4, 2, sharex=True, sharey='row', figsize=(7.1, 8.6))
    x = np.arange(len(cfg['sizes']))
    for column, (tissue, title) in enumerate((('BRCA', 'Breast (BRCA)'), ('LUAD', 'Lung (LUAD)'))):
        axes[0, column].set_title(title, fontsize=11, weight='bold', loc='left')
        for row, (metric, ylabel) in enumerate(METRICS):
            ax = axes[row, column]
            ax.set_axisbelow(True)
            ax.grid(axis='y', color='#e5e9ec', linewidth=.7)
            for method, name, color, marker, line, offset in STYLES:
                points = [summary[tissue, n, method, metric] for n in cfg['sizes']]
                ax.errorbar(x+offset, [float(p['mean']) for p in points],
                            yerr=[float(p['sd']) for p in points], label=name, color=color,
                            marker=marker, linestyle=line, markersize=4, linewidth=1.35,
                            capsize=2, elinewidth=.9)
            ax.set_xticks(x, cfg['sizes'])
            ax.tick_params(length=3, labelleft=True)
            ax.set_xlim(-.35, x[-1]+.35)
            if column == 0:
                ax.set_ylabel(ylabel)
            if row == len(METRICS)-1:
                ax.set_xlabel('Adaptation donors')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .99), ncol=2, frameon=False)
    fig.subplots_adjust(left=.13, right=.985, bottom=.10, top=.92, wspace=.23, hspace=.23)
    fig.text(.5, .022, 'Mean and sample SD across four matched draws per point.',
             ha='center', color='#444444', fontsize=8)
    fig.savefig(out / 'cohort_size_comparison.pdf')
    fig.savefig(out / 'cohort_size_comparison.png', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
