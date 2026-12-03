"""Render the matched N=35 ablation rows and complete supplementary table."""
import csv

from run_n35_intercept_discrepancy_ablation import BASELINE, CONFIG, CONTROLS, ROOT, read_json
from smallregnet.provenance import write_once

METHODS = (BASELINE, *CONTROLS)
TISSUES = ('BRCA', 'LUAD')
LABELS = dict(zip(METHODS, ('Ungated VAE', 'Raw residual', 'Uniform anchor'), strict=True))
SCALES = {'full': 'Full', '1e-06': '$10^{-6}$', '1e-04': '$10^{-4}$', '1e-02': '$10^{-2}$'}


def design_rows(data):
    winners = {tissue: max(float(data[tissue, method, 'nAP_full']['mean']) for method in METHODS)
               for tissue in TISSUES}
    rows = []
    for method in METHODS:
        fields = [LABELS[method], 'Yes']
        for tissue in TISSUES:
            row = data[tissue, method, 'nAP_full']
            value, sd = float(row['mean']), float(row['sd'])
            mean_tex = f'{value:.5f}'
            if value == winners[tissue]:
                mean_tex = r'\textbf{' + mean_tex + '}'
            fields.append(r'\sdcell{' + mean_tex + f'}}{{{sd:.5f}}}')
            ranges = []
            for metric in ('added', 'removed'):
                counts = data[tissue, method, f'{metric}_1e-06']
                lower, upper = (int(float(counts[key])) for key in ('minimum', 'maximum'))
                ranges.append(f'{lower:,}' if lower == upper else f'{lower:,}--{upper:,}')
            fields.append(' / '.join(ranges))
        rows.append(' & '.join(fields) + r'\\')
    return '\n'.join(rows) + '\n'


def supplement(data):
    lines = [
        r'\begin{table}[tbp]',
        r'\centering\scriptsize\setlength{\tabcolsep}{2.8pt}',
        r'\caption{Intercept-matched ablations at $N=35$ (mean $\pm$ sample SD across four draws per tissue). '
        r'For thresholded rankings, coefficients with $|w|\leq t$ were set to zero. '
        r'Precision@$K$ uses the original reference edge count at $10^{-6}$ for every ranking. '
        r'Added and removed counts compare prior and final support at the indicated threshold. '
        r'Selected $\mu_0$ is reported in units of $10^{-3}$.}',
        r'\label{tab:intercept-matched-ablation}',
        r'\begin{tabular}{@{}llrrrrrr@{}}',
        r'\toprule',
        r' & & \multicolumn{3}{c}{Breast (BRCA)} & \multicolumn{3}{c}{Lung (LUAD)}\\',
        r'\cmidrule(lr){3-5}\cmidrule(l){6-8}',
        r'Metric & Cutoff & VAE & Raw & Uniform & VAE & Raw & Uniform\\',
        r'\midrule',
    ]

    def append_row(label, cutoff, metric, precision, *, multiplier=1, prefer=None):
        fields = [label, cutoff]
        for tissue in TISSUES:
            block = [data[tissue, method, metric] for method in METHODS]
            means = [float(row['mean']) for row in block]
            best = prefer(means) if prefer else None
            for value, row in zip(means, block, strict=True):
                printed = f'{value * multiplier:.{precision}f}'
                if value == best:
                    printed = r'\mathbf{' + printed + '}'
                fields.append(f'${printed}\\pm{float(row["sd"]) * multiplier:.{precision}f}$')
        lines.append(' & '.join(fields) + r'\\')

    for metric, label in [('ap', 'AP'), ('nAP', 'nAP'), ('auroc', 'AUROC'), ('precision_k', 'Precision@$K$')]:
        for scale, cutoff in SCALES.items():
            append_row(label if scale == 'full' else '', cutoff, f'{metric}_{scale}', 5, prefer=max)
        lines.append(r'\addlinespace[2pt]')
    append_row('Held-out MSE', '---', 'mse', 4, prefer=min)
    append_row(r'Selected $\mu_0$', '---', 'strength', 2, multiplier=1000)
    for metric, label in [('support', 'Total support'), ('added', 'Added edges'), ('removed', 'Removed edges')]:
        for i, (scale, cutoff) in enumerate(list(SCALES.items())[1:]):
            append_row(label if i == 0 else '', cutoff, f'{metric}_{scale}', 2)
    lines.extend([r'\bottomrule', r'\end{tabular}', r'\end{table}', ''])
    return '\n'.join(lines)


def main():
    out = ROOT / read_json(CONFIG)['output']
    with (out / 'aggregate.csv').open() as handle:
        data = {(r['tissue'], r['method'], r['metric']): r for r in csv.DictReader(handle)}
    write_once(out / 'table_2_intercept_rows.tex', design_rows(data))
    write_once(out / 'supplementary_intercept_ablation.tex', supplement(data))


if __name__ == '__main__':
    main()
