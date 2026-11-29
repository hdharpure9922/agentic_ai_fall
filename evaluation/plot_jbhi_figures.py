"""IEEE-sized figures based solely on measured held-out predictions."""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluation.ablation_ladder import RUNG_NAMES


def plot_figures(results, table, output_dir, fn_cost=10, fp_cost=1):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8,
                         'legend.fontsize': 7, 'figure.dpi': 300, 'savefig.dpi': 300,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    baseline = results[RUNG_NAMES[0]]
    full = results[RUNG_NAMES[-1]]
    labels = np.asarray([row['label'] for row in baseline])
    baseline_decisions = np.asarray([row['decision'] for row in baseline])
    full_decisions = np.asarray([row['decision'] for row in full])
    # This empirical replay can only substitute decisions actually obtained in the full run.
    eligible = np.asarray([row['escalated'] for row in full], dtype=bool)
    order = np.argsort([abs(row['detector_probability'] - 0.5) for row in baseline], kind='stable')
    rates, costs = [], []
    for fraction in np.linspace(0, 1, 21):
        selected = order[:round(fraction * len(order))]
        chosen = baseline_decisions.copy()
        chosen[selected] = np.where(eligible[selected], full_decisions[selected], chosen[selected])
        rates.append(fraction * 100)
        costs.append(fn_cost * np.sum((labels == 1) & (chosen == 0)) + fp_cost * np.sum((labels == 0) & (chosen == 1)))
    fig, axis = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)
    axis.plot(rates, costs, marker='o', markersize=2.5, color='#166a72')
    axis.set(xlabel='Selected for replay (%)', ylabel='Clinical cost', title='Empirical escalation replay')
    axis.grid(alpha=0.25)
    fig.savefig(output / 'fig_pareto_escalation_vs_cost.pdf')
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(5.2, 2.8), constrained_layout=True)
    locations = np.arange(len(table))
    for offset, key, label, color in [(-0.25, 'fn', 'False negatives', '#b94936'), (0, 'fp', 'False positives', '#277c91'),
                                       (0.25, 'clinical_cost', 'Clinical cost', '#d2a037')]:
        axis.bar(locations + offset, [item[key] for item in table], width=0.24, label=label, color=color)
    axis.set_xticks(locations, ['Detector', 'Gate', '+ k-NN', '+ Rules', 'Full'], rotation=15)
    axis.set_ylabel('Count / cost')
    axis.legend(frameon=False)
    fig.savefig(output / 'fig_ablation_ladder_bars.pdf')
    plt.close(fig)
    probabilities = np.asarray([row['detector_probability'] for row in baseline])
    bins = np.linspace(0, 1, 11)
    mean_probability, observed = [], []
    for index in range(10):
        mask = (probabilities >= bins[index]) & (probabilities <= bins[index + 1] if index == 9 else probabilities < bins[index + 1])
        if mask.any():
            mean_probability.append(probabilities[mask].mean())
            observed.append(labels[mask].mean())
    fig, axis = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)
    axis.plot([0, 1], [0, 1], '--', color='gray', label='Ideal')
    axis.plot(mean_probability, observed, 'o-', color='#166a72', label='Detector')
    axis.set(xlabel='Mean predicted probability', ylabel='Observed fall fraction', xlim=(0, 1), ylim=(0, 1))
    axis.legend(frameon=False)
    fig.savefig(output / 'fig_reliability.pdf')
    plt.close(fig)
    fig, axis = plt.subplots(figsize=(3.5, 3.0), constrained_layout=True)
    hard_mask = np.asarray([bool(row.get('hard_adl')) for row in baseline])
    if hard_mask.any():
        baseline_hard = np.sum((baseline_decisions[hard_mask] == 1) & (labels[hard_mask] == 0))
        full_hard = np.sum((full_decisions[hard_mask] == 1) & (labels[hard_mask] == 0))
        axis.bar([0, 1], [baseline_hard, full_hard], color=['#b94936', '#166a72'])
        axis.set_xticks([0, 1], ['Detector', 'Full'])
        axis.set_ylabel('Hard-ADL false positives')
        axis.set_title('Hard-ADL confusion analysis')
    fig.savefig(output / 'fig_hard_adl_confusion.pdf')
    plt.close(fig)

    fall_mask = labels == 1
    fall_probabilities = probabilities[fall_mask]
    thresholds = np.linspace(0, 1, 21)
    missed_rates = [np.mean(fall_probabilities < threshold) for threshold in thresholds]
    fig, axis = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)
    axis.plot(thresholds, np.asarray(missed_rates) * 100, marker='o', markersize=2.5, color='#166a72')
    axis.axhline(1.0, linestyle='--', color='#b94936', label='Target alpha=1%')
    axis.set(xlabel='Direct-ADL threshold', ylabel='Empirical missed-fall rate (%)', title='Conformal risk sweep')
    axis.legend(frameon=False)
    fig.savefig(output / 'fig_conformal_risk.pdf')
    plt.close(fig)

    fig = plt.figure(figsize=(5.2, 2.8))
    fig.text(0.04, 0.88, 'Qualitative borderline trace', fontsize=10, weight='bold')
    fig.text(0.04, 0.70,
             'Four-phase evidence: pre-impact sway | free-fall minimum | impact/jerk | post-impact verticality/stasis',
             fontsize=8)
    fig.text(0.04, 0.52,
             'System 2: balanced fall/hard-ADL k-NN anchors + Dempster-Shafer fusion + cost-policy decision',
             fontsize=8)
    fig.text(0.04, 0.34,
             'Publication artifact: use the real borderline trace printed in main_run_experiments.py for one fall and one stumble.',
             fontsize=8)
    fig.text(0.04, 0.16,
             'No synthetic qualitative values are fabricated here.', fontsize=8, color='#555555')
    fig.savefig(output / 'fig_qualitative_trace.pdf')
    plt.close(fig)