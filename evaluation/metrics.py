"""Window metrics and subject-paired statistical comparisons."""

import numpy as np
from scipy.stats import wilcoxon, binomtest
from sklearn.metrics import f1_score, brier_score_loss


def expected_calibration_error(labels, probabilities, bins=10):
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    edges = np.linspace(0, 1, bins + 1)
    result = 0.0
    for index in range(bins):
        mask = (probabilities >= edges[index]) & (probabilities <= edges[index + 1] if index == bins - 1 else probabilities < edges[index + 1])
        if mask.any():
            result += mask.mean() * abs(labels[mask].mean() - probabilities[mask].mean())
    return float(result)


def compute_metrics(labels, decisions, probabilities, fn_cost=10, fp_cost=1):
    labels, decisions, probabilities = np.asarray(labels, dtype=int), np.asarray(decisions, dtype=int), np.asarray(probabilities, dtype=float)
    tp = int(((labels == 1) & (decisions == 1)).sum())
    tn = int(((labels == 0) & (decisions == 0)).sum())
    fn = int(((labels == 1) & (decisions == 0)).sum())
    fp = int(((labels == 0) & (decisions == 1)).sum())
    return {'sensitivity': tp / (tp + fn) if tp + fn else float('nan'),
            'specificity': tn / (tn + fp) if tn + fp else float('nan'),
            'macro_f1': float(f1_score(labels, decisions, labels=[0, 1], average='macro', zero_division=0)),
            'ece': expected_calibration_error(labels, probabilities), 'brier': float(brier_score_loss(labels, probabilities)), 'fn': fn, 'fp': fp,
            'clinical_cost': fn_cost * fn + fp_cost * fp,
            'brier_score': brier_score_loss(labels, probabilities)}


def paired_wilcoxon(subject_costs, reference_costs):
    values, reference = np.asarray(subject_costs, dtype=float), np.asarray(reference_costs, dtype=float)
    if len(values) != len(reference) or len(values) < 2:
        return float('nan')
    if np.allclose(values, reference):
        return 1.0
    return float(wilcoxon(values, reference, zero_method='wilcox', alternative='two-sided').pvalue)


def paired_mcnemar(subject_decisions, reference_decisions):
    subject_decisions = np.asarray(subject_decisions, dtype=int)
    reference_decisions = np.asarray(reference_decisions, dtype=int)
    if subject_decisions.shape != reference_decisions.shape or subject_decisions.size < 2:
        return float('nan')
    table = np.zeros((2, 2), dtype=int)
    for sd, rd in zip(subject_decisions, reference_decisions):
        table[sd, rd] += 1
    b = int(table[0, 1])
    c = int(table[1, 0])
    discordant = b + c
    if discordant == 0:
        return 1.0
    return float(binomtest(min(b, c), discordant, 0.5, alternative='two-sided').pvalue)