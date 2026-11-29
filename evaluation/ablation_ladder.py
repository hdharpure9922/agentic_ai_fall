"""Evaluate five pipelines on identical held-out windows and subjects."""

import time
import numpy as np
import torch
from agentic.serializer import BiomechanicalEvidenceSerializer, format_evidence_report
from agentic.counterfactual_knn import CounterfactualKNNMemory
from evaluation.metrics import compute_metrics, paired_wilcoxon

RUNG_NAMES = ('Rung 1: Primary Detector Only (InceptionMamba)', 'Rung 2: Gate Only',
              'Rung 3: Gate + k-NN Memory', 'Rung 4: Gate + Local Biomechanical Rules',
              'Rung 5: Gate + k-NN + Local Bio-Rules (Full Neuro-Symbolic MAS)')


def predict_loader(model, loader, device):
    model.eval()
    probabilities, embeddings, indices = [], [], []
    started = time.perf_counter()
    with torch.no_grad():
        for batch in loader:
            probability, embedding = model(batch['x'].to(device))
            probabilities.extend(probability.cpu().numpy())
            embeddings.extend(embedding.cpu().numpy())
            indices.extend(batch['index'].numpy())
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - started) * 1000 / max(1, len(indices))
    return np.asarray(indices, dtype=int), np.asarray(probabilities), np.asarray(embeddings), elapsed


def build_memory(dataset, indices, probabilities, embeddings, serializer, *, allowed_subject_ids, excluded_subject_ids):
    indices = np.asarray(indices, dtype=int)
    if (indices.ndim != 1 or np.any(indices < 0) or np.any(indices >= len(dataset)) or
            not (len(indices) == len(probabilities) == len(embeddings)) or len(set(indices)) != len(indices)):
        raise ValueError('Memory indices, predictions and embeddings must be unique and aligned.')
    memory_subjects = set(dataset.subject_id[indices])
    if not memory_subjects <= set(allowed_subject_ids) or memory_subjects & set(excluded_subject_ids):
        raise ValueError('Memory must contain training subjects only, excluding calibration and test subjects.')
    summaries = [format_evidence_report(serializer.serialize(dataset.X[index]), probability).replace('\n', '; ')
                 for index, probability in zip(indices, probabilities)]
    return CounterfactualKNNMemory(embeddings, dataset.y[indices], summaries, dataset.activity_code[indices],
                                   dataset.is_hard_adl[indices], dataset.subject_id[indices])


def evaluate_fold(dataset, test_indices, probabilities, embeddings, gate, memory, fusion, policy, inference_ms,
                  k=4, online_feedback='none', *, training_subject_ids, calibration_subject_ids):
    if online_feedback != 'none':
        raise ValueError('LOSO evaluation requires frozen training-only memory; test feedback is prohibited.')
    if not (len(test_indices) == len(probabilities) == len(embeddings)) or not len(test_indices):
        raise ValueError('Test indices, predictions and embeddings must have equal nonzero lengths.')
    subjects = set(dataset.subject_id[test_indices])
    if len(subjects) != 1:
        raise ValueError('A LOSO fold must contain exactly one test subject.')
    subject = next(iter(subjects))
    train_subjects = set(training_subject_ids)
    cal_subjects = set(calibration_subject_ids)
    memory_subjects = set(memory.subject_ids)
    if (not train_subjects or not cal_subjects or train_subjects & cal_subjects or
            subject in train_subjects | cal_subjects or not memory_subjects <= train_subjects or
            memory_subjects & (cal_subjects | {subject})):
        raise ValueError('Memory, training, calibration and test subjects must be strictly disjoint.')
    serializer = BiomechanicalEvidenceSerializer()
    results = {name: [] for name in RUNG_NAMES}
    traces, offline_rows = [], []

    for index, probability, embedding in zip(test_indices, probabilities, embeddings):
        index, probability = int(index), float(probability)
        trial = str(dataset.trial_id[index]) if dataset.trial_id is not None else None
        route = gate.route(probability)
        shared = {'index': index, 'subject': subject, 'label': int(dataset.y[index]), 'trial_id': trial,
                  'hard_adl': bool(dataset.is_hard_adl[index]), 'detector_probability': probability, 'route': route}
        for rung, name in enumerate(RUNG_NAMES):
            start = time.perf_counter()
            final_probability, intervention_cost = probability, 0.0
            phases, evidence = None, None
            if rung == 0:
                action = policy.decide(probability)
                decision, intervention_cost = action['triage_decision'], action['intervention_cost']
            elif route == 'DIRECT_ADL':
                action, decision = {'action': 'No Action'}, 0
            elif route == 'DIRECT_FALL':
                action, decision = {'action': 'Alert'}, 1
            else:
                anchors = memory.retrieve_counterfactual_anchors(embedding, k) if rung in (2, 4) else None
                if rung == 2:
                    final_probability = anchors['p_knn']
                if rung in (3, 4):
                    phases = serializer.serialize(dataset.X[index])
                    report = format_evidence_report(phases, probability)
                    evidence = fusion.fuse(probability, phases, anchors['p_knn'] if anchors else None)
                    final_probability = evidence['p_refined']
                    if rung == 4:
                        traces.append({**shared, 'report': report, 'anchors': anchors, 'fusion': evidence,
                                       'policy': policy.decide(final_probability)})
                action = policy.decide(final_probability)
                decision, intervention_cost = action['triage_decision'], action['intervention_cost']
            latency = inference_ms + (time.perf_counter() - start) * 1000
            row = {**shared, 'probability': float(final_probability), 'decision': int(decision),
                   'action': action['action'], 'intervention_cost': intervention_cost, 'latency_ms': latency,
                   'escalated': rung > 0 and route == 'ESCALATE_AGENTIC'}
            if evidence is not None:
                row.update(phase_evidence=phases, fusion=evidence)
            results[name].append(row)
            if rung == 4:
                offline_rows.append(row.copy())
    for predicate in (lambda index: dataset.y[index] == 1,
                      lambda index: dataset.y[index] == 0 and dataset.is_hard_adl[index]):
        if any(predicate(trace['index']) for trace in traces):
            continue
        candidates = [position for position, index in enumerate(test_indices) if predicate(index)]
        if not candidates:
            continue
        position = min(candidates, key=lambda value: abs(float(probabilities[value]) - 0.5))
        index, probability, embedding = test_indices[position], float(probabilities[position]), embeddings[position]
        phases = serializer.serialize(dataset.X[index])
        report = format_evidence_report(phases, probability)
        anchors = memory.retrieve_counterfactual_anchors(embedding, k)
        evidence = fusion.fuse(probability, phases, anchors['p_knn'])
        traces.append({'index': int(index), 'subject': dataset.subject_id[index], 'label': int(dataset.y[index]),
                       'hard_adl': bool(dataset.is_hard_adl[index]), 'detector_probability': probability,
                       'route': gate.route(probability), 'report': report, 'anchors': anchors, 'fusion': evidence,
                       'policy': policy.decide(evidence['p_refined']), 'retrospective': True})
    return results, traces, offline_rows, []


def summarize(results, fn_cost=10, fp_cost=1):
    subjects = sorted({row['subject'] for rows in results.values() for row in rows})
    subject_costs = {}
    table = []
    for name in RUNG_NAMES:
        rows = results[name]
        metric = compute_metrics([row['label'] for row in rows], [row['decision'] for row in rows],
                                 [row['probability'] for row in rows], fn_cost, fp_cost)
        subject_costs[name] = [sum(fn_cost * (row['label'] == 1 and row['decision'] == 0) +
                                   fp_cost * (row['label'] == 0 and row['decision'] == 1)
                                   for row in rows if row['subject'] == subject) for subject in subjects]
        metric.update({'name': name, 'escalation_rate': float(np.mean([row['escalated'] for row in rows])),
                       'escalation_std': float(np.std([row['escalated'] for row in rows], ddof=1) if len(rows) > 1 else 0.0),
                       'latency_ms': float(np.mean([row['latency_ms'] for row in rows])),
                       'latency_std_ms': float(np.std([row['latency_ms'] for row in rows], ddof=1) if len(rows) > 1 else 0.0),
                       'clinical_cost_mean': float(np.mean(subject_costs[name])),
                       'clinical_cost_std': float(np.std(subject_costs[name], ddof=1) if len(subject_costs[name]) > 1 else 0.0),
                       'monitor_cost': float(sum(row['intervention_cost'] for row in rows))})
        table.append(metric)
    reference = subject_costs[RUNG_NAMES[0]]
    for item in table:
        item['p_value'] = paired_wilcoxon(subject_costs[item['name']], reference)
    return table


def format_table(table):
    headers = ['Ablation', 'Sensitivity (%)', 'Specificity (%)', 'Macro-F1 (%)', 'Escalation (%)', 'Clinical cost', 'Latency (ms)', 'Wilcoxon p']
    rows = []
    for item in table:
        rows.append([item['name'], f"{item['sensitivity'] * 100:.2f}", f"{item['specificity'] * 100:.2f}",
                     f"{item['macro_f1'] * 100:.2f}", f"{item['escalation_rate'] * 100:.2f}",
                     f"{item['clinical_cost']:.1f}", f"{item['latency_ms']:.3f}", f"{item['p_value']:.4g}"])
    text = '| ' + ' | '.join(headers) + ' |\n| ' + ' | '.join(['---'] * len(headers)) + ' |\n'
    return text + '\n'.join('| ' + ' | '.join(row) + ' |' for row in rows)


def write_latex(table, path):
    lines = [r'\begin{tabular}{lrrrrrrr}', r'\hline',
             r'Method & Sens. (\%) & Spec. (\%) & Macro-F1 (\%) & Esc. (\%) & Cost & ms & $p$ \\', r'\hline']
    for item in table:
        name = item['name'].replace('&', r'\&').replace('_', r'\_')
        lines.append(f"{name} & {item['sensitivity'] * 100:.2f} & {item['specificity'] * 100:.2f} & "
                     f"{item['macro_f1'] * 100:.2f} & {item['escalation_rate'] * 100:.2f} & "
                     f"{item['clinical_cost']:.1f} & {item['latency_ms']:.3f} & {item['p_value']:.4g} " + r'\\')
    lines.extend([r'\hline', r'\end{tabular}'])
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')