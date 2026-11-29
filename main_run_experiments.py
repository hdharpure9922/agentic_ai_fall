"""Run subject-disjoint LOSO experiments and export reproducible artifacts."""

import argparse
import json
import platform
import random
from pathlib import Path
import numpy as np
import torch
import yaml
from agents.conformal_gate import ConformalConfidenceGate
from agentic.neuro_symbolic_fusion import NeuroSymbolicFusion
from agents.clinical_policy_agent import SimulatedActionPolicy
from data.dataset_loader import FallDetectionDataset, get_subject_independent_splits
from data.preprocess_sisfall import preprocess_sisfall
from data.preprocess_kfall import preprocess_kfall
from data.preprocess_mobifall import preprocess_mobifall
from evaluation.ablation_ladder import (RUNG_NAMES, predict_loader, build_memory, evaluate_fold,
                                         summarize, format_table, write_latex)
from evaluation.metrics import compute_metrics
from evaluation.plot_jbhi_figures import plot_figures
from agentic.serializer import BiomechanicalEvidenceSerializer
from models.inception_mamba import InceptionMamba
from models.baselines import (DeepConvLSTM, TemporalConvNet, PatchTSTLite,
                              OneDResNet, VanillaMamba)


def train_model(model, loader, device, epochs, learning_rate):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=learning_rate * 0.05)

    def focal_loss(probabilities, labels, gamma=2.0, alpha_pos=0.75):
        probabilities = probabilities.clamp(1e-7, 1 - 1e-7)
        binary_cross_entropy = -(alpha_pos * labels * torch.log(probabilities) +
                                 (1 - alpha_pos) * (1 - labels) * torch.log(1 - probabilities))
        modulation = (alpha_pos * labels * (1 - probabilities).pow(gamma) +
                      (1 - alpha_pos) * (1 - labels) * probabilities.pow(gamma))
        return (modulation * binary_cross_entropy).mean()

    for epoch in range(epochs):
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            inputs, labels = batch['x'].to(device), batch['y'].to(device)
            optimizer.zero_grad(set_to_none=True)
            probabilities, _ = model(inputs)
            loss = focal_loss(probabilities, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += float(loss.detach()) * len(labels)
            count += len(labels)
        scheduler.step()
        print(f"  epoch {epoch + 1}/{epochs}: loss={total / count:.4f}")
    return model


def print_trace(title, trace):
    print(f"\n--- {title}: subject={trace['subject']} activity index={trace['index']} route={trace['route']} ---")
    if trace.get('retrospective'):
        print('Retrospective ungated demonstration; this fusion did not affect the measured decision.')
    print(trace['report'])
    for key in ('positive_anchors', 'negative_anchors'):
        print(f"{key}:")
        for anchor in trace['anchors'][key]:
            print(f"  {anchor['subject_id']} {anchor['activity']} cosine={anchor['similarity']:.3f}: {anchor['summary']}")
    evidence = trace['fusion']
    print(f"Evidence fusion: score={evidence['p_refined']:.3f}; {evidence['rationale']}")
    print(f"Source masses: {evidence['masses']}; combined: {evidence['combined_mass']}; conflict: {evidence['conflict']}")
    print(f"Policy: {trace['policy']['action']}; risks={trace['policy']['expected_risks']}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default=str(Path(__file__).parent / 'configs' / 'default_config.yaml'))
    parser.add_argument('--use_synthetic', action='store_true', help='Use generated IMU signals instead of real recordings.')
    parser.add_argument('--dataset', choices=['sisfall', 'kfall', 'mobifall'], default='sisfall')
    parser.add_argument('--data_path', help='Directory containing raw recordings, or a preprocessed NPZ file.')
    parser.add_argument('--folds', type=int, default=5, help='Number of LOSO test subjects; 0 means all subjects.')
    parser.add_argument('--epochs', type=int, help='Override epochs; synthetic defaults to 2 for a fast smoke run.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda', 'xpu'], default='auto')
    parser.add_argument('--online-feedback', choices=['none'], default='none',
                        help='LOSO uses frozen training-only memory; test feedback is prohibited.')
    parser.add_argument('--benchmark-baselines', action='store_true', help='Also train and evaluate three baseline models per fold.')
    parser.add_argument('--results_dir', help='Override output directory.')
    return parser.parse_args()


def main():
    args = parse_args()
    with open(args.config, encoding='utf-8') as config_file:
        config = yaml.safe_load(config_file)
    if args.folds < 0 or (args.epochs is not None and args.epochs < 1):
        raise ValueError('folds must be non-negative and epochs must be positive.')
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable.')
    if args.device == 'xpu' and not hasattr(torch, 'xpu'):
        raise RuntimeError('PyTorch XPU requested but unavailable.')
    if args.device == 'xpu' and not torch.xpu.is_available():
        raise RuntimeError('PyTorch XPU requested but no Intel device is available.')
    if args.device == 'auto':
        if hasattr(torch, 'xpu') and torch.xpu.is_available():
            device = torch.device('xpu')
        elif torch.cuda.is_available():
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(args.device)
    output = Path(args.results_dir or config['paths']['results'])
    output.mkdir(parents=True, exist_ok=True)
    data_config, model_config = config['data'], config['model']
    if args.use_synthetic:
        dataset = FallDetectionDataset(use_synthetic=True, seed=args.seed,
            subjects=data_config['synthetic_subjects'], samples_per_subject=data_config['synthetic_samples_per_subject'])
    else:
        if not args.data_path:
            raise ValueError('Provide --data_path for real data, or select --use_synthetic.')
        path = Path(args.data_path)
        if path.suffix.lower() != '.npz':
            if args.dataset == 'sisfall':
                preprocess = preprocess_sisfall
                path = preprocess(path, output / f'{args.dataset}_preprocessed.npz', data_config['window_size'], data_config['stride'])
            elif args.dataset == 'kfall':
                preprocess = preprocess_kfall
                path = preprocess(path, output / f'{args.dataset}_preprocessed.npz', data_config['window_size'], data_config['stride'])
            else:
                preprocess = preprocess_mobifall
                path = preprocess(path, output / f'{args.dataset}_preprocessed.npz', data_config['sampling_rate'], data_config['window_size'], data_config['stride'])
        dataset = FallDetectionDataset(path=path)
    subjects = sorted(set(dataset.subject_id))
    binary_subjects = sorted(subject for subject in subjects
                            if set(dataset.y[dataset.subject_id == subject]) == {0, 1})
    adl_only_subjects = sorted(set(subjects) - set(binary_subjects))
    if adl_only_subjects:
        print(f'LOSO test subjects with no fall windows (elderly/ADL-only coverage): {adl_only_subjects}')
    # SisFall elderly SE subjects and MobiFall ADL-only subjects can be held out.
    # The class-complete training/calibration requirement is enforced by
    # get_subject_independent_splits; test folds may contain either class alone.
    subjects = sorted(subjects)
    if args.folds > len(subjects):
        raise ValueError(f'Requested {args.folds} folds but only {len(subjects)} subjects exist; use --folds 0 for all.')
    test_subjects = subjects if args.folds == 0 else subjects[:args.folds]
    epochs = args.epochs if args.epochs is not None else (min(2, model_config['epochs']) if args.use_synthetic else model_config['epochs'])
    print(f"Device={device}; subjects={len(subjects)}; LOSO folds={len(test_subjects)}; epochs={epochs}; seed={args.seed}")
    print('Conformal bounds apply to direct routes under class-conditional exchangeability, not the full agentic system.')
    print('Monitoring assumes perfect downstream resolution; monitoring costs are reported separately from 10*FN+FP.')
    print('Strict LOSO: calibration and test subjects are excluded from the frozen training memory.')
    fusion = NeuroSymbolicFusion(**config.get('fusion', {}))
    policy = SimulatedActionPolicy(**config['policy'])
    all_results = {name: [] for name in RUNG_NAMES}
    all_traces, fold_metadata, all_offline_rows, all_updates = [], [], [], []
    baseline_results = {name: [] for name in ('DeepConvLSTM', 'TCN', 'PatchTST-Lite', '1D-ResNet', 'Vanilla-Mamba')}
    for fold, subject in enumerate(test_subjects):
        print(f'\nLOSO fold {fold + 1}/{len(test_subjects)}: test={subject}')
        train_loader, cal_loader, test_loader = get_subject_independent_splits(dataset, [subject],
            batch_size=model_config['batch_size'], seed=args.seed + fold)
        train_subjects = set(dataset.subject_id[train_loader.dataset.indices])
        cal_subjects = set(dataset.subject_id[cal_loader.dataset.indices])
        test_subject_set = set(dataset.subject_id[test_loader.dataset.indices])
        if (train_subjects & cal_subjects or train_subjects & test_subject_set or cal_subjects & test_subject_set
                or test_subject_set != {subject}):
            raise RuntimeError('Training, calibration, and test subjects must be strictly disjoint.')
        model = InceptionMamba(10, model_config['latent_dim'],
                               model_config['ssm_state_dim'], model_config['dropout'])
        train_model(model, train_loader, device, epochs, model_config['lr'])
        train_idx, train_prob, train_z, _ = predict_loader(model, train_loader, device)
        cal_idx, cal_prob, _, _ = predict_loader(model, cal_loader, device)
        test_idx, test_prob, test_z, latency = predict_loader(model, test_loader, device)
        gate = ConformalConfidenceGate().calibrate(cal_prob, dataset.y[cal_idx], **config['conformal'])
        memory = build_memory(dataset, train_idx, train_prob, train_z, BiomechanicalEvidenceSerializer(data_config['sampling_rate']),
                              allowed_subject_ids=train_subjects, excluded_subject_ids=cal_subjects | test_subject_set)
        fold_results, traces, offline_rows, updates = evaluate_fold(dataset, test_idx, test_prob, test_z, gate, memory,
            fusion, policy, latency, config['memory']['k_neighbors'], online_feedback=args.online_feedback,
            training_subject_ids=train_subjects, calibration_subject_ids=cal_subjects)
        for name in RUNG_NAMES:
            all_results[name].extend(fold_results[name])
        all_traces.extend(traces)
        all_offline_rows.extend(offline_rows)
        all_updates.extend(updates)
        fold_metadata.append({'test_subject': subject, 'train_subjects': sorted(train_subjects),
                              'calibration_subjects': sorted(cal_subjects),
                              'memory_subjects': sorted(set(memory.subject_ids)), 'memory_size': len(memory.labels),
                              'train_windows': len(train_idx), 'calibration_windows': len(cal_idx),
                              'test_windows': len(test_idx),
                              't_low': gate.t_low if np.isfinite(gate.t_low) else None,
                              't_high': gate.t_high if np.isfinite(gate.t_high) else None,
                              'calibration_falls': int(dataset.y[cal_idx].sum()),
                              'calibration_adls': int((dataset.y[cal_idx] == 0).sum())})
        if args.benchmark_baselines:
            for name, cls in [('DeepConvLSTM', DeepConvLSTM), ('TCN', TemporalConvNet),
                              ('PatchTST-Lite', PatchTSTLite), ('1D-ResNet', OneDResNet),
                              ('Vanilla-Mamba', VanillaMamba)]:
                print(f'  Training baseline: {name}')
                baseline = train_model(cls(10, model_config['latent_dim'], model_config['dropout']),
                                       train_loader, device, epochs, model_config['lr'])
                idx, prob, _, baseline_latency = predict_loader(baseline, test_loader, device)
                baseline_results[name].extend([{'label': int(dataset.y[item]), 'probability': float(prediction),
                    'decision': policy.decide(prediction)['triage_decision'], 'latency_ms': baseline_latency}
                    for item, prediction in zip(idx, prob)])
    table = summarize(all_results, policy.fn_cost, policy.fp_cost)
    print('\n' + format_table(table))
    print('\nMonitoring intervention costs (separate from clinical cost): ' +
          ', '.join(f"{item['name']}={item['monitor_cost']:.2f}" for item in table))
    write_latex(table, output / 'jbhi_ablation_table.tex')
    plot_figures(all_results, table, output / 'figures', policy.fn_cost, policy.fp_cost)
    with (output / 'predictions.json').open('w', encoding='utf-8') as file:
        json.dump({'folds': fold_metadata, 'results': all_results, 'metrics': table,
                   'online_feedback': args.online_feedback,
                   'offline_full_predictions': all_offline_rows, 'feedback_updates': all_updates,
                   'config': config, 'seed': args.seed, 'epochs': epochs, 'synthetic': args.use_synthetic,
                   'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                                   'torch': str(torch.__version__), 'device': str(device)}},
                  file, indent=2, allow_nan=True)
    if args.benchmark_baselines:
        comparison = {}
        for name, rows in baseline_results.items():
            comparison[name] = compute_metrics([row['label'] for row in rows], [row['decision'] for row in rows],
                                               [row['probability'] for row in rows], policy.fn_cost, policy.fp_cost)
            comparison[name]['latency_ms'] = float(np.mean([row['latency_ms'] for row in rows]))
        (output / 'baseline_metrics.json').write_text(json.dumps(comparison, indent=2), encoding='utf-8')
        comparison = {'InceptionMamba': table[0], **comparison}
        headings = '| Model | Sensitivity (%) | Specificity (%) | Macro-F1 (%) | Clinical cost | Latency (ms) |'
        report = [headings, '| --- | --- | --- | --- | --- | --- |']
        latex = [r'\begin{tabular}{lrrrrr}', r'\hline',
                 r'Model & Sens. (\%) & Spec. (\%) & Macro-F1 (\%) & Cost & ms \\', r'\hline']
        for name, item in comparison.items():
            values = [f"{item['sensitivity'] * 100:.2f}", f"{item['specificity'] * 100:.2f}",
                      f"{item['macro_f1'] * 100:.2f}", f"{item['clinical_cost']:.1f}", f"{item['latency_ms']:.3f}"]
            report.append('| ' + ' | '.join([name] + values) + ' |')
            latex.append(' & '.join([name] + values) + r' \\')
        latex.extend([r'\hline', r'\end{tabular}'])
        (output / 'baseline_table.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
        (output / 'baseline_table.tex').write_text('\n'.join(latex) + '\n', encoding='utf-8')
        print('\n' + '\n'.join(report))
    for title, predicate in [('Borderline Hard ADL', lambda trace: trace['hard_adl'] and trace['label'] == 0),
                             ('Borderline Fall', lambda trace: trace['label'] == 1)]:
        candidates = [trace for trace in all_traces if predicate(trace)]
        if candidates:
            print_trace(title, min(candidates, key=lambda trace: abs(trace['detector_probability'] - 0.5)))
        else:
            print(f'\n{title}: no escalated example available in these test folds.')
    print(f'\nArtifacts: {output.resolve()}')


if __name__ == '__main__':
    main()