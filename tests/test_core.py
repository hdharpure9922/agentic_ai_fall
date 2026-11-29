# make """Lightweight contract tests; these do not run a training experiment."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch

from agents.conformal_gate import ConformalConfidenceGate
from agentic.counterfactual_knn import CounterfactualKNNMemory
from agentic.serializer import BiomechanicalEvidenceSerializer
from agentic.neuro_symbolic_fusion import NeuroSymbolicFusion, combine_masses, probability_mass
from agents.clinical_policy_agent import SimulatedActionPolicy
from evaluation.ablation_ladder import RUNG_NAMES, build_memory, evaluate_fold
from data.dataset_loader import FallDetectionDataset, get_subject_independent_splits, make_windows
from data.preprocess_kfall import preprocess_kfall
from data.preprocess_sisfall import preprocess_sisfall
from models.inception_mamba import InceptionMamba
from models.baselines import DeepConvLSTM, TemporalConvNet, PatchTSTLite


class CoreContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.dataset = FallDetectionDataset(use_synthetic=True)

    def test_conformal_small_sample_and_ties(self):
        gate = ConformalConfidenceGate().calibrate([0.1, 0.9], [0, 1])
        self.assertEqual(gate.route(0), 'ESCALATE_AGENTIC')
        self.assertEqual(gate.route(1), 'ESCALATE_AGENTIC')
        gate.calibrate([0.1] * 99 + [0.9] * 99, [0] * 99 + [1] * 99, 0.01, 0.01)
        self.assertEqual(gate.route(0.1), 'DIRECT_ADL')
        self.assertEqual(gate.route(0.9), 'DIRECT_FALL')

    def test_disjoint_subjects_and_memory(self):
        train, calibration, test = get_subject_independent_splits(self.dataset, ['S01'])
        groups = [set(self.dataset.subject_id[loader.dataset.indices]) for loader in (train, calibration, test)]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        indices = np.asarray(train.dataset.indices)
        embeddings = np.random.default_rng(42).normal(size=(len(indices), 64))
        memory = CounterfactualKNNMemory(embeddings, self.dataset.y[indices], ['summary'] * len(indices),
                                        self.dataset.activity_code[indices], self.dataset.is_hard_adl[indices],
                                        self.dataset.subject_id[indices])
        anchors = memory.retrieve_counterfactual_anchors(embeddings[0])
        self.assertEqual(len(anchors['positive_anchors']), 2)
        self.assertEqual(len(anchors['negative_anchors']), 2)
        self.assertNotIn('S01', memory.subject_ids)
        phases = BiomechanicalEvidenceSerializer().serialize(self.dataset.X[1])
        self.assertGreater(phases['impact']['peak_smv_g'], 3.2)
        result = NeuroSymbolicFusion().fuse(0.5, phases, anchors['p_knn'])
        self.assertGreaterEqual(result['p_refined'], 0)
        self.assertLessEqual(result['p_refined'], 1)

    def test_dempster_shafer_fusion(self):
        first, second = probability_mass(0.8, 0.7), probability_mass(0.2, 0.6)
        combined, conflict = combine_masses(first, second)
        reverse, _ = combine_masses(second, first)
        self.assertAlmostEqual(sum(combined.values()), 1)
        self.assertGreater(conflict, 0)
        for key in combined:
            self.assertAlmostEqual(combined[key], reverse[key])
        fusion = NeuroSymbolicFusion()
        upright = fusion.fuse(0.5, {'post_impact': {'verticality_g': 1}}, 0.5)
        horizontal = fusion.fuse(0.5, {'post_impact': {'verticality_g': 0.1}}, 0.5)
        self.assertLess(upright['p_refined'], 0.5)
        self.assertGreater(horizontal['p_refined'], 0.5)
        with self.assertRaises(ValueError):
            combine_masses(probability_mass(1, 1), probability_mass(0, 1))

    def test_frozen_evaluation_ignores_test_labels(self):
        dataset = FallDetectionDataset(use_synthetic=True)
        train, calibration, test = get_subject_independent_splits(dataset, ['S01'])
        training_indices = np.asarray(train.dataset.indices)
        test_indices = np.asarray(test.dataset.indices[2:6])
        embeddings = np.random.default_rng(42).normal(size=(len(dataset), 64))
        allowed = set(dataset.subject_id[training_indices])
        excluded = set(dataset.subject_id[calibration.dataset.indices]) | {'S01'}
        memory = build_memory(dataset, training_indices, np.full(len(training_indices), 0.5),
                              embeddings[training_indices], BiomechanicalEvidenceSerializer(),
                              allowed_subject_ids=allowed, excluded_subject_ids=excluded)
        training_size = len(memory.labels)
        results, _, frozen, updates = evaluate_fold(dataset, test_indices, np.full(4, 0.5), embeddings[test_indices],
            ConformalConfidenceGate(), memory, NeuroSymbolicFusion(), SimulatedActionPolicy(), 0,
            training_subject_ids=allowed, calibration_subject_ids=excluded - {'S01'})
        rows = results[RUNG_NAMES[-1]]
        self.assertEqual(len(frozen), 4)
        self.assertIn('phase_evidence', rows[0])
        self.assertAlmostEqual(sum(rows[0]['fusion']['combined_mass'].values()), 1)
        self.assertAlmostEqual(frozen[0]['probability'], frozen[0]['fusion']['p_refined'])
        self.assertEqual(len(memory.labels), training_size)
        self.assertEqual(updates, [])
        dataset.y[test_indices] = 1 - dataset.y[test_indices]
        dataset.is_hard_adl[test_indices] = ~dataset.is_hard_adl[test_indices]
        changed_results, _, _, changed_updates = evaluate_fold(dataset, test_indices, np.full(4, 0.5),
            embeddings[test_indices], ConformalConfidenceGate(), memory, NeuroSymbolicFusion(), SimulatedActionPolicy(), 0,
            training_subject_ids=allowed, calibration_subject_ids=excluded - {'S01'})
        self.assertEqual(changed_updates, [])
        for name in RUNG_NAMES:
            self.assertEqual([row['probability'] for row in results[name]],
                             [row['probability'] for row in changed_results[name]])
            self.assertEqual([row['decision'] for row in results[name]],
                             [row['decision'] for row in changed_results[name]])

    def test_held_out_memory_and_feedback_rejected(self):
        dataset = FallDetectionDataset(use_synthetic=True)
        train, calibration, test = get_subject_independent_splits(dataset, ['S01'])
        train_indices = np.asarray(train.dataset.indices)
        test_indices = np.asarray(test.dataset.indices[:2])
        embeddings = np.random.default_rng(42).normal(size=(len(dataset), 64))
        allowed = set(dataset.subject_id[train_indices])
        excluded = set(dataset.subject_id[calibration.dataset.indices]) | {'S01'}
        memory = build_memory(dataset, train_indices, np.full(len(train_indices), 0.5),
                              embeddings[train_indices], BiomechanicalEvidenceSerializer(),
                              allowed_subject_ids=allowed, excluded_subject_ids=excluded)
        for forbidden in (test_indices[0], calibration.dataset.indices[0]):
            contaminated = np.append(train_indices, forbidden)
            with self.assertRaisesRegex(ValueError, 'training subjects only'):
                build_memory(dataset, contaminated, np.full(len(contaminated), 0.5),
                             embeddings[contaminated], BiomechanicalEvidenceSerializer(),
                             allowed_subject_ids=allowed, excluded_subject_ids=excluded)
        with self.assertRaisesRegex(ValueError, 'test feedback is prohibited'):
            evaluate_fold(dataset, test_indices, np.full(2, 0.5), embeddings[test_indices], ConformalConfidenceGate(),
                          memory, NeuroSymbolicFusion(), SimulatedActionPolicy(), 0, online_feedback='oracle-correct',
                          training_subject_ids=allowed, calibration_subject_ids=excluded - {'S01'})

        contaminated = np.append(train_indices, calibration.dataset.indices[0])
        bad_memory = CounterfactualKNNMemory(embeddings[contaminated], dataset.y[contaminated], [''] * len(contaminated),
            dataset.activity_code[contaminated], dataset.is_hard_adl[contaminated], dataset.subject_id[contaminated])
        with self.assertRaisesRegex(ValueError, 'strictly disjoint'):
            evaluate_fold(dataset, test_indices, np.full(2, 0.5), embeddings[test_indices], ConformalConfidenceGate(),
                          bad_memory, NeuroSymbolicFusion(), SimulatedActionPolicy(), 0,
                          training_subject_ids=allowed, calibration_subject_ids=excluded - {'S01'})

    def test_cross_subject_duplicate_windows_rejected(self):
        dataset = FallDetectionDataset(use_synthetic=True)
        subjects = np.unique(dataset.subject_id)
        first = int(np.flatnonzero(dataset.subject_id == subjects[0])[0])
        second = int(np.flatnonzero(dataset.subject_id == subjects[1])[0])
        data = {'X': dataset.X.copy(), 'y': dataset.y, 'subject_id': dataset.subject_id,
            'activity_code': dataset.activity_code, 'is_hard_adl': dataset.is_hard_adl,
            'windowing_scheme': np.asarray('label_independent_sliding_v1')}
        data['X'][second] = data['X'][first]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'duplicate.npz'
            np.savez(path, **data)
            with self.assertRaisesRegex(ValueError, 'Identical IMU windows'):
                FallDetectionDataset(path=path)

    def test_unknown_preprocessing_provenance_rejected(self):
        dataset = FallDetectionDataset(use_synthetic=True)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'unknown.npz'
            np.savez(path, X=dataset.X, y=dataset.y, subject_id=dataset.subject_id)
            with self.assertRaisesRegex(ValueError, 'windowing'):
                FallDetectionDataset(path=path)

    def test_window_selection_does_not_depend_on_label(self):
        signal = np.arange(600 * 6, dtype=np.float32).reshape(600, 6)
        fall_windows = make_windows(signal, True)
        adl_windows = make_windows(signal, False)
        self.assertEqual(len(fall_windows), len(adl_windows))
        for fall, adl in zip(fall_windows, adl_windows):
            np.testing.assert_array_equal(fall, adl)

    def test_missing_post_impact_is_unknown(self):
        window = np.zeros((6, 300))
        window[2] = 1
        window[2, -1] = 5
        phases = BiomechanicalEvidenceSerializer().serialize(window)
        self.assertIsNone(phases['post_impact']['verticality_g'])
        result = NeuroSymbolicFusion().fuse(0.5, phases)
        self.assertEqual(result['masses']['biomechanical']['uncertainty'], 1)

    def test_model_interfaces(self):
        inputs = torch.from_numpy(self.dataset.X[:2])
        for model in (InceptionMamba(), DeepConvLSTM(), TemporalConvNet(), PatchTSTLite()):
            with self.subTest(model=type(model).__name__), torch.no_grad():
                probability, embedding = model.eval()(inputs)
                self.assertEqual(tuple(probability.shape), (2,))
                self.assertEqual(tuple(embedding.shape), (2, 64))
                self.assertTrue(torch.isfinite(probability).all())
                self.assertTrue(torch.all((probability >= 0) & (probability <= 1)))

    def test_real_format_parsers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sisfall = root / 'sisfall'
            sisfall.mkdir()
            (sisfall / 'F01_SA01_R01.txt').write_text('0, 0, 256, 0, 0, 0, 0, 0, 0;\n' * 600, encoding='utf-8')
            sis_file = preprocess_sisfall(sisfall, root / 'sis.npz')
            self.assertEqual(len(FallDetectionDataset(path=sis_file)), 1)
            with np.load(sis_file) as data:
                self.assertEqual(data['X'].shape, (1, 6, 300))
                self.assertEqual(data['subject_id'][0], 'SA01')
                self.assertEqual(data['y'][0], 1)
                self.assertAlmostEqual(float(data['X'][0, 2, 150]), 1.0, places=2)
                self.assertEqual(data['trial_id'][0], 'F01_SA01_R01.txt')
                self.assertEqual(str(data['windowing_scheme']), 'label_independent_sliding_v1')
            kfall = root / 'kfall'
            kfall.mkdir()
            (kfall / 'S01T22R01.csv').write_text('AccX,AccY,AccZ,GyrX,GyrY,GyrZ\n' + '0,0,1,0,0,0\n' * 300, encoding='utf-8')
            k_file = preprocess_kfall(kfall, root / 'k.npz')
            self.assertEqual(len(FallDetectionDataset(path=k_file)), 1)
            with np.load(k_file) as data:
                self.assertEqual(data['X'].shape, (1, 6, 300))
                self.assertEqual(data['subject_id'][0], 'S01')
                self.assertEqual(data['y'][0], 1)
                self.assertEqual(data['trial_id'][0], 'S01T22R01.csv')
                self.assertEqual(str(data['windowing_scheme']), 'label_independent_sliding_v1')

    def test_kfall_subject_is_scoped_to_dataset_root(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'S09' / 'dataset'
            root.mkdir(parents=True)
            recording = 'AccX,AccY,AccZ,GyrX,GyrY,GyrZ\n' + '0,0,1,0,0,0\n' * 300
            (root / 'S01T22R01.csv').write_text(recording, encoding='utf-8')
            output = preprocess_kfall(root, Path(directory) / 'result.npz')
            with np.load(output) as data:
                self.assertEqual(data['subject_id'][0], 'S01')
            conflict = root / 'S02'
            conflict.mkdir()
            (conflict / 'S01T22R01.csv').write_text(recording, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Conflicting KFall subject IDs'):
                preprocess_kfall(root, Path(directory) / 'conflict.npz')


if __name__ == '__main__':
    unittest.main()