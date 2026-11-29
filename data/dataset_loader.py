"""Dataset, reproducible synthetic IMU signals and subject-disjoint splits."""

import hashlib
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset


def make_windows(signal, is_fall, window_size=300, stride=150):
    """Use identical sliding-window selection for every class."""
    signal = np.asarray(signal, dtype=np.float32)
    if signal.ndim != 2 or signal.shape[1] != 6 or not len(signal):
        raise ValueError("Expected a non-empty time-by-6 IMU recording.")
    if len(signal) < window_size:
        signal = np.pad(signal, ((0, window_size - len(signal)), (0, 0)), mode="edge")
    starts = range(0, len(signal) - window_size + 1, stride)
    return [signal[start:start + window_size].T.copy() for start in starts]


def synthetic_data(subjects=6, samples_per_subject=24, seed=42, window_size=300):
    if subjects < 3 or samples_per_subject < 4:
        raise ValueError("Synthetic data require at least three subjects and four samples each.")
    rng = np.random.default_rng(seed)
    times = np.arange(window_size) / 100.0
    all_x, all_y, all_subject, all_activity, all_hard, all_trials = [], [], [], [], [], []
    for subject in range(subjects):
        subject_scale = rng.uniform(0.85, 1.15)
        for sample in range(samples_per_subject):
            kind = sample % 4
            fall, hard = kind in (2, 3), kind == 1
            center = rng.uniform(1.35, 1.65)
            signal = rng.normal(0, 0.035, (6, window_size))
            signal[2] += 1.0
            signal[:3] += rng.normal(0, 0.025, (3, 1))
            if fall or hard:
                impact = np.exp(-0.5 * ((times - center) / rng.uniform(0.025, 0.055)) ** 2)
                signal[2] += subject_scale * rng.uniform(3.4, 5.2) * impact
                signal[3:6] += rng.normal(0, 100, (3, 1)) * np.exp(-0.5 * ((times - center + 0.15) / 0.18) ** 2)
                if fall:
                    descent = (times > center - 0.22) & (times < center - 0.06)
                    signal[:3, descent] *= 0.2
                    after = times > center + 0.25
                    signal[2, after] -= 0.9
                    signal[0, after] += 0.95
                else:
                    signal[0] += 0.15 * np.sin(12 * times) * np.exp(-0.5 * ((times - center - 0.35) / 0.25) ** 2)
            else:
                signal[0] += 0.15 * np.sin(2 * np.pi * rng.uniform(0.7, 1.5) * times)
                signal[3] += 15 * np.sin(2 * np.pi * times)
            all_x.append(signal.astype(np.float32))
            all_y.append(int(fall))
            all_subject.append(f"S{subject + 1:02d}")
            all_activity.append("FALL" if fall else "HARD_ADL" if hard else "ADL")
            all_hard.append(int(hard))
            all_trials.append(f'S{subject + 1:02d}-trial-{sample:04d}')
    return dict(X=np.stack(all_x), y=np.asarray(all_y), subject_id=np.asarray(all_subject),
                activity_code=np.asarray(all_activity), is_hard_adl=np.asarray(all_hard), trial_id=np.asarray(all_trials))


class FallDetectionDataset(Dataset):
    def __init__(self, path=None, use_synthetic=False, seed=42, subjects=6, samples_per_subject=24):
        if use_synthetic:
            data = synthetic_data(subjects, samples_per_subject, seed)
        elif path:
            with np.load(path, allow_pickle=False) as archive:
                data = {key: archive[key] for key in archive.files}
            scheme = data.get('windowing_scheme')
            if scheme is None or np.asarray(scheme).shape != () or str(scheme) != 'label_independent_sliding_v1':
                raise ValueError('Preprocessed NPZ must declare label_independent_sliding_v1 windowing; reprocess raw data or verify its provenance.')
        else:
            raise ValueError("Provide a preprocessed NPZ path or use_synthetic=True.")
        self.X = np.asarray(data['X'], dtype=np.float32)
        self.y = np.asarray(data['y'], dtype=np.int64)
        self.subject_id = np.char.upper(np.char.strip(np.asarray(data['subject_id']).astype(str)))
        self.activity_code = np.asarray(data.get('activity_code', np.full(len(self.y), 'UNKNOWN'))).astype(str)
        self.is_hard_adl = np.asarray(data.get('is_hard_adl', np.zeros(len(self.y))), dtype=bool)
        self.trial_id = np.asarray(data['trial_id']).astype(str) if 'trial_id' in data else None
        if self.X.ndim != 3 or self.X.shape[1:] != (6, 300):
            raise ValueError("Expected X with shape (N, 6, 300).")
        if any(len(value) != len(self.y) for value in (self.X, self.subject_id, self.activity_code, self.is_hard_adl)):
            raise ValueError("All dataset arrays must have the same number of rows.")
        if self.trial_id is not None and (len(self.trial_id) != len(self.y) or np.any(self.trial_id == '')):
            raise ValueError('Trial identifiers must be nonempty and match the dataset length.')
        if not np.isfinite(self.X).all() or not np.isin(self.y, [0, 1]).all():
            raise ValueError("Features must be finite and labels binary.")
        if np.isin(self.subject_id, ['', 'NONE', 'NULL', 'NAN']).any():
            raise ValueError('Subject identifiers must be present for every window.')
        seen = {}
        for index, window in enumerate(self.X):
            fingerprint = hashlib.blake2b(window.tobytes(), digest_size=16).digest()
            previous = seen.get(fingerprint)
            if previous is not None and self.subject_id[index] != self.subject_id[previous] and np.array_equal(window, self.X[previous]):
                raise ValueError('Identical IMU windows have different subject IDs; check for duplicated or mislabeled data.')
            if previous is None:
                seen[fingerprint] = index

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        return {'x': torch.from_numpy(self.X[index]), 'y': torch.tensor(self.y[index], dtype=torch.float32),
                'subject_id': self.subject_id[index], 'activity_code': self.activity_code[index],
                'is_hard_adl': bool(self.is_hard_adl[index]), 'index': index}


def compute_10ch_kinematics(x):
    """Expand (6,T) or (N,6,T) IMU data into ten kinematic channels."""
    if not torch.is_tensor(x):
        raise TypeError("compute_10ch_kinematics requires a torch tensor")
    if x.dim() == 2:
        if x.shape[0] != 6:
            raise ValueError("Expected (6,T) IMU tensor")
        acc, gyro = x[:3], x[3:]
        smv_acc = torch.norm(acc, p=2, dim=0, keepdim=True)
        smv_gyro = torch.norm(gyro, p=2, dim=0, keepdim=True)
        jerk = torch.zeros_like(smv_acc)
        jerk[:, 1:] = torch.norm(acc[:, 1:] - acc[:, :-1], p=2, dim=0, keepdim=True) * 100.0
        g_ref = torch.mean(acc[:, :50], dim=1, keepdim=True)
        cos_tilt = torch.sum(acc * g_ref, dim=0, keepdim=True) / (
            torch.norm(acc, p=2, dim=0, keepdim=True) * torch.norm(g_ref, p=2) + 1e-6)
        return torch.cat((acc, gyro, smv_acc, smv_gyro, jerk, cos_tilt), dim=0)
    if x.dim() == 3:
        if x.shape[1] != 6:
            raise ValueError("Expected (N,6,T) IMU tensor")
        acc, gyro = x[:, :3, :], x[:, 3:, :]
        smv_acc = torch.norm(acc, p=2, dim=1, keepdim=True)
        smv_gyro = torch.norm(gyro, p=2, dim=1, keepdim=True)
        jerk = torch.zeros_like(smv_acc)
        jerk[:, :, 1:] = torch.norm(acc[:, :, 1:] - acc[:, :, :-1], p=2, dim=1, keepdim=True) * 100.0
        g_ref = torch.mean(acc[:, :, :50], dim=2, keepdim=True)
        cos_tilt = torch.sum(acc * g_ref, dim=1, keepdim=True) / (
            torch.norm(acc, p=2, dim=1, keepdim=True) * torch.norm(g_ref, p=2, dim=1, keepdim=True) + 1e-6)
        return torch.cat((acc, gyro, smv_acc, smv_gyro, jerk, cos_tilt), dim=1)
    raise ValueError("Expected (6,T) or (N,6,T) IMU tensor")


def get_subject_independent_splits(dataset, test_subject_ids, cal_ratio=0.2, batch_size=32, seed=42):
    if not 0 < cal_ratio < 1:
        raise ValueError("cal_ratio must be between zero and one.")
    test_subjects = {str(subject).strip().upper() for subject in test_subject_ids}
    all_subjects = set(dataset.subject_id)
    if not test_subjects or not test_subjects <= all_subjects:
        raise ValueError("Test subjects must be present in the dataset.")
    remaining = sorted(all_subjects - test_subjects)
    if len(remaining) < 2:
        raise ValueError("At least two non-test subjects are needed for training and calibration.")
    rng = np.random.default_rng(seed)
    remaining = list(rng.permutation(remaining))
    count = min(len(remaining) - 1, max(1, round(len(remaining) * cal_ratio)))
    cal_subjects, train_subjects = None, None
    for cal_count in range(count, len(remaining)):
        for attempt in range(512):
            order = remaining if attempt == 0 else list(rng.permutation(remaining))
            candidate_cal, candidate_train = set(order[:cal_count]), set(order[cal_count:])
            cal_labels = set(dataset.y[np.isin(dataset.subject_id, list(candidate_cal))])
            train_labels = set(dataset.y[np.isin(dataset.subject_id, list(candidate_train))])
            if cal_labels == {0, 1} and train_labels == {0, 1}:
                cal_subjects, train_subjects = candidate_cal, candidate_train
                break
        if cal_subjects is not None:
            break
    if cal_subjects is None:
        raise ValueError("Cannot find disjoint training and calibration subjects containing both classes.")
    def indices(subjects):
        return np.flatnonzero(np.isin(dataset.subject_id, list(subjects))).tolist()
    train_idx, cal_idx, test_idx = map(indices, (train_subjects, cal_subjects, test_subjects))
    generator = torch.Generator().manual_seed(seed)
    return (DataLoader(Subset(dataset, train_idx), batch_size=batch_size, shuffle=True, generator=generator),
            DataLoader(Subset(dataset, cal_idx), batch_size=batch_size, shuffle=False),
            DataLoader(Subset(dataset, test_idx), batch_size=batch_size, shuffle=False))