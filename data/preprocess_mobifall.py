"""Parse MobiFall/MobiAct accelerometer and gyroscope trial files."""

import re
from pathlib import Path
import numpy as np
from scipy.interpolate import interp1d
from data.dataset_loader import make_windows


def _read_mobifall_axis(path):
    rows = []
    seen_data = False
    with path.open('r', encoding='utf-8-sig', errors='replace') as source:
        for line in source:
            line = line.strip()
            if line == '@DATA':
                seen_data = True
                continue
            if not seen_data or not line or line.startswith('#'):
                continue
            fields = [field.strip() for field in line.split(',')]
            if len(fields) != 4:
                raise ValueError(f'Malformed MobiFall row in {path}: {line[:100]!r}')
            try:
                rows.append([float(field) for field in fields])
            except ValueError:
                raise ValueError(f'Invalid MobiFall value in {path}: {line[:100]!r}') from None
    if not rows:
        raise ValueError(f'No numeric MobiFall samples found in {path}')
    values = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f'Non-finite MobiFall value in {path}')
    order = np.argsort(values[:, 0])
    return values[order]


def preprocess_mobifall(data_path, output_path, sampling_rate=100, window_size=300, stride=150):
    data_path = Path(data_path)
    accel_files = sorted(data_path.rglob('*_acc_*_*.txt'))
    windows, labels, subjects, activities, hard, trials = [], [], [], [], [], []
    fall_codes = {'FOL', 'FKL', 'BSC', 'SDL'}
    hard_adl_codes = {'STU', 'STN', 'SCH', 'CSI', 'CSO'}
    for accel_path in accel_files:
        filename_match = re.match(r'(?P<activity>[A-Za-z]+)_acc_(?P<subject>\d+)_(?P<trial>\d+)\.txt$', accel_path.name, re.I)
        if not filename_match:
            raise ValueError(f'Unexpected MobiFall accelerometer filename: {accel_path}')
        activity = filename_match.group('activity').upper()
        subject = f"M{int(filename_match.group('subject')):02d}"
        trial = filename_match.group('trial')
        gyro_path = accel_path.with_name(accel_path.name.replace('_acc_', '_gyro_'))
        if not gyro_path.is_file():
            raise ValueError(f'Missing gyroscope counterpart for {accel_path}')
        accel = _read_mobifall_axis(accel_path)
        gyro = _read_mobifall_axis(gyro_path)
        accel_times = (accel[:, 0] - accel[0, 0]) * 1e-9
        gyro_times = (gyro[:, 0] - accel[0, 0]) * 1e-9
        if accel_times[-1] <= 0 or not gyro_times.size:
            raise ValueError(f'Degenerate MobiFall trial timestamps: {accel_path}')
        end_time = min(accel_times[-1], gyro_times[-1])
        grid = np.arange(0, end_time + 1.0 / sampling_rate, 1.0 / sampling_rate)
        merged = np.empty((6, len(grid)), dtype=np.float64)
        merged[:3] = np.vstack([interp1d(accel_times, accel[:, axis], kind='linear', bounds_error=False,
                                         fill_value='extrapolate')(grid) for axis in range(1, 4)]) / 9.80665
        merged[3:] = np.vstack([interp1d(gyro_times, gyro[:, axis], kind='linear', bounds_error=False,
                                         fill_value='extrapolate')(grid) for axis in range(1, 4)]) * 180.0 / np.pi
        fall = activity in fall_codes
        if activity not in fall_codes | hard_adl_codes | {'STD', 'WAL', 'JOG', 'JUM'}:
            raise ValueError(f'Unknown MobiFall activity code: {activity}')
        signal = merged.T
        for window in make_windows(signal, fall, window_size, stride):
            windows.append(window)
            labels.append(int(fall))
            subjects.append(subject)
            activities.append(activity)
            hard.append(int(activity in hard_adl_codes))
            trials.append(f'{accel_path.relative_to(data_path).as_posix()}#{trial}')
    if not windows:
        raise ValueError(f'No MobiFall accelerometer trials found under {data_path}')
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, X=np.stack(windows), y=np.asarray(labels), subject_id=np.asarray(subjects),
                        activity_code=np.asarray(activities), is_hard_adl=np.asarray(hard), trial_id=np.asarray(trials),
                        windowing_scheme=np.asarray('label_independent_sliding_v1'))
    return output
