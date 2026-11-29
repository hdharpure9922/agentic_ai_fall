"""Convert SisFall recordings to physical-unit, subject-labelled windows.

ADXL345: +/-16 g at 13 bits; ITG3200: +/-2000 deg/s at 16 bits.
Gravity is retained for posture estimation; ``remove_gravity`` is available
for experiments that do not use the orientation-dependent evidence agent.
"""

import re
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly, butter, sosfiltfilt
from data.dataset_loader import make_windows


def preprocess_sisfall(data_path, output_path, window_size=300, stride=150, remove_gravity=False):
    windows, labels, subjects, activities, hard, trials = [], [], [], [], [], []
    for path in sorted(Path(data_path).rglob('*.txt')):
        if path.name.lower().startswith(('readme', 'desktop')):
            continue
        match = re.search(r'(D(?:0[1-9]|1[0-9])|F(?:0[1-9]|1[0-5]))[_-](SA(?:0[1-9]|1[0-9]|2[0-3])|SE(?:0[1-9]|1[0-5]))[_-]?R?(\d{2})?', path.stem, re.I)
        if not match:
            continue
        activity, subject = match.group(1).upper(), match.group(2).upper()
        rows = []
        with path.open('r', encoding='utf-8-sig', errors='replace') as source:
            for line_number, line in enumerate(source, start=1):
                line = line.strip()
                if not line:
                    continue
                fields = line.replace(';', ' ').replace(',', ' ').split()
                if len(fields) < 6:
                    raise ValueError(f"Malformed row {line_number} in {path}: expected at least 6 values")
                try:
                    rows.append([float(value) for value in fields[:6]])
                except ValueError:
                    raise ValueError(f"Invalid sensor row {line_number} in {path}: {line[:100]!r}") from None
        if not rows:
            raise ValueError(f"No IMU samples found in {path}")
        signal = np.asarray(rows, dtype=np.float64)
        if not np.isfinite(signal).all():
            raise ValueError(f"Non-finite sensor value in {path}")
        signal[:, :3] *= 32.0 / 8192.0
        signal[:, 3:6] *= 4000.0 / 65536.0
        signal = resample_poly(signal, 1, 2, axis=0)
        if remove_gravity:
            sos = butter(2, 0.3, btype='highpass', fs=100, output='sos')
            signal[:, :3] = sosfiltfilt(sos, signal[:, :3], axis=0)
        fall = activity.startswith('F')
        for window in make_windows(signal, fall, window_size, stride):
            windows.append(window)
            labels.append(int(fall))
            subjects.append(subject)
            activities.append(activity)
            hard.append(int(activity in {'D11', 'D13', 'D18'}))
            trials.append(path.relative_to(data_path).as_posix())
    if not windows:
        raise ValueError(f"No recognised SisFall .txt recordings under {data_path}")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, X=np.stack(windows), y=np.asarray(labels), subject_id=np.asarray(subjects),
                        activity_code=np.asarray(activities), is_hard_adl=np.asarray(hard), trial_id=np.asarray(trials),
                        windowing_scheme=np.asarray('label_independent_sliding_v1'))
    return output