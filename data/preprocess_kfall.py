"""Convert named-column KFall CSV recordings to physical-unit windows."""

import csv
import re
from pathlib import Path
import numpy as np
from data.dataset_loader import make_windows


def preprocess_kfall(data_path, output_path, window_size=300, stride=150):
    windows, labels, subjects, activities, hard, trials = [], [], [], [], [], []
    for path in sorted(Path(data_path).rglob('*.csv')):
        relative = path.relative_to(data_path)
        subject_codes = {match.group(1) for part in relative.parts
                         for match in re.finditer(r'(?<![A-Z0-9])S(\d{2})(?=T|[^0-9]|$)', part, re.I)}
        task_match = re.search(r'T(?:ASK)?[_-]?(\d{2})', path.stem, re.I)
        if not subject_codes or not task_match:
            continue
        if len(subject_codes) != 1:
            raise ValueError(f'Conflicting KFall subject IDs in {relative}')
        subject = 'S' + next(iter(subject_codes))
        task = int(task_match.group(1))
        if not 1 <= int(subject[1:]) <= 99 or not 1 <= task <= 36:
            continue
        with path.open('r', encoding='utf-8-sig', newline='') as source:
            reader = csv.DictReader(source)
            if not reader.fieldnames:
                raise ValueError(f"Missing CSV header in {path}")
            columns = {re.sub(r'[^a-z0-9]', '', name.lower()): name for name in reader.fieldnames}
            names = []
            for choices in [('accx', 'accelerometerx'), ('accy', 'accelerometery'), ('accz', 'accelerometerz'),
                            ('gyrx', 'gyrox', 'gyroscopex'), ('gyry', 'gyroy', 'gyroscopey'), ('gyrz', 'gyroz', 'gyroscopez')]:
                key = next((columns[name] for name in choices if name in columns), None)
                if key is None:
                    raise ValueError(f"Missing {choices[0]} column in {path}; found {reader.fieldnames}")
                names.append(key)
            try:
                rows = [[float(row[name]) for name in names] for row in reader]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid IMU value in {path}") from exc
        if not rows:
            raise ValueError(f"No IMU samples found in {path}")
        fall = task >= 22
        for window in make_windows(np.asarray(rows), fall, window_size, stride):
            windows.append(window)
            labels.append(int(fall))
            subjects.append(subject)
            activities.append(f'T{task:02d}')
            hard.append(int(not fall and np.linalg.norm(window[:3], axis=0).max() > 3.2))
            trials.append(path.relative_to(data_path).as_posix())
    if not windows:
        raise ValueError(f"No recognised KFall CSV recordings under {data_path}")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, X=np.stack(windows), y=np.asarray(labels), subject_id=np.asarray(subjects),
                        activity_code=np.asarray(activities), is_hard_adl=np.asarray(hard), trial_id=np.asarray(trials),
                        windowing_scheme=np.asarray('label_independent_sliding_v1'))
    return output