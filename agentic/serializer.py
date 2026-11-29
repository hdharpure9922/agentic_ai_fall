"""Deterministic four-phase IMU evidence in physical units."""

import numpy as np


class BiomechanicalEvidenceSerializer:
    def __init__(self, sampling_rate=100, window_size=300):
        if sampling_rate <= 0 or window_size < 2:
            raise ValueError('Sampling rate and window size must be positive.')
        self.sampling_rate = sampling_rate
        self.window_size = window_size

    def serialize(self, window):
        window = np.asarray(window, dtype=float)
        if window.shape != (6, self.window_size) or not np.isfinite(window).all():
            raise ValueError(f'Expected a finite IMU window shaped (6, {self.window_size}).')
        accel, gyro = window[:3], window[3:]
        magnitude = np.linalg.norm(accel, axis=0)
        peak = int(np.argmax(magnitude))
        rate = self.sampling_rate

        def segment(start, end):
            left = max(0, min(self.window_size, peak + int(round(start * rate))))
            right = max(0, min(self.window_size, peak + int(round(end * rate))))
            return slice(left, right) if right > left else None

        pre = segment(-1.2, -0.25)
        descent = segment(-0.25, 0)
        impact = segment(-0.1, 0.2)
        g_pre = np.mean(accel[:, :60], axis=1)
        post_start = peak + int(round(0.35 * rate))
        post_end = max(post_start + 1, self.window_size - int(round(0.7 * rate)))
        post_window = accel[:, post_start:min(post_end, self.window_size)]
        g_post = np.mean(post_window, axis=1) if post_window.shape[1] else np.zeros(3)
        jerk = np.linalg.norm(np.diff(accel, axis=1, prepend=accel[:, :1]) * rate, axis=0)
        post = slice(post_start, min(post_end, self.window_size)) if post_end > post_start else None
        if post_window.shape[1] and np.linalg.norm(g_pre) > 1e-6:
            denominator = np.linalg.norm(g_pre) * np.linalg.norm(g_post) + 1e-6
            cos_tilt = float(np.dot(g_pre, g_post) / denominator) if np.linalg.norm(g_post) > 1e-6 else 0.0
            cos_tilt = float(np.clip(cos_tilt, -1.0, 1.0))
            tilt_angle_deg = float(np.degrees(np.arccos(cos_tilt)))
        else:
            cos_tilt = None
            tilt_angle_deg = None
        post_smv = magnitude[post_start:min(post_end, self.window_size)]
        post_stasis_var = float(np.var(post_smv)) if post_smv.size else None
        return {'peak_index': peak, 'peak_time_s': peak / rate,
                'orientation': {'tilt_angle_deg': tilt_angle_deg, 'post_upright_cos': cos_tilt,
                                'post_stasis_var': post_stasis_var},
                'pre_impact': {'angular_velocity_variance_deg2_s2': float(np.var(gyro[:, pre], axis=1).sum()) if pre else None},
                'free_fall': {'min_smv_g': float(np.min(magnitude[descent])) if descent else None},
                'impact': {'peak_smv_g': float(np.max(magnitude[impact])),
                           'max_jerk_g_s': float(np.max(jerk[impact]))},
                'post_impact': {'verticality_g': (float(abs(np.mean(accel[2, post])))
                                                   if post is not None and post.stop > post.start
                                                   and np.isfinite(accel[2, post]).all() else None),
                                'movement_variance_g2': (float(np.var(accel[:, post], axis=1).mean())
                                                         if post is not None and post.stop > post.start
                                                         and np.isfinite(accel[:, post]).all() else None)}}


def format_evidence_report(phases, p_fall):
    def value(number, unit):
        return f'{number:.3f} {unit}' if number is not None else 'unavailable'
    return (f"P(fall)={float(p_fall):.3f}; peak at {phases['peak_time_s']:.2f} s\n"
            f"Phase 1 Pre-Impact Sway: angular velocity variance="
            f"{value(phases['pre_impact']['angular_velocity_variance_deg2_s2'], '(deg/s)^2')}\n"
            f"Phase 2 Free-Fall Descent: minimum SMV={value(phases['free_fall']['min_smv_g'], 'g')}\n"
            f"Phase 3 Impact Shock: peak={value(phases['impact']['peak_smv_g'], 'g')}; "
            f"jerk={value(phases['impact']['max_jerk_g_s'], 'g/s')}\n"
            f"Phase 4 Post-Impact Stasis: verticality={value(phases['post_impact']['verticality_g'], 'g')}; "
            f"movement variance={value(phases['post_impact']['movement_variance_g2'], 'g^2')}")