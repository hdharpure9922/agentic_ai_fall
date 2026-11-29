"""Class-conditional split conformal routing with conservative tie handling."""

import math
import numpy as np


class ConformalConfidenceGate:
    """Control class-conditional direct-route errors under exchangeability.

    Bounds are marginal over the random calibration and future examples, not
    conditional guarantees for each fitted calibration set or for new subjects.
    """

    def __init__(self):
        self.t_low = -math.inf
        self.t_high = math.inf

    def calibrate(self, cal_probs, cal_labels, alpha_fn=0.01, alpha_fp=0.03):
        if not (0 <= alpha_fn < 1 and 0 <= alpha_fp < 1):
            raise ValueError("Risk levels must be in [0, 1).")
        probs, labels = list(cal_probs), list(cal_labels)
        if len(probs) != len(labels) or not probs:
            raise ValueError("Calibration probabilities and labels must have equal nonzero length.")
        if any(not math.isfinite(float(p)) or not 0 <= float(p) <= 1 for p in probs):
            raise ValueError("Probabilities must be finite values in [0, 1].")
        if any(int(y) != y or int(y) not in (0, 1) for y in labels):
            raise ValueError("Labels must be binary.")
        positives = sorted(float(p) for p, y in zip(probs, labels) if int(y) == 1)
        negatives = sorted(float(p) for p, y in zip(probs, labels) if int(y) == 0)
        if not positives or not negatives:
            raise ValueError("Calibration requires examples from both classes.")
        fall_rank = min(len(positives), math.floor(alpha_fn * (len(positives) + 1)))
        adl_rank = min(len(negatives), math.floor(alpha_fp * (len(negatives) + 1)))
        low = math.nextafter(positives[fall_rank - 1], -math.inf) if fall_rank else -math.inf
        high = math.nextafter(negatives[-adl_rank], math.inf) if adl_rank else math.inf
        self.t_low, self.t_high = min(low, high), max(low, high)
        fall_scores = np.asarray([p for p, y in zip(probs, labels) if int(y) == 1], dtype=float)
        adl_scores = np.asarray([p for p, y in zip(probs, labels) if int(y) == 0], dtype=float)
        if len(fall_scores) < 99 or len(adl_scores) < 33:
            self.t_low = -math.inf
            self.t_high = math.inf
            self.tau_opt = 0.5
            self.calibration_cost = None
            self.calibration_sensitivity = float(np.mean(fall_scores >= 0.5)) if len(fall_scores) else 0.0
            return self
        all_scores = np.unique(np.asarray(probs, dtype=float))
        tau_opt = 0.5
        best_cost = math.inf
        best_sensitivity = 0.0
        for threshold in all_scores:
            sensitivity = float(np.mean(fall_scores >= threshold)) if len(fall_scores) else 0.0
            cost = 10.0 * int(np.sum(fall_scores < threshold)) + int(np.sum(adl_scores >= threshold))
            if sensitivity >= 0.985 and cost < best_cost:
                best_cost, tau_opt, best_sensitivity = cost, threshold, sensitivity
        if not np.isfinite(best_cost):
            tau_opt = float(np.mean(all_scores))
        margin = 0.05
        self.tau_opt = float(tau_opt)
        self.t_low = float(min(low, high))
        self.t_high = float(max(low, high))
        self.calibration_cost = float(best_cost) if np.isfinite(best_cost) else None
        self.calibration_sensitivity = float(best_sensitivity)
        return self

    def route(self, p_fall):
        probability = float(p_fall)
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Probability must be finite and in [0, 1].")
        if probability <= self.t_low:
            return "DIRECT_ADL"
        if probability >= self.t_high:
            return "DIRECT_FALL"
        return "ESCALATE_AGENTIC"