"""Dempster-Shafer fusion over fall, ADL and unresolved uncertainty."""

import math


def probability_mass(probability, reliability):
    probability, reliability = float(probability), float(reliability)
    if not all(math.isfinite(value) and 0 <= value <= 1 for value in (probability, reliability)):
        raise ValueError('Probability and reliability must be finite values in [0, 1].')
    return {'fall': reliability * probability, 'adl': reliability * (1 - probability),
            'uncertainty': 1 - reliability}


def combine_masses(first, second):
    """Apply normalized Dempster combination to two valid binary-frame masses."""
    for mass in (first, second):
        if set(mass) != {'fall', 'adl', 'uncertainty'}:
            raise ValueError('Masses must contain fall, adl and uncertainty.')
        if any(not math.isfinite(float(value)) or not 0 <= float(value) <= 1 for value in mass.values()):
            raise ValueError('Masses must be finite values in [0, 1].')
        if not math.isclose(sum(mass.values()), 1.0, abs_tol=1e-9):
            raise ValueError('Masses must sum to one.')
    conflict = first['fall'] * second['adl'] + first['adl'] * second['fall']
    denominator = 1 - conflict
    if denominator <= 1e-12:
        raise ValueError('Dempster combination is undefined for total conflict.')
    return ({'fall': (first['fall'] * second['fall'] + first['fall'] * second['uncertainty'] +
                      first['uncertainty'] * second['fall']) / denominator,
             'adl': (first['adl'] * second['adl'] + first['adl'] * second['uncertainty'] +
                     first['uncertainty'] * second['adl']) / denominator,
             'uncertainty': first['uncertainty'] * second['uncertainty'] / denominator}, conflict)


class NeuroSymbolicFusion:
    """Fuse discounted scores using a pignistic transform of the resulting mass."""

    def __init__(self, neural_reliability=0.65, memory_reliability=0.55, biomechanical_reliability=0.60):
        self.neural_reliability = neural_reliability
        self.memory_reliability = memory_reliability
        self.biomechanical_reliability = biomechanical_reliability
        for value in (neural_reliability, memory_reliability, biomechanical_reliability):
            probability_mass(0.5, value)

    def fuse(self, p_fall, phases, p_knn=None):
        sources = {'neural': probability_mass(p_fall, self.neural_reliability)}
        if p_knn is not None:
            sources['memory'] = probability_mass(p_knn, self.memory_reliability)
        post = phases.get('post_impact', {})
        orientation = phases.get('orientation', {})
        tilt = orientation.get('tilt_angle_deg')
        stasis = orientation.get('post_stasis_var')
        if tilt is not None:
            tilt = float(tilt)
            if tilt < 35.0:
                sources['biomechanical'] = probability_mass(0.05, self.biomechanical_reliability)
                explanation = 'Low orientation change supports an ADL or recovery.'
            elif tilt > 55.0 and (stasis is None or stasis < 0.02):
                sources['biomechanical'] = probability_mass(0.85, self.biomechanical_reliability)
                explanation = 'High orientation change with low post-impact motion supports a fall.'
            else:
                sources['biomechanical'] = probability_mass(0.50, self.biomechanical_reliability)
                explanation = 'Orientation change is ambiguous; biomechanical evidence is unresolved.'
        else:
            verticality = post.get('verticality_g')
            if verticality is not None:
                verticality = float(verticality)
                if verticality >= 0.7:
                    sources['biomechanical'] = probability_mass(0.05, self.biomechanical_reliability)
                    explanation = 'High post-impact verticality supports an ADL or recovery.'
                else:
                    sources['biomechanical'] = probability_mass(0.65, self.biomechanical_reliability)
                    explanation = 'Low post-impact verticality weakly supports a fall.'
            else:
                sources['biomechanical'] = {'fall': 0.0, 'adl': 0.0, 'uncertainty': 1.0}
                explanation = 'Post-impact orientation unavailable; biomechanical evidence is uninformative.'
        combined = sources['neural']
        conflicts = {}
        for name in ('memory', 'biomechanical'):
            if name in sources:
                combined, conflicts[name] = combine_masses(combined, sources[name])
        probability = combined['fall'] + 0.5 * combined['uncertainty']
        return {'p_refined': probability, 'masses': sources, 'combined_mass': combined,
                'conflict': conflicts, 'rationale': explanation}