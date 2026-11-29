"""Bayes policy under an explicit perfect-resolution monitoring assumption."""


class SimulatedActionPolicy:
    def __init__(self, fn_cost=10.0, fp_cost=1.0, monitor_cost=0.3):
        if min(fn_cost, fp_cost, monitor_cost) < 0:
            raise ValueError("Costs must be non-negative.")
        self.fn_cost, self.fp_cost, self.monitor_cost = fn_cost, fp_cost, monitor_cost

    def decide(self, probability):
        probability = float(probability)
        if not 0 <= probability <= 1:
            raise ValueError("Probability must be in [0, 1].")
        risks = {'Alert': self.fp_cost * (1 - probability), 'Monitor': self.monitor_cost,
                 'No Action': self.fn_cost * probability}
        action = min(risks, key=risks.get)
        return {'action': action, 'triage_decision': int(action != 'No Action'),
                'expected_risks': risks, 'intervention_cost': self.monitor_cost if action == 'Monitor' else 0.0}