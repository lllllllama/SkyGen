"""Per-episode cache for stationary arm targets in simulation."""
from copy import deepcopy

import numpy as np


class HoldCache:
    """Reuse only unchanged targets with a measured near-stationary joint configuration."""
    def __init__(self, tolerance=.002, horizon=8):
        if not 0 < tolerance <= .01 or not 1 <= horizon <= 32:
            raise ValueError("Invalid hold settings")
        self.tolerance, self.horizon = tolerance, horizon
        self.reset()

    def reset(self):
        self.saved = {}
        self.hits = self.calls = 0

    def resolve(self, slot, target, measure, solve):
        self.calls += 1
        target = np.asarray(target, dtype=np.float64).reshape(-1)
        if target.size != 7 or not np.isfinite(target).all():
            raise ValueError("Expected a finite 7D target")
        cached = self.saved.pop(slot, None)
        if cached is not None:
            previous, solution, age = cached
            if age < self.horizon and np.array_equal(target, previous):
                actual = np.asarray(measure(), dtype=np.float64).reshape(-1)
                expected = np.asarray(solution["joint_value"], dtype=np.float64).reshape(-1)
                if (actual.size == expected.size == 6 and np.isfinite(actual).all()
                        and np.max(np.abs(actual - expected)) <= self.tolerance):
                    self.hits += 1
                    self.saved[slot] = previous, solution, age+1
                    return deepcopy(solution)
        value = solve()
        if value is not None and value["status"] == "Success":
            self.saved[slot] = target.copy(), deepcopy(value), 0
        return value
