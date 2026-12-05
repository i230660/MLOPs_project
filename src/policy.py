"""Source-controlled drift, retraining and promotion thresholds.

Every field can be overridden by an environment variable POLICY_<FIELD>,
for example POLICY_PSI_RETRAIN=0.25. Replay credentials belong in settings.
"""

import math
import os
from dataclasses import dataclass, fields
from typing import Mapping


@dataclass(frozen=True)
class Policy:
    # PSI feature drift
    psi_reference_rows: int = 750
    psi_monitor_rows: int = 100
    psi_bins: int = 10
    psi_smoothing: float = 0.5   # additive count smoothing so empty bins stay finite
    psi_warning: float = 0.10
    psi_retrain: float = 0.20
    psi_severe: float = 0.30
    # Rolling Brier on matured predictions
    brier_window: int = 50
    brier_min_predictions: int = 50
    brier_warning: float = 0.20
    brier_retrain: float = 0.25
    brier_severe: float = 0.30
    brier_max_excess: float = 0.05  # over the reference validation Brier
    # Retraining
    retrain_min_labelled: int = 100
    retrain_cooldown: int = 20       # new matured observations between attempts
    validation_fraction: float = 0.2
    # Promotion
    promotion_min_validation: int = 100
    promotion_min_brier_improvement: float = 0.02  # relative to the incumbent
    promotion_max_auc_drop: float = 0.01

    def __post_init__(self):
        for f in fields(self):
            value = getattr(self, f.name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{f.name} must be finite and nonnegative")
        if not self.psi_warning <= self.psi_retrain <= self.psi_severe:
            raise ValueError("PSI thresholds must satisfy warning <= retrain <= severe")
        if not self.brier_warning <= self.brier_retrain <= self.brier_severe:
            raise ValueError("Brier thresholds must satisfy warning <= retrain <= severe")
        if min(self.psi_reference_rows, self.psi_monitor_rows, self.brier_window,
               self.brier_min_predictions) < 1 or self.psi_bins < 2:
            raise ValueError("Window sizes must be positive and psi_bins at least 2")
        if not 0 < self.validation_fraction < 1:
            raise ValueError("validation_fraction must be between 0 and 1")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "Policy":
        env = os.environ if env is None else env
        overrides = {}
        for f in fields(cls):
            name = f"POLICY_{f.name.upper()}"
            if name in env:
                try:
                    overrides[f.name] = f.type(env[name])
                except ValueError:
                    raise ValueError(f"{name} must be {f.type.__name__}") from None
        return cls(**overrides)
