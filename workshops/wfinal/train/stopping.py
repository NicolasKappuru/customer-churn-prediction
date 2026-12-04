"""Adaptive training length for the retention agents: train as long as needed.

Called after every validation (and after every network update for the loss
check). The best checkpoint is always the one saved by validation, so stopping
for divergence never overwrites a good model.

    converged  the validation return has not improved by at least
               IMPROVE_SE x its standard error for PATIENCE validations
    diverged   a loss became NaN / inf, or the validation return stayed more
               than DIVERGE_SE standard errors below its best for
               DIVERGE_PATIENCE consecutive validations
    budget     the episode cap was reached (only possible with a cap)

No decision is taken before MIN_EPISODES (the agent is still exploring).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass(frozen=True)
class StopRule:
    min_episodes: int = 1_000
    patience: int = 6            # validations without improvement (6 x 250 = 1 500 episodes)
    improve_se: float = 0.5      # an improvement must beat the best by 0.5 SE (validation noise)
    diverge_se: float = 3.0      # "clearly worse" = more than 3 SE below the best
    diverge_patience: int = 3    # ... for 3 validations in a row


@dataclass
class TrainingMonitor:
    validation_episodes: int
    rule: StopRule = field(default_factory=StopRule)
    best: float = -math.inf
    best_se: float = 0.0
    best_episode: int = 0
    since_best: int = 0
    below: int = 0
    history: list = field(default_factory=list)

    @staticmethod
    def check_loss(*values) -> str | None:
        """'diverged: ...' if any loss is NaN or infinite."""
        for v in values:
            if v is None:
                continue
            if isinstance(v, dict):
                bad = [k for k, x in v.items() if x is not None and not math.isfinite(float(x))]
                if bad:
                    return f"diverged: non-finite {', '.join(bad)}"
            elif not math.isfinite(float(v)):
                return "diverged: non-finite loss"
        return None

    def update(self, episode: int, val_return: float, val_std: float) -> str | None:
        """Register one validation; return a stop reason or None to keep training."""
        if not math.isfinite(val_return):
            return "diverged: non-finite validation return"
        se = val_std / math.sqrt(max(self.validation_episodes, 1))
        self.history.append((episode, val_return, se))
        if val_return > self.best + self.rule.improve_se * max(self.best_se, se):
            self.best, self.best_se, self.best_episode, self.since_best = val_return, se, episode, 0
        else:
            self.since_best += 1
        clearly_worse = val_return < self.best - self.rule.diverge_se * max(self.best_se, se, 1e-6)
        self.below = self.below + 1 if clearly_worse else 0

        if episode < self.rule.min_episodes:
            return None
        if self.below >= self.rule.diverge_patience:
            return (f"diverged: validation {self.rule.diverge_se:g} SE below its best "
                    f"for {self.below} checks (best {self.best:+.4f} at episode {self.best_episode})")
        if self.since_best >= self.rule.patience:
            return (f"converged: no improvement in {self.since_best} validations "
                    f"(best {self.best:+.4f} at episode {self.best_episode})")
        return None
