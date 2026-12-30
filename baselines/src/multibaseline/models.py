from __future__ import annotations

from typing import Protocol

import numpy as np

from .data import Transition


class OneStepBaseline(Protocol):
    name: str

    def predict(self, transition: Transition) -> np.ndarray:
        """Return normalized next-state prediction with shape [N, C]."""


class PersistenceBaseline:
    name = "persistence"

    def predict(self, transition: Transition) -> np.ndarray:
        return transition.previous_state.copy()
