from abc import ABC, abstractmethod
import numpy as np


class MotionModel(ABC):
    def __init__(self, state_dim: int):
        self.state_dim = state_dim

    @abstractmethod
    def propagate(self, states: np.ndarray, stochastic: bool) -> np.ndarray:
        pass
