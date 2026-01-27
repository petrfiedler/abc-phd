from abc import ABC, abstractmethod
import numpy as np


class MeasurementModel(ABC):
    def __init__(self, state_dim: int, measurement_dim: int):
        self.state_dim = state_dim
        self.measurement_dim = measurement_dim

    @abstractmethod
    def measure(self, states: np.ndarray, stochastic: bool) -> np.ndarray:
        pass
