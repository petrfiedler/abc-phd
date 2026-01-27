from abc import ABC, abstractmethod
import numpy as np


class Samplable(ABC):
    @abstractmethod
    def sample(self, n: int) -> np.ndarray:
        pass
