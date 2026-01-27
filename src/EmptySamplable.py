from .Samplable import Samplable
import numpy as np


class EmptySamplable(Samplable):
    def __init__(self, sample_dim: int = 0):
        self.sample_dim = sample_dim

    def sample(self, n_samples: int = 0) -> np.ndarray:
        return np.empty((0, self.sample_dim))
