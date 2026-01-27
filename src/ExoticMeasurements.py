from .MeasurementModel import MeasurementModel
from .GaussianMixture import GaussianMixture
import numpy as np


class GMMeasurement(MeasurementModel):
    def __init__(self, mixture: GaussianMixture):
        super().__init__(state_dim=4, measurement_dim=2)
        self.mixture = mixture

    def measure(self, states: np.ndarray, stochastic: bool) -> np.ndarray:
        single_state = False
        if states.ndim == 1:
            states = states.reshape(1, -1)
            single_state = True

        measurements = states[:, :2]

        result = measurements
        if stochastic:
            n_samples = states.shape[0]

            noise = self.mixture.sample(n=n_samples)

            result += noise

        if single_state:
            return result.flatten()

        return result


class LaplaceMeasurement(MeasurementModel):
    def __init__(self, R: np.ndarray):
        super().__init__(state_dim=4, measurement_dim=2)
        self.R = R

    def measure(self, states: np.ndarray, stochastic: bool) -> np.ndarray:
        single_state = False
        if states.ndim == 1:
            states = states.reshape(1, -1)
            single_state = True

        measurements = states[:, :2]

        if stochastic:
            n_samples = states.shape[0]

            z = np.random.multivariate_normal(
                mean=np.zeros(self.measurement_dim), cov=self.R, size=n_samples
            )

            w = np.random.exponential(scale=1.0, size=(n_samples, 1))

            noise = np.sqrt(w) * z

            result = measurements + noise
        else:
            result = measurements

        if single_state:
            return result.flatten()

        return result
