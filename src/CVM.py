from .MeasurementModel import MeasurementModel
from .MotionModel import MotionModel
import numpy as np


class ConstantVelocityMotion(MotionModel):
    def __init__(self, Q: np.ndarray):
        self.state_dim = 4
        self.Q = Q

    def propagate(self, states: np.ndarray, stochastic: bool) -> np.ndarray:
        single_state = False
        if states.ndim == 1:
            states = states.reshape(1, -1)
            single_state = True

        F = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]])
        propagated = states @ F.T

        if stochastic:
            noise = np.random.multivariate_normal(
                mean=np.zeros(self.state_dim), cov=self.Q, size=states.shape[0]
            )
            result = propagated + noise
        else:
            result = propagated

        if single_state:
            return result.flatten()
        return result


class ConstantVelocityMeasurement(MeasurementModel):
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
            noise = np.random.multivariate_normal(
                mean=np.zeros(self.measurement_dim), cov=self.R, size=states.shape[0]
            )
            result = measurements + noise
        else:
            result = measurements

        if single_state:
            return result.flatten()
        return result


class RangeDependentMeasurement(MeasurementModel):
    def __init__(self, base_sigma: float, alpha: float, sensor_origin: np.ndarray):
        """
        sigma = base_sigma + alpha * range
        """
        super().__init__(state_dim=4, measurement_dim=2)
        self.base_sigma = base_sigma
        self.alpha = alpha
        self.sensor_origin = sensor_origin

    def measure(self, states: np.ndarray, stochastic: bool) -> np.ndarray:
        single_state = False
        if states.ndim == 1:
            states = states.reshape(1, -1)
            single_state = True

        measurements = states[:, :2]

        if stochastic:
            diffs = measurements - self.sensor_origin
            distances = np.linalg.norm(diffs, axis=1)
            current_sigmas = self.base_sigma + (self.alpha * distances)
            standard_noise = np.random.randn(states.shape[0], self.measurement_dim)
            noise = standard_noise * current_sigmas[:, np.newaxis]
            result = measurements + noise
        else:
            result = measurements

        if single_state:
            return result.flatten()
        return result
