import numpy as np
from .Samplable import Samplable
from .MotionModel import MotionModel
from .MeasurementModel import MeasurementModel
from .SMCPHD import SMCPHD


class LikelihoodSMCPHD(SMCPHD):
    def __init__(
        self,
        motion_model: MotionModel,
        measurement_model: MeasurementModel,
        R: np.ndarray,
        survival_prob: float,
        detection_prob: float,
        clutter_intensity: float,
        birth_intensity: Samplable,
        a_priori_phd: Samplable,
        birth_n: int,
        initial_n: int,
        particles_per_target: int,
        estimation_threshold: float = 0.5,
    ):
        super().__init__(
            motion_model,
            measurement_model,
            survival_prob,
            detection_prob,
            clutter_intensity,
            birth_intensity,
            a_priori_phd,
            birth_n,
            initial_n,
            particles_per_target,
            estimation_threshold,
        )

        self.R: np.ndarray = R
        self.inv_R = np.linalg.inv(self.R)
        self.det_R = np.linalg.det(self.R)

    def _correct(self, measurements: np.ndarray) -> None:
        M = measurements.shape[0]
        weights = self.weights

        if M == 0:
            self.weights *= 1 - self.detection_prob
            return

        all_likelihoods = np.vstack(
            [
                self._measurement_likelihood_batch(self.particles, measurements[m])
                for m in range(M)
            ]
        ).T

        kappa = np.ones(M) * self.clutter_intensity
        denominators = kappa + np.sum(
            self.detection_prob * all_likelihoods * weights.reshape(-1, 1), axis=0
        )
        numerators = self.detection_prob * all_likelihoods * weights.reshape(-1, 1)
        measurement_update = np.sum(numerators / denominators, axis=1)

        self.weights *= 1 - self.detection_prob
        self.weights += measurement_update

    def _measurement_likelihood_batch(
        self, particles: np.ndarray, measurement: np.ndarray
    ) -> np.ndarray:
        predicted_measurements = self.measurement_model.measure(
            particles, stochastic=False
        )
        residuals = measurement - predicted_measurements
        exponent = -0.5 * np.einsum("ni,ij,nj->n", residuals, self.inv_R, residuals)
        coefficient = 1 / np.sqrt((2 * np.pi) ** measurement.shape[0] * self.det_R)
        likelihoods = coefficient * np.exp(exponent)
        return likelihoods
