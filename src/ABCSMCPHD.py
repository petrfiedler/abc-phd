import numpy as np
from .Samplable import Samplable
from .MotionModel import MotionModel
from .MeasurementModel import MeasurementModel
from .SMCPHD import SMCPHD


class ABCSMCPHD(SMCPHD):
    def __init__(
        self,
        motion_model: MotionModel,
        measurement_model: MeasurementModel,
        survival_prob: float,
        detection_prob: float,
        clutter_intensity: float,
        birth_intensity: Samplable,
        a_priori_phd: Samplable,
        birth_n: int,
        initial_n: int,
        particles_per_target: int,
        epsilon_min: float = 0.5,
        epsilon_max: float = 5.0,
        knn_fraction: float = 0.5,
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

        self.epsilon_min = epsilon_min
        self.epsilon_max = epsilon_max
        self.knn_fraction = knn_fraction

    def _adapt_epsilon_knn(self, distances: np.ndarray) -> float:
        # Select the amount of particles to focus on the relevant cluster
        k = int(self.particles_per_target * self.knn_fraction)

        n_particles = distances.shape[0]

        if n_particles == 0:
            return self.epsilon_min

        if n_particles <= k:
            k = n_particles - 1

        # Find the k-th nearest neighbor distance
        partitioned_indices = np.argpartition(distances, k)
        k_th_distance = distances[partitioned_indices[k]]

        # Epsilon is directly the distance to this k-th nearest neighbor
        raw_epsilon = k_th_distance

        # Clipping
        final_epsilon = np.clip(raw_epsilon, self.epsilon_min, self.epsilon_max)

        return final_epsilon

    def _correct(self, measurements: np.ndarray) -> None:
        measurement_updates = np.zeros_like(self.weights)
        pseudo_measurements = self.measurement_model.measure(
            self.particles, stochastic=False
        )

        num_measurements = measurements.shape[0]
        n_z = None
        if num_measurements:
            n_z = measurements.shape[1]

        for m in range(num_measurements):
            z_m = measurements[m]
            distances = np.linalg.norm(pseudo_measurements - z_m, axis=1)

            epsilon = self._adapt_epsilon_knn(distances)
            normalization = (2 * np.pi) ** (n_z / 2) * (epsilon**n_z)

            kernel_raw = np.exp(-0.5 * (distances / epsilon) ** 2)
            kernel_weights = kernel_raw / normalization

            numerator = self.detection_prob * kernel_weights * self.weights
            denominator = self.clutter_intensity + np.sum(numerator)

            measurement_updates += numerator / denominator

        self.weights = self.weights * (1 - self.detection_prob) + measurement_updates
