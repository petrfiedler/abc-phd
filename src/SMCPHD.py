import numpy as np
from .Samplable import Samplable
from .MotionModel import MotionModel
from .MeasurementModel import MeasurementModel
from sklearn.cluster import KMeans
from abc import ABC, abstractmethod


class SMCPHD(ABC):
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
        estimation_threshold: float = 0.5,
    ):
        self.motion_model: MotionModel = motion_model
        self.measurement_model: MeasurementModel = measurement_model
        self.survival_prob: float = survival_prob
        self.detection_prob: float = detection_prob
        self.clutter_intensity: float = clutter_intensity
        self.birth_intensity: Samplable = birth_intensity
        self.a_priori_phd: Samplable = a_priori_phd
        self.birth_n: int = birth_n
        self.initial_n: int = initial_n
        self.particles_per_target: int = particles_per_target
        self.estimation_threshold: float = estimation_threshold
        self.state_dim = self.motion_model.state_dim
        self.reset()

    @property
    def n_particles(self) -> int:
        return self.particles.shape[0]

    def reset(self) -> None:
        self.particles = self._initialize_particles()
        self.weights = np.ones(self.n_particles) / self.n_particles
        self.estimated_states = np.empty((0, self.state_dim))
        self.estimated_covariances = np.empty((0, self.state_dim, self.state_dim))
        self.current_step = 0

    def step(self, measurements: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.current_step += 1
        self._predict()
        self._correct(measurements)
        self._resample()
        self._calculate_estimates()
        return self.get_estimates()

    def get_estimates(self) -> tuple[np.ndarray, np.ndarray]:
        return self.estimated_states, self.estimated_covariances

    def _initialize_particles(self) -> np.ndarray:
        n_samples = self.initial_n * self.particles_per_target
        return self.a_priori_phd.sample(n_samples)

    def _predict(self) -> None:
        self._predict_persisting_particles()
        self._add_birth_particles()

    def _predict_persisting_particles(self) -> None:
        self.particles = self.motion_model.propagate(self.particles, stochastic=True)
        self.weights *= self.survival_prob

    def _add_birth_particles(self) -> None:
        n_birth_particles = int(self.birth_n * self.particles_per_target)
        birth_particles = self.birth_intensity.sample(n_birth_particles)
        expected_new_n = self.birth_n
        birth_weights = np.ones(n_birth_particles) * (
            expected_new_n / n_birth_particles
        )
        self.particles = np.vstack((self.particles, birth_particles))
        self.weights = np.hstack((self.weights, birth_weights))

    @abstractmethod
    def _correct(self, measurements: np.ndarray) -> None:
        pass

    def _resample(self) -> None:
        total_weight = np.sum(self.weights)
        norm_weights = self.weights / total_weight
        ess = 1.0 / np.sum(norm_weights**2)
        N = self.n_particles

        if ess < N / 2:
            positions = (np.arange(N) + np.random.uniform()) / N
            cumulative_sum = np.cumsum(norm_weights)
            indices = np.searchsorted(cumulative_sum, positions)
            self.particles = self.particles[indices]
            self.weights = np.ones(N) * (total_weight / N)

    def _calculate_estimates(self) -> None:
        self._calculate_estimates_k_means()

    def _calculate_estimates_k_means(self) -> None:
        n_clusters = int(self.weights.sum() + 0.5)
        if n_clusters == 0:
            self.estimated_states = np.empty((0, self.state_dim))
            self.estimated_covariances = np.empty((0, self.state_dim, self.state_dim))
            return

        kmeans = KMeans(n_clusters=n_clusters, random_state=0)
        kmeans.fit(self.particles, sample_weight=self.weights)

        self.estimated_states = kmeans.cluster_centers_

        labels = kmeans.labels_
        particles = self.particles
        weights = self.weights

        estimated_covariances = []
        for i in range(n_clusters):
            mask = labels == i
            cluster_particles = particles[mask]
            cluster_weights = weights[mask]
            if cluster_particles.shape[0] > 1:
                mean = np.average(cluster_particles, axis=0, weights=cluster_weights)
                diff = cluster_particles - mean
                cov = ((diff.T * cluster_weights) @ diff) / np.sum(cluster_weights)
            else:
                cov = np.eye(self.state_dim) * 1e-6
            estimated_covariances.append(cov)
        self.estimated_covariances = np.array(estimated_covariances)
