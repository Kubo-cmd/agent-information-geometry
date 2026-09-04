#!/usr/bin/env python3
"""Information-geometric tools for fitted Gaussian memory models.

The Riemannian API uses the Gaussian location family: the mean varies while a
validated covariance matrix is fixed. Its Fisher metric is ``Sigma^{-1}`` and
its Riemann curvature is exactly zero. KL and Jeffreys divergence may compare
Gaussians with different covariances, but they are divergences, not distances.

``exponential_geodesic`` follows the exponential connection in the full
Gaussian exponential family. It is not generally the shortest Fisher--Rao
path. Its reported length is an explicitly discretized Fisher-length estimate.
"""

from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
from scipy import linalg


@dataclass(frozen=True)
class FisherMetric:
    """Mean-coordinate Fisher metric for a fixed-covariance Gaussian family."""

    matrix: np.ndarray
    determinant: float
    inverse: np.ndarray
    log_determinant: float
    scope: str = "gaussian_location_fixed_covariance"


@dataclass(frozen=True)
class GaussianState:
    """One multivariate Gaussian state on a sampled path."""

    mean: np.ndarray
    covariance: np.ndarray


@dataclass(frozen=True)
class GeodesicPath:
    """Sampled exponential-connection path between Gaussian states.

    ``length`` is a midpoint-rule approximation of Fisher length. It is not a
    claim that this path minimizes Fisher--Rao length.
    """

    states: List[GaussianState]
    length: float
    mean_velocities: List[np.ndarray]
    covariance_velocities: List[np.ndarray]
    connection: str = "exponential"
    length_method: str = "discrete_midpoint_fisher"
    length_is_approximate: bool = True

    @property
    def points(self) -> List[np.ndarray]:
        """Backward-compatible view of path means."""
        return [state.mean for state in self.states]

    @property
    def covariances(self) -> List[np.ndarray]:
        """Covariance at every sampled state."""
        return [state.covariance for state in self.states]

    @property
    def velocities(self) -> List[np.ndarray]:
        """Backward-compatible view of mean-coordinate finite differences."""
        return self.mean_velocities


@dataclass(frozen=True)
class CurvatureTensor:
    """Riemann curvature of the fixed-covariance Gaussian location family."""

    R: np.ndarray
    scalar_curvature: float
    is_flat: bool
    scope: str = "gaussian_location_fixed_covariance"


class AgentInformationGeometry:
    """Numerical geometry for Gaussian models of agent-memory embeddings.

    The Riemannian manifold exposed by :meth:`fisher_information`,
    :meth:`curvature`, and :meth:`natural_gradient` is the location family
    ``{N(mu, Sigma) : mu in R^d}`` for a caller-supplied, fixed ``Sigma``.
    """

    MANIFOLD = "gaussian_location_fixed_covariance"

    def __init__(self, epsilon: float = 1e-8):
        epsilon = float(epsilon)
        if not np.isfinite(epsilon) or epsilon <= 0.0:
            raise ValueError("epsilon must be finite and strictly positive")
        self.epsilon = epsilon

    @staticmethod
    def _vector(value: np.ndarray, name: str) -> np.ndarray:
        try:
            vector = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a numeric vector") from exc
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError(f"{name} must be a non-empty 1D vector")
        if not np.all(np.isfinite(vector)):
            raise ValueError(f"{name} must contain only finite values")
        return vector

    @staticmethod
    def _positive_integer(value: int, name: str) -> int:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} must be a non-negative integer")
        if int(value) < 0:
            raise ValueError(f"{name} must be a non-negative integer")
        return int(value)

    def _covariance(self, value: np.ndarray, dimension: int, name: str) -> np.ndarray:
        try:
            covariance = np.asarray(value, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a numeric covariance matrix") from exc
        expected = (dimension, dimension)
        if covariance.shape != expected:
            raise ValueError(f"{name} must have shape {expected}, got {covariance.shape}")
        if not np.all(np.isfinite(covariance)):
            raise ValueError(f"{name} must contain only finite values")
        if not np.allclose(
            covariance,
            covariance.T,
            rtol=1e-10,
            atol=100.0 * np.finfo(float).eps,
        ):
            raise ValueError(f"{name} must be symmetric")
        # Scale before adding so two large, finite entries cannot overflow.
        covariance = 0.5 * covariance + 0.5 * covariance.T
        if not np.all(np.isfinite(covariance)):
            raise OverflowError(f"{name} is not representable after symmetrization")
        try:
            linalg.cholesky(covariance, lower=True, check_finite=False)
        except linalg.LinAlgError as exc:
            raise ValueError(f"{name} must be positive definite") from exc
        return covariance

    def _gaussian(
        self, mean: np.ndarray, covariance: np.ndarray, prefix: str = "state"
    ) -> Tuple[np.ndarray, np.ndarray]:
        mean_array = self._vector(mean, f"{prefix} mean")
        covariance_array = self._covariance(
            covariance, mean_array.size, f"{prefix} covariance"
        )
        return mean_array, covariance_array

    @staticmethod
    def _solve_spd(covariance: np.ndarray, value: np.ndarray) -> np.ndarray:
        # POSV-based Cholesky solves can silently underflow for otherwise
        # representable extreme scales. The symmetric driver is more robust
        # for those cases while still avoiding an explicit matrix inverse.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", linalg.LinAlgWarning)
            result = linalg.solve(
                covariance,
                value,
                assume_a="sym",
                check_finite=False,
            )
        if not np.all(np.isfinite(result)):
            raise OverflowError("linear solve result is not representable as finite floats")
        return result

    def _validate_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        try:
            array = np.asarray(embeddings, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("embeddings must be a numeric 2D array") from exc
        if array.ndim != 2:
            raise ValueError(f"Expected 2D array, got {array.ndim}D")
        if array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError("embeddings must have non-zero sample and feature dimensions")
        if not np.all(np.isfinite(array)):
            raise ValueError("embeddings must contain only finite values")
        return array

    def fit_gaussian(self, embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Fit a regularized full-rank Gaussian to an ``(n, d)`` sample.

        At least ``d + 1`` samples are required so the unregularized sample
        covariance can have full rank. ``epsilon * I`` is then added for
        numerical conditioning, not to conceal an underdetermined estimate.
        """
        array = self._validate_embeddings(embeddings)
        n_samples, dimension = array.shape
        if n_samples <= dimension:
            raise ValueError(
                f"Need at least {dimension + 1} samples for {dimension}D embeddings, "
                f"got {n_samples}"
            )
        mean = np.mean(array, axis=0)
        with np.errstate(over="ignore", invalid="ignore"):
            sample_covariance = np.atleast_2d(
                np.cov(array, rowvar=False, ddof=1)
            ).astype(float)
        if not np.all(np.isfinite(sample_covariance)):
            raise OverflowError("sample covariance is not representable as finite floats")
        if np.linalg.matrix_rank(sample_covariance) < dimension:
            raise ValueError(
                "sample covariance is rank deficient; provide independent variation "
                "in every feature"
            )
        covariance = sample_covariance + self.epsilon * np.eye(dimension)
        covariance = self._covariance(covariance, dimension, "fitted covariance")
        return mean, covariance

    def fisher_information(self, mu: np.ndarray, sigma: np.ndarray) -> FisherMetric:
        """Return the exact mean block ``Sigma^{-1}`` for fixed ``Sigma``.

        This is not the complete Fisher metric of a family in which covariance
        parameters also vary.
        """
        mean, covariance = self._gaussian(mu, sigma)
        inverse = self._solve_spd(covariance, np.eye(mean.size))
        sign, covariance_logdet = np.linalg.slogdet(covariance)
        if sign <= 0:
            raise ValueError("state covariance must have positive determinant")
        log_determinant = float(-covariance_logdet)
        maximum_log = float(np.log(np.finfo(float).max))
        minimum_log = float(np.log(np.nextafter(0.0, 1.0)))
        if log_determinant > maximum_log or log_determinant < minimum_log:
            raise OverflowError(
                "Fisher determinant is not representable as a positive finite float"
            )
        determinant = float(np.exp(log_determinant))
        return FisherMetric(
            matrix=inverse,
            determinant=determinant,
            inverse=covariance.copy(),
            log_determinant=log_determinant,
        )

    def kl_divergence(
        self,
        mu1: np.ndarray,
        sigma1: np.ndarray,
        mu2: np.ndarray,
        sigma2: np.ndarray,
    ) -> float:
        """Return ``D_KL(N1 || N2)`` for two nonsingular Gaussians.

        KL is a non-negative asymmetric divergence, not a metric distance.
        """
        mean1, covariance1 = self._gaussian(mu1, sigma1, "first")
        mean2, covariance2 = self._gaussian(mu2, sigma2, "second")
        if mean1.shape != mean2.shape:
            raise ValueError("Gaussian means must have the same dimension")

        solved_covariance = self._solve_spd(covariance2, covariance1)
        difference = mean2 - mean1
        solved_difference = self._solve_spd(covariance2, difference)
        sign1, logdet1 = np.linalg.slogdet(covariance1)
        sign2, logdet2 = np.linalg.slogdet(covariance2)
        if sign1 <= 0 or sign2 <= 0:
            raise ValueError("covariances must have positive determinants")

        with np.errstate(over="raise", invalid="raise"):
            try:
                mean_quadratic = float(difference @ solved_difference)
                covariance_term = float(
                    np.trace(solved_covariance)
                    - mean1.size
                    + logdet2
                    - logdet1
                )
                # Keep the non-negative mean contribution separate from the
                # covariance cancellation. Otherwise 1 + tiny - 1 can erase a
                # representable subnormal mean-only KL value.
                value = 0.5 * covariance_term + 0.5 * mean_quadratic
            except FloatingPointError as exc:
                raise OverflowError("KL divergence is not representable as a float") from exc
        value = float(value)
        if not np.isfinite(value):
            raise OverflowError("KL divergence is not representable as a finite float")
        tolerance = 100.0 * np.finfo(float).eps * max(
            1.0, abs(float(np.trace(solved_covariance))), abs(float(logdet2 - logdet1))
        )
        if value < -tolerance:
            raise ArithmeticError("computed KL divergence is materially negative")
        return max(0.0, value)

    def symmetric_kl(
        self,
        mu1: np.ndarray,
        sigma1: np.ndarray,
        mu2: np.ndarray,
        sigma2: np.ndarray,
    ) -> float:
        """Return the averaged Jeffreys divergence.

        The result is symmetric and non-negative but does not generally obey
        the triangle inequality, so it is not a metric.
        """
        forward = self.kl_divergence(mu1, sigma1, mu2, sigma2)
        reverse = self.kl_divergence(mu2, sigma2, mu1, sigma1)
        with np.errstate(over="raise", invalid="raise"):
            try:
                value = 0.5 * forward + 0.5 * reverse
            except FloatingPointError as exc:
                raise OverflowError(
                    "averaged Jeffreys divergence is not representable as a float"
                ) from exc
        if not np.isfinite(value):
            raise OverflowError(
                "averaged Jeffreys divergence is not representable as a finite float"
            )
        return float(value)

    @staticmethod
    def _segment_fisher_length(first: GaussianState, second: GaussianState) -> float:
        with np.errstate(over="raise", invalid="raise"):
            try:
                midpoint_covariance = (
                    0.5 * first.covariance + 0.5 * second.covariance
                )
                mean_delta = second.mean - first.mean
                covariance_delta = second.covariance - first.covariance
            except FloatingPointError as exc:
                raise OverflowError(
                    "Fisher path segment inputs are not representable as floats"
                ) from exc
        solved_mean = AgentInformationGeometry._solve_spd(
            midpoint_covariance, mean_delta
        )
        solved_covariance = AgentInformationGeometry._solve_spd(
            midpoint_covariance, covariance_delta
        )
        with np.errstate(over="raise", invalid="raise"):
            try:
                squared = float(
                    mean_delta @ solved_mean
                    + 0.5 * np.trace(solved_covariance @ solved_covariance)
                )
            except FloatingPointError as exc:
                raise OverflowError(
                    "Fisher path segment is not representable as a float"
                ) from exc
        tolerance = 100.0 * np.finfo(float).eps
        if not np.isfinite(squared):
            raise OverflowError(
                "Fisher path segment is not representable as a finite float"
            )
        if squared < -tolerance:
            raise ArithmeticError("computed Fisher path segment is materially negative")
        return float(np.sqrt(max(0.0, squared)))

    def exponential_geodesic(
        self,
        mu1: np.ndarray,
        sigma1: np.ndarray,
        mu2: np.ndarray,
        sigma2: np.ndarray,
        n_steps: int = 10,
    ) -> GeodesicPath:
        """Sample the exponential-connection (e-geodesic) Gaussian path.

        Natural parameters ``Sigma^{-1} mu`` and ``-Sigma^{-1}/2`` are linearly
        interpolated. This is an e-geodesic of the full Gaussian exponential
        family, not generally a Levi-Civita/Fisher--Rao shortest path.
        """
        steps = self._positive_integer(n_steps, "n_steps")
        mean1, covariance1 = self._gaussian(mu1, sigma1, "first")
        mean2, covariance2 = self._gaussian(mu2, sigma2, "second")
        if mean1.shape != mean2.shape:
            raise ValueError("Gaussian means must have the same dimension")

        precision1 = self._solve_spd(covariance1, np.eye(mean1.size))
        precision2 = self._solve_spd(covariance2, np.eye(mean2.size))
        with np.errstate(over="raise", invalid="raise"):
            try:
                natural_mean1 = precision1 @ mean1
                natural_mean2 = precision2 @ mean2
            except FloatingPointError as exc:
                raise OverflowError(
                    "Gaussian natural parameters are not representable as floats"
                ) from exc

        states: List[GaussianState] = []
        for interpolation in np.linspace(0.0, 1.0, steps + 2):
            precision = (1.0 - interpolation) * precision1 + interpolation * precision2
            natural_mean = (
                (1.0 - interpolation) * natural_mean1
                + interpolation * natural_mean2
            )
            if not np.all(np.isfinite(precision)) or not np.all(np.isfinite(natural_mean)):
                raise OverflowError(
                    "interpolated natural parameters are not representable as finite floats"
                )
            covariance = self._solve_spd(precision, np.eye(mean1.size))
            with np.errstate(over="raise", invalid="raise"):
                try:
                    mean = covariance @ natural_mean
                except FloatingPointError as exc:
                    raise OverflowError(
                        "interpolated mean is not representable as a float"
                    ) from exc
            if not np.all(np.isfinite(mean)):
                raise OverflowError(
                    "interpolated mean is not representable as finite floats"
                )
            states.append(GaussianState(mean=mean, covariance=covariance))

        mean_velocities = [
            states[index + 1].mean - states[index].mean
            for index in range(len(states) - 1)
        ]
        covariance_velocities = [
            states[index + 1].covariance - states[index].covariance
            for index in range(len(states) - 1)
        ]
        mean_velocities.append(mean_velocities[-1].copy())
        covariance_velocities.append(covariance_velocities[-1].copy())
        length = sum(
            self._segment_fisher_length(states[index], states[index + 1])
            for index in range(len(states) - 1)
        )
        return GeodesicPath(
            states=states,
            length=float(length),
            mean_velocities=mean_velocities,
            covariance_velocities=covariance_velocities,
        )

    def geodesic(
        self,
        mu1: np.ndarray,
        sigma1: np.ndarray,
        mu2: np.ndarray,
        sigma2: np.ndarray,
        n_steps: int = 10,
    ) -> GeodesicPath:
        """Compatibility alias for :meth:`exponential_geodesic`.

        The returned path is not generally a shortest Fisher--Rao geodesic.
        """
        warnings.warn(
            "geodesic() returns an exponential-connection path, not generally a "
            "shortest Fisher-Rao path; use exponential_geodesic()",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.exponential_geodesic(mu1, sigma1, mu2, sigma2, n_steps)

    def curvature(self, mu: np.ndarray, sigma: np.ndarray) -> CurvatureTensor:
        """Return exact zero curvature for the fixed-covariance location family.

        A constant metric ``Sigma^{-1}`` has zero Christoffel symbols in mean
        coordinates, hence a zero Riemann tensor. Covariance correlation does
        not change this result and must not be inferred from curvature here.
        """
        mean, _ = self._gaussian(mu, sigma)
        tensor = np.zeros((mean.size, mean.size, mean.size, mean.size), dtype=float)
        return CurvatureTensor(R=tensor, scalar_curvature=0.0, is_flat=True)

    def natural_gradient(
        self,
        mu: np.ndarray,
        sigma: np.ndarray,
        gradient: np.ndarray,
        learning_rate: float = 0.01,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply one mean-coordinate natural-gradient step at fixed covariance."""
        mean, covariance = self._gaussian(mu, sigma)
        gradient_array = self._vector(gradient, "gradient")
        if gradient_array.shape != mean.shape:
            raise ValueError("gradient must have the same dimension as the mean")
        learning_rate = float(learning_rate)
        if not np.isfinite(learning_rate) or learning_rate < 0.0:
            raise ValueError("learning_rate must be finite and non-negative")
        with np.errstate(over="raise", invalid="raise"):
            try:
                updated_mean = mean - learning_rate * (covariance @ gradient_array)
            except FloatingPointError as exc:
                raise OverflowError(
                    "natural-gradient update is not representable as a float"
                ) from exc
        if not np.all(np.isfinite(updated_mean)):
            raise OverflowError("natural-gradient update produced non-finite values")
        return updated_mean, covariance.copy()

    def analyze(self, embeddings: np.ndarray) -> dict:
        """Fit a Gaussian and report exact location-family geometry."""
        array = self._validate_embeddings(embeddings)
        mean, covariance = self.fit_gaussian(array)
        fisher = self.fisher_information(mean, covariance)
        curvature = self.curvature(mean, covariance)
        half_log_volume = 0.5 * fisher.log_determinant
        maximum_log = float(np.log(np.finfo(float).max))
        minimum_log = float(np.log(np.nextafter(0.0, 1.0)))
        if half_log_volume > maximum_log or half_log_volume < minimum_log:
            raise OverflowError(
                "Fisher volume element is not representable as a positive finite float"
            )
        return {
            "mu": mean,
            "sigma": covariance,
            "fisher": fisher,
            "curvature": curvature,
            "volume": float(np.exp(half_log_volume)),
            "is_flat": curvature.is_flat,
            "manifold": self.MANIFOLD,
            "n_memories": len(array),
            "dimension": array.shape[1],
        }


def main() -> None:
    """Run a deterministic local demonstration."""
    parser = argparse.ArgumentParser(
        description="Gaussian location-family information geometry"
    )
    parser.add_argument("--demo", action="store_true", help="run a synthetic demo")
    arguments = parser.parse_args()
    if not arguments.demo:
        parser.print_help()
        return

    generator = np.random.default_rng(42)
    embeddings = generator.standard_normal((100, 5))
    analyzer = AgentInformationGeometry()
    result = analyzer.analyze(embeddings)
    first_mean = np.zeros(5)
    second_mean = np.ones(5)
    covariance = np.eye(5)
    path = analyzer.exponential_geodesic(
        first_mean, covariance, second_mean, covariance, n_steps=5
    )
    print("Agent Information Geometry")
    print(f"manifold: {result['manifold']}")
    print(f"samples: {result['n_memories']}")
    print(f"dimension: {result['dimension']}")
    print(f"location-family scalar curvature: {result['curvature'].scalar_curvature}")
    print(f"e-geodesic sampled states: {len(path.states)}")
    print(f"approximate Fisher length: {path.length:.6f}")


if __name__ == "__main__":
    main()
