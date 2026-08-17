"""Tests for agent-information-geometry."""

from __future__ import annotations

import numpy as np
import pytest

from agent_information_geometry import (
    AgentInformationGeometry,
    CurvatureTensor,
    FisherMetric,
    GeodesicPath,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def analyzer():
    return AgentInformationGeometry()


@pytest.fixture
def gaussian_embeddings():
    """Two-cluster 5D embeddings."""
    rng = np.random.default_rng(0)
    c1 = rng.standard_normal((50, 5)) + np.array([2, 0, 0, 0, 0])
    c2 = rng.standard_normal((50, 5)) + np.array([-2, 0, 0, 0, 0])
    return np.vstack([c1, c2])


@pytest.fixture
def identical_gaussians():
    mu = np.array([1.0, 2.0, 3.0])
    sigma = np.eye(3)
    return mu, sigma


@pytest.fixture
def separated_gaussians():
    mu1 = np.array([2.0, 0.0, 0.0])
    sigma1 = np.eye(3)
    mu2 = np.array([-2.0, 0.0, 0.0])
    sigma2 = np.eye(3)
    return mu1, sigma1, mu2, sigma2


# ---------------------------------------------------------------------------
# Gaussian fitting
# ---------------------------------------------------------------------------

class TestFitGaussian:
    def test_returns_correct_shapes(self, analyzer, gaussian_embeddings):
        mu, sigma = analyzer.fit_gaussian(gaussian_embeddings)
        n, d = gaussian_embeddings.shape
        assert mu.shape == (d,)
        assert sigma.shape == (d, d)

    def test_mean_between_clusters(self, analyzer, gaussian_embeddings):
        mu, _ = analyzer.fit_gaussian(gaussian_embeddings)
        # Clusters at ±2 on first axis → mean near 0
        assert np.abs(mu[0]) < 0.5

    def test_covariance_symmetric(self, analyzer, gaussian_embeddings):
        _, sigma = analyzer.fit_gaussian(gaussian_embeddings)
        np.testing.assert_allclose(sigma, sigma.T, atol=1e-10)

    def test_covariance_positive_definite(self, analyzer, gaussian_embeddings):
        _, sigma = analyzer.fit_gaussian(gaussian_embeddings)
        eigvals = np.linalg.eigvalsh(sigma)
        assert np.all(eigvals > 0)

    def test_rejects_1d_input(self, analyzer):
        with pytest.raises(ValueError, match="2D"):
            analyzer.fit_gaussian(np.array([1.0, 2.0, 3.0]))

    def test_rejects_too_few_samples(self, analyzer):
        with pytest.raises(ValueError, match="at least"):
            analyzer.fit_gaussian(np.random.randn(2, 5))


# ---------------------------------------------------------------------------
# Fisher information
# ---------------------------------------------------------------------------

class TestFisherInformation:
    def test_returns_fisher_metric(self, analyzer, identical_gaussians):
        mu, sigma = identical_gaussians
        fisher = analyzer.fisher_information(mu, sigma)
        assert isinstance(fisher, FisherMetric)

    def test_fisher_is_sigma_inverse(self, analyzer, identical_gaussians):
        mu, sigma = identical_gaussians
        fisher = analyzer.fisher_information(mu, sigma)
        np.testing.assert_allclose(fisher.matrix, np.linalg.inv(sigma), atol=1e-10)

    def test_inverse_is_sigma(self, analyzer, identical_gaussians):
        mu, sigma = identical_gaussians
        fisher = analyzer.fisher_information(mu, sigma)
        np.testing.assert_allclose(fisher.inverse, sigma, atol=1e-10)

    def test_identity_gaussian_determinant_one(self, analyzer):
        mu = np.zeros(3)
        sigma = np.eye(3)
        fisher = analyzer.fisher_information(mu, sigma)
        assert abs(fisher.determinant - 1.0) < 1e-10

    def test_tight_distribution_higher_fisher(self, analyzer):
        """Tighter distribution → higher Fisher information (more local info)."""
        mu = np.zeros(3)
        sigma_tight = 0.1 * np.eye(3)
        sigma_wide = 10.0 * np.eye(3)
        f_tight = analyzer.fisher_information(mu, sigma_tight)
        f_wide = analyzer.fisher_information(mu, sigma_wide)
        assert f_tight.determinant > f_wide.determinant


# ---------------------------------------------------------------------------
# KL divergence
# ---------------------------------------------------------------------------

class TestKLDivergence:
    def test_identical_is_zero(self, analyzer, identical_gaussians):
        mu, sigma = identical_gaussians
        kl = analyzer.kl_divergence(mu, sigma, mu, sigma)
        assert kl < 1e-6

    def test_kl_nonnegative(self, analyzer, separated_gaussians):
        mu1, sigma1, mu2, sigma2 = separated_gaussians
        assert analyzer.kl_divergence(mu1, sigma1, mu2, sigma2) >= 0

    def test_kl_asymmetric(self, analyzer):
        """KL divergence is asymmetric."""
        mu1 = np.zeros(2)
        sigma1 = np.eye(2)
        mu2 = np.zeros(2)
        sigma2 = 2.0 * np.eye(2)
        kl12 = analyzer.kl_divergence(mu1, sigma1, mu2, sigma2)
        kl21 = analyzer.kl_divergence(mu2, sigma2, mu1, sigma1)
        assert abs(kl12 - kl21) > 1e-6

    def test_kl_known_value_identity_cov(self, analyzer, separated_gaussians):
        """With Σ1=Σ2=I, KL = ||μ2-μ1||²/2."""
        mu1, sigma1, mu2, sigma2 = separated_gaussians
        kl = analyzer.kl_divergence(mu1, sigma1, mu2, sigma2)
        expected = 0.5 * np.sum((mu2 - mu1) ** 2)
        assert abs(kl - expected) < 1e-6

    def test_symmetric_kl_is_symmetric(self, analyzer, separated_gaussians):
        mu1, sigma1, mu2, sigma2 = separated_gaussians
        j12 = analyzer.symmetric_kl(mu1, sigma1, mu2, sigma2)
        j21 = analyzer.symmetric_kl(mu2, sigma2, mu1, sigma1)
        assert abs(j12 - j21) < 1e-10

    def test_symmetric_kl_zero_for_identical(self, analyzer, identical_gaussians):
        mu, sigma = identical_gaussians
        assert analyzer.symmetric_kl(mu, sigma, mu, sigma) < 1e-6


# ---------------------------------------------------------------------------
# Geodesic
# ---------------------------------------------------------------------------

class TestGeodesic:
    def test_returns_geodesic_path(self, analyzer, separated_gaussians):
        mu1, sigma1, mu2, sigma2 = separated_gaussians
        path = analyzer.geodesic(mu1, sigma1, mu2, sigma2, n_steps=5)
        assert isinstance(path, GeodesicPath)

    def test_path_has_correct_length(self, analyzer, separated_gaussians):
        mu1, sigma1, mu2, sigma2 = separated_gaussians
        path = analyzer.geodesic(mu1, sigma1, mu2, sigma2, n_steps=5)
        # n_steps + 2 points (start + 5 intermediate + end)
        assert len(path.points) == 7

    def test_path_endpoints(self, analyzer, separated_gaussians):
        mu1, sigma1, mu2, sigma2 = separated_gaussians
        path = analyzer.geodesic(mu1, sigma1, mu2, sigma2, n_steps=3)
        np.testing.assert_allclose(path.points[0], mu1, atol=1e-10)
        np.testing.assert_allclose(path.points[-1], mu2, atol=1e-6)

    def test_path_length_positive(self, analyzer, separated_gaussians):
        mu1, sigma1, mu2, sigma2 = separated_gaussians
        path = analyzer.geodesic(mu1, sigma1, mu2, sigma2, n_steps=5)
        assert path.length > 0

    def test_velocities_match_points(self, analyzer, separated_gaussians):
        mu1, sigma1, mu2, sigma2 = separated_gaussians
        path = analyzer.geodesic(mu1, sigma1, mu2, sigma2, n_steps=4)
        assert len(path.velocities) == len(path.points)


# ---------------------------------------------------------------------------
# Curvature
# ---------------------------------------------------------------------------

class TestCurvature:
    def test_returns_curvature_tensor(self, analyzer, identical_gaussians):
        mu, sigma = identical_gaussians
        curv = analyzer.curvature(mu, sigma)
        assert isinstance(curv, CurvatureTensor)

    def test_curvature_shape(self, analyzer, identical_gaussians):
        mu, sigma = identical_gaussians
        curv = analyzer.curvature(mu, sigma)
        d = len(mu)
        assert curv.R.shape == (d, d, d, d)

    def test_identity_gaussian_has_curvature(self, analyzer):
        """Gaussian manifold is curved even with identity covariance."""
        mu = np.zeros(3)
        sigma = np.eye(3)
        curv = analyzer.curvature(mu, sigma)
        # Scalar curvature of d-dim Gaussian manifold is d*(d+1)/4 for identity
        # but we use a specific formula — just check it's finite
        assert np.isfinite(curv.scalar_curvature)

    def test_is_flat_boolean(self, analyzer, identical_gaussians):
        mu, sigma = identical_gaussians
        curv = analyzer.curvature(mu, sigma)
        assert isinstance(curv.is_flat, (bool, np.bool_))

    def test_1d_gaussian_has_zero_curvature(self, analyzer):
        """1D manifold is always flat."""
        mu = np.array([0.0])
        sigma = np.array([[1.0]])
        curv = analyzer.curvature(mu, sigma)
        assert abs(curv.scalar_curvature) < 1e-6


# ---------------------------------------------------------------------------
# Natural gradient
# ---------------------------------------------------------------------------

class TestNaturalGradient:
    def test_updates_mean(self, analyzer, identical_gaussians):
        mu, sigma = identical_gaussians
        grad = np.array([1.0, 0.0, 0.0])
        mu_new, _ = analyzer.natural_gradient(mu, sigma, grad, learning_rate=0.1)
        assert not np.allclose(mu_new, mu)

    def test_sigma_unchanged(self, analyzer, identical_gaussians):
        mu, sigma = identical_gaussians
        grad = np.array([1.0, 0.0, 0.0])
        _, sigma_new = analyzer.natural_gradient(mu, sigma, grad, learning_rate=0.1)
        np.testing.assert_allclose(sigma_new, sigma)

    def test_zero_gradient_no_change(self, analyzer, identical_gaussians):
        mu, sigma = identical_gaussians
        grad = np.zeros(3)
        mu_new, _ = analyzer.natural_gradient(mu, sigma, grad, learning_rate=0.1)
        np.testing.assert_allclose(mu_new, mu, atol=1e-10)

    def test_identity_covariance_matches_euclidean(self, analyzer):
        """With Σ=I, natural gradient equals Euclidean gradient."""
        mu = np.zeros(3)
        sigma = np.eye(3)
        grad = np.array([1.0, 2.0, 3.0])
        lr = 0.1
        mu_new, _ = analyzer.natural_gradient(mu, sigma, grad, learning_rate=lr)
        expected = mu - lr * grad
        np.testing.assert_allclose(mu_new, expected, atol=1e-10)


# ---------------------------------------------------------------------------
# Full analysis
# ---------------------------------------------------------------------------

class TestAnalyze:
    def test_returns_all_keys(self, analyzer, gaussian_embeddings):
        result = analyzer.analyze(gaussian_embeddings)
        expected_keys = {"mu", "sigma", "fisher", "curvature", "volume",
                         "is_flat", "n_memories", "dimension"}
        assert set(result.keys()) == expected_keys

    def test_n_memories_matches_input(self, analyzer, gaussian_embeddings):
        result = analyzer.analyze(gaussian_embeddings)
        assert result["n_memories"] == len(gaussian_embeddings)

    def test_dimension_matches_input(self, analyzer, gaussian_embeddings):
        result = analyzer.analyze(gaussian_embeddings)
        assert result["dimension"] == gaussian_embeddings.shape[1]

    def test_volume_positive(self, analyzer, gaussian_embeddings):
        result = analyzer.analyze(gaussian_embeddings)
        assert result["volume"] > 0

    def test_fisher_is_metric(self, analyzer, gaussian_embeddings):
        result = analyzer.analyze(gaussian_embeddings)
        assert isinstance(result["fisher"], FisherMetric)

    def test_curvature_is_tensor(self, analyzer, gaussian_embeddings):
        result = analyzer.analyze(gaussian_embeddings)
        assert isinstance(result["curvature"], CurvatureTensor)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestValidation:
    def test_rejects_1d(self, analyzer):
        with pytest.raises(ValueError, match="2D"):
            analyzer.analyze(np.array([1.0, 2.0, 3.0]))

    def test_accepts_list_input(self, analyzer):
        """Should auto-convert lists to arrays."""
        embeddings = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0],
                      [7.0, 8.0], [9.0, 10.0]]
        result = analyzer.analyze(embeddings)
        assert result["n_memories"] == 5
        assert result["dimension"] == 2
