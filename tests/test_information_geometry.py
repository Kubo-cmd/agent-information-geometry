"""Adversarial and mathematical tests for agent-information-geometry."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from agent_information_geometry import (
    AgentInformationGeometry,
    CurvatureTensor,
    FisherMetric,
    GaussianState,
    GeodesicPath,
)


@pytest.fixture
def analyzer():
    return AgentInformationGeometry()


@pytest.fixture
def sample_embeddings():
    generator = np.random.default_rng(0)
    return generator.standard_normal((40, 4))


@pytest.fixture
def identity_state():
    return np.array([1.0, 2.0, 3.0]), np.eye(3)


@pytest.fixture
def separated_states():
    return (
        np.array([2.0, 0.0, 0.0]),
        np.eye(3),
        np.array([-2.0, 0.0, 0.0]),
        np.eye(3),
    )


class TestConstruction:
    @pytest.mark.parametrize("epsilon", [0.0, -1.0, np.inf, np.nan])
    def test_rejects_invalid_epsilon(self, epsilon):
        with pytest.raises(ValueError, match="epsilon"):
            AgentInformationGeometry(epsilon)

    def test_accepts_positive_epsilon(self):
        assert AgentInformationGeometry(1e-6).epsilon == 1e-6


class TestFitGaussian:
    def test_returns_finite_full_rank_fit(self, analyzer, sample_embeddings):
        mean, covariance = analyzer.fit_gaussian(sample_embeddings)
        assert mean.shape == (4,)
        assert covariance.shape == (4, 4)
        np.testing.assert_allclose(covariance, covariance.T)
        assert np.all(np.linalg.eigvalsh(covariance) > 0.0)

    def test_known_mean(self, analyzer):
        embeddings = np.array([[0.0], [1.0], [2.0]])
        mean, _ = analyzer.fit_gaussian(embeddings)
        np.testing.assert_allclose(mean, [1.0])

    def test_rejects_non_2d_input(self, analyzer):
        with pytest.raises(ValueError, match="2D"):
            analyzer.fit_gaussian(np.array([1.0, 2.0, 3.0]))

    @pytest.mark.parametrize("shape", [(0, 2), (2, 0)])
    def test_rejects_empty_dimensions(self, analyzer, shape):
        with pytest.raises(ValueError, match="non-zero"):
            analyzer.fit_gaussian(np.empty(shape))

    def test_rejects_non_finite_embeddings(self, analyzer):
        embeddings = np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]])
        with pytest.raises(ValueError, match="finite"):
            analyzer.fit_gaussian(embeddings)

    def test_rejects_non_numeric_embeddings(self, analyzer):
        with pytest.raises(ValueError, match="numeric"):
            analyzer.fit_gaussian([["not", "numeric"]])

    @pytest.mark.parametrize("shape", [(2, 2), (3, 3), (2, 5)])
    def test_rejects_underdetermined_covariance(self, analyzer, shape):
        with pytest.raises(ValueError, match="at least"):
            analyzer.fit_gaussian(np.ones(shape))

    def test_rejects_rank_deficient_sample_covariance(self, analyzer):
        axis = np.arange(8.0)
        collinear = np.column_stack([axis, 2.0 * axis, -axis])
        with pytest.raises(ValueError, match="rank deficient"):
            analyzer.fit_gaussian(collinear)

    def test_rejects_unrepresentable_sample_covariance(self, analyzer):
        embeddings = np.array([[1e308], [-1e308]])
        with pytest.raises(OverflowError, match="sample covariance"):
            analyzer.fit_gaussian(embeddings)


class TestFisherInformation:
    def test_is_exact_mean_block(self, analyzer, identity_state):
        mean, covariance = identity_state
        fisher = analyzer.fisher_information(mean, covariance)
        assert isinstance(fisher, FisherMetric)
        np.testing.assert_allclose(fisher.matrix, np.eye(3))
        np.testing.assert_allclose(fisher.inverse, covariance)
        assert fisher.determinant == pytest.approx(1.0)
        assert fisher.log_determinant == pytest.approx(0.0)
        assert fisher.scope == analyzer.MANIFOLD

    def test_nonidentity_mean_block(self, analyzer):
        mean = np.zeros(2)
        covariance = np.diag([2.0, 4.0])
        fisher = analyzer.fisher_information(mean, covariance)
        np.testing.assert_allclose(fisher.matrix, np.diag([0.5, 0.25]))
        assert fisher.determinant == pytest.approx(0.125)
        assert fisher.log_determinant == pytest.approx(np.log(0.125))

    @pytest.mark.parametrize(
        "covariance,match",
        [
            (np.ones((2, 3)), "shape"),
            (np.array([[1.0, 0.5], [0.0, 1.0]]), "symmetric"),
            (np.array([[1.0, 0.0], [0.0, 0.0]]), "positive definite"),
            (np.array([[1.0, 0.0], [0.0, -1.0]]), "positive definite"),
            (np.array([[1.0, np.nan], [np.nan, 1.0]]), "finite"),
        ],
    )
    def test_rejects_invalid_covariance(self, analyzer, covariance, match):
        with pytest.raises(ValueError, match=match):
            analyzer.fisher_information(np.zeros(2), covariance)

    @pytest.mark.parametrize("mean", [np.array([]), np.ones((2, 1)), [0.0, np.inf]])
    def test_rejects_invalid_mean(self, analyzer, mean):
        with pytest.raises(ValueError):
            analyzer.fisher_information(mean, np.eye(2))

    def test_symmetry_tolerance_is_independent_of_regularization(self):
        analyzer = AgentInformationGeometry(epsilon=1.0)
        covariance = np.array([[2.0, 1.0], [0.0, 2.0]])
        with pytest.raises(ValueError, match="symmetric"):
            analyzer.fisher_information(np.zeros(2), covariance)

    def test_large_finite_covariance_remains_finite(self, analyzer):
        result = analyzer.fisher_information(np.zeros(1), np.array([[1e308]]))
        assert result.matrix[0, 0] == pytest.approx(1e-308)
        assert np.isfinite(result.inverse[0, 0])

    def test_rejects_unrepresentable_positive_determinant(self, analyzer):
        with pytest.raises(OverflowError, match="positive finite"):
            analyzer.fisher_information(np.zeros(2), np.diag([1e308, 1e308]))


class TestDivergences:
    def test_identical_kl_is_zero(self, analyzer, identity_state):
        mean, covariance = identity_state
        assert analyzer.kl_divergence(mean, covariance, mean, covariance) == pytest.approx(0.0)

    def test_known_equal_covariance_value(self, analyzer, separated_states):
        mean1, covariance1, mean2, covariance2 = separated_states
        expected = 0.5 * np.sum((mean2 - mean1) ** 2)
        assert analyzer.kl_divergence(
            mean1, covariance1, mean2, covariance2
        ) == pytest.approx(expected)

    def test_kl_is_asymmetric(self, analyzer):
        mean = np.zeros(2)
        narrow = np.eye(2)
        wide = 3.0 * np.eye(2)
        forward = analyzer.kl_divergence(mean, narrow, mean, wide)
        reverse = analyzer.kl_divergence(mean, wide, mean, narrow)
        assert forward >= 0.0
        assert reverse >= 0.0
        assert forward != pytest.approx(reverse)

    def test_averaged_jeffreys_is_symmetric(self, analyzer):
        mean1 = np.array([0.0, 1.0])
        mean2 = np.array([2.0, -1.0])
        covariance1 = np.diag([1.0, 2.0])
        covariance2 = np.diag([3.0, 0.5])
        forward = analyzer.symmetric_kl(mean1, covariance1, mean2, covariance2)
        reverse = analyzer.symmetric_kl(mean2, covariance2, mean1, covariance1)
        assert forward == pytest.approx(reverse)

    def test_jeffreys_fails_triangle_inequality(self, analyzer):
        covariance = np.eye(1)
        first = np.array([0.0])
        middle = np.array([1.0])
        last = np.array([2.0])
        direct = analyzer.symmetric_kl(first, covariance, last, covariance)
        via_middle = analyzer.symmetric_kl(first, covariance, middle, covariance)
        via_middle += analyzer.symmetric_kl(middle, covariance, last, covariance)
        assert direct > via_middle

    def test_rejects_dimension_mismatch(self, analyzer):
        with pytest.raises(ValueError, match="same dimension"):
            analyzer.kl_divergence(np.zeros(2), np.eye(2), np.zeros(3), np.eye(3))

    def test_rejects_unrepresentable_kl(self, analyzer):
        mean = np.zeros(1)
        with pytest.raises(OverflowError, match="linear solve"):
            analyzer.kl_divergence(
                mean,
                np.array([[1e308]]),
                mean,
                np.array([[1e-308]]),
            )

    @pytest.mark.parametrize(
        "covariance,separation",
        [(1e308, 1.0), (1e-308, 1e-308)],
    )
    def test_preserves_representable_subnormal_mean_kl(
        self, analyzer, covariance, separation
    ):
        value = analyzer.kl_divergence(
            np.zeros(1),
            np.array([[covariance]]),
            np.array([separation]),
            np.array([[covariance]]),
        )
        assert value > 0.0
        assert np.isfinite(value)


class TestExponentialGeodesic:
    def test_returns_complete_gaussian_states(self, analyzer, separated_states):
        path = analyzer.exponential_geodesic(*separated_states, n_steps=5)
        assert isinstance(path, GeodesicPath)
        assert len(path.states) == 7
        assert all(isinstance(state, GaussianState) for state in path.states)
        assert len(path.mean_velocities) == len(path.states)
        assert len(path.covariance_velocities) == len(path.states)
        assert path.connection == "exponential"
        assert path.length_is_approximate is True

    def test_endpoints_are_exact(self, analyzer):
        mean1 = np.array([1.0, 2.0])
        covariance1 = np.diag([1.0, 2.0])
        mean2 = np.array([-2.0, 4.0])
        covariance2 = np.array([[3.0, 0.2], [0.2, 1.5]])
        path = analyzer.exponential_geodesic(
            mean1, covariance1, mean2, covariance2, n_steps=3
        )
        np.testing.assert_allclose(path.states[0].mean, mean1)
        np.testing.assert_allclose(path.states[0].covariance, covariance1)
        np.testing.assert_allclose(path.states[-1].mean, mean2)
        np.testing.assert_allclose(path.states[-1].covariance, covariance2)

    def test_natural_parameters_are_linear(self, analyzer):
        mean1 = np.array([0.0, 1.0])
        covariance1 = np.diag([1.0, 2.0])
        mean2 = np.array([2.0, -1.0])
        covariance2 = np.diag([4.0, 0.5])
        path = analyzer.exponential_geodesic(
            mean1, covariance1, mean2, covariance2, n_steps=1
        )
        middle = path.states[1]
        precision1 = np.linalg.inv(covariance1)
        precision2 = np.linalg.inv(covariance2)
        expected_precision = 0.5 * (precision1 + precision2)
        expected_natural_mean = 0.5 * (precision1 @ mean1 + precision2 @ mean2)
        np.testing.assert_allclose(np.linalg.inv(middle.covariance), expected_precision)
        np.testing.assert_allclose(expected_precision @ middle.mean, expected_natural_mean)

    def test_fixed_covariance_length_matches_mahalanobis(self, analyzer):
        mean1 = np.array([0.0, 0.0])
        mean2 = np.array([3.0, 4.0])
        covariance = np.eye(2)
        path = analyzer.exponential_geodesic(
            mean1, covariance, mean2, covariance, n_steps=8
        )
        assert path.length == pytest.approx(5.0)
        assert all(np.allclose(item, covariance) for item in path.covariances)
        assert all(np.allclose(item, 0.0) for item in path.covariance_velocities)

    def test_zero_step_path_is_valid(self, analyzer):
        covariance = np.eye(1)
        path = analyzer.exponential_geodesic(
            np.array([0.0]), covariance, np.array([1.0]), covariance, n_steps=0
        )
        assert len(path.states) == 2
        assert path.length == pytest.approx(1.0)

    @pytest.mark.parametrize("steps", [-1, 1.5, True, "2"])
    def test_rejects_invalid_step_count(self, analyzer, steps):
        covariance = np.eye(1)
        with pytest.raises(ValueError, match="n_steps"):
            analyzer.exponential_geodesic(
                np.array([0.0]), covariance, np.array([1.0]), covariance, steps
            )

    def test_legacy_alias_warns_and_matches(self, analyzer):
        covariance = np.eye(1)
        arguments = (np.array([0.0]), covariance, np.array([2.0]), covariance)
        with pytest.warns(DeprecationWarning, match="not generally"):
            legacy = analyzer.geodesic(*arguments, n_steps=2)
        current = analyzer.exponential_geodesic(*arguments, n_steps=2)
        assert legacy.length == pytest.approx(current.length)
        np.testing.assert_allclose(legacy.points, current.points)

    def test_no_unexpected_warning_from_current_api(self, analyzer):
        covariance = np.eye(1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            analyzer.exponential_geodesic(
                np.array([0.0]), covariance, np.array([1.0]), covariance
            )

    def test_extreme_representable_covariances_fail_closed_or_stay_finite(
        self, analyzer
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            path = analyzer.exponential_geodesic(
                np.zeros(1),
                np.array([[1e308]]),
                np.zeros(1),
                np.array([[1e-308]]),
                n_steps=2,
            )
        assert np.isfinite(path.length)
        assert all(np.all(np.isfinite(state.mean)) for state in path.states)
        assert all(np.all(np.isfinite(state.covariance)) for state in path.states)


class TestCurvature:
    @pytest.mark.parametrize("dimension", [1, 2, 4])
    def test_location_family_is_exactly_flat(self, analyzer, dimension):
        result = analyzer.curvature(np.zeros(dimension), np.eye(dimension))
        assert isinstance(result, CurvatureTensor)
        assert result.R.shape == (dimension, dimension, dimension, dimension)
        assert np.count_nonzero(result.R) == 0
        assert result.scalar_curvature == 0.0
        assert result.is_flat is True
        assert result.scope == analyzer.MANIFOLD

    def test_correlated_fixed_covariance_remains_flat(self, analyzer):
        covariance = np.array([[2.0, 0.8], [0.8, 1.0]])
        result = analyzer.curvature(np.zeros(2), covariance)
        assert result.scalar_curvature == 0.0
        assert result.is_flat is True


class TestNaturalGradient:
    def test_uses_inverse_of_fisher_mean_block(self, analyzer):
        mean = np.array([0.0, 0.0])
        covariance = np.diag([2.0, 3.0])
        gradient = np.array([1.0, -2.0])
        updated, returned_covariance = analyzer.natural_gradient(
            mean, covariance, gradient, learning_rate=0.25
        )
        expected = mean - 0.25 * covariance @ gradient
        np.testing.assert_allclose(updated, expected)
        np.testing.assert_allclose(returned_covariance, covariance)

    def test_zero_learning_rate_is_noop(self, analyzer, identity_state):
        mean, covariance = identity_state
        updated, _ = analyzer.natural_gradient(
            mean, covariance, np.ones(3), learning_rate=0.0
        )
        np.testing.assert_allclose(updated, mean)

    @pytest.mark.parametrize("rate", [-0.1, np.inf, np.nan])
    def test_rejects_invalid_learning_rate(self, analyzer, identity_state, rate):
        mean, covariance = identity_state
        with pytest.raises(ValueError, match="learning_rate"):
            analyzer.natural_gradient(mean, covariance, np.ones(3), rate)

    def test_rejects_gradient_dimension_mismatch(self, analyzer, identity_state):
        mean, covariance = identity_state
        with pytest.raises(ValueError, match="gradient"):
            analyzer.natural_gradient(mean, covariance, np.ones(2))

    def test_rejects_non_finite_gradient(self, analyzer, identity_state):
        mean, covariance = identity_state
        with pytest.raises(ValueError, match="finite"):
            analyzer.natural_gradient(mean, covariance, np.array([1.0, np.nan, 2.0]))

    def test_rejects_unrepresentable_update(self, analyzer):
        with pytest.raises(OverflowError, match="not representable"):
            analyzer.natural_gradient(
                np.array([1e308]),
                np.array([[1e308]]),
                np.array([1e308]),
                learning_rate=1.0,
            )


class TestAnalyze:
    def test_reports_explicit_manifold(self, analyzer, sample_embeddings):
        result = analyzer.analyze(sample_embeddings)
        assert set(result) == {
            "mu",
            "sigma",
            "fisher",
            "curvature",
            "volume",
            "is_flat",
            "manifold",
            "n_memories",
            "dimension",
        }
        assert result["manifold"] == analyzer.MANIFOLD
        assert result["n_memories"] == 40
        assert result["dimension"] == 4
        assert result["volume"] > 0.0
        assert result["is_flat"] is True

    def test_accepts_numeric_lists(self, analyzer):
        embeddings = [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 7.0],
            [8.0, 9.0],
        ]
        result = analyzer.analyze(embeddings)
        assert result["n_memories"] == 4
        assert result["dimension"] == 2
