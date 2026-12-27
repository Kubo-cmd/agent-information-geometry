"""Deterministic local example for agent-information-geometry."""

import numpy as np

from agent_information_geometry import AgentInformationGeometry


def main() -> None:
    generator = np.random.default_rng(7)
    embeddings = generator.standard_normal((64, 3))
    analyzer = AgentInformationGeometry()
    analysis = analyzer.analyze(embeddings)

    first_mean = np.zeros(3)
    second_mean = np.ones(3)
    covariance = np.eye(3)
    path = analyzer.exponential_geodesic(
        first_mean, covariance, second_mean, covariance, n_steps=8
    )

    print(f"manifold={analysis['manifold']}")
    print(f"scalar_curvature={analysis['curvature'].scalar_curvature}")
    print(f"sampled_states={len(path.states)}")
    print(f"approximate_fisher_length={path.length:.6f}")


if __name__ == "__main__":
    main()
