# Changelog

All notable changes are documented here. The format follows Keep a Changelog, and versions follow Semantic Versioning while the project is pre-1.0.

## [Unreleased]

### Added

- Explicit `GaussianState` path states containing means and covariances.
- `exponential_geodesic` with an explicit exponential-connection contract.
- Midpoint-rule approximation metadata for sampled Fisher length.
- Strict validation of shapes, dimensions, finite values, covariance symmetry, positive-definiteness, learning rates, and path step counts.
- Adversarial mathematical tests, CI configuration, security policy, contributing guide, citation metadata, and runnable example.

### Changed

- Defined the Riemannian scope as the fixed-covariance Gaussian location family.
- Made curvature exactly zero for that flat location family.
- Documented KL and averaged Jeffreys values as divergences rather than metrics.
- Renamed misleading geodesic behavior; `geodesic` is now a deprecated compatibility alias.
- Corrected packaging to include the single Python module in wheels.
- Reclassified project status from beta to alpha pending a verified release.

### Removed

- Unsupported claims that covariance correlation is detected through location-family curvature.
- Unsupported claims that the sampled path is always a shortest Fisher--Rao path.
- Universal convergence-speed claims for natural gradient.

## 0.1.0 repository baseline (not tagged)

### Added

- Initial Gaussian fitting, Fisher mean block, Gaussian divergences, sampled path, curvature, natural-gradient, and analysis APIs.
