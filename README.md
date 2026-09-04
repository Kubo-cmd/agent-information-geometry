# Agent Information Geometry

Numerically careful information-geometric tools for Gaussian models of agent-memory embeddings.

## Scope: one exact manifold

The Riemannian API uses the Gaussian **location family**

```text
M_Sigma = {N(mu, Sigma) : mu in R^d}
```

where `Sigma` is fixed while the mean varies. In mean coordinates,

```text
g_mu = Sigma^-1
```

This metric is constant. Therefore:

- the location family is flat;
- its Riemann curvature tensor and scalar curvature are exactly zero;
- its Fisher--Rao distance is the Mahalanobis distance when both endpoints use the same covariance;
- covariance correlations do not create curvature in this restricted manifold.

This project does **not** claim to implement the complete Fisher metric or Levi-Civita curvature of the full mean-plus-covariance Gaussian family.

## Other operations

The project also provides operations involving two arbitrary nonsingular Gaussians:

- `kl_divergence`: asymmetric KL divergence;
- `symmetric_kl`: averaged Jeffreys divergence, which is symmetric but not a metric because it can fail the triangle inequality;
- `exponential_geodesic`: an exponential-connection path obtained by interpolating Gaussian natural parameters.

An exponential-connection path is not generally the shortest Fisher--Rao path. Its `length` is explicitly an approximation obtained by applying a midpoint rule to the full Gaussian Fisher line element:

```text
ds^2 = dmu^T Sigma^-1 dmu
     + 1/2 tr(Sigma^-1 dSigma Sigma^-1 dSigma)
```

The sampled path retains both mean and covariance at every state.

## Install

From a source checkout:

```bash
python -m pip install .
```

Development installation:

```bash
python -m pip install -e '.[test]'
```

Runtime dependencies are NumPy and SciPy.

## Usage

### Fit and analyze a Gaussian location family

```python
import numpy as np

from agent_information_geometry import AgentInformationGeometry

rng = np.random.default_rng(42)
embeddings = rng.standard_normal((100, 5))

analyzer = AgentInformationGeometry()
result = analyzer.analyze(embeddings)

print(result["manifold"])
print(result["fisher"].matrix)
print(result["curvature"].scalar_curvature)  # exactly 0.0
```

`fit_gaussian` requires at least `dimension + 1` finite samples. This prevents regularization from hiding an underdetermined sample covariance.

### Compare Gaussian states with divergences

```python
mu1 = np.zeros(5)
sigma1 = np.eye(5)
mu2 = np.ones(5)
sigma2 = 2.0 * np.eye(5)

kl = analyzer.kl_divergence(mu1, sigma1, mu2, sigma2)
jeffreys = analyzer.symmetric_kl(mu1, sigma1, mu2, sigma2)
```

Neither return value is presented as a metric distance.

### Sample an exponential-connection path

```python
path = analyzer.exponential_geodesic(
    mu1, sigma1, mu2, sigma2, n_steps=10
)

print(path.connection)              # exponential
print(path.length_method)           # discrete_midpoint_fisher
print(path.length_is_approximate)   # True
print(path.states[0].mean)
print(path.states[0].covariance)
```

`geodesic(...)` remains as a deprecated compatibility alias and emits a `DeprecationWarning` because its old name overstates the result.

### Mean-coordinate natural gradient

```python
gradient = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
mu_new, unchanged_sigma = analyzer.natural_gradient(
    mu1, sigma1, gradient, learning_rate=0.01
)
```

This performs `mu_new = mu - learning_rate * Sigma @ gradient` on the fixed-covariance location family. Convergence depends on the objective and step-size policy; no universal speed advantage over ordinary gradient descent is claimed.

### Local demo

```bash
python agent_information_geometry.py --demo
```

A separate runnable example is available at `examples/basic_usage.py`.

## API

| Method | Returns | Contract |
|---|---|---|
| `fit_gaussian(embeddings)` | `(mu, sigma)` | Regularized Gaussian fit after rank and finiteness checks |
| `fisher_information(mu, sigma)` | `FisherMetric` | Exact mean block for fixed covariance |
| `kl_divergence(mu1, sigma1, mu2, sigma2)` | `float` | Asymmetric Gaussian KL divergence |
| `symmetric_kl(mu1, sigma1, mu2, sigma2)` | `float` | Averaged Jeffreys divergence; not a metric |
| `exponential_geodesic(...)` | `GeodesicPath` | Sampled e-geodesic plus approximate Fisher length |
| `curvature(mu, sigma)` | `CurvatureTensor` | Exact zero curvature of the location family |
| `natural_gradient(...)` | `(mu_new, sigma)` | Mean update at fixed covariance |
| `analyze(embeddings)` | `dict` | Fit plus location-family geometry |

## Numerical guarantees and limits

- Means, embeddings, gradients, and covariance matrices must be finite.
- Covariance matrices must be square, dimension-compatible, symmetric, and positive definite.
- Covariances are validated by Cholesky factorization; linear solves use symmetric-system drivers, and explicit matrix inversion is avoided in core computations.
- KL roundoff is clamped only within a scale-aware floating-point tolerance. A materially negative result raises an error.
- Fisher determinants, volume elements, divergences, path segments, and updates that cannot be represented as finite floats fail closed with `OverflowError`.
- The e-geodesic length is discretization-dependent. Increase `n_steps` to study convergence; do not report it as an exact Fisher--Rao distance.

## Tests

```bash
python -m pytest -q
```

The suite includes malformed inputs, non-SPD covariance matrices, a direct Jeffreys triangle-inequality counterexample, exact flatness tests, natural-parameter interpolation checks, and packaging smoke tests run during local release verification.

## Project policy

- Security reporting: `SECURITY.md`
- Contributions: `CONTRIBUTING.md`
- Changes: `CHANGELOG.md`
- Citation metadata: `CITATION.cff`

## License

MIT

## Related

- [agent-memory-topology](https://github.com/Kubo-cmd/agent-memory-topology) — Persistent homology for memory
- [agent-wasserstein-geometry](https://github.com/Kubo-cmd/agent-wasserstein-geometry) — Optimal transport for agent states

## Agent Math Series

Part of a 12-repo series applying advanced mathematics to agent systems:

- [agent-category-theory](https://github.com/Kubo-cmd/agent-category-theory) - Composition algebra
- [agent-lie-groups](https://github.com/Kubo-cmd/agent-lie-groups) - Continuous symmetry
- [agent-knot-theory](https://github.com/Kubo-cmd/agent-knot-theory) - Entanglement invariants
- [agent-tqft](https://github.com/Kubo-cmd/agent-tqft) - Topological QFT
- [agent-operad-theory](https://github.com/Kubo-cmd/agent-operad-theory) - Multi-input composition
- [agent-homotopy-type-theory](https://github.com/Kubo-cmd/agent-homotopy-type-theory) - Identity types
- [agent-topos-theory](https://github.com/Kubo-cmd/agent-topos-theory) - Logic and geometry
- [agent-sheaf-theory](https://github.com/Kubo-cmd/agent-sheaf-theory) - Local-to-global data
- [agent-representation-theory](https://github.com/Kubo-cmd/agent-representation-theory) - Symmetry representations
- [agent-information-geometry](https://github.com/Kubo-cmd/agent-information-geometry) - Fisher information
- [agent-wasserstein-geometry](https://github.com/Kubo-cmd/agent-wasserstein-geometry) - Optimal transport
- [agent-memory-topology](https://github.com/Kubo-cmd/agent-memory-topology) - Persistent homology
