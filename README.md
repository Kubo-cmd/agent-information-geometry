# Agent Information Geometry

Riemannian geometry of agent memory distributions — using Fisher information as the metric tensor to measure information-theoretic distances between agent states.

## The Problem

Standard distance metrics (cosine similarity, Euclidean distance) treat memory embeddings as points in flat space. But agent memory is a **statistical manifold** — a curved space where:

- Distance should reflect **information-theoretic distinguishability** (how hard is it to tell two memory states apart?)
- Updates should follow **geodesics** (the shortest path on the curved manifold, not a straight line in embedding space)
- Memory correlations create **curvature** (independent memories = flat, correlated = curved)

This repo applies Amari's information geometry framework to agent memory.

## The Math

A Gaussian distribution N(μ, Σ) over memory embeddings defines a point on the statistical manifold. The **Fisher information matrix** serves as the Riemannian metric tensor:

```
g_ij = E[∂log p/∂θ_i · ∂log p/∂θ_j]
```

For Gaussians: `g = Σ⁻¹` (the inverse covariance).

From this metric, we get:
- **KL divergence**: Natural (asymmetric) distance between distributions
- **Jeffreys divergence**: Symmetric KL = true metric on the manifold
- **Geodesics**: Optimal memory update trajectories
- **Curvature tensor**: Detects memory correlations
- **Natural gradient**: Geometry-aware optimization (converges faster than SGD)

## Install

```bash
pip install numpy scipy
```

No other dependencies. Pure numerical computation.

## Usage

### Full analysis

```python
from agent_information_geometry import AgentInformationGeometry
import numpy as np

analyzer = AgentInformationGeometry()

# Your agent's memory embeddings (n_memories × d_dimensions)
embeddings = np.random.randn(100, 5)

result = analyzer.analyze(embeddings)
print(f"Fisher determinant: {result['fisher'].determinant}")
print(f"Scalar curvature:   {result['curvature'].scalar_curvature}")
print(f"Is flat (independent)? {result['is_flat']}")
print(f"Manifold volume:    {result['volume']}")
```

### Compare two memory states

```python
mu1 = np.array([2, 0, 0, 0, 0])
sigma1 = np.eye(5)
mu2 = np.array([-2, 0, 0, 0, 0])
sigma2 = np.eye(5)

# Asymmetric KL divergence
kl = analyzer.kl_divergence(mu1, sigma1, mu2, sigma2)

# Symmetric (Jeffreys) distance
j = analyzer.symmetric_kl(mu1, sigma1, mu2, sigma2)
```

### Compute geodesic (optimal update path)

```python
path = analyzer.geodesic(mu1, sigma1, mu2, sigma2, n_steps=10)
print(f"Information distance: {path.length}")
print(f"Intermediate states:  {len(path.points)}")
```

### Natural gradient descent

```python
# Euclidean gradient of some loss w.r.t. mean
gradient = np.array([1.0, 0.0, 0.0, 0.0, 0.0])

# Natural gradient accounts for manifold curvature
mu_new, sigma_new = analyzer.natural_gradient(
    mu1, sigma1, gradient, learning_rate=0.01
)
```

### CLI demo

```bash
python agent_information_geometry.py --demo
```

## API

### `AgentInformationGeometry(epsilon=1e-8)`

| Method | Returns | Description |
|--------|---------|-------------|
| `fit_gaussian(embeddings)` | `(mu, sigma)` | Fit Gaussian to memory embeddings |
| `fisher_information(mu, sigma)` | `FisherMetric` | Compute Fisher metric tensor |
| `kl_divergence(mu1, σ1, mu2, σ2)` | `float` | Asymmetric KL divergence |
| `symmetric_kl(mu1, σ1, mu2, σ2)` | `float` | Jeffreys divergence (symmetric) |
| `geodesic(mu1, σ1, mu2, σ2, n_steps)` | `GeodesicPath` | Shortest information path |
| `curvature(mu, sigma)` | `CurvatureTensor` | Riemann curvature at a point |
| `natural_gradient(mu, σ, grad, lr)` | `(mu_new, σ_new)` | Geometry-aware update step |
| `analyze(embeddings)` | `dict` | Full analysis pipeline |

## Why This Matters for Agents

1. **Memory compression**: Curvature tells you which memories are correlated → compress together
2. **State comparison**: KL divergence measures how different two agent states truly are
3. **Learning paths**: Geodesics show the optimal trajectory for memory updates
4. **Better optimization**: Natural gradient converges faster than Euclidean gradient
5. **Anomaly detection**: High-curvature regions = unusual memory configurations

## Tests

```bash
pip install pytest
python -m pytest tests/ -v
```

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

