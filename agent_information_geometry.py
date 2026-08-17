#!/usr/bin/env python3
"""
Agent Information Geometry — Riemannian geometry of agent memory distributions.

Uses Fisher information as the metric tensor to measure "information distance"
between agent states, compute geodesics (optimal update paths), and detect
curvature (memory correlations).

Based on Amari's information geometry framework.
"""

from __future__ import annotations

import numpy as np
from scipy import linalg
from scipy.stats import multivariate_normal
from dataclasses import dataclass
from typing import List, Tuple, Optional
import argparse


@dataclass
class FisherMetric:
    """Fisher information matrix at a point on the statistical manifold."""
    matrix: np.ndarray  # (d, d) Fisher information matrix
    determinant: float  # det(g) — volume element
    inverse: np.ndarray  # g^{-1} — for natural gradient


@dataclass
class GeodesicPath:
    """Geodesic (shortest information path) between two agent states."""
    points: List[np.ndarray]  # States along geodesic
    length: float  # Total information distance
    velocities: List[np.ndarray]  # Tangent vectors at each point


@dataclass
class CurvatureTensor:
    """Riemann curvature tensor — measures manifold curvature."""
    R: np.ndarray  # (d, d, d, d) Riemann tensor
    scalar_curvature: float  # Ricci scalar — overall curvature
    is_flat: bool  # True if curvature ≈ 0 (independent memories)


class AgentInformationGeometry:
    """
    Information geometry for agent memory distributions.
    
    Treats agent memory embeddings as points on a statistical manifold where:
    - Distance = KL divergence (information-theoretic distinguishability)
    - Metric = Fisher information (local sensitivity)
    - Geodesics = optimal memory update paths
    - Curvature = memory correlations
    """
    
    def __init__(self, epsilon: float = 1e-8):
        """
        Args:
            epsilon: Numerical stability constant
        """
        self.epsilon = epsilon
    
    def fit_gaussian(self, embeddings: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Fit multivariate Gaussian to memory embeddings.
        
        Args:
            embeddings: (n, d) array of memory embeddings
            
        Returns:
            mu: (d,) mean vector
            sigma: (d, d) covariance matrix
        """
        if not isinstance(embeddings, np.ndarray):
            embeddings = np.array(embeddings)
        
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D array, got {embeddings.ndim}D")
        
        n, d = embeddings.shape
        if n < d:
            raise ValueError(f"Need at least {d} samples for {d}D embeddings, got {n}")
        
        mu = np.mean(embeddings, axis=0)
        sigma = np.cov(embeddings, rowvar=False)
        
        # Regularize covariance
        sigma += self.epsilon * np.eye(d)
        
        return mu, sigma
    
    def fisher_information(
        self,
        mu: np.ndarray,
        sigma: np.ndarray,
    ) -> FisherMetric:
        """
        Compute Fisher information matrix for Gaussian distribution.
        
        For N(μ, Σ), the Fisher metric has closed form:
        - g_μμ = Σ^{-1} (mean part)
        - g_σσ = (1/2) Σ^{-1} ⊗ Σ^{-1} (covariance part)
        
        We use the mean part for simplicity: g = Σ^{-1}
        
        Args:
            mu: (d,) mean vector
            sigma: (d, d) covariance matrix
            
        Returns:
            FisherMetric with matrix, determinant, inverse
        """
        sigma_inv = linalg.inv(sigma)
        det = linalg.det(sigma_inv)
        
        return FisherMetric(
            matrix=sigma_inv,
            determinant=det,
            inverse=sigma,  # (Σ^{-1})^{-1} = Σ
        )
    
    def kl_divergence(
        self,
        mu1: np.ndarray,
        sigma1: np.ndarray,
        mu2: np.ndarray,
        sigma2: np.ndarray,
    ) -> float:
        """
        Compute KL divergence D_KL(N1 || N2) between two Gaussians.
        
        This is the natural distance on the statistical manifold.
        
        Formula:
        D_KL = (1/2) [tr(Σ2^{-1} Σ1) + (μ2-μ1)^T Σ2^{-1} (μ2-μ1) - d + ln(det(Σ2)/det(Σ1))]
        
        Args:
            mu1, sigma1: First distribution parameters
            mu2, sigma2: Second distribution parameters
            
        Returns:
            KL divergence (non-negative, 0 iff identical)
        """
        d = len(mu1)
        sigma2_inv = linalg.inv(sigma2)
        
        # Term 1: tr(Σ2^{-1} Σ1)
        term1 = np.trace(sigma2_inv @ sigma1)
        
        # Term 2: (μ2-μ1)^T Σ2^{-1} (μ2-μ1)
        diff = mu2 - mu1
        term2 = diff @ sigma2_inv @ diff
        
        # Term 3: -d
        term3 = -d
        
        # Term 4: ln(det(Σ2)/det(Σ1))
        sign1, logdet1 = np.linalg.slogdet(sigma1)
        sign2, logdet2 = np.linalg.slogdet(sigma2)
        term4 = logdet2 - logdet1
        
        kl = 0.5 * (term1 + term2 + term3 + term4)
        
        return max(0.0, kl)  # Numerical stability
    
    def symmetric_kl(
        self,
        mu1: np.ndarray,
        sigma1: np.ndarray,
        mu2: np.ndarray,
        sigma2: np.ndarray,
    ) -> float:
        """
        Compute symmetric KL divergence (Jeffreys divergence).
        
        J(N1, N2) = (1/2) [D_KL(N1||N2) + D_KL(N2||N1)]
        
        This is the true metric (satisfies triangle inequality).
        """
        kl12 = self.kl_divergence(mu1, sigma1, mu2, sigma2)
        kl21 = self.kl_divergence(mu2, sigma2, mu1, sigma1)
        return 0.5 * (kl12 + kl21)
    
    def geodesic(
        self,
        mu1: np.ndarray,
        sigma1: np.ndarray,
        mu2: np.ndarray,
        sigma2: np.ndarray,
        n_steps: int = 10,
    ) -> GeodesicPath:
        """
        Compute geodesic (shortest information path) between two distributions.
        
        For Gaussian manifolds, the geodesic is approximated by linear
        interpolation in natural parameters (η1 = Σ^{-1}μ, η2 = -Σ^{-1}/2).
        
        Args:
            mu1, sigma1: Starting distribution
            mu2, sigma2: Target distribution
            n_steps: Number of intermediate points
            
        Returns:
            GeodesicPath with points, length, velocities
        """
        # Natural parameters
        sigma1_inv = linalg.inv(sigma1)
        sigma2_inv = linalg.inv(sigma2)
        
        eta1_mean = sigma1_inv @ mu1
        eta1_cov = -0.5 * sigma1_inv
        
        eta2_mean = sigma2_inv @ mu2
        eta2_cov = -0.5 * sigma2_inv
        
        # Interpolate in natural parameter space
        points = []
        velocities = []
        
        for t in np.linspace(0, 1, n_steps + 2):
            # Interpolate natural parameters
            eta_mean_t = (1 - t) * eta1_mean + t * eta2_mean
            eta_cov_t = (1 - t) * eta1_cov + t * eta2_cov
            
            # Convert back to standard parameters
            sigma_t_inv = -2 * eta_cov_t
            sigma_t = linalg.inv(sigma_t_inv)
            mu_t = sigma_t @ eta_mean_t
            
            points.append(mu_t)
        
        # Compute velocities (finite differences)
        for i in range(len(points) - 1):
            velocity = points[i + 1] - points[i]
            velocities.append(velocity)
        velocities.append(velocities[-1])  # Duplicate last
        
        # Compute total length (sum of KL distances)
        total_length = 0.0
        for i in range(len(points) - 1):
            # Approximate sigma at each point
            sigma_approx = sigma1  # Simplified
            if i > 0 and i < len(points) - 1:
                # Better approximation: interpolate sigma
                t = i / (len(points) - 1)
                sigma_approx = (1 - t) * sigma1 + t * sigma2
            
            # KL distance
            mu_next = points[i + 1] if i + 1 < len(points) else points[-1]
            sigma_next = sigma1 if i + 1 == 0 else ((i + 1) / (len(points) - 1)) * sigma2 + (1 - (i + 1) / (len(points) - 1)) * sigma1
            total_length += np.sqrt(2 * self.kl_divergence(points[i], sigma_approx, mu_next, sigma_next))
        
        return GeodesicPath(
            points=points,
            length=total_length,
            velocities=velocities,
        )
    
    def curvature(
        self,
        mu: np.ndarray,
        sigma: np.ndarray,
    ) -> CurvatureTensor:
        """
        Compute Riemann curvature tensor at a point.
        
        For Gaussian manifolds, the curvature is:
        - Flat (R=0) if distribution is exponential family with independent components
        - Curved (R≠0) if components are correlated
        
        We compute the scalar curvature (Ricci scalar) as a summary.
        
        Args:
            mu: Mean vector
            sigma: Covariance matrix
            
        Returns:
            CurvatureTensor with R, scalar_curvature, is_flat
        """
        d = len(mu)
        sigma_inv = linalg.inv(sigma)
        
        # For Gaussian manifold, Riemann tensor has closed form
        # R_{ijkl} = (1/4) (g_{ik} g_{jl} - g_{il} g_{jk})
        # where g = Σ^{-1} is the Fisher metric
        
        R = np.zeros((d, d, d, d))
        for i in range(d):
            for j in range(d):
                for k in range(d):
                    for l in range(d):
                        R[i, j, k, l] = 0.25 * (
                            sigma_inv[i, k] * sigma_inv[j, l] -
                            sigma_inv[i, l] * sigma_inv[j, k]
                        )
        
        # Ricci tensor: R_{jl} = Σ_i R_{ijil}
        ricci = np.zeros((d, d))
        for j in range(d):
            for l in range(d):
                for i in range(d):
                    ricci[j, l] += R[i, j, i, l]
        
        # Scalar curvature: R = Σ_{jl} g^{jl} R_{jl}
        scalar = np.trace(sigma @ ricci)
        
        # Check if flat
        is_flat = np.abs(scalar) < 1e-6
        
        return CurvatureTensor(
            R=R,
            scalar_curvature=scalar,
            is_flat=is_flat,
        )
    
    def natural_gradient(
        self,
        mu: np.ndarray,
        sigma: np.ndarray,
        gradient: np.ndarray,
        learning_rate: float = 0.01,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute natural gradient descent step.
        
        Natural gradient: Δθ = -η F^{-1} ∇L
        where F is Fisher information, ∇L is Euclidean gradient.
        
        This accounts for the manifold geometry and converges faster.
        
        Args:
            mu: Current mean
            sigma: Current covariance
            gradient: Euclidean gradient w.r.t. mu
            learning_rate: Step size
            
        Returns:
            mu_new, sigma_new: Updated parameters
        """
        fisher = self.fisher_information(mu, sigma)
        
        # Natural gradient for mean: F^{-1} ∇L = Σ ∇L
        natural_grad = fisher.inverse @ gradient
        
        # Update
        mu_new = mu - learning_rate * natural_grad
        sigma_new = sigma  # Keep sigma fixed for simplicity
        
        return mu_new, sigma_new
    
    def analyze(
        self,
        embeddings: np.ndarray,
    ) -> dict:
        """
        Full information geometry analysis of agent memory.
        
        Args:
            embeddings: (n, d) array of memory embeddings
            
        Returns:
            Dictionary with:
            - mu, sigma: Gaussian parameters
            - fisher: Fisher information metric
            - curvature: Curvature tensor
            - volume: Manifold volume element
            - is_flat: Whether memory is independent
        """
        embeddings = self._validate_embeddings(embeddings)
        
        # Fit Gaussian
        mu, sigma = self.fit_gaussian(embeddings)
        
        # Fisher information
        fisher = self.fisher_information(mu, sigma)
        
        # Curvature
        curvature = self.curvature(mu, sigma)
        
        # Volume element
        volume = np.sqrt(fisher.determinant)
        
        return {
            "mu": mu,
            "sigma": sigma,
            "fisher": fisher,
            "curvature": curvature,
            "volume": volume,
            "is_flat": curvature.is_flat,
            "n_memories": len(embeddings),
            "dimension": embeddings.shape[1],
        }
    
    def _validate_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """Validate and convert embeddings."""
        if not isinstance(embeddings, np.ndarray):
            embeddings = np.array(embeddings)
        
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D array, got {embeddings.ndim}D")
        
        return embeddings


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Agent Information Geometry — Riemannian geometry of memory"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demonstration with synthetic data",
    )
    
    args = parser.parse_args()
    
    if args.demo:
        print("=" * 70)
        print("Agent Information Geometry — Demonstration")
        print("=" * 70)
        print()
        
        # Create analyzer
        analyzer = AgentInformationGeometry()
        
        # Generate synthetic agent memories
        np.random.seed(42)
        n_memories = 100
        d = 5
        
        # Two clusters (independent knowledge domains)
        cluster1 = np.random.randn(n_memories // 2, d) + np.array([2, 0, 0, 0, 0])
        cluster2 = np.random.randn(n_memories // 2, d) + np.array([-2, 0, 0, 0, 0])
        embeddings = np.vstack([cluster1, cluster2])
        
        print(f"Generated {n_memories} memories in {d}D space")
        print(f"  Cluster 1: centered at [2, 0, 0, 0, 0]")
        print(f"  Cluster 2: centered at [-2, 0, 0, 0, 0]")
        print()
        
        # Analyze
        result = analyzer.analyze(embeddings)
        
        print("Analysis:")
        print(f"  Mean: {result['mu']}")
        print(f"  Covariance shape: {result['sigma'].shape}")
        print(f"  Fisher determinant: {result['fisher'].determinant:.6f}")
        print(f"  Manifold volume: {result['volume']:.6f}")
        print(f"  Scalar curvature: {result['curvature'].scalar_curvature:.6f}")
        print(f"  Is flat (independent)? {result['is_flat']}")
        print()
        
        # Compare two different memory states
        print("Comparing two memory states:")
        mu1 = np.array([2, 0, 0, 0, 0])
        sigma1 = np.eye(d)
        mu2 = np.array([-2, 0, 0, 0, 0])
        sigma2 = np.eye(d)
        
        kl = analyzer.kl_divergence(mu1, sigma1, mu2, sigma2)
        symmetric_kl = analyzer.symmetric_kl(mu1, sigma1, mu2, sigma2)
        
        print(f"  KL divergence: {kl:.6f}")
        print(f"  Symmetric KL (Jeffreys): {symmetric_kl:.6f}")
        print()
        
        # Compute geodesic
        print("Computing geodesic (optimal update path):")
        geodesic = analyzer.geodesic(mu1, sigma1, mu2, sigma2, n_steps=5)
        print(f"  Path length: {geodesic.length:.6f}")
        print(f"  Number of points: {len(geodesic.points)}")
        print(f"  Start: {geodesic.points[0]}")
        print(f"  End: {geodesic.points[-1]}")
        print()
        
        # Natural gradient
        print("Natural gradient descent:")
        gradient = np.array([1, 0, 0, 0, 0])  # Euclidean gradient
        mu_new, sigma_new = analyzer.natural_gradient(mu1, sigma1, gradient, learning_rate=0.1)
        print(f"  Euclidean gradient: {gradient}")
        print(f"  Updated mean: {mu_new}")
        print(f"  (Natural gradient accounts for manifold curvature)")
        print()
        
        print("=" * 70)
        print("Analysis complete!")
        print("=" * 70)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
