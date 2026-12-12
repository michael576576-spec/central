"""Simulation-free spectral thresholds for simple undirected graphs.

normal_gnp_proxy is a dense-GNP asymptotic formula, used only as a heuristic
when compared with a GNM null. gnm_degree_bound has a finite-sample GNM bound.
"""
from __future__ import annotations

import math
import networkx as nx
from scipy.stats import hypergeom, norm

from centrality_test import compute_spectral_radius


METHODS = ("normal_gnp_proxy", "gnm_degree_bound", "normal_gnp_first_order")


def spectral_threshold(n: int, m: int, alpha: float = 0.05,
                       method: str = "gnm_degree_bound") -> float:
    """Reject only if rho > threshold; no simulation or fitted coefficients.

    Degree bound: D ~ Hypergeom(C(n,2), n-1, m), rho <= max degree.
    Find the smallest r with n*P(D>=r)<=alpha, and return r-1.
    Binary search evaluates logarithmic survival probabilities for stability.
    """
    if n < 0 or not 0 <= m <= n * (n - 1) // 2:
        raise ValueError("Invalid simple-graph node/edge counts")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    if method not in METHODS:
        raise ValueError(f"Unknown method: {method}")
    if n == 0:
        return math.inf
    total = n * (n - 1) // 2
    # These null ensembles each contain a single adjacency matrix.
    if m == 0 or m == total:
        return float(n - 1 if m else 0)
    p = m / total
    if method in ("normal_gnp_proxy", "normal_gnp_first_order"):
        correction = 1 - p if method == "normal_gnp_proxy" else 0.0
        return float((n - 1) * p + correction
                     + norm.isf(alpha) * math.sqrt(2 * p * (1 - p)))
    lo, hi = 0, min(n - 1, m) + 1
    target = math.log(alpha) - math.log(n)
    while lo < hi:
        mid = (lo + hi) // 2
        if hypergeom.logsf(mid - 1, total, n - 1, m) <= target:
            hi = mid
        else:
            lo = mid + 1
    return float(lo - 1)


def test_hub_threshold(G: nx.Graph, alpha: float = 0.05,
                       method: str = "gnm_degree_bound") -> dict:
    """Compute the observed eigenvalue once and compare it to a threshold.

    A small numerical tolerance prevents roundoff rejection of deterministic
    nulls; its effect is conservative for the degree bound.
    """
    if G.is_directed() or G.is_multigraph() or nx.number_of_selfloops(G):
        raise ValueError("Expected a simple, undirected graph without loops")
    observed = compute_spectral_radius(G)
    threshold = spectral_threshold(len(G), G.number_of_edges(), alpha, method)
    tolerance = 1e-10 * max(1.0, abs(threshold)) if math.isfinite(threshold) else 0
    return {"observed": observed, "threshold": threshold,
            "reject_H0": bool(observed > threshold + tolerance),
            "guarantee": "finite_sample_gnm" if method == "gnm_degree_bound"
            else "heuristic_for_gnm"}
