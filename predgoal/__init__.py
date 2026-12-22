"""predgoal-lab: when does the prediction goal change the next intervention?

Exact (Fraction) linear-Gaussian DAG model.  An intervention do(X_i = c)
removes the incoming edges of X_i and zeroes its noise; the predictive
goal is the scalar  g(t) . X  with g(t) = (1-t) e_a + t e_b, so the
post-intervention predictive variance of every candidate is an exact
quadratic polynomial in t.  Rankings, crossings, endpoint-vs-sharp
stability certificates and target-vs-all trade-offs are all computed
exactly; floats appear only for geometric-mean summaries and root
locations that are then bracket-verified with Fractions.
"""

from .core import (
    DAG,
    covariance,
    intervention_covariance,
    observation_covariance,
    goal_variance_poly,
    poly_eval,
    poly_min_on_interval,
    pairwise_crossings,
    winner_at,
    envelope_switches,
    stability_tests,
    normalized_errors,
    random_dag,
)

__all__ = [
    "DAG",
    "covariance",
    "intervention_covariance",
    "observation_covariance",
    "goal_variance_poly",
    "poly_eval",
    "poly_min_on_interval",
    "pairwise_crossings",
    "winner_at",
    "envelope_switches",
    "stability_tests",
    "normalized_errors",
    "random_dag",
]
