"""Exact linear-Gaussian DAG interventions and prediction goals.

Model: X = B X + eps, eps_i independent with variance d_i > 0, B strictly
lower-triangular after the given node order (parents have smaller index).
All coefficients and variances are Fractions, so every covariance below
is exact.

Intervention do(X_i = c): row i of B is zeroed and d_i := 0.
Observation of X_i: Gaussian conditioning, Sigma - Sigma e_i e_i^T Sigma
/ Sigma_ii.

Prediction goal: scalar g(t).X with g(t) = (1-t) e_a + t e_b, t in [0,1].
The post-action predictive variance is a quadratic polynomial in t with
Fraction coefficients (returned as (c0, c1, c2) for c0 + c1 t + c2 t^2).
"""

from fractions import Fraction
import math
import random

F = Fraction


class DAG:
    def __init__(self, B, d):
        n = len(d)
        assert len(B) == n and all(len(row) == n for row in B)
        for i in range(n):
            assert d[i] > 0
            for j in range(n):
                if j >= i:
                    assert B[i][j] == 0, "B must be strictly lower-triangular"
        self.B = [list(row) for row in B]
        self.d = list(d)
        self.n = n


def _solve_lower(M, rhs_cols):
    """Solve M Y = rhs_cols for lower-triangular M (Fraction)."""
    n = len(M)
    m = len(rhs_cols[0])
    Y = [[F(0)] * m for _ in range(n)]
    for i in range(n):
        for k in range(m):
            s = rhs_cols[i][k] - sum(M[i][j] * Y[j][k] for j in range(i))
            Y[i][k] = s / M[i][i]
    return Y


def covariance(B, d):
    """Sigma = (I-B)^-1 diag(d) (I-B)^-T, exact."""
    n = len(d)
    M = [[(F(1) if i == j else F(0)) - B[i][j] for j in range(n)]
         for i in range(n)]
    ident = [[F(1) if i == j else F(0) for j in range(n)] for i in range(n)]
    A = _solve_lower(M, ident)  # A = (I-B)^-1
    return [[sum(A[i][k] * d[k] * A[j][k] for k in range(n))
             for j in range(n)] for i in range(n)]


def intervention_covariance(dag, i):
    B = [list(row) for row in dag.B]
    d = list(dag.d)
    B[i] = [F(0)] * dag.n
    d[i] = F(0)
    return covariance(B, d)


def observation_covariance(dag, i):
    S = covariance(dag.B, dag.d)
    n = dag.n
    return [[S[a][b] - S[a][i] * S[i][b] / S[i][i] for b in range(n)]
            for a in range(n)]


def goal_variance_poly(Sigma, a, b):
    """Var((1-t) X_a + t X_b) as exact quadratic (c0, c1, c2)."""
    va, vb, cab = Sigma[a][a], Sigma[b][b], Sigma[a][b]
    # (1-t)^2 va + 2 t (1-t) cab + t^2 vb
    return (va, 2 * cab - 2 * va, va - 2 * cab + vb)


def poly_eval(p, t):
    return p[0] + p[1] * t + p[2] * t * t


def poly_min_on_interval(p, lo, hi):
    """Exact minimum of a quadratic on [lo, hi] (Fractions)."""
    cands = [poly_eval(p, lo), poly_eval(p, hi)]
    if p[2] > 0:
        t_star = -p[1] / (2 * p[2])
        if lo < t_star < hi:
            cands.append(poly_eval(p, t_star))
    return min(cands)


def pairwise_crossings(p, q):
    """Real roots in (0,1) of p - q, as floats, each bracket-verified by
    exact Fraction sign evaluations on a fine rational grid around it.
    Returns list of (root_float, verified_bool)."""
    d = (p[0] - q[0], p[1] - q[1], p[2] - q[2])
    roots = []
    if d[2] == 0:
        if d[1] != 0:
            r = -d[0] / d[1]
            if 0 < r < 1:
                roots.append(float(r))
    else:
        disc = d[1] * d[1] - 4 * d[2] * d[0]
        if disc > 0:
            sq = math.sqrt(float(disc))
            for sgn in (1, -1):
                r = (-float(d[1]) + sgn * sq) / (2 * float(d[2]))
                if 0 < r < 1:
                    roots.append(r)
        elif disc == 0:
            r = -d[1] / (2 * d[2])
            if 0 < r < 1:
                roots.append(float(r))
    out = []
    for r in sorted(roots):
        # verify a sign change (or touch) with exact evaluations
        eps = F(1, 10 ** 6)
        lo = max(F(0), F(r).limit_denominator(10 ** 9) - eps)
        hi = min(F(1), F(r).limit_denominator(10 ** 9) + eps)
        vlo, vhi = poly_eval(d, lo), poly_eval(d, hi)
        out.append((r, vlo == 0 or vhi == 0 or (vlo < 0) != (vhi < 0)
                    or abs(float(vlo)) < 1e-9))
    return out


def winner_at(polys, t):
    """Index of the smallest polynomial at exact t (ties -> smallest)."""
    vals = [poly_eval(p, t) for p in polys]
    return min(range(len(polys)), key=lambda i: (vals[i], i))


def envelope_switches(polys, grid=2000):
    """Winner sequence on a rational grid; returns (switches, winners)."""
    winners = []
    for k in range(grid + 1):
        w = winner_at(polys, F(k, grid))
        if not winners or winners[-1] != w:
            winners.append(w)
    return len(winners) - 1, winners


def stability_tests(polys, cand, lo, hi):
    """Three certificates that `cand` stays optimal on [lo, hi].

    endpoint: cand is (weakly) best at both ends -- unsound for quadratics.
    margin:   endpoint margin exceeds a Lipschitz bound L*(hi-lo) with
              L = max_j max|d/dt (p_j - p_cand)| on the interval -- sound
              but conservative.
    sharp:    exact min of every difference quadratic >= 0 -- sound and
              complete.
    """
    others = [j for j in range(len(polys)) if j != cand]
    diffs = {j: tuple(polys[j][k] - polys[cand][k] for k in range(3))
             for j in others}
    endpoint = all(poly_eval(diffs[j], lo) >= 0 and
                   poly_eval(diffs[j], hi) >= 0 for j in others)
    sharp = all(poly_min_on_interval(diffs[j], lo, hi) >= 0 for j in others)
    margin = True
    for j in others:
        d = diffs[j]
        # derivative d1 + 2 d2 t is linear: max abs at an endpoint
        L = max(abs(d[1] + 2 * d[2] * lo), abs(d[1] + 2 * d[2] * hi))
        m = min(poly_eval(d, lo), poly_eval(d, hi))
        if m < L * (hi - lo) / 2:
            margin = False
            break
    return {"endpoint": endpoint, "margin": margin, "sharp": sharp}


def normalized_errors(Sigma, prior):
    """Per-output variance ratios Sigma_jj / prior_jj (Fractions; the
    intervened node itself has ratio 0)."""
    return [Sigma[j][j] / prior[j][j] for j in range(len(prior))]


def random_dag(rng, n, edge_p=0.45):
    """Seeded random DAG with rational coefficients in
    {+-1/2, +-1, +-3/2, +-2} and noise variances in {1/2, 1, 2, 4}."""
    coeffs = [F(-2), F(-3, 2), F(-1), F(-1, 2), F(1, 2), F(1), F(3, 2), F(2)]
    B = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i):
            if rng.random() < edge_p:
                B[i][j] = rng.choice(coeffs)
    d = [rng.choice([F(1, 2), F(1), F(2), F(4)]) for _ in range(n)]
    return DAG(B, d)


def all_action_polys(dag, a, b, kind="intervene"):
    """Goal-variance polynomials for acting on every node."""
    polys = []
    for i in range(dag.n):
        S = (intervention_covariance(dag, i) if kind == "intervene"
             else observation_covariance(dag, i))
        polys.append(goal_variance_poly(S, a, b))
    return polys
