import random
import unittest
from fractions import Fraction as F

from predgoal.core import (
    DAG, covariance, intervention_covariance, observation_covariance,
    goal_variance_poly, poly_eval, poly_min_on_interval, pairwise_crossings,
    winner_at, envelope_switches, stability_tests, normalized_errors,
    random_dag, all_action_polys,
)


def worked():
    B = [[F(0)] * 6 for _ in range(6)]
    B[1][0] = F(-1, 2)
    B[2][1] = F(-2)
    B[3][0] = F(-2); B[3][2] = F(-1, 2)
    B[4][0] = F(2); B[4][1] = F(-1)
    B[5][1] = F(2); B[5][3] = F(-3, 2)
    d = [F(2), F(4), F(4), F(4), F(1, 2), F(1, 2)]
    return DAG(B, d)


class TestCovariance(unittest.TestCase):
    def test_chain_covariance_exact(self):
        # X0=eps0 (var1), X1=2 X0+eps1 (var1): Var X1=5, Cov=2
        B = [[F(0), F(0)], [F(2), F(0)]]
        S = covariance(B, [F(1), F(1)])
        self.assertEqual(S, [[F(1), F(2)], [F(2), F(5)]])

    def test_intervention_cuts_parents_and_noise(self):
        dag = worked()
        S = intervention_covariance(dag, 3)
        self.assertEqual(S[3][3], F(0))
        self.assertEqual(S[3][0], F(0))

    def test_intervening_on_output_zeroes_goal_at_endpoint(self):
        dag = worked()
        polys = all_action_polys(dag, 4, 5)
        self.assertEqual(poly_eval(polys[4], F(0)), F(0))
        self.assertEqual(poly_eval(polys[5], F(1)), F(0))

    def test_observation_reduces_every_variance(self):
        rng = random.Random(5)
        for _ in range(30):
            dag = random_dag(rng, 6)
            prior = covariance(dag.B, dag.d)
            for i in range(6):
                S = observation_covariance(dag, i)
                for j in range(6):
                    self.assertLessEqual(S[j][j], prior[j][j])
                self.assertEqual(S[i][i], F(0))

    def test_intervention_cannot_help_ancestors(self):
        rng = random.Random(6)
        for _ in range(30):
            dag = random_dag(rng, 6)
            prior = covariance(dag.B, dag.d)
            for i in range(6):
                S = intervention_covariance(dag, i)
                for j in range(i):
                    self.assertEqual(S[j][j], prior[j][j])

    def test_goal_poly_matches_direct_variance(self):
        rng = random.Random(7)
        for _ in range(30):
            dag = random_dag(rng, 6)
            S = intervention_covariance(dag, 1)
            p = goal_variance_poly(S, 4, 5)
            for t in (F(0), F(1, 3), F(1, 2), F(1)):
                direct = ((1 - t) ** 2 * S[4][4] + 2 * t * (1 - t) * S[4][5]
                          + t ** 2 * S[5][5])
                self.assertEqual(poly_eval(p, t), direct)

    def test_goal_poly_convex(self):
        rng = random.Random(8)
        for _ in range(50):
            dag = random_dag(rng, 7)
            for p in all_action_polys(dag, 5, 6):
                self.assertGreaterEqual(p[2], 0)


class TestWorkedExample(unittest.TestCase):
    def test_win_ends_lose_middle(self):
        polys = all_action_polys(worked(), 4, 5)[:4]
        self.assertEqual(winner_at(polys, F(0)), 0)
        self.assertEqual(winner_at(polys, F(1, 2)), 3)
        self.assertEqual(winner_at(polys, F(1)), 0)
        sw, winners = envelope_switches(polys, grid=400)
        self.assertEqual((sw, winners), (2, [0, 3, 0]))

    def test_exact_values(self):
        polys = all_action_polys(worked(), 4, 5)[:4]
        self.assertEqual(poly_eval(polys[0], F(0)), F(9, 2))
        self.assertEqual(poly_eval(polys[3], F(1, 2)), F(19, 8))
        self.assertEqual(poly_eval(polys[0], F(1)), F(51, 4))

    def test_two_crossings_between_0_and_3(self):
        polys = all_action_polys(worked(), 4, 5)[:4]
        cr = pairwise_crossings(polys[0], polys[3])
        self.assertEqual(len(cr), 2)
        self.assertTrue(all(v for _, v in cr))
        self.assertLess(cr[0][0], F(1, 2))
        self.assertGreater(cr[1][0], F(1, 2))

    def test_endpoint_certificate_unsound_here(self):
        polys = all_action_polys(worked(), 4, 5)[:4]
        r = stability_tests(polys, 0, F(0), F(1))
        self.assertTrue(r["endpoint"])
        self.assertFalse(r["sharp"])


class TestCertificates(unittest.TestCase):
    def test_sharp_implies_endpoint_and_margin_implies_sharp(self):
        rng = random.Random(9)
        for _ in range(120):
            dag = random_dag(rng, rng.choice([6, 7, 8]))
            polys = all_action_polys(dag, dag.n - 2, dag.n - 1)[:dag.n - 2]
            cand = winner_at(polys, F(1, 2))
            r = stability_tests(polys, cand, F(1, 4), F(3, 4))
            if r["sharp"]:
                self.assertTrue(r["endpoint"])
            if r["margin"]:
                self.assertTrue(r["sharp"])

    def test_poly_min_vertex(self):
        p = (F(1), F(-2), F(4))  # vertex t=1/4, value 3/4
        self.assertEqual(poly_min_on_interval(p, F(0), F(1)), F(3, 4))
        self.assertEqual(poly_min_on_interval(p, F(1, 2), F(1)), F(1))

    def test_crossings_at_most_two(self):
        rng = random.Random(10)
        for _ in range(80):
            dag = random_dag(rng, 7)
            polys = all_action_polys(dag, 5, 6)[:5]
            for i in range(5):
                for j in range(i + 1, 5):
                    self.assertLessEqual(
                        len(pairwise_crossings(polys[i], polys[j])), 2)


class TestTradeoffs(unittest.TestCase):
    def test_normalized_errors_intervened_node_zero(self):
        dag = worked()
        prior = covariance(dag.B, dag.d)
        ratios = normalized_errors(intervention_covariance(dag, 0), prior)
        self.assertEqual(ratios[0], F(0))
        self.assertTrue(all(r >= 0 for r in ratios))

    def test_observation_beats_intervention_for_ancestor_goal(self):
        # goal = ancestor X0: intervening downstream cannot help at all,
        # observing downstream can (information flows backwards)
        dag = worked()
        prior = covariance(dag.B, dag.d)
        S_int = intervention_covariance(dag, 5)
        S_obs = observation_covariance(dag, 5)
        self.assertEqual(S_int[0][0], prior[0][0])
        self.assertLess(S_obs[0][0], prior[0][0])

    def test_random_dag_deterministic(self):
        a = random_dag(random.Random(1), 6)
        b = random_dag(random.Random(1), 6)
        self.assertEqual((a.B, a.d), (b.B, b.d))


if __name__ == "__main__":
    unittest.main()
