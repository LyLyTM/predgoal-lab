"""Benchmark tables for predgoal-lab (exact Fractions; floats only for
geometric means and printed ratios).  Menu = interventions on non-output
nodes; goal = (1-t) X_a + t X_b for the last two nodes a, b."""

import math
import random
import statistics
from fractions import Fraction as F

from predgoal.core import (
    DAG, covariance, intervention_covariance, observation_covariance,
    goal_variance_poly, poly_eval, pairwise_crossings, winner_at,
    envelope_switches, stability_tests, normalized_errors, random_dag,
    all_action_polys,
)


def worked():
    B = [[F(0)] * 6 for _ in range(6)]
    B[1][0] = F(-1, 2)
    B[2][1] = F(-2)
    B[3][0] = F(-2); B[3][2] = F(-1, 2)
    B[4][0] = F(2); B[4][1] = F(-1)
    B[5][1] = F(2); B[5][3] = F(-3, 2)
    return DAG(B, [F(2), F(4), F(4), F(4), F(1, 2), F(1, 2)])


def census(seed, trials=200, kind="intervene"):
    rng = random.Random(seed)
    out = []
    for _ in range(trials):
        n = rng.choice([6, 7, 8])
        dag = random_dag(rng, n)
        polys = all_action_polys(dag, n - 2, n - 1, kind)[:n - 2]
        out.append((dag, polys))
    return out


def table1_worked():
    print("== 1. Worked example: win both ends, lose the middle ==")
    polys = all_action_polys(worked(), 4, 5)[:4]
    for t in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
        vals = [poly_eval(p, t) for p in polys]
        print(f"  t={t}: " + "  ".join(f"do(X{i})={float(v):.3f}"
                                        for i, v in enumerate(vals))
              + f"  winner=do(X{winner_at(polys, t)})")
    cr = pairwise_crossings(polys[0], polys[3])
    print(f"  crossings do(X0) vs do(X3): {[round(r, 4) for r, _ in cr]}"
          f" (bracket-verified: {[v for _, v in cr]})")
    r = stability_tests(polys, 0, F(0), F(1))
    print(f"  certificates for do(X0) on [0,1]: {r}")


def table2_switches():
    print("== 2. Ranking switches along the priority interval (200 menus) ==")
    for kind in ("intervene", "observe"):
        menus = census(11, kind=kind)
        sws, winends, cross2, pairs, reversals = [], 0, 0, 0, 0
        for _, polys in menus:
            sw, winners = envelope_switches(polys, grid=200)
            sws.append(sw)
            w0 = winner_at(polys, F(0))
            if w0 == winner_at(polys, F(1)) and any(w != w0 for w in winners):
                winends += 1
            for i in range(len(polys)):
                for j in range(i + 1, len(polys)):
                    pairs += 1
                    if len(pairwise_crossings(polys[i], polys[j])) == 2:
                        cross2 += 1
                    d0 = poly_eval(polys[i], F(0)) - poly_eval(polys[j], F(0))
                    d1 = poly_eval(polys[i], F(1)) - poly_eval(polys[j], F(1))
                    if d0 * d1 < 0:
                        reversals += 1
        print(f"  {kind}: switches mean {statistics.mean(sws):.2f} "
              f"max {max(sws)}, win-ends-lose-middle {winends}/200, "
              f"pairs crossing twice {cross2}/{pairs} "
              f"({cross2/pairs:.1%}), endpoint reversals "
              f"{reversals}/{pairs} ({reversals/pairs:.1%})")


def table3_certificates():
    print("== 3. Stability certificates, candidate = winner at centre ==")
    for lo, hi in ((F(0), F(1)), (F(1, 4), F(3, 4)), (F(3, 8), F(5, 8))):
        menus = census(11)
        ep = sh = mg = ep_false = 0
        for _, polys in menus:
            cand = winner_at(polys, (lo + hi) / 2)
            r = stability_tests(polys, cand, lo, hi)
            ep += r["endpoint"]; sh += r["sharp"]; mg += r["margin"]
            ep_false += r["endpoint"] and not r["sharp"]
        print(f"  interval [{lo},{hi}]: endpoint {ep}/200 "
              f"(false {ep_false}), sharp {sh}/200, margin {mg}/200")


def table4_misspecification():
    print("== 4. Cost of assuming the wrong priority ==")
    menus = census(12)
    for assumed in (F(0), F(1, 4), F(1, 2)):
        ratios = []
        for _, polys in menus:
            pick = winner_at(polys, assumed)
            for k in range(21):
                t = F(k, 20)
                best = min(poly_eval(p, t) for p in polys)
                ratios.append(float(poly_eval(polys[pick], t) / best))
        ratios.sort()
        print(f"  assume t={assumed}: mean variance ratio vs oracle "
              f"{statistics.mean(ratios):.3f}, p90 "
              f"{ratios[int(0.9 * len(ratios))]:.3f}, max {ratios[-1]:.3f}")


def table5_target_vs_all():
    print("== 5. Optimising the goal vs all outputs (geometric-mean "
          "normalised error) ==")
    rng = random.Random(13)
    tgt_gain, all_loss, both = [], [], 0
    trials = 200
    for _ in range(trials):
        n = 8
        dag = random_dag(rng, n)
        prior = covariance(dag.B, dag.d)
        outputs = [4, 5, 6, 7]
        target = [6, 7]
        polys = all_action_polys(dag, 6, 7)[:4]
        goal_pick = winner_at(polys, F(1, 2))

        def geomean(i, nodes):
            ratios = normalized_errors(intervention_covariance(dag, i), prior)
            return math.exp(statistics.mean(
                math.log(float(ratios[j])) for j in nodes))

        uniform_pick = min(range(4), key=lambda i: geomean(i, outputs))
        tgt_gain.append(geomean(goal_pick, target)
                        / geomean(uniform_pick, target))
        all_loss.append(geomean(goal_pick, outputs)
                        / geomean(uniform_pick, outputs))
        both += tgt_gain[-1] < 1 and all_loss[-1] > 1
    print(f"  goal pick vs uniform pick: target geomean ratio mean "
          f"{statistics.mean(tgt_gain):.3f}, all-output ratio mean "
          f"{statistics.mean(all_loss):.3f}, target-better-but-all-worse "
          f"in {both}/{trials} menus")


def table6_observe_vs_intervene():
    print("== 6. Observe vs intervene (same menu, goal t=1/2) ==")
    rng = random.Random(14)
    agree = obs_better = 0
    ratios = []
    trials = 200
    for _ in range(trials):
        n = rng.choice([6, 7, 8])
        dag = random_dag(rng, n)
        pi = all_action_polys(dag, n - 2, n - 1, "intervene")[:n - 2]
        po = all_action_polys(dag, n - 2, n - 1, "observe")[:n - 2]
        wi, wo = winner_at(pi, F(1, 2)), winner_at(po, F(1, 2))
        agree += wi == wo
        vi = poly_eval(pi[wi], F(1, 2))
        vo = poly_eval(po[wo], F(1, 2))
        obs_better += vo < vi
        ratios.append(float(vo / vi))
    print(f"  same winner {agree}/{trials}, observation strictly better "
          f"{obs_better}/{trials}, mean variance ratio obs/int "
          f"{statistics.mean(ratios):.3f}")


def table7_cost():
    print("== 7. Intervention costs: raw winner vs gain-per-cost ==")
    rng = random.Random(15)
    differ, regret = 0, []
    trials = 200
    for _ in range(trials):
        n = rng.choice([6, 7, 8])
        dag = random_dag(rng, n)
        prior = covariance(dag.B, dag.d)
        base = goal_variance_poly(prior, n - 2, n - 1)
        base_v = poly_eval(base, F(1, 2))
        polys = all_action_polys(dag, n - 2, n - 1)[:n - 2]
        costs = [rng.choice([1, 2, 3, 5, 8]) for _ in polys]
        raw = winner_at(polys, F(1, 2))
        per_cost = max(range(len(polys)),
                       key=lambda i: (base_v - poly_eval(polys[i], F(1, 2)))
                       / costs[i])
        differ += raw != per_cost
        regret.append(float(poly_eval(polys[per_cost], F(1, 2))
                            / poly_eval(polys[raw], F(1, 2))))
    print(f"  gain-per-cost pick differs from raw winner {differ}/{trials}, "
          f"mean variance ratio {statistics.mean(regret):.3f}, "
          f"max {max(regret):.3f}")


def table8_scale():
    print("== 8. Output scale: goal (X_a + s X_b)/2, s in [1/4, 4] ==")
    rng = random.Random(16)
    trials = 200
    changed = 0
    switch_counts = []
    for _ in range(trials):
        n = rng.choice([6, 7, 8])
        dag = random_dag(rng, n)
        sigmas = [intervention_covariance(dag, i) for i in range(n - 2)]
        winners = []
        for k in range(33):  # s = 2^(-2 + k/8), rationalised grid
            s = F(round(2 ** ((k - 16) / 8) * 4096), 4096)
            vals = [(S[n - 2][n - 2] + 2 * s * S[n - 2][n - 1]
                     + s * s * S[n - 1][n - 1]) / 4 for S in sigmas]
            w = min(range(len(vals)), key=lambda i: vals[i])
            if not winners or winners[-1] != w:
                winners.append(w)
        switch_counts.append(len(winners) - 1)
        changed += winners[0] != winners[-1]
    print(f"  winner at s=1/4 differs from s=4 in {changed}/{trials} menus, "
          f"switches along scale mean {statistics.mean(switch_counts):.2f} "
          f"max {max(switch_counts)}")


if __name__ == "__main__":
    table1_worked()
    table2_switches()
    table3_certificates()
    table4_misspecification()
    table5_target_vs_all()
    table6_observe_vs_intervene()
    table7_cost()
    table8_scale()
