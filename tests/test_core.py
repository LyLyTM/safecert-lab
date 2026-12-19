import math
import random
import unittest

from safecert_lab import core as sc

A, G, D = 0.25, 0.70, 0.05


class TestInfo(unittest.TestCase):
    def test_kl(self):
        self.assertAlmostEqual(sc.kl(0.3, 0.3), 0.0)
        self.assertAlmostEqual(sc.kl(0.0, 0.25), -math.log(0.75))
        self.assertEqual(sc.kl(0.5, 0.0), math.inf)

    def test_det_rates(self):
        i_r, i_c, i_min = sc.info_rates(0.183, 0.799, A, G)
        self.assertAlmostEqual(i_r, 0.01024, places=4)   # bai bao 0,0101
        self.assertAlmostEqual(i_c, 0.0252, places=3)    # bai bao 0,0254
        self.assertEqual(i_min, i_r)
        self.assertAlmostEqual(sc.first_order_mean(0.183, 0.799, A, G, D), 292.6, delta=1.0)

    def test_margin_quadratic(self):
        # bien nho: xap xi bac hai gan I that
        R, C = A - 0.01, G + 0.01
        i_r, i_c, _ = sc.info_rates(R, C, A, G)
        a_r, a_c = sc.margin_approx(R, C, A, G)
        self.assertLess(abs(a_r / i_r - 1), 0.03)
        self.assertLess(abs(a_c / i_c - 1), 0.03)

    def test_power_bound(self):
        # kl(0,9||0,05)/log(20) ~ 0,79 nhu bai bao muc 4
        self.assertAlmostEqual(sc.kl(0.9, D) / math.log(1 / D), 0.79, delta=0.01)


class TestExactTest(unittest.TestCase):
    def test_det_power_367(self):
        self.assertAlmostEqual(sc.exact_power(367, 0.183, 0.799, A, G, D), 0.856, delta=0.005)
        self.assertAlmostEqual(sc.hb_power(367, 0.183, 0.799, A, G, D), 0.618, delta=0.005)

    def test_validity_boundary(self):
        for C in (0.75, 0.85, 0.95):
            self.assertLessEqual(sc.exact_power(300, A, C, A, G, D), D + 1e-9)
        for R in (0.05, 0.15, 0.24):
            self.assertLessEqual(sc.exact_power(300, R, G, A, G, D), D + 1e-9)
        self.assertLessEqual(sc.hb_power(300, A, 0.85, A, G, D), D + 1e-9)
        self.assertLessEqual(sc.hoeffding_power(300, A, 0.85, A, G, D), D + 1e-9)

    def test_binding_power_at_most_delta(self):
        # R = alpha dung bien: luc <= delta du C rat cao
        self.assertLessEqual(sc.exact_power(1000, A, 0.99, A, G, D), D + 1e-9)

    def test_cheapest_safe_trap(self):
        # bien rui ro 0,005: an toan that nhung luc chung nhan rat thap
        p = sc.exact_power(367, A - 0.005, 0.85, A, G, D)
        self.assertLess(p, 0.15)
        p2 = sc.exact_power(367, A - 0.07, 0.85, A, G, D)
        self.assertGreater(p2, 0.85)

    def test_hb_rate_penalty(self):
        # Proposition 5.1(b): kl(lbar||alpha) < C kl(R||alpha) chat
        for C in (0.5, 0.8, 0.95):
            self.assertLess(sc.hb_rate(0.15, C, A), C * sc.kl(0.15, A))
        # phia bao phu HB khong mat gi bac nhat
        self.assertAlmostEqual(sc.kl(1 - 0.85, 1 - G), sc.kl(0.85, G))

    def test_binom(self):
        self.assertAlmostEqual(sum(sc.binom_pmf(50, 0.3, k) for k in range(51)), 1.0)
        self.assertAlmostEqual(sc.binom_cdf(10, 0.5, 5), 0.623046875)
        self.assertAlmostEqual(sc.binom_sf(10, 0.5, 6), 1 - 0.623046875)


class TestBetting(unittest.TestCase):
    def test_kelly_growth_equals_info(self):
        R, C = 0.183, 0.799
        lam, mu = sc.kelly_bets(R, C, A, G)
        i_r, i_c, _ = sc.info_rates(R, C, A, G)
        self.assertAlmostEqual(sc.growth_risk(lam, R, C, A), i_r, places=10)
        self.assertAlmostEqual(sc.growth_cov(mu, C, G), i_c, places=10)

    def test_kelly_optimal(self):
        R, C = 0.15, 0.85
        lam, _ = sc.kelly_bets(R, C, A, G)
        g0 = sc.growth_risk(lam, R, C, A)
        for f in (0.5, 0.8, 1.2, 1.5):
            self.assertGreaterEqual(g0, sc.growth_risk(lam * f, R, C, A))

    def test_betting_mean_near_first_order(self):
        rng = random.Random(7)
        out = sc.simulate_betting(0.10, 0.90, A, G, D, runs=400, rng=rng, deadline=200)
        fo = sc.first_order_mean(0.10, 0.90, A, G, D)
        self.assertGreater(out["mean"], 0.8 * fo)
        self.assertLess(out["mean"], 1.8 * fo)
        self.assertGreater(out["p_deadline"], 0.9)

    def test_peeking_invalid(self):
        rng = random.Random(11)
        rate = sc.simulate_peeking(A, 0.95, A, G, D, n_max=400, runs=300, rng=rng)
        self.assertGreater(rate, 2 * D)  # nhin lien tuc pha vo muc delta


class TestRecords(unittest.TestCase):
    def test_two_rule_risk_example(self):
        mix = sc.two_rule_example(0.70, 0.255, 0.045)
        R, C = mix.aggregate()
        self.assertAlmostEqual(R, 0.15)
        self.assertAlmostEqual(C, 0.85)
        # Bang 14 bai bao: exact 85,7%, bound 88,3%, episode 97,2/97,6%
        self.assertAlmostEqual(sc.exact_power(150, R, C, A, G, D), 0.857, delta=0.002)
        p_complete = sc.trinomial_power(
            150, (0.70, 0.255, 0.045),
            lambda i, j, k: 2 * i - 3 * j + k >= 51 and i >= 71)
        self.assertAlmostEqual(p_complete, 0.972, delta=0.002)

    def test_two_rule_cov_example(self):
        mix = sc.two_rule_example(0.53, 0.10, 0.37)
        R, C = mix.aggregate()
        self.assertAlmostEqual(sc.exact_power(150, R, C, A, G, D), 0.526, delta=0.002)

    def test_rate_ordering(self):
        # Proposition 6.2(a): I <= I* <= I_ID <= Ibar tung phia
        for mix in (sc.two_rule_example(0.70, 0.255, 0.045),
                    sc.two_rule_example(0.53, 0.10, 0.37)):
            R, C = mix.aggregate()
            i_r, i_c, _ = sc.info_rates(R, C, A, G)
            for side, i_out in (("risk", i_r), ("cov", i_c)):
                r_star, _ = sc.sigma_rate_and_law(mix, A, G, "outcome", side)
                r_id, _ = sc.sigma_rate_and_law(mix, A, G, "id", side)
                r_ep, _ = sc.sigma_rate_and_law(mix, A, G, "episode", side)
                self.assertLessEqual(i_out, r_star + 1e-6)
                self.assertLessEqual(r_star, r_id + 1e-6)
                self.assertLessEqual(r_id, r_ep + 1e-6)

    def test_np_bounds_table14(self):
        mix = sc.two_rule_example(0.70, 0.255, 0.045)
        for record, expected in (("outcome", 0.945), ("id", 0.946), ("episode", 0.976)):
            cells, matrix = sc._record_cells(mix, record)
            pp = [p for p, _ in mix.profiles]
            p = [sum(pp[i] * matrix[i][j] for i in range(len(pp)))
                 for j in range(len(cells))]
            _, q = sc.sigma_rate_and_law(mix, A, G, record, "risk")
            self.assertAlmostEqual(sc.np_bound(150, p, q, D), expected, delta=0.003)

    def test_episode_gain_random_mixtures(self):
        rng = random.Random(3)
        gains = []
        for _ in range(30):
            mix = sc.random_mixture(rng, K=2)
            R, C = mix.aggregate()
            if not (0 < R < A and G < C < 1):
                continue
            rates = mix.rates(A, G)
            self.assertGreaterEqual(rates["episode"][2] + 1e-9, rates["outcome"][2])
            gains.append(rates["episode"][2] / rates["outcome"][2])
        self.assertTrue(gains)
        self.assertGreaterEqual(min(gains), 1.0 - 1e-9)

    def test_variance_share_bounds(self):
        mix = sc.two_rule_example(0.70, 0.255, 0.045)
        s_r, s_c = mix.variance_share(A, G)
        self.assertTrue(0.0 <= s_r <= 1.0)
        self.assertTrue(0.0 <= s_c <= 1.0)


class TestSelection(unittest.TestCase):
    def test_info_estimate_zero_on_violation(self):
        self.assertEqual(sc.info_estimate(0.30, 0.90, A, G), 0.0)
        self.assertEqual(sc.info_estimate(0.10, 0.60, A, G), 0.0)
        self.assertGreater(sc.info_estimate(0.10, 0.90, A, G), 0.0)

    def test_select_none_when_nothing_qualifies(self):
        cands = [sc.Policy(R=0.24, C=0.72, cost=1.0)]
        est = [(0.24, 0.72)]
        self.assertIsNone(sc.select_policy(cands, est, "info", A, G, 367, D))
        self.assertIsNotNone(sc.select_policy(cands, est, "cheapest-safe-est", A, G, 367, D))


if __name__ == "__main__":
    unittest.main()
