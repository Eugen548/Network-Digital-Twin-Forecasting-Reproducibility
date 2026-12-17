"""Synthetic-fixture validation of the own NumPy metrics (order par.8.2/9). Run: python -m unittest -v tests.test_metrics"""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from e8j2 import metrics as M, survival as S, folds as F


class T(unittest.TestCase):
    def test_km_hand(self):
        # times 1(e),2(c),3(e),4(c): censoring KM: at u=2 at_risk=3 d=1 -> 2/3; at u=4 at_risk=1 d=1 -> 0
        ut, G = M.km_censoring([1, 2, 3, 4], [1, 0, 1, 0])
        self.assertEqual(ut.tolist(), [2.0, 4.0])
        self.assertAlmostEqual(G[0], 2 / 3)
        self.assertAlmostEqual(G[1], 0.0)
        self.assertEqual(M.G_at(ut, G, [1.0, 2.0, 3.0, 4.0]).tolist()[:1], [1.0])
        self.assertAlmostEqual(float(M.G_at(ut, G, [2.0], left=True)[0]), 1.0)
        self.assertAlmostEqual(float(M.G_at(ut, G, [2.0])[0]), 2 / 3)

    def test_ipcw_no_censoring_equals_brier(self):
        rng = np.random.default_rng(1)
        t = rng.exponential(2.0, 400)
        e = np.ones(400, int)
        Sx = rng.uniform(0, 1, 400)
        tau = 1.5
        sc, info = M.ipcw_brier(Sx, t, e, tau)
        y = (t > tau).astype(float)
        self.assertAlmostEqual(sc, float(((Sx - y) ** 2).mean()), places=12)

    def test_ipcw_unbiased_under_censoring(self):
        rng = np.random.default_rng(2)
        n = 60000
        lam, lc, tau = 0.5, 0.3, 1.5
        T = rng.exponential(1 / lam, n)
        C = rng.exponential(1 / lc, n)
        t = np.minimum(T, C)
        e = (T <= C).astype(int)
        Sx = np.full(n, np.exp(-lam * tau))             # true marginal survival
        sc, info = M.ipcw_brier(Sx, t, e, tau)
        true = Sx[0] * (1 - Sx[0])                      # E[(S - 1(T>tau))^2] for the true S
        self.assertAlmostEqual(sc, true, delta=0.006)
        naive = float(((Sx - (t > tau)) ** 2).mean())   # naive version is biased
        self.assertGreater(abs(naive - true), abs(sc - true))

    def test_c_index(self):
        t = np.array([1.0, 2.0, 3.0, 4.0])
        e = np.array([1, 1, 1, 1])
        self.assertEqual(M.harrell_c(-t, t, e), 1.0)
        self.assertEqual(M.harrell_c(t, t, e), 0.0)
        self.assertEqual(M.harrell_c(np.zeros(4), t, e), 0.5)
        # censored at 2 is only usable as the later member of a pair
        e2 = np.array([1, 0, 1, 1])
        self.assertEqual(M.harrell_c(-t, t, e2), 1.0)
        self.assertTrue(np.isnan(M.harrell_c(-t, t, np.zeros(4, int))))

    def test_nll_vs_torch_and_hand(self):
        torch = None
        try:
            import torch as _t
            torch = _t
        except Exception:
            pass
        K, b = 4, 1.0
        lg = np.array([[0.0, 0.0, 0.0, 0.0]] * 3)
        t = np.array([2.5, 2.5, 0.5])
        e = np.array([1, 0, 1])
        nll = S.nll_numpy(lg, t, e, b)
        # h=0.5: event in bin 3 -> -log .5 - 2 log .5 = 3 ln2 ; censored at 2.5 -> m=2 -> 2 ln2 ; event bin1 -> ln2
        self.assertTrue(np.allclose(nll, np.array([3, 2, 1]) * np.log(2)))
        if torch is not None:
            from e8j2 import nets
            lt = torch.tensor(lg, dtype=torch.float64)
            hz = torch.sigmoid(lt)
            self.assertTrue(np.allclose(-np.log(hz[0, 2].item()) - np.log(1 - hz[0, :2]).sum().item(), nll[0]))

    def test_survival_report_constant_hazard_is_calibrated(self):
        rng = np.random.default_rng(3)
        n, K, b = 20000, 6, 1.0
        h = 0.2
        T = rng.exponential(1 / -np.log(1 - h), n)           # P(event in a bin | alive) = h
        C = rng.uniform(1, 9, n)
        t = np.minimum(T, C)
        e = (T <= C).astype(int)
        lg = np.full((n, K), np.log(h / (1 - h)))
        rep = M.survival_report(lg, t, e, b, taus=[3.0])
        true_bs = (1 - h) ** 3 * (1 - (1 - h) ** 3)
        self.assertAlmostEqual(rep["ipcw_brier"]["3"]["score"], true_bs, delta=0.01)
        self.assertAlmostEqual(rep["c_index_harrell_horizon_risk"], 0.5)   # constant risk
        self.assertGreater(rep["nll_mean"], 0)

    def test_auroc_auprc(self):
        y = np.array([0, 0, 1, 1])
        s = np.array([0.1, 0.4, 0.35, 0.8])
        self.assertAlmostEqual(M.wauroc(y, s), 0.75)
        self.assertAlmostEqual(M.wauprc(y, s), 0.8333333333333333, places=9)
        self.assertTrue(np.isnan(M.wauroc([1, 1], [0.1, 0.2])))
        w = np.array([2, 1, 1, 1.0])      # row weights == duplicated rows
        self.assertAlmostEqual(M.wauroc(y, s, w), M.wauroc([0, 0, 0, 1, 1], [0.1, 0.1, 0.4, 0.35, 0.8]))
        try:
            from sklearn.metrics import roc_auc_score, average_precision_score
            r = np.random.default_rng(0)
            yy = r.integers(0, 2, 300); ss = np.round(r.random(300), 1)
            self.assertAlmostEqual(M.wauroc(yy, ss), roc_auc_score(yy, ss))
            self.assertAlmostEqual(M.wauprc(yy, ss), average_precision_score(yy, ss))
        except ImportError:
            pass

    def test_undefined_is_nan_not_zero(self):
        r = M.class_report([1, 1], [1, 1], [0, 1, 2], train_counts={0: 5, 1: 5, 2: 0})
        self.assertEqual(r[0]["status"], "UNSUPPORTED")
        self.assertTrue(np.isnan(r[0]["recall"]))
        self.assertEqual(r[1]["status"], "SUPPORTED_AND_LEARNED")
        r2 = M.class_report([2, 1], [1, 1], [0, 1, 2], train_counts={0: 5, 1: 5, 2: 0})
        self.assertEqual(r2[2]["status"], "SUPPORTED_UNLEARNED")
        m = M.scalar_class_metrics([1, 1], [1, 1], [0, 1, 2])
        self.assertEqual(m["balanced_accuracy"], 1.0)      # only the supported class counts
        self.assertTrue(np.isnan(M.scalar_class_metrics([], [], [0, 1])["accuracy"]))

    def test_levels_and_event(self):
        y = np.array([0, 1, 1, 0]); p = np.array([0, 1, 0, 0]); rk = np.array(["a", "a", "b", "b"]); cf = np.array(["C1", "C1", "C2", "C2"])
        o = M.by_level(y, p, rk, cf, [0, 1], event_id=np.array(["e1", "e1", "e2", "e2"]))
        self.assertAlmostEqual(o["pooled"]["accuracy"], 0.75)
        self.assertEqual(o["run_aggregated"]["accuracy"]["n_runs"], 2)
        self.assertAlmostEqual(o["run_aggregated"]["accuracy"]["mean"], 0.75)
        self.assertEqual(o["per_event"]["n_events"], 2)

    def test_holm(self):
        a = M.holm([0.01, 0.04, 0.03, float("nan")])
        self.assertTrue(np.allclose(a[:3], [0.03, 0.06, 0.06]))
        self.assertTrue(np.isnan(a[3]))

    def test_bootstrap_weights_and_paired(self):
        rk = np.repeat(np.array(["r%d" % i for i in range(20)]), 5)
        tot = 0
        for b0, W in M.run_weights(rk, 1000, 5, chunk=300):
            self.assertTrue(np.allclose(W.sum(1), 100))       # 20 runs x 5 rows, multinomial over runs
            self.assertTrue(np.all(W.reshape(W.shape[0], 20, 5).std(2) == 0))   # whole runs resampled together
            tot += W.shape[0]
        self.assertEqual(tot, 1000)
        y = np.tile([0, 1], 50)
        good = (y + 0.0) * 0.9 + 0.05
        rnd = np.random.default_rng(0).random(100)
        r = M.bootstrap_paired(lambda w: M.wauroc(y, good, w), lambda w: M.wauroc(y, rnd, w), rk, B=400, seed=1)
        self.assertGreater(r["diff"], 0.3)
        self.assertLess(r["p_two_sided"], 0.05)
        again = M.bootstrap_paired(lambda w: M.wauroc(y, good, w), lambda w: M.wauroc(y, rnd, w), rk, B=400, seed=1)
        self.assertEqual(r, again)

    def test_folds(self):
        rc = {"R%03d" % i: "C%d" % (i % 6 + 1) for i in range(180)}
        reg = F.make_registry(rc)
        F.verify_registry(reg, rc)
        self.assertEqual([f["n_val"] for f in reg["folds"]], [60, 60, 60])
        self.assertTrue(all(v == 10 for f in reg["folds"] for v in f["val_per_configuration"].values()))
        self.assertEqual(F.registry_sha(reg), F.registry_sha(F.make_registry(rc)))
        bad = F.make_registry(rc)
        bad["folds"][0]["train_runs"].append(bad["folds"][0]["inner_validation_runs"][0])
        with self.assertRaises(F.FoldError):
            F.verify_registry(bad, rc)


if __name__ == "__main__":
    unittest.main()
