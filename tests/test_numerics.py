"""Small known-answer tests for gap support, stable-window choice and preprocessing leakage."""

import sys
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE / "validation/repeatability"), str(HERE / "validation/hardness")]
import feature_rules
import models
import motion
import stable_force


class NumericTests(unittest.TestCase):
    def test_linear_bin_integral(self):
        t = np.arange(101) * 0.001
        edges = np.arange(6) * 0.02
        np.testing.assert_allclose(
            motion.integrate_bins(t, 2 * t, edges, 0.002),
            2 * (edges[1:] + edges[:-1]) / 2,
            atol=1e-14,
        )

    def test_gap_not_interpolated(self):
        t = np.array([0, 0.01, 0.02, 0.08, 0.09, 0.1])
        values = t.copy()
        a = motion.integrate_bins(t, values, np.array([0, 0.02, 0.04, 0.06, 0.08, 0.1]), 0.02)
        assert np.isfinite(a[[0, 4]]).all() and np.isnan(a[1:4]).all()

    def test_earliest_stable_window(self):
        f = np.r_[np.full(10, np.nan), np.full(80, 4.0)]
        rule = next(r for r in stable_force.rules() if r["primary"])
        meta = dict(upstream_detected=True, target_force_n=4.0, stage_t0_mcu_s=10.0)
        row = stable_force.choose(
            meta, f, np.zeros(len(f)), stable_force.rolling_features(f, 4.0, 1.0), rule
        )
        assert (
            row["found"]
            and row["window_bin_i"] == 10
            and row["window_start_mcu_s"] == 10.2
            and row["mean_fn_n"] == 4
            and row["within_sd_n"] == 0
        )

    def test_no_stable_window_at_wrong_load(self):
        f = np.full(100, 3.0)
        rule = next(r for r in stable_force.rules() if r["primary"])
        row = stable_force.choose(
            dict(upstream_detected=True, target_force_n=4.0, stage_t0_mcu_s=0),
            f,
            f,
            stable_force.rolling_features(f, 4.0, 1.0),
            rule,
        )
        assert not row["found"] and row["fail_mean_band"] == 51

    def test_pair_rms(self):
        value, n, good = motion.rms_pairs(
            [np.array([0.0, 1]), np.array([1.0, 2]), np.array([2.0, 3])]
        )
        self.assertAlmostEqual(value, np.sqrt(2))
        assert (n, good) == (2, 2)

    def test_scaler_fits_only_training_rows(self):
        x = np.arange(12, dtype=float).reshape(-1, 1)
        y = np.repeat([0, 1, 2], 4)
        m = models.model("SVM", models.GRIDS["SVM"][0]).fit(x, y)
        before = m[0].mean_.copy()
        m.predict(np.array([[1e6]]))
        np.testing.assert_array_equal(m[0].mean_, before)
        np.testing.assert_array_equal(before, x.mean(0))

    def test_shore_boundaries(self):
        classify = lambda h: 0 if h < 80 else 1 if h <= 85 else 2
        assert [classify(h) for h in [79.99, 80, 85, 85.01]] == [0, 1, 1, 2]

    def test_optical_fit(self):
        self.assertAlmostEqual(feature_rules.slope(np.arange(5), 2 * np.arange(5) + 3), 2)


if __name__ == "__main__":
    unittest.main()
