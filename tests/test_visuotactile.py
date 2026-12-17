"""Known-answer tests using synthetic fields and the public support mask."""

import unittest
import numpy as np
from validation.visuotactile.fields import (
    geometry,
    flow,
    grid_fields,
    symmetric_eigen,
    vector_quality,
)
from validation.visuotactile.fig9 import first_run


class VisuotactileTests(unittest.TestCase):
    def test_eigenvalues(self):
        # Rigid rotation to first order, extension/compression and simple shear.
        gradients = np.array([[0, -1, 1, 0], [0.2, 0, 0, -0.1], [0, 0.6, 0, 0]])
        high, low = symmetric_eigen(gradients)
        np.testing.assert_allclose(high, [0, 0.2, 0.3])
        np.testing.assert_allclose(low, [0, -0.1, -0.3])

    def test_gradient_order_and_mask(self):
        mask, support = geometry()
        self.assertTrue(np.all(mask[support]))
        y, x = np.indices(mask.shape)
        d = np.stack([0.02 * x - 0.01 * y + 2, 0.01 * x - 0.03 * y + 1], axis=-1)
        ok, u, g, high, low = grid_fields(d, support)
        self.assertEqual(ok.shape, (30, 40))
        self.assertEqual(ok.sum(), 647)
        for a in (u, g, high, low):
            self.assertTrue(np.isnan(a[~ok]).all())
        np.testing.assert_allclose(g[ok], np.tile([0.02, -0.01, 0.01, -0.03], (647, 1)), atol=1e-7)
        np.testing.assert_allclose(high[ok], 0.02, atol=1e-7)
        np.testing.assert_allclose(low[ok], -0.03, atol=1e-7)

    def test_translation(self):
        mask, support = geometry()
        rng = np.random.default_rng(23)
        a = rng.integers(0, 256, mask.shape, dtype=np.uint8)
        b = np.roll(a, 2, axis=1)
        forward = flow(a, b, mask)
        np.testing.assert_allclose(np.median(forward[support], axis=0), [2, 0], atol=0.15)
        v = np.zeros_like(forward)
        v[..., 0] = 2
        _, _, _, _, good = vector_quality(a, b, v, -v, support)
        self.assertTrue(good[120, 160])
        self.assertFalse(good[~support].any())
        for current, reverse in [(b, v), (np.zeros_like(b), -v)]:
            self.assertFalse(vector_quality(a, current, v, reverse, support)[-1].any())

    def test_force_event(self):
        t = np.arange(80) / 100
        q = (t < 0.1) | ((t >= 0.22) & (t < 0.5))
        self.assertAlmostEqual(first_run(q, t, 0), 0.22)
        with self.assertRaises(ValueError):
            first_run(q, t, 0.45)


if __name__ == "__main__":
    unittest.main()
