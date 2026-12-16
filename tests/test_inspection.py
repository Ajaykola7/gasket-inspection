import unittest

import numpy as np

from inspect2d.grr import gauge_rr, wilson
from inspect2d.measure import Measurement, fit_circle, fit_line, judge, measure
from inspect2d.part import DEFECTS, HOLES, Part, Spec, circle, make_part, rounded_rectangle
from inspect2d.scene import SIZE, Setup, coverage, photograph

SPEC = Spec()


def nominal(**changes):
    p = Part(SPEC.width, SPEC.height, np.full(4, SPEC.hole), HOLES.copy())
    for k, v in changes.items():
        setattr(p, k, v)
    return p


def look(part, seed=0, setup=Setup()):
    return measure(photograph(part, np.random.default_rng(seed), setup))


class Drawing(unittest.TestCase):
    def test_area_is_exact(self):
        square = np.array([[100.3, 100.3], [400.8, 100.3], [400.8, 300.1], [100.3, 300.1]])
        self.assertAlmostEqual(coverage([square]).sum() / (300.5 * 199.8), 1, delta=5e-4)

    def test_rounded_rectangle_size(self):
        p = rounded_rectangle(60, 40, 5)
        np.testing.assert_allclose(np.ptp(p, axis=0), [60, 40])


class Fitting(unittest.TestCase):
    def test_line_ignores_outliers(self):
        x = np.linspace(0, 10, 200)
        p = np.column_stack([x, 0.1 * x + 2])
        p[:20, 1] += 1
        np.testing.assert_allclose(fit_line(p, 0), [0.1, 2], atol=1e-3)

    def test_circle_ignores_outliers(self):
        p = circle([3, 4], 5.0, 200)
        p[:20] += 0.5
        centre, d = fit_circle(p)
        np.testing.assert_allclose(centre, [3, 4], atol=5e-3)
        self.assertAlmostEqual(d, 5.0, delta=0.01)


class Measuring(unittest.TestCase):
    def test_sizes_are_within_ten_microns(self):
        rng = np.random.default_rng(3)
        for seed in range(6):
            p = make_part(rng)
            m = look(p, seed)
            self.assertEqual(m.problem, "")
            self.assertAlmostEqual(m.width, p.width, delta=0.010)
            self.assertAlmostEqual(m.height, p.height, delta=0.010)
            np.testing.assert_allclose(m.holes, p.holes, atol=0.010)
            np.testing.assert_allclose(m.offsets, np.linalg.norm(p.centres - HOLES, axis=1), atol=0.012)

    def test_holes_keep_their_numbers_however_the_part_lies(self):
        p = nominal(holes=np.array([5.0, 5.02, 5.04, 5.06]))
        for seed in range(8):
            np.testing.assert_allclose(look(p, seed).holes, p.holes, atol=0.010)

    def test_subpixel_does_not_depend_on_light_until_it_clips(self):
        a, b = (look(nominal(), setup=Setup(light=v)).holes.mean() for v in (0.8, 1.2))
        self.assertAlmostEqual(a, b, delta=0.004)
        self.assertGreater(look(nominal(), setup=Setup(light=2.0)).holes.mean() - b, 0.03)


class Judging(unittest.TestCase):
    def test_nominal_part_passes(self):
        self.assertEqual(judge(look(nominal())), [])

    def test_each_fault_is_named(self):
        cases = {
            "width": nominal(width=60.3),
            "height": nominal(height=39.7),
            "hole 2 diameter": nominal(holes=np.array([5, 4.8, 5, 5.0])),
            "hole 3 missing": nominal(holes=np.array([5, 5, 0, 5.0])),
            "hole 4 off": nominal(centres=HOLES + np.array([[0, 0], [0, 0], [0, 0], [0.3, 0]])),
            "edge fault": nominal(blemish=("nick", 5.0, 20.0, np.pi / 2, 0.8)),
        }
        for words, part in cases.items():
            why = judge(look(part))
            self.assertEqual(len(why), 1, (words, why))
            self.assertIn(words, why[0])

    def test_slug_and_flash_are_caught(self):
        for blemish in (("flash", 5.0, 20.0, np.pi / 2, 0.8), ("slug in hole", 26.5, 14.0, np.pi, 0.8)):
            self.assertIn("edge fault", " ".join(judge(look(nominal(blemish=blemish)))))

    def test_guard_band_only_adds_rejects(self):
        rng = np.random.default_rng(5)
        for kind in ["good"] * 5 + DEFECTS:
            m = measure(photograph(make_part(rng, kind), rng))
            self.assertLessEqual(len(judge(m, guard=0.0)), len(judge(m, guard=0.03)))

    def test_unmeasurable_images_are_rejected_not_passed(self):
        rng = np.random.default_rng(0)
        empty = np.clip(rng.normal(200, 2, SIZE[::-1]), 0, 255).astype(np.uint8)
        self.assertTrue(judge(measure(empty)))
        shifted = np.roll(photograph(nominal(), rng), 300, axis=1)
        self.assertTrue(judge(measure(shifted)))

    def test_a_measurement_with_nothing_filled_in_is_rejected(self):
        self.assertTrue(judge(Measurement()))
        holes_only = Measurement(holes=np.full(4, 5.0), offsets=np.zeros(4))
        self.assertEqual(len(judge(holes_only)), 3)            # width, height and edge were never measured


class GaugeStudy(unittest.TestCase):
    def test_recovers_known_variation(self):
        rng = np.random.default_rng(0)
        p, o, r = 60, 40, 5
        x = rng.normal(0, 3, (p, 1, 1)) + rng.normal(0, 2, (1, o, 1)) + rng.normal(0, 1, (p, o, r))
        g = gauge_rr(x, 60)
        self.assertAlmostEqual(g["part"], 3, delta=0.6)
        self.assertAlmostEqual(g["reproducibility"], 2, delta=0.5)
        self.assertAlmostEqual(g["repeatability"], 1, delta=0.05)
        self.assertAlmostEqual(g["percent_tolerance"], 100 * 6 * g["gauge"] / 60)

    def test_a_perfect_gauge_scores_zero(self):
        x = np.arange(10.0)[:, None, None] * np.ones((10, 3, 3))
        self.assertAlmostEqual(gauge_rr(x, 1)["gauge"], 0)

    def test_needs_repeats(self):
        with self.assertRaises(ValueError):
            gauge_rr(np.zeros((10, 3, 1)), 1)

    def test_zero_escapes_is_not_proof_of_none(self):
        lo, hi = wilson(0, 700)
        self.assertEqual(lo, 0)
        self.assertGreater(hi, 0.005)


if __name__ == "__main__":
    unittest.main()
