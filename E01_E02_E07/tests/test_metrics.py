import unittest
import numpy as np

from ezpc_eval.metrics import auroc, paired_auc_interval, ranks_and_membership
from ezpc_eval.cub import crop_geometry


class MetricChecks(unittest.TestCase):
    def test_auc_direction_ties_and_single_label(self):
        self.assertEqual(auroc([0, 1], [0, 1]), 1)
        self.assertEqual(auroc([0, 1], [1, 0]), 0)
        self.assertEqual(auroc([0, 1], [1, 1]), .5)
        self.assertIsNone(auroc([1, 1], [0, 1]))

    def test_auc_agrees_with_independent_pair_definition(self):
        from sklearn.metrics import roc_auc_score
        rng = np.random.default_rng(4)
        for _ in range(30):
            y = rng.integers(0, 2, 80)
            x = rng.integers(-3, 4, 80)
            p, n = x[y == 1], x[y == 0]
            independent = ((p[:, None] > n).mean() + .5 * (p[:, None] == n).mean())
            self.assertAlmostEqual(auroc(y, x), independent)
            self.assertAlmostEqual(auroc(y, x), roc_auc_score(y, x))

    def test_positive_class_multiplier_does_not_make_a_new_auc(self):
        y, x = np.array([0, 1, 0, 1]), np.array([0., 3., 1., 2.])
        self.assertEqual(auroc(y, x), auroc(y, x * 4.0))
        # E02 must use relative full-vocabulary rank, not another AUC of x*c_k.

    def test_full_vocabulary_rank_and_topk_boundary(self):
        score = np.array([[10., 9., 9., 7., 0.], [0., 1., 2., 3., 4.]])
        rank, hit, boundary = ranks_and_membership(score, [1, 2, 4], k=2)
        np.testing.assert_allclose(rank, [[2.5, 2.5, 5.], [4., 3., 1.]])
        np.testing.assert_array_equal(hit, [[True, False, False], [False, False, True]])
        np.testing.assert_array_equal(boundary, [True, False])

    def test_invalid_bootstrap_draws_are_not_hidden(self):
        interval = paired_auc_interval(np.array([0, 0, 1, 1]), np.arange(4.),
                                       -np.arange(4.), np.array([0, 0, 1, 1]), 100, 8)
        self.assertGreater(interval["invalid_draws"], 0)
        self.assertIsNone(interval["low"])
        self.assertEqual(interval["status"], "undefined_draws_not_dropped_for_ci")

    def test_crop_matches_torchvision_resize_and_center_crop(self):
        from PIL import Image
        from torchvision.transforms import Resize, CenterCrop
        for width, height in [(500, 300), (301, 500), (224, 224), (499, 333)]:
            resized = Resize(224)(Image.new("RGB", (width, height)))
            cropped = CenterCrop(224)(resized)
            sx, sy, left, top = crop_geometry(width, height)
            self.assertEqual(round(width * sx), resized.width)
            self.assertEqual(round(height * sy), resized.height)
            self.assertEqual(left, round((resized.width - 224) / 2))
            self.assertEqual(top, round((resized.height - 224) / 2))
            self.assertEqual(cropped.size, (224, 224))


if __name__ == "__main__":
    unittest.main()
