from pathlib import Path
import json
import os
import sys
import unittest
from unittest.mock import patch

import numpy as np

from ezpc_eval.assets import staging_directory, validate_runtime
from ezpc_eval.common import PROJECT
from ezpc_eval.cub import third_part_color_context
from ezpc_eval.evaluate import evaluate_e07
from ezpc_eval.scoring import make_scores
from test_protocol import fixture


class ReviewRegressionChecks(unittest.TestCase):
    def test_runtime_rejects_library_threads_differing_from_runtime_setting(self):
        runtime = {"python": sys.executable, "threads": 2,
                   **{key: str((PROJECT / "tests/.tmp" / key).resolve()) for key in
                      ["cub_root", "assets_dir", "cache_dir", "output_dir"]}}
        environment = {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"}
        with patch.dict(os.environ, environment), patch("ezpc_eval.assets.available_cpus", return_value=2):
            validate_runtime(runtime, need_local_data=False)
            with patch.dict(os.environ, {"OPENBLAS_NUM_THREADS": "8"}):
                with self.assertRaises(ValueError):
                    validate_runtime(runtime, need_local_data=False)
            for value in [0, -1, True, 1.5]:
                with self.assertRaises(ValueError):
                    validate_runtime({**runtime, "threads": value}, need_local_data=False)

    def test_nonconverged_reference_does_not_discard_other_methods(self):
        cub, concept, _, study = fixture()
        study["probe"]["max_iter"] = 1
        study["probe"]["C_candidates"] = [100.]
        study["probe"]["default_C"] = 100.
        rng = np.random.default_rng(11)
        X = rng.normal(size=(len(cub.train), 20)).astype(np.float32)
        A = rng.normal(size=(20, 12)).astype(np.float32)
        tensors = {"A": A, "phi": A, "class_scores": np.ones((3, 12)), "seen": np.array([0, 1])}
        scores, *_rest, fits = make_scores(X, cub, tensors, [concept], study,
                                          {0: np.ones(len(cub.train), dtype=bool)})
        self.assertEqual(fits[0]["status"], "not_converged")
        self.assertTrue(np.isnan(scores["linear_probe"]).all())
        self.assertTrue(np.isfinite(scores["A"]).all())
        self.assertTrue(np.isfinite(scores["Phi"]).all())

    def test_direct_e07_detects_difference_hidden_by_positive_auc_ceiling(self):
        cub, concept, pair, study = fixture()
        # Override one test species with P,P,H,H,C,C,H,C.
        cub.labels[17:, 1] = [1, 1, 0, 0, 0, 0, 0, 0]
        cub.labels[17:, 2] = [0, 0, 1, 1, 0, 0, 1, 0]
        score = (10 * cub.labels[:, 1] + cub.labels[:, 2]).astype(float)[:, None]
        scores = {method: score.copy() for method in ["A", "Phi", "linear_probe"]}
        tensors = {"seen": np.array([0, 1]), "unseen": np.array([2]), "class_scores": np.ones((3, 1))}
        rows, _ = evaluate_e07(cub, tensors, [concept], scores, score.astype(bool), study, None)
        ordinary = next(r for r in rows if r["class_group"] == "all" and r["method"] == "A"
                        and r["scope"] == "matched_species_primary")
        direct = next(r for r in rows if r["class_group"] == "all" and r["method"] == "A"
                      and r["scope"] == "matched_absent_groups")
        self.assertEqual(ordinary["delta_hard_minus_control"], 0.)
        self.assertEqual(direct["absent_groups_auroc"], 1.)

    def test_third_color_context_excludes_overlapping_aggregate_parts(self):
        cub, concept, pair, study = fixture()
        pair["color"] = "red"
        cub.attributes = {1: "has_bill_color::red", 2: "has_wing_color::red",
                          3: "has_crown_color::red", 4: "has_upperparts_color::red",
                          5: "has_primary_color::red"}
        cub.labels = np.pad(cub.labels, ((0, 0), (0, 3)))
        cub.certainty = np.pad(cub.certainty, ((0, 0), (0, 3)), constant_values=4)
        cub.labels[1, 4] = 1  # Aggregate alone is not counted as a third distinct part.
        cub.labels[1, 5] = 1
        cub.labels[2, 3] = 1
        present, unknown, attrs = third_part_color_context(cub, concept, pair, study)
        self.assertEqual(attrs, [3])
        self.assertFalse(present[1])
        self.assertTrue(present[2])
        cub.certainty[3, 3] = 1
        _, unknown, _ = third_part_color_context(cub, concept, pair, study)
        self.assertTrue(unknown[3])

    def test_cli_separates_asset_feature_diagnostic_and_full_outputs(self):
        from ezpc_eval.__main__ import runtime_from
        with staging_directory(PROJECT / "tests/.tmp") as temporary:
            runtime_file = temporary / "runtime.json"
            runtime_file.write_text(json.dumps({"output_dir": "ignored"}), encoding="utf-8")
            outputs = [runtime_from(runtime_file, stage)["output_dir"]
                       for stage in ["assets", "features", "diagnostic", "evaluate"]]
            self.assertEqual(len(set(outputs)), 4)
            self.assertTrue(all(Path(p).parent == (PROJECT / "outputs").resolve() for p in outputs))


if __name__ == "__main__":
    unittest.main()
