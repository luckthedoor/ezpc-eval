from pathlib import Path
import unittest
import numpy as np

from ezpc_eval.common import PROJECT, load_study
from ezpc_eval.cub import Cub, stress_groups
from ezpc_eval.scoring import train_probe, make_scores
from ezpc_eval.evaluate import evaluate_e07, evaluate_e01, evaluate_e02
from ezpc_eval.assets import extract_cub_archive, staging_directory


def fixture():
    n = 25
    ids = np.arange(1, n)
    species = np.full(n, -1, dtype=int)
    species[ids] = np.repeat(np.arange(3), 8)
    train = np.zeros(n, dtype=bool)
    train[1:17] = True
    labels = np.zeros((n, 3), dtype=np.uint8)
    labels[ids, 1] = np.tile([0, 1], 12)
    labels[ids, 2] = np.tile([0, 0, 1, 1], 6)
    certainty = np.full_like(labels, 4)
    visible = np.ones((n, 3), dtype=bool)
    xy = np.full((n, 3, 2), 100.)
    cub = Cub(Path("."), ids, {}, species, train, labels, certainty, visible, xy, {}, {})
    c = {"attribute_id": 1, "column": 0, "concept": "target", "part_ids": [1]}
    pair = {"target_attribute_id": 1, "other_attribute_id": 2, "other_part_ids": [2],
            "other_attribute": "other"}
    study = load_study()
    study.update({"minimum_per_label_per_species": 1, "bootstrap_repeats": 20, "stress_pairs": [pair]})
    study["probe"]["C_candidates"] = [.1, 1.]
    return cub, c, pair, study


class ProtocolChecks(unittest.TestCase):
    def test_full_vocabulary_scoring_matches_independent_rank_definition(self):
        from scipy.stats import rankdata
        cub, c, _, study = fixture()
        rng = np.random.default_rng(19)
        X = rng.normal(size=(len(cub.train), 4)).astype(np.float32)
        A = rng.normal(size=(4, 12)).astype(np.float32)
        assets = {"A": A, "phi": A.copy(), "class_scores": rng.normal(size=(200, 12)).astype(np.float32),
                  "seen": np.array([0, 1])}
        valid = {0: np.ones(len(cub.train), dtype=bool)}
        scores, rank, hit, boundary, top, fits = make_scores(X, cub, assets, [c], study, valid)
        i = 17
        contribution = (X[i] @ A) * assets["class_scores"][cub.species[i]]
        expected = rankdata(-contribution, method='average')[0]
        self.assertEqual(rank[i, 0], expected)
        self.assertEqual(bool(hit[i, 0]), 0 in np.argsort(-contribution, kind='stable')[:10])
        np.testing.assert_allclose(scores["A"][:, 0], X @ A[:, 0], atol=1e-6)
        self.assertTrue(fits)

    def test_originally_visible_point_removed_by_model_crop_is_excluded(self):
        cub, c, _, study = fixture()
        dims = np.full((11789, 2), 224, dtype=int)
        dims[1] = [500, 224]
        cub.xy[1, 1] = [10, 112]
        self.assertTrue(cub.eligible(c, study)[1])
        self.assertFalse(cub.eligible(c, study, dims)[1])
        self.assertTrue(cub.eligible(c, study, dims)[2])

    def test_frequency_reference_is_compared_on_the_same_seen_rows(self):
        cub, c, _, study = fixture()
        cub.train[5:9] = False
        assets = {"seen": np.array([0, 1]), "unseen": np.array([2])}
        score = cub.labels[:, 1, None].astype(float)
        freq = np.full_like(score, np.nan)
        freq[1:9] = .5
        scores = {"A": score, "Phi": -score, "linear_probe": score, "species_frequency": freq}
        rows, _, paired = evaluate_e01(cub, assets, [c], {0: np.ones(len(cub.train), dtype=bool)}, scores, study)
        references = [r for r in rows if r["method"] == "species_frequency"]
        self.assertEqual(len(references), 1)
        self.assertEqual(references[0]["class_group"], "seen_frequency_common")
        comparable = [r for r in rows if r["class_group"] == "seen_frequency_common"]
        self.assertEqual({r["n"] for r in comparable}, {4})
        self.assertEqual(references[0]["pooled_auroc"], .5)
        self.assertTrue(all(r["pooled_delta_A_minus_Phi"] == 1 for r in paired))

    def test_e02_gap_sign_and_negative_class_scores_are_separated(self):
        cub, c, _, study = fixture()
        rank = np.where(cub.labels[:, 1, None] == 1, 1., 20.)
        membership = cub.labels[:, 1, None].astype(bool)
        assets = {"seen": np.array([0, 1]), "unseen": np.array([2]), "class_scores": np.ones((200, 1))}
        rows, _ = evaluate_e02(cub, assets, [c], {0: np.ones(len(cub.train), dtype=bool)},
                              rank, membership, np.zeros(len(cub.train), dtype=bool), study)
        primary = next(r for r in rows if r["class_group"] == "all" and r["class_score_group"] == "positive_primary")
        self.assertEqual(primary["rank_gap_absent_minus_present"], 19.)
        self.assertEqual(primary["top10_gap_present_minus_absent"], 1.)
        assets["class_scores"][2] = -1
        rows, _ = evaluate_e02(cub, assets, [c], {0: np.ones(len(cub.train), dtype=bool)},
                              rank, membership, np.zeros(len(cub.train), dtype=bool), study)
        primary = next(r for r in rows if r["class_group"] == "all" and r["class_score_group"] == "positive_primary")
        self.assertEqual(primary["species_n"], 0)

    def test_feature_cache_aligns_by_ids_and_rejects_pilots(self):
        from ezpc_eval.features import load_features, NORMALIZATION_PROTOCOL, producer_provenance
        from ezpc_eval.common import read_json, sha256, write_json
        cub, _, _, _ = fixture()
        with staging_directory(PROJECT / "tests/.tmp") as temp:
            ids = cub.image_ids[::-1]
            X = np.zeros((len(ids), 1024), dtype=np.float32)
            X[np.arange(len(ids)), ids] = 1.
            path = temp / "features.npz"
            np.savez(path, image_ids=ids, embeddings=X, dimensions=np.full((len(ids), 2), 224),
                     image_sha256=np.full(len(ids), "0" * 64))
            meta = {"complete": True, "cache_sha256": sha256(path), "metadata_sha256": {},
                    "model": "OpenAI CLIP RN50", "clip_revision": read_json(PROJECT / "config/assets.json")["clip_revision"],
                    "clip_weight_sha256": read_json(PROJECT / "config/assets.json")["clip_weight"]["sha256"],
                    "normalization": NORMALIZATION_PROTOCOL, **producer_provenance()}
            write_json(path.with_suffix('.json'), meta)
            aligned, _, _ = load_features(path, cub)
            self.assertTrue(np.all(aligned[cub.image_ids, cub.image_ids] == 1.))
            meta["feature_source_sha256"]["features.py"] = "0" * 64
            write_json(path.with_suffix('.json'), meta)
            with self.assertRaises(ValueError):
                load_features(path, cub)
            meta.update(producer_provenance())
            meta["complete"] = False
            write_json(path.with_suffix('.json'), meta)
            with self.assertRaises(ValueError):
                load_features(path, cub)

    def test_unknown_and_invisible_are_not_control_negatives(self):
        cub, c, pair, study = fixture()
        # Image 1 is target absent, other absent, but uncertain other label.
        cub.certainty[1, 2] = 2
        cub.visible[3, 2] = False
        pos, hard, control = stress_groups(cub, c, pair, study)
        self.assertFalse(pos[1] or hard[1] or control[1])
        self.assertFalse(pos[3] or hard[3] or control[3])
        self.assertTrue(control[5])

    def test_probe_never_uses_test_or_unseen_training_labels(self):
        cub, c, _, study = fixture()
        # Train species 0 only; official-train species 1 is deliberately unseen.
        X = np.arange(len(cub.train), dtype=float)[:, None]
        allowed = np.ones(len(cub.train), dtype=bool)
        model, record = train_probe(X, cub, c, allowed, np.array([0]), study)
        self.assertIsNotNone(model)
        self.assertEqual(record["training_image_ids"], list(range(1, 9)))
        self.assertFalse(record["test_labels_used_for_training_or_tuning"])
        self.assertAlmostEqual(model[0].mean_[0], 4.5)
        cub.labels[17:, 1] = 1 - cub.labels[17:, 1]
        other, _ = train_probe(X, cub, c, allowed, np.array([0]), study)
        np.testing.assert_array_equal(model[-1].coef_, other[-1].coef_)

    def test_e07_uses_common_positives_and_species_matching(self):
        cub, c, pair, study = fixture()
        assets = {"seen": np.array([0, 1]), "unseen": np.array([2]),
                  "class_scores": np.ones((3, 1))}
        # True target label gives perfect AUC for both negative pools.
        score = cub.labels[:, 1, None].astype(float)
        scores = {key: score.copy() for key in ["A", "Phi", "linear_probe"]}
        rows, species = evaluate_e07(cub, assets, [c], scores, score.astype(bool), study, None)
        main = [r for r in rows if r["class_group"] == "all" and r["scope"] == "matched_species_primary"]
        self.assertTrue(main)
        self.assertTrue(all(r["hard_auroc"] == 1. and r["control_auroc"] == 1. for r in main))
        self.assertTrue(all(r["delta_hard_minus_control"] == 0. for r in species if r["scope"] == "matched_species_primary"))

    def test_tar_path_traversal_rejected_without_writing_outside(self):
        import io, tarfile
        with staging_directory(PROJECT / "tests/.tmp") as temp:
            archive = temp / "bad.tgz"
            with tarfile.open(archive, "w:gz") as stream:
                item = tarfile.TarInfo("../outside.txt")
                item.size = 1
                stream.addfile(item, io.BytesIO(b"x"))
            with self.assertRaises(ValueError):
                extract_cub_archive(archive, temp / "cub", temp)
            self.assertFalse((temp.parent / "outside.txt").exists())


if __name__ == "__main__":
    unittest.main()
