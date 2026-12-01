from __future__ import annotations

from pathlib import Path

import numpy as np

from .common import PROJECT, load_assets, load_concepts, load_study, sha256, write_csv, write_json
from .cub import Cub, stress_groups, third_part_color_context


def support_by_species(cub, positive, negative, subset, minimum):
    p = np.bincount(cub.species[subset & positive], minlength=200)
    n = np.bincount(cub.species[subset & negative], minlength=200)
    return p, n, (p >= minimum) & (n >= minimum)


def build_audit(cub: Cub, assets, output, dimensions=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    study, concepts = load_study(), load_concepts()
    minimum = study["minimum_per_label_per_species"]
    original_visible = cub.input_visible()
    all_ids = np.zeros(11789, dtype=bool)
    all_ids[cub.image_ids] = True
    primary = [x for x in concepts if x["scope"] == "primary"]
    eligible = {x["column"]: cub.eligible(x, study, dimensions) for x in primary}
    counts, species_rows, stress_rows = [], [], []
    for concept in concepts:
        col, aid = concept["column"], concept["attribute_id"]
        valid = eligible.get(col, np.zeros(11789, dtype=bool))
        positive, negative = valid & (cub.labels[:, aid] == 1), valid & (cub.labels[:, aid] == 0)
        parts = concept["part_ids"]
        raw_visible = np.any(original_visible[:, parts], axis=1) if parts else np.zeros(11789, dtype=bool)
        known = cub.certainty[:, aid] >= study["certainty_min"]
        for split, is_train in [("train", True), ("test", False)]:
            subset = all_ids & (cub.train == is_train)
            p, n, supported = support_by_species(cub, positive, negative, subset, minimum)
            for group, species_mask in [("all", np.ones(200, dtype=bool)),
                                        ("seen", np.isin(np.arange(200), assets["seen"])),
                                        ("unseen", np.isin(np.arange(200), assets["unseen"]))]:
                selected = subset & np.isin(cub.species, np.flatnonzero(species_mask))
                counts.append({"column": col, "concept": concept["concept"], "attribute_id": aid,
                               "attribute": concept["attribute"], "scope": concept["scope"],
                               "split": split, "class_group": group,
                               "positive_images": int((selected & positive).sum()),
                               "negative_images": int((selected & negative).sum()),
                               "species_with_minimum_each": int((supported & species_mask).sum()),
                               "species_with_1_each": int(((p >= 1) & (n >= 1) & species_mask).sum()),
                               "species_with_10_each": int(((p >= 10) & (n >= 10) & species_mask).sum()),
                               "e02_species_positive_class_score": int((supported & species_mask & (assets["class_scores"][:, col] > 0)).sum()),
                               "uncertain_attribute_images": int((selected & ~known).sum()),
                               "known_but_part_not_visible": int((selected & known & ~raw_visible).sum()),
                               "crop_excluded": int((selected & known & raw_visible & ~valid).sum()) if dimensions is not None else None,
                               "crop_checked": dimensions is not None})
            if concept["scope"] == "primary":
                for s in range(200):
                    species_rows.append({"column": col, "concept": concept["concept"], "attribute_id": aid,
                                         "split": split, "species_zero_based": s,
                                         "class_group": "seen" if s in assets["seen"] else "unseen",
                                         "positive_images": int(p[s]), "negative_images": int(n[s]),
                                         "class_score_sign": int(np.sign(assets["class_scores"][s, col])),
                                         "e01_within_species_eligible": bool(supported[s]),
                                         "e02_primary_eligible": bool(supported[s] and assets["class_scores"][s, col] > 0)})
    targets = {x["attribute_id"]: x for x in reversed(primary)}
    stress_masks = []
    for pair in study["stress_pairs"]:
        concept = targets[pair["target_attribute_id"]]
        pos, hard, easy = stress_groups(cub, concept, pair, study, dimensions)
        third_color, unknown_color, third_attrs = third_part_color_context(cub, concept, pair, study)
        labels = np.zeros(11789, dtype=np.uint8)
        labels[pos], labels[hard], labels[easy] = 1, 2, 3
        stress_masks.append(labels)
        aid, oid = concept["attribute_id"], pair["other_attribute_id"]
        for split, is_train in [("train", True), ("test", False)]:
            subset = all_ids & (cub.train == is_train)
            p = np.bincount(cub.species[subset & pos], minlength=200)
            h = np.bincount(cub.species[subset & hard], minlength=200)
            e = np.bincount(cub.species[subset & easy], minlength=200)
            for group, sm in [("all", np.ones(200, dtype=bool)),
                              ("seen", np.isin(np.arange(200), assets["seen"])),
                              ("unseen", np.isin(np.arange(200), assets["unseen"]))]:
                selected = subset & np.isin(cub.species, np.flatnonzero(sm))
                supported = (p >= minimum) & (h >= minimum) & (e >= minimum) & sm
                stress_rows.append({"target_attribute_id": aid, "representative_concept": concept["concept"],
                                    "other_attribute_id": oid, "other_attribute": pair["other_attribute"],
                                    "split": split, "class_group": group,
                                    "common_positive_images": int((selected & pos).sum()),
                                    "hard_negative_images": int((selected & hard).sum()),
                                    "control_negative_images": int((selected & easy).sum()),
                                    "control_definition": "target_absent_and_named_other_part_absent_not_global_color_absence",
                                    "third_individual_part_attributes_checked": len(third_attrs),
                                    "control_third_color_annotation_n": int((selected & easy & third_color).sum()),
                                    "control_third_color_annotation_fraction": float((selected & easy & third_color).sum() / (selected & easy).sum()) if (selected & easy).any() and third_attrs else None,
                                    "control_unknown_third_color_annotation_n": int((selected & easy & unknown_color).sum()),
                                    "third_color_visibility_policy": "annotation_only_not_crop_verified; upperparts_underparts_primary_excluded",
                                    "matched_species_minimum_each": int(supported.sum()),
                                    "matched_positive_images": int(p[supported].sum()),
                                    "matched_hard_images": int(h[supported].sum()),
                                    "matched_control_images": int(e[supported].sum()),
                                    "target1_other0": int((selected & pos & (cub.labels[:, oid] == 0)).sum()),
                                    "target1_other1": int((selected & pos & (cub.labels[:, oid] == 1)).sum()),
                                    "crop_checked": dimensions is not None})
    write_csv(output / "concept_counts.csv", counts)
    write_csv(output / "species_counts.csv", species_rows)
    write_csv(output / "e07_counts.csv", stress_rows)
    write_csv(output / "image_index.csv", [{"image_id": int(i), "path": cub.paths[int(i)],
                                            "species_zero_based": int(cub.species[i]),
                                            "split": "train" if cub.train[i] else "test"} for i in cub.image_ids])
    np.savez_compressed(output / "selection.npz", columns=[x["column"] for x in primary],
                        eligible=np.stack([eligible[x["column"]] for x in primary]),
                        stress_target_attributes=[x["target_attribute_id"] for x in study["stress_pairs"]],
                        stress_groups=np.stack(stress_masks))
    all_test = [r for r in counts if r["scope"] == "primary" and r["split"] == "test" and r["class_group"] == "all"]
    supported_test = [r for r in all_test if r["positive_images"] >= minimum and r["negative_images"] >= minimum]
    primary_image_union = np.any(np.stack(list(eligible.values())), axis=0)
    report = {"status": "INPUT_CROP_VERIFIED_COUNTS" if dimensions is not None else "ANNOTATION_ONLY_COUNTS_NOT_FINAL_MODEL_INPUT_COUNTS",
              "experiments_run": False, "total_images": len(cub.image_ids),
              "train_images": int(cub.train[cub.image_ids].sum()),
              "test_images": int((~cub.train[cub.image_ids]).sum()),
              "vocabulary_columns": len(assets["vocabulary"]), "candidate_columns": len(concepts),
              "candidate_unique_attributes": len({x["attribute_id"] for x in concepts}),
              "primary_columns": len(primary), "primary_unique_attributes": len(targets),
              "excluded_nonlocal_columns": [x["concept"] for x in concepts if x["scope"] != "primary"],
              "primary_columns_with_at_least_minimum_both_test_labels": len(supported_test),
              "columns_with_any_e02_supported_species": sum(r["e02_species_positive_class_score"] > 0 for r in all_test),
              "columns_with_e02_at_least_5_species": sum(r["e02_species_positive_class_score"] >= study["minimum_species_for_main_summary"] for r in all_test),
              "unique_test_images_eligible_for_at_least_one_primary_concept": int((primary_image_union & all_ids & ~cub.train).sum()),
              "predeclared_stress_pairs": len(study["stress_pairs"]),
              "stress_pairs_with_matched_test_species": sum(r["matched_species_minimum_each"] > 0 for r in stress_rows if r["split"] == "test" and r["class_group"] == "all"),
              "stress_pairs_with_at_least_5_matched_test_species": sum(r["matched_species_minimum_each"] >= study["minimum_species_for_main_summary"] for r in stress_rows if r["split"] == "test" and r["class_group"] == "all"),
              "certainty_min": study["certainty_min"], "minimum_per_label_per_species": minimum,
              "crop_verified": dimensions is not None, "metadata_sha256": cub.file_hashes,
              "configuration_sha256": {p.name: sha256(p) for p in (PROJECT / "config").iterdir() if p.name != "runtime.example.json" and p.is_file()},
              "mapping_review": study["mapping_human_review"],
              "limitations": ["Part points establish a visibility proxy, not a pixel mask of the color.",
                              "Counts are per concept; the same image can occur in several concepts.",
                              "No test model scores were used to select concepts or other-part pairs.",
                              "Annotation confidence is not an independent guarantee of visual truth.",
                              "No crop is treated as checked when original image dimensions are unavailable."]}
    write_json(output / "audit.json", report)
    return report
