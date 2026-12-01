"""Recompute E01/E02/E07 metrics from saved per-image scores, without a GPU.

This reads one evaluate output folder (default: outputs/evaluate) and never
imports the experiment's metric code. It checks every point estimate in the
e01/e02/e07 tables and their species-bootstrap CIs against the saved scores.
It does not re-encode photos, refit probes, or adjudicate CUB annotations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def auc(labels, scores):
    """Probability a positive outranks a negative; tied pairs count as one half."""
    positive = scores[labels == 1]
    negative = np.sort(scores[labels == 0])
    if not len(positive) or not len(negative):
        return None
    left = np.searchsorted(negative, positive, side="left")
    right = np.searchsorted(negative, positive, side="right")
    return float(np.sum(left + right) / (2 * len(positive) * len(negative)))


def check(actual, expected, label, tolerance=1e-9):
    if expected in ("", None):
        if actual is not None:
            raise AssertionError((label, actual, expected))
    elif actual is None or abs(float(actual) - float(expected)) > tolerance:
        raise AssertionError((label, actual, expected))


def interval(values, repeats, seed):
    if len(values) < 2 or repeats < 1:
        return None, None
    values = np.asarray(values, dtype=np.float64)
    draws = np.random.default_rng(seed).choice(len(values), (repeats, len(values)))
    means = np.sum(values[draws], axis=1) / len(values)
    return tuple(float(value) for value in np.percentile(means, [2.5, 97.5]))


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, default=Path(__file__).resolve().parents[1] / "outputs" / "evaluate",
                        help="Output folder of the evaluate step (contains run_manifest.json)")
    parser.add_argument("--output", type=Path, help="Fresh folder for regenerated tables; omit for read-only verification")
    args = parser.parse_args()
    evaluation = args.evaluation.resolve()
    manifest = json.loads((evaluation / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "COMPLETE" and not manifest["diagnostic_only"]
    for name, expected in manifest["files"].items():
        assert sha256(evaluation / name) == expected, name

    study = manifest["study"]
    minimum = study["minimum_per_label_per_species"]
    minimum_species = study["minimum_species_for_main_summary"]
    with np.load(evaluation / "image_results.npz", allow_pickle=False) as archive:
        z = {key: archive[key] for key in archive.files}
    with np.load(evaluation / "coverage/selection.npz", allow_pickle=False) as archive:
        selection = {key: archive[key] for key in archive.files}
    ids, species, columns = z["image_ids"], z["species"], z["columns"]
    assert len(ids) == len(set(ids.tolist())) == 5794
    index = read_csv(evaluation / "coverage/image_index.csv")
    train = {int(row["image_id"]) for row in index if row["split"] == "train"}
    test = {int(row["image_id"]) for row in index if row["split"] == "test"}
    assert len(train) == 5994 and test == set(ids.tolist()) and not train & test
    assert np.array_equal(z["eligible"], selection["eligible"][:, ids].T)
    assert np.array_equal(z["top10_membership"], (z["top10_columns"][:, :, None] == columns[None, None, :]).any(axis=1))
    assert np.array_equal(columns, selection["columns"])
    probes = json.loads((evaluation / "probe_training.json").read_text())
    for probe in probes:
        assert set(probe["training_image_ids"]) <= train
        assert set(probe["validation_image_ids"]) <= train
        assert not probe["test_labels_used_for_training_or_tuning"]
    assert len(probes) == 27

    by_column = {int(column): j for j, column in enumerate(columns)}
    seen = np.isin(species, z["seen_species"])
    counts = defaultdict(int)
    primary_e01 = defaultdict(lambda: defaultdict(list))
    primary_e01_rows, primary_e02_rows, primary_e07_rows = [], [], []
    used_images = {name: set() for name in ("E01", "E02", "E07")}

    def cohort(name):
        if name in ("seen", "seen_frequency_common"):
            return seen
        return ~seen if name == "unseen" else np.ones(len(ids), bool)

    def check_interval(row, values, low_name, high_name):
        low, high = interval(values, study["bootstrap_repeats"], study["seed"] + int(row["attribute_id"]))
        check(low, row[low_name], low_name)
        check(high, row[high_name], high_name)
        counts["interval_endpoints"] += 2

    e01 = read_csv(evaluation / "e01.csv")
    for row in e01:
        j = by_column[int(row["column"])]
        score = z["image_scores_" + row["method"]][:, j]
        labels = z["attribute_labels"][:, j]
        mask = z["eligible"][:, j] & cohort(row["class_group"]) & np.isfinite(score)
        if row["class_group"] == "seen_frequency_common":
            mask &= np.isfinite(z["image_scores_species_frequency"][:, j])
        assert int(mask.sum()) == int(row["n"])
        check(auc(labels[mask], score[mask]), row["pooled_auroc"], "E01 pooled")
        values, used = [], []
        for s in np.unique(species[mask]):
            local = mask & (species == s)
            if np.sum(labels[local] == 1) >= minimum and np.sum(labels[local] == 0) >= minimum:
                values.append(auc(labels[local], score[local]))
                used.extend(ids[local].tolist())
        assert len(values) == int(row["within_species_n"])
        check(float(np.mean(values)) if values else None, row["within_species_auroc"], "E01 within")
        counts["e01_metrics"] += 2
        check_interval(row, values, "within_species_ci_low", "within_species_ci_high")
        if row["class_group"] == "all" and len(values) >= minimum_species and row["method"] in ("A", "Phi", "linear_probe"):
            primary_e01[row["method"]][int(row["attribute_id"])].append(float(np.mean(values)))
            primary_e01_rows.append(row)
            if row["method"] == "A":
                used_images["E01"].update(used)

    # Recorded class-score signs determine the original diagnostic's grouping.
    sign_map = {(int(row["column"]), int(row["species_zero_based"])): int(row["class_score_sign"])
                for row in read_csv(evaluation / "coverage/species_counts.csv")}
    e02 = read_csv(evaluation / "e02.csv")
    for row in e02:
        col = int(row["column"])
        j = by_column[col]
        base = z["eligible"][:, j] & cohort(row["class_group"])
        sign = {"positive_primary": 1, "negative_separate": -1, "zero_separate": 0}[row["class_score_group"]]
        rank_gaps, hit_gaps, used = [], [], []
        n_positive = n_negative = both_zero = 0
        for s in np.unique(species[base]):
            positive = base & (species == s) & (z["attribute_labels"][:, j] == 1)
            negative = base & (species == s) & (z["attribute_labels"][:, j] == 0)
            if positive.sum() < minimum or negative.sum() < minimum or sign_map[col, int(s)] != sign:
                continue
            ranks, hits = z["full_vocabulary_rank"][:, j], z["top10_membership"][:, j]
            # Match the original float32 mean/subtraction order, then serialize.
            rank_gaps.append(float(ranks[negative].mean() - ranks[positive].mean()))
            hit_gaps.append(float(hits[positive].mean() - hits[negative].mean()))
            n_positive += int(positive.sum())
            n_negative += int(negative.sum())
            both_zero += int(not hits[positive | negative].any())
            used.extend(ids[positive | negative].tolist())
        assert len(rank_gaps) == int(row["species_n"])
        assert n_positive == int(row["n_positive"]) and n_negative == int(row["n_negative"])
        check(float(np.mean(rank_gaps)) if rank_gaps else None, row["rank_gap_absent_minus_present"], "E02 rank")
        check(float(np.mean(hit_gaps)) if hit_gaps else None, row["top10_gap_present_minus_absent"], "E02 top10")
        counts["e02_metrics"] += 2
        check_interval(row, rank_gaps, "rank_gap_ci_low", "rank_gap_ci_high")
        check_interval(row, hit_gaps, "top10_gap_ci_low", "top10_gap_ci_high")
        if row["class_group"] == "all" and sign == 1 and len(rank_gaps) >= minimum_species:
            assert both_zero == int(row["both_top10_zero_species_n"])
            primary_e02_rows.append(row)
            used_images["E02"].update(used)

    e07 = read_csv(evaluation / "e07.csv")
    for row in e07:
        j = by_column[int(row["column"])]
        pair_index = next(i for i, pair in enumerate(study["stress_pairs"])
                          if pair["target_attribute_id"] == int(row["attribute_id"]) and pair["other_attribute"] == row["other_attribute"])
        codes = selection["stress_groups"][pair_index, ids]
        score = z["image_scores_" + row["method"]][:, j]
        base = cohort(row["class_group"]) & np.isfinite(score)
        scope = row["scope"]
        if scope == "pooled_descriptive_species_not_matched":
            positive, hard, control = [base & (codes == value) for value in (1, 2, 3)]
            h = auc((codes[positive | hard] == 1).astype(int), score[positive | hard])
            c = auc((codes[positive | control] == 1).astype(int), score[positive | control])
            check(h, row["hard_auroc"], "E07 pooled hard")
            check(c, row["control_auroc"], "E07 pooled control")
            check(h - c if h is not None and c is not None else None, row["delta_hard_minus_control"], "E07 pooled delta")
            counts["e07_metrics"] += 3
            continue
        values, hard_aucs, control_aucs, used = [], [], [], []
        n_positive = n_hard = n_control = 0
        for s in np.unique(species[base]):
            positive, hard, control = [base & (species == s) & (codes == value) for value in (1, 2, 3)]
            if hard.sum() < minimum or control.sum() < minimum or (scope == "matched_species_primary" and positive.sum() < minimum):
                continue
            n_positive += int(positive.sum())
            n_hard += int(hard.sum())
            n_control += int(control.sum())
            if scope == "matched_absent_groups":
                values.append(auc((codes[hard | control] == 2).astype(int), score[hard | control]))
            else:
                h = auc((codes[positive | hard] == 1).astype(int), score[positive | hard])
                c = auc((codes[positive | control] == 1).astype(int), score[positive | control])
                hard_aucs.append(h)
                control_aucs.append(c)
                values.append(h - c)
                used.extend(ids[positive | hard | control].tolist())
        assert len(values) == int(row["species_n"])
        assert n_hard == int(row["n_hard"]) and n_control == int(row["n_control"])
        if scope == "matched_absent_groups":
            check(float(np.mean(values)) if values else None, row["absent_groups_auroc"], "E07 absent")
            check_interval(row, values, "absent_groups_ci_low", "absent_groups_ci_high")
            counts["e07_metrics"] += 1
        else:
            assert n_positive == int(row["n_common_positive"])
            check(float(np.mean(hard_aucs)) if values else None, row["hard_auroc"], "E07 hard")
            check(float(np.mean(control_aucs)) if values else None, row["control_auroc"], "E07 control")
            check(float(np.mean(values)) if values else None, row["delta_hard_minus_control"], "E07 delta")
            check_interval(row, values, "delta_ci_low", "delta_ci_high")
            counts["e07_metrics"] += 3
            if row["class_group"] == "all" and len(values) >= minimum_species:
                primary_e07_rows.append(row)
                if row["method"] == "A":
                    used_images["E07"].update(used)

    a_e07 = [row for row in primary_e07_rows if row["method"] == "A"]
    summary = {
        "E01": {method: {"attributes": len(attributes), "macro_auroc": float(np.mean([np.mean(v) for v in attributes.values()]))}
                for method, attributes in primary_e01.items()},
        "E02": {"phrases": len(primary_e02_rows),
                "positive_rank_gap": sum(float(row["rank_gap_absent_minus_present"]) > 0 for row in primary_e02_rows),
                "both_groups_never_top10": sum(float(row["both_top10_zero_species_fraction"]) == 1 for row in primary_e02_rows)},
        "E07": {"pairs": len(a_e07),
                "negative_delta": sum(float(row["delta_hard_minus_control"]) < 0 for row in a_e07),
                "unadjusted_ci_excludes_zero": sum(float(row["delta_ci_high"]) < 0 or float(row["delta_ci_low"]) > 0 for row in a_e07)},
        "unique_test_images": {name: len(values) for name, values in used_images.items()},
        "gold_class_top10_slot_fraction": float(z["top10_membership"].sum() / z["top10_columns"].size),
    }
    counts.update(e01_rows=len(e01), e02_rows=len(e02), e07_rows=len(e07), hash_checked_files=len(manifest["files"]))
    result = {"status": "PASS", "checks": dict(counts), "summary": summary,
              "limitations": ["Recomputes metrics from saved scores, ranks and masks; does not independently validate model inference or annotation truth.",
                              "Uses recorded class-score signs for E02; does not replay the released tensors.",
                              "Does not refit probes or recompute pooled paired-bootstrap intervals in e01_A_vs_Phi.csv.",
                              "Species-bootstrap intervals are unadjusted for multiple comparisons; aggregate attribute means have no combined CI."]}
    if args.output is not None:
        output = args.output.resolve()
        if output.exists() and any(output.iterdir()):
            raise FileExistsError("Choose an empty output directory; evaluate outputs are never overwritten.")
        output.mkdir(parents=True, exist_ok=True)
        write_csv(output / "e01_primary_phrases.csv", primary_e01_rows)
        attributes = []
        for aid in sorted(primary_e01["A"]):
            source = [row for row in primary_e01_rows if int(row["attribute_id"]) == aid and row["method"] == "A"]
            attributes.append({"attribute_id": aid, "concepts": " | ".join(row["concept"] for row in source),
                               "columns": " | ".join(row["column"] for row in source),
                               "eligible_species_min": min(int(row["within_species_n"]) for row in source),
                               "eligible_species_max": max(int(row["within_species_n"]) for row in source),
                               **{method: float(np.mean(primary_e01[method][aid])) for method in ("A", "Phi", "linear_probe")}})
        write_csv(output / "e01_primary_attributes.csv", attributes)
        write_csv(output / "e02_primary_phrases.csv", primary_e02_rows)
        write_csv(output / "e07_primary_pairs.csv", primary_e07_rows)
        rows = []
        for method, values in summary["E01"].items():
            rows.append({"experiment": "E01", "method": method, "metric": "within_species_attribute_macro_AUROC", "value": values["macro_auroc"], "support": values["attributes"], "support_unit": "unique_attributes", "unique_test_images": summary["unique_test_images"]["E01"]})
        for metric, value in summary["E02"].items():
            rows.append({"experiment": "E02", "method": "A", "metric": metric, "value": value, "support": summary["E02"]["phrases"], "support_unit": "phrases", "unique_test_images": summary["unique_test_images"]["E02"]})
        for metric, value in summary["E07"].items():
            rows.append({"experiment": "E07", "method": "A", "metric": metric, "value": value, "support": summary["E07"]["pairs"], "support_unit": "pairs", "unique_test_images": summary["unique_test_images"]["E07"]})
        write_csv(output / "metrics_summary.csv", rows)
        (output / "verification.json").write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
