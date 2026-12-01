from __future__ import annotations

from pathlib import Path
from dataclasses import replace
import time
from collections import Counter, defaultdict
import sys

import numpy as np

from .audit import build_audit, support_by_species
from .common import PROJECT, load_assets, load_concepts, load_study, sha256, write_csv, write_json
from .cub import Cub, stress_groups
from .metrics import auroc, mean_interval, paired_auc_interval
from .scoring import make_scores


def support_level(species_n, study):
    if species_n == 0:
        return "no_eligible_species"
    if species_n < study["minimum_species_for_main_summary"]:
        return "limited_species_case_analysis"
    return "main_summary_candidate_not_a_power_guarantee"


def cohorts(cub, assets):
    test = np.zeros(len(cub.train), dtype=bool)
    test[cub.image_ids[~cub.train[cub.image_ids]]] = True
    return [("all", test), ("seen", test & np.isin(cub.species, assets["seen"])),
            ("unseen", test & np.isin(cub.species, assets["unseen"]))]


def evaluate_e01(cub, assets, concepts, valid, scores, study):
    rows, species_rows, comparisons = [], [], []
    minimum, repeats, seed = study["minimum_per_label_per_species"], study["bootstrap_repeats"], study["seed"]
    for j, c in enumerate(concepts):
        aid, col = c["attribute_id"], c["column"]
        groups = cohorts(cub, assets)
        groups.append(("seen_frequency_common", groups[1][1] & np.isfinite(scores["species_frequency"][:, j])))
        for group, subset in groups:
            ids = np.flatnonzero(subset & valid[col])
            y, species = cub.labels[ids, aid], cub.species[ids]
            by_method = {}
            for name, matrix in scores.items():
                if name == "species_frequency" and group != "seen_frequency_common":
                    continue
                available = np.isfinite(matrix[ids, j])
                method_ids = ids[available]
                per_species = {}
                for s in np.unique(cub.species[method_ids]):
                    local = method_ids[cub.species[method_ids] == s]
                    local_y = cub.labels[local, aid]
                    if np.sum(local_y == 1) >= minimum and np.sum(local_y == 0) >= minimum:
                        value = auroc(local_y, matrix[local, j])
                        per_species[int(s)] = value
                        if group == "all":
                            species_rows.append({"column": col, "concept": c["concept"], "attribute_id": aid,
                                                 "method": name, "species_zero_based": int(s),
                                                 "n_positive": int(local_y.sum()), "n_negative": int((local_y == 0).sum()),
                                                 "auroc": value, "positive_fraction": float(local_y.mean())})
                interval = mean_interval(list(per_species.values()), repeats, seed + aid)
                rows.append({"column": col, "concept": c["concept"], "attribute_id": aid,
                             "class_group": group, "method": name, "n": len(method_ids),
                             "n_positive": int(cub.labels[method_ids, aid].sum()),
                             "n_negative": int((cub.labels[method_ids, aid] == 0).sum()),
                             "not_scored": int((~available).sum()),
                             "pooled_auroc": auroc(cub.labels[method_ids, aid], matrix[method_ids, j]),
                             "within_species_auroc": interval["mean"],
                             "within_species_ci_low": interval["low"], "within_species_ci_high": interval["high"],
                             "within_species_n": interval["clusters"], "ci_status": interval["status"],
                             "species_support": support_level(interval["clusters"], study),
                             "within_species_reference_note": "0.5_by_construction_constant_within_species" if name == "species_frequency" else None,
                             "cohort_note": "same seen rows with known training frequency" if group == "seen_frequency_common" else "same eligible test rows"})
                by_method[name] = per_species
            common_species = sorted(set(by_method["A"]) & set(by_method["Phi"]))
            within = mean_interval([by_method["A"][s] - by_method["Phi"][s] for s in common_species], repeats, seed + aid)
            pooled = paired_auc_interval(y, scores["A"][ids, j], scores["Phi"][ids, j], species, repeats, seed + aid)
            comparisons.append({"column": col, "concept": c["concept"], "attribute_id": aid,
                                "class_group": group, "n_common": len(ids),
                                "pooled_delta_A_minus_Phi": pooled["difference"],
                                "pooled_delta_ci_low": pooled["low"], "pooled_delta_ci_high": pooled["high"],
                                "pooled_ci_status": pooled["status"], "invalid_bootstrap_draws": pooled["invalid_draws"],
                                "within_delta_A_minus_Phi": within["mean"],
                                "within_delta_ci_low": within["low"], "within_delta_ci_high": within["high"],
                                "within_species_n": within["clusters"]})
    return rows, species_rows, comparisons


def evaluate_e02(cub, assets, concepts, valid, ranks, membership, boundary, study):
    rows, species_rows = [], []
    minimum, repeats, seed = study["minimum_per_label_per_species"], study["bootstrap_repeats"], study["seed"]
    for j, c in enumerate(concepts):
        aid, col = c["attribute_id"], c["column"]
        for group, subset in cohorts(cub, assets):
            positive = valid[col] & (cub.labels[:, aid] == 1)
            negative = valid[col] & (cub.labels[:, aid] == 0)
            p, n, supported = support_by_species(cub, positive, negative, subset, minimum)
            for sign, sign_value in [("positive_primary", 1), ("negative_separate", -1), ("zero_separate", 0)]:
                species = np.flatnonzero(supported & (np.sign(assets["class_scores"][:, col]) == sign_value))
                local_rows = []
                for s in species:
                    base = subset & (cub.species == s)
                    pos, neg = np.flatnonzero(base & positive), np.flatnonzero(base & negative)
                    row = {"column": col, "concept": c["concept"], "attribute_id": aid,
                           "species_zero_based": int(s), "class_score_group": sign,
                           "n_positive": len(pos), "n_negative": len(neg),
                           "rank_positive": float(ranks[pos, j].mean()), "rank_negative": float(ranks[neg, j].mean()),
                           "rank_gap_absent_minus_present": float(ranks[neg, j].mean() - ranks[pos, j].mean()),
                           "top10_positive": float(membership[pos, j].mean()), "top10_negative": float(membership[neg, j].mean()),
                           "top10_gap_present_minus_absent": float(membership[pos, j].mean() - membership[neg, j].mean()),
                           "boundary_tie_images": int(boundary[np.r_[pos, neg]].sum())}
                    local_rows.append(row)
                    if group == "all":
                        species_rows.append(row)
                rank_ci = mean_interval([r["rank_gap_absent_minus_present"] for r in local_rows], repeats, seed + aid)
                hit_ci = mean_interval([r["top10_gap_present_minus_absent"] for r in local_rows], repeats, seed + aid)
                rows.append({"column": col, "concept": c["concept"], "attribute_id": aid,
                             "class_group": group, "class_score_group": sign,
                             "species_n": len(species), "n_positive": int(p[species].sum()), "n_negative": int(n[species].sum()),
                             "species_support": support_level(len(species), study),
                             "rank_gap_absent_minus_present": rank_ci["mean"],
                             "rank_gap_ci_low": rank_ci["low"], "rank_gap_ci_high": rank_ci["high"],
                             "top10_gap_present_minus_absent": hit_ci["mean"],
                             "top10_gap_ci_low": hit_ci["low"], "top10_gap_ci_high": hit_ci["high"],
                             "both_top10_zero_species_n": sum(r["top10_positive"] == 0 and r["top10_negative"] == 0 for r in local_rows),
                             "both_top10_zero_species_fraction": float(np.mean([r["top10_positive"] == 0 and r["top10_negative"] == 0 for r in local_rows])) if local_rows else None,
                             "ci_status": rank_ci["status"]})
    return rows, species_rows


def evaluate_e07(cub, assets, concepts, scores, membership, study, dimensions):
    rows, species_rows = [], []
    minimum, repeats, seed = study["minimum_per_label_per_species"], study["bootstrap_repeats"], study["seed"]
    for pair in study["stress_pairs"]:
        for j, c in enumerate(concepts):
            if c["attribute_id"] != pair["target_attribute_id"]:
                continue
            positive, hard, control = stress_groups(cub, c, pair, study, dimensions)
            for group, subset in cohorts(cub, assets):
                for method in ("A", "Phi", "linear_probe"):
                    score = scores[method][:, j]
                    subset_method = subset & np.isfinite(score)
                    p = np.bincount(cub.species[subset_method & positive], minlength=200)
                    h = np.bincount(cub.species[subset_method & hard], minlength=200)
                    e = np.bincount(cub.species[subset_method & control], minlength=200)
                    # Two target-absent groups answer a distinct question. They
                    # need no positive images; report their species separately.
                    absent_species = np.flatnonzero((h >= minimum) & (e >= minimum))
                    absent_values = []
                    for s in absent_species:
                        base = subset_method & (cub.species == s)
                        hard_ids, control_ids = [np.flatnonzero(base & mask) for mask in (hard, control)]
                        value = auroc(np.r_[np.ones(len(hard_ids)), np.zeros(len(control_ids))],
                                      score[np.r_[hard_ids, control_ids]])
                        absent_values.append(value)
                        if group == "all":
                            species_rows.append({"column": c["column"], "concept": c["concept"],
                                                 "attribute_id": c["attribute_id"],
                                                 "other_attribute_id": pair["other_attribute_id"],
                                                 "method": method, "species_zero_based": int(s),
                                                 "scope": "matched_absent_groups", "n_hard": len(hard_ids),
                                                 "n_control": len(control_ids), "absent_groups_auroc": value})
                    direct = mean_interval(absent_values, repeats, seed + c["attribute_id"])
                    rows.append({"column": c["column"], "concept": c["concept"], "attribute_id": c["attribute_id"],
                                 "other_attribute": pair["other_attribute"], "method": method, "class_group": group,
                                 "scope": "matched_absent_groups", "species_n": len(absent_species),
                                 "species_support": support_level(len(absent_species), study),
                                 "n_hard": int(h[absent_species].sum()), "n_control": int(e[absent_species].sum()),
                                 "absent_groups_auroc": direct["mean"], "absent_groups_ci_low": direct["low"],
                                 "absent_groups_ci_high": direct["high"], "status": direct["status"],
                                 "direction": "above_0.5_means_hard_group_scores_higher; association_not_causation"})
                    supported = np.flatnonzero((p >= minimum) & (h >= minimum) & (e >= minimum))
                    matched = []
                    for s in supported:
                        base = subset_method & (cub.species == s)
                        pos, hard_ids, easy_ids = [np.flatnonzero(base & mask) for mask in (positive, hard, control)]
                        # Exactly the same positive image IDs are used in both AUCs.
                        hard_auc = auroc(np.r_[np.ones(len(pos)), np.zeros(len(hard_ids))], score[np.r_[pos, hard_ids]])
                        control_auc = auroc(np.r_[np.ones(len(pos)), np.zeros(len(easy_ids))], score[np.r_[pos, easy_ids]])
                        row = {"column": c["column"], "concept": c["concept"], "attribute_id": c["attribute_id"],
                               "other_attribute_id": pair["other_attribute_id"], "method": method,
                               "species_zero_based": int(s), "scope": "matched_species_primary", "n_common_positive": len(pos), "n_hard": len(hard_ids),
                               "n_control": len(easy_ids), "hard_auroc": hard_auc, "control_auroc": control_auc,
                               "delta_hard_minus_control": hard_auc - control_auc,
                               "absent_top10_gap_hard_minus_control": float(membership[hard_ids, j].mean() - membership[easy_ids, j].mean())
                               if method == "A" and assets["class_scores"][s, c["column"]] > 0 else None}
                        matched.append(row)
                        if group == "all":
                            species_rows.append(row)
                    interval = mean_interval([r["delta_hard_minus_control"] for r in matched], repeats, seed + c["attribute_id"])
                    rows.append({"column": c["column"], "concept": c["concept"], "attribute_id": c["attribute_id"],
                                 "other_attribute": pair["other_attribute"], "method": method, "class_group": group,
                                 "scope": "matched_species_primary", "species_n": len(supported),
                                 "species_support": support_level(len(supported), study),
                                 "n_common_positive": int(p[supported].sum()), "n_hard": int(h[supported].sum()),
                                 "n_control": int(e[supported].sum()),
                                 "hard_auroc": float(np.mean([r["hard_auroc"] for r in matched])) if matched else None,
                                 "control_auroc": float(np.mean([r["control_auroc"] for r in matched])) if matched else None,
                                 "delta_hard_minus_control": interval["mean"], "delta_ci_low": interval["low"],
                                 "delta_ci_high": interval["high"], "status": interval["status"]})
                    pos, hard_ids, easy_ids = [np.flatnonzero(subset_method & mask) for mask in (positive, hard, control)]
                    hard_auc = auroc(np.r_[np.ones(len(pos)), np.zeros(len(hard_ids))], score[np.r_[pos, hard_ids]])
                    control_auc = auroc(np.r_[np.ones(len(pos)), np.zeros(len(easy_ids))], score[np.r_[pos, easy_ids]])
                    rows.append({"column": c["column"], "concept": c["concept"], "attribute_id": c["attribute_id"],
                                 "other_attribute": pair["other_attribute"], "method": method, "class_group": group,
                                 "scope": "pooled_descriptive_species_not_matched", "species_n": None,
                                 "n_common_positive": len(pos), "n_hard": len(hard_ids), "n_control": len(easy_ids),
                                 "hard_auroc": hard_auc, "control_auroc": control_auc,
                                 "delta_hard_minus_control": hard_auc - control_auc if hard_auc is not None and control_auc is not None else None,
                                 "delta_ci_low": None, "delta_ci_high": None, "status": "descriptive_only_not_causal"})
    return rows, species_rows


def attribute_summaries(e01, e02, e07):
    """Descriptive alias summaries; never count synonyms as new attributes.

    Species sets can differ between aliases in E02. These are explicitly
    descriptive ranges, not a pooled hypothesis test or a pooled confidence CI.
    """
    summaries = []
    specs = [
        ("E01", e01, ["class_group", "method"], ["pooled_auroc", "within_species_auroc"]),
        ("E02", e02, ["class_group", "class_score_group"],
         ["rank_gap_absent_minus_present", "top10_gap_present_minus_absent"]),
        ("E07", e07, ["class_group", "method", "scope", "other_attribute"],
         ["hard_auroc", "control_auroc", "delta_hard_minus_control", "absent_groups_auroc"]),
    ]
    for experiment, source, group_fields, metrics in specs:
        grouped = defaultdict(list)
        for row in source:
            grouped[(row["attribute_id"], *(row.get(k) for k in group_fields))].append(row)
        for key, rows in grouped.items():
            for metric in metrics:
                values = [r[metric] for r in rows if r.get(metric) is not None]
                counts = [r.get("species_n", r.get("within_species_n")) for r in rows]
                counts = [x for x in counts if x is not None]
                summaries.append({"experiment": experiment, "attribute_id": key[0],
                                  **dict(zip(group_fields, key[1:])), "metric": metric,
                                  "aliases": " | ".join(r["concept"] for r in rows),
                                  "alias_columns": len(rows), "defined_alias_columns": len(values),
                                  "mean": float(np.mean(values)) if values else None,
                                  "minimum": float(np.min(values)) if values else None,
                                  "maximum": float(np.max(values)) if values else None,
                                  "minimum_species_n": min(counts) if counts else None,
                                  "maximum_species_n": max(counts) if counts else None,
                                  "summary_scope": "descriptive_only_no_pooled_ci"})
    return summaries


def run(runtime, diagnostic=False):
    from .assets import validate_runtime
    from .features import load_features

    validate_runtime(runtime, need_local_data=False)
    started = time.monotonic()
    output = Path(runtime["output_dir"])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a fresh output directory; results are immutable per run")
    output.mkdir(parents=True, exist_ok=True)
    study = load_study()
    concepts = [x for x in load_concepts() if x["scope"] == "primary"]
    cub = Cub.load(Path(runtime["assets_dir"]) / "cub_metadata")
    assets = load_assets(runtime["assets_dir"])
    cache_name = "pilot_features.npz" if diagnostic else "features.npz"
    X, dimensions, feature_meta = load_features(Path(runtime["cache_dir"]) / cache_name, cub,
                                               require_complete=not diagnostic)
    if diagnostic:
        cached_ids = cub.image_ids[np.all(dimensions[cub.image_ids] > 0, axis=1)]
        if len(cached_ids) == 0:
            raise ValueError("Diagnostic cache contains no official image")
        cub = replace(cub, image_ids=cached_ids)
    build_audit(cub, assets, output / "coverage", dimensions)
    valid = {c["column"]: cub.eligible(c, study, dimensions) for c in concepts}
    scores, ranks, membership, boundary, top_columns, probes = make_scores(X, cub, assets, concepts, study, valid)
    print("projection_and_probe_fits_complete", flush=True)
    e01, e01_species, e01_comparison = evaluate_e01(cub, assets, concepts, valid, scores, study)
    print("E01_complete", flush=True)
    e02, e02_species = evaluate_e02(cub, assets, concepts, valid, ranks, membership, boundary, study)
    print("E02_complete", flush=True)
    e07, e07_species = evaluate_e07(cub, assets, concepts, scores, membership, study, dimensions)
    for name, rows in [("e01", e01), ("e01_species", e01_species), ("e01_A_vs_Phi", e01_comparison),
                       ("e02", e02), ("e02_species", e02_species), ("e07", e07), ("e07_species", e07_species),
                       ("attribute_summary", attribute_summaries(e01, e02, e07))]:
        write_csv(output / f"{name}.csv", rows, None if rows else ["status"])
    write_json(output / "probe_training.json", probes)
    test_ids = cub.image_ids[~cub.train[cub.image_ids]]
    np.savez_compressed(output / "image_results.npz", image_ids=test_ids,
                        columns=[c["column"] for c in concepts],
                        attribute_ids=[c["attribute_id"] for c in concepts],
                        species=cub.species[test_ids], seen_species=assets["seen"],
                        attribute_labels=cub.labels[np.ix_(test_ids, [c["attribute_id"] for c in concepts])],
                        eligible=np.stack([valid[c["column"]][test_ids] for c in concepts], axis=1),
                        image_scores_A=scores["A"][test_ids], image_scores_Phi=scores["Phi"][test_ids],
                        image_scores_linear_probe=scores["linear_probe"][test_ids],
                        image_scores_species_frequency=scores["species_frequency"][test_ids],
                        full_vocabulary_rank=ranks[test_ids], top10_membership=membership[test_ids],
                        top10_boundary_tie=boundary[test_ids], top10_columns=top_columns[test_ids])
    import scipy, sklearn
    manifest = {"status": "DIAGNOSTIC_ONLY_COMPLETE" if diagnostic else "COMPLETE",
                "diagnostic_only": diagnostic,
                "probe_status_counts": dict(Counter(p["status"] for p in probes)),
                "experiments": ["E01", "E02", "E07"],
                "seconds": time.monotonic() - started, "study": study,
                "numeric_environment": {"python": sys.version, "numpy": np.__version__,
                                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__,
                                        "threads": runtime.get("threads")},
                "feature_manifest": feature_meta, "annotation_sha256": cub.file_hashes,
                "configuration_sha256": {p.name: sha256(p) for p in (PROJECT / "config").iterdir() if p.is_file() and p.name != "runtime.example.json"},
                "code_sha256": {p.name: sha256(p) for p in Path(__file__).parent.glob("*.py")},
                "files": {p.relative_to(output).as_posix(): sha256(p) for p in output.rglob("*") if p.is_file()},
                "interpretation_limits": ["Observed attribute correspondence, not CLIP internal causal faithfulness.",
                                          "Natural-photo E07 comparisons retain pose and background confounding.",
                                          "Synonymous columns are not independent attributes.",
                                          "A linear attribute probe is a reference, not an absolute upper bound."]}
    write_json(output / "run_manifest.json", manifest)
    return {"status": manifest["status"], "diagnostic_only": diagnostic,
            "output_dir": str(output), "seconds": manifest["seconds"]}
