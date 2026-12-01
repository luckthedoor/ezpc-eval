from __future__ import annotations

import warnings
import numpy as np

from .metrics import auroc, ranks_and_membership


class ProbeConvergenceError(RuntimeError):
    pass


def train_probe(X, cub, concept, eligible, seen, study):
    """Tune and fit ONLY on officially training images from the 160 seen classes."""
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    aid = concept["attribute_id"]
    universe = np.zeros(len(cub.train), dtype=bool)
    universe[cub.image_ids] = True
    allowed = universe & cub.train & eligible & np.isin(cub.species, seen)
    ids = np.flatnonzero(allowed)
    y = cub.labels[ids, aid]
    meta = {"attribute_id": aid, "training_image_ids": ids.tolist(),
            "validation_image_ids": [], "test_labels_used_for_training_or_tuning": False,
            "n_training_positive": int(np.sum(y == 1)), "n_training_negative": int(np.sum(y == 0)),
            "training_species": np.unique(cub.species[ids]).tolist()}
    if len(np.unique(y)) < 2:
        return None, {**meta, "status": "training_attribute_has_fewer_than_two_labels"}
    options = study["probe"]
    seed = study["seed"] + aid
    def create(C):
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=float(C), solver="liblinear", max_iter=options["max_iter"],
            class_weight=options["class_weight"], random_state=seed))
    def fit(model, features, labels):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(features, labels)
        if any(issubclass(x.category, ConvergenceWarning) for x in caught):
            raise ProbeConvergenceError(f"Probe did not converge for attribute {aid}")
        return model
    chosen = options["default_C"]
    validation = []
    if len(np.unique(cub.species[ids])) >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=options["validation_species_fraction"],
                                     random_state=seed)
        inner, held = next(splitter.split(X[ids], y, groups=cub.species[ids]))
        if len(np.unique(y[inner])) == 2 and len(np.unique(y[held])) == 2:
            meta["validation_image_ids"] = ids[held].tolist()
            for C in options["C_candidates"]:
                try:
                    model = fit(create(C), X[ids[inner]], y[inner])
                except ProbeConvergenceError:
                    validation.append({"C": C, "auroc": None, "status": "not_converged"})
                    continue
                validation.append({"C": C, "auroc": auroc(y[held], model.decision_function(X[ids[held]])), "status": "converged"})
            usable = [r for r in validation if r["auroc"] is not None]
            if not usable:
                return None, {**meta, "status": "not_converged", "validation_scores": validation,
                              "chosen_C": None, "selection": "all_candidates_not_converged"}
            chosen = max(usable, key=lambda r: (r["auroc"], -r["C"]))["C"]
    meta.update({"chosen_C": chosen, "validation_scores": validation,
                 "selection": "held_out_training_species" if validation else "prespecified_default_C_no_valid_group_holdout"})
    try:
        model = fit(create(chosen), X[ids], y)
    except ProbeConvergenceError:
        return None, {**meta, "status": "not_converged", "stage": "final_fit"}
    return model, {**meta, "status": "fit_on_seen_training_images"}


def make_scores(X, cub, assets, concepts, study, valid):
    """Compute full-vocabulary ranks but retain only required attribute columns."""
    columns = np.asarray([c["column"] for c in concepts], dtype=int)
    A, phi = assets["A"], assets["phi"]
    scores = {"A": X @ A[:, columns], "Phi": X @ phi[:, columns],
              "linear_probe": np.full((len(X), len(columns)), np.nan, dtype=np.float32),
              "species_frequency": np.full((len(X), len(columns)), np.nan, dtype=np.float32)}
    ranks = np.full((len(X), len(columns)), np.nan, dtype=np.float32)
    membership = np.zeros((len(X), len(columns)), dtype=bool)
    boundary = np.zeros(len(X), dtype=bool)
    top_columns = np.full((len(X), study["top_k"]), -1, dtype=np.int32)
    test_ids = cub.image_ids[~cub.train[cub.image_ids]]
    for start in range(0, len(test_ids), 128):
        ids = test_ids[start:start + 128]
        contribution = (X[ids] @ A) * assets["class_scores"][cub.species[ids]]
        ranks[ids], membership[ids], boundary[ids] = ranks_and_membership(contribution, columns, study["top_k"])
        top_columns[ids] = np.argsort(-contribution, axis=1, kind="stable")[:, :study["top_k"]]
    fit_records, fitted = [], {}
    for j, concept in enumerate(concepts):
        aid = concept["attribute_id"]
        if aid not in fitted:
            model, meta = train_probe(X, cub, concept, valid[concept["column"]], assets["seen"], study)
            fit_records.append(meta)
            prediction = np.full(len(X), np.nan, dtype=np.float32)
            if model is not None:
                prediction[cub.image_ids] = model.decision_function(X[cub.image_ids])
            frequency = np.full(len(X), np.nan, dtype=np.float32)
            for s in assets["seen"]:
                train_ids = cub.image_ids[(cub.species[cub.image_ids] == s) & cub.train[cub.image_ids]
                                          & valid[concept["column"]][cub.image_ids]]
                if len(train_ids):
                    frequency[cub.image_ids[cub.species[cub.image_ids] == s]] = cub.labels[train_ids, aid].mean()
            fitted[aid] = prediction, frequency
        scores["linear_probe"][:, j], scores["species_frequency"][:, j] = fitted[aid]
    return scores, ranks, membership, boundary, top_columns, fit_records
