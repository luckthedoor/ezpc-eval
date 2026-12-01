from __future__ import annotations

import numpy as np


def auroc(y, score):
    """Mann-Whitney AUROC with exact half credit for tied scores."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=np.float64)
    if y.shape != score.shape or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("Invalid AUROC input")
    if not np.isfinite(score).all():
        raise ValueError("Non-finite AUROC scores must be handled explicitly")
    positive = y == 1
    n1, n0 = int(positive.sum()), int((~positive).sum())
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(score, kind="stable")
    values = score[order]
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    ends = np.r_[starts[1:], len(score)]
    ranks = np.empty(len(score), dtype=float)
    ranks[order] = np.repeat((starts + 1 + ends) / 2.0, ends - starts)
    return float((ranks[positive].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def mean_interval(values, repeats, seed):
    """Resample species means, not correlated image pairs as independent data."""
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Do not silently discard undefined cluster statistics")
    if len(values) < 2 or repeats < 1:
        return {"mean": float(values.mean()) if len(values) else None,
                "low": None, "high": None, "clusters": len(values),
                "status": "fewer_than_two_species_or_disabled"}
    rng = np.random.default_rng(seed)
    sample = np.mean(values[rng.integers(len(values), size=(repeats, len(values)))], axis=1)
    return {"mean": float(values.mean()), "low": float(np.quantile(sample, .025)),
            "high": float(np.quantile(sample, .975)), "clusters": len(values),
            "status": "species_cluster_percentile_95"}


def paired_auc_interval(y, first, second, species, repeats, seed):
    """Paired species-cluster bootstrap; do not hide invalid one-class draws."""
    y, first, second, species = map(np.asarray, (y, first, second, species))
    first_auc, second_auc = auroc(y, first), auroc(y, second)
    point = None if first_auc is None or second_auc is None else first_auc - second_auc
    groups = [np.flatnonzero(species == s) for s in np.unique(species)]
    if point is None or len(groups) < 2 or repeats < 1:
        return {"difference": point, "low": None, "high": None,
                "invalid_draws": 0, "status": "insufficient_support_or_disabled"}
    rng = np.random.default_rng(seed)
    values, invalid = [], 0
    for _ in range(repeats):
        idx = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        a, b = auroc(y[idx], first[idx]), auroc(y[idx], second[idx])
        if a is None or b is None:
            invalid += 1
        else:
            values.append(a - b)
    if invalid:
        return {"difference": point, "low": None, "high": None,
                "invalid_draws": invalid, "status": "undefined_draws_not_dropped_for_ci"}
    return {"difference": point, "low": float(np.quantile(values, .025)),
            "high": float(np.quantile(values, .975)), "invalid_draws": 0,
            "status": "paired_species_cluster_percentile_95"}


def ranks_and_membership(scores, columns, k=10):
    """Full-vocabulary midranks and deterministic exactly-k displayed membership.

    Equal contributions get the same midrank. Top-k ties are broken by frozen
    vocabulary column index; ambiguity at the boundary is separately returned.
    """
    scores = np.asarray(scores)
    columns = np.asarray(columns, dtype=int)
    if scores.ndim != 2 or not np.isfinite(scores).all() or not 0 < k < scores.shape[1]:
        raise ValueError("Invalid full-vocabulary ranking inputs")
    rank = np.empty((len(scores), len(columns)), dtype=np.float32)
    hit = np.empty_like(rank, dtype=bool)
    boundary = np.zeros(len(scores), dtype=bool)
    for i, row in enumerate(scores):
        selected = row[columns]
        higher = (row[:, None] > selected[None, :]).sum(axis=0)
        equal = (row[:, None] == selected[None, :]).sum(axis=0)
        rank[i] = higher + (equal + 1) / 2.0
        order = np.argsort(-row, kind="stable")
        hit[i] = np.isin(columns, order[:k])
        boundary[i] = row[order[k - 1]] == row[order[k]]
    return rank, hit, boundary
