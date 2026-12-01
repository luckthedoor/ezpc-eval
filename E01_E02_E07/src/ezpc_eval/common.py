from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_value(value), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n", encoding="utf-8")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows, columns=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and columns is None:
        raise ValueError("An empty CSV needs explicit columns")
    columns = columns or list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: json_value(row.get(k)) for k in columns} for row in rows)


def load_study():
    study = read_json(PROJECT / "config/study.json")
    if study["input_size"] != 224 or study["top_k"] != 10:
        raise ValueError("This RN50 study implements 224-pixel inputs and top-10 explanations")
    if study["experiments"] != ["E01", "E02", "E07"]:
        raise ValueError("Requested experiments are not implemented in this study bundle")
    return study


def load_concepts():
    rows = read_csv(PROJECT / "config/concepts.csv")
    for row in rows:
        row["column"] = int(row["column"])
        row["attribute_id"] = int(row["attribute_id"])
        row["part_ids"] = [int(x) for x in row["part_ids"].split("|") if x]
    if len({x["column"] for x in rows}) != len(rows):
        raise ValueError("Duplicate concept columns")
    return rows


def load_assets(directory):
    """Load only verified tensor objects; preserve released text-vector scaling."""
    import torch

    directory = Path(directory)
    spec = read_json(PROJECT / "config/assets.json")
    for filename, digest in spec["configuration_sha256"].items():
        if sha256(PROJECT / "config" / filename) != digest:
            raise ValueError(f"Frozen configuration changed: {filename}")
    objects = {}
    for asset in spec["tensors"]:
        path = directory / asset["filename"]
        if sha256(path) != asset["sha256"]:
            raise ValueError(f"Wrong asset digest: {path}")
        value = torch.load(path, map_location="cpu", weights_only=True)
        objects[asset["key"]] = value
    A = objects["A"].detach().float().numpy()
    phi = objects["phi_rows"].detach().float().numpy().T
    text = objects["class_text"].detach().float().numpy()
    split = objects["split"]
    seen = np.asarray(split["seen_classes"], dtype=int)
    unseen = np.asarray(split["unseen_classes"], dtype=int)
    vocab = (PROJECT / "config/vocabulary.txt").read_text(encoding="utf-8").splitlines()
    if A.shape != (1024, len(vocab)) or phi.shape != A.shape or text.shape != (200, 1024):
        raise ValueError("RN50/CUB/vocabulary shape mismatch")
    if len(seen) != 160 or len(unseen) != 40 or set(seen) & set(unseen):
        raise ValueError("Invalid seen/unseen class split")
    if set(seen) | set(unseen) != set(range(200)):
        raise ValueError("Incomplete class split")
    if not all(np.isfinite(x).all() for x in (A, phi, text)):
        raise ValueError("Non-finite released weights")
    for row in load_concepts():
        if vocab[row["column"]] != row["concept"]:
            raise ValueError("Concept name and tensor column disagree")
    return {"A": A, "phi": phi, "text": text, "seen": seen, "unseen": unseen,
            "vocabulary": vocab, "class_scores": text @ A, "asset_spec": spec}
