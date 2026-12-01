from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import hashlib
import re

import numpy as np

from .common import PROJECT, read_json, sha256

# Legacy aliases allow an annotation-only local audit without duplicating 73 MB.
# Remote execution uses the ordinary CUB_200_2011 directory layout.
FILES = {
    "images": ["images.txt"],
    "split": ["train_test_split.txt", "CUB_200_2011__train_test_split.txt"],
    "classes": ["image_class_labels.txt", "CUB_200_2011__image_class_labels.txt"],
    "attributes": ["attributes/attributes.txt", "attributes.txt"],
    "labels": ["attributes/image_attribute_labels.txt", "attributes__image_attribute_labels.txt"],
    "parts": ["parts/part_locs.txt", "parts__part_locs.txt"],
}


def crop_geometry(width: int, height: int, size=224):
    """OpenAI CLIP Resize(shorter edge) followed by torchvision CenterCrop."""
    if width <= 0 or height <= 0:
        raise ValueError("Invalid original image dimensions")
    if width <= height:
        new_w, new_h = size, int(size * height / width)
    else:
        new_w, new_h = int(size * width / height), size
    left = int(round((new_w - size) / 2.0))
    top = int(round((new_h - size) / 2.0))
    return new_w / width, new_h / height, left, top


@dataclass
class Cub:
    root: Path
    image_ids: np.ndarray
    paths: dict
    species: np.ndarray  # official 1-based image index -> 0-based class
    train: np.ndarray
    labels: np.ndarray
    certainty: np.ndarray
    visible: np.ndarray
    xy: np.ndarray
    attributes: dict
    file_hashes: dict

    @classmethod
    def load(cls, root, verify_hashes=True):
        root = Path(root)
        paths = {}
        for key, aliases in FILES.items():
            found = [root / name for name in aliases if (root / name).is_file()]
            if not found:
                raise FileNotFoundError(f"Missing CUB {key}: {root}; tried {aliases}")
            paths[key] = found[0]
        hashes = {key: sha256(path) for key, path in paths.items()}
        if verify_hashes:
            expected = read_json(PROJECT / "config/assets.json")["annotation_sha256"]
            for key, digest in expected.items():
                if hashes[key] != digest:
                    raise ValueError(f"CUB metadata changed: {key}; compare sources before replacing hashes")
        image_paths = {}
        for line in paths["images"].read_text(encoding="utf-8").splitlines():
            index, relative = line.split(maxsplit=1)
            image_id = int(index)
            if image_id in image_paths:
                raise ValueError("Duplicate image ID")
            if Path(relative).is_absolute() or ".." in Path(relative).parts or "\\" in relative:
                raise ValueError("Unsafe CUB relative path")
            image_paths[image_id] = relative
        ids = np.array(sorted(image_paths), dtype=np.int32)
        if not np.array_equal(ids, np.arange(1, 11789)):
            raise ValueError("Expected all 11,788 official CUB image IDs")
        species = np.full(11789, -1, dtype=np.int16)
        train = np.zeros(11789, dtype=bool)
        for key, destination, adjustment in [("classes", species, -1), ("split", train, 0)]:
            values = np.loadtxt(paths[key], dtype=int)
            if not np.array_equal(np.sort(values[:, 0]), ids):
                raise ValueError(f"Incomplete or duplicate {key} IDs")
            if key == "split" and not set(values[:, 1]).issubset({0, 1}):
                raise ValueError("Invalid official split value")
            destination[values[:, 0]] = values[:, 1] + adjustment
        if train[ids].sum() != 5994 or np.any((species[ids] < 0) | (species[ids] >= 200)):
            raise ValueError("Official split or species labels disagree")
        attrs = {}
        for line in paths["attributes"].read_text(encoding="utf-8").splitlines():
            index, name = line.split(maxsplit=1)
            if int(index) in attrs:
                raise ValueError("Duplicate attribute ID")
            attrs[int(index)] = name
        if set(attrs) != set(range(1, 313)):
            raise ValueError("Expected 312 attributes")
        rows = np.loadtxt(paths["labels"], usecols=(0, 1, 2, 3), dtype=np.int32)
        if rows.shape != (11788 * 312, 4):
            raise ValueError("Unexpected annotation row count")
        if (np.any((rows[:, 0] < 1) | (rows[:, 0] > 11788))
                or np.any((rows[:, 1] < 1) | (rows[:, 1] > 312))
                or not set(np.unique(rows[:, 2])).issubset({0, 1})
                or not set(np.unique(rows[:, 3])).issubset({1, 2, 3, 4})):
            raise ValueError("Invalid annotation fields")
        keys = (rows[:, 0].astype(np.int64) - 1) * 312 + rows[:, 1] - 1
        if len(np.unique(keys)) != len(keys):
            raise ValueError("Conflicting or repeated image/attribute annotation")
        labels = np.zeros((11789, 313), dtype=np.uint8)
        certainty = np.zeros_like(labels)
        labels[rows[:, 0], rows[:, 1]] = rows[:, 2]
        certainty[rows[:, 0], rows[:, 1]] = rows[:, 3]
        points = np.loadtxt(paths["parts"], dtype=float)
        if (points.shape != (11788 * 15, 5)
                or not np.isfinite(points).all()
                or np.any((points[:, 0] < 1) | (points[:, 0] > 11788))
                or np.any((points[:, 1] < 1) | (points[:, 1] > 15))):
            raise ValueError("Invalid part coordinate table")
        point_keys = points[:, 0].astype(int) * 16 + points[:, 1].astype(int)
        if len(np.unique(point_keys)) != len(point_keys):
            raise ValueError("Repeated part IDs")
        visible = np.zeros((11789, 16), dtype=bool)
        xy = np.full((11789, 16, 2), np.nan, dtype=np.float64)
        image_ix, part_ix = points[:, :2].astype(int).T
        if not set(points[:, 4]).issubset({0, 1}):
            raise ValueError("Invalid part visibility values")
        visible[image_ix, part_ix] = points[:, 4].astype(bool)
        xy[image_ix, part_ix] = points[:, 2:4]
        obj = cls(root, ids, image_paths, species, train, labels, certainty,
                  visible, xy, attrs, hashes)
        obj.verify_class_order()
        return obj

    def verify_class_order(self):
        names = (PROJECT / "config/classes.txt").read_text(encoding="utf-8").splitlines()
        if len(names) != 200:
            raise ValueError("Class text file must have 200 ordered names")
        normalize = lambda s: re.sub("[^a-z0-9]", "", s.lower())
        for image_id in self.image_ids:
            folder = self.paths[int(image_id)].split("/")[0]
            species = int(self.species[image_id])
            if normalize(folder.split(".", 1)[1]) != normalize(names[species]):
                raise ValueError(f"Official species and released text order disagree: {image_id}")

    def input_visible(self, dimensions=None, size=224, margin=2.0):
        if dimensions is None:
            return self.visible.copy()
        key = (hashlib.sha256(dimensions.tobytes()).digest(), size, margin)
        if getattr(self, "_visibility_key", None) == key:
            return self._visibility_result
        # dimensions is an explicitly ID-indexed N+1 by 2 array (width,height).
        if dimensions.shape != (11789, 2) or np.any(dimensions[self.image_ids] <= 0):
            raise ValueError("Dimensions must cover every official image ID")
        result = self.visible.copy()
        for image_id in self.image_ids:
            w, h = dimensions[image_id]
            sx, sy, left, top = crop_geometry(int(w), int(h), size)
            x = self.xy[image_id, :, 0] * sx - left
            y = self.xy[image_id, :, 1] * sy - top
            result[image_id] &= ((x >= margin) & (x < size - margin)
                                 & (y >= margin) & (y < size - margin))
        self._visibility_key, self._visibility_result = key, result
        return result

    def eligible(self, concept, study, dimensions=None):
        if not concept["part_ids"]:
            return np.zeros(11789, dtype=bool)
        visible = self.input_visible(dimensions, study["input_size"], study["crop_margin_pixels"])
        return ((self.certainty[:, concept["attribute_id"]] >= study["certainty_min"])
                & np.any(visible[:, concept["part_ids"]], axis=1))


def stress_groups(cub, concept, pair, study, dimensions=None):
    """Named-part control, not global color absence. Unknown labels are excluded."""
    target = concept["attribute_id"]
    other = int(pair["other_attribute_id"])
    visible = cub.input_visible(dimensions, study["input_size"], study["crop_margin_pixels"])
    valid = (cub.eligible(concept, study, dimensions)
             & (cub.certainty[:, other] >= study["certainty_min"])
             & np.any(visible[:, pair["other_part_ids"]], axis=1))
    positive = valid & (cub.labels[:, target] == 1)
    hard = valid & (cub.labels[:, target] == 0) & (cub.labels[:, other] == 1)
    easy = valid & (cub.labels[:, target] == 0) & (cub.labels[:, other] == 0)
    return positive, hard, easy


def third_part_color_context(cub, concept, pair, study):
    """Annotation context only; excludes aggregate parts and whole-bird color.

    These extra annotations are not checked for visibility in the cropped input
    and cannot establish actual color presence or absence throughout the image.
    """
    color = str(pair.get("color", "")).replace("gray", "grey")
    excluded = {concept["attribute_id"], pair["other_attribute_id"]}
    attrs = []
    for aid, name in cub.attributes.items():
        match = re.fullmatch(r"has_(.+)_color::(.+)", name)
        if (match and match[2] == color and aid not in excluded
                and match[1] not in {"upperparts", "underparts", "primary"}):
            attrs.append(aid)
    present, unknown = np.zeros(len(cub.train), bool), np.zeros(len(cub.train), bool)
    for aid in attrs:
        known = cub.certainty[:, aid] >= study["certainty_min"]
        present |= known & (cub.labels[:, aid] == 1)
        unknown |= ~known
    return present, unknown, attrs
