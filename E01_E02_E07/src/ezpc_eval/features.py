from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
import platform
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader

from .assets import validate_runtime
from .common import PROJECT, load_assets, read_json, sha256, write_json
from .cub import Cub

NORMALIZATION_PROTOCOL = "released extractor native-fp16 normalization, then released train/test loader normalization"


def producer_provenance():
    names = ["assets.py", "common.py", "cub.py", "features.py"]
    return {"feature_source_sha256": {name: sha256(Path(__file__).parent / name) for name in names},
            "feature_assets_sha256": sha256(PROJECT / "config/assets.json")}


class CubImages(Dataset):
    def __init__(self, cub, image_ids, preprocess):
        self.root = (cub.root / "images").resolve()
        self.image_ids = [int(i) for i in image_ids]
        self.paths = cub.paths
        self.preprocess = preprocess

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        path = (self.root / self.paths[image_id]).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Image path or symlink escapes the verified dataset directory")
        blob = path.read_bytes()
        with Image.open(BytesIO(blob)) as image:
            image = image.convert("RGB")
            w, h = image.size
            tensor = self.preprocess(image)
        return tensor, image_id, w, h, hashlib.sha256(blob).hexdigest()


def extract(runtime, limit=None):
    """One deterministic ID-preserving pass; no model training or augmentation."""
    validate_runtime(runtime)
    import clip
    import torchvision

    spec = read_json(PROJECT / "config/assets.json")
    weight = Path(runtime["assets_dir"]) / spec["clip_weight"]["filename"]
    if not weight.is_file() or sha256(weight) != spec["clip_weight"]["sha256"]:
        raise ValueError("Verified RN50 weight missing; run prepare-assets first")
    for name, digest in spec["clip_module_sha256"].items():
        content = (Path(clip.__file__).parent / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"CLIP source differs from the pinned code: {name}")
    device = runtime["device"]
    if device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Feature extraction requires a CUDA GPU")
    torch.set_num_threads(int(runtime.get("threads", 4)))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cache_dir = Path(runtime["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    target = cache_dir / ("features.npz" if limit is None else "pilot_features.npz")
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite feature cache: {target}")
    cub = Cub.load(runtime["cub_root"])
    if limit is not None and not 0 < int(limit) <= len(cub.image_ids):
        raise ValueError("Pilot size must be between 1 and the official image count")
    ids = cub.image_ids if limit is None else np.sort(
        np.random.default_rng(20261028).choice(cub.image_ids, size=int(limit), replace=False))
    model, preprocess = clip.load("RN50", device=device, jit=False,
                                  download_root=str(Path(runtime["assets_dir"]) / "clip"))
    model.eval()
    # Refuse unexpected transforms rather than apply incorrect part coordinates.
    transforms = preprocess.transforms
    if not (isinstance(transforms[0], torchvision.transforms.Resize)
            and transforms[0].size == 224
            and isinstance(transforms[1], torchvision.transforms.CenterCrop)
            and tuple(transforms[1].size) == (224, 224)):
        raise ValueError(f"Unexpected CLIP input geometry: {preprocess}")
    dataset = CubImages(cub, ids, preprocess)
    loader = DataLoader(dataset, batch_size=int(runtime["batch_size"]), shuffle=False,
                        num_workers=int(runtime["workers"]), pin_memory=True)
    embedded, out_ids, dimensions, image_hashes = [], [], [], []
    started = time.monotonic()
    with torch.inference_mode():
        for step, (images, batch_ids, width, height, hashes) in enumerate(loader):
            raw = model.encode_image(images.to(device, non_blocking=True)).cpu()
            if raw.dtype != torch.float16:
                raise ValueError(f"Expected released CUDA CLIP half-precision encoder, got {raw.dtype}")
            # Mirror the released extractor followed by its train/test loaders.
            stored = F.normalize(raw, dim=1)
            normalized_test = F.normalize(stored, dim=1).float()
            normalized_train = F.normalize(stored.float(), dim=1)
            train_mask = torch.as_tensor(cub.train[batch_ids.numpy()])[:, None]
            feature = torch.where(train_mask, normalized_train, normalized_test)
            if not torch.isfinite(feature).all():
                raise ValueError("Non-finite extracted image feature")
            embedded.append(feature.numpy())
            out_ids.extend(batch_ids.tolist())
            dimensions.extend(zip(width.tolist(), height.tolist()))
            image_hashes.extend(hashes)
            if step % 20 == 0:
                print(f"feature_batches={step + 1} images={len(out_ids)}", flush=True)
    out_ids = np.asarray(out_ids, dtype=np.int32)
    if not np.array_equal(ids, out_ids) or len(set(out_ids.tolist())) != len(out_ids):
        raise ValueError("Feature row identity was not preserved")
    meta = {"complete": limit is None, "image_count": len(out_ids), "model": "OpenAI CLIP RN50",
            "clip_revision": spec["clip_revision"], "torch_version": torch.__version__,
            "clip_weight_sha256": spec["clip_weight"]["sha256"],
            "torchvision_version": torchvision.__version__, "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0), "host": platform.node(),
            "preprocess": str(preprocess),
            "normalization": NORMALIZATION_PROTOCOL,
            "text_embeddings": "released cached text tensors are used without extra renormalization",
            "runtime": {k: runtime[k] for k in ["batch_size", "workers", "threads"]},
            "metadata_sha256": cub.file_hashes, "seconds": time.monotonic() - started,
            **producer_provenance()}
    if limit is not None:
        assets = load_assets(runtime["assets_dir"])
        features64 = np.vstack(embedded).astype(np.float64)
        A64 = assets["A"].astype(np.float64)
        text64 = assets["text"][cub.species[out_ids]].astype(np.float64)
        cx64 = features64 @ A64
        via_contributions = np.sum(cx64 * (text64 @ A64), axis=1)
        via_operator = np.sum((cx64 @ A64.T) * text64, axis=1)
        if not np.allclose(via_contributions, via_operator, rtol=1e-10, atol=1e-10):
            raise ValueError("Pilot scoring expressions disagree; do not promote to full extraction")
        meta["pilot_checks"] = {"all_explicit_image_ids_preserved": True,
                                "released_vocabulary_and_tensor_shapes_verified": True,
                                "contribution_sum_max_abs_error_float64": float(np.max(np.abs(via_contributions - via_operator))),
                                "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                                "attribute_performance_not_evaluated": True}
    # npz has no Python object arrays; always read it with allow_pickle=False.
    partial = target.with_suffix(".partial.npz")
    np.savez_compressed(partial, image_ids=out_ids, embeddings=np.vstack(embedded),
                        dimensions=np.asarray(dimensions, dtype=np.int32),
                        image_sha256=np.asarray(image_hashes, dtype="U64"))
    partial.replace(target)
    meta["cache_sha256"] = sha256(target)
    write_json(target.with_suffix(".json"), meta)
    return meta


def load_features(path, cub, require_complete=True):
    path = Path(path)
    meta = read_json(path.with_suffix(".json"))
    if sha256(path) != meta["cache_sha256"] or meta["metadata_sha256"] != cub.file_hashes:
        raise ValueError("Feature cache digest or annotation identity differs")
    with np.load(path, allow_pickle=False) as data:
        ids, embeddings = data["image_ids"], data["embeddings"]
        dimensions, image_hashes = data["dimensions"], data["image_sha256"]
    expected = read_json(PROJECT / "config/assets.json")
    if meta.get("model") != "OpenAI CLIP RN50" or meta.get("clip_revision") != expected["clip_revision"]:
        raise ValueError("Feature cache is not from the pinned OpenAI RN50 encoder")
    if (meta.get("clip_weight_sha256") != expected["clip_weight"]["sha256"]
            or meta.get("normalization") != NORMALIZATION_PROTOCOL):
        raise ValueError("CLIP weight or normalization protocol differs from the study")
    for key, value in producer_provenance().items():
        if meta.get(key) != value:
            raise ValueError(f"Feature producer identity differs: {key}")
    if not np.issubdtype(ids.dtype, np.integer) or dimensions.shape != (len(ids), 2):
        raise ValueError("Invalid image IDs or dimension table")
    if np.any(dimensions <= 0) or len(image_hashes) != len(ids):
        raise ValueError("Missing original dimensions or image fingerprints")
    if len(np.unique(ids)) != len(ids) or len(ids) != len(embeddings):
        raise ValueError("Duplicate or missing feature row IDs")
    if not np.isin(ids, cub.image_ids).all():
        raise ValueError("Feature cache contains unofficial image IDs")
    if require_complete and (not meta["complete"] or not np.array_equal(np.sort(ids), cub.image_ids)):
        raise ValueError("Full evaluation requires every official image and explicit row IDs; pilot cache rejected")
    if embeddings.shape[1] != 1024 or not np.isfinite(embeddings).all():
        raise ValueError("Invalid RN50 image features")
    if np.any(np.abs(np.linalg.norm(embeddings, axis=1) - 1.0) > .002):
        raise ValueError("Image embedding normalization disagrees with the declared protocol")
    aligned = np.zeros((11789, 1024), dtype=np.float32)
    dims = np.zeros((11789, 2), dtype=np.int32)
    aligned[ids], dims[ids] = embeddings, dimensions
    return aligned, dims, meta
