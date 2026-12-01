"""Explicit, hash-verified asset preparation; downloads only when allowed."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import sys
import urllib.request
import uuid
from contextlib import contextmanager

from .common import PROJECT, read_json, sha256


def available_cpus():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def validate_runtime(runtime, need_local_data=True):
    for key in ("python", "cub_root", "assets_dir", "cache_dir", "output_dir"):
        if not runtime.get(key) or not Path(runtime[key]).is_absolute():
            raise ValueError(f"Fill an absolute verified runtime path: {key}")
    if Path(runtime["python"]).resolve() != Path(sys.executable).resolve():
        raise ValueError("runtime.json and the launcher's Python executable disagree")
    threads = runtime.get("threads", 4)
    if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
        raise ValueError("runtime threads must be a positive integer")
    if threads > available_cpus():
        raise ValueError("Requested library threads exceed the CPUs available to this process")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(name) != str(threads):
            raise ValueError(f"{name} must equal runtime threads; use the scripts/ launchers")
    if need_local_data:
        data_root = Path(runtime["cub_root"]).resolve()
        # The image loader reads many small files; warn when they sit on a network mount.
        mounts = Path("/proc/mounts")
        if mounts.exists():
            found = []
            for line in mounts.read_text().splitlines():
                fields = line.split()
                if len(fields) >= 3:
                    mount = Path(fields[1].replace("\\040", " "))
                    if data_root.is_relative_to(mount):
                        found.append((len(mount.parts), fields[2]))
            if found and max(found)[1] in {"nfs", "nfs4", "ceph", "cifs", "smb3", "fuse.ceph"}:
                print("WARNING: the CUB directory is on a network filesystem; image loading may be slow",
                      file=sys.stderr, flush=True)


def download_verified(url, destination, expected, algorithm="sha256"):
    destination = Path(destination)
    def checksum(path):
        h = hashlib.new(algorithm)
        with Path(path).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()
    if destination.exists():
        if checksum(destination) != expected:
            raise ValueError(f"Existing asset differs; refusing to overwrite: {destination}")
        return destination
    if not url.startswith("https://"):
        raise ValueError("Asset URLs must use HTTPS")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    if temporary.exists():
        raise FileExistsError(f"Previous partial download needs inspection: {temporary}")
    h = hashlib.new(algorithm)
    request = urllib.request.Request(url, headers={"User-Agent": "EZPC-CUB-research/0.1"})
    with urllib.request.urlopen(request, timeout=120) as source, temporary.open("xb") as out:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            out.write(block)
            h.update(block)
    if h.hexdigest() != expected:
        raise ValueError(f"Downloaded checksum mismatch; kept partial for inspection: {temporary}")
    temporary.replace(destination)
    return destination


def extract_cub_archive(archive, data_root, allowed_root):
    """Reject links and traversal; never overwrite an existing research dataset."""
    data_root, allowed_root = Path(data_root).resolve(), Path(allowed_root).resolve()
    if data_root == allowed_root or not data_root.is_relative_to(allowed_root):
        raise ValueError("Extraction destination escapes the allowed parent directory")
    if data_root.exists():
        raise FileExistsError(data_root)
    data_root.parent.mkdir(parents=True, exist_ok=True)
    with staging_directory(data_root.parent) as staging:
        written = 0
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                relative = PurePosixPath(member.name)
                if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                    raise ValueError("Archive path traversal")
                if relative.parts[0] not in {"CUB_200_2011", "attributes.txt"}:
                    raise ValueError(f"Unexpected archive root: {member.name}")
                target = (staging / Path(*relative.parts)).resolve()
                if not target.is_relative_to(staging):
                    raise ValueError("Unsafe archive target")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isfile() or member.issym() or member.islnk():
                    raise ValueError("Archive contains a link or special file")
                written += member.size
                if written > 4 * 1024 ** 3:
                    raise ValueError("Unexpected expanded dataset size")
                target.parent.mkdir(parents=True, exist_ok=True)
                with tar.extractfile(member) as inp, target.open("xb") as out:
                    shutil.copyfileobj(inp, out)
        staged = staging / "CUB_200_2011"
        if not (staged / "images.txt").is_file():
            raise ValueError("Archive did not contain CUB metadata")
        # Some distributions place attribute names outside CUB_200_2011.
        if (staging / "attributes.txt").is_file() and not (staged / "attributes.txt").exists():
            shutil.copyfile(staging / "attributes.txt", staged / "attributes.txt")
        staged.replace(data_root)


@contextmanager
def staging_directory(parent):
    """Owned, bounded staging path with inherited permissions on Windows/Linux."""
    parent = Path(parent).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    path = parent / ("ezpc_incoming_" + uuid.uuid4().hex)
    path.mkdir()
    try:
        yield path
    finally:
        resolved = path.resolve()
        if (resolved.parent != parent or path.is_symlink()
                or not path.name.startswith("ezpc_incoming_")):
            raise RuntimeError("Refusing to clean an unowned staging path")
        if path.exists():
            shutil.rmtree(path)


def prepare(runtime):
    validate_runtime(runtime)
    spec = read_json(PROJECT / "config/assets.json")
    destination = Path(runtime["assets_dir"])
    data = Path(runtime["cub_root"])
    missing = [a for a in spec["tensors"] if not (destination / a["filename"]).is_file()]
    if not (destination / spec["clip_weight"]["filename"]).is_file():
        missing.append(spec["clip_weight"])
    if missing and not runtime.get("allow_download"):
        raise ValueError("Assets missing and allow_download is false")
    for asset in spec["tensors"]:
        download_verified(asset["url"], destination / asset["filename"], asset["sha256"])
    weight = spec["clip_weight"]
    download_verified(weight["url"], destination / weight["filename"], weight["sha256"])
    if not (data / "images").is_dir():
        if not runtime.get("allow_download"):
            raise ValueError("Raw images are absent and allow_download is false")
        archive = download_verified(spec["dataset"]["url"], destination / "CUB_200_2011.tgz",
                                    spec["dataset"]["md5"], "md5")
        extract_cub_archive(archive, data, data.resolve().parent)
    if not any((data / f).is_file() for f in ["attributes.txt", "attributes/attributes.txt"]):
        if not runtime.get("allow_download"):
            raise ValueError("Attribute names are missing")
        download_verified(spec["attribute_names_url"], data / "attributes.txt",
                          spec["annotation_sha256"]["attributes"])
    from .cub import Cub, FILES
    from .common import load_assets
    cub = Cub.load(data)
    load_assets(destination)
    missing_images = [cub.paths[int(i)] for i in cub.image_ids
                      if not (data / "images" / cub.paths[int(i)]).is_file()]
    if missing_images:
        raise ValueError(f"Missing images: {len(missing_images)}; first: {missing_images[:3]}")
    # Evaluation needs only the six metadata files, not the images.
    # Keep a verified metadata copy next to the assets so it can run without them.
    metadata_dir = destination / "cub_metadata"
    for key, aliases in FILES.items():
        source = next(data / name for name in aliases if (data / name).is_file())
        target = metadata_dir / aliases[0]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if sha256(target) != sha256(source):
                raise ValueError(f"Existing shared metadata differs: {target}")
        else:
            shutil.copyfile(source, target)
    Cub.load(metadata_dir)
    return {"status": "ASSETS_AND_ALL_IMAGES_PRESENT", "images": len(cub.image_ids),
            "metadata_sha256": cub.file_hashes}
