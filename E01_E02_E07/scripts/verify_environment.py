"""Check the GPU, the package versions and the CUB storage before a full run."""
from pathlib import Path
import json
import os
import shutil
import sys

# Versions of the reference run. Other versions are allowed but may change low-order digits.
REFERENCE = {"torch": "2.7.1+cu126", "torchvision": "0.22.1+cu126"}
NETWORK_FILESYSTEMS = {"nfs", "nfs4", "ceph", "cifs", "smb3", "fuse.ceph"}


def main():
    root = Path(__file__).resolve().parents[1]
    runtime = json.loads((root / "config/runtime.json").read_text(encoding="utf-8"))
    import torch
    import torchvision
    found = {"torch": torch.__version__, "torchvision": torchvision.__version__}
    if found != REFERENCE:
        print(f"WARNING: reference run used torch {REFERENCE['torch']} / torchvision "
              f"{REFERENCE['torchvision']}; found {found['torch']} / {found['torchvision']}. "
              "Results may differ slightly.", file=sys.stderr, flush=True)
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU is available to this Python environment")
    x = torch.arange(16, dtype=torch.float32, device="cuda").reshape(4, 4)
    if not torch.isfinite(x @ x.T).all().item():
        raise RuntimeError("CUDA arithmetic failed")
    torch.cuda.synchronize()
    mounts = []
    proc_mounts = Path("/proc/mounts")
    if proc_mounts.exists():
        for line in proc_mounts.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 3:
                mounts.append((Path(parts[1].replace("\\040", " ")), parts[2]))
    # Inspect the CUB directory, or the existing parent that prepare-assets will extract into.
    dataset = Path(runtime["cub_root"]).resolve()
    images_present = (dataset / "images").is_dir()
    path = dataset if dataset.is_dir() else dataset.parent
    if not path.is_dir() or not os.access(path, os.W_OK):
        raise RuntimeError(f"CUB directory or its parent is not a writable directory: {path}")
    matches = [(len(m.parts), kind) for m, kind in mounts if path.is_relative_to(m)]
    kind = max(matches)[1] if matches else "unknown"
    free = shutil.disk_usage(path).free
    if not images_present and free < 4 * 1024**3:
        raise RuntimeError("Less than 4 GiB free where the CUB archive would be extracted")
    if kind in NETWORK_FILESYSTEMS:
        print("WARNING: the CUB directory is on a network filesystem; image loading may be slow",
              file=sys.stderr, flush=True)
    from ezpc_eval.assets import validate_runtime
    validate_runtime(runtime)
    report = {"python": sys.executable, "torch": found["torch"], "torchvision": found["torchvision"],
              "gpu": torch.cuda.get_device_name(0), "cuda_arithmetic_passed": True,
              "storage_checked": {"path": str(path), "filesystem": kind, "free_bytes": free,
                                  "images_present": images_present}}
    output = root / "outputs/environment_check.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
