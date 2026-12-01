from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import PROJECT, read_json, write_json


def runtime_from(path, stage="evaluate"):
    runtime = read_json(path)
    # Each stage writes to its own fresh folder under <package root>/outputs/.
    runtime["output_dir"] = str((PROJECT / "outputs" / stage).resolve())
    return runtime


def main():
    parser = argparse.ArgumentParser(description="EZPC E01/E02/E07 evaluation on CUB-200-2011")
    sub = parser.add_subparsers(dest="command", required=True)
    audit = sub.add_parser("audit", help="Count annotation-supported images without evaluating model performance")
    audit.add_argument("--cub-root", required=True)
    audit.add_argument("--assets-dir", required=True)
    audit.add_argument("--out", required=True)
    for name in ("prepare-assets", "extract", "evaluate"):
        command = sub.add_parser(name)
        command.add_argument("--runtime", required=True)
        if name == "extract":
            command.add_argument("--pilot-images", type=int)
        if name == "evaluate":
            command.add_argument("--diagnostic", action="store_true",
                                 help="Use only pilot cache IDs; outputs are not research results")
    args = parser.parse_args()
    if args.command == "audit":
        from .audit import build_audit
        from .common import load_assets
        from .cub import Cub
        result = build_audit(Cub.load(args.cub_root), load_assets(args.assets_dir), args.out)
    elif args.command == "prepare-assets":
        from .assets import prepare
        runtime = runtime_from(args.runtime, "assets")
        result = prepare(runtime)
        write_json(Path(runtime["output_dir"]) / "asset_preparation.json", result)
    elif args.command == "extract":
        from .features import extract
        if args.pilot_images is not None and args.pilot_images < 1:
            parser.error("--pilot-images must be positive")
        runtime = runtime_from(args.runtime, "features")
        result = extract(runtime, limit=args.pilot_images)
        write_json(Path(runtime["output_dir"]) / "feature_extraction.json", result)
    else:
        from .evaluate import run
        result = run(runtime_from(args.runtime, "diagnostic" if args.diagnostic else "evaluate"),
                     diagnostic=args.diagnostic)
    print(json.dumps(result, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
