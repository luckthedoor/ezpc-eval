"""Create config/runtime.json and config/runtime.env; this does not download or run anything."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['cached', 'extract'], default='cached',
                        help='extract: full run from CUB images on a GPU; cached: evaluate an existing feature cache')
    parser.add_argument('--python', type=Path, default=Path(sys.executable))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--assets-dir', type=Path, required=True,
                        help='folder for the pinned EZPC tensors, RN50 weight and verified CUB metadata')
    parser.add_argument('--cache-dir', type=Path, required=True,
                        help='folder that holds (or will hold) features.npz')
    parser.add_argument('--cub-root', type=Path,
                        help='extract mode: the CUB_200_2011 folder (created by prepare-assets if absent)')
    parser.add_argument('--allow-download', action='store_true')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    python = args.python.resolve()
    if not python.is_file():
        parser.error('--python must name an existing interpreter')
    assets = args.assets_dir.resolve()
    cache = args.cache_dir.resolve()
    if args.mode == 'extract':
        if args.cub_root is None:
            parser.error('extract requires --cub-root')
        cub_root = args.cub_root.resolve()
        if (cache / 'features.npz').exists():
            parser.error('choose a new cache directory for extraction')
    else:
        if args.allow_download:
            parser.error('cached evaluation does not download assets')
        if args.cub_root is not None:
            parser.error('cached evaluation reads CUB metadata from <assets-dir>/cub_metadata')
        cub_root = assets / 'cub_metadata'
        needed = [assets / name for name in
                  ['best_A.pth', 'RN50_concept_matrix.pt', 'RN50_classname_embs.pt', 'class_split.pt']]
        needed += [cache / 'features.npz', cache / 'features.json', cub_root / 'images.txt']
        missing = [str(path) for path in needed if not path.is_file()]
        if missing:
            parser.error('missing inputs: ' + ', '.join(missing))
    runtime_file = ROOT / 'config/runtime.json'
    env_file = ROOT / 'config/runtime.env'
    if runtime_file.exists() or env_file.exists():
        parser.error('runtime files already exist; inspect and move them before creating new settings')
    if any((ROOT / 'outputs/evaluate').glob('*')):
        parser.error('outputs/evaluate already contains files; use a fresh code working copy')
    runtime = {
        'python': str(python), 'cub_root': str(cub_root), 'assets_dir': str(assets),
        'cache_dir': str(cache), 'output_dir': str(ROOT / 'outputs/evaluate'),
        'device': 'cuda' if args.mode == 'extract' else 'cpu',
        'batch_size': 64, 'workers': 4, 'threads': args.threads,
        'allow_download': args.allow_download,
    }
    with runtime_file.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(runtime, f, indent=2)
        f.write('\n')
    with env_file.open('x', encoding='utf-8', newline='\n') as f:
        f.write('EZPC_PYTHON=' + shlex.quote(str(python)) + '\n')
    print('Created config/runtime.json and config/runtime.env for ' + args.mode)
    print('No download or model run was performed.')


if __name__ == '__main__':
    main()
