"""추출 묶음에서 지정한 사진 ID를 뺀 새 묶음을 만듦(원래 묶음은 그대로 둠).
실행: python -I filter_chunks.py <원래 폴더> <새 폴더> <제외 ID 파일>
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

src, dst, ids_file = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
drop = {int(x) for x in ids_file.read_text().split()}
dst.mkdir(parents=True, exist_ok=True)
shutil.copyfile(src / "config.json", dst / "config.json")
kept = removed = 0
for c in sorted(src.glob("chunk_*.npz")):
    z = dict(np.load(c))
    m = np.array([int(i) not in drop for i in z["image_ids"]])
    kept += int(m.sum()); removed += int((~m).sum())
    if m.any():
        np.savez_compressed(dst / c.name, **{k: v[m] for k, v in z.items()})
(dst / "filter.json").write_text(json.dumps({"source": str(src), "excluded_ids_file": str(ids_file),
                                             "kept_images": kept, "removed_images": removed}, indent=1), encoding="utf-8")
print(json.dumps({"kept": kept, "removed": removed}))
