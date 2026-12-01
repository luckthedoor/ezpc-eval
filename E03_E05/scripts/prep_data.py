"""E05 데이터 준비(CPU): CUB 원본 확인 → 없으면 공식 배포본 다운로드 → 압축 해제 → 수량·해시 기록.

입력 자산은 읽기만 함. 새 파일은 CUB_ROOT(와 같은 상위 폴더의 임시 해제 폴더), EZPC_WORK_DIR, 출력 폴더에만 씀.
실행: python prep_data.py <출력 폴더>   (경로는 환경 변수로 줌. prep_data.sh 참고)
"""
import json
import shutil
import sys
import tarfile
import time
import urllib.request
from pathlib import Path, PurePosixPath

from common_paths import CUB_ROOT, CUB_TGZ, INPUT_SHA, MD5, META, N_IMAGES, N_TEST, URL, WORK_DIR, sha256

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rep = {"work_dir": str(WORK_DIR), "cub_root": str(CUB_ROOT), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
WORK_DIR.mkdir(parents=True, exist_ok=True)
root = CUB_ROOT

# 1. 압축본 확보: 주어진 압축본(EZPC_CUB_TGZ) → 이 작업 폴더의 이전 다운로드 → 공식 배포본 다운로드
tgz = None
for cand in [c for c in (CUB_TGZ, WORK_DIR / "CUB_200_2011.tgz") if c is not None]:
    if cand.is_file():
        md5 = sha256(cand, "md5"); rep.setdefault("archive_candidates", []).append({"path": str(cand), "md5": md5})
        if md5 == MD5:
            tgz = cand; break
if tgz is None and not (root / "images.txt").is_file():
    dst = WORK_DIR / "CUB_200_2011.tgz"; part = dst.with_suffix(".tgz.partial")
    req = urllib.request.Request(URL, headers={"User-Agent": "ezpc-eval/0.1"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    md5 = sha256(part, "md5")
    if md5 != MD5:
        raise SystemExit(f"downloaded md5 mismatch: {md5}")
    part.replace(dst); tgz = dst
    rep["downloaded"] = {"url": URL, "seconds": round(time.time() - t0, 1), "bytes": dst.stat().st_size}
rep["archive_used"] = str(tgz) if tgz else "existing_extracted_tree"

# 2. 압축 해제(이미 있으면 건너뜀). 링크·경로 이탈 거부
if not (root / "images.txt").is_file():
    root.parent.mkdir(parents=True, exist_ok=True)
    stage = root.parent / "_extract_tmp"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir()
    with tarfile.open(tgz, "r:gz") as tar:
        for m in tar:
            rel = PurePosixPath(m.name)
            if rel.is_absolute() or ".." in rel.parts or m.issym() or m.islnk():
                raise SystemExit(f"unsafe archive member: {m.name}")
            if m.isdir() or m.isfile():
                tar.extract(m, stage)
    (stage / "CUB_200_2011").replace(root); shutil.rmtree(stage)
    rep["extracted"] = True

# 3. 수량·해시
meta = {}
for rel, exp in META.items():
    h = sha256(root / rel); meta[rel] = {"sha256": h, "matches_expected": (exp is None) or h == exp}
rep["metadata"] = meta
lines = (root / "images.txt").read_text(encoding="utf-8").split("\n")
paths = [l.split(maxsplit=1)[1] for l in lines if l.strip()]
split = [l.split() for l in (root / "train_test_split.txt").read_text().split("\n") if l.strip()]
missing = [p for p in paths if not (root / "images" / p).is_file()]
jpgs = sorted(p.relative_to(root / "images").as_posix() for p in (root / "images").rglob("*.jpg"))
listing = WORK_DIR / "file_list.tsv"
with open(listing, "w", encoding="utf-8", newline="\n") as f:  # 운영체제와 관계없이 같은 줄바꿈
    for p in jpgs:
        q = root / "images" / p
        f.write(f"{p}\t{q.stat().st_size}\t{sha256(q)}\n")
rep["counts"] = {"images_txt": len(paths), "jpg_files": len(jpgs), "missing_listed": len(missing),
                 "test_images": sum(1 for _, t in split if t == "0")}
rep["file_list"] = {"path": str(listing), "sha256": sha256(listing), "format": "relative_path<TAB>bytes<TAB>sha256, sorted"}

# 4. E05 입력 파일 확인
rep["inputs"] = {k: {"path": str(p), "exists": p.is_file(),
                     "sha_ok": (p.is_file() and (exp is None or sha256(p) == exp))} for k, (p, exp) in INPUT_SHA.items()}
ok = (all(v["matches_expected"] for v in meta.values()) and len(paths) == N_IMAGES and not missing
      and len(jpgs) == N_IMAGES and rep["counts"]["test_images"] == N_TEST and all(v["sha_ok"] for v in rep["inputs"].values()))
rep["status"] = "DATA_READY" if ok else "DATA_CHECK_FAILED"
rep["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
txt = json.dumps(rep, ensure_ascii=False, indent=1)
(out / "data_manifest.json").write_text(txt + "\n", encoding="utf-8")
(WORK_DIR / "data_manifest.json").write_text(txt + "\n", encoding="utf-8")
print(txt)
sys.exit(0 if ok else 3)
