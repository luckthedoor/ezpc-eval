"""E05 문구별 재분석 실행(탐색, CPU). 새 추론 없음.

run_e05.py가 저장한 전체 추출 묶음(full)을 e05_reanalysis.py로 다시 분석함.
- 입력 해시(A·Φ, CUB 메타데이터, EZPC_PIN_E01_SHA=1이면 E01_E02_E07 출력도)와 재분석 스크립트 sha를 확인함.
- 추출 묶음 목록(이름·크기·sha256)을 기록함. 묶음 파일은 읽기만 함.
실행: python run_reanalysis.py <출력 폴더>   (경로는 환경 변수로 줌. run_reanalysis.sh 참고)
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from common_paths import ASSETS, CONFIG_DIR, CUB_ROOT, EVAL, FEATURES, INPUT_SHA, META, ROOT, WORK_DIR, sha256

OUT = Path(sys.argv[1]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
SCRIPT = ROOT / "e05" / "e05_reanalysis.py"
SCRIPT_SHA = "2b8f98c0d554f2b5f6ababc90269c285d1db3c0d610d7b458893a6dc6319382f"
EMB = Path(os.environ.get("EZPC_REANALYSIS_EMB", str(WORK_DIR / "full")))
N_CHUNKS = int(os.environ.get("EZPC_REANALYSIS_CHUNKS", "29"))          # 5,794장 / 200장 묶음
EXTRA = os.environ.get("EZPC_REANALYSIS_ARGS", "").split()               # 시험용(표본 기준 낮춤)
CUB = CUB_ROOT
log = {"emb_dir": str(EMB)}


def save():
    (OUT / "reanalysis_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# 1. 스크립트와 입력 확인
if sha256(SCRIPT) != SCRIPT_SHA:
    raise SystemExit("e05_reanalysis.py sha mismatch")
for k in ("features.npz", "best_A.pth", "RN50_concept_matrix.pt", "image_results.npz", "probe_training.json"):
    p, exp = INPUT_SHA[k]
    if exp is not None and sha256(p) != exp:
        raise SystemExit(f"input sha mismatch: {k}")
for rel, exp in META.items():
    if exp is not None and sha256(CUB / rel) != exp:
        raise SystemExit(f"metadata sha mismatch: {rel}")
chunks = sorted(EMB.glob("chunk_*.npz"))
if len(chunks) != N_CHUNKS or not (EMB / "config.json").is_file():
    raise SystemExit(f"emb dir: {len(chunks)} chunks (expected {N_CHUNKS}) or config.json missing")
lst = "".join(f"{c.name}\t{c.stat().st_size}\t{sha256(c)}\n" for c in [EMB / "config.json", *chunks])
log["inputs_verified"] = True
log["emb_files"] = {"n_chunks": len(chunks), "list_sha256": hashlib.sha256(lst.encode("utf-8")).hexdigest()}
(OUT / "emb_file_list.tsv").write_text(lst, encoding="utf-8"); save()

# 2. 재분석 실행
PATHS = ["--assets-dir", str(ASSETS), "--cub-root", str(CUB), "--eval-dir", str(EVAL), "--features", str(FEATURES),
         "--config-dir", str(CONFIG_DIR)]
t0 = time.time()
r = subprocess.run([sys.executable, "-I", str(SCRIPT), *PATHS, "--emb-dir", str(EMB),
                    "--out", str(OUT / "e05_reanalysis_full.json"), *EXTRA],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
(OUT / "e05_reanalysis.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
log["reanalysis"] = {"returncode": r.returncode, "seconds": round(time.time() - t0, 1)}
if r.returncode != 0:
    log["status"] = "FAILED"; save()
    raise SystemExit(f"e05_reanalysis failed ({r.returncode}); see e05_reanalysis.log")
log["output_sha256"] = sha256(OUT / "e05_reanalysis_full.json")
log["status"] = "COMPLETE"; save()
print(json.dumps(log, ensure_ascii=False, indent=1))
