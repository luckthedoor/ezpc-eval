"""E05 눈 색 두 속성 제외 구간 계산(탐색, CPU). 새 추론 없음.

run_e05.py의 전체 추출 묶음(full)을 e05_eye_exclusion.py로 분석함. 문구별 재분석(run_reanalysis.py)과 같은 입력 확인을 씀.
전체 속성 결과는 문구별 재분석 출력(e05_reanalysis_full.json, 두 번째 인수)과 대조함.
실행: python run_eye_exclusion.py <출력 폴더> <e05_reanalysis_full.json>   (경로는 환경 변수로 줌. run_eye_exclusion.sh 참고)
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from common_paths import ASSETS, CONFIG_DIR, CUB_ROOT, EVAL, FEATURES, INPUT_SHA, META, ROOT, WORK_DIR, sha256

if len(sys.argv) != 3:
    raise SystemExit("usage: python run_eye_exclusion.py <output dir> <e05_reanalysis_full.json>")
OUT = Path(sys.argv[1]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
REF = Path(sys.argv[2]).resolve()                                         # run_reanalysis.py 출력
SCRIPT = ROOT / "e05" / "e05_reanalysis.py"
SCRIPT_SHA = "2b8f98c0d554f2b5f6ababc90269c285d1db3c0d610d7b458893a6dc6319382f"
REF_SHA = os.environ.get("EZPC_EYE_REF_SHA", "")                          # 선택: 대조할 재분석 출력의 sha256 고정
EMB = Path(os.environ.get("EZPC_REANALYSIS_EMB", str(WORK_DIR / "full")))
N_CHUNKS = int(os.environ.get("EZPC_REANALYSIS_CHUNKS", "29"))
EXTRA = os.environ.get("EZPC_REANALYSIS_ARGS", "").split()               # 시험용
CUB = CUB_ROOT
log = {"emb_dir": str(EMB), "reference": str(REF)}


def save():
    (OUT / "eye_exclusion_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# 1. 확인
if sha256(SCRIPT) != SCRIPT_SHA:
    raise SystemExit("e05_reanalysis.py sha mismatch")
if not REF.is_file():
    raise SystemExit(f"reference reanalysis json not found: {REF} (run run_reanalysis.sh first)")
if REF_SHA and sha256(REF) != REF_SHA:
    raise SystemExit("reference reanalysis json sha mismatch")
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
log["reference_sha256"] = sha256(REF)
save()

# 2. 실행
PATHS = ["--assets-dir", str(ASSETS), "--cub-root", str(CUB), "--eval-dir", str(EVAL), "--features", str(FEATURES),
         "--config-dir", str(CONFIG_DIR)]
t0 = time.time()
r = subprocess.run([sys.executable, "-I", str(ROOT / "e05" / "e05_eye_exclusion.py"), str(SCRIPT), *PATHS, "--emb-dir", str(EMB),
                    "--out", str(OUT / "e05_eye_exclusion.json"), "--check", str(REF), *EXTRA],
                   capture_output=True, text=True, encoding="utf-8", errors="replace")
(OUT / "e05_eye_exclusion.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
log["eye_excl"] = {"returncode": r.returncode, "seconds": round(time.time() - t0, 1)}
if r.returncode != 0:
    log["status"] = "FAILED"; save()
    raise SystemExit(f"eye exclusion failed ({r.returncode}); see e05_eye_exclusion.log")
res = json.loads((OUT / "e05_eye_exclusion.json").read_text(encoding="utf-8"))
log["reproduction_max_abs_diff"] = res["reproduction_vs_reanalysis"]["max_abs_diff"]
log["output_sha256"] = sha256(OUT / "e05_eye_exclusion.json")
log["status"] = "COMPLETE"; save()
print(json.dumps(log, ensure_ascii=False, indent=1))
print(r.stdout)
