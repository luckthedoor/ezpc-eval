"""E05(부위 가림) 실행(GPU 1개): 입력 확인 → 64장 시험 추출(코사인 게이트) → 전체 추출 → 분석·판정(전체 / 70장 시험 제외 / 0.9995 미만 제외).

e05/의 e05_extract.py, e05_analyze.py, e05_decision.py를 수정 없이 호출함. 추출 묶음은 EZPC_WORK_DIR 아래에 두고 결과 JSON은 출력 폴더에 씀.
실행: python run_e05.py <출력 폴더>   (경로는 환경 변수로 줌. run_e05.sh 참고. prep_data.py를 먼저 실행해 둘 것)
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common_paths import ASSETS, CONFIG_DIR, CUB_ROOT, EVAL, FEATURES, INPUT_SHA, META, ROOT, WORK_DIR, sha256

OUT = Path(sys.argv[1]).resolve(); OUT.mkdir(parents=True, exist_ok=True)
HERE = Path(__file__).resolve().parent
PO = ROOT / "e05"
PY = sys.executable
WORK = WORK_DIR.resolve(); WORK.mkdir(parents=True, exist_ok=True)
CUB = CUB_ROOT.resolve()
log = {"work_dir": str(WORK), "steps": []}


def save():
    (OUT / "run_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


# 1. 입력 확인과 분석 스크립트에 넘길 경로 인수
for k, (p, exp) in INPUT_SHA.items():
    h = sha256(p)
    if exp is not None and h != exp:
        raise SystemExit(f"input sha mismatch: {k} {h}")
for rel, exp in META.items():
    if exp is not None and sha256(CUB / rel) != exp:
        raise SystemExit(f"metadata sha mismatch: {rel}")
for k in ("study.json", "concepts.csv"):
    if not (CONFIG_DIR / k).is_file():
        raise SystemExit(f"config file missing: {CONFIG_DIR / k} (set EZPC_CONFIG_DIR)")
PATHS = ["--assets-dir", str(ASSETS), "--cub-root", str(CUB), "--eval-dir", str(EVAL), "--features", str(FEATURES),
         "--config-dir", str(CONFIG_DIR)]
EX_PATHS = ["--cub-root", str(CUB), "--eval-dir", str(EVAL), "--features", str(FEATURES)]
rn50 = str(INPUT_SHA["RN50.pt"][0])
log["inputs_verified"] = True; save()


# 1-2. 사진 파일 목록 해시를 데이터 준비(prep_data.py) 기록과 대조함
def list_sha(img):
    jp = sorted(p.relative_to(img).as_posix() for p in img.rglob("*.jpg"))
    lst = "".join(f"{p}\t{(img / p).stat().st_size}\t{sha256(img / p)}\n" for p in jp)
    return len(jp), hashlib.sha256(lst.encode("utf-8")).hexdigest()


man = json.loads((WORK / "data_manifest.json").read_text(encoding="utf-8"))
IMG = CUB / "images"
t0 = time.time()
n, h = list_sha(IMG)
ok = h == man["file_list"]["sha256"]
log["images"] = {"dir": str(IMG), "files": n, "file_list_matches_manifest": ok, "seconds": round(time.time() - t0, 1)}
save()
if not ok:
    raise SystemExit("image list differs from data_manifest file_list")


def run(name, args):
    t0 = time.time()
    r = subprocess.run([PY, "-I", *args], capture_output=True, text=True, encoding="utf-8", errors="replace")
    (OUT / f"{name}.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
    log["steps"].append({"step": name, "returncode": r.returncode, "seconds": round(time.time() - t0, 1)}); save()
    if r.returncode != 0:
        raise SystemExit(f"{name} failed ({r.returncode}); see {name}.log")


ex = str(PO / "e05_extract.py"); an = str(PO / "e05_analyze.py")
ids_full = os.environ.get("EZPC_FULL_IDS")       # 시험용: 전체 대신 일부 ID
pilot_ids = os.environ.get("EZPC_PILOT_IDS", str(PO / "pilot64_ids.txt"))
pooled_only = os.environ.get("EZPC_POOLED_ONLY") == "1"

# 2. 64장 시험 추출(코사인 < 0.9995면 추출 스크립트가 멈춤)
run("pilot64_extract", [ex, *EX_PATHS, "--images-root", str(IMG), "--ids-file", pilot_ids,
                        "--chunk", "64", "--rn50", rn50, "--out-dir", str(WORK / "pilot64")])
g = np.concatenate([np.load(c)["gate_cos"] for c in sorted((WORK / "pilot64").glob("chunk_*.npz"))])
log["pilot64"] = {"images": int(len(g)), "gate_cos_min": float(g.min()), "passed": bool(g.min() >= 0.9995),
                  "seconds_per_image": round(log["steps"][-1]["seconds"] / max(len(g), 1), 3)}
run("pilot64_analyze", [an, *PATHS, "--emb-dir", str(WORK / "pilot64"), "--out", str(OUT / "pilot64_result.json"), "--pooled"])

# 3. 전체 추출(200장 묶음). 묶음별 코사인 중단만 끄고 사진별 코사인은 기록함(e05_extract.py는 수정 없이 extract_record_only.py로 실행)
full_args = [str(HERE / "extract_record_only.py"), ex, *EX_PATHS, "--images-root", str(IMG), "--rn50", rn50,
             "--out-dir", str(WORK / "full")]
if ids_full:
    full_args += ["--ids-file", ids_full]
run("full_extract", full_args)
# 3-2. 사진별 코사인 보고와 0.9995 미만 사진 목록(lowgate_ids.txt는 이 단계의 출력이며 4·5단계의 제외 목록으로 쓰임)
lowgate = WORK / "lowgate_ids.txt"
run("gate_report", [str(HERE / "gate_report.py"), str(WORK / "full"), str(OUT / "gate_report.json"), str(lowgate),
                    os.environ.get("EZPC_LOWGATE_TH", "0.9995"),  # 시험용으로만 다른 값
                    "--assets-dir", str(ASSETS), "--eval-dir", str(EVAL), "--features", str(FEATURES)])
shutil.copyfile(lowgate, OUT / "lowgate_ids.txt")
gr = json.loads((OUT / "gate_report.json").read_text(encoding="utf-8"))
log["full_gate"] = {k: gr[k] for k in ("n_images", "n_below", "fraction_below")}; save()

# 4. 분석: 전체 / 70장 시험 사진 제외 / 0.9995 미만 제외
pa = ["--pooled"] if pooled_only else []
run("analyze_all", [an, *PATHS, "--emb-dir", str(WORK / "full"), "--out", str(OUT / "e05_result_all.json"), *pa])
run("filter_excl70", [str(HERE / "filter_chunks.py"), str(WORK / "full"), str(WORK / "full_excl70"), str(PO / "pilot70_ids.txt")])
run("analyze_excl70", [an, *PATHS, "--emb-dir", str(WORK / "full_excl70"), "--out", str(OUT / "e05_result_excl70.json"), *pa])
run("filter_excl_lowgate", [str(HERE / "filter_chunks.py"), str(WORK / "full"), str(WORK / "full_excl_lowgate"), str(lowgate)])
run("analyze_excl_lowgate", [an, *PATHS, "--emb-dir", str(WORK / "full_excl_lowgate"),
                             "--out", str(OUT / "e05_result_excl_lowgate.json"), *pa])
# 5. 판정: 고정 규칙 파일로 전체 / 70장 제외 / 0.9995 미만 제외 결과를 계산
dec = str(PO / "e05_decision.py"); rule = os.environ.get("EZPC_RULE", str(PO / "e05_decision_rule.json"))  # 시험용으로만 다른 규칙
run("decision_all", [dec, *PATHS, "--emb-dir", str(WORK / "full"), "--rule", rule, "--out", str(OUT / "e05_decision_all.json"), *pa])
run("decision_excl70", [dec, *PATHS, "--emb-dir", str(WORK / "full"), "--rule", rule, "--exclude-ids", str(PO / "pilot70_ids.txt"),
                        "--out", str(OUT / "e05_decision_excl70.json"), *pa])
run("decision_excl_lowgate", [dec, *PATHS, "--emb-dir", str(WORK / "full"), "--rule", rule, "--exclude-ids", str(lowgate),
                              "--out", str(OUT / "e05_decision_excl_lowgate.json"), *pa])
log["status"] = "COMPLETE"; save()
print(json.dumps(log, ensure_ascii=False, indent=1))
