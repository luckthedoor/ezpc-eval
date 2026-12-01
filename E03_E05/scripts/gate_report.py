"""E05 전체 추출의 사진별 재현 코사인 기록.

- 모든 사진의 gate_cos를 기록하고, 0.9995 미만 사진의 수·비율을 냄.
- 미만 사진(및 전체)의 개념 점수가 저장 특징 대비 얼마나 변했는지 냄:
  A·Φ 점수(E05와 같은 식: 행 평균을 뺀 뒤 사용 열만), 원 단위와 원본 5,794장 표준편차 단위.
- 미만 사진 ID 목록을 따로 씀(민감도 분석의 제외 목록, lowgate_ids.txt).
실행: python -I gate_report.py <추출 폴더> <출력 json> <미만 ID 파일> [기준=0.9995] [--assets-dir D] [--eval-dir D] [--features F]
      경로 인수를 생략하면 환경 변수 EZPC_ASSETS, E01_OUTPUT_DIR, E01_FEATURES를 읽음.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ap = argparse.ArgumentParser(description="E05: per-image reproduction cosine of the full extraction")
ap.add_argument("emb_dir"); ap.add_argument("out"); ap.add_argument("ids_out")
ap.add_argument("threshold", nargs="?", type=float, default=0.9995)
ap.add_argument("--assets-dir", default=os.environ.get("EZPC_ASSETS"),
                help="EZPC assets: best_A.pth, RN50_concept_matrix.pt (default: $EZPC_ASSETS)")
ap.add_argument("--eval-dir", default=os.environ.get("E01_OUTPUT_DIR"),
                help="E01_E02_E07 evaluate output with image_results.npz (default: $E01_OUTPUT_DIR)")
ap.add_argument("--features", default=os.environ.get("E01_FEATURES"),
                help="RN50 feature cache features.npz (default: $E01_FEATURES, else <eval-dir>/features.npz)")
a = ap.parse_args()
for k in ("assets_dir", "eval_dir"):
    if not getattr(a, k):
        ap.error(f"--{k.replace('_', '-')} (or its environment variable) is required")
E, out, ids_out = Path(a.emb_dir), Path(a.out), Path(a.ids_out)
TH = a.threshold
ASSETS = Path(a.assets_dir); EV = Path(a.eval_dir)
feat = dict(np.load(Path(a.features) if a.features else EV / "features.npz"))
res = dict(np.load(EV / "image_results.npz"))
A = torch.load(ASSETS / "best_A.pth", map_location="cpu", weights_only=True).double().numpy()
Phi = torch.load(ASSETS / "RN50_concept_matrix.pt", map_location="cpu", weights_only=True).double().numpy().T
cols = [int(c) for c in res["columns"]]
emb_all = np.zeros((11789, 1024), dtype=np.float64); emb_all[feat["image_ids"]] = feat["embeddings"]


def score(v):
    o = {}
    for m, M in (("A", A), ("Phi", Phi)):
        s = v @ M; o[m] = (s - s.mean(1, keepdims=True))[:, cols]
    return o


sd = {m: x.std(0) for m, x in score(emb_all[res["image_ids"]]).items()}
ids, gate, v0 = [], [], []
for c in sorted(E.glob("chunk_*.npz")):
    z = np.load(c)
    ids += [int(i) for i in z["image_ids"]]; gate.append(z["gate_cos"]); v0.append(z["embeddings"][:, 0].astype(np.float64))
ids = np.array(ids); gate = np.concatenate(gate); v0 = np.concatenate(v0)
new, old = score(v0), score(emb_all[ids])
low = gate < TH


def change(mask):
    if not mask.any():
        return None
    o = {}
    for m in ("A", "Phi"):
        d = np.abs(new[m][mask] - old[m][mask])
        o[m] = {"max_abs": float(d.max()), "max_abs_in_sd": float((d / sd[m]).max()),
                "mean_abs_in_sd": float((d / sd[m]).mean()),
                "top10_rank_changes_max": int(max(len(set(np.argsort(-a)[:10]) ^ set(np.argsort(-b)[:10])) // 2
                                                  for a, b in zip(new[m][mask], old[m][mask])))}
    return o


rep = {"threshold": TH, "n_images": int(len(ids)), "n_below": int(low.sum()), "fraction_below": float(low.mean()),
       "gate_cos": {"min": float(gate.min()), "p001": float(np.quantile(gate, 0.001)), "p01": float(np.quantile(gate, 0.01)),
                    "median": float(np.median(gate))},
       "below": [{"image_id": int(i), "gate_cos": float(g)} for i, g in sorted(zip(ids[low], gate[low]), key=lambda t: t[1])],
       "score_change_below": change(low), "score_change_all": change(np.ones(len(ids), dtype=bool)),
       "followup_needed_if_fraction_above_1pct": bool(low.mean() > 0.01),
       "note": "점수 변화 = 재추출한 원본 특징의 점수 − 저장 특징의 점수. top10_rank_changes_max는 사용 열 기준 상위 10개 중 바뀐 개수의 최댓값."}
out.write_text(json.dumps(rep, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
ids_out.write_text("".join(f"{int(i)}\n" for i in ids[low]), encoding="utf-8")
print(json.dumps({k: rep[k] for k in ("n_images", "n_below", "fraction_below", "gate_cos")}))
