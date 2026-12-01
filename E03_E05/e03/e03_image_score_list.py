"""E03 양성 대조: 같은 규칙·지표를 다른 설명 목록에 적용함(저장 특징만, CPU).

목록
  displayed : EZPC 실제 표시(예측 종 기준 c_x*c_k 상위 10)  — E03 본 대상
  cx_only   : 이미지 점수 c_x 상위 10(종 점수를 곱하지 않음)
  gold      : 정답 종 기준 c_x*c_k 상위 10(참고)
지표: 칸 단위 참 비율, − 무작위 사진, − 같은 종(전체 칸 / 같은 종 안에서 참·거짓이 갈리는 칸), 천장.
'같은 종 안에서 갈리는 칸'과 '천장'은 E03 결과를 본 뒤 추가한 사후(탐색) 분석임.
실행: python -I e03_image_score_list.py <규칙 json> <출력 json> [--assets-dir D] [--cub-root D] [--eval-dir D] [--features F]
      경로 인수를 생략하면 환경 변수 EZPC_ASSETS, CUB_ROOT, E01_OUTPUT_DIR, E01_FEATURES를 읽음.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
ap = argparse.ArgumentParser(description="E03: same truth metrics applied to the image-score-only Top-10 list")
ap.add_argument("rules", help="phrase rule file (e03_rules.json)")
ap.add_argument("out", help="output json")
ap.add_argument("--assets-dir", default=os.environ.get("EZPC_ASSETS"),
                help="EZPC assets: best_A.pth, RN50_classname_embs.pt, cub_classes.txt (default: $EZPC_ASSETS)")
ap.add_argument("--cub-root", default=os.environ.get("CUB_ROOT"), help="CUB_200_2011 folder (default: $CUB_ROOT)")
ap.add_argument("--eval-dir", default=os.environ.get("E01_OUTPUT_DIR"),
                help="E01_E02_E07 evaluate output with image_results.npz (default: $E01_OUTPUT_DIR)")
ap.add_argument("--features", default=os.environ.get("E01_FEATURES"),
                help="RN50 feature cache features.npz (default: $E01_FEATURES, else <eval-dir>/features.npz)")
a = ap.parse_args()
for k in ("assets_dir", "cub_root", "eval_dir"):
    if not getattr(a, k):
        ap.error(f"--{k.replace('_', '-')} (or its environment variable) is required")
RULES = Path(a.rules); OUT = Path(a.out)
ASSETS = Path(a.assets_dir); CUB = Path(a.cub_root); EV = Path(a.eval_dir)
FEAT = Path(a.features) if a.features else EV / "features.npz"
A = torch.load(ASSETS / "best_A.pth", map_location="cpu", weights_only=True).double().numpy()
T = torch.load(ASSETS / "RN50_classname_embs.pt", map_location="cpu", weights_only=True).double().numpy()
feat = dict(np.load(FEAT))
res = dict(np.load(EV / "image_results.npz"))
classes = [c.strip() for c in (ASSETS / "cub_classes.txt").read_text(encoding="utf-8").splitlines() if c.strip()]
ids = res["image_ids"]; sp = res["species"].astype(int); n = len(ids)
row = {int(i): k for k, i in enumerate(feat["image_ids"])}
V = feat["embeddings"][[row[int(i)] for i in ids]].astype(np.float64)
cx, ck = V @ A, T @ A
pe = (cx @ ck.T).argmax(1)
lists = {"displayed": np.argsort(-(cx * ck[pe]), axis=1, kind="stable")[:, :10],
         "cx_only": np.argsort(-cx, axis=1, kind="stable")[:, :10],
         "gold": np.argsort(-(cx * ck[sp]), axis=1, kind="stable")[:, :10]}

lab = np.zeros((11789, 313), dtype=bool)
with open(CUB / "attributes" / "image_attribute_labels.txt", encoding="utf-8") as f:
    for line in f:
        t = line.split(); lab[int(t[0]), int(t[1])] = t[2] == "1"
cls_all = np.zeros(11789, dtype=int)
with open(CUB / "image_class_labels.txt", encoding="utf-8") as f:
    for line in f:
        i, c = line.split(); cls_all[int(i)] = int(c) - 1
prev = np.stack([lab[1:][cls_all[1:] == k].mean(0) for k in range(200)])
img = lab[ids]; len_lab = img | (prev[sp] >= 0.5); F = np.zeros(n, dtype=bool)


def evaluate(expr, table):
    env = {"F": F, "c": lambda kw: np.array([kw in classes[s] for s in sp])}
    env.update({f"a{k}": table[:, k] for k in range(1, 313)})
    return np.asarray(eval(expr, {"__builtins__": {}}, env), dtype=bool)


rules = json.loads(RULES.read_text(encoding="utf-8"))["rules"]
cat = {r[0]: r[2] for r in rules}
truth = {"lenient": {r[0]: evaluate(r[3], len_lab) for r in rules}, "strict": {r[0]: evaluate(r[4], img) for r in rules}}
rng = np.random.default_rng(20261111); boot = [rng.integers(0, n, n) for _ in range(1000)]


def summ(flat_img, mask, vals):
    num = np.bincount(flat_img[mask], weights=vals[mask], minlength=n); den = np.bincount(flat_img[mask], minlength=n)
    b = [num[i].sum() / max(den[i].sum(), 1) for i in boot]
    return {"rate": float(num.sum() / max(den.sum(), 1)), "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
            "slots": int(den.sum())}


out = {"rules_file": RULES.name, "posthoc_note": "informative_only·ceiling은 E03 결과를 본 뒤 추가한 사후(탐색) 분석"}
for name, top in lists.items():
    flat_img = np.repeat(np.arange(n), 10); flat_col = top.ravel()
    sc = np.array([cat.get(int(c), "-") for c in flat_col])
    judged = np.isin(sc, ["OBJ", "KIND", "WHOLE", "PART"]); bird = np.isin(sc, ["KIND", "WHOLE", "PART"])
    e = {"covered_by_rules": float(np.isin(flat_col, list(cat)).mean()),
         "category_share": {k: float((sc == k).mean()) for k in ("OBJ", "KIND", "WHOLE", "PART", "NV", "U", "-")},
         "images_with_any_OBJ": float(np.mean(np.bincount(flat_img[sc == "OBJ"], minlength=n) > 0))}
    for tag, tr_all in truth.items():
        actual = np.zeros(len(flat_col)); rnd = np.zeros(len(flat_col)); same = np.zeros(len(flat_col))
        ceil = np.zeros(len(flat_col)); inf = np.zeros(len(flat_col), dtype=bool)
        for col, tr in tr_all.items():
            m = flat_col == col
            if not m.any():
                continue
            t = tr.astype(float); i = flat_img[m]
            tot = np.bincount(sp, weights=t, minlength=200); cnt = np.bincount(sp, minlength=200)
            actual[m] = t[i]; rnd[m] = t.mean()
            same[m] = (tot[sp[i]] - t[i]) / np.maximum(cnt[sp[i]] - 1, 1)
            inf[m] = (tot[sp[i]] > 0) & (tot[sp[i]] < cnt[sp[i]])
            k = np.bincount(sp[i], minlength=200); ceil[m] = (np.minimum(k, tot) / np.maximum(k, 1))[sp[i]]
        e[tag] = {"judged_all": {"actual": summ(flat_img, judged, actual), "minus_random": summ(flat_img, judged, actual - rnd),
                                 "minus_same_species": summ(flat_img, judged, actual - same)},
                  "bird_related": {"actual": summ(flat_img, bird, actual), "minus_random": summ(flat_img, bird, actual - rnd),
                                   "minus_same_species": summ(flat_img, bird, actual - same)},
                  "posthoc_bird_informative_only": {"share_of_bird_slots": float(inf[bird].mean()) if bird.any() else None,
                                                    "minus_same_species": summ(flat_img, bird & inf, actual - same),
                                                    "ceiling_minus_same_species": summ(flat_img, bird & inf, ceil - same)}}
    out[name] = e
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
for name in lists:
    e = out[name]; print(name, "covered", round(e["covered_by_rules"], 3), "OBJ img", round(e["images_with_any_OBJ"], 3))
    for tag in ("lenient", "strict"):
        x = e[tag]; f = lambda d: (round(d["rate"] * 100, 1), [round(v * 100, 1) for v in d["ci95"]], d["slots"])
        print("  ", tag, "judged", f(x["judged_all"]["actual"]), "-rnd", f(x["judged_all"]["minus_random"])[0],
              "-same", f(x["judged_all"]["minus_same_species"]), "| bird", f(x["bird_related"]["actual"])[0],
              "| inf share", round(x["posthoc_bird_informative_only"]["share_of_bird_slots"] or 0, 3),
              "inf -same", f(x["posthoc_bird_informative_only"]["minus_same_species"]), "ceil", f(x["posthoc_bird_informative_only"]["ceiling_minus_same_species"])[0])
