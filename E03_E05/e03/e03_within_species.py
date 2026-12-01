"""E03 보조 점검(사후): '실제 − 같은 종' 비교가 구조적으로 0이 되는 칸을 분리하고, 가능한 최대 차이(천장)를 구함.

e03_truth_rate.py와 같은 표시 목록·규칙 평가를 다시 계산함(저장 특징만, CPU). e03_truth_rate.py는 수정하지 않음.
실행: python -I e03_within_species.py <규칙 json> <출력 json> [--assets-dir D] [--cub-root D] [--eval-dir D] [--features F] [--config-dir D]
      경로 인수를 생략하면 환경 변수 EZPC_ASSETS, CUB_ROOT, E01_OUTPUT_DIR, E01_FEATURES, EZPC_CONFIG_DIR를 읽음.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description="E03 post-hoc: within-species informative slots and ceiling")
ap.add_argument("rules", help="phrase rule file (e03_rules.json)")
ap.add_argument("out", help="output json")
ap.add_argument("--assets-dir", default=os.environ.get("EZPC_ASSETS"),
                help="EZPC assets: best_A.pth, RN50_classname_embs.pt, cub_classes.txt (default: $EZPC_ASSETS)")
ap.add_argument("--cub-root", default=os.environ.get("CUB_ROOT"), help="CUB_200_2011 folder (default: $CUB_ROOT)")
ap.add_argument("--eval-dir", default=os.environ.get("E01_OUTPUT_DIR"),
                help="E01_E02_E07 evaluate output with image_results.npz (default: $E01_OUTPUT_DIR)")
ap.add_argument("--features", default=os.environ.get("E01_FEATURES"),
                help="RN50 feature cache features.npz (default: $E01_FEATURES, else <eval-dir>/features.npz)")
ap.add_argument("--config-dir", default=os.environ.get("EZPC_CONFIG_DIR", str(ROOT / "E01_E02_E07" / "config")),
                help="folder with vocabulary.txt (default: $EZPC_CONFIG_DIR, else ../E01_E02_E07/config)")
a = ap.parse_args()
for k in ("assets_dir", "cub_root", "eval_dir"):
    if not getattr(a, k):
        ap.error(f"--{k.replace('_', '-')} (or its environment variable) is required")
RULES = Path(a.rules); OUT = Path(a.out)
ASSETS = Path(a.assets_dir); CUB = Path(a.cub_root); EV = Path(a.eval_dir); CFG = Path(a.config_dir)
FEAT = Path(a.features) if a.features else EV / "features.npz"
A = torch.load(ASSETS / "best_A.pth", map_location="cpu", weights_only=True).double().numpy()
T = torch.load(ASSETS / "RN50_classname_embs.pt", map_location="cpu", weights_only=True).double().numpy()
feat = dict(np.load(FEAT))
res = dict(np.load(EV / "image_results.npz"))
names = (CFG / "vocabulary.txt").read_text(encoding="utf-8").splitlines()
classes = [c.strip() for c in (ASSETS / "cub_classes.txt").read_text(encoding="utf-8").splitlines() if c.strip()]
ids = res["image_ids"]; sp = res["species"].astype(int); n = len(ids)
row = {int(i): k for k, i in enumerate(feat["image_ids"])}
V = feat["embeddings"][[row[int(i)] for i in ids]].astype(np.float64)
cx, ck = V @ A, T @ A
pe = (cx @ ck.T).argmax(1)
top = np.argsort(-(cx * ck[pe]), axis=1, kind="stable")[:, :10]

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
flat_img = np.repeat(np.arange(n), 10); flat_col = top.ravel()
slot_cat = np.array([cat.get(int(c), "-") for c in flat_col])
bird = np.isin(slot_cat, ["KIND", "WHOLE", "PART"])
rng = np.random.default_rng(20261111); boot = [rng.integers(0, n, n) for _ in range(1000)]


def summ(mask, vals):
    num = np.bincount(flat_img[mask], weights=vals[mask], minlength=n); den = np.bincount(flat_img[mask], minlength=n)
    b = [num[i].sum() / max(den[i].sum(), 1) for i in boot]
    return {"rate": float(num.sum() / max(den.sum(), 1)), "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
            "slots": int(den.sum())}


out = {"rules_file": str(RULES.name)}
for tag, tr_all in truth.items():
    actual = np.zeros(len(flat_col)); same = np.zeros(len(flat_col)); ceil = np.zeros(len(flat_col))
    informative = np.zeros(len(flat_col), dtype=bool)
    for col, tr in tr_all.items():
        m = flat_col == col
        if not m.any():
            continue
        t = tr.astype(float)
        tot = np.bincount(sp, weights=t, minlength=200); cnt = np.bincount(sp, minlength=200)
        i = flat_img[m]
        actual[m] = t[i]
        same[m] = (tot[sp[i]] - t[i]) / np.maximum(cnt[sp[i]] - 1, 1)
        informative[m] = (tot[sp[i]] > 0) & (tot[sp[i]] < cnt[sp[i]])          # 같은 종 안에서 참·거짓이 모두 있음
        # 천장: 같은 종에서 이 문구가 표시된 k장을 참인 사진에 먼저 배정했을 때의 참 비율
        k_disp = np.bincount(sp[i], minlength=200)
        best = np.minimum(k_disp, tot) / np.maximum(k_disp, 1)
        ceil[m] = best[sp[i]]
    out[tag] = {
        "bird_slots": int(bird.sum()),
        "share_bird_slots_species_constant": float(1 - informative[bird].mean()),
        "bird_all": {"actual_minus_same_species": summ(bird, actual - same)},
        "bird_informative_only": {"actual": summ(bird & informative, actual), "same_species": summ(bird & informative, same),
                                  "actual_minus_same_species": summ(bird & informative, actual - same),
                                  "ceiling_actual_minus_same_species": summ(bird & informative, ceil - same)},
        "by_category_informative": {c: summ(bird & informative & (slot_cat == c), actual - same) for c in ("KIND", "WHOLE", "PART")},
        "by_category_species_constant_share": {c: float(1 - informative[slot_cat == c].mean()) if (slot_cat == c).any() else None
                                               for c in ("KIND", "WHOLE", "PART")}}
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
