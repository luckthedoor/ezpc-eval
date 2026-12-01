"""E03. 실제 표시 문구가 사진과 맞는가 (자동 판정 부분).

저장 특징만 읽는 CPU 계산. 새 추론·학습 없음.
실행: python -I e03_truth_rate.py <규칙 json> <출력 json> [--assets-dir D] [--cub-root D] [--eval-dir D] [--features F] [--config-dir D]
      경로 인수를 생략하면 환경 변수 EZPC_ASSETS, CUB_ROOT, E01_OUTPUT_DIR, E01_FEATURES, EZPC_CONFIG_DIR를 읽음.
"""
import argparse
import json
import os
import sys as _sys
_sys.stdout.reconfigure(encoding="utf-8")
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description="E03: truth rate of the displayed Top-10 phrases")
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
assert len(classes) == 200 and len(names) == 5077
ids = res["image_ids"]; sp = res["species"].astype(int); n = len(ids)
row = {int(i): k for k, i in enumerate(feat["image_ids"])}
V = feat["embeddings"][[row[int(i)] for i in ids]].astype(np.float64)

# 예측 종 기준, 부호 있는 기여도 상위 10개(공개 코드와 같은 규칙)
cx, ck = V @ A, T @ A
pe = (cx @ ck.T).argmax(1)
top = np.argsort(-(cx * ck[pe]), axis=1, kind="stable")[:, :10]

# CUB 표시: 사진 단위와 종 과반
lab = np.zeros((11789, 313), dtype=bool)
with open(CUB / "attributes" / "image_attribute_labels.txt", encoding="utf-8") as f:
    for line in f:
        t = line.split(); lab[int(t[0]), int(t[1])] = t[2] == "1"
cls_all = np.zeros(11789, dtype=int)
with open(CUB / "image_class_labels.txt", encoding="utf-8") as f:
    for line in f:
        i, c = line.split(); cls_all[int(i)] = int(c) - 1
assert np.array_equal(cls_all[ids], sp)
prev = np.stack([lab[1:][cls_all[1:] == k].mean(0) for k in range(200)])      # 종별 속성 비율
img = lab[ids]                                                             # 사진 표시
len_lab = img | (prev[sp] >= 0.5)                                          # 관대: 사진 표시 또는 종 과반
F = np.zeros(n, dtype=bool)


def evaluate(expr, table):
    env = {"F": F, "c": lambda kw: np.array([kw in classes[s] for s in sp])}
    env.update({f"a{k}": table[:, k] for k in range(1, 313)})
    return np.asarray(eval(expr, {"__builtins__": {}}, env), dtype=bool)


rules = json.loads(RULES.read_text(encoding="utf-8"))["rules"]
cat, L, S = {}, {}, {}
for col, phrase, c, lenient, strict in rules:
    assert names[col] == phrase, (col, phrase, names[col])
    cat[col] = c; L[col] = evaluate(lenient, len_lab); S[col] = evaluate(strict, img)

flat_img = np.repeat(np.arange(n), 10); flat_col = top.ravel()
covered = np.isin(flat_col, list(cat))
slot_cat = np.array([cat.get(int(c), "-") for c in flat_col])
out = {"scope": "DESIGN_DRY_RUN_RULES_ARE_DRAFT", "n_images": int(n), "n_slots": int(len(flat_col)),
       "covered_slot_share": float(covered.mean()),
       "category_share_of_all_slots": {k: float((slot_cat == k).mean()) for k in ("OBJ", "KIND", "WHOLE", "PART", "NV", "U")}}

# 문구별 표
per = []
for col, phrase, c, _, _ in rules:
    d = (top == col).any(1)
    e = {"column": col, "phrase": phrase, "category": c, "displayed_images": int(d.sum())}
    if c in ("KIND", "WHOLE", "PART"):
        for tag, tr in (("lenient", L[col]), ("strict", S[col])):
            e[tag] = {"true_when_displayed": float(tr[d].mean()), "true_when_not_displayed": float(tr[~d].mean()),
                      "base_rate": float(tr.mean())}
    per.append(e)
out["per_phrase"] = per


# 칸 단위 참 비율과 두 기준선(같은 문구를 무작위 사진 / 같은 종의 다른 사진에 붙였을 때)
def slot_table(truth):
    actual = np.zeros(len(flat_col)); rnd = np.zeros(len(flat_col)); same = np.zeros(len(flat_col))
    for col in cat:
        m = flat_col == col
        if not m.any():
            continue
        tr = truth[col].astype(float)
        actual[m] = tr[flat_img[m]]
        rnd[m] = tr.mean()
        tot = np.bincount(sp, weights=tr, minlength=200); cnt = np.bincount(sp, minlength=200)
        i = flat_img[m]
        same[m] = (tot[sp[i]] - tr[i]) / np.maximum(cnt[sp[i]] - 1, 1)
    return actual, rnd, same


rng = np.random.default_rng(20261111)
boot_idx = [rng.integers(0, n, n) for _ in range(1000)]


def summarize(mask, vals):
    # 사진 단위 재표집: 사진별 (참 칸 합, 칸 수)를 다시 뽑아 비율을 구함
    num = np.bincount(flat_img[mask], weights=vals[mask], minlength=n); den = np.bincount(flat_img[mask], minlength=n)
    b = [num[i].sum() / max(den[i].sum(), 1) for i in boot_idx]
    return {"rate": float(num.sum() / max(den.sum(), 1)), "ci95": [float(np.quantile(b, .025)), float(np.quantile(b, .975))],
            "slots": int(den.sum())}


groups = {"judged_all(OBJ+KIND+WHOLE+PART)": np.isin(slot_cat, ["OBJ", "KIND", "WHOLE", "PART"]),
          "bird_related(KIND+WHOLE+PART)": np.isin(slot_cat, ["KIND", "WHOLE", "PART"]),
          "KIND": slot_cat == "KIND", "WHOLE": slot_cat == "WHOLE", "PART": slot_cat == "PART"}
res_tab = {}
for tag, truth in (("lenient", L), ("strict", S)):
    actual, rnd, same = slot_table(truth)
    res_tab[tag] = {g: {"actual": summarize(m, actual), "random_image_baseline": summarize(m, rnd),
                        "same_species_other_image_baseline": summarize(m, same),
                        "actual_minus_random_image": summarize(m, actual - rnd),
                        "actual_minus_same_species": summarize(m, actual - same)} for g, m in groups.items()}
out["slot_truth"] = res_tab

# 사진 단위: 판정된 칸 중 관대 기준으로 참인 칸 수의 분포, 새가 아닌 대상이 하나라도 표시된 사진
actualL, _, _ = slot_table(L)
j = groups["judged_all(OBJ+KIND+WHOLE+PART)"]
per_img_true = np.bincount(flat_img[j], weights=actualL[j], minlength=n); per_img_n = np.bincount(flat_img[j], minlength=n)
out["per_image"] = {"judged_slots_median": float(np.median(per_img_n)),
                    "lenient_true_slots_median": float(np.median(per_img_true)),
                    "images_with_any_non_bird_object_phrase": float(np.mean(np.bincount(flat_img[slot_cat == "OBJ"], minlength=n) > 0)),
                    "images_with_majority_of_judged_slots_true_lenient": float(np.mean(per_img_true > per_img_n / 2))}
OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
p = {k: v for k, v in out.items() if k != "per_phrase"}
print(json.dumps(p, ensure_ascii=False, indent=1))
print("%-34s %5s  %s" % ("phrase", "n", "lenient disp/notdisp/base | strict disp/notdisp/base"))
for e in per:
    if "lenient" in e and e["displayed_images"] >= 240:
        l, s = e["lenient"], e["strict"]
        print("%-34s %5d  %.2f/%.2f/%.2f | %.2f/%.2f/%.2f" % (e["phrase"][:34], e["displayed_images"], l["true_when_displayed"],
              l["true_when_not_displayed"], l["base_rate"], s["true_when_displayed"], s["true_when_not_displayed"], s["base_rate"]))
