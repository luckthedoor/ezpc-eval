"""E05 결과 점검용 문구별 재분석(탐색, CPU). 저장된 추출 묶음만 읽음. 새 추론 없음.

e05_analyze.py / e05_decision.py의 선택성 정의는 그대로 두고, 아래를 추가로 계산함.
  A. across_pooled      원래 방식(사진별로 문구를 평균한 뒤 양성-음성). 기존 결과 재현 확인용.
  B. across_colstrat    문구별로 양성-음성 차를 구한 뒤 속성 평균. 문구 구성 차이(양성이 특정 문구에 몰림)를 제거.
  C. within_species     같은 종 안(기존과 같은 정의).
  D. foil               같은 사진·같은 부위·같은 양성/음성 구분에서, 점수만 '같은 부위 다른 색' 문구로 바꾼 선택성.
                        own - foil 이 0보다 크면 그 색 문구에 특이적인 반응.
  E. gap_removed        선택성 차 / 원본 점수 차. 속성 유무에 따른 점수 차 중 대상 부위 가림으로 (대조 부위보다 더) 사라진 비율.
  F. leave-one-attribute-out, 속성별 부호.
실행: python -I e05_reanalysis.py --emb-dir <추출 폴더> --out <json> [--min-col 20] [--min-per-side 5] [--min-species 5]
      [--assets-dir D] [--cub-root D] [--eval-dir D] [--features F] [--config-dir D]
      경로 인수를 생략하면 환경 변수 EZPC_ASSETS, CUB_ROOT, E01_OUTPUT_DIR, E01_FEATURES, EZPC_CONFIG_DIR를 읽음.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description="E05: per-phrase reanalysis (exploratory)")
ap.add_argument("--assets-dir", default=os.environ.get("EZPC_ASSETS"),
                help="EZPC assets: best_A.pth, RN50_concept_matrix.pt (default: $EZPC_ASSETS)")
ap.add_argument("--cub-root", default=os.environ.get("CUB_ROOT"), help="CUB_200_2011 folder (default: $CUB_ROOT)")
ap.add_argument("--eval-dir", default=os.environ.get("E01_OUTPUT_DIR"),
                help="E01_E02_E07 evaluate output with image_results.npz, probe_training.json (default: $E01_OUTPUT_DIR)")
ap.add_argument("--features", default=os.environ.get("E01_FEATURES"),
                help="RN50 feature cache features.npz (default: $E01_FEATURES, else <eval-dir>/features.npz)")
ap.add_argument("--config-dir", default=os.environ.get("EZPC_CONFIG_DIR", str(ROOT / "E01_E02_E07" / "config")),
                help="folder with study.json, concepts.csv (default: $EZPC_CONFIG_DIR, else ../E01_E02_E07/config)")
ap.add_argument("--emb-dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--min-col", type=int, default=20); ap.add_argument("--min-per-side", type=int, default=5)
ap.add_argument("--min-species", type=int, default=5); ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
for k in ("assets_dir", "cub_root", "eval_dir"):
    if not getattr(a, k):
        ap.error(f"--{k.replace('_', '-')} (or its environment variable) is required")
E = Path(a.emb_dir)
ASSETS = Path(a.assets_dir)
EV = Path(a.eval_dir)
CUB = Path(a.cub_root)
CFG = Path(a.config_dir)
cfg = json.loads((E / "config.json").read_text(encoding="utf-8"))
TYPES = cfg["types"]; GN = list(cfg["groups"]); GROUPS = cfg["groups"]; NG = len(GN)
feat = dict(np.load(Path(a.features) if a.features else EV / "features.npz"))
res = dict(np.load(EV / "image_results.npz"))
study = json.loads((CFG / "study.json").read_text(encoding="utf-8"))
probes = json.loads((EV / "probe_training.json").read_text(encoding="utf-8"))
concepts = {int(r["column"]): r for r in csv.DictReader(open(CFG / "concepts.csv", encoding="utf-8-sig"))}
A = torch.load(ASSETS / "best_A.pth", map_location="cpu", weights_only=True).double().numpy()
Phi = torch.load(ASSETS / "RN50_concept_matrix.pt", map_location="cpu", weights_only=True).double().numpy().T
cols = [int(c) for c in res["columns"]]; NC = len(cols); aid_of = [int(concepts[c]["attribute_id"]) for c in cols]
part_of = [concepts[c]["part_ids"] for c in cols]
foils = [[j for j in range(NC) if part_of[j] == part_of[ci] and aid_of[j] != aid_of[ci]] for ci in range(NC)]
test_ids = res["image_ids"]; rrow = {int(i): k for k, i in enumerate(test_ids)}
emb_all = np.zeros((11789, 1024), dtype=np.float32); emb_all[feat["image_ids"]] = feat["embeddings"]
lab = np.zeros((11789, 313), dtype=np.int8)
with open(CUB / "attributes" / "image_attribute_labels.txt", encoding="utf-8") as f:
    for line in f:
        t = line.split(); lab[int(t[0]), int(t[1])] = int(t[2])
W, B = {}, {}
for p in probes:
    if not p["status"].startswith("fit"):
        continue
    aid = p["attribute_id"]; tr = np.array(p["training_image_ids"])
    m = make_pipeline(StandardScaler(), LogisticRegression(C=float(p["chosen_C"]), solver="liblinear", max_iter=study["probe"]["max_iter"],
                                                           class_weight=study["probe"]["class_weight"], random_state=study["seed"] + aid))
    m.fit(emb_all[tr], lab[tr, aid]); sc, lr = m.steps[0][1], m.steps[1][1]
    W[aid] = lr.coef_[0] / sc.scale_; B[aid] = float(lr.intercept_[0] - np.sum(lr.coef_[0] * sc.mean_ / sc.scale_))
Wm = np.stack([W[x] for x in aid_of]); Bm = np.array([B[x] for x in aid_of])
Vt = emb_all[test_ids].astype(np.float64)
assert np.max(np.abs(Vt @ Wm.T + Bm - res["image_scores_linear_probe"])) < 0.01


def score(v):
    ca = v @ A; cp = v @ Phi
    return {"A": (ca - ca.mean(1, keepdims=True))[:, cols], "Phi": (cp - cp.mean(1, keepdims=True))[:, cols], "probe": v @ Wm.T + Bm}


base0 = score(Vt); sd = {m: base0[m].std(0) for m in base0}; mu = {m: base0[m].mean(0) for m in base0}
M = ["probe", "A", "Phi"]
ids, embs, cents, rads = [], [], [], []
for c in sorted(E.glob("chunk_*.npz")):
    z = np.load(c); ids += [int(x) for x in z["image_ids"]]; embs.append(z["embeddings"]); cents.append(z["centers"]); rads.append(z["radius"])
embs = np.concatenate(embs); cents = np.concatenate(cents); rads = np.concatenate(rads); n = len(ids)
sp = np.array([int(res["species"][rrow[i]]) for i in ids])
T0 = TYPES[0]; ti0 = 0
X = {k: {m: np.full((n, NC), np.nan) for m in M} for k in ("sel", "foil", "base", "sel_blur")}
ypos = np.zeros((n, NC), dtype=bool)
for k, i in enumerate(ids):
    v = embs[k].astype(np.float64); vis = ~np.isnan(cents[k, :, :, 0]); gv = vis.any(1) & ~np.isnan(v[1:1 + NG, 0])
    S = score(np.nan_to_num(v)); kr = rrow[i]; el = res["eligible"][kr]; ypos[k] = res["attribute_labels"][kr].astype(bool)
    for ci, col in enumerate(cols):
        if not el[ci]:
            continue
        pids = {int(x) for x in concepts[col]["part_ids"].split("|")}
        tg = [g for g in np.flatnonzero(gv) if set(GROUPS[GN[g]]) & pids]
        if not tg:
            continue
        tp = np.concatenate([cents[k, g][vis[g]] for g in tg])
        ctrl = [g for g in np.flatnonzero(gv) if g not in tg and np.min(np.linalg.norm(cents[k, g][vis[g]][:, None] - tp[None], axis=2)) >= 2 * rads[k]]
        if not ctrl:
            continue
        for m in M:
            D = (S[m][0] - S[m][1:1 + NG]) / sd[m]                    # 부위 x 문구, 평균색
            X["sel"][m][k, ci] = D[tg, ci].mean() - D[ctrl, ci].mean()
            X["base"][m][k, ci] = (S[m][0, ci] - mu[m][ci]) / sd[m][ci]
            if foils[ci]:
                X["foil"][m][k, ci] = np.mean([D[tg, j].mean() - D[ctrl, j].mean() for j in foils[ci]])
            if len(TYPES) > 1:
                Db = (S[m][0, ci] - S[m][1 + NG:1 + 2 * NG, ci]) / sd[m][ci]
                X["sel_blur"][m][k, ci] = Db[tg].mean() - Db[ctrl].mean()
for m in M:
    X.setdefault("own_minus_foil", {})[m] = X["sel"][m] - X["foil"][m]
attrs = sorted(set(aid_of)); species = np.unique(sp); rng = np.random.default_rng(20261112)
out = {"scope": "EXPLORATORY_AUDIT_REANALYSIS", "n_images": n, "types": TYPES,
       "n_pairs": {"present": int((~np.isnan(X["sel"]["A"]) & ypos).sum()), "absent": int((~np.isnan(X["sel"]["A"]) & ~ypos).sum())},
       "columns_with_foil": int(sum(bool(f) for f in foils))}


def attr_mean(col):
    att = [np.nanmean(col[[c for c in range(NC) if aid_of[c] == x]]) for x in attrs if np.any(~np.isnan(col[[c for c in range(NC) if aid_of[c] == x]]))]
    return float(np.mean(att)) if att else np.nan


# ---- 수준별 추정 함수: 종 가중치 w(길이 200)를 받아 전체 값을 돌려줌 ----
def make_pooled(x):
    pm = ypos & ~np.isnan(x); qm = ~ypos & ~np.isnan(x)
    pv = np.array([np.mean(x[k][pm[k]]) if pm[k].any() else np.nan for k in range(n)])
    qv = np.array([np.mean(x[k][qm[k]]) if qm[k].any() else np.nan for k in range(n)])
    sp_sum = lambda v: (np.bincount(sp[~np.isnan(v)], weights=v[~np.isnan(v)], minlength=200), np.bincount(sp[~np.isnan(v)], minlength=200))
    (ps, pn), (qs, qn) = sp_sum(pv), sp_sum(qv)
    return lambda w: float((w @ ps) / max(w @ pn, 1e-12) - (w @ qs) / max(w @ qn, 1e-12))


def make_colstrat(x):
    ok = ~np.isnan(x); xz = np.where(ok, x, 0.0)
    PS = np.zeros((200, NC)); PN = np.zeros((200, NC)); QS = np.zeros((200, NC)); QN = np.zeros((200, NC))
    np.add.at(PS, sp, xz * ypos); np.add.at(PN, sp, (ok & ypos).astype(float))
    np.add.at(QS, sp, xz * ~ypos); np.add.at(QN, sp, (ok & ~ypos).astype(float))
    use = (PN.sum(0) >= a.min_col) & (QN.sum(0) >= a.min_col)

    def f(w, percol=False):
        pn = w @ PN; qn = w @ QN
        col = np.where(use & (pn > 0) & (qn > 0), (w @ PS) / np.maximum(pn, 1e-12) - (w @ QS) / np.maximum(qn, 1e-12), np.nan)
        return col if percol else attr_mean(col)
    return f


def make_within(x):
    d = np.full((NC, 200), np.nan)
    for ci in range(NC):
        ok = ~np.isnan(x[:, ci])
        for s in np.unique(sp[ok]):
            p = ok & (sp == s) & ypos[:, ci]; q = ok & (sp == s) & ~ypos[:, ci]
            if p.sum() >= a.min_per_side and q.sum() >= a.min_per_side:
                d[ci, s] = x[p, ci].mean() - x[q, ci].mean()
    d[(~np.isnan(d)).sum(1) < a.min_species] = np.nan
    valid = ~np.isnan(d); dz = np.where(valid, d, 0.0)

    def f(w, percol=False):
        den = valid @ w
        col = np.where(den > 0, (dz @ w) / np.maximum(den, 1e-12), np.nan)
        return col if percol else attr_mean(col)
    f.n_strata = int(valid.sum())
    return f


LEVELS = {"across_pooled": make_pooled, "across_colstrat": make_colstrat, "within_species": make_within}
ones = np.zeros(200); ones[species] = 1.0
ws = [np.bincount(rng.choice(species, len(species)), minlength=200).astype(float) for _ in range(a.boot)]
ci = lambda v: [float(np.nanquantile(v, .025)), float(np.nanquantile(v, .975))]
res_out = {}
for level, mk in LEVELS.items():
    fn = {(k, m): mk(X[k][m]) for k in ("sel", "foil", "own_minus_foil", "base", "sel_blur") for m in M}
    est = {km: f(ones) for km, f in fn.items()}; rep = {km: np.array([f(w) for w in ws]) for km, f in fn.items()}
    e = {}
    for m in M:
        e[m] = {k: {"estimate": est[(k, m)], "ci95": ci(rep[(k, m)])} for k in ("sel", "foil", "own_minus_foil", "base", "sel_blur")}
        r = rep[("sel", m)] / rep[("base", m)]
        e[m]["gap_removed = sel/base"] = {"estimate": est[("sel", m)] / est[("base", m)], "ci95": ci(r)}
    e["ratio_A_over_probe_sel"] = {"estimate": est[("sel", "A")] / est[("sel", "probe")], "ci95": ci(rep[("sel", "A")] / rep[("sel", "probe")])}
    e["ratio_A_over_probe_own_minus_foil"] = {"estimate": est[("own_minus_foil", "A")] / est[("own_minus_foil", "probe")],
                                              "ci95": ci(rep[("own_minus_foil", "A")] / rep[("own_minus_foil", "probe")])}
    if level != "across_pooled":
        pc = {m: fn[("sel", m)](ones, percol=True) for m in M}
        per_attr = {}
        for x in attrs:
            cs = [c for c in range(NC) if aid_of[c] == x]
            if np.any(~np.isnan(pc["A"][cs])):
                per_attr[str(x)] = {m: float(np.nanmean(pc[m][cs])) for m in M}
        e["per_attribute_sel"] = per_attr
        vals = {m: np.array([v[m] for v in per_attr.values()]) for m in M}
        e["attribute_sign"] = {m: {"positive": int((vals[m] > 0).sum()), "n": int(len(vals[m]))} for m in M}
        e["leave_one_attribute_out_A"] = {"min": float(min((vals["A"].sum() - v) / (len(vals["A"]) - 1) for v in vals["A"])),
                                          "max": float(max((vals["A"].sum() - v) / (len(vals["A"]) - 1) for v in vals["A"]))}
        srt = np.sort(vals["A"])
        e["A_mean_without_top2_attributes"] = float(srt[:-2].mean()) if len(srt) > 2 else None
        e["A_median_attribute"] = float(np.median(vals["A"])); e["probe_median_attribute"] = float(np.median(vals["probe"]))
    if level == "within_species":
        e["n_strata"] = fn[("sel", "A")].n_strata
    res_out[level] = e
out["meanfill"] = res_out
# 문구 구성 진단: 문구별 양성 비율과 음성 사진의 평균 선택성(A)
ok = ~np.isnan(X["sel"]["A"])
out["composition"] = [{"column": cols[c], "concept": concepts[cols[c]]["concept"], "n_present": int((ok[:, c] & ypos[:, c]).sum()),
                       "n_absent": int((ok[:, c] & ~ypos[:, c]).sum()),
                       "A_sel_present": float(np.nanmean(np.where(ypos[:, c], X["sel"]["A"][:, c], np.nan))) if (ok[:, c] & ypos[:, c]).any() else None,
                       "A_sel_absent": float(np.nanmean(np.where(~ypos[:, c], X["sel"]["A"][:, c], np.nan))) if (ok[:, c] & ~ypos[:, c]).any() else None,
                       "probe_sel_present": float(np.nanmean(np.where(ypos[:, c], X["sel"]["probe"][:, c], np.nan))) if (ok[:, c] & ypos[:, c]).any() else None,
                       "probe_sel_absent": float(np.nanmean(np.where(~ypos[:, c], X["sel"]["probe"][:, c], np.nan))) if (ok[:, c] & ~ypos[:, c]).any() else None}
                      for c in range(NC)]
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
f3 = lambda x: "%+.3f [%+.3f,%+.3f]" % (x["estimate"], *x["ci95"])
print("n", n, out["n_pairs"])
for level, e in res_out.items():
    print("==", level, {k: v for k, v in e.items() if k in ("attribute_sign", "leave_one_attribute_out_A", "A_mean_without_top2_attributes", "A_median_attribute", "probe_median_attribute", "n_strata")})
    for m in M:
        print("  %-5s sel %s | foil %s | own-foil %s | base %s | gap_removed %s | blur %s" % (
            m, f3(e[m]["sel"]), f3(e[m]["foil"]), f3(e[m]["own_minus_foil"]), f3(e[m]["base"]), f3(e[m]["gap_removed = sel/base"]), f3(e[m]["sel_blur"])))
    print("  A/probe sel", f3(e["ratio_A_over_probe_sel"]), "| A/probe own-foil", f3(e["ratio_A_over_probe_own_minus_foil"]))
