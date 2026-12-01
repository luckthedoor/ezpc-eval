"""E05 단계 2. 부위 가림 반응 분석 (CPU).

e05_extract.py가 저장한 특징을 읽어 주 통계량과 보조 통계량을 계산함.
주 통계량: 평균색 채움에서 '선택성의 양성-음성 차'. 두 수준으로 계산함.
  across_species  종 구분 없이 비교(종 단위 군집 재표집). 종 수준 단서도 A에 유리하게 작용하는 관대한 검사.
  within_species  같은 종 안에서 비교(속성 평균, 종 단위 재표집). 종 차이를 제거한 엄격한 검사.
  감소 = (원본 점수 - 가린 점수) / 문구별 표준편차
  선택성 = 대상 부위 감소 - 대상 원과 겹치지 않는 다른 부위의 평균 감소
판정 순서: 비교 분류기(양성 대조)의 구간 하한이 0보다 클 때만 A와 Phi를 해석함.

실행: python -I e05_analyze.py --emb-dir <추출 폴더> --out <출력 json> [--assets-dir D] [--cub-root D] [--eval-dir D] [--features F] [--config-dir D]
      경로 인수를 생략하면 환경 변수 EZPC_ASSETS, CUB_ROOT, E01_OUTPUT_DIR, E01_FEATURES, EZPC_CONFIG_DIR를 읽음.
      (소규모 시험처럼 종별 표본이 부족하면 --pooled 로 across_species만 계산)
"""
import argparse
import csv
import json
import os
import sys as _sys
_sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(description="E05: part-occlusion selectivity analysis")
ap.add_argument("--assets-dir", default=os.environ.get("EZPC_ASSETS"),
                help="EZPC assets: best_A.pth, RN50_concept_matrix.pt, RN50_classname_embs.pt (default: $EZPC_ASSETS)")
ap.add_argument("--cub-root", default=os.environ.get("CUB_ROOT"), help="CUB_200_2011 folder (default: $CUB_ROOT)")
ap.add_argument("--eval-dir", default=os.environ.get("E01_OUTPUT_DIR"),
                help="E01_E02_E07 evaluate output with image_results.npz, probe_training.json (default: $E01_OUTPUT_DIR)")
ap.add_argument("--features", default=os.environ.get("E01_FEATURES"),
                help="RN50 feature cache features.npz (default: $E01_FEATURES, else <eval-dir>/features.npz)")
ap.add_argument("--config-dir", default=os.environ.get("EZPC_CONFIG_DIR", str(ROOT / "E01_E02_E07" / "config")),
                help="folder with study.json, concepts.csv (default: $EZPC_CONFIG_DIR, else ../E01_E02_E07/config)")
ap.add_argument("--emb-dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--pooled", action="store_true"); ap.add_argument("--min-per-side", type=int, default=5)
ap.add_argument("--min-species", type=int, default=5); ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
for k in ("assets_dir", "cub_root", "eval_dir"):
    if not getattr(a, k):
        ap.error(f"--{k.replace('_', '-')} (or its environment variable) is required")
E = Path(a.emb_dir)
CUB = Path(a.cub_root)
ASSETS = Path(a.assets_dir)
EV = Path(a.eval_dir)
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
T = torch.load(ASSETS / "RN50_classname_embs.pt", map_location="cpu", weights_only=True).double().numpy()
cols = [int(c) for c in res["columns"]]; NC = len(cols)
aid_of = [int(concepts[c]["attribute_id"]) for c in cols]
test_ids = res["image_ids"]; rrow = {int(i): k for k, i in enumerate(test_ids)}
emb_all = np.zeros((11789, 1024), dtype=np.float32); emb_all[feat["image_ids"]] = feat["embeddings"]
lab = np.zeros((11789, 313), dtype=np.int8)
with open(CUB / "attributes" / "image_attribute_labels.txt", encoding="utf-8") as f:
    for line in f:
        t = line.split(); lab[int(t[0]), int(t[1])] = int(t[2])
out = {"scope": "E05_PART_OCCLUSION", "pooled": bool(a.pooled), "types": TYPES}

# ---- 비교 분류기: 기록된 학습 ID와 C로 다시 학습하고 저장 점수와 대조 ----
W, B, diff = {}, {}, []
for p in probes:
    if not p["status"].startswith("fit"):
        continue
    aid = p["attribute_id"]; ids = np.array(p["training_image_ids"])
    m = make_pipeline(StandardScaler(), LogisticRegression(C=float(p["chosen_C"]), solver="liblinear",
                      max_iter=study["probe"]["max_iter"], class_weight=study["probe"]["class_weight"],
                      random_state=study["seed"] + aid))
    m.fit(emb_all[ids], lab[ids, aid]); sc, lr = m.steps[0][1], m.steps[1][1]
    W[aid] = (lr.coef_[0] / sc.scale_).astype(np.float64)
    B[aid] = float(lr.intercept_[0] - np.sum(lr.coef_[0] * sc.mean_ / sc.scale_))
Wm = np.stack([W[x] for x in aid_of]); Bm = np.array([B[x] for x in aid_of])
Vt = emb_all[test_ids].astype(np.float64)
diff = float(np.max(np.abs(Vt @ Wm.T + Bm - res["image_scores_linear_probe"])))
out["probe_retrain_max_abs_diff"] = diff
if diff > 0.01:
    raise SystemExit(f"분류기 재학습이 저장 점수와 다름: {diff}")


def score(v):
    ca = v @ A; cp = v @ Phi
    return {"A": (ca - ca.mean(1, keepdims=True))[:, cols], "Phi": (cp - cp.mean(1, keepdims=True))[:, cols],
            "probe": v @ Wm.T + Bm}, ca


base, _ = score(Vt)
sd = {m: base[m].std(0) for m in base}
METHODS = ["probe", "A", "Phi"]

# ---- 추출 결과 읽기 ----
chunks = sorted(E.glob("chunk_*.npz"))
ids, embs, cents, rads, gates = [], [], [], [], []
for c in chunks:
    z = np.load(c)
    ids += [int(x) for x in z["image_ids"]]; embs.append(z["embeddings"]); cents.append(z["centers"])
    rads.append(z["radius"]); gates.append(z["gate_cos"])
embs = np.concatenate(embs); cents = np.concatenate(cents); rads = np.concatenate(rads); gates = np.concatenate(gates)
n = len(ids)
out["n_images"] = n; out["gate_cos_min"] = float(gates.min())
sp = np.array([int(res["species"][rrow[i]]) for i in ids])

# ---- 사진별 선택성 ----
sel = {t: {m: np.full((n, NC), np.nan) for m in METHODS} for t in TYPES}
tdrop = {t: {m: np.full((n, NC), np.nan) for m in METHODS} for t in TYPES}
ypos = np.zeros((n, NC), dtype=bool); elig = np.zeros((n, NC), dtype=bool)
dec = {t: [] for t in TYPES}          # 판단 대응: (dCLIP, dFull, dShown, dOracle)
ck = T @ A
for k, i in enumerate(ids):
    v = embs[k].astype(np.float64)
    vis = ~np.isnan(cents[k, :, :, 0])                      # group x instance
    gv = vis.any(1) & ~np.isnan(v[1:1 + NG, 0])
    S, ca = score(np.nan_to_num(v))
    kr = rrow[i]; elig[k] = res["eligible"][kr]; ypos[k] = res["attribute_labels"][kr].astype(bool)
    # 판단 대응용 고정 대상: 원본의 EZPC 예측 종, 원본에서 고른 표시 10개와 같은 개수 대조
    y = int((ca[0] @ ck.T).argmax()); w = T[y] - T.mean(0); aw = A.T @ w
    shown = np.argsort(-(ca[0] * ck[y]), kind="stable")[:10]
    oracle = np.argsort(-(ca[0] * aw), kind="stable")[:10]
    s_clip = np.nan_to_num(v) @ w; s_full = ca @ aw
    s_show = ca[:, shown] @ aw[shown]; s_orac = ca[:, oracle] @ aw[oracle]
    for ti, t in enumerate(TYPES):
        for g in np.flatnonzero(gv):
            c = 1 + ti * NG + g
            dec[t].append((s_clip[0] - s_clip[c], s_full[0] - s_full[c], s_show[0] - s_show[c], s_orac[0] - s_orac[c]))
    for ci, col in enumerate(cols):
        if not elig[k, ci]:
            continue
        pids = {int(x) for x in concepts[col]["part_ids"].split("|")}
        tg = [g for g in np.flatnonzero(gv) if set(GROUPS[GN[g]]) & pids]
        if not tg:
            continue
        tp = np.concatenate([cents[k, g][vis[g]] for g in tg])
        ctrl = [g for g in np.flatnonzero(gv) if g not in tg and
                np.min(np.linalg.norm(cents[k, g][vis[g]][:, None] - tp[None], axis=2)) >= 2 * rads[k]]
        if not ctrl:
            continue
        for ti, t in enumerate(TYPES):
            for m in METHODS:
                d = (S[m][0, ci] - S[m][1 + ti * NG:1 + (ti + 1) * NG, ci]) / sd[m][ci]
                tdrop[t][m][k, ci] = d[tg].mean(); sel[t][m][k, ci] = d[tg].mean() - d[ctrl].mean()
valid = ~np.isnan(sel[TYPES[0]]["A"])
out["n_pairs"] = {"present": int((valid & ypos).sum()), "absent": int((valid & ~ypos).sum())}
rng = np.random.default_rng(20261111)
attrs = sorted(set(aid_of))


def stratified(x, species_filter=None):
    """문구 x 종 층별 (양성 평균 - 음성 평균). 양쪽 min-per-side장 이상인 층만 사용."""
    d = np.full((NC, 200), np.nan)
    for ci in range(NC):
        ok = ~np.isnan(x[:, ci])
        for s in np.unique(sp[ok]):
            if species_filter is not None and s not in species_filter:
                continue
            p = ok & (sp == s) & ypos[:, ci]; q = ok & (sp == s) & ~ypos[:, ci]
            if p.sum() >= a.min_per_side and q.sum() >= a.min_per_side:
                d[ci, s] = x[p, ci].mean() - x[q, ci].mean()
    keep = (~np.isnan(d)).sum(1) >= a.min_species
    d[~keep] = np.nan
    return d


def overall(d, weights=None):
    """종 평균 -> 같은 속성의 문구 평균 -> 속성 평균."""
    wts = np.ones(200) if weights is None else weights
    num = np.nansum(d * wts, axis=1); den = ((~np.isnan(d)) * wts).sum(1)
    col = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    att = [np.nanmean(col[[ci for ci in range(NC) if aid_of[ci] == x]]) if
           np.any(~np.isnan(col[[ci for ci in range(NC) if aid_of[ci] == x]])) else np.nan for x in attrs]
    return float(np.nanmean(att)) if np.any(~np.isnan(att)) else float("nan"), att


def strat_stat(x, species_filter=None):
    d = stratified(x, species_filter)
    est, att = overall(d)
    used = np.flatnonzero((~np.isnan(d)).any(0))
    b = []
    for _ in range(a.boot):
        wts = np.bincount(rng.choice(used, len(used)), minlength=200).astype(float)
        b.append(overall(d, wts)[0])
    return {"estimate": est, "ci95": [float(np.nanquantile(b, .025)), float(np.nanquantile(b, .975))],
            "n_attributes": int(np.sum(~np.isnan(att))), "n_species": int(len(used)),
            "n_strata": int((~np.isnan(d)).sum())}, att


def pooled_stat(x):
    """종 구분 없는 비교: 사진별로 문구를 평균한 뒤 사진 평균의 양성-음성 차. 종 단위(군집) 재표집."""
    pm = ypos & ~np.isnan(x); qm = ~ypos & ~np.isnan(x)
    pv = np.array([np.mean(x[k][pm[k]]) if pm[k].any() else np.nan for k in range(n)])
    qv = np.array([np.mean(x[k][qm[k]]) if qm[k].any() else np.nan for k in range(n)])
    est = np.nanmean(pv) - np.nanmean(qv)
    groups = [np.flatnonzero(sp == s) for s in np.unique(sp)]
    b = []
    for _ in range(a.boot):
        idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        b.append(np.nanmean(pv[idx]) - np.nanmean(qv[idx]))
    return {"estimate": float(est), "ci95": [float(np.nanquantile(b, .025)), float(np.nanquantile(b, .975))],
            "n_images_present": int(np.sum(~np.isnan(pv))), "n_images_absent": int(np.sum(~np.isnan(qv)))}


main = {}
per_attr = {}
seen = set(int(s) for s in res["seen_species"])
for t in TYPES:
    main[t] = {}
    for m in METHODS:
        e = {"across_species": {"selectivity_present_minus_absent": pooled_stat(sel[t][m]),
                                "target_drop_present_minus_absent": pooled_stat(tdrop[t][m])}}
        if not a.pooled:
            s1, att = strat_stat(sel[t][m]); s2, _ = strat_stat(tdrop[t][m])
            e["within_species"] = {"selectivity_present_minus_absent": s1, "target_drop_present_minus_absent": s2}
            per_attr.setdefault(t, {})[m] = {str(x): (None if np.isnan(v) else float(v)) for x, v in zip(attrs, att)}
            if t == TYPES[0]:
                e["within_species"]["seen_species_only"] = strat_stat(sel[t][m], seen)[0]
                e["within_species"]["unseen_species_only"] = strat_stat(sel[t][m], set(range(200)) - seen)[0]
        # 참고: 양성 사진에서의 선택성 자체(부위별 영향 크기 차이가 섞임)
        v = sel[t][m][valid & ypos]; e["present_selectivity_mean_descriptive"] = float(np.mean(v)) if len(v) else None
        main[t][m] = e
out["main"] = main; out["per_attribute_within_species"] = per_attr
gate = {}
for level in (["across_species"] if a.pooled else ["across_species", "within_species"]):
    ci = main[TYPES[0]]["probe"][level]["selectivity_present_minus_absent"]["ci95"]
    gate[level] = {"statistic": f"{TYPES[0]} / probe / {level} / selectivity_present_minus_absent", "passed": bool(ci[0] > 0)}
gate["rule"] = "비교 분류기의 95% 구간 하한이 0보다 큰 수준에서만 A와 Phi를 해석함"
out["gate"] = gate

# ---- 보조: 같은 가림에서 판단 변화의 대응 ----
dc = {}
for t in TYPES:
    d = np.array(dec[t])
    if len(d) < 3:
        continue
    dc[t] = {"n_perturbations": int(len(d)),
             "corr_clip_vs_ezpc_full": float(np.corrcoef(d[:, 0], d[:, 1])[0, 1]),
             "corr_clip_vs_displayed10": float(np.corrcoef(d[:, 0], d[:, 2])[0, 1]),
             "corr_clip_vs_best10_by_centered_contribution": float(np.corrcoef(d[:, 0], d[:, 3])[0, 1]),
             "sign_agreement_clip_vs_displayed10": float(np.mean(np.sign(d[:, 0]) == np.sign(d[:, 2]))),
             "sign_agreement_clip_vs_ezpc_full": float(np.mean(np.sign(d[:, 0]) == np.sign(d[:, 1])))}
out["decision_correspondence"] = dc
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: v for k, v in out.items() if k != "per_attribute_within_species"}, ensure_ascii=False, indent=1))
