"""E05 판정 계산: 분류기·A·Phi를 같은 재표집으로 묶어 A/분류기 반응 비율과 판정을 냄.

e05_analyze.py의 선택성 계산을 그대로 따르고(같은 식), 재표집만 방법 간에 짝지어 비율 구간을 구함.
판정 기준은 --rule 파일(e05_decision_rule.json)에서 읽음. e05_analyze.py는 수정하지 않음.
실행: python -I e05_decision.py --emb-dir <추출 폴더> --rule <규칙 json> --out <출력 json>
      [--exclude-ids <ID 파일>]  (70장 시험 사진 제외 결과용) [--assets-dir D] [--cub-root D] [--eval-dir D] [--features F] [--config-dir D]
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
ap = argparse.ArgumentParser(description="E05: pre-registered decision with paired resampling")
ap.add_argument("--assets-dir", default=os.environ.get("EZPC_ASSETS"),
                help="EZPC assets: best_A.pth, RN50_concept_matrix.pt (default: $EZPC_ASSETS)")
ap.add_argument("--cub-root", default=os.environ.get("CUB_ROOT"), help="CUB_200_2011 folder (default: $CUB_ROOT)")
ap.add_argument("--eval-dir", default=os.environ.get("E01_OUTPUT_DIR"),
                help="E01_E02_E07 evaluate output with image_results.npz, probe_training.json (default: $E01_OUTPUT_DIR)")
ap.add_argument("--features", default=os.environ.get("E01_FEATURES"),
                help="RN50 feature cache features.npz (default: $E01_FEATURES, else <eval-dir>/features.npz)")
ap.add_argument("--config-dir", default=os.environ.get("EZPC_CONFIG_DIR", str(ROOT / "E01_E02_E07" / "config")),
                help="folder with study.json, concepts.csv (default: $EZPC_CONFIG_DIR, else ../E01_E02_E07/config)")
ap.add_argument("--emb-dir", required=True)
ap.add_argument("--rule", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--exclude-ids", default=None); ap.add_argument("--pooled", action="store_true")
a = ap.parse_args()
for k in ("assets_dir", "cub_root", "eval_dir"):
    if not getattr(a, k):
        ap.error(f"--{k.replace('_', '-')} (or its environment variable) is required")
E = Path(a.emb_dir); RULE = json.loads(Path(a.rule).read_text(encoding="utf-8"))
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


base = score(Vt); sd = {m: base[m].std(0) for m in base}
M = ["probe", "A", "Phi"]
drop = {int(x) for x in Path(a.exclude_ids).read_text().split()} if a.exclude_ids else set()
ids, embs, cents, rads = [], [], [], []
for c in sorted(E.glob("chunk_*.npz")):
    z = np.load(c); keep = np.array([int(i) not in drop for i in z["image_ids"]])
    ids += [int(x) for x in z["image_ids"][keep]]; embs.append(z["embeddings"][keep]); cents.append(z["centers"][keep]); rads.append(z["radius"][keep])
embs = np.concatenate(embs); cents = np.concatenate(cents); rads = np.concatenate(rads); n = len(ids)
sp = np.array([int(res["species"][rrow[i]]) for i in ids])
sel = {t: {m: np.full((n, NC), np.nan) for m in M} for t in TYPES}
disc = {m: np.full((n, NC), np.nan) for m in M}           # 원본 점수(표준편차 단위): 판별력 정규화용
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
            disc[m][k, ci] = S[m][0, ci] / sd[m][ci]
            for ti, t in enumerate(TYPES):
                d = (S[m][0, ci] - S[m][1 + ti * NG:1 + (ti + 1) * NG, ci]) / sd[m][ci]
                sel[t][m][k, ci] = d[tg].mean() - d[ctrl].mean()
attrs = sorted(set(aid_of)); groups = [np.flatnonzero(sp == s) for s in np.unique(sp)]
rng = np.random.default_rng(RULE["bootstrap"]["seed"]); NB = RULE["bootstrap"]["repeats"]


def pooled_parts(x):
    pm = ypos & ~np.isnan(x); qm = ~ypos & ~np.isnan(x)
    pv = np.array([np.mean(x[k][pm[k]]) if pm[k].any() else np.nan for k in range(n)])
    qv = np.array([np.mean(x[k][qm[k]]) if qm[k].any() else np.nan for k in range(n)])
    return pv, qv


def strat_d(x):
    d = np.full((NC, 200), np.nan)
    for ci in range(NC):
        ok = ~np.isnan(x[:, ci])
        for s in np.unique(sp[ok]):
            p = ok & (sp == s) & ypos[:, ci]; q = ok & (sp == s) & ~ypos[:, ci]
            if p.sum() >= RULE["within_species"]["min_per_side"] and q.sum() >= RULE["within_species"]["min_per_side"]:
                d[ci, s] = x[p, ci].mean() - x[q, ci].mean()
    d[(~np.isnan(d)).sum(1) < RULE["within_species"]["min_species"]] = np.nan
    return d


def overall(d, w):
    num = np.nansum(d * w, axis=1); den = ((~np.isnan(d)) * w).sum(1)
    col = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
    att = [np.nanmean(col[[c for c in range(NC) if aid_of[c] == x]]) for x in attrs if np.any(~np.isnan(col[[c for c in range(NC) if aid_of[c] == x]]))]
    return float(np.mean(att)) if att else np.nan


def joint(level, xs):
    """xs: {이름: 사진×문구 배열}. 같은 재표집으로 모든 값을 계산해 반환."""
    if level == "across_species":
        parts = {k: pooled_parts(x) for k, x in xs.items()}
        est = {k: float(np.nanmean(p) - np.nanmean(q)) for k, (p, q) in parts.items()}
        reps = {k: [] for k in xs}
        for _ in range(NB):
            idx = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
            for k, (p, q) in parts.items():
                reps[k].append(np.nanmean(p[idx]) - np.nanmean(q[idx]))
    else:
        ds = {k: strat_d(x) for k, x in xs.items()}
        used = np.unique(np.concatenate([np.flatnonzero((~np.isnan(d)).any(0)) for d in ds.values()]))
        est = {k: overall(d, np.ones(200)) for k, d in ds.items()}
        reps = {k: [] for k in xs}
        for _ in range(NB):
            w = np.bincount(rng.choice(used, len(used)), minlength=200).astype(float)
            for k, d in ds.items():
                reps[k].append(overall(d, w))
    return est, {k: np.array(v, dtype=float) for k, v in reps.items()}


def ci(v):
    v = v[np.isfinite(v)]
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))] if len(v) else [None, None]


def decide(level, sp_probe, sp_A, ratio, nratio):
    r = RULE["decision"]
    if sp_probe["ci95"][0] is None or sp_probe["ci95"][0] <= 0:
        return "UNDECIDABLE_GATE_FAILED"
    if sp_A["ci95"][0] > 0:
        return "A_RESPONDS"
    if sp_A["ci95"][1] < 0:
        return "A_OPPOSITE_DIRECTION"
    thr = r["equivalence_ratio_upper"]; thr = thr[level] if isinstance(thr, dict) else thr
    if ratio["ci95"][1] is not None and ratio["ci95"][1] < thr:
        return "A_NO_RESPONSE_EQUIVALENT"
    return "INCONCLUSIVE"


out = {"rule_file": str(Path(a.rule).name), "rule_status": RULE.get("status"), "n_images": n, "excluded_ids": len(drop), "levels": {}}
levels = ["across_species"] if a.pooled else ["across_species", "within_species"]
for t in TYPES:
    for level in levels:
        xs = {f"sel_{m}": sel[t][m] for m in M}; xs.update({f"disc_{m}": disc[m] for m in M})
        est, reps = joint(level, xs)
        S_ = {m: {"estimate": est[f"sel_{m}"], "ci95": ci(reps[f"sel_{m}"])} for m in M}
        rr = reps["sel_A"] / reps["sel_probe"]; rr[reps["sel_probe"] <= 0] = np.nan
        dr = reps["disc_A"] / reps["disc_probe"]
        nr = rr / dr
        ratio = {"estimate": est["sel_A"] / est["sel_probe"] if est["sel_probe"] > 0 else None, "ci95": ci(rr),
                 "replicates_probe_nonpositive": int(np.sum(reps["sel_probe"] <= 0))}
        nratio = {"estimate": (est["sel_A"] / est["sel_probe"]) / (est["disc_A"] / est["disc_probe"]) if est["sel_probe"] > 0 else None,
                  "ci95": ci(nr)}
        disc_out = {m: {"estimate": est[f"disc_{m}"], "ci95": ci(reps[f"disc_{m}"])} for m in M}
        entry = {"selectivity_present_minus_absent": S_, "ratio_A_over_probe": ratio,
                 "ratio_normalized_by_discrimination": nratio, "discrimination_present_minus_absent": disc_out,
                 "phi_ratio_over_probe": {"estimate": est["sel_Phi"] / est["sel_probe"] if est["sel_probe"] > 0 else None,
                                          "ci95": ci(reps["sel_Phi"] / np.where(reps["sel_probe"] > 0, reps["sel_probe"], np.nan))}}
        if t == RULE["primary"]["occlusion"]:
            entry["decision"] = decide(level, S_["probe"], S_["A"], ratio, nratio)
        out["levels"].setdefault(t, {})[level] = entry
Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
