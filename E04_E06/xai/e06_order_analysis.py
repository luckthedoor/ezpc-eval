"""E06 순서 통제 후속 분석: (1) 이미지 단위 bootstrap 95% CI와 공간 간 차이, (2) 부위 쌍별 순서 효과.
입력: e06_order.py 가 저장한 rows.csv
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import out_root
from stats import ImageBootstrap, diff, fmt_ci, mean_of, median_of

FMTS = ["list", "bird"]
SPACES = ["clip", "phi", "A"]
# (지표, 요약 방식)
METRICS = [("z_order", "mean"), ("z_order", "median"), ("pct_shift", "mean"),
           ("ratio_order_swap", "median"), ("verdict_flip", "mean"), ("top10_overlap", "mean"),
           ("z_the", "mean"), ("z_the", "median"), ("z_conj", "mean"), ("z_conj", "median"), ("flip_the", "mean")]
# 순서 효과 vs 의미가 같은 비순서 변형 (같은 공간 안에서 짝지어 비교)
BASELINES = [("z_order", "z_the", "mean"), ("z_order", "z_conj", "mean"), ("z_order", "z_the", "median"),
             ("z_order", "z_conj", "median"), ("verdict_flip", "flip_the", "mean")]


def load(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    cols = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    for k in cols:
        if k not in ("p1", "c1", "p2", "c2"):
            cols[k] = cols[k].astype(float)
    return cols


def stat_fn(cols, fmt, space, metric, how):
    key = f"{fmt}_{space}_{metric}"
    if key not in cols:
        return None
    return (mean_of if how == "mean" else median_of)(cols[key])


def main(args):
    cols = load(os.path.join(args.res, "rows.csv"))
    bs = ImageBootstrap(cols["img"].astype(int), n_boot=args.n_boot, seed=0)
    seen = cols["seen"].astype(bool)
    splits = {"all": None, "seen": seen, "unseen": ~seen}
    out = {"ci": {}, "diff": {}, "part_pairs": []}

    # (1) CI
    print("== (1) bootstrap 95% CI (image-level) ==")
    for fmt in FMTS:
        for metric, how in METRICS:
            for space in SPACES:
                fn = stat_fn(cols, fmt, space, metric, how)
                if fn is None:
                    continue
                for sp, mask in splits.items():
                    t = bs.ci(fn, mask)
                    out["ci"][f"{fmt}/{space}/{metric}_{how}/{sp}"] = t
                print(f"  {fmt:4s} {metric}_{how:6s} {space:4s} all={fmt_ci(out['ci'][f'{fmt}/{space}/{metric}_{how}/all'])}")
            # 공간 간 차이 (같은 bootstrap 표본으로 짝지어 계산)
            for a, b in (("A", "clip"), ("phi", "clip"), ("A", "phi")):
                fa, fb = stat_fn(cols, fmt, a, metric, how), stat_fn(cols, fmt, b, metric, how)
                if fa is None or fb is None:
                    continue
                t = bs.ci(diff(fa, fb))
                out["diff"][f"{fmt}/{metric}_{how}/{a}-{b}"] = t
                print(f"  {fmt:4s} {metric}_{how:6s} {a}-{b:4s}    {fmt_ci(t)}{'  *' if t[1] > 0 or t[2] < 0 else ''}")

    print("\n== (1b) order effect - neutral rewording (paired, same space) ==")
    out["baseline"] = {}
    for fmt in FMTS:
        for a, b, how in BASELINES:
            for space in SPACES:
                fa, fb = stat_fn(cols, fmt, space, a, how), stat_fn(cols, fmt, space, b, how)
                if fa is None or fb is None:
                    continue
                t = bs.ci(diff(fa, fb))
                out["baseline"][f"{fmt}/{space}/{a}-{b}_{how}"] = t
                print(f"  {fmt:4s} {space:4s} {a}-{b}_{how:6s} {fmt_ci(t)}{'  *' if t[1] > 0 or t[2] < 0 else ''}")

    # (2) 부위 쌍별 — 기본 형식(list), CI는 쌍마다 따로 bootstrap 하기엔 비싸므로 점추정 + 표본 수
    print("\n== (2) part pairs (list format, n >= %d) ==" % args.min_n)
    pair = np.array([f"{a}+{b}" for a, b in zip(cols["p1"], cols["p2"])])
    for name in sorted(set(pair)):
        m = pair == name
        if m.sum() < args.min_n:
            continue
        rec = {"pair": name, "n": int(m.sum()), "n_img": int(len(set(cols["img"][m])))}
        for space in SPACES:
            rec[f"{space}_z_mean"] = float(cols[f"list_{space}_z_order"][m].mean())
            rec[f"{space}_ratio_median"] = float(np.median(cols[f"list_{space}_ratio_order_swap"][m]))
            rec[f"{space}_flip"] = float(cols[f"list_{space}_verdict_flip"][m].mean())
        rec["A-clip_z_mean"] = rec["A_z_mean"] - rec["clip_z_mean"]
        out["part_pairs"].append(rec)
    out["part_pairs"].sort(key=lambda r: -r["A_z_mean"])
    hdr = f"  {'pair':22s} {'n':>5s} {'clip_z':>7s} {'A_z':>7s} {'A-clip':>7s} {'clip_ratio':>10s} {'A_ratio':>8s} {'clip_flip':>9s} {'A_flip':>7s}"
    print(hdr)
    for r in out["part_pairs"]:
        print(f"  {r['pair']:22s} {r['n']:5d} {r['clip_z_mean']:7.3f} {r['A_z_mean']:7.3f} {r['A-clip_z_mean']:+7.3f} "
              f"{r['clip_ratio_median']:10.3f} {r['A_ratio_median']:8.3f} {r['clip_flip']:9.3f} {r['A_flip']:7.3f}")

    with open(os.path.join(args.res, "analysis.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(args.res, "part_pairs.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out["part_pairs"][0].keys()))
        w.writeheader()
        w.writerows(out["part_pairs"])
    print(f"saved to {args.res}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="E06 phrase-order control: bootstrap CIs and per part-pair analysis")
    p.add_argument("--res", default=os.path.join(out_root(), "e06_order"),
                   help="e06_order.py 결과 폴더 (기본값 $OUT_DIR/e06_order)")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--min_n", type=int, default=200)
    main(p.parse_args())
