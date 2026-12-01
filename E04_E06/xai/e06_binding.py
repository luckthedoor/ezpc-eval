"""E06. 색이 어느 부위에 있는지 구별하는가?

순서 통제(e06_order.py)와 같은 이미지·부위 쌍에서 정답 설명(a red crown, black wings)과
같은 단어로 두 부위의 색만 맞바꾼 설명(a black crown, red wings)의 매칭 점수를 비교한다.
맞바꾼 색은 이미지의 다른 부위에 실제로 있으므로, 이 비교는 '색은 이미지에 있지만 부위가 틀린' 조건이다.

대조군 — 이미지 어디에도 표시되지 않은 색으로 바꾼 설명:
  ctrl1: 한 부위만 없는 색으로 (a green crown, black wings)
  ctrl2: 두 부위 모두 없는 색으로 (a green crown, blue wings)
정답 > 대조군 은 높은데 정답 > 맞바꿈 이 우연 수준이면, 색은 인식하지만 색-부위 결합은 반영하지 못한다는 뜻이다.
구절 순서 효과(E06 순서 통제)를 없애기 위해 두 순서 점수의 평균으로 판정한 값(avg)을 주 지표로 쓴다.
"""
import argparse
import csv
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cub_meta import load_cub, phrase
from e06_order import FORMATS, build_rows
from paths import add_path_args, out_root, resolve_paths
from stats import ImageBootstrap, diff, fmt_ci, mean_of

SPACES = ["clip", "phi", "A"]
VARIANTS = ["swap", "ctrl1", "ctrl2"]


def add_controls(rows, meta, seed):
    rng = random.Random(seed)
    for r in rows:
        absent = sorted(set(meta["all_colors"]) - meta["img_colors"].get(r["img"], set()))
        picks = rng.sample(absent, 2) if len(absent) >= 2 else [None, None]
        r["x1"], r["x2"] = picks


def texts_for(r, fmt):
    f = FORMATS[fmt]
    p1, c1, p2, c2 = r["p1"], r["c1"], r["p2"], r["c2"]
    claims = {"true": ((p1, c1), (p2, c2)), "swap": ((p1, c2), (p2, c1))}
    if r["x1"] is not None:
        claims["ctrl1"] = ((p1, r["x1"]), (p2, c2))
        claims["ctrl2"] = ((p1, r["x1"]), (p2, r["x2"]))
    out = {}
    for k, (a, b) in claims.items():
        a, b = phrase(*a), phrase(*b)
        out[f"{k}_AB"], out[f"{k}_BA"] = f(a, b), f(b, a)
    return out


@torch.no_grad()
def main(args):
    sys.path.insert(0, args.ezpc_code)
    from utils import _encode_text
    from backbone import load_rn50
    device = args.device
    cub_dir = args.cub_root
    emb_dir = args.emb_dir
    os.makedirs(args.out, exist_ok=True)

    meta = load_cub(cub_dir)
    img_embs = F.normalize(torch.load(f"{emb_dir}/RN50_test_embeddings.pt", weights_only=True).float(), dim=1).to(device)
    test_labels = torch.load(f"{emb_dir}/test_ids.pt", weights_only=True).tolist()
    assert test_labels == [meta["label"][i] for i in meta["test_img_ids"]], "label order mismatch"
    seen = set(torch.load(f"{emb_dir}/splits/class_split.pt", weights_only=True)["seen_classes"])
    A = torch.load(args.ckpt, map_location=device, weights_only=True).float()
    Phi = torch.load(f"{emb_dir}/RN50_concept_matrix.pt", weights_only=True).float().to(device).T
    proj = {"clip": None, "phi": Phi, "A": A}

    rows = build_rows(meta, seen, args.max_pairs, args.seed)  # 순서 통제(e06_order.py)와 같은 쌍
    add_controls(rows, meta, args.seed)
    has_ctrl = np.array([r["x1"] is not None for r in rows])
    print(f"rows={len(rows)} with_controls={has_ctrl.sum()} colors={meta['all_colors']}")

    model, _, tokenizer = load_rn50(device)
    img_idx = torch.tensor([r["row"] for r in rows], device=device)
    cols = {}
    for fmt in FORMATS:
        tset = [texts_for(r, fmt) for r in rows]
        uniq = sorted({t for d in tset for t in d.values()})
        tid = {t: i for i, t in enumerate(uniq)}
        T = _encode_text(model, [args.template.format(t) for t in uniq], "RN50", tokenizer, device)
        print(f"[{fmt}] unique texts={len(uniq)} example: {tset[0]}")
        keys = sorted({k for d in tset for k in d})
        for space, M in proj.items():
            V = img_embs if M is None else img_embs @ M
            TT = T if M is None else T @ M
            s = {}
            for k in keys:
                ids = torch.tensor([tid.get(d.get(k), 0) for d in tset], device=device)
                v = (V[img_idx] * TT[ids]).sum(1).cpu().numpy()
                v[[k not in d for d in tset]] = np.nan
                s[k] = v
            true_avg = (s["true_AB"] + s["true_BA"]) / 2
            for var in VARIANTS:
                cols[f"{fmt}_{space}_{var}_AB"] = (s["true_AB"] > s[f"{var}_AB"]).astype(float)
                cols[f"{fmt}_{space}_{var}_avg"] = (true_avg > (s[f"{var}_AB"] + s[f"{var}_BA"]) / 2).astype(float)

    img = np.array([r["img"] for r in rows])
    seen_m = np.array([r["seen"] for r in rows], dtype=bool)
    bs = ImageBootstrap(img, n_boot=args.n_boot, seed=0)
    out = {"n_rows": len(rows), "n_rows_ctrl": int(has_ctrl.sum()), "ci": {}, "diff": {}, "part_pairs": []}

    print("\n== 정답 설명이 더 높은 점수를 받은 비율 (95% CI, 이미지 단위 bootstrap) ==")
    for fmt in FORMATS:
        for var in VARIANTS:
            base = has_ctrl if var != "swap" else np.ones(len(rows), bool)
            for how in ("avg", "AB"):
                for space in SPACES:
                    x = cols[f"{fmt}_{space}_{var}_{how}"]
                    for sp, m in (("all", base), ("seen", base & seen_m), ("unseen", base & ~seen_m)):
                        out["ci"][f"{fmt}/{space}/{var}_{how}/{sp}"] = bs.ci(mean_of(x), m)
                    a = out["ci"][f"{fmt}/{space}/{var}_{how}/all"]
                    u = out["ci"][f"{fmt}/{space}/{var}_{how}/unseen"]
                    print(f"  {fmt:4s} {var:5s}_{how:3s} {space:4s} all={fmt_ci(a)} seen={out['ci'][f'{fmt}/{space}/{var}_{how}/seen'][0]:.3f} unseen={u[0]:.3f}")
                for a_, b_ in (("A", "clip"), ("phi", "clip")):
                    t = bs.ci(diff(mean_of(cols[f"{fmt}_{a_}_{var}_{how}"]), mean_of(cols[f"{fmt}_{b_}_{var}_{how}"])), base)
                    out["diff"][f"{fmt}/{var}_{how}/{a_}-{b_}"] = t
                    print(f"  {fmt:4s} {var:5s}_{how:3s} {a_}-{b_:4s}  {fmt_ci(t)}{'  *' if t[1] > 0 or t[2] < 0 else ''}")

    # 부위 쌍별 (기본 형식, 순서 평균 판정)
    print("\n== part pairs (list, avg) ==")
    pair = np.array([f"{r['p1']}+{r['p2']}" for r in rows])
    for name in sorted(set(pair)):
        m = (pair == name) & has_ctrl
        if m.sum() < args.min_n:
            continue
        rec = {"pair": name, "n": int(m.sum())}
        for space in SPACES:
            for var in VARIANTS:
                rec[f"{space}_{var}"] = float(cols[f"list_{space}_{var}_avg"][m].mean())
        out["part_pairs"].append(rec)
    out["part_pairs"].sort(key=lambda r: -r["A_swap"])
    print(f"  {'pair':22s} {'n':>5s} {'clip_swap':>9s} {'A_swap':>7s} {'clip_ctrl2':>10s} {'A_ctrl2':>8s}")
    for r in out["part_pairs"]:
        print(f"  {r['pair']:22s} {r['n']:5d} {r['clip_swap']:9.3f} {r['A_swap']:7.3f} {r['clip_ctrl2']:10.3f} {r['A_ctrl2']:8.3f}")

    with open(os.path.join(args.out, f"summary{args.tag}.json"), "w") as f:
        json.dump(out, f, indent=1)
    base_keys = ["row", "img", "cls", "seen", "p1", "c1", "p2", "c2", "x1", "x2"]
    with open(os.path.join(args.out, f"rows{args.tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(base_keys + list(cols))
        for i, r in enumerate(rows):
            w.writerow([r[k] for k in base_keys] + [cols[k][i] for k in cols])
    print(f"saved to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="E06 part-color sentence discrimination (true vs swapped / absent-color foils)")
    add_path_args(p)
    p.add_argument("--out", default=os.path.join(out_root(), "e06"), help="결과 폴더 (기본값 $OUT_DIR/e06)")
    p.add_argument("--max_pairs", type=int, default=10)
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--min_n", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--template", default="a photo of {}", help="EZPC 기본은 'a photo of {}'")
    p.add_argument("--tag", default="", help="출력 파일 이름 접미사")
    p.add_argument("--device", default="cuda")
    main(resolve_paths(p, p.parse_args()))
