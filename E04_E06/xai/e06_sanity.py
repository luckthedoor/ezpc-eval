"""E06 점검: A 공간이 '이미지에 없는 색'도 구별하지 못한 결과가 문장 구조 탓인지 확인.

S1 한 구절 색 인식   : "a red crown" vs "a <이미지에 없는 색> crown"
S2 한 구절 결합      : "a red crown" vs "a <같은 이미지 다른 부위의 색> crown"
S3 부위 없는 색      : "a red bird"  vs "a <이미지에 없는 색> bird"
S4 종 이름 (기준선)  : 정답 종 이름이 다른 199종보다 높은 비율 (A가 보존하도록 학습된 과제)
D  차이 벡터 보존    : ||P t1 - P t2|| / ||P t1||  — 투영 P 를 거치며 두 설명의 차이가 얼마나 남는가
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cub_meta import PARTS, load_cub, phrase
from paths import add_path_args, out_root, resolve_paths
from stats import ImageBootstrap, diff, fmt_ci, mean_of

SPACES = ["clip", "phi", "A"]


def color_phrase(color, noun="bird"):
    return f"{'an' if color[0] in 'aeiou' else 'a'} {color} {noun}"


@torch.no_grad()
def main(args):
    sys.path.insert(0, args.ezpc_code)
    from utils import get_text_embs
    from backbone import load_rn50
    device = args.device
    cub_dir = args.cub_root
    emb_dir = args.emb_dir
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(args.seed)

    meta = load_cub(cub_dir)
    V0 = F.normalize(torch.load(f"{emb_dir}/RN50_test_embeddings.pt", weights_only=True).float(), dim=1).to(device)
    labels = torch.load(f"{emb_dir}/test_ids.pt", weights_only=True).to(device)
    assert labels.tolist() == [meta["label"][i] for i in meta["test_img_ids"]]
    A = torch.load(args.ckpt, map_location=device, weights_only=True).float()
    Phi = torch.load(f"{emb_dir}/RN50_concept_matrix.pt", weights_only=True).float().to(device).T
    proj = {"clip": None, "phi": Phi, "A": A}
    all_colors = meta["all_colors"]

    # 비교 쌍 만들기: (row, 정답 문구, 대안 문구, 과제)
    pairs = []
    for row, img in enumerate(meta["test_img_ids"]):
        pc = meta["part_color"][img]
        absent = sorted(set(all_colors) - meta["img_colors"].get(img, set()))
        if not absent:
            continue
        for part, c in pc.items():
            pairs.append((row, img, phrase(part, c), phrase(part, rng.choice(absent)), "S1_part_absent", part))
            elsewhere = sorted({c2 for p2, c2 in pc.items() if p2 != part and c2 != c})
            if elsewhere:
                pairs.append((row, img, phrase(part, c), phrase(part, rng.choice(elsewhere)), "S2_part_elsewhere", part))
        if pc:
            c = rng.choice(sorted(set(pc.values())))
            pairs.append((row, img, color_phrase(c), color_phrase(rng.choice(absent)), "S3_bird_absent", "-"))
    tasks = sorted({p[4] for p in pairs})
    print("pairs per task:", {t: sum(p[4] == t for p in pairs) for t in tasks})

    model, _, tokenizer = load_rn50(device)
    uniq = sorted({p[2] for p in pairs} | {p[3] for p in pairs})
    tid = {t: i for i, t in enumerate(uniq)}
    T = get_text_embs(model, uniq, "RN50", tokenizer, device)
    C = torch.load(f"{emb_dir}/RN50_classname_embs.pt", map_location=device, weights_only=True).float()
    print(f"unique texts={len(uniq)} example: {pairs[0][2:5]}")

    rows_t = torch.tensor([p[0] for p in pairs], device=device)
    t1 = torch.tensor([tid[p[2]] for p in pairs], device=device)
    t2 = torch.tensor([tid[p[3]] for p in pairs], device=device)
    img = np.array([p[1] for p in pairs])
    task = np.array([p[4] for p in pairs])
    part = np.array([p[5] for p in pairs])
    bs = ImageBootstrap(img, n_boot=args.n_boot, seed=0)
    bs_img = ImageBootstrap(np.array(meta["test_img_ids"]), n_boot=args.n_boot, seed=0)

    out = {"ci": {}, "diff": {}, "diffnorm": {}, "by_part": {}}
    win, cls_win = {}, {}
    for space, M in proj.items():
        V = V0 if M is None else V0 @ M
        TT = T if M is None else T @ M
        CC = C if M is None else C @ M
        win[space] = ((V[rows_t] * TT[t1]).sum(1) > (V[rows_t] * TT[t2]).sum(1)).float().cpu().numpy()
        # S4: 정답 종이 이긴 다른 종의 비율 (AUC와 같은 의미)
        logits = V @ CC.T
        true = logits.gather(1, labels[:, None])
        cls_win[space] = ((true > logits).float().sum(1) / (logits.shape[1] - 1)).cpu().numpy()
        # D: 차이 벡터 상대 크기 (과제별 평균)
        rel = ((TT[t1] - TT[t2]).norm(dim=1) / TT[t1].norm(dim=1)).cpu().numpy()
        for t in tasks:
            out["diffnorm"][f"{space}/{t}"] = float(rel[task == t].mean())

    print("\n== 정답이 더 높은 비율 (95% CI) ==")
    for t in tasks:
        m = task == t
        for space in SPACES:
            out["ci"][f"{space}/{t}"] = bs.ci(mean_of(win[space]), m)
            print(f"  {t:18s} {space:4s} {fmt_ci(out['ci'][f'{space}/{t}'])}   diff-norm={out['diffnorm'][f'{space}/{t}']:.4f}")
        out["diff"][f"A-clip/{t}"] = bs.ci(diff(mean_of(win["A"]), mean_of(win["clip"])), m)
        print(f"  {t:18s} A-clip {fmt_ci(out['diff'][f'A-clip/{t}'])}")
    for space in SPACES:
        out["ci"][f"{space}/S4_classname"] = bs_img.ci(mean_of(cls_win[space]))
        print(f"  {'S4_classname':18s} {space:4s} {fmt_ci(out['ci'][f'{space}/S4_classname'])}")

    print("\n== S1 부위별 (정답 > 없는 색) ==")
    for p in PARTS:
        m = (task == "S1_part_absent") & (part == p)
        if m.sum() < 100:
            continue
        out["by_part"][p] = {s: float(win[s][m].mean()) for s in SPACES} | {"n": int(m.sum())}
        print(f"  {p:10s} n={m.sum():5d} " + " ".join(f"{s}={win[s][m].mean():.3f}" for s in SPACES))

    with open(os.path.join(args.out, "sanity.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="E06 sanity checks: one-phrase color, color-only and class-name discrimination")
    add_path_args(p)
    p.add_argument("--out", default=os.path.join(out_root(), "e06"), help="결과 폴더 (기본값 $OUT_DIR/e06)")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    main(resolve_paths(p, p.parse_args()))
