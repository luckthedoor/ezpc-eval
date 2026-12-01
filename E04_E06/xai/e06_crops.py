"""E06 확장: 부위 주변만 잘라 보면 색 구별·색-부위 결합이 나아지는가?

각 이미지·부위 p(색 c_p, 보임)에 대해 부위 좌표 중심, 한 변 = r × 새 bbox 대각선 인 정사각형을 잘라 CLIP 으로 인코딩.
  S1 색 인식: "a c_p p" vs "a <이미지에 없는 색> p"
  S2 결합   : "a c_p p" vs "a c_q p"  (c_q = 같은 이미지 다른 부위 q 의 색)
전체 이미지 임베딩으로 같은 쌍을 판정한 결과와 비교한다 (clip / phi / A).
crop 에서 CLIP 은 좋아지는데 A 는 그대로 ~0.5 라면, A 의 실패는 이미지 속 다른 부위 색과의 혼동이 아니라
A 투영에서 색 정보가 사라지는 탓이다.
"""
import argparse
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cub_meta import PARTS, load_cub, phrase
from e04_localize import read_table
from paths import add_path_args, out_root, resolve_paths
from stats import ImageBootstrap, diff, fmt_ci, mean_of

SPACES = ["clip", "phi", "A"]


class Crops(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, box = self.items[i]
        return self.transform(Image.open(path).convert("RGB").crop(box))


@torch.no_grad()
def main(args):
    sys.path.insert(0, args.ezpc_code)
    from utils import get_text_embs
    from backbone import load_rn50
    device = args.device
    cub_dir = args.cub_root
    emb_dir = args.emb_dir
    os.makedirs(args.out, exist_ok=True)
    rng = random.Random(0)

    meta = load_cub(cub_dir)
    V_full = F.normalize(torch.load(f"{emb_dir}/RN50_test_embeddings.pt", weights_only=True).float(), dim=1).to(device)
    A = torch.load(args.ckpt, map_location=device, weights_only=True).float()
    Phi = torch.load(f"{emb_dir}/RN50_concept_matrix.pt", weights_only=True).float().to(device).T
    proj = {"clip": None, "phi": Phi, "A": A}
    part_locs = read_table(os.path.join(cub_dir, "parts", "part_locs.txt"), 5)
    bbox = {i: v[0] for i, v in read_table(os.path.join(cub_dir, "bounding_boxes.txt"), 5).items()}
    sizes = {}

    crops, pairs = [], []   # pairs: (crop_idx, full_row, img, true, alt, task, part)
    for row, img in enumerate(meta["test_img_ids"]):
        pc = meta["part_color"][img]
        absent = sorted(set(meta["all_colors"]) - meta["img_colors"].get(img, set()))
        if not pc or not absent:
            continue
        locs = {int(p): (x, y) for p, x, y, v in part_locs[img] if v}
        bx, by, bw, bh = bbox[img]
        side = args.ratio * float(np.hypot(bw, bh))
        path = os.path.join(cub_dir, "images", meta["path"][img])
        for part, c in pc.items():
            pts = [locs[q] for q in PARTS[part][0] if q in locs]
            if not pts:
                continue
            x, y = pts[0]
            ci = len(crops)
            crops.append((path, (x - side / 2, y - side / 2, x + side / 2, y + side / 2)))
            pairs.append((ci, row, img, phrase(part, c), phrase(part, rng.choice(absent)), "S1_absent", part))
            elsewhere = sorted({c2 for p2, c2 in pc.items() if p2 != part and c2 != c})
            if elsewhere:
                pairs.append((ci, row, img, phrase(part, c), phrase(part, rng.choice(elsewhere)), "S2_elsewhere", part))
    print(f"crops={len(crops)} pairs={len(pairs)} ratio={args.ratio}")

    model, preprocess, tokenizer = load_rn50(device)
    # PIL crop 은 이미지 밖 영역을 검은색으로 채운다 — 가장자리 부위도 같은 크기 crop 유지
    loader = DataLoader(Crops(crops, preprocess), batch_size=256, num_workers=4)
    V_crop = torch.cat([F.normalize(model.encode_image(x.to(device)).float(), dim=1) for x in loader])
    uniq = sorted({p[3] for p in pairs} | {p[4] for p in pairs})
    tid = {t: i for i, t in enumerate(uniq)}
    T = get_text_embs(model, uniq, "RN50", tokenizer, device)

    ci = torch.tensor([p[0] for p in pairs], device=device)
    ri = torch.tensor([p[1] for p in pairs], device=device)
    t1 = torch.tensor([tid[p[3]] for p in pairs], device=device)
    t2 = torch.tensor([tid[p[4]] for p in pairs], device=device)
    img = np.array([p[2] for p in pairs])
    task = np.array([p[5] for p in pairs])
    part = np.array([p[6] for p in pairs])
    win = {}
    for s, M in proj.items():
        TT = T if M is None else T @ M
        for view, V, idx in (("full", V_full, ri), ("crop", V_crop, ci)):
            VV = V if M is None else V @ M
            win[f"{view}/{s}"] = ((VV[idx] * TT[t1]).sum(1) > (VV[idx] * TT[t2]).sum(1)).float().cpu().numpy()

    bs = ImageBootstrap(img, n_boot=args.n_boot, seed=0)
    out = {"ratio": args.ratio, "n_crops": len(crops), "ci": {}, "diff": {}, "by_part": {}}
    for t in sorted(set(task)):
        m = task == t
        for s in SPACES:
            for view in ("full", "crop"):
                out["ci"][f"{t}/{view}/{s}"] = bs.ci(mean_of(win[f"{view}/{s}"]), m)
            out["diff"][f"{t}/crop-full/{s}"] = d = bs.ci(diff(mean_of(win[f"crop/{s}"]), mean_of(win[f"full/{s}"])), m)
            print(f"  {t:12s} {s:4s} full={fmt_ci(out['ci'][f'{t}/full/{s}'])} crop={fmt_ci(out['ci'][f'{t}/crop/{s}'])} "
                  f"crop-full={fmt_ci(d)}{'  *' if d[1] > 0 or d[2] < 0 else ''}")
    print("\n  by part (crop, S1 / S2):")
    for p in PARTS:
        r = {}
        for t in ("S1_absent", "S2_elsewhere"):
            m = (task == t) & (part == p)
            if m.sum() >= 100:
                r[t] = {s: float(win[f"crop/{s}"][m].mean()) for s in SPACES} | {"n": int(m.sum())}
        if r:
            out["by_part"][p] = r
            print(f"    {p:10s} " + "  ".join(f"{t}: " + " ".join(f"{s}={v[s]:.3f}" for s in SPACES) for t, v in r.items()))

    with open(os.path.join(args.out, f"crops_r{args.ratio}.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="E06 crop check: single part-color phrases on part crops vs the full image")
    add_path_args(p)
    p.add_argument("--out", default=os.path.join(out_root(), "e06"), help="결과 폴더 (기본값 $OUT_DIR/e06)")
    p.add_argument("--ratio", type=float, default=0.35, help="crop 한 변 / 새 bbox 대각선")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    main(resolve_paths(p, p.parse_args()))
