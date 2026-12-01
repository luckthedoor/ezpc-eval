"""E04. 노란 부리 설명은 실제 부리를 가리키는가? (H2)

속성이 있고(부위 색 = 개념 색) 부위가 보이는 이미지에서, 설명 지도의 최대 활성 위치와 실제 부위 좌표의 거리를
새 bbox 대각선으로 정규화해 잰다. 공간 특징은 EZPC 코드(utils.get_patch_embeddings_rn50)와 같이
RN50 layer4 → attnpool v_proj/c_proj (7×7) 를 쓰고, 224로 bilinear 업샘플한 뒤 argmax.

지도 종류
  concept/{phi,A}       : 개념 열 하나(같은 속성 개념이 여럿이면 평균)에 대한 패치 점수  P @ M[:, j]
  concept_norm/{phi,A}  : EZPC 히트맵 정규화(패치별 최대값 정규화 + 개념 평균 제거, utils.get_patch_concept_acts)
  text/{clip,phi,A}     : "a yellow bill" 문장을 질의로 쓴 지도  (P M)·(t M)
기준선: 새 bbox 중심, 이미지 중심, 무작위 위치(crop 안 균일, 기대값)
--size 448 이면 같은 시야(짧은 변 resize + center crop)를 448로 넣어 14×14 지도를 얻는다 (해상도 확인용).
좌표·거리는 항상 224 crop 기준이라 크기와 무관하게 비교된다.
추가 지표: 최대 위치가 목표 부위에 다른 보이는 부위들보다 가까운 비율, 새 마스크 안에 든 비율,
          같은 색이 다른 부위에도 있을 때 목표 부위 쪽이 더 가까운 비율(closer_than_samecolor)
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms as TV

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concept_attr import map_concepts
from cub_meta import PARTS, load_cub, phrase
from paths import add_path_args, out_root, resolve_paths
from stats import ImageBootstrap, diff, fmt_ci, mean_of

S = 224


def read_table(path, ncol):
    out = defaultdict(list)
    with open(path) as f:
        for line in f:
            v = line.split()
            out[int(v[0])].append([float(x) for x in v[1:ncol]])
    return out


def to_crop(x, y, w, h):
    """CLIP preprocess(Resize 짧은 변 224 + CenterCrop 224) 좌표 변환."""
    s = S / min(w, h)
    return x * s - (w * s - S) / 2, y * s - (h * s - S) / 2


@torch.no_grad()
def patch_embs(model, x):
    # attnpool 의 위치 임베딩은 7×7 전용이라 448 입력에선 쓸 수 없음 → layer4 까지 직접 통과
    v = model.visual
    f = x.type(v.conv1.weight.dtype)
    for k in (1, 2, 3):
        relu = getattr(v, f"relu{k}", None) or v.relu
        f = relu(getattr(v, f"bn{k}")(getattr(v, f"conv{k}")(f)))
    f = v.layer4(v.layer3(v.layer2(v.layer1(v.avgpool(f)))))  # [B, 2048, s/32, s/32]
    B, _, H, W = f.shape
    p = f.permute(0, 2, 3, 1).reshape(B, H * W, -1)
    ap = model.visual.attnpool
    p = ap.c_proj(ap.v_proj(p))
    return F.normalize(p.float(), dim=-1), H, W


def peak_xy(m, H, W):
    """m: [N, H*W] → 224 업샘플 argmax 좌표 [N, 2] (x, y)."""
    up = F.interpolate(m.view(-1, 1, H, W), size=(S, S), mode="bilinear", align_corners=False).view(len(m), -1)
    idx = up.argmax(1)
    return torch.stack([idx % S, idx // S], 1).float() + 0.5


@torch.no_grad()
def main(args):
    sys.path.insert(0, args.ezpc_code)
    from utils import load_dataset_config, get_text_embs
    from backbone import load_rn50
    device = args.device
    cub_dir = args.cub_root
    emb_dir = args.emb_dir
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    seen = set(torch.load(f"{emb_dir}/splits/class_split.pt", weights_only=True)["seen_classes"])

    meta = load_cub(cub_dir)
    _, concepts = load_dataset_config(args.ezpc_assets, "CUB-200-2011")
    Phi = torch.load(f"{emb_dir}/RN50_concept_matrix.pt", weights_only=True).float().to(device).T
    A = torch.load(args.ckpt, map_location=device, weights_only=True).float()
    cmap = map_concepts(concepts)
    attr_js = defaultdict(list)
    for j, pc in cmap.items():
        attr_js[pc].append(j)
    attrs = sorted(attr_js)
    print(f"attributes with concepts: {len(attrs)}")

    part_locs = read_table(os.path.join(cub_dir, "parts", "part_locs.txt"), 5)   # img → [[pid, x, y, vis]]
    bbox = {i: v[0] for i, v in read_table(os.path.join(cub_dir, "bounding_boxes.txt"), 5).items()}

    model, preprocess, tokenizer = load_rn50(device)
    crop224 = TV.Compose(preprocess.transforms[:2])
    if args.size != S:
        preprocess = TV.Compose([TV.Resize(args.size, interpolation=TV.InterpolationMode.BICUBIC),
                                 TV.CenterCrop(args.size)] + preprocess.transforms[2:])
    ex_dir = os.path.join(args.out, "examples")
    ex_count, ex_cls, examples = defaultdict(int), defaultdict(set), []
    ex_rng = np.random.default_rng(1)
    if args.examples:
        os.makedirs(ex_dir, exist_ok=True)
    T = get_text_embs(model, [phrase(p, c) for p, c in attrs], "RN50", tokenizer, device)
    TA, TPhi = T @ A, T @ Phi

    rows = []
    ids = meta["test_img_ids"][:args.limit] if args.limit else meta["test_img_ids"]
    for b0 in range(0, len(ids), args.batch):
        batch = ids[b0:b0 + args.batch]
        imgs = [Image.open(os.path.join(cub_dir, "images", meta["path"][i])).convert("RGB") for i in batch]
        x = torch.stack([preprocess(im) for im in imgs]).to(device)
        P, H, W = patch_embs(model, x)                                  # [B, 49, 1024]
        PA, PPhi = P @ A, P @ Phi                                       # [B, 49, m]
        norm = {}
        for s, Z in (("A", PA), ("phi", PPhi)):                         # utils.get_patch_concept_acts 와 동일
            Zn = Z / (Z.abs().amax(-1, keepdim=True) + 1e-8)
            norm[s] = Zn - Zn.mean(-1, keepdim=True)
        for bi, (img, im) in enumerate(zip(batch, imgs)):
            w, h = im.size
            locs = {}
            for pid, px, py, vis in part_locs[img]:
                if vis:
                    cx, cy = to_crop(px, py, w, h)
                    if 0 <= cx < S and 0 <= cy < S:
                        locs[int(pid)] = (cx, cy)
            bx, by, bw, bh = bbox[img]
            x0, y0 = to_crop(bx, by, w, h)
            x1, y1 = to_crop(bx + bw, by + bh, w, h)
            diag = float(np.hypot(x1 - x0, y1 - y0))
            mask = None
            seg = os.path.join(cub_dir, "segmentations", meta["path"][img].replace(".jpg", ".png"))
            if os.path.exists(seg):
                mask = np.asarray(crop224(Image.open(seg).convert("L"))) > 127
            pc = meta["part_color"][img]
            for ai, (part, color) in enumerate(attrs):
                if pc.get(part) != color:
                    continue
                tgt = [locs[p] for p in PARTS[part][0] if p in locs]
                if not tgt:
                    continue
                js = attr_js[(part, color)]
                maps = {
                    "concept/phi": PPhi[bi][:, js].mean(1), "concept/A": PA[bi][:, js].mean(1),
                    "concept_norm/phi": norm["phi"][bi][:, js].mean(1), "concept_norm/A": norm["A"][bi][:, js].mean(1),
                    "text/clip": P[bi] @ T[ai], "text/phi": PPhi[bi] @ TPhi[ai], "text/A": PA[bi] @ TA[ai],
                }
                names = list(maps)
                pk = peak_xy(torch.stack([maps[n] for n in names]), H, W).cpu().numpy()
                pts = {n: pk[k] for k, n in enumerate(names)}
                rand = rng.uniform(0, S, size=(64, 2))
                pts_base = {"base/bbox_center": np.array([(x0 + x1) / 2, (y0 + y1) / 2]),
                            "base/image_center": np.array([S / 2, S / 2])}
                others = [xy for p, xy in locs.items() if p not in PARTS[part][0]]
                # 같은 색이 다른 부위에도 있는 경우
                same_color = [xy for p2, c2 in pc.items() if p2 != part and c2 == color
                              for q in PARTS[p2][0] if q in locs for xy in [locs[q]]]
                rec = dict(img=img, cls=meta["label"][img], seen=int(meta["label"][img] in seen),
                           part=part, color=color, diag=diag,
                           has_same_color_elsewhere=int(bool(same_color)))

                def dist(pt, targets):
                    return min(np.hypot(pt[0] - t[0], pt[1] - t[1]) for t in targets) / diag

                for n, pt in {**pts, **pts_base}.items():
                    d = dist(pt, tgt)
                    rec[f"{n}/d"] = d
                    if others:
                        rec[f"{n}/closer_than_others"] = float(d < min(dist(pt, [o]) for o in others))
                    if same_color:
                        rec[f"{n}/closer_than_samecolor"] = float(d < dist(pt, same_color))
                    if mask is not None:
                        rec[f"{n}/in_mask"] = float(mask[min(int(pt[1]), S - 1), min(int(pt[0]), S - 1)])
                rec["base/random/d"] = float(np.mean([dist(r, tgt) for r in rand]))
                rows.append(rec)
                # 그림용 예시: 부위별 앞쪽 몇 장의 지도와 224 crop 이미지
                # (앞쪽 이미지는 같은 종이 몰려 있어 무작위로 고르고 부위마다 종이 겹치지 않게)
                if ex_count[part] < args.examples and rec["cls"] not in ex_cls[part] and ex_rng.random() < args.example_p:
                    ex_count[part] += 1
                    ex_cls[part].add(rec["cls"])
                    fn = f"{img}.png"
                    if not os.path.exists(os.path.join(ex_dir, fn)):
                        crop224(im).save(os.path.join(ex_dir, fn))
                    examples.append(dict(img=img, file=fn, part=part, color=color, phrase=phrase(part, color),
                                         H=H, W=W, target=[list(map(float, t)) for t in tgt],
                                         peaks={n: list(map(float, pt)) for n, pt in pts.items()},
                                         maps={n: maps[n].float().cpu().tolist() for n in
                                               ("concept/A", "concept_norm/phi", "concept_norm/A", "text/clip", "text/A")}))
        if b0 % (args.batch * 10) == 0:
            print(f"  {b0 + len(batch)}/{len(ids)} images, rows={len(rows)}", flush=True)

    # 요약
    methods = [k[:-2] for k in rows[0] if k.endswith("/d")]
    img_arr = np.array([r["img"] for r in rows])
    bs = ImageBootstrap(img_arr, n_boot=args.n_boot, seed=0)
    out = {"n_rows": len(rows), "n_images": int(len(set(img_arr))), "methods": {}, "diff": {}, "by_part": {}}
    print(f"\nrows={len(rows)} images={out['n_images']}")
    print(f"  {'method':20s} {'median_d':>8s} {'PCK@.1':>7s} {'PCK@.2':>7s} {'closer':>7s} {'mask':>6s} {'samecol':>7s}")
    col = lambda k: np.array([r.get(k, np.nan) for r in rows], dtype=float)
    for n in methods:
        d = col(f"{n}/d")
        res = {"median_d": float(np.median(d)), "pck10": bs.ci(mean_of((d < 0.1).astype(float))),
               "pck20": bs.ci(mean_of((d < 0.2).astype(float)))}
        for k in ("closer_than_others", "in_mask", "closer_than_samecolor"):
            v = col(f"{n}/{k}")
            ok = ~np.isnan(v)
            if ok.any():
                res[k] = bs.ci(mean_of(np.nan_to_num(v)), ok)
        out["methods"][n] = res
        g = lambda k: res[k][0] if k in res else float("nan")
        print(f"  {n:20s} {res['median_d']:8.3f} {res['pck10'][0]:7.3f} {res['pck20'][0]:7.3f} "
              f"{g('closer_than_others'):7.3f} {g('in_mask'):6.3f} {g('closer_than_samecolor'):7.3f}")
    for a, b in (("concept/A", "concept/phi"), ("concept_norm/A", "concept_norm/phi"), ("text/A", "text/clip"),
                 ("concept/A", "base/bbox_center"), ("concept/phi", "base/bbox_center"), ("text/clip", "base/bbox_center")):
        da, db = (col(f"{a}/d") < 0.2).astype(float), (col(f"{b}/d") < 0.2).astype(float)
        out["diff"][f"pck20 {a} - {b}"] = t = bs.ci(diff(mean_of(da), mean_of(db)))
        print(f"  PCK@.2 {a} - {b}: {fmt_ci(t)}{'  *' if t[1] > 0 or t[2] < 0 else ''}")
    seen_arr = np.array([r["seen"] for r in rows], dtype=bool)
    print("\n  seen(160) / unseen(40) PCK@.2:")
    out["split"] = {}
    for sp, m in (("seen", seen_arr), ("unseen", ~seen_arr)):
        out["split"][sp] = {"n": int(m.sum())}
        for n in methods:
            out["split"][sp][n] = bs.ci(mean_of((col(f"{n}/d") < 0.2).astype(float)), m)
    for n in methods:
        print(f"    {n:20s} seen={fmt_ci(out['split']['seen'][n])} unseen={fmt_ci(out['split']['unseen'][n])}")
    print("\n  by part (PCK@.2):")
    parts = np.array([r["part"] for r in rows])
    show = ["concept/phi", "concept/A", "text/clip", "text/A", "base/bbox_center"]
    for p in PARTS:
        m = parts == p
        if m.sum() < 30:
            continue
        out["by_part"][p] = {n: float((col(f"{n}/d")[m] < 0.2).mean()) for n in methods} | {"n": int(m.sum())}
        print(f"    {p:10s} n={m.sum():5d} " + " ".join(f"{n}={out['by_part'][p][n]:.3f}" for n in show))

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    with open(os.path.join(args.out, "rows.json"), "w") as f:
        json.dump(rows, f)
    if examples:
        with open(os.path.join(ex_dir, "examples.json"), "w") as f:
            json.dump(examples, f)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="E04 explanation-map localization (PCK against CUB part locations)")
    add_path_args(p)
    p.add_argument("--out", default=os.path.join(out_root(), "e04"), help="결과 폴더 (기본값 $OUT_DIR/e04)")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--size", type=int, default=S, help="모델 입력 크기 (224 → 7×7, 448 → 14×14 지도)")
    p.add_argument("--examples", type=int, default=0, help="부위별 저장할 히트맵 예시 수")
    p.add_argument("--example_p", type=float, default=0.01, help="행마다 예시로 뽑을 확률 (종이 고르게 섞이도록 작게)")
    p.add_argument("--limit", type=int, default=0, help="디버그용 이미지 수 제한")
    p.add_argument("--n_boot", type=int, default=1000)
    p.add_argument("--device", default="cuda")
    main(resolve_paths(p, p.parse_args()))
