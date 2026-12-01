"""E06 순서 통제. 구절 순서를 바꿔도 점수가 유지되는가?

이미지별 CUB 속성으로 두 부위의 색을 묘사한 설명(AB)과 구절 순서만 바꾼 설명(BA)을 만들고,
세 공간(원본 CLIP / Φ / 공개 체크포인트 A)에서 매칭 점수 s(x,t) = (v_x A)·(t A) 를 비교한다.
문장 형식: list = "a red crown, black wings" (기본), bird = "a bird with a red crown and black wings" (보조).
모든 문장은 EZPC와 같이 "a photo of {…}" 로 인코딩한다.

척도 비교용으로 E06 결합 판별(e06_binding.py)과 같은 색 맞바꿈 설명(swap)도 함께 계산한다.
기준선: 순서는 그대로 두고 의미가 같은 다른 변형 — 관사(the_AB: "the red crown, the black wings")와
접속 표현(conj_AB: list "A and B" / bird "a bird with A, B") — 으로 생긴 점수 변화와 순서 효과를 비교한다.
"""
import argparse
import csv
import json
import os
import random
import sys
from itertools import combinations

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cub_meta import PARTS, load_cub, phrase
from paths import add_path_args, out_root, resolve_paths

FORMATS = {
    "list": lambda a, b: f"{a}, {b}",
    "bird": lambda a, b: f"a bird with {a} and {b}",
}
CONJ = {
    "list": lambda a, b: f"{a} and {b}",
    "bird": lambda a, b: f"a bird with {a}, {b}",
}


def the(ph):
    for art in ("a ", "an "):
        if ph.startswith(art):
            return "the " + ph[len(art):]
    return "the " + ph


def build_rows(meta, seen_classes, max_pairs, seed):
    rng = random.Random(seed)
    part_order = list(PARTS)
    rows = []
    for row_idx, img in enumerate(meta["test_img_ids"]):
        pc = meta["part_color"][img]
        parts = [p for p in part_order if p in pc]
        pairs = [(a, b) for a, b in combinations(parts, 2) if pc[a] != pc[b]]
        if len(pairs) > max_pairs:
            pairs = rng.sample(pairs, max_pairs)
        cls = meta["label"][img]
        for a, b in pairs:
            rows.append(dict(row=row_idx, img=img, cls=cls, seen=int(cls in seen_classes),
                             p1=a, c1=pc[a], p2=b, c2=pc[b]))
    return rows


def texts_for(r, fmt):
    f = FORMATS[fmt]
    a, b = phrase(r["p1"], r["c1"]), phrase(r["p2"], r["c2"])
    sa, sb = phrase(r["p1"], r["c2"]), phrase(r["p2"], r["c1"])  # 색만 맞바꿈
    return dict(AB=f(a, b), BA=f(b, a), sAB=f(sa, sb), sBA=f(sb, sa),
                tAB=f(the(a), the(b)), tsAB=f(the(sa), the(sb)), cAB=CONJ[fmt](a, b))


@torch.no_grad()
def check_alignment(model, preprocess, meta, cub_dir, img_embs, n, device):
    """캐시 임베딩 행 순서가 우리 이미지 id 순서와 맞는지 직접 재인코딩으로 확인."""
    from PIL import Image
    ids = meta["test_img_ids"][:n]
    x = torch.stack([preprocess(Image.open(os.path.join(cub_dir, "images", meta["path"][i])).convert("RGB"))
                     for i in ids]).to(device)
    v = F.normalize(model.encode_image(x).float(), dim=1)
    cos = (v * img_embs[:n]).sum(1)
    return cos.min().item(), cos.mean().item()


@torch.no_grad()
def main(args):
    sys.path.insert(0, args.ezpc_code)
    from utils import get_text_embs
    from backbone import load_rn50
    device = args.device
    cub_dir = args.cub_root
    emb_dir = args.emb_dir
    os.makedirs(args.out, exist_ok=True)

    meta = load_cub(cub_dir)
    img_embs = F.normalize(torch.load(f"{emb_dir}/RN50_test_embeddings.pt", weights_only=True).float(), dim=1).to(device)
    test_labels = torch.load(f"{emb_dir}/test_ids.pt", weights_only=True).tolist()
    assert len(meta["test_img_ids"]) == img_embs.shape[0] == len(test_labels)
    assert test_labels == [meta["label"][i] for i in meta["test_img_ids"]], "label order mismatch"
    model, preprocess, tokenizer = load_rn50(device)
    cos_min, cos_mean = check_alignment(model, preprocess, meta, cub_dir, img_embs, 32, device)
    print(f"alignment check (32 imgs re-encoded): cos min={cos_min:.4f} mean={cos_mean:.4f}")
    assert cos_min > 0.95, "cached embedding order does not match image ids"

    seen = set(torch.load(f"{emb_dir}/splits/class_split.pt", weights_only=True)["seen_classes"])
    A = torch.load(args.ckpt, map_location=device, weights_only=True).float()              # [1024, m]
    Phi = torch.load(f"{emb_dir}/RN50_concept_matrix.pt", weights_only=True).float().to(device).T  # [1024, m]
    spaces = {"clip": None, "phi": Phi, "A": A}

    rows = build_rows(meta, seen, args.max_pairs, args.seed)
    n_img = len({r["img"] for r in rows})
    print(f"rows={len(rows)} images_with_pairs={n_img}/{len(meta['test_img_ids'])}")

    rng =torch.Generator().manual_seed(args.seed)
    summary = dict(n_rows=len(rows), n_images=n_img, alignment_cos_min=cos_min, results={})
    img_idx = torch.tensor([r["row"] for r in rows], device=device)
    seen_mask = torch.tensor([r["seen"] for r in rows], dtype=torch.bool, device=device)

    for fmt in FORMATS:
        tset = [texts_for(r, fmt) for r in rows]
        uniq = sorted({t for d in tset for t in d.values()})
        tid = {t: i for i, t in enumerate(uniq)}
        T = get_text_embs(model, uniq, "RN50", tokenizer, device)  # "a photo of {}" + 정규화
        idx = {k: torch.tensor([tid[d[k]] for d in tset], device=device) for k in tset[0]}
        pool = torch.randperm(len(uniq), generator=rng)[:args.pool].to(device)
        print(f"[{fmt}] unique texts={len(uniq)} pool={len(pool)} example: {tset[0]}")

        for sname, M in spaces.items():
            V = img_embs if M is None else img_embs @ M
            TT = T if M is None else T @ M
            s = {k: (V[img_idx] * TT[v]).sum(1) for k, v in idx.items()}
            pool_s = V @ TT[pool].T                                     # [n_img_all, pool]
            sigma = pool_s.std(1)[img_idx]
            pct = {k: (pool_s[img_idx] < s[k][:, None]).float().mean(1) for k in ("AB", "BA")}

            d_order = s["AB"] - s["BA"]
            d_swap_ab, d_swap_ba = s["AB"] - s["sAB"], s["BA"] - s["sBA"]
            m = dict(
                abs_d_order=d_order.abs(),
                z_order=d_order.abs() / sigma,                           # 그 이미지의 점수 분포 std 대비
                pct_shift=(pct["AB"] - pct["BA"]).abs(),                 # 설명 풀 안에서 백분위 이동
                ratio_order_swap=d_order.abs() / ((d_swap_ab.abs() + d_swap_ba.abs()) / 2 + 1e-8),
                verdict_flip=(torch.sign(d_swap_ab) != torch.sign(d_swap_ba)).float(),  # 순서에 따라 E06 판정이 바뀜
                text_cos=F.cosine_similarity(TT[idx["AB"]], TT[idx["BA"]], dim=1),
                swap_correct_AB=(d_swap_ab > 0).float(),                 # E06 미리보기
                # 기준선: 의미가 같은 비순서 변형
                z_the=(s["AB"] - s["tAB"]).abs() / sigma,
                z_conj=(s["AB"] - s["cAB"]).abs() / sigma,
                flip_the=(torch.sign(d_swap_ab) != torch.sign(s["tAB"] - s["tsAB"])).float(),
            )
            if M is not None:  # 설명(cx ⊙ ct) 상위 10개 개념이 순서에 따라 얼마나 유지되는지
                ov = []
                for i in range(0, len(rows), 4096):
                    sl = slice(i, i + 4096)
                    vx = V[img_idx[sl]]
                    ta = (vx * TT[idx["AB"][sl]]).topk(10, dim=1).indices
                    tb = (vx * TT[idx["BA"][sl]]).topk(10, dim=1).indices
                    ov.append((ta[:, :, None] == tb[:, None, :]).any(2).float().mean(1))
                m["top10_overlap"] = torch.cat(ov)

            res = {}
            for split, mask in (("all", torch.ones_like(seen_mask)), ("seen", seen_mask), ("unseen", ~seen_mask)):
                res[split] = {k: dict(mean=v[mask].mean().item(), median=v[mask].median().item()) for k, v in m.items()}
                res[split]["n"] = int(mask.sum())
            summary["results"][f"{fmt}/{sname}"] = res
            for k, v in m.items():
                for r, x in zip(rows, v.tolist()):
                    r[f"{fmt}_{sname}_{k}"] = x
            a = res["all"]
            print(f"  {fmt:4s} {sname:4s} |d|={a['abs_d_order']['mean']:.4g} z={a['z_order']['median']:.3f} "
                  f"pct_shift={a['pct_shift']['mean']:.3f} ratio_med={a['ratio_order_swap']['median']:.3f} "
                  f"flip={a['verdict_flip']['mean']:.3f} cos={a['text_cos']['mean']:.4f} "
                  f"top10={a.get('top10_overlap', {}).get('mean', float('nan')):.3f} "
                  f"swapAcc={a['swap_correct_AB']['mean']:.3f} | z_the={a['z_the']['median']:.3f} "
                  f"z_conj={a['z_conj']['median']:.3f} flip_the={a['flip_the']['mean']:.3f}")

    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    with open(os.path.join(args.out, "rows.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="E06 phrase-order control (AB vs BA, article and conjunction rewordings)")
    add_path_args(p)
    p.add_argument("--out", default=os.path.join(out_root(), "e06_order"), help="결과 폴더 (기본값 $OUT_DIR/e06_order)")
    p.add_argument("--max_pairs", type=int, default=10, help="이미지당 최대 부위 쌍 수")
    p.add_argument("--pool", type=int, default=2000, help="백분위 계산용 설명 풀 크기")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    main(resolve_paths(p, p.parse_args()))
