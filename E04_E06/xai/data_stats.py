"""리포트용 데이터 집계 (보조 스크립트). E04·E06 에 쓴 이미지·문장 수와 걸러진 수를 실험 코드와 같은 로직으로 센다.
+ 점검: E04 문장 질의 지도가 문구에 따라 달라지는가 (P M)·(t M) 의 지배 방향 확인."""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concept_attr import map_concepts
from cub_meta import PARTS, load_cub, phrase
from e04_localize import patch_embs, read_table, to_crop
from e06_order import build_rows
from paths import add_path_args, out_root, resolve_paths


@torch.no_grad()
def main(args):
    sys.path.insert(0, args.ezpc_code)
    from utils import get_text_embs, load_dataset_config
    from backbone import load_rn50
    cub = args.cub_root
    emb = args.emb_dir
    meta = load_cub(cub)
    test = meta["test_img_ids"]
    seen = set(torch.load(f"{emb}/splits/class_split.pt", weights_only=True)["seen_classes"])
    out = {"n_images_total": len(meta["label"]), "n_test": len(test), "n_train": len(meta["label"]) - len(test),
           "n_classes": len(set(meta["label"].values())), "n_seen_classes": len(seen), "colors": meta["all_colors"]}
    out["test_seen_images"] = sum(meta["label"][i] in seen for i in test)
    out["test_unseen_images"] = len(test) - out["test_seen_images"]
    cnt = Counter(meta["label"][i] for i in test)
    out["test_per_class_min_max"] = [min(cnt.values()), max(cnt.values())]

    # 부위-색 정답
    pcs = {i: meta["part_color"][i] for i in test}
    npart = np.array([len(v) for v in pcs.values()])
    out["test_images_with_any_part_color"] = int((npart > 0).sum())
    out["part_colors_total"] = int(npart.sum())
    out["part_colors_per_image_mean_median"] = [float(npart[npart > 0].mean()), float(np.median(npart[npart > 0]))]
    out["by_part"] = {p: sum(p in v for v in pcs.values()) for p in PARTS}
    out["by_color"] = dict(Counter(c for v in pcs.values() for c in v.values()).most_common())
    absent = np.array([len(set(meta["all_colors"]) - meta["img_colors"].get(i, set())) for i in test])
    out["absent_colors_per_image"] = {"mean": float(absent.mean()), "min": int(absent.min()), "max": int(absent.max()),
                                      "zero": int((absent == 0).sum()), "lt2": int((absent < 2).sum())}

    # E06 쌍 (순서 통제와 결합 판별이 같은 쌍을 쓴다)
    rows = build_rows(meta, seen, 10, 0)
    c = Counter(r["img"] for r in rows)
    out["e06_pairs"] = {"rows": len(rows), "images": len(c), "seen_rows": sum(r["seen"] for r in rows),
                  "seen_images": sum(meta["label"][i] in seen for i in c),
                  "pairs_per_image_mean": float(np.mean(list(c.values()))),
                  "images_at_cap_10": sum(v == 10 for v in c.values()),
                  "n_part_pairs": len({(r["p1"], r["p2"]) for r in rows})}

    # E04 대상
    _, concepts = load_dataset_config(args.ezpc_assets, "CUB-200-2011")
    cmap = map_concepts(concepts)
    attrs = sorted(set(cmap.values()))
    out["concepts"] = {"total": len(concepts), "mapped": len(cmap), "attributes": len(attrs),
                       "by_part": dict(Counter(p for p, _ in attrs))}
    out["mapped_attributes"] = [f"{p}/{c}" for p, c in attrs]

    # 점검: 문장 질의 지도의 지배 방향
    device = "cuda"
    Phi = torch.load(f"{emb}/RN50_concept_matrix.pt", weights_only=True).float().to(device).T
    A = torch.load(args.ckpt, map_location=device, weights_only=True).float()
    model, preprocess, tok = load_rn50(device)
    T = get_text_embs(model, [phrase(p, c) for p, c in attrs], "RN50", tok, device)
    rng = np.random.default_rng(0)
    ids = [test[i] for i in rng.choice(len(test), 64, replace=False)]
    x = torch.stack([preprocess(Image.open(f"{cub}/images/{meta['path'][i]}").convert("RGB")) for i in ids]).to(device)
    P, H, W = patch_embs(model, x)
    chk = {}
    for name, M in (("clip", None), ("phi", Phi), ("A", A)):
        PP, TT = (P, T) if M is None else (P @ M, T @ M)
        maps = PP @ TT.T                                # [B, 49, n_text]
        peak = maps.argmax(1)                           # [B, n_text]
        same_peak = np.mean([(peak[b] == peak[b].mode().values).float().mean().item() for b in range(len(ids))])
        rec = {"same_peak_frac": float(same_peak),
               "peak_patch_top5": Counter(peak.flatten().tolist()).most_common(5),
               "rel_spread": float((maps.std(1) / (maps.abs().mean(1) + 1e-8)).mean())}
        if M is not None:
            s = torch.linalg.svdvals(M)
            rec["sv_top5"] = s[:5].tolist()
            rec["sv1_energy_frac"] = float(s[0] ** 2 / (s ** 2).sum())
        chk[name] = rec
    a_vs_phi = (P @ A @ (T @ A).T).flatten(1)
    b = (P @ Phi @ (T @ Phi).T).flatten(1)
    chk["corr_textA_vs_textPhi_maps"] = float(F.cosine_similarity(a_vs_phi - a_vs_phi.mean(1, True), b - b.mean(1, True)).mean())
    out["text_map_check"] = chk
    out["grid"] = [H, W]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Auxiliary: data counts for E04/E06 and the E04 text-query map check")
    add_path_args(p)
    p.add_argument("--out", default=os.path.join(out_root(), "data_stats.json"),
                   help="출력 json 파일 (기본값 $OUT_DIR/data_stats.json)")
    main(resolve_paths(p, p.parse_args()))
