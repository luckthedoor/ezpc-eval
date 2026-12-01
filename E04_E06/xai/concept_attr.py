"""EZPC 개념 문구 ↔ CUB (부위, 색) 속성 대응을 만들고, 그 대응으로 개념 점수를 직접 평가한다 (보조 스크립트).

M  매핑      : "a red throat" 같이 색 하나·부위 하나만 말하는 개념을 (throat, red) 에 대응 (무늬 표현은 제외)
               map_concepts 는 e04_localize.py 와 data_stats.py 가 그대로 가져다 쓴다.
E01 미리보기 : cx_j 의 속성 구별력 AUROC — 전체 / 같은 종 내부, Φ(=CLIP 유사도) vs A,
               + CLIP 임베딩 선형 분류기(상한) + 종별 출현 빈도(종 정보만의 기준선)
E02 미리보기 : 같은 종에서 속성이 있는 이미지의 설명(cx ⊙ ck) 순위가 더 높은가 (ck>0 / ck<0 분리)
Top-10 점검  : EZPC 상위 10개 설명 중 CUB 라벨과 모순되는 속성 개념 비율, ImageNet 유래 개념 비율
               — cx⊙ck (최종 설명) vs cx 단독
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cub_meta import PARTS, load_cub
from paths import add_path_args, out_root, resolve_paths

COLOR_WORDS = {
    "black": "black", "blackish": "black", "blue": "blue", "bluish": "blue", "brown": "brown",
    "brownish": "brown", "buff": "buff", "buffy": "buff", "green": "green", "greenish": "green",
    "grey": "grey", "gray": "grey", "grayish": "grey", "greyish": "grey", "iridescent": "iridescent",
    "olive": "olive", "orange": "orange", "pink": "pink", "pinkish": "pink", "purple": "purple",
    "red": "red", "reddish": "red", "rufous": "rufous", "rusty": "rufous", "rust": "rufous",
    "white": "white", "whitish": "white", "yellow": "yellow", "yellowish": "yellow",
}
PART_WORDS = {
    "bill": "bill", "beak": "bill", "crown": "crown", "cap": "crown", "forehead": "forehead",
    "nape": "nape", "throat": "throat", "breast": "breast", "chest": "breast", "belly": "belly",
    "back": "back", "wing": "wing", "wings": "wing", "tail": "upper_tail", "leg": "leg",
    "legs": "leg", "feet": "leg", "eye": "eye", "eyes": "eye",
}
PATTERN_WORDS = {"ring", "stripe", "stripes", "striped", "band", "patch", "patches", "spot", "spots",
                 "spotted", "streak", "streaks", "streaked", "bar", "bars", "barred", "tip", "tipped",
                 "tips", "edge", "edged", "eyebrow", "eyebrows", "mask", "sheen", "v", "bib", "hood", "pouch",
                 "wingtip", "wingtips", "wingbar", "wingbars", "line", "lines", "eyeline", "cheek",
                 "and", "or", "with"}


def map_concepts(concepts):
    out = {}
    for j, c in enumerate(concepts):
        toks = re.findall(r"[a-z]+", c.lower())
        colors = {COLOR_WORDS[t] for t in toks if t in COLOR_WORDS}
        parts = {PART_WORDS[t] for t in toks if t in PART_WORDS}
        if len(colors) == 1 and len(parts) == 1 and not PATTERN_WORDS & set(toks):
            out[j] = (parts.pop(), colors.pop())
    return out


def auroc(score, label):
    """score, label: 1D tensors. 동점 없는 연속 점수 가정."""
    pos = label.bool()
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = torch.empty_like(score)
    ranks[score.argsort()] = torch.arange(1, len(score) + 1, device=score.device, dtype=score.dtype)
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit_logreg(X, y, l2=1e-3, iters=200):
    w = torch.zeros(X.shape[1], device=X.device, requires_grad=True)
    b = torch.zeros(1, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(X @ w + b, y) + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    with torch.enable_grad():
        opt.step(closure)
    return w.detach(), b.detach()


@torch.no_grad()
def main(args):
    sys.path.insert(0, args.ezpc_code)
    from utils import load_dataset_config
    from backbone import encode_images, load_rn50
    device = args.device
    cub_dir = args.cub_root
    emb_dir = args.emb_dir
    os.makedirs(args.out, exist_ok=True)

    meta = load_cub(cub_dir)
    classnames, concepts = load_dataset_config(args.ezpc_assets, "CUB-200-2011")
    with open(os.path.join(args.ezpc_assets, "CUB-200-2011", "config", "cub_filtered.txt")) as f:
        cub_concepts = {l.rstrip("\n") for l in f}
    Phi = torch.load(f"{emb_dir}/RN50_concept_matrix.pt", weights_only=True).float().to(device).T
    A = torch.load(args.ckpt, map_location=device, weights_only=True).float()
    assert Phi.shape[1] == A.shape[1] == len(concepts), (Phi.shape, A.shape, len(concepts))
    C = torch.load(f"{emb_dir}/RN50_classname_embs.pt", map_location=device, weights_only=True).float()
    V = F.normalize(torch.load(f"{emb_dir}/RN50_test_embeddings.pt", weights_only=True).float(), dim=1).to(device)
    test_ids = meta["test_img_ids"]
    y_cls = torch.tensor([meta["label"][i] for i in test_ids], device=device)
    seen = set(torch.load(f"{emb_dir}/splits/class_split.pt", weights_only=True)["seen_classes"])
    is_cub = torch.tensor([c in cub_concepts for c in concepts], device=device)
    spaces = {"phi": Phi, "A": A}

    # ---------------- M: 매핑 ----------------
    cmap = map_concepts(concepts)
    by_attr = defaultdict(list)
    for j, pc in cmap.items():
        by_attr[pc].append(j)
    print(f"[M] mapped concepts={len(cmap)} attributes={len(by_attr)}")
    for j, (p, c) in sorted(cmap.items(), key=lambda x: x[1]):
        print(f"    {p:10s} {c:10s} <- {concepts[j]}")

    def labels_for(img_ids, part, color):
        lab, valid = [], []
        for i in img_ids:
            pc = meta["part_color"][i]
            valid.append(part in pc)
            lab.append(pc.get(part) == color)
        return torch.tensor(lab, device=device).float(), torch.tensor(valid, device=device)

    # ---------------- E01 미리보기 ----------------
    model, preprocess, _ = load_rn50(device)
    train_ids = [i for i in meta["label"] if i not in set(test_ids)]
    V_tr = encode_images(model, preprocess, [os.path.join(cub_dir, "images", meta["path"][i]) for i in train_ids], device)
    y_tr_cls = np.array([meta["label"][i] for i in train_ids])
    cx = {s: V @ M for s, M in spaces.items()}
    e01 = []
    for (part, color), js in sorted(by_attr.items()):
        y, valid = labels_for(test_ids, part, color)
        ytr, vtr = labels_for(train_ids, part, color)
        if y[valid].sum() < 20 or (1 - y[valid]).sum() < 20 or ytr[vtr].sum() < 20:
            continue
        rec = {"part": part, "color": color, "n_pos": int(y[valid].sum()), "n_neg": int((1 - y[valid]).sum()),
               "concepts": [concepts[j] for j in js]}
        for s in spaces:
            sc = cx[s][:, js].mean(1)  # 같은 속성의 개념이 여럿이면 평균
            rec[f"{s}_auroc"] = auroc(sc[valid], y[valid])
            # 같은 종 내부 (양/음성 각 3장 이상인 종만), 이미지 수 가중 평균
            num, den = 0.0, 0
            for k in y_cls[valid].unique():
                m = valid & (y_cls == k)
                if y[m].sum() >= 3 and (1 - y[m]).sum() >= 3:
                    num += auroc(sc[m], y[m]) * int(m.sum())
                    den += int(m.sum())
            rec[f"{s}_auroc_within"] = num / den if den else float("nan")
            rec["n_within"] = den
        w, b = fit_logreg(V_tr[vtr], ytr[vtr])
        rec["probe_auroc"] = auroc((V @ w + b)[valid], y[valid])
        # 종별 출현 빈도 (train) — 종 정보만으로 얻는 수준
        freq = np.zeros(200)
        for k in range(200):
            m = (y_tr_cls == k) & vtr.cpu().numpy()
            freq[k] = ytr.cpu().numpy()[m].mean() if m.any() else 0.5
        rec["species_freq_auroc"] = auroc(torch.tensor(freq, device=device).float()[y_cls][valid]
                                          + 1e-6 * torch.rand(int(valid.sum()), device=device), y[valid])
        e01.append(rec)
    print(f"\n[E01] attributes evaluated={len(e01)}")
    print(f"    {'part':10s} {'color':8s} {'pos':>5s} {'phi':>6s} {'A':>6s} {'phi_in':>6s} {'A_in':>6s} {'probe':>6s} {'freq':>6s}")
    for r in e01:
        print(f"    {r['part']:10s} {r['color']:8s} {r['n_pos']:5d} {r['phi_auroc']:6.3f} {r['A_auroc']:6.3f} "
              f"{r['phi_auroc_within']:6.3f} {r['A_auroc_within']:6.3f} {r['probe_auroc']:6.3f} {r['species_freq_auroc']:6.3f}")
    keys = ["phi_auroc", "A_auroc", "phi_auroc_within", "A_auroc_within", "probe_auroc", "species_freq_auroc"]
    e01_mean = {k: float(np.nanmean([r[k] for r in e01])) for k in keys}
    print("    mean: " + " ".join(f"{k}={v:.3f}" for k, v in e01_mean.items()))

    # ---------------- E02 미리보기 ----------------
    e02 = {}
    for s, M in spaces.items():
        ck_all = C @ M                                   # [200, m]
        recs = []
        for (part, color), js in sorted(by_attr.items()):
            y, valid = labels_for(test_ids, part, color)
            for k in y_cls.unique().tolist():
                m = valid & (y_cls == k)
                if y[m].sum() < 3 or (1 - y[m]).sum() < 3:
                    continue
                e = cx[s][m] * ck_all[k]                    # [n_k, m] 설명 기여도
                order = e.argsort(dim=1, descending=True)
                pos_of = torch.empty_like(order)
                pos_of.scatter_(1, order, torch.arange(e.shape[1], device=device).expand_as(order))
                for j in js:
                    r = pos_of[:, j].float() + 1
                    yy = y[m].bool()
                    recs.append(dict(part=part, color=color, cls=k, concept=concepts[j],
                                     ck_sign=int(ck_all[k, j] > 0), seen=int(k in seen),
                                     rank_pos=float(r[yy].mean()), rank_neg=float(r[~yy].mean()),
                                     top10_pos=float((r[yy] <= 10).float().mean()),
                                     top10_neg=float((r[~yy] <= 10).float().mean()),
                                     n_pos=int(yy.sum()), n_neg=int((~yy).sum())))
        summ = {}
        for sign in (1, 0):
            rs = [r for r in recs if r["ck_sign"] == sign]
            if not rs:
                continue
            d = np.array([r["rank_neg"] - r["rank_pos"] for r in rs])   # >0 이면 속성 있는 이미지가 더 위
            t = np.array([r["top10_pos"] - r["top10_neg"] for r in rs])
            summ["ck_pos" if sign else "ck_neg"] = dict(
                n_groups=len(rs), mean_rank_gain=float(d.mean()), frac_rank_gain_pos=float((d > 0).mean()),
                mean_top10_gain=float(t.mean()), median_rank_pos=float(np.median([r["rank_pos"] for r in rs])))
        e02[s] = dict(summary=summ, groups=recs)
        print(f"\n[E02] {s}: " + json.dumps(summ))

    # ---------------- Top-10 라벨 점검 ----------------
    top10 = {}
    contra_attr = {j: pc for j, pc in cmap.items()}
    for s, M in spaces.items():
        ck_all = C @ M
        pred = (cx[s] @ ck_all.T).argmax(1)            # EZPC 가 설명하는 것은 자기 예측 종
        res = {}
        for name, score in (("cx_ck", lambda b, k: cx[s][b] * ck_all[k]), ("cx", lambda b, k: cx[s][b])):
            n_cub, n_attr, n_contra, n_support, tot = 0, 0, 0, 0, 0
            for b0 in range(0, len(test_ids), 512):
                b = torch.arange(b0, min(b0 + 512, len(test_ids)), device=device)
                top = score(b, pred[b]).topk(10, dim=1).indices
                n_cub += int(is_cub[top].sum())
                tot += top.numel()
                for bi, row in zip(b.tolist(), top.tolist()):
                    pc = meta["part_color"][test_ids[bi]]
                    for j in row:
                        if j in contra_attr:
                            p, c = contra_attr[j]
                            if p in pc:
                                n_attr += 1
                                n_contra += pc[p] != c
                                n_support += pc[p] == c
            res[name] = dict(frac_cub_vocab=n_cub / tot, frac_imagenet_vocab=1 - n_cub / tot,
                             attr_concepts_checkable=n_attr, frac_contradicted=n_contra / max(n_attr, 1),
                             frac_supported=n_support / max(n_attr, 1), per_image_checkable=n_attr / len(test_ids))
        top10[s] = res
        print(f"\n[top10] {s}: " + json.dumps(res))

    with open(os.path.join(args.out, "concept_attr.json"), "w") as f:
        json.dump(dict(mapping={concepts[j]: pc for j, pc in cmap.items()}, e01=e01, e01_mean=e01_mean,
                       e02={s: v["summary"] for s, v in e02.items()}, top10_check=top10), f, indent=1)
    with open(os.path.join(args.out, "e02_groups.json"), "w") as f:
        json.dump({s: v["groups"] for s, v in e02.items()}, f)
    print(f"saved to {args.out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Auxiliary: concept-to-attribute mapping, E01/E02 previews, Top-10 label check")
    add_path_args(p)
    p.add_argument("--out", default=os.path.join(out_root(), "concept_attr"),
                   help="결과 폴더 (기본값 $OUT_DIR/concept_attr)")
    p.add_argument("--device", default="cuda")
    main(resolve_paths(p, p.parse_args()))
