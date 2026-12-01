"""E00. CLIP과 EZPC는 같은 답을 내는가?

같은 CUB 테스트 이미지 임베딩 v_x와 같은 종 문장 임베딩 t_k("a photo of {종}")를
CLIP(v_x t_k^T)과 EZPC(v_x A A^T t_k^T)에 넣고 예측 일치율과 분류 정확도를 비교한다.
A=Φ(학습 전 개념 행렬)도 함께 넣어 학습 전후를 대조한다.

후보 집합
  - gzsl : 200종 전체를 후보로 예측 (제안서의 주 설정). 결과는 seen 160종 / unseen 40종 / 전체로 나눈다.
  - zsl  : seen 이미지는 seen 160종, unseen 이미지는 unseen 40종만 후보 (원 논문 표 재현용 보조 설정).

임베딩 출처
  - official : EZPC 저자가 공개한 RN50 임베딩 (원 논문 수치를 그대로 재현하는 주 결과)
  - ours     : 원본 CUB 이미지에서 CLIP RN50으로 직접 다시 추출한 임베딩 (재현성 확인, 이미지 ID 정렬 확인)
"""
import argparse
import csv
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# EZPC 저장소 README의 CUB / RN50 / λ=5 체크포인트 GZSL 수치
PAPER_GZSL = {"seen": 0.457, "unseen": 0.473, "hmean": 0.465}


# ============================================================
# CUB 메타데이터
# ============================================================
def read_cub_meta(cub_root):
    root = Path(cub_root)

    def read_pairs(name):
        with open(root / name) as f:
            return [line.split() for line in f if line.strip()]

    paths = {int(i): p for i, p in read_pairs("images.txt")}
    labels = {int(i): int(c) - 1 for i, c in read_pairs("image_class_labels.txt")}
    is_train = {int(i): int(t) for i, t in read_pairs("train_test_split.txt")}

    # extract_clip_features.py의 CUBDataset과 같은 순서: train_test_split.txt 줄 순서(이미지 ID 오름차순)
    train_ids = [i for i, t in is_train.items() if t == 1]
    test_ids = [i for i, t in is_train.items() if t == 0]
    return paths, labels, train_ids, test_ids


def load_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line.rstrip("\n") for line in f]


def load_concept_names(config_dir):
    # utils._load_concept_names와 동일: CUB 개념 + ImageNet 개념, 중복 제거 후 정렬
    names = load_lines(Path(config_dir) / "cub_filtered.txt")
    names += load_lines(Path(config_dir) / "imagenet_filtered.txt")
    return sorted(set(names))


# ============================================================
# CLIP RN50 임베딩 추출
# ============================================================
class CUBImages(Dataset):
    def __init__(self, cub_root, rel_paths, preprocess):
        self.root = Path(cub_root) / "images"
        self.rel_paths = rel_paths
        self.preprocess = preprocess

    def __len__(self):
        return len(self.rel_paths)

    def __getitem__(self, idx):
        img = Image.open(self.root / self.rel_paths[idx]).convert("RGB")
        return self.preprocess(img)


@torch.no_grad()
def extract_image_embs(model, preprocess, cub_root, rel_paths, device, batch_size, num_workers):
    loader = DataLoader(CUBImages(cub_root, rel_paths, preprocess), batch_size=batch_size,
                        shuffle=False, num_workers=num_workers)
    embs = [model.encode_image(x.to(device)).float().cpu() for x in loader]
    return F.normalize(torch.cat(embs), dim=1)


@torch.no_grad()
def encode_texts(model, texts, device, batch_size=512):
    import clip
    embs = []
    for i in range(0, len(texts), batch_size):
        tokens = clip.tokenize(texts[i:i + batch_size]).to(device)
        embs.append(model.encode_text(tokens).float().cpu())
    return F.normalize(torch.cat(embs), dim=1)


# ============================================================
# 지표
# ============================================================
def spearman_rows(a, b):
    ra = a.argsort(dim=1).argsort(dim=1).float()
    rb = b.argsort(dim=1).argsort(dim=1).float()
    ra = ra - ra.mean(dim=1, keepdim=True)
    rb = rb - rb.mean(dim=1, keepdim=True)
    return (ra * rb).sum(1) / torch.sqrt((ra * ra).sum(1) * (rb * rb).sum(1)).clamp_min(1e-8)


def kendall_topk_rows(clip_logits, other_logits, topk=50, chunk=1024):
    # utils.kendall_tau_topk_from_logits와 동일 (CLIP 상위 k개 클래스 안에서의 순위 일치)
    k = min(topk, clip_logits.shape[1])
    iu = torch.triu_indices(k, k, offset=1)
    out = []
    for s in range(0, clip_logits.shape[0], chunk):
        c, o = clip_logits[s:s + chunk], other_logits[s:s + chunk]
        idx = torch.topk(c, k=k, dim=1).indices
        cr = torch.gather(c, 1, idx).argsort(1).argsort(1)
        orr = torch.gather(o, 1, idx).argsort(1).argsort(1)
        dc = (cr.unsqueeze(2) - cr.unsqueeze(1))[:, iu[0], iu[1]]
        do = (orr.unsqueeze(2) - orr.unsqueeze(1))[:, iu[0], iu[1]]
        out.append(1.0 - 2.0 * ((dc * do) < 0).float().sum(1) / (k * (k - 1) / 2.0))
    return torch.cat(out)


def kl_rows(p_logits, q_logits):
    # utils.kl_div_from_logits와 동일 (온도 1, 코사인 유사도를 그대로 logit으로 사용)
    p = F.softmax(p_logits, dim=1)
    q = F.softmax(q_logits, dim=1)
    return (p * (p.clamp_min(1e-12).log() - q.clamp_min(1e-12).log())).sum(1)


def rank_of(logits, idx):
    # idx 클래스가 logits에서 몇 위인지 (1위 = 1)
    target = logits.gather(1, idx.view(-1, 1))
    return (logits > target).sum(1) + 1


def top1_margin(logits):
    top2 = logits.topk(2, dim=1).values
    return top2[:, 0] - top2[:, 1]


def mcnemar_exact(b, c):
    # 두 모델 중 한쪽만 맞힌 이미지 수 b, c에 대한 양측 정확 이항 검정
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def bootstrap_ci(stat_fn, n, n_boot, rng, alpha=0.05):
    idx = rng.integers(0, n, size=(n_boot, n))
    vals = stat_fn(idx)
    return [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))]


def compare(clip_logits, other_logits, labels, n_boot, rng, kendall_topk):
    """CLIP과 다른 모델(EZPC 또는 A=Φ)의 예측 비교 지표."""
    cp = clip_logits.argmax(1)
    op = other_logits.argmax(1)
    c_ok = (cp == labels).numpy()
    o_ok = (op == labels).numpy()
    agree = (cp == op).numpy()
    n = len(labels)

    both = int((c_ok & o_ok).sum())
    clip_only = int((c_ok & ~o_ok).sum())
    other_only = int((~c_ok & o_ok).sum())
    neither = int((~c_ok & ~o_ok).sum())
    # 둘 다 틀렸지만 같은 오답을 낸 이미지
    same_wrong = int((~c_ok & ~o_ok & agree).sum())

    k5 = min(5, clip_logits.shape[1])
    c5 = clip_logits.topk(k5, dim=1).indices
    o5 = other_logits.topk(k5, dim=1).indices
    top5_overlap = (c5.unsqueeze(2) == o5.unsqueeze(1)).any(2).float().sum(1) / k5

    dis = ~agree
    res = {
        "n": n,
        "acc_clip": float(c_ok.mean()),
        "acc_other": float(o_ok.mean()),
        "acc_diff_other_minus_clip": float(o_ok.mean() - c_ok.mean()),
        "top1_agreement": float(agree.mean()),
        "contingency": {"both_correct": both, "clip_only_correct": clip_only,
                        "other_only_correct": other_only, "both_wrong": neither,
                        "both_wrong_same_pred": same_wrong},
        "mcnemar_p": mcnemar_exact(clip_only, other_only),
        "n_disagree": int(dis.sum()),
        "disagree_acc_clip": float(c_ok[dis].mean()) if dis.any() else float("nan"),
        "disagree_acc_other": float(o_ok[dis].mean()) if dis.any() else float("nan"),
        # CLIP이 맞힌 이미지 중 다른 모델도 같은 답 / CLIP이 틀린 이미지 중 같은 오답
        "agree_given_clip_correct": float(agree[c_ok].mean()) if c_ok.any() else float("nan"),
        "agree_given_clip_wrong": float(agree[~c_ok].mean()) if (~c_ok).any() else float("nan"),
        "top5_overlap": float(top5_overlap.mean()),
        "spearman": float(spearman_rows(clip_logits, other_logits).mean()),
        f"kendall_top{kendall_topk}": float(kendall_topk_rows(clip_logits, other_logits, kendall_topk).mean()),
        "kl_clip_to_other": float(kl_rows(clip_logits, other_logits).mean()),
        "median_rank_of_clip_top1_in_other": float(rank_of(other_logits, cp).float().median()),
        # 예측이 소수 종으로 쏠리는지 확인
        "n_unique_pred_clip": int(cp.unique().numel()),
        "n_unique_pred_other": int(op.unique().numel()),
        "max_pred_share_other": float(op.bincount().max() / n),
    }
    if n_boot > 0:
        c_f, o_f, a_f = c_ok.astype(np.float64), o_ok.astype(np.float64), agree.astype(np.float64)
        res["ci95"] = {
            "acc_clip": bootstrap_ci(lambda i: c_f[i].mean(1), n, n_boot, rng),
            "acc_other": bootstrap_ci(lambda i: o_f[i].mean(1), n, n_boot, rng),
            "acc_diff_other_minus_clip": bootstrap_ci(lambda i: o_f[i].mean(1) - c_f[i].mean(1), n, n_boot, rng),
            "top1_agreement": bootstrap_ci(lambda i: a_f[i].mean(1), n, n_boot, rng),
        }
    return res


def margin_bins(clip_logits, other_logits, labels, n_bins=5):
    """CLIP의 1·2위 점수 차(확신도) 구간별 일치율과 정확도."""
    m = top1_margin(clip_logits).numpy()
    cp = clip_logits.argmax(1).numpy()
    op = other_logits.argmax(1).numpy()
    y = labels.numpy()
    edges = np.quantile(m, np.linspace(0, 1, n_bins + 1))
    b = np.clip(np.searchsorted(edges, m, side="right") - 1, 0, n_bins - 1)
    rows = []
    for i in range(n_bins):
        s = b == i
        rows.append({"bin": i + 1, "margin_lo": float(edges[i]), "margin_hi": float(edges[i + 1]),
                     "n": int(s.sum()), "top1_agreement": float((cp[s] == op[s]).mean()),
                     "acc_clip": float((cp[s] == y[s]).mean()), "acc_other": float((op[s] == y[s]).mean())})
    return rows


# ============================================================
# 평가
# ============================================================
def logits_for(embs, class_embs, A):
    clip_logits = embs @ class_embs.T
    if A is None:
        return clip_logits
    return (embs @ A) @ (A.T @ class_embs.T)


def evaluate_source(embs, labels, seen_mask, class_embs, models, seen_classes, unseen_classes,
                    n_boot, seed, kendall_topk):
    """한 임베딩 출처에 대해 gzsl/zsl × seen/unseen/all × 모델별 지표를 계산한다."""
    rng = np.random.default_rng(seed)
    out = {"gzsl": {}, "zsl": {}}
    groups = {"seen": seen_mask, "unseen": ~seen_mask, "all": torch.ones_like(seen_mask)}

    # gzsl: 200종 전체 후보
    full = {name: logits_for(embs, class_embs, A) for name, A in models.items()}
    for g, mask in groups.items():
        y = labels[mask]
        out["gzsl"][g] = {
            "n": int(mask.sum()),
            "acc": {name: float((lg[mask].argmax(1) == y).float().mean()) for name, lg in full.items()},
            "vs_clip": {name: compare(full["clip"][mask], lg[mask], y, n_boot, rng, kendall_topk)
                        for name, lg in full.items() if name != "clip"},
        }
    acc = {g: out["gzsl"][g]["acc"] for g in ("seen", "unseen")}
    out["gzsl"]["hmean"] = {name: 2 * acc["seen"][name] * acc["unseen"][name]
                            / max(acc["seen"][name] + acc["unseen"][name], 1e-8) for name in models}
    out["gzsl"]["margin_bins_all"] = {name: margin_bins(full["clip"], lg, labels)
                                      for name, lg in full.items() if name != "clip"}

    # zsl: seen 이미지는 seen 종만, unseen 이미지는 unseen 종만 후보
    for g, cls in (("seen", seen_classes), ("unseen", unseen_classes)):
        mask = groups[g]
        local = {c: i for i, c in enumerate(cls)}
        y = torch.tensor([local[int(c)] for c in labels[mask]])
        sub = {name: logits_for(embs[mask], class_embs[cls], A) for name, A in models.items()}
        out["zsl"][g] = {
            "n": int(mask.sum()),
            "acc": {name: float((lg.argmax(1) == y).float().mean()) for name, lg in sub.items()},
            "vs_clip": {name: compare(sub["clip"], lg, y, 0, rng, kendall_topk)
                        for name, lg in sub.items() if name != "clip"},
        }
    return out, full


def per_class_rows(full, labels, seen_set, classnames):
    cp, ep, pp = (full[k].argmax(1) for k in ("clip", "ezpc", "phi"))
    rows = []
    for c in range(len(classnames)):
        s = labels == c
        n = int(s.sum())
        rows.append({
            "class_id": c, "class_name": classnames[c], "group": "seen" if c in seen_set else "unseen", "n": n,
            "acc_clip": float((cp[s] == c).float().mean()), "acc_ezpc": float((ep[s] == c).float().mean()),
            "acc_phi": float((pp[s] == c).float().mean()), "agree_clip_ezpc": float((cp[s] == ep[s]).float().mean()),
            # 다른 종의 이미지를 이 종으로 예측한 수 (예측 쏠림 확인)
            "n_pred_as_clip": int((cp == c).sum()), "n_pred_as_ezpc": int((ep == c).sum()),
        })
    return rows


def per_image_rows(full, labels, seen_mask, img_ids, rel_paths, classnames):
    cl, ez, ph = full["clip"], full["ezpc"], full["phi"]
    cp, ep, pp = cl.argmax(1), ez.argmax(1), ph.argmax(1)
    cols = {
        "clip_rank_of_label": rank_of(cl, labels), "ezpc_rank_of_label": rank_of(ez, labels),
        "ezpc_rank_of_clip_pred": rank_of(ez, cp), "clip_rank_of_ezpc_pred": rank_of(cl, ep),
        "clip_margin": top1_margin(cl), "ezpc_margin": top1_margin(ez),
    }
    rows = []
    for i in range(len(labels)):
        y = int(labels[i])
        rows.append({
            "img_id": img_ids[i] if img_ids is not None else "",
            "rel_path": rel_paths[i] if rel_paths is not None else "",
            "label": y, "class_name": classnames[y], "group": "seen" if bool(seen_mask[i]) else "unseen",
            "clip_pred": int(cp[i]), "ezpc_pred": int(ep[i]), "phi_pred": int(pp[i]),
            "clip_correct": int(cp[i] == y), "ezpc_correct": int(ep[i] == y), "phi_correct": int(pp[i] == y),
            "agree_clip_ezpc": int(cp[i] == ep[i]), "agree_clip_phi": int(cp[i] == pp[i]),
            **{k: (round(float(v[i]), 6) if v.dtype.is_floating_point else int(v[i])) for k, v in cols.items()},
        })
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# ============================================================
# 요약 리포트
# ============================================================
def fmt_ci(r, key):
    lo, hi = r["ci95"][key]
    return f"{r[key]:.4f} [{lo:.4f}, {hi:.4f}]"


def summary_markdown(results):
    L = ["# E00 결과 요약: CLIP과 EZPC는 같은 답을 내는가?", ""]
    chk = results["checks"]
    L += ["## 입력 확인", "",
          f"- 개념 수 m = {chk['n_concepts']} (설정 파일 기준 {chk['n_concept_names']}), 임베딩 차원 d = {chk['dim']}",
          f"- 테스트 이미지 {chk['n_test']}장 (seen {chk['n_seen_test']} / unseen {chk['n_unseen_test']}), "
          f"seen 160종·unseen 40종",
          f"- ‖A−Φ^T‖_F / ‖Φ‖_F = {chk['A_rel_change']:.4f}, 개념별 cos(A_j, Φ_j) 평균 "
          f"{chk['cos_A_phi']['mean']:.4f} (5–95%: {chk['cos_A_phi']['p05']:.4f}–{chk['cos_A_phi']['p95']:.4f})"]
    if "alignment" in chk:
        a = chk["alignment"]
        L += [f"- 공개 임베딩과 직접 추출 임베딩 정렬: 라벨 일치 {a['labels_match']}, "
              f"이미지별 코사인 평균 {a['cos_mean']:.4f} / 최소 {a['cos_min']:.4f}, "
              f"종 문장 임베딩 코사인 최소 {a['text_cos_min']:.4f}"]
        if "n_nn_mismatch" in a:
            L += [f"- 최근접 검증: 공개 임베딩 i의 최근접 직접 추출 임베딩이 i번째인 비율 {a['nn_identity_rate']:.4f} "
                  f"(불일치 {a['n_nn_mismatch']}장), 자기 코사인 − 최대 타 이미지 코사인 최소 "
                  f"{a['self_minus_best_other_min']:.4f}, 저코사인 20장 이미지 모드 {a['low_cos_modes']}"]
    L.append(f"- 이미지 ID 매핑: {chk.get('img_id_alignment', '-')}")
    L.append("")

    for src, res in results["sources"].items():
        gz = res["gzsl"]
        L += [f"## 임베딩 출처: {src}", "", "### 200종 전체 후보 (GZSL, 주 설정)", "",
              "| 집합 | n | CLIP 정확도 | EZPC 정확도 | A=Φ 정확도 | CLIP–EZPC 일치율 | CLIP–Φ 일치율 |",
              "|---|---|---|---|---|---|---|"]
        for g in ("seen", "unseen", "all"):
            r = gz[g]
            e, p = r["vs_clip"]["ezpc"], r["vs_clip"]["phi"]
            L.append(f"| {g} | {r['n']} | {fmt_ci(e, 'acc_clip')} | {fmt_ci(e, 'acc_other')} | "
                     f"{fmt_ci(p, 'acc_other')} | {fmt_ci(e, 'top1_agreement')} | {fmt_ci(p, 'top1_agreement')} |")
        e, p = gz["all"]["vs_clip"]["ezpc"], gz["all"]["vs_clip"]["phi"]
        L += ["", f"예측된 서로 다른 종 수 (전체 200종 중): CLIP {e['n_unique_pred_clip']} / "
                  f"EZPC {e['n_unique_pred_other']} / A=Φ {p['n_unique_pred_other']} "
                  f"(가장 많이 예측된 한 종의 비율: EZPC {e['max_pred_share_other']:.3f}, A=Φ {p['max_pred_share_other']:.3f})"]
        hm = gz["hmean"]
        L += ["", f"조화평균 H: CLIP {hm['clip']:.4f} / EZPC {hm['ezpc']:.4f} / A=Φ {hm['phi']:.4f} "
                  f"(논문 EZPC: seen {PAPER_GZSL['seen']}, unseen {PAPER_GZSL['unseen']}, H {PAPER_GZSL['hmean']})", ""]

        L += ["### CLIP–EZPC 이미지별 대조 (GZSL)", "",
              "| 집합 | 둘 다 정답 | CLIP만 정답 | EZPC만 정답 | 둘 다 오답 (같은 오답) | McNemar p | "
              "정확도 차 EZPC−CLIP [95% CI] | 불일치 이미지 수 | 불일치 중 CLIP/EZPC 정답률 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for g in ("seen", "unseen", "all"):
            e = gz[g]["vs_clip"]["ezpc"]
            c = e["contingency"]
            L.append(f"| {g} | {c['both_correct']} | {c['clip_only_correct']} | {c['other_only_correct']} | "
                     f"{c['both_wrong']} ({c['both_wrong_same_pred']}) | {e['mcnemar_p']:.3g} | "
                     f"{fmt_ci(e, 'acc_diff_other_minus_clip')} | {e['n_disagree']} | "
                     f"{e['disagree_acc_clip']:.3f} / {e['disagree_acc_other']:.3f} |")
        L += ["", "### 순위 수준 일치 (GZSL, CLIP 기준)", "",
              "KL은 EZPC 코드와 같이 온도 1(코사인 유사도를 그대로 logit으로 사용)로 계산해 값이 매우 작다.", "",
              "| 집합 | 모델 | top-5 겹침 | Spearman | Kendall@50 | KL(CLIP‖·) | EZPC에서 CLIP 1위 종의 순위(중앙값) |",
              "|---|---|---|---|---|---|---|"]
        for g in ("seen", "unseen", "all"):
            for name in ("ezpc", "phi"):
                e = gz[g]["vs_clip"][name]
                L.append(f"| {g} | {name} | {e['top5_overlap']:.4f} | {e['spearman']:.4f} | "
                         f"{e['kendall_top50']:.4f} | {e['kl_clip_to_other']:.5f} | "
                         f"{e['median_rank_of_clip_top1_in_other']:.0f} |")
        L += ["", "### CLIP 확신도(1·2위 점수 차) 5분위별 CLIP–EZPC 일치율 (GZSL, 전체)", "",
              "| 분위 | 점수 차 구간 | n | 일치율 | CLIP 정확도 | EZPC 정확도 |", "|---|---|---|---|---|---|"]
        for b in gz["margin_bins_all"]["ezpc"]:
            L.append(f"| {b['bin']} | {b['margin_lo']:.4f}–{b['margin_hi']:.4f} | {b['n']} | "
                     f"{b['top1_agreement']:.4f} | {b['acc_clip']:.4f} | {b['acc_other']:.4f} |")
        z = res["zsl"]
        L += ["", "### 보조: 그룹 내 후보만 사용 (ZSL)", "",
              "| 집합 | 후보 수 | CLIP | EZPC | A=Φ | CLIP–EZPC 일치율 |", "|---|---|---|---|---|---|"]
        for g, k in (("seen", 160), ("unseen", 40)):
            r = z[g]
            L.append(f"| {g} | {k} | {r['acc']['clip']:.4f} | {r['acc']['ezpc']:.4f} | {r['acc']['phi']:.4f} | "
                     f"{r['vs_clip']['ezpc']['top1_agreement']:.4f} |")
        L.append("")
    return "\n".join(L)


# ============================================================
# main
# ============================================================
def main(args):
    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    classnames = load_lines(Path(args.config_dir) / "cub_classes.txt")
    concept_names = load_concept_names(args.config_dir)
    assert len(classnames) == 200, len(classnames)

    # ---- 공개 임베딩·체크포인트 ----
    emb_dir = Path(args.official_root) / "CUB-200-2011" / "embeddings"
    sp = emb_dir / "splits"
    load = lambda p: torch.load(p, map_location="cpu", weights_only=True)
    class_split = load(sp / "class_split.pt")
    seen_classes = sorted(int(c) for c in class_split["seen_classes"])
    unseen_classes = sorted(int(c) for c in class_split["unseen_classes"])
    seen_set = set(seen_classes)
    assert len(seen_classes) == 160 and len(unseen_classes) == 40

    off_test = F.normalize(load(emb_dir / "RN50_test_embeddings.pt").float(), dim=1)
    off_test_y = load(emb_dir / "test_ids.pt").long()
    off_classname = F.normalize(load(emb_dir / "RN50_classname_embs.pt").float(), dim=1)
    phi = load(emb_dir / "RN50_concept_matrix.pt").float()            # (m, d)
    A = load(args.checkpoint).float()                                  # (d, m)
    assert A.shape == phi.T.shape, (A.shape, phi.shape)

    # 공개 split 파일(seen/unseen 테스트)이 전체 테스트 임베딩을 순서대로 나눈 것인지 확인
    seen_mask_off = torch.tensor([int(c) in seen_set for c in off_test_y])
    split_seen = F.normalize(load(sp / "RN50_seen_test_embs.pt").float(), dim=1)
    split_unseen = F.normalize(load(sp / "RN50_unseen_test_embs.pt").float(), dim=1)
    split_consistent = (torch.allclose(split_seen, off_test[seen_mask_off], atol=1e-3)
                        and torch.allclose(split_unseen, off_test[~seen_mask_off], atol=1e-3)
                        and torch.equal(load(sp / "seen_test_ids.pt").long(), off_test_y[seen_mask_off]))

    checks = {
        "n_concepts": phi.shape[0], "n_concept_names": len(concept_names), "dim": phi.shape[1],
        "n_test": len(off_test_y), "n_seen_test": int(seen_mask_off.sum()),
        "n_unseen_test": int((~seen_mask_off).sum()),
        "seen_classes": seen_classes, "unseen_classes": unseen_classes,
        "official_split_files_consistent": bool(split_consistent),
        "A_rel_change": float((A - phi.T).norm() / phi.norm()),
        "A_col_norm_mean": float(A.norm(dim=0).mean()),
    }
    # 개념별로 학습된 A의 열이 초기 개념 방향 Φ에서 얼마나 벗어났는지 (코사인)
    cos_a_phi = F.cosine_similarity(A.T, phi, dim=1)
    checks["cos_A_phi"] = {"mean": float(cos_a_phi.mean()), "median": float(cos_a_phi.median()),
                           "p05": float(cos_a_phi.quantile(0.05)), "p95": float(cos_a_phi.quantile(0.95))}

    # ---- CUB 메타데이터와 이미지 ID 정렬 ----
    paths, labels_by_id, train_ids, test_ids = read_cub_meta(args.cub_root)
    test_y = torch.tensor([labels_by_id[i] for i in test_ids])
    checks["official_labels_match_cub_test_order"] = bool(torch.equal(test_y, off_test_y))

    sources = {"official": (off_test, off_classname)}

    # ---- 직접 추출 (원본 이미지 → CLIP RN50) ----
    if not args.skip_extract:
        import clip
        device = args.device if torch.cuda.is_available() else "cpu"
        model, preprocess = clip.load("RN50", device=device, download_root=args.clip_cache)
        model.eval()
        all_ids = train_ids + test_ids
        t1 = time.time()
        all_embs = extract_image_embs(model, preprocess, args.cub_root, [paths[i] for i in all_ids],
                                      device, args.batch_size, args.num_workers)
        our_class = encode_texts(model, [f"a photo of {c}" for c in classnames], device)
        our_concepts = encode_texts(model, [f"a photo of {c}" for c in concept_names], device)
        checks["extract_seconds"] = round(time.time() - t1, 1)
        torch.save({"img_ids": all_ids, "labels": [labels_by_id[i] for i in all_ids],
                    "is_train": [1] * len(train_ids) + [0] * len(test_ids),
                    "image_embs": all_embs.half(), "classname_embs": our_class,
                    "concept_embs": our_concepts.half(), "concept_names": concept_names,
                    "classnames": classnames, "prompt": "a photo of {}", "backbone": "RN50"},
                   out_dir / "ours_RN50_embeddings.pt")
        our_test = all_embs[len(train_ids):]
        cos = (our_test * off_test).sum(1)
        checks["alignment"] = {
            "labels_match": checks["official_labels_match_cub_test_order"],
            "cos_mean": float(cos.mean()), "cos_min": float(cos.min()),
            "n_cos_below_0.99": int((cos < 0.99).sum()),
            "text_cos_min": float((our_class * off_classname).sum(1).min()),
            "concept_cos_min": float((F.normalize(our_concepts, dim=1) * F.normalize(phi, dim=1)).sum(1).min()),
        }
        sources["ours"] = (our_test, our_class)

        # 순서 검증: 공개 임베딩 i의 최근접 직접 추출 임베딩이 i번째(=test_ids[i])인가.
        # 코사인 최솟값 기준(이전 0.95)은 전처리 차이로 낮게 나온 이미지를 순서 오류와 구별하지 못한다.
        sim = off_test @ our_test.T                                     # (n, n)
        nn_idx = sim.argmax(1)
        idx = torch.arange(len(nn_idx))
        self_cos = sim[idx, idx]
        sim_other = sim.clone()
        sim_other[idx, idx] = -2.0
        best_other, best_other_idx = sim_other.max(1)
        n_nn_mismatch = int((nn_idx != idx).sum())
        is_perm = len(torch.unique(nn_idx)) == len(nn_idx)
        perm_labels_ok = bool(torch.equal(test_y[nn_idx], off_test_y))
        a = checks["alignment"]
        a.update({
            "nn_identity_rate": float((nn_idx == idx).float().mean()),
            "n_nn_mismatch": n_nn_mismatch,
            "nn_is_permutation": bool(is_perm),
            "nn_perm_labels_match": perm_labels_ok,
            "self_minus_best_other_min": float((self_cos - best_other).min()),
            "best_other_cos_max": float(best_other.max()),
        })
        # 코사인이 가장 낮은 이미지 20장: 원인 진단용 (흑백·CMYK 등 이미지 모드)
        low = self_cos.argsort()[:20].tolist()
        low_rows = []
        for j in low:
            p = paths[test_ids[j]]
            try:
                with Image.open(os.path.join(args.cub_root, "images", p)) as im:
                    mode, size = im.mode, list(im.size)
            except Exception as e:                                       # 진단용이므로 실패해도 계속
                mode, size = f"error: {e}", None
            low_rows.append({"pos": j, "img_id": test_ids[j], "rel_path": p, "self_cos": float(self_cos[j]),
                             "nn_pos": int(nn_idx[j]), "best_other_cos": float(best_other[j]),
                             "best_other_img_id": test_ids[int(best_other_idx[j])],
                             "mode": mode, "size": size})
        a["lowest_cos_images"] = low_rows
        a["low_cos_modes"] = {m: sum(r["mode"] == m for r in low_rows) for m in {r["mode"] for r in low_rows}}

    # 공개 임베딩 행 → CUB 이미지 ID 매핑
    official_ids = None
    if not checks["official_labels_match_cub_test_order"]:
        checks["img_id_alignment"] = "failed: labels differ"
    elif "alignment" not in checks:
        official_ids = list(test_ids)                                   # 라벨 순서만으로 판단 (추출 생략 시)
        checks["img_id_alignment"] = "labels_only"
    elif checks["alignment"]["n_nn_mismatch"] == 0:
        official_ids = list(test_ids)
        checks["img_id_alignment"] = "nn_identity"
    elif checks["alignment"]["nn_is_permutation"] and checks["alignment"]["nn_perm_labels_match"]:
        official_ids = [test_ids[int(j)] for j in nn_idx]               # 순서가 다르면 최근접 매핑 사용
        checks["img_id_alignment"] = "nn_permutation"
    else:
        checks["img_id_alignment"] = "failed: nearest neighbours not one-to-one"
    checks["img_id_alignment_ok"] = official_ids is not None
    row_ids = {"official": official_ids, "ours": list(test_ids)}       # 직접 추출분은 ID를 들고 뽑았다

    # ---- 평가 ----
    models = {"clip": None, "ezpc": A, "phi": phi.T}
    results = {"config": vars(args), "checks": checks, "sources": {}}
    for src, (embs, cls_embs) in sources.items():
        res, full = evaluate_source(embs, test_y, seen_mask_off, cls_embs, models, seen_classes,
                                    unseen_classes, args.n_boot, args.seed, args.kendall_topk)
        results["sources"][src] = res
        write_csv(out_dir / f"per_image_{src}_gzsl.csv",
                  per_image_rows(full, test_y, seen_mask_off, row_ids[src],
                                 [paths[i] for i in row_ids[src]] if row_ids[src] is not None else None,
                                 classnames))
        write_csv(out_dir / f"per_class_{src}_gzsl.csv", per_class_rows(full, test_y, seen_set, classnames))

    gz = results["sources"]["official"]["gzsl"]
    results["paper_check"] = {
        "paper": PAPER_GZSL,
        "ours": {"seen": gz["seen"]["acc"]["ezpc"], "unseen": gz["unseen"]["acc"]["ezpc"],
                 "hmean": gz["hmean"]["ezpc"]},
    }
    results["paper_check"]["reproduced_within_0.005"] = all(
        abs(results["paper_check"]["ours"][k] - PAPER_GZSL[k]) < 0.005 for k in PAPER_GZSL)
    results["elapsed_seconds"] = round(time.time() - t0, 1)

    with open(out_dir / "e00_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    md = summary_markdown(results)
    with open(out_dir / "e00_summary.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)
    print(json.dumps({"checks": {k: v for k, v in checks.items() if not k.endswith("classes")},
                      "paper_check": results["paper_check"]}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="E00: CLIP vs EZPC prediction agreement on CUB-200-2011")
    p.add_argument("--cub_root", required=True, help="CUB_200_2011 폴더 (images.txt, images/ 포함)")
    p.add_argument("--official_root", required=True, help="EZPC 공개 임베딩 폴더 (그 아래 CUB-200-2011/embeddings/)")
    p.add_argument("--checkpoint", required=True, help="EZPC CUB RN50 best_A.pth")
    p.add_argument("--config_dir", required=True, help="cub_classes.txt, cub_filtered.txt, imagenet_filtered.txt")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--clip_cache", default=None, help="CLIP 가중치 저장 위치 ($HOME 대신)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--kendall_topk", type=int, default=50)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--skip_extract", action="store_true", help="원본 이미지 재추출 생략 (공개 임베딩만 평가)")
    main(p.parse_args())
