"""E08. 학습 목표의 비중(λ)을 바꾸면 무엇이 달라지는가? (H1)

데이터(seen 160종 train 임베딩), 초기값(A=Φᵀ), 학습량(10000 epoch, lr 0.01, full batch)을 고정하고
예측 보존 loss의 가중치 λ만 바꿔 A를 다시 학습한다. 각 λ에서
  (1) E00 지표: CLIP–EZPC 예측 일치율, GZSL 정확도 (e00_agreement.evaluate_source 재사용)
  (2) 속성 지표: 매핑된 개념의 이미지 개념 점수 c_x = v_x A[:, j]가 CUB 속성 유무를 구별하는 AUROC
      (전체 / 같은 종 내부 / seen·unseen 종 / hard-negative). 라벨 기준과 집계가 E01의 종 내부 AUROC와 다르므로
      값은 λ끼리만 비교한다.
  (3) A가 Φ에서 벗어난 정도
를 함께 재서, 예측을 잘 보존할수록 속성 구별력이 떨어지는지(trade-off) 확인한다.
비교 대상: A=Φᵀ(학습 전), 공개 체크포인트(λ=5), 종별 속성 빈도 기준선, v_x 위 선형 분류기.
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import attr_eval as AE                                               # noqa: E402
from e00_agreement import (evaluate_source, load_concept_names, load_lines,  # noqa: E402
                           read_cub_meta)
from ezpc_train import train_A                                       # noqa: E402

PAPER_H = 0.465


def write_csv(path, rows):
    """행마다 열이 달라도 되는 CSV 저장 (열 = 모든 행 키의 합집합, 처음 나온 순서)."""
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def lam_name(lam):
    return f"lam_{lam:g}"


# ============================================================
# 집계
# ============================================================
def target_means(per_concept, key, targets):
    """개념별 값 → 타깃(속성)별 평균. 같은 속성에 대응하는 개념 여러 개가 가중치를 더 받지 않도록 속성 단위로 모은다."""
    out = {}
    for t in targets:
        v = [r[key] for r in per_concept if r["target"] == t and np.isfinite(r[key])]
        out[t] = float(np.mean(v)) if v else float("nan")
    return out


def cluster_ci(values, n_boot, rng, alpha=0.05):
    """속성 단위 값의 평균과 bootstrap 95% CI (속성을 재표집)."""
    v = np.array([x for x in values if np.isfinite(x)])
    if len(v) == 0:
        return float("nan"), [float("nan"), float("nan")], 0
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    m = v[idx].mean(1)
    return float(v.mean()), [float(np.quantile(m, alpha / 2)), float(np.quantile(m, 1 - alpha / 2))], len(v)


def paired_delta(a, b, n_boot, rng):
    """속성별 (a−b)의 평균, bootstrap CI, Wilcoxon 부호순위 p."""
    from scipy.stats import wilcoxon
    keys = [k for k in a if np.isfinite(a[k]) and np.isfinite(b.get(k, np.nan))]
    d = np.array([a[k] - b[k] for k in keys])
    mean, ci, n = cluster_ci(d, n_boot, rng)
    try:
        p = float(wilcoxon(d).pvalue) if n > 0 and np.any(d != 0) else 1.0
    except ValueError:
        p = float("nan")
    return {"mean": mean, "ci95": ci, "n": n, "wilcoxon_p": p, "n_neg": int((d < 0).sum()), "n_pos": int((d > 0).sum())}


# ============================================================
# 속성 평가
# ============================================================
def attribute_eval(models, test_embs, test_y, seen_set, mapping, P, V, attr_names, phi, min_each):
    """models: {name: A (d,m)} → 개념별 행 목록."""
    seen_img = np.array([int(c) in seen_set for c in test_y])
    idxs = [r["concept_idx"] for r in mapping]
    rows = []
    for name, A in models.items():
        S = (test_embs @ A[:, idxs]).numpy()                          # (n, J) 이미지 개념 점수 c_x
        cos = F.cosine_similarity(A[:, idxs].T, phi[idxs], dim=1).numpy()
        for k, r in enumerate(mapping):
            ids = [int(a) for a in r["attr_ids"].split("|")]
            y, valid = AE.target_labels(P, V, ids)
            s = S[:, k]
            within, n_cls = AE.auroc_within_class(s[valid], y[valid], test_y[valid], min_each)
            hn = AE.hardneg_mask(P, V, ids, attr_names)
            if hn is not None and hn.sum() >= 20 and y[valid].sum() >= 20:
                m = (valid & y) | hn
                hard = AE.auroc(s[m], y[m])
            else:
                hard = float("nan")
            rows.append({
                "model": name, "concept": r["concept"], "target": r["target"],
                "auroc_overall": AE.auroc(s[valid], y[valid]),
                "auroc_within": within, "n_cls_within": n_cls,
                "auroc_seen": AE.auroc(s[valid & seen_img], y[valid & seen_img]),
                "auroc_unseen": AE.auroc(s[valid & ~seen_img], y[valid & ~seen_img]),
                "auroc_hardneg": hard, "n_hardneg": int(hn.sum()) if hn is not None else 0,
                "cos_A_phi": float(cos[k]),
            })
    return rows


def resolve_probe_train(emb_dir, ours_path, train_ids, labels_by_id, load, checks):
    """선형 분류기 학습용 (train 임베딩, CUB 이미지 ID).
    공개 RN50_train_embeddings.pt는 순서가 섞여 저장되어 있어(train_ids.pt = 섞인 순서의 라벨) 위치로 ID를 붙일 수 없다.
      1) 공개 파일이 CUB 순서이면 그대로 사용
      2) 아니면 E00이 직접 추출한 train 임베딩(이미지 ID 포함)과 같은 종 안 최근접 매칭으로 ID 복원 (일대일·cos>0.8 확인)
      3) 실패하면 E00 직접 추출 임베딩으로 학습"""
    cub_y = torch.tensor([labels_by_id[i] for i in train_ids])
    x = y = None
    try:
        x = F.normalize(load(emb_dir / "RN50_train_embeddings.pt").float(), dim=1)
        y = load(emb_dir / "train_ids.pt").long()
    except FileNotFoundError as e:
        checks["train_alignment_note"] = f"official train missing: {e}"
    if x is not None and torch.equal(y, cub_y):
        checks["train_alignment"] = "official_in_cub_order"
        return x, list(train_ids)
    if ours_path and Path(ours_path).exists():
        o = torch.load(ours_path, map_location="cpu", weights_only=False)        # E00 산출물 (직접 만든 파일)
        is_tr = torch.tensor(o["is_train"]).bool()
        ox = F.normalize(o["image_embs"].float()[is_tr], dim=1)
        oids = [int(i) for i, t in zip(o["img_ids"], o["is_train"]) if t == 1]
        oy = torch.tensor([labels_by_id[i] for i in oids])
        if x is not None and len(y) == len(oids):
            sim = x @ ox.T
            sim[y.view(-1, 1) != oy.view(1, -1)] = -2.0                       # 같은 종 안에서만 매칭
            best, nn = sim.max(1)
            n_unique = len(torch.unique(nn))
            checks["train_alignment_nn"] = {"n": len(nn), "n_unique": n_unique, "cos_min": float(best.min()),
                                            "cos_mean": float(best.mean())}
            if n_unique == len(nn) and float(best.min()) > 0.8:
                checks["train_alignment"] = "official_nn_matched_to_E00_ids"
                return x, [oids[j] for j in nn.tolist()]
        checks["train_alignment"] = "E00_ours_embeddings"
        return ox, oids
    checks["train_alignment"] = "unavailable"
    return None, None


def baseline_eval(targets, test_y, P, V, train_ids, labels_by_id, present, visible,
                  probe_x, probe_ids, test_x, probe_steps, device):
    """λ와 무관한 기준선 (타깃별 AUROC).
    species_prior: train 이미지의 종별 속성 출현 빈도, test 이미지 점수 = 정답 종의 빈도 (CUB 메타데이터만 사용)
    linear_probe : train 임베딩 위 로지스틱 회귀, 공개 test 임베딩에서 평가"""
    ids_of = {t: [int(a) for a in t_ids.split("|")] for t, t_ids in targets.items()}
    tl = list(ids_of)
    out = {"species_prior": {}, "linear_probe": {}}
    train_y = np.array([labels_by_id[i] for i in train_ids])
    P_tr, V_tr = AE.attr_matrices(train_ids, present, visible)
    for t in tl:
        y, valid = AE.target_labels(P, V, ids_of[t])
        prior = AE.species_prior_scores(train_y, P_tr, V_tr, test_y, ids_of[t])
        out["species_prior"][t] = {"auroc_overall": AE.auroc(prior[valid], y[valid]),
                                   "auroc_within": 0.5}              # 종 안에서는 상수 → 0.5
    if probe_x is None:
        return out
    P_p, V_p = AE.attr_matrices(probe_ids, present, visible)
    Y_tr = np.stack([AE.target_labels(P_p, V_p, ids_of[t])[0] for t in tl], 1)
    M_tr = np.stack([AE.target_labels(P_p, V_p, ids_of[t])[1] for t in tl], 1)
    probe = AE.linear_probe_scores(probe_x, Y_tr, M_tr, test_x, steps=probe_steps, device=device)
    for k, t in enumerate(tl):
        y, valid = AE.target_labels(P, V, ids_of[t])
        within, _ = AE.auroc_within_class(probe[valid, k], y[valid], test_y[valid])
        out["linear_probe"][t] = {"auroc_overall": AE.auroc(probe[valid, k], y[valid]), "auroc_within": within}
    return out


# ============================================================
# 요약
# ============================================================
def fmt(x, nd=4):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def fmt_ci(m, ci, nd=4):
    return f"{fmt(m, nd)} [{fmt(ci[0], nd)}, {fmt(ci[1], nd)}]"


def summary_markdown(res):
    L = ["# E08 결과 요약: 학습 목표의 비중(λ)을 바꾸면 무엇이 달라지는가?", ""]
    c = res["checks"]
    L += ["## 확인", "",
          f"- 개념 수 m = {c['n_concepts']}, Φ 행 노름 범위 {c['phi_row_norm_min']:.4f}–{c['phi_row_norm_max']:.4f}, "
          f"seen train {c['n_seen_train']}장, test {c['n_test']}장",
          f"- 학습: {c['epochs']} epoch, lr {c['lr']}, batch {c['batch_size']}, seed {c['seed']}",
          f"- λ=0 → A=Φᵀ(열 정규화) 확인: max|A−norm(Φ)ᵀ| = {fmt(c.get('lam0_max_abs_diff_phi_normalized'), 7)}, "
          f"max|A−Φᵀ| = {fmt(c.get('lam0_max_abs_diff_phi'), 6)} "
          f"(통과 {c.get('lam0_equals_phi')})",
          f"- λ=5 재학습 vs 공개 A: 열 cos 평균 {fmt(c.get('lam5_vs_official_cos_mean'))}, "
          f"H 재학습 {fmt(c.get('lam5_H'))} / 공개 {fmt(c.get('official_H'))} / 논문 {PAPER_H} "
          f"(재현 통과 {c.get('lam5_reproduces_official')})",
          f"- 속성 매핑: 후보 {c['n_map_candidates']}개 개념 → 사용 {c['n_map_used']}개 개념 / {c['n_targets']}개 속성 "
          f"(test 양성·음성 각 ≥{c['min_pos']}장), 매핑 출처 {c['map_source']}",
          f"- 선형 분류기 train 임베딩: {c.get('train_alignment')} {c.get('train_alignment_nn', '')}", ""]

    L += ["## λ별 주 결과 (GZSL 200종 후보, 속성 AUROC는 속성 단위 평균 [속성 bootstrap 95% CI])", "",
          "| 모델 | H | seen | unseen | CLIP–EZPC 일치율 | KL | ‖A−Φ‖/‖Φ‖ | cos(A_j,Φ_j) 매핑 개념 | "
          "AUROC 전체 | AUROC 종 내부 | AUROC hard-neg |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res["per_model"]:
        L.append(f"| {r['model']} | {fmt(r['H'])} | {fmt(r['acc_seen'])} | {fmt(r['acc_unseen'])} | "
                 f"{fmt_ci(r['top1_agree'], r['top1_agree_ci'])} | {fmt(r['kl'], 5)} | {fmt(r['A_rel_change'])} | "
                 f"{fmt(r['cos_A_phi_mapped'])} | {fmt_ci(r['auroc_overall'], r['auroc_overall_ci'])} | "
                 f"{fmt_ci(r['auroc_within'], r['auroc_within_ci'])} | {fmt(r['auroc_hardneg'])} |")
    L += ["", "## λ=0 대비 속성별 AUROC 변화 (paired, 속성 bootstrap CI, Wilcoxon)", "",
          "| 모델 | ΔAUROC 전체 [95% CI] | p | 감소/증가 속성 수 | ΔAUROC 종 내부 [95% CI] | p | 감소/증가 속성 수 |",
          "|---|---|---|---|---|---|---|"]
    for r in res["per_model"]:
        d1, d2 = r.get("delta_overall_vs_lam0"), r.get("delta_within_vs_lam0")
        if not d1:
            continue
        L.append(f"| {r['model']} | {fmt_ci(d1['mean'], d1['ci95'])} | {fmt(d1['wilcoxon_p'], 3)} | "
                 f"{d1['n_neg']}/{d1['n_pos']} | {fmt_ci(d2['mean'], d2['ci95'])} | {fmt(d2['wilcoxon_p'], 3)} | "
                 f"{d2['n_neg']}/{d2['n_pos']} |")
    L += ["", "## seen / unseen 종으로 나눈 AUROC (전체)", "", "| 모델 | seen 종 이미지 | unseen 종 이미지 |", "|---|---|---|"]
    for r in res["per_model"]:
        L.append(f"| {r['model']} | {fmt(r['auroc_seen'])} | {fmt(r['auroc_unseen'])} |")
    b = res["baselines"]
    L += ["", "## λ와 무관한 기준선 (속성 단위 평균)", ""]
    for name, d in b.items():
        if d:
            L.append(f"- {name}: AUROC 전체 {fmt(d['auroc_overall'])}, 종 내부 {fmt(d['auroc_within'])}")
    t = res["tradeoff"]
    L += ["", "## Trade-off (λ 학습 모델만, Spearman ρ)", "",
          f"- ρ(λ, 일치율) = {fmt(t['rho_lambda_agree'], 3)}, ρ(λ, AUROC 전체) = {fmt(t['rho_lambda_auroc_overall'], 3)}, "
          f"ρ(λ, AUROC 종 내부) = {fmt(t['rho_lambda_auroc_within'], 3)}",
          f"- ρ(일치율, AUROC 전체) = {fmt(t['rho_agree_auroc_overall'], 3)}, "
          f"ρ(일치율, AUROC 종 내부) = {fmt(t['rho_agree_auroc_within'], 3)}",
          f"- λ 증가에 따른 단조성: 일치율 {t['agree_monotone']}, AUROC 전체 {t['auroc_overall_monotone']}, "
          f"AUROC 종 내부 {t['auroc_within_monotone']}",
          "", "점 8개의 순위상관이므로 기술 통계로만 읽고, 판정은 위의 λ=0 대비 paired 비교와 함께 본다.", ""]
    return "\n".join(L)


def monotone(xs):
    d = np.diff(np.asarray(xs, dtype=float))
    if np.all(d >= -1e-9):
        return "증가"
    if np.all(d <= 1e-9):
        return "감소"
    return "비단조"


def plot_tradeoff(per_model, lam_models, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:                                           # 그림은 부가 산출물
        return f"skipped: {e}"
    rows = {r["model"]: r for r in per_model}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in ((axes[0], "auroc_overall", "AUROC (all images)"),
                           (axes[1], "auroc_within", "AUROC (within species)")):
        xs = [rows[m]["top1_agree"] for m in lam_models]
        ys = [rows[m][key] for m in lam_models]
        ax.plot(xs, ys, "o-", color="#3366aa")
        for m, x, y in zip(lam_models, xs, ys):
            ax.annotate(m.replace("lam_", "λ="), (x, y), textcoords="offset points", xytext=(4, 4), fontsize=8)
        if "official_5" in rows:
            ax.plot(rows["official_5"]["top1_agree"], rows["official_5"][key], "s", color="#cc5533", label="official λ=5")
            ax.legend(fontsize=8)
        ax.set_xlabel("CLIP–EZPC top-1 agreement")
        ax.set_ylabel(title)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return "ok"


# ============================================================
# main
# ============================================================
def main(args):
    t0 = time.time()
    out = Path(args.out_dir)
    (out / "ckpt").mkdir(parents=True, exist_ok=True)
    lambdas = [float(x) for x in args.lambdas.split(",")]
    device = args.device if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)

    # ---- 공개 임베딩 (E00과 동일) ----
    classnames = load_lines(Path(args.config_dir) / "cub_classes.txt")
    concept_names = load_concept_names(args.config_dir)
    emb_dir = Path(args.official_root) / "CUB-200-2011" / "embeddings"
    sp = emb_dir / "splits"
    load = lambda p: torch.load(p, map_location="cpu", weights_only=True)
    class_split = load(sp / "class_split.pt")
    seen_classes = sorted(int(c) for c in class_split["seen_classes"])
    unseen_classes = sorted(int(c) for c in class_split["unseen_classes"])
    seen_set = set(seen_classes)

    test_embs = F.normalize(load(emb_dir / "RN50_test_embeddings.pt").float(), dim=1)
    test_y_t = load(emb_dir / "test_ids.pt").long()
    class_embs = F.normalize(load(emb_dir / "RN50_classname_embs.pt").float(), dim=1)
    phi = load(emb_dir / "RN50_concept_matrix.pt").float()               # (m, d)
    A_off = load(args.checkpoint).float()                                  # (d, m)
    seen_train = load(sp / "RN50_seen_train_embs.pt").float()
    assert len(classnames) == 200 and A_off.shape == phi.T.shape

    phi_norm = phi.norm(dim=1)
    checks = {"n_concepts": phi.shape[0], "n_concept_names": len(concept_names), "n_test": len(test_y_t),
              "n_seen_train": seen_train.shape[0], "epochs": args.epochs, "lr": args.lr,
              "batch_size": args.batch_size, "seed": args.seed, "lambdas": lambdas,
              "phi_row_norm_min": float(phi_norm.min()), "phi_row_norm_max": float(phi_norm.max())}

    # ---- CUB 메타데이터, 이미지 ID 정렬 (E00과 같은 방식: train_test_split.txt 순서) ----
    paths, labels_by_id, train_ids, test_ids = read_cub_meta(args.cub_root)
    test_y_cub = torch.tensor([labels_by_id[i] for i in test_ids])
    checks["test_labels_match"] = bool(torch.equal(test_y_cub, test_y_t))

    # ---- 1. λ별 학습 ----
    trained = {}
    train_logs = {}
    for lam in lambdas:
        name = lam_name(lam)
        ck = out / "ckpt" / f"A_{name}.pt"
        reuse = Path(args.reuse_ckpt_dir) / f"A_{name}.pt" if args.reuse_ckpt_dir else None
        if reuse is not None and reuse.exists():
            trained[name] = load(reuse).float()
            log_p = reuse.parent.parent / f"train_log_{name}.json"
            train_logs[name] = json.loads(log_p.read_text(encoding="utf-8")) if log_p.exists() else {"reused": str(reuse)}
            print(f"[{name}] reused {reuse}", flush=True)
            continue
        A, log = train_A(seen_train, class_embs, phi, lam, epochs=args.epochs, lr=args.lr,
                         batch_size=args.batch_size, seed=args.seed, device=device)
        torch.save(A, ck)
        (out / f"train_log_{name}.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
        trained[name], train_logs[name] = A, log
        print(f"[{name}] best_epoch={log['best_epoch']} loss={log['best_A_loss']} {log['train_seconds']}s", flush=True)

    lam_models = [lam_name(l) for l in lambdas]
    mats = {"phi": phi.T.contiguous(), **trained, "official_5": A_off}

    # ---- 2. E00 지표 ----
    seen_mask = torch.tensor([int(c) in seen_set for c in test_y_t])
    e00, full = evaluate_source(test_embs, test_y_t, seen_mask, class_embs, {"clip": None, **mats},
                                seen_classes, unseen_classes, args.n_boot, args.seed, args.kendall_topk)

    if "lam_0" in mats:
        # λ=0이면 기울기가 0이므로 A는 Φᵀ의 열을 단위 길이로 정규화한 것과 같아야 한다 (공개 Φ 행 노름은 1±5e-4)
        d0 = float((mats["lam_0"] - F.normalize(phi, dim=1).T).abs().max())
        checks["lam0_max_abs_diff_phi"] = float((mats["lam_0"] - phi.T).abs().max())
        checks["lam0_max_abs_diff_phi_normalized"] = d0
        checks["lam0_equals_phi"] = d0 < 1e-5
    checks["official_H"] = e00["gzsl"]["hmean"]["official_5"]
    if "lam_5" in mats:
        cos5 = F.cosine_similarity(mats["lam_5"].T, A_off.T, dim=1)
        checks["lam5_vs_official_cos_mean"] = float(cos5.mean())
        checks["lam5_vs_official_cos_min"] = float(cos5.min())
        checks["lam5_H"] = e00["gzsl"]["hmean"]["lam_5"]
        checks["lam5_reproduces_official"] = bool(abs(checks["lam5_H"] - PAPER_H) < 0.005
                                                  and checks["lam5_vs_official_cos_mean"] >= 0.99)

    # 이미지별 예측 (후속 분석용)
    preds = {k: v.argmax(1) for k, v in full.items()}
    write_csv(out / "e08_per_image_preds.csv", [
        {"img_id": test_ids[i] if checks["test_labels_match"] else "", "label": int(test_y_t[i]),
         "group": "seen" if bool(seen_mask[i]) else "unseen", **{f"pred_{k}": int(p[i]) for k, p in preds.items()}}
        for i in range(len(test_y_t))])

    # ---- 3. 속성 AUROC ----
    if not checks["test_labels_match"]:
        raise SystemExit("test 임베딩 순서를 CUB 이미지 ID에 맞출 수 없어 속성 평가를 중단한다.")
    if len(concept_names) != phi.shape[0]:
        raise SystemExit(f"개념 이름 수 {len(concept_names)} ≠ Φ 행 수 {phi.shape[0]}: 매핑 인덱스를 믿을 수 없다.")
    attr_names = AE.load_attr_names(args.cub_root)
    present, visible = AE.load_image_attributes(args.cub_root, n_attr=max(attr_names))
    P, V = AE.attr_matrices(test_ids, present, visible)
    test_y = test_y_t.numpy()

    if args.attr_map:
        cand = AE.read_map(args.attr_map, concept_names)
        checks["map_source"] = args.attr_map
    else:
        cand = AE.build_concept_map(concept_names, attr_names)
        checks["map_source"] = "rule (attr_eval.build_concept_map)"
    mapping = []
    for r in cand:
        y, valid = AE.target_labels(P, V, [int(a) for a in r["attr_ids"].split("|")])
        r["n_pos_test"], r["n_neg_test"] = int((y & valid).sum()), int((~y & valid).sum())
        r["keep"] = int(r["n_pos_test"] >= args.min_pos and r["n_neg_test"] >= args.min_pos)
        if r["keep"]:
            mapping.append(r)
    AE.write_map(out / "concept_attr_map.csv", cand)
    targets = {r["target"]: r["attr_ids"] for r in mapping}
    checks.update({"n_map_candidates": len(cand), "n_map_used": len(mapping), "n_targets": len(targets),
                   "min_pos": args.min_pos})
    if not mapping:
        raise SystemExit("사용할 수 있는 개념–속성 매핑이 없다.")

    eval_models = {k: mats[k] for k in ["phi", *lam_models, "official_5"]}
    per_concept = attribute_eval(eval_models, test_embs, test_y, seen_set, mapping, P, V, attr_names, phi,
                                 args.min_each_class)
    write_csv(out / "e08_per_concept.csv", per_concept)

    # 기준선
    probe_x, probe_ids = resolve_probe_train(emb_dir, args.ours_embs, train_ids, labels_by_id, load, checks)
    bl = baseline_eval(targets, test_y, P, V, train_ids, labels_by_id, present, visible,
                       probe_x.numpy() if probe_x is not None else None, probe_ids, test_embs.numpy(),
                       args.probe_steps, device)
    baselines = {k: ({"auroc_overall": float(np.nanmean([v["auroc_overall"] for v in d.values()])),
                      "auroc_within": float(np.nanmean([v["auroc_within"] for v in d.values()])),
                      "per_target": d} if d else {}) for k, d in bl.items()}

    # ---- 4. 모델별 집계 ----
    tl = list(targets)
    by_model = {m: [r for r in per_concept if r["model"] == m] for m in eval_models}
    tmeans = {m: {k: target_means(rows, k, tl) for k in ("auroc_overall", "auroc_within", "auroc_seen",
                                                          "auroc_unseen", "auroc_hardneg")}
              for m, rows in by_model.items()}
    per_model = []
    for m in eval_models:
        A = eval_models[m]
        g = e00["gzsl"]
        vs = g["all"]["vs_clip"][m]
        row = {
            "model": m, "lambda": (float(m[4:]) if m.startswith("lam_") else (5.0 if m == "official_5" else None)),
            "acc_seen": g["seen"]["acc"][m], "acc_unseen": g["unseen"]["acc"][m], "acc_all": g["all"]["acc"][m],
            "H": g["hmean"][m], "top1_agree": vs["top1_agreement"], "top1_agree_ci": vs["ci95"]["top1_agreement"]
            if "ci95" in vs else [float("nan")] * 2, "kl": vs["kl_clip_to_other"], "spearman_cls": vs["spearman"],
            "n_unique_pred": vs["n_unique_pred_other"],
            "A_rel_change": float((A - phi.T).norm() / phi.norm()),
            "cos_A_phi_all": float(F.cosine_similarity(A.T, phi, dim=1).mean()),
            "cos_A_phi_mapped": float(np.mean([r["cos_A_phi"] for r in by_model[m]])),
        }
        for k in ("auroc_overall", "auroc_within"):
            row[k], row[f"{k}_ci"], row[f"n_targets_{k}"] = cluster_ci(list(tmeans[m][k].values()), args.n_boot, rng)
        for k in ("auroc_seen", "auroc_unseen", "auroc_hardneg"):
            row[k] = float(np.nanmean(list(tmeans[m][k].values()))) if any(
                np.isfinite(v) for v in tmeans[m][k].values()) else float("nan")
        if m in train_logs:
            lg = train_logs[m]
            row["best_epoch"] = lg.get("best_epoch")
            row["loss_matching"] = lg.get("best_A_loss", {}).get("matching")
            row["loss_recon"] = lg.get("best_A_loss", {}).get("recon")
        if "lam_0" in tmeans:
            row["delta_overall_vs_lam0"] = paired_delta(tmeans[m]["auroc_overall"], tmeans["lam_0"]["auroc_overall"],
                                                        args.n_boot, rng)
            row["delta_within_vs_lam0"] = paired_delta(tmeans[m]["auroc_within"], tmeans["lam_0"]["auroc_within"],
                                                       args.n_boot, rng)
        per_model.append(row)

    flat = []
    for r in per_model:
        f = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
        f["top1_agree_ci_lo"], f["top1_agree_ci_hi"] = r["top1_agree_ci"]
        for k in ("auroc_overall", "auroc_within"):
            f[f"{k}_ci_lo"], f[f"{k}_ci_hi"] = r[f"{k}_ci"]
        for k in ("delta_overall_vs_lam0", "delta_within_vs_lam0"):
            if k in r:
                f[f"{k}"], f[f"{k}_ci_lo"], f[f"{k}_ci_hi"], f[f"{k}_p"] = (
                    r[k]["mean"], r[k]["ci95"][0], r[k]["ci95"][1], r[k]["wilcoxon_p"])
        flat.append(f)
    write_csv(out / "e08_per_lambda.csv", flat)

    # ---- 5. trade-off ----
    from scipy.stats import spearmanr
    rows = {r["model"]: r for r in per_model}
    lam_sorted = sorted(lam_models, key=lambda m: float(m[4:]))
    xs = [float(m[4:]) for m in lam_sorted]
    ag = [rows[m]["top1_agree"] for m in lam_sorted]
    ao = [rows[m]["auroc_overall"] for m in lam_sorted]
    aw = [rows[m]["auroc_within"] for m in lam_sorted]
    rho = lambda a, b: float(spearmanr(a, b).correlation) if len(a) >= 3 else float("nan")
    tradeoff = {
        "lambdas": xs, "agree": ag, "auroc_overall": ao, "auroc_within": aw,
        "rho_lambda_agree": rho(xs, ag), "rho_lambda_auroc_overall": rho(xs, ao),
        "rho_lambda_auroc_within": rho(xs, aw), "rho_agree_auroc_overall": rho(ag, ao),
        "rho_agree_auroc_within": rho(ag, aw),
        "agree_monotone": monotone(ag), "auroc_overall_monotone": monotone(ao), "auroc_within_monotone": monotone(aw),
    }
    plot_status = plot_tradeoff(per_model, lam_sorted, out / "e08_tradeoff.png")

    res = {"config": vars(args), "checks": checks, "per_model": per_model, "baselines":
           {k: {kk: vv for kk, vv in v.items() if kk != "per_target"} for k, v in baselines.items()},
           "baselines_per_target": {k: v.get("per_target", {}) for k, v in baselines.items()},
           "tradeoff": tradeoff, "train_logs": {k: {kk: vv for kk, vv in v.items() if kk != "history"}
                                                for k, v in train_logs.items()},
           "e00": e00, "plot": plot_status, "elapsed_seconds": round(time.time() - t0, 1)}
    with open(out / "e08_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False, default=float)
    md = summary_markdown(res)
    (out / "e08_summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="E08: λ sweep — prediction preservation vs attribute discrimination")
    p.add_argument("--cub_root", required=True)
    p.add_argument("--official_root", required=True)
    p.add_argument("--checkpoint", required=True, help="공개 EZPC CUB RN50 best_A.pth (λ=5)")
    p.add_argument("--config_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--lambdas", default="0,0.01,0.1,1,5,10,100,1000")
    p.add_argument("--epochs", type=int, default=10000)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--batch_size", type=int, default=1_000_000)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", default="cuda")
    p.add_argument("--reuse_ckpt_dir", default=None, help="이전 작업의 ckpt/ 폴더: 있는 λ는 학습을 건너뛴다")
    p.add_argument("--attr_map", default=None, help="검토·수정한 concept_attr_map.csv (keep 열 사용)")
    p.add_argument("--min_pos", type=int, default=50, help="test 이미지 양성·음성 최소 수")
    p.add_argument("--min_each_class", type=int, default=3, help="종 내부 AUROC에 쓸 종의 양성·음성 최소 수")
    p.add_argument("--probe_steps", type=int, default=1000)
    p.add_argument("--ours_embs", default=None, help="E00 산출물 ours_RN50_embeddings.pt (train 이미지 ID 복원용)")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--kendall_topk", type=int, default=50)
    main(p.parse_args())
