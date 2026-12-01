"""E04/E06 보고서용 그림과 표. 실험 스크립트의 결과 루트(--res, 보통 $OUT_DIR)에서 실행한다.

res/
  e04/summary.json, e04/examples/{examples.json, *.png}
  e04_448/summary.json
  e06_order/analysis.json, e06_order/part_pairs.csv
  e06/summary.json, e06/crops_r0.35.json
"""
import argparse
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SPACE_COLOR = {"clip": "#2a78d6", "phi": "#eb6834", "A": "#1baf7a"}
SPACE_LABEL = {"clip": "CLIP", "phi": "Φ (초기값)", "A": "A (EZPC)"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d4"

plt.rcParams.update({
    "font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 150, "savefig.bbox": "tight",
})


def load(path):
    with open(path) as f:
        return json.load(f)


def err(t):
    return [[t[0] - t[1]], [t[2] - t[0]]]


def space_of(method):
    return method.split("/")[-1]


def bar_label(ax, x, y, txt, fontsize=8):
    ax.text(x, y + 0.01, txt, ha="center", va="bottom", fontsize=fontsize, color=INK)


# ---------------------------------------------------------------- E04
E04_METHODS = ["concept/phi", "concept/A", "concept_norm/phi", "concept_norm/A", "text/clip", "text/A"]
E04_NAMES = {"concept/phi": "개념 열\nΦ", "concept/A": "개념 열\nA", "concept_norm/phi": "정규화\nΦ",
             "concept_norm/A": "정규화\nA", "text/clip": "문장 질의\nCLIP", "text/A": "문장 질의\nA"}


def fig_e04_pck(res, out):
    runs = [("e04", "224 입력 (7×7 지도)"), ("e04_448", "448 입력 (14×14 지도)")]
    runs = [(d, t) for d, t in runs if os.path.exists(f"{res}/{d}/summary.json")]
    if not runs:
        raise FileNotFoundError(f"{res}/e04/summary.json")
    fig, axes = plt.subplots(1, len(runs), figsize=(5.2 * len(runs), 3.6), sharey=True, squeeze=False)
    for ax, (d, title) in zip(axes[0], runs):
        m = load(f"{res}/{d}/summary.json")["methods"]
        for i, n in enumerate(E04_METHODS):
            t = m[n]["pck20"]
            ax.bar(i, t[0], 0.62, color=SPACE_COLOR[space_of(n)], yerr=err(t), ecolor=MUTED, capsize=2)
            bar_label(ax, i, t[2], f"{t[0]:.2f}")
        for b, ls, lab in (("base/image_center", "--", "이미지 중앙"), ("base/bbox_center", ":", "bbox 중앙")):
            ax.axhline(m[b]["pck20"][0], color=MUTED, ls=ls, lw=1.2)
            ax.text(-0.45, m[b]["pck20"][0] + 0.005, f"{lab} {m[b]['pck20'][0]:.2f}",
                    va="bottom", ha="left", fontsize=8, color=MUTED)
        ax.set_xticks(range(len(E04_METHODS)), [E04_NAMES[n] for n in E04_METHODS], fontsize=8)
        ax.set_title(title, fontsize=10, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("PCK@0.2 (최고점이 부위 근처에 든 비율)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=SPACE_COLOR[s]) for s in SPACE_COLOR]
    fig.legend(handles, [SPACE_LABEL[s] for s in SPACE_COLOR], loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, 1.06))
    fig.savefig(f"{out}/e04_pck.png")
    plt.close(fig)


def fig_e04_by_part(res, out):
    s = load(f"{res}/e04/summary.json")["by_part"]
    parts = sorted(s, key=lambda p: -s[p]["concept_norm/phi"])
    show = [("concept_norm/phi", "o", SPACE_COLOR["phi"], "정규화 Φ"),
            ("concept_norm/A", "o", SPACE_COLOR["A"], "정규화 A"),
            ("text/clip", "o", SPACE_COLOR["clip"], "문장 질의 CLIP"),
            ("base/image_center", "|", MUTED, "이미지 중앙 (기준선)")]
    fig, ax = plt.subplots(figsize=(6, 4.2))
    y = np.arange(len(parts))[::-1]
    for n, mk, c, lab in show:
        ax.scatter([s[p][n] for p in parts], y, marker=mk, s=60 if mk == "|" else 40, color=c, label=lab, zorder=3,
                   edgecolors="white" if mk == "o" else None, linewidths=1)
    ax.set_yticks(y, [f"{p} (n={s[p]['n']})" for p in parts], fontsize=8)
    ax.set_xlabel("PCK@0.2")
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("부위별 위치 정확도 (224 입력)", fontsize=10, color=INK)
    fig.savefig(f"{out}/e04_by_part.png")
    plt.close(fig)


def fig_e04_heatmaps(res, out, d="e04", parts=("bill", "crown", "throat", "breast", "wing", "upper_tail")):
    ex_dir = f"{res}/{d}/examples"
    if not os.path.exists(f"{ex_dir}/examples.json"):
        return
    exs = load(f"{ex_dir}/examples.json")
    pick = [next((e for e in exs if e["part"] == p), None) for p in parts]
    pick = [e for e in pick if e]
    cols = [("concept_norm/phi", "정규화 Φ"), ("concept_norm/A", "정규화 A"), ("text/clip", "문장 질의 CLIP"),
            ("text/A", "문장 질의 A")]
    fig, axes = plt.subplots(len(pick), len(cols) + 1, figsize=(2.0 * (len(cols) + 1), 2.1 * len(pick)))
    for r, e in enumerate(pick):
        im = np.asarray(Image.open(f"{ex_dir}/{e['file']}").convert("RGB"))
        axes[r, 0].imshow(im)
        axes[r, 0].set_ylabel(e["phrase"], fontsize=9, color=INK)
        for c, (n, lab) in enumerate(cols, 1):
            m = np.array(e["maps"][n]).reshape(e["H"], e["W"])
            m = (m - m.min()) / (m.max() - m.min() + 1e-8)
            axes[r, c].imshow(im)
            axes[r, c].imshow(m, cmap="magma", alpha=0.55, extent=(0, 224, 224, 0), interpolation="bilinear")
            px, py = e["peaks"][n]
            axes[r, c].scatter([px], [py], s=55, marker="o", facecolors="none", edgecolors="white", linewidths=2)
            if r == 0:
                axes[r, c].set_title(lab, fontsize=9, color=INK)
        for ax in axes[r]:
            for tx, ty in e["target"]:
                ax.scatter([tx], [ty], s=45, marker="x", color="#00e5ff", linewidths=2)
            ax.set_xticks([]), ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
    axes[0, 0].set_title("이미지 (× 실제 부위)", fontsize=9, color=INK)
    fig.suptitle("설명 지도 예시 — ○ 최고점, × 실제 부위 좌표", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(f"{out}/e04_heatmaps_{d}.png")
    plt.close(fig)


# ---------------------------------------------------------------- E06 순서 통제
def fig_e06_order_baseline(res, out):
    ci = load(f"{res}/e06_order/analysis.json")["ci"]
    kinds = [("z_order", "구절 순서 바꿈"), ("z_the", "관사만 바꿈 (a→the)"), ("z_conj", "쉼표→and")]
    if f"list/clip/z_the_mean/all" not in ci:
        return
    fig, ax = plt.subplots(figsize=(6, 3.4))
    w = 0.26
    for j, (k, lab) in enumerate(kinds):
        for i, s in enumerate(SPACE_COLOR):
            t = ci[f"list/{s}/{k}_mean/all"]
            ax.bar(i + (j - 1) * w, t[0], w * 0.92, color=SPACE_COLOR[s], alpha=[1, 0.55, 0.3][j],
                   yerr=err(t), ecolor=MUTED, capsize=2)
            bar_label(ax, i + (j - 1) * w, t[2], f"{t[0]:.2f}", fontsize=7)
    ax.set_xticks(range(3), [SPACE_LABEL[s] for s in SPACE_COLOR])
    ax.set_ylabel("점수 변화 |Δs| / 이미지별 점수 std")
    ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=a) for a in (1, 0.55, 0.3)]
    ax.legend(handles, [k[1] for k in kinds], frameon=False, fontsize=8, loc="upper left")
    ax.set_title("E06 순서 통제: 순서 효과 vs 의미가 같은 다른 변형 (list 형식, 평균, 95% CI)", fontsize=10, color=INK)
    fig.savefig(f"{out}/e06_order_baseline.png")
    plt.close(fig)


def fig_e06_order_pairs(res, out):
    with open(f"{res}/e06_order/part_pairs.csv") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda r: float(r["A_z_mean"]))
    fig, ax = plt.subplots(figsize=(6, 0.16 * len(rows) + 1.2))
    y = np.arange(len(rows))
    cz, az = [float(r["clip_z_mean"]) for r in rows], [float(r["A_z_mean"]) for r in rows]
    ax.hlines(y, np.minimum(cz, az), np.maximum(cz, az), color=GRID, lw=1.5, zorder=1)
    ax.scatter(cz, y, s=22, color=SPACE_COLOR["clip"], label=SPACE_LABEL["clip"], zorder=3)
    ax.scatter(az, y, s=22, color=SPACE_COLOR["A"], label=SPACE_LABEL["A"], zorder=3)
    ax.set_yticks(y, [r["pair"] for r in rows], fontsize=6.5)
    ax.set_xlabel("순서 효과 z (평균)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.set_title("E06 순서 통제: 부위 쌍별 순서 민감도 (list 형식)", fontsize=10, color=INK)
    fig.savefig(f"{out}/e06_order_pairs.png")
    plt.close(fig)


# ---------------------------------------------------------------- E06
def fig_e06_bars(res, out):
    ci = load(f"{res}/e06/summary.json")["ci"]
    conds = [("swap_avg", "색 맞바꿈\n(다른 부위 색)"), ("ctrl1_avg", "한 색을\n이미지에 없는 색으로"),
             ("ctrl2_avg", "두 색 모두\n이미지에 없는 색으로")]
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    w = 0.26
    for j, s in enumerate(SPACE_COLOR):
        for i, (k, _) in enumerate(conds):
            t = ci[f"list/{s}/{k}/all"]
            ax.bar(i + (j - 1) * w, t[0], w * 0.92, color=SPACE_COLOR[s], yerr=err(t), ecolor=MUTED, capsize=2,
                   label=SPACE_LABEL[s] if i == 0 else None)
            bar_label(ax, i + (j - 1) * w, t[2], f"{t[0]:.2f}", fontsize=7)
    ax.axhline(0.5, color=MUTED, ls="--", lw=1)
    ax.text(2.45, 0.5, " 우연", va="center", fontsize=8, color=MUTED)
    ax.set_ylim(0.3, 1.0)
    ax.set_xticks(range(3), [c[1] for c in conds], fontsize=8)
    ax.set_ylabel("정답 설명이 더 높은 점수를 받은 비율")
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    ax.set_title("E06 정답 설명 vs 오답 설명 (list 형식, 두 순서 평균, 95% CI)", fontsize=10, color=INK)
    fig.savefig(f"{out}/e06_bars.png")
    plt.close(fig)


def fig_e06_crops(res, out, ratio="0.35"):
    ci = load(f"{res}/e06/crops_r{ratio}.json")["ci"]
    panels = [("full", "전체 이미지"), ("crop", f"부위 crop (bbox 대각선 × {ratio})")]
    tasks = [("S1_absent", "오답 색이\n이미지에 없음"), ("S2_elsewhere", "오답 색이\n다른 부위에 있음")]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    w = 0.26
    for ax, (view, title) in zip(axes, panels):
        for j, s in enumerate(SPACE_COLOR):
            for i, (t_, _) in enumerate(tasks):
                t = ci[f"{t_}/{view}/{s}"]
                ax.bar(i + (j - 1) * w, t[0], w * 0.92, color=SPACE_COLOR[s], yerr=err(t), ecolor=MUTED, capsize=2,
                       label=SPACE_LABEL[s] if i == 0 else None)
                bar_label(ax, i + (j - 1) * w, t[2], f"{t[0]:.2f}", fontsize=7)
        ax.axhline(0.5, color=MUTED, ls="--", lw=1)
        ax.set_ylim(0.3, 0.9)
        ax.set_xticks(range(2), [t[1] for t in tasks], fontsize=8)
        ax.set_title(title, fontsize=10, color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("정답 색 문구가 더 높은 비율")
    axes[0].legend(frameon=False, fontsize=8, loc="upper right")
    fig.suptitle('E06 crop 점검 — "a <색> <부위>" 단일 문구', fontsize=10, color=INK, y=1.02)
    fig.savefig(f"{out}/e06_crops.png")
    plt.close(fig)


def table_e06_crops(res, out):
    c = load(f"{res}/e06/crops_r0.35.json")["ci"]
    s = load(f"{res}/e06/summary.json")["ci"]
    f3 = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    lines = ["| 조건 | 오답 설명 | CLIP | Φ | A |", "|---|---|---|---|---|"]
    for name, src, key, kind in [
        ("두 구절 (list)", s, "list/{}/ctrl1_avg/all", "한 색 → 이미지에 없는 색"),
        ("두 구절 (list)", s, "list/{}/swap_avg/all", "**두 색 맞바꿈**"),
        ("단일 문구, 전체 이미지", c, "S1_absent/full/{}", "이미지에 없는 색"),
        ("단일 문구, 전체 이미지", c, "S2_elsewhere/full/{}", "**다른 부위의 색**"),
        ("단일 문구, 부위 crop", c, "S1_absent/crop/{}", "이미지에 없는 색"),
        ("단일 문구, 부위 crop", c, "S2_elsewhere/crop/{}", "**다른 부위의 색**")]:
        lines.append(f"| {name} | {kind} | " + " | ".join(f3(src[key.format(sp)]) for sp in SPACE_COLOR) + " |")
    with open(f"{out}/e06_crops_table.md", "w") as f:
        f.write("\n".join(lines) + "\n")


def table_e04_split(res, out):
    rows = ["| 입력 | 방법 | 전체 | 학습 종 160 | 미학습 종 40 |", "|---|---|---|---|---|"]
    f3 = lambda t: f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"
    for d, lab in (("e04", "224"), ("e04_448", "448")):
        p = f"{res}/{d}/summary.json"
        if not os.path.exists(p):
            continue
        s = load(p)
        if "split" not in s:
            continue
        for n in E04_METHODS + ["base/image_center", "base/bbox_center"]:
            rows.append(f"| {lab} | {n} | {f3(s['methods'][n]['pck20'])} | {f3(s['split']['seen'][n])} | "
                        f"{f3(s['split']['unseen'][n])} |")
    with open(f"{out}/e04_split_table.md", "w") as f:
        f.write("\n".join(rows) + "\n")


def main(args):
    os.makedirs(args.out, exist_ok=True)
    jobs = [fig_e04_pck, fig_e04_by_part, fig_e04_heatmaps, lambda r, o: fig_e04_heatmaps(r, o, "e04_448"),
            table_e04_split, fig_e06_order_baseline, fig_e06_order_pairs, fig_e06_bars, fig_e06_crops, table_e06_crops]
    for fn in jobs:
        try:
            fn(args.res, args.out)
        except FileNotFoundError as e:
            print(f"skip {getattr(fn, '__name__', 'fn')}: {e.filename}")
    print("saved to", args.out, sorted(os.listdir(args.out)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--res", required=True)
    p.add_argument("--out", required=True)
    main(p.parse_args())
