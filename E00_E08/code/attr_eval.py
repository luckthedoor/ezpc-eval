"""EZPC 개념 ↔ CUB 속성 매핑과 속성 변별력(AUROC) 평가. E08에서 사용한다.

매핑 규칙 (보수적, 색 속성만)
  - CUB의 has_<부위>_color::<색> 속성만 대상으로 한다 (모양·패턴 속성 제외).
  - 개념 문구에 부위 단어가 정확히 1개, 색이 정확히 1개, 수식 명사(spot, stripe, tip, ...)가 0개일 때만 매핑한다.
    예) "a yellow beak" → has_bill_color::yellow
        "a black and white head", "a yellow body with black wings", "a red spot on the beak" → 제외
  - tail은 upper_tail / under_tail 둘 다에 대응: 둘 중 하나라도 표시되면 양성 (타깃 = 속성 여러 개의 OR).
  - 하이픈 단어는 한 토큰으로 본다 ("eye-stripe"는 eye가 아니다). 단, 색 토큰은 하이픈으로 나눠 모두 같은 색이면 허용
    ("scarlet-red" → red, "orange-red" → 두 색이므로 제외).
라벨
  - image_attribute_labels.txt의 is_present=1 → 양성. certainty=1(not visible)이면 그 속성에서 이미지 제외.
  - 타깃이 여러 속성의 OR이면: 하나라도 present → 양성, 하나라도 visible → 평가 포함.
"""
import csv
import re
from pathlib import Path

import numpy as np

CUB_COLORS = ["blue", "brown", "iridescent", "purple", "rufous", "grey", "yellow", "olive",
              "green", "pink", "orange", "black", "white", "red", "buff"]
COLOR_SYNONYMS = {"gray": "grey", "scarlet": "red", "crimson": "red"}

# 부위 단어 → CUB 색 속성의 부위 이름 (목록이면 OR)
PART_WORDS = {
    "bill": ["bill"], "bills": ["bill"], "beak": ["bill"], "beaks": ["bill"],
    "wing": ["wing"], "wings": ["wing"], "wingtip": ["wing"], "wingtips": ["wing"],
    "wingbar": ["wing"], "wingbars": ["wing"],
    "crown": ["crown"], "cap": ["crown"],
    "breast": ["breast"], "chest": ["breast"],
    "belly": ["belly"], "back": ["back"], "throat": ["throat"], "forehead": ["forehead"], "nape": ["nape"],
    "eye": ["eye"], "eyes": ["eye"],
    "leg": ["leg"], "legs": ["leg"], "feet": ["leg"], "foot": ["leg"],
    "tail": ["upper_tail", "under_tail"], "tails": ["upper_tail", "under_tail"],
    "body": ["primary"], "plumage": ["primary"],
    "upperparts": ["upperparts"], "underparts": ["underparts"],
}
# 부위이지만 CUB 색 속성이 없는 단어: 등장하면 부위 수에 포함 (→ 매핑 제외 유도)
UNMAPPED_PART_WORDS = {"head", "face", "neck", "cheek", "cheeks", "chin", "rump", "flanks", "flank", "sides",
                       "mantle", "lores", "feathers", "shoulders", "shoulder", "toes", "claws", "talons",
                       "crest", "hood", "mask", "bib", "collar", "eyebrow", "eyering", "eye-ring", "eye-stripe",
                       "throat-patch", "undertail", "underwing", "underwings", "primaries", "secondaries",
                       "coverts", "scapulars", "tertials", "mandible", "culmen", "nostrils", "iris", "gape",
                       # 새가 아닌 대상의 부위 (ImageNet 개념)
                       "mane", "muzzle", "hands", "hand", "fur", "snout", "ears", "horns", "fins", "shell"}
# 부위 색이 아니라 부위 안의 일부 무늬를 가리키는 수식 명사
MODIFIER_WORDS = {"spot", "spots", "patch", "patches", "stripe", "stripes", "striped", "streak", "streaks",
                  "streaked", "band", "bands", "banded", "bar", "bars", "barred", "ring", "rings", "tip", "tips",
                  "tipped", "edge", "edges", "edged", "mark", "marks", "markings", "line", "lines", "sheen",
                  "wash", "tinge", "tint", "speckles", "speckled", "spotted", "mottled", "border", "bordered",
                  "base", "fringe", "flecks", "scales", "scaled", "v", "pattern", "pouch", "leaves", "star-shaped"}
# "brown or grayish" 같은 대안 표현, "-ish" 색은 색이 확정되지 않으므로 제외
HEDGE_WORDS = {"or"}


def _tokens(text):
    return [t for t in re.split(r"[\s,;/()]+", text.lower().strip(" .")) if t]


def _color_of(token):
    """토큰이 색이면 색 집합, 아니면 None. 하이픈 토큰은 모든 조각이 색이어야 한다."""
    parts = token.split("-")
    cols = set()
    for p in parts:
        p = COLOR_SYNONYMS.get(p, p)
        if p not in CUB_COLORS:
            return None
        cols.add(p)
    return cols


def _is_ish_color(token):
    """'reddish', 'grayish', 'yellowish' 같은 -ish 색 단어."""
    if not token.endswith("ish"):
        return False
    stem = token[:-3]
    cands = {stem, stem[:-1] if len(stem) > 2 and stem[-1] == stem[-2] else stem}   # reddish → redd → red
    return any(c and _color_of(c) for c in cands)


def parse_concept(text):
    """개념 문구 → (부위 이름 목록, 색) 또는 (None, 사유)."""
    toks = _tokens(text)
    parts, unmapped, mods, colors = [], [], [], set()
    if any(t in HEDGE_WORDS or _is_ish_color(t) for t in toks):
        return None, "hedged"
    for t in toks:
        if t in PART_WORDS:
            parts.append(t)
        elif t in UNMAPPED_PART_WORDS:
            unmapped.append(t)
        elif t in MODIFIER_WORDS:
            mods.append(t)
        else:
            c = _color_of(t)
            if c:
                colors |= c
    if not colors:
        return None, "no_color"
    if len(colors) > 1:
        return None, "multi_color"
    if len(parts) + len(unmapped) == 0:
        return None, "no_part"
    if len(parts) + len(unmapped) > 1:
        return None, "multi_part"
    if unmapped:
        return None, "unmapped_part"
    if mods:
        return None, "modifier"
    return PART_WORDS[parts[0]], next(iter(colors))


def build_concept_map(concept_names, attr_names):
    """concept_names: 개념 문구 목록(Φ의 행 순서), attr_names: {attr_id: 'has_bill_color::yellow', ...}.
    반환: 매핑 행 목록 (concept_idx, concept, target, attr_ids, reason)."""
    by_name = {v: k for k, v in attr_names.items()}
    rows = []
    for j, c in enumerate(concept_names):
        parts, color = parse_concept(c)
        if parts is None:
            continue
        names = [f"has_{p}_color::{color}" for p in parts]
        ids = [by_name[n] for n in names if n in by_name]
        if not ids:
            continue
        rows.append({"concept_idx": j, "concept": c, "target": "|".join(names),
                     "attr_ids": "|".join(str(i) for i in ids)})
    return rows


def write_map(path, rows):
    """매핑 CSV 저장. keep 열(1/0)을 고쳐 --attr_map으로 다시 넣을 수 있다. 추가 열(n_pos 등)은 그대로 기록."""
    fields = ["concept_idx", "concept", "target", "attr_ids", "keep"]
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "keep": r.get("keep", 1)})


def read_map(path, concept_names):
    """사람이 고친 매핑 CSV를 읽는다. keep=0 행은 버린다. 개념 문구로 인덱스를 다시 찾아 순서 차이를 막는다."""
    idx = {c: j for j, c in enumerate(concept_names)}
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if str(r.get("keep", "1")).strip() in ("0", "", "no", "false"):
                continue
            if r["concept"] not in idx:
                raise ValueError(f"mapping concept not in concept list: {r['concept']!r}")
            rows.append({"concept_idx": idx[r["concept"]], "concept": r["concept"], "target": r["target"],
                         "attr_ids": r["attr_ids"]})
    return rows


# ============================================================
# CUB 속성 라벨
# ============================================================
def find_attributes_txt(cub_root):
    root = Path(cub_root)
    for p in (root / "attributes" / "attributes.txt", root / "attributes.txt", root.parent / "attributes.txt"):
        if p.exists():
            return p
    raise FileNotFoundError(f"attributes.txt not found near {root}")


def load_attr_names(cub_root):
    names = {}
    with open(find_attributes_txt(cub_root)) as f:
        for line in f:
            if line.strip():
                i, n = line.split(maxsplit=1)
                names[int(i)] = n.strip()
    return names


def load_image_attributes(cub_root, n_attr=312):
    """→ present, visible: dict img_id → np.bool_ 배열 (n_attr,), 속성 ID는 1부터이므로 인덱스는 id-1."""
    present, visible = {}, {}
    with open(Path(cub_root) / "attributes" / "image_attribute_labels.txt") as f:
        for line in f:
            t = line.split()
            if len(t) < 4:
                continue
            i, a, p, c = int(t[0]), int(t[1]), int(t[2]), int(t[3])   # 일부 줄은 열이 더 있다: 앞 4개만 사용
            if i not in present:
                present[i] = np.zeros(n_attr, dtype=bool)
                visible[i] = np.zeros(n_attr, dtype=bool)
            present[i][a - 1] = p == 1
            visible[i][a - 1] = c != 1
    return present, visible


def attr_matrices(img_ids, present, visible):
    P = np.stack([present[i] for i in img_ids])
    V = np.stack([visible[i] for i in img_ids])
    return P, V


def target_labels(P, V, attr_ids):
    """여러 속성 OR 타깃 → (y bool (n,), valid bool (n,))."""
    cols = [a - 1 for a in attr_ids]
    return P[:, cols].any(1), V[:, cols].any(1) | P[:, cols].any(1)


def hardneg_mask(P, V, attr_ids, attr_names):
    """목표 부위에는 그 색이 없고(visible, absent), 다른 부위(primary 제외)에 같은 색이 있는 이미지."""
    tgt = [attr_names[a] for a in attr_ids]
    color = tgt[0].split("::")[1]
    if any(n.startswith("has_primary_color") for n in tgt):
        return None
    others = [a for a, n in attr_names.items()
              if n.endswith(f"_color::{color}") and n not in tgt and not n.startswith("has_primary_color")]
    y, valid = target_labels(P, V, attr_ids)
    other_present = P[:, [a - 1 for a in others]].any(1)
    return valid & ~y & other_present


# ============================================================
# AUROC
# ============================================================
def auroc(scores, y):
    """Mann–Whitney U 기반 AUROC (동점은 평균 순위). 양성 또는 음성이 없으면 nan."""
    from scipy.stats import rankdata
    y = np.asarray(y, dtype=bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    r = rankdata(scores)
    return float((r[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auroc_within_class(scores, y, labels, min_each=3):
    """같은 종 안의 (양성, 음성) 쌍만 모아 계산한 AUROC. 종마다 양성·음성이 min_each 이상인 종만 사용."""
    from scipy.stats import rankdata
    u_sum, pairs, n_cls = 0.0, 0, 0
    for c in np.unique(labels):
        s = labels == c
        yc = y[s]
        n_pos, n_neg = int(yc.sum()), int((~yc).sum())
        if n_pos < min_each or n_neg < min_each:
            continue
        r = rankdata(scores[s])
        u_sum += r[yc].sum() - n_pos * (n_pos + 1) / 2
        pairs += n_pos * n_neg
        n_cls += 1
    return (float(u_sum / pairs) if pairs else float("nan")), n_cls


# ============================================================
# 기준선 (λ와 무관)
# ============================================================
def species_prior_scores(train_labels, P_train, V_train, test_labels, attr_ids, n_classes=200):
    """train 이미지에서 종별 속성 출현 빈도 → test 이미지 점수 = 정답 종의 빈도 (종 정보만 쓰는 기준선)."""
    y, valid = target_labels(P_train, V_train, attr_ids)
    freq = np.full(n_classes, np.nan)
    for c in range(n_classes):
        s = (train_labels == c) & valid
        if s.any():
            freq[c] = y[s].mean()
    freq = np.where(np.isnan(freq), np.nanmean(freq), freq)
    return freq[test_labels]


def linear_probe_scores(train_x, train_Y, train_M, test_x, steps=1000, lr=0.01, wd=1e-4, device="cpu", seed=0):
    """타깃 T개를 한 번에 학습하는 로지스틱 회귀 (torch). train_Y, train_M: (n, T) 라벨·유효 마스크.
    특징은 train 평균·표준편차로 표준화한다. → test 로짓 (n_test, T)."""
    import torch
    torch.manual_seed(seed)
    x = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    xt = torch.as_tensor(test_x, dtype=torch.float32, device=device)
    mu, sd = x.mean(0, keepdim=True), x.std(0, keepdim=True).clamp_min(1e-6)
    x, xt = (x - mu) / sd, (xt - mu) / sd
    Y = torch.as_tensor(train_Y, dtype=torch.float32, device=device)
    M = torch.as_tensor(train_M, dtype=torch.float32, device=device)
    lin = torch.nn.Linear(x.shape[1], Y.shape[1]).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=wd)
    for _ in range(steps):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(x), Y, reduction="none")
        loss = (loss * M).sum() / M.sum().clamp_min(1)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return lin(xt).cpu().numpy()
