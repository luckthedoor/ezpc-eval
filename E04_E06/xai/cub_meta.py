"""CUB-200-2011 메타데이터 로더 (E04/E06 공용).

이미지별 부위 색 속성(has_<part>_color::<color>)과 부위 가시성(part_locs)을 읽어,
"이 이미지에서 각 부위가 무슨 색인지"를 정리한다.
"""
import os
from collections import defaultdict

# 색 속성 부위 → (part_locs의 부위 id들, 설명에 쓸 명사, 복수 여부)
# part id: 1 back 2 beak 3 belly 4 breast 5 crown 6 forehead 7 left eye 8 left leg
#          9 left wing 10 nape 11 right eye 12 right leg 13 right wing 14 tail 15 throat
PARTS = {
    "bill":       ([2], "bill", False),
    "crown":      ([5], "crown", False),
    "forehead":   ([6], "forehead", False),
    "nape":       ([10], "nape", False),
    "throat":     ([15], "throat", False),
    "breast":     ([4], "breast", False),
    "belly":      ([3], "belly", False),
    "back":       ([1], "back", False),
    "wing":       ([9, 13], "wings", True),
    "upper_tail": ([14], "tail", False),
    "leg":        ([8, 12], "legs", True),
    "eye":        ([7, 11], "eyes", True),
}
MIN_CERTAINTY = 3  # 1 not visible, 2 guessing, 3 probably, 4 definitely


def _read_pairs(path):
    with open(path) as f:
        return [line.split() for line in f if line.strip()]


def _find(cub_dir, *cands):
    for c in cands:
        p = os.path.join(cub_dir, c)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{cands} not found under {cub_dir}")


def load_cub(cub_dir):
    """Returns dict with
    test_img_ids: EZPC 테스트 임베딩 행 순서와 같은 이미지 id 목록
    label:        img_id → class (0-based)
    path:         img_id → 상대 경로
    part_color:   img_id → {part: color}  (그 부위에 확실도 ≥3 색이 정확히 하나, 그리고 부위가 보이는 경우만)
    img_colors:   img_id → 어느 색 속성(upperparts 등 포함)에든 표시된 색 전체 (확실도 무관)
    all_colors:   CUB 색 이름 목록
    """
    is_train = {int(i): int(t) for i, t in _read_pairs(os.path.join(cub_dir, "train_test_split.txt"))}
    # extract_clip_features.CUBDataset 과 같은 순서 (파일 순서 = img_id 순서, shuffle=False)
    test_img_ids = [i for i, t in is_train.items() if not t]
    label = {int(i): int(c) - 1 for i, c in _read_pairs(os.path.join(cub_dir, "image_class_labels.txt"))}
    path = {int(i): p for i, p in _read_pairs(os.path.join(cub_dir, "images.txt"))}

    # 속성 이름: "<id> has_wing_color::black"
    attr_file = _find(cub_dir, "attributes.txt", "attributes/attributes.txt", "../attributes.txt")
    color_attr = {}      # attr_id → (part, color), PARTS 부위만
    any_color_attr = {}  # attr_id → color, 모든 has_*_color
    for aid, name in _read_pairs(attr_file):
        key, val = name.split("::")
        if key.startswith("has_") and key.endswith("_color"):
            any_color_attr[int(aid)] = val
            part = key[len("has_"):-len("_color")]
            if part in PARTS:
                color_attr[int(aid)] = (part, val)

    # 부위 가시성
    visible = defaultdict(set)  # img_id → {part_loc id}
    for img, pid, x, y, vis in _read_pairs(os.path.join(cub_dir, "parts", "part_locs.txt")):
        if int(vis):
            visible[int(img)].add(int(pid))

    # 이미지별 부위 색 — 일부 줄은 필드가 하나 더 있으므로 앞 4개만 사용
    present = defaultdict(lambda: defaultdict(list))   # img → part → [color] (확실도 무관, 표시된 것 전부)
    confident = defaultdict(lambda: defaultdict(list))  # img → part → [color] (확실도 ≥ MIN)
    img_colors = defaultdict(set)
    for row in _read_pairs(os.path.join(cub_dir, "attributes", "image_attribute_labels.txt")):
        img, aid, is_present, cert = (int(v) for v in row[:4])
        if aid in any_color_attr and is_present:
            img_colors[img].add(any_color_attr[aid])
        if aid in color_attr and is_present:
            part, color = color_attr[aid]
            present[img][part].append(color)
            if cert >= MIN_CERTAINTY:
                confident[img][part].append(color)

    part_color = {}
    for img in is_train:
        pc = {}
        for part, colors in confident[img].items():
            # 색이 하나만 표시되고(모호성 제거) 부위가 실제로 보일 때만 채택
            if len(colors) == 1 and len(present[img][part]) == 1 \
                    and any(pid in visible[img] for pid in PARTS[part][0]):
                pc[part] = colors[0]
        part_color[img] = pc

    return dict(test_img_ids=test_img_ids, label=label, path=path, part_color=part_color,
                img_colors=dict(img_colors), all_colors=sorted(set(any_color_attr.values())))


def phrase(part, color):
    """'a red crown', 'an orange bill', 'black wings'"""
    noun, plural = PARTS[part][1], PARTS[part][2]
    if plural:
        return f"{color} {noun}"
    article = "an" if color[0] in "aeiou" else "a"
    return f"{article} {color} {noun}"
