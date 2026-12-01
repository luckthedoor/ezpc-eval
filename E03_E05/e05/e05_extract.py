"""E05 단계 1. 부위를 가린 입력의 CLIP RN50 특징 추출 (CPU 가능, GPU가 있으면 자동 사용).

부위점 중심의 원을 평균색 또는 흐림으로 가린 224 입력을 만들고 특징을 저장함. 학습 없음.
묶음(chunk) 단위로 저장하며 이미 있는 묶음은 건너뛰므로 중단 후 다시 실행할 수 있음.

실행 예(CUB 원본 폴더):
  python -I e05_extract.py --cub-root <CUB_200_2011> --eval-dir <E01 evaluate 출력> --rn50 <RN50.pt> \
      --images-root <CUB_200_2011/images> --out-dir <출력 폴더>
실행 예(파일 이름이 00123.jpg 형태인 폴더, 시험용):
  python -I e05_extract.py --cub-root <CUB_200_2011> --eval-dir <E01 evaluate 출력> --rn50 <RN50.pt> \
      --flat-dir <사진 폴더> --ids-file ids.txt --out-dir <출력 폴더>
경로 인수를 생략하면 환경 변수 CUB_ROOT, E01_OUTPUT_DIR, E01_FEATURES, EZPC_RN50를 읽음.
"""
import argparse
import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as TT
import torchvision.transforms.functional as TF
from PIL import Image

GROUPS = OrderedDict([("back", [1]), ("beak", [2]), ("belly", [3]), ("breast", [4]), ("crown", [5]), ("forehead", [6]),
                      ("eyes", [7, 11]), ("legs", [8, 12]), ("wings", [9, 13]), ("nape", [10]), ("tail", [14]), ("throat", [15])])
GN = list(GROUPS)
RADIUS_FRACTION, RADIUS_MIN, FEATHER = 0.10, 8.0, 2.0     # 고정값: 경계 상자 대각선의 10%, 최소 8화소, 가장자리 2화소
BLUR_KERNEL, BLUR_SIGMA = 49, 8.0
GATE_MIN_COS = 0.9995                                     # 원본 특징이 저장 특징을 재현해야 함


class Bottleneck(nn.Module):
    def __init__(self, inp, planes, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(inp, planes, 1, bias=False); self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False); self.bn2 = nn.BatchNorm2d(planes)
        self.avgpool = nn.AvgPool2d(stride) if stride > 1 else nn.Identity()
        self.conv3 = nn.Conv2d(planes, planes * 4, 1, bias=False); self.bn3 = nn.BatchNorm2d(planes * 4)
        self.downsample = None
        if stride > 1 or inp != planes * 4:
            self.downsample = nn.Sequential(OrderedDict([("-1", nn.AvgPool2d(stride)),
                                                         ("0", nn.Conv2d(inp, planes * 4, 1, bias=False)),
                                                         ("1", nn.BatchNorm2d(planes * 4))]))

    def forward(self, x):
        o = F.relu(self.bn1(self.conv1(x)))
        o = F.relu(self.bn2(self.conv2(o)))
        o = self.bn3(self.conv3(self.avgpool(o)))
        return F.relu(o + (x if self.downsample is None else self.downsample(x)))


class AttnPool(nn.Module):
    def __init__(self, dim=2048, heads=32, out=1024):
        super().__init__()
        self.positional_embedding = nn.Parameter(torch.zeros(50, dim))
        self.k_proj = nn.Linear(dim, dim); self.q_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim); self.c_proj = nn.Linear(dim, out); self.heads = heads

    def forward(self, x):
        x = x.flatten(2).permute(2, 0, 1)
        x = torch.cat([x.mean(0, keepdim=True), x], 0) + self.positional_embedding[:, None, :]
        x, _ = F.multi_head_attention_forward(
            query=x[:1], key=x, value=x, embed_dim_to_check=x.shape[-1], num_heads=self.heads,
            q_proj_weight=self.q_proj.weight, k_proj_weight=self.k_proj.weight, v_proj_weight=self.v_proj.weight,
            in_proj_weight=None, in_proj_bias=torch.cat([self.q_proj.bias, self.k_proj.bias, self.v_proj.bias]),
            bias_k=None, bias_v=None, add_zero_attn=False, dropout_p=0.0,
            out_proj_weight=self.c_proj.weight, out_proj_bias=self.c_proj.bias,
            use_separate_proj_weight=True, training=False, need_weights=False)
        return x.squeeze(0)


class RN50(nn.Module):
    """OpenAI CLIP RN50 영상 인코더. 공개 가중치의 state_dict 이름과 일치함(strict 로드)."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False); self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 32, 3, padding=1, bias=False); self.bn2 = nn.BatchNorm2d(32)
        self.conv3 = nn.Conv2d(32, 64, 3, padding=1, bias=False); self.bn3 = nn.BatchNorm2d(64)
        self.avgpool = nn.AvgPool2d(2)
        inp = 64
        for li, (planes, blocks, stride) in enumerate([(64, 3, 1), (128, 4, 2), (256, 6, 2), (512, 3, 2)], 1):
            layers = [Bottleneck(inp, planes, stride)]; inp = planes * 4
            layers += [Bottleneck(inp, planes, 1) for _ in range(blocks - 1)]
            setattr(self, f"layer{li}", nn.Sequential(*layers))
        self.attnpool = AttnPool()

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x))); x = F.relu(self.bn2(self.conv2(x))); x = F.relu(self.bn3(self.conv3(x)))
        return self.attnpool(self.layer4(self.layer3(self.layer2(self.layer1(self.avgpool(x))))))


def geom(w, h, size=224):
    """ezpc_eval.cub.crop_geometry와 같은 계산."""
    if w <= h:
        nw, nh = size, int(size * h / w)
    else:
        nw, nh = int(size * w / h), size
    return nw / w, nh / h, int(round((nw - size) / 2.0)), int(round((nh - size) / 2.0))


def main():
    ap = argparse.ArgumentParser(description="E05: CLIP RN50 features of part-occluded inputs")
    ap.add_argument("--cub-root", default=os.environ.get("CUB_ROOT"), help="CUB_200_2011 folder (default: $CUB_ROOT)")
    ap.add_argument("--eval-dir", default=os.environ.get("E01_OUTPUT_DIR"),
                    help="E01_E02_E07 evaluate output with image_results.npz (default: $E01_OUTPUT_DIR)")
    ap.add_argument("--features", default=os.environ.get("E01_FEATURES"),
                    help="RN50 feature cache features.npz (default: $E01_FEATURES, else <eval-dir>/features.npz)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--images-root"); ap.add_argument("--flat-dir"); ap.add_argument("--ids-file")
    ap.add_argument("--types", default="meanfill,blur"); ap.add_argument("--chunk", type=int, default=200)
    ap.add_argument("--rn50", default=os.environ.get("EZPC_RN50"), help="OpenAI CLIP RN50.pt (default: $EZPC_RN50)")
    a = ap.parse_args()
    for k in ("cub_root", "eval_dir", "rn50"):
        if not getattr(a, k):
            ap.error(f"--{k.replace('_', '-')} (or its environment variable) is required")
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    cub = Path(a.cub_root)
    ev = Path(a.eval_dir); feat_path = Path(a.features) if a.features else ev / "features.npz"
    types = a.types.split(",")
    torch.set_grad_enabled(False)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    weights = a.rn50
    sd = {k[len("visual."):]: v.float() for k, v in torch.jit.load(weights, map_location="cpu").state_dict().items()
          if k.startswith("visual.")}
    model = RN50(); model.load_state_dict(sd, strict=True); model.eval().to(dev)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    prep = TT.Compose([TT.Resize(224, interpolation=TT.InterpolationMode.BICUBIC), TT.CenterCrop(224), TT.ToTensor()])

    feat = dict(np.load(feat_path))
    frow = {int(i): k for k, i in enumerate(feat["image_ids"])}
    res = np.load(ev / "image_results.npz")
    ids = [int(x) for x in Path(a.ids_file).read_text().split()] if a.ids_file else [int(x) for x in res["image_ids"]]
    paths = dict(line.split() for line in (cub / "images.txt").read_text(encoding="utf-8").splitlines())
    loc = np.loadtxt(cub / "parts" / "part_locs.txt").reshape(11788, 15, 5)
    box = np.loadtxt(cub / "bounding_boxes.txt")[:, 1:]
    yy, xx = np.mgrid[0:224, 0:224]
    ncond = 1 + len(types) * len(GN)
    (out / "config.json").write_text(json.dumps({
        "types": types, "groups": GROUPS, "radius_fraction": RADIUS_FRACTION, "radius_min": RADIUS_MIN, "feather": FEATHER,
        "blur": [BLUR_KERNEL, BLUR_SIGMA], "condition_index": "0=원본, 1+t*12+g (t=types 순서, g=groups 순서)",
        "n_images": len(ids), "weights": weights, "device": dev}, ensure_ascii=False, indent=1), encoding="utf-8")

    for c0 in range(0, len(ids), a.chunk):
        target = out / f"chunk_{c0:05d}.npz"
        if target.exists():
            continue
        cid = ids[c0:c0 + a.chunk]
        emb = np.full((len(cid), ncond, 1024), np.nan, dtype=np.float32)
        centers = np.full((len(cid), len(GN), 2, 2), np.nan, dtype=np.float32)
        radius = np.zeros(len(cid), dtype=np.float32); gate = np.zeros(len(cid), dtype=np.float32)
        for k, i in enumerate(cid):
            f = (Path(a.flat_dir) / f"{i:05d}.jpg") if a.flat_dir else (Path(a.images_root) / paths[str(i)])
            img = Image.open(f).convert("RGB"); w, h = img.size
            x0 = prep(img)[None]
            sx, sy, left, top = geom(w, h)
            bx, by, bw, bh = box[i - 1]
            X0, Y0 = max(bx * sx - left, 0), max(by * sy - top, 0)
            X1, Y1 = min((bx + bw) * sx - left, 224), min((by + bh) * sy - top, 224)
            r = max(RADIUS_FRACTION * np.hypot(max(X1 - X0, 0), max(Y1 - Y0, 0)), RADIUS_MIN); radius[k] = r
            fills = {"meanfill": x0.mean((2, 3), keepdim=True).expand_as(x0),
                     "blur": TF.gaussian_blur(x0, kernel_size=BLUR_KERNEL, sigma=BLUR_SIGMA)}
            batch, slot = [x0], [0]
            for g, name in enumerate(GN):
                pts = []
                for m, pid in enumerate(GROUPS[name]):
                    _, _, px, py, vis = loc[i - 1, pid - 1]
                    cx, cy = px * sx - left, py * sy - top
                    if vis and 0 <= cx < 224 and 0 <= cy < 224:
                        pts.append((cx, cy)); centers[k, g, m] = (cx, cy)
                if not pts:
                    continue
                d = np.min([np.hypot(xx - cx, yy - cy) for cx, cy in pts], axis=0)
                mask = torch.tensor(np.clip((r - d) / FEATHER + 0.5, 0, 1), dtype=torch.float32)[None, None]
                for t, tname in enumerate(types):
                    batch.append(x0 + mask * (fills[tname] - x0)); slot.append(1 + t * len(GN) + g)
            x = ((torch.cat(batch) - mean) / std).to(dev)
            v = torch.cat([F.normalize(model(x[b:b + 32]), dim=1) for b in range(0, len(x), 32)]).cpu().numpy()
            emb[k, slot] = v
            ref = feat["embeddings"][frow[i]].astype(np.float64)
            gate[k] = float(v[0].astype(np.float64) @ ref / np.linalg.norm(ref))
        if gate.min() < GATE_MIN_COS:
            raise SystemExit(f"원본 특징이 저장 특징과 다름: 최소 코사인 {gate.min():.6f} (묶음 {c0}). 전처리·가중치를 확인할 것.")
        np.savez_compressed(target, image_ids=np.array(cid, dtype=np.int32), embeddings=emb, centers=centers,
                            radius=radius, gate_cos=gate)
        print(f"chunk {c0:05d} saved: {len(cid)} images, min gate cos {gate.min():.6f}", flush=True)


if __name__ == "__main__":
    main()
