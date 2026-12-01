"""CLIP RN50 로더와 이미지 인코딩. 가중치 캐시 위치는 환경 변수 CLIP_CACHE 로 정한다
(설정하지 않으면 clip 패키지의 기본 캐시 위치)."""
import os

import clip
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

CLIP_CACHE = os.environ.get("CLIP_CACHE") or None


def load_rn50(device):
    """Returns (model, preprocess, tokenizer) — utils.load_backbone 과 같은 형태."""
    model, preprocess = clip.load("RN50", device=device, download_root=CLIP_CACHE)
    model.eval()
    return model, preprocess, None


class _Images(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.transform(Image.open(self.paths[i]).convert("RGB"))


@torch.no_grad()
def encode_images(model, transform, paths, device, batch_size=128, workers=4):
    """정규화된 CLIP 이미지 임베딩 [N, 1024]. transform 을 바꿔 crop 등도 인코딩할 수 있다."""
    loader = DataLoader(_Images(paths, transform), batch_size=batch_size, num_workers=workers)
    out = [F.normalize(model.encode_image(x.to(device)).float(), dim=1) for x in loader]
    return torch.cat(out)
