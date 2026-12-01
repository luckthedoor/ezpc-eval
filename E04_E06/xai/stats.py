"""이미지 단위 cluster bootstrap. 한 이미지에서 나온 여러 문장 쌍은 독립이 아니므로 이미지를 재표집한다."""
import numpy as np


class ImageBootstrap:
    def __init__(self, img_ids, n_boot=1000, seed=0):
        img_ids = np.asarray(img_ids)
        order = np.argsort(img_ids, kind="stable")
        _, starts, counts = np.unique(img_ids[order], return_index=True, return_counts=True)
        self.groups = [order[s:s + c] for s, c in zip(starts, counts)]
        rng = np.random.default_rng(seed)
        # 재표집마다 고른 이미지들의 행 인덱스 (모든 지표가 같은 표본을 공유 → 공간 간 차이도 짝지어 비교)
        self.samples = [np.concatenate([self.groups[g] for g in rng.integers(0, len(self.groups), len(self.groups))])
                        for _ in range(n_boot)]

    def ci(self, fn, mask=None):
        """fn(row_index_array) -> float. mask가 있으면 해당 행만 사용. (point, lo, hi) 반환."""
        all_idx = np.arange(sum(len(g) for g in self.groups))
        if mask is not None:
            all_idx = all_idx[mask]
            vals = [fn(s[mask[s]]) for s in self.samples]
        else:
            vals = [fn(s) for s in self.samples]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return float(fn(all_idx)), float(lo), float(hi)


def mean_of(x):
    return lambda idx: float(np.mean(x[idx]))


def median_of(x):
    return lambda idx: float(np.median(x[idx]))


def diff(f, g):
    return lambda idx: f(idx) - g(idx)


def fmt_ci(t, p=3):
    return f"{t[0]:.{p}f} [{t[1]:.{p}f}, {t[2]:.{p}f}]"
