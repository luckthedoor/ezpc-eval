"""E00/E08 보조 검증 공용: 저자 원본 코드(EZPC 저자 공개 저장소, commit f4fb366)를 무거운 의존성 없이 불러오고,
저자 코드가 기대하는 dataset_root 구조(<root>/CUB-200-2011/{embeddings,config}, <root>/ImageNet/config)를 만든다."""
import os
import sys
import types
from pathlib import Path


def import_authors(repo_dir):
    """utils.py는 clip/open_clip/matplotlib을 import만 하고 학습·평가 경로에서는 쓰지 않는다(캐시된 텍스트 임베딩 사용).
    없는 패키지만 빈 모듈로 대체한 뒤 저자 모듈을 그대로 import한다."""
    def stub(name):
        try:
            __import__(name)
        except ImportError:
            m = types.ModuleType(name)
            sys.modules[name] = m
            return m
        return sys.modules[name]
    stub("clip")
    stub("open_clip")
    try:
        import matplotlib  # noqa: F401
        import matplotlib.pyplot  # noqa: F401
    except ImportError:
        mpl = types.ModuleType("matplotlib")
        plt = types.ModuleType("matplotlib.pyplot")
        mpl.pyplot = plt
        sys.modules["matplotlib"], sys.modules["matplotlib.pyplot"] = mpl, plt
    try:
        import tqdm  # noqa: F401
    except ImportError:
        t = types.ModuleType("tqdm")
        t.tqdm = lambda it, **k: it
        sys.modules["tqdm"] = t
    sys.path.insert(0, str(repo_dir))
    import utils as AU          # noqa: E402
    import model as AM          # noqa: E402
    import train as AT          # noqa: E402
    import test as ATS          # noqa: E402
    return AU, AM, AT, ATS


def make_dataset_root(root, official_emb_dir, config_dir):
    """저자 코드용 dataset_root를 심볼릭 링크로 만든다 (파일 복사 없음)."""
    root = Path(root)
    cub = root / "CUB-200-2011"
    (cub / "config").mkdir(parents=True, exist_ok=True)
    (root / "ImageNet" / "config").mkdir(parents=True, exist_ok=True)
    links = {
        cub / "embeddings": Path(official_emb_dir),
        cub / "config" / "cub_classes.txt": Path(config_dir) / "cub_classes.txt",
        cub / "config" / "cub_filtered.txt": Path(config_dir) / "cub_filtered.txt",
        root / "ImageNet" / "config" / "imagenet_filtered.txt": Path(config_dir) / "imagenet_filtered.txt",
    }
    for dst, src in links.items():
        if not dst.exists():
            os.symlink(src, dst)
    return root
