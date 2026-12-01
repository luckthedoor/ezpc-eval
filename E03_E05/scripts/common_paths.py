"""E05 실행 스크립트의 입력 경로와 기대 해시. 경로는 환경 변수로 줌(README 참고)."""
import hashlib
import os
from pathlib import Path

E = os.environ.get
ROOT = Path(__file__).resolve().parents[1]                 # 이 폴더(E03_E05): e05/, scripts/가 있는 곳


def _path(name, default=None):
    v = E(name) or default
    if not v:
        raise SystemExit(f"environment variable {name} is not set (see README)")
    return Path(v)


CUB_ROOT = _path("CUB_ROOT")                               # CUB_200_2011 폴더(없으면 prep_data.py가 받아서 풂)
CUB_TGZ = Path(E("EZPC_CUB_TGZ")) if E("EZPC_CUB_TGZ") else None   # 선택: 이미 받아 둔 CUB_200_2011.tgz
ASSETS = _path("EZPC_ASSETS")                              # best_A.pth, RN50_concept_matrix.pt, RN50_classname_embs.pt
EVAL = _path("E01_OUTPUT_DIR")                             # E01_E02_E07 evaluate 출력: image_results.npz, probe_training.json
FEATURES = _path("E01_FEATURES", str(EVAL / "features.npz"))
RN50 = _path("EZPC_RN50", str(ASSETS / "clip/RN50.pt"))
CONFIG_DIR = _path("EZPC_CONFIG_DIR", str(ROOT.parent / "E01_E02_E07" / "config"))   # study.json, concepts.csv
WORK_DIR = _path("EZPC_WORK_DIR")                          # 데이터 기록과 추출 묶음(약 0.5 GB)
URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
MD5 = E("EZPC_TGZ_MD5", "97eceeb196236b17998738112f37df78")
N_IMAGES = int(E("EZPC_EXPECT_IMAGES", "11788"))
N_TEST = int(E("EZPC_EXPECT_TEST", "5794"))
# E01_E02_E07 출력은 다시 만들면 파일 바이트가 달라지므로(npz 안 시각, GPU 수치) 기본으로는 해시를 확인하지 않음.
# 보고한 실행과 같은 파일인지 확인하려면 EZPC_PIN_E01_SHA=1.
PIN_E01 = E("EZPC_PIN_E01_SHA") == "1"

INPUT_SHA = {  # 공개 자산(EZPC 텐서, CLIP RN50 가중치)과 E01_E02_E07 출력
    "features.npz": (FEATURES, "a419a4a9109e5acb5b1798611ec5d5f22cda00e2f710d9aeb89b869398b1717d" if PIN_E01 else None),
    "best_A.pth": (ASSETS / "best_A.pth", "b90ee284a62ea8c6185973e5aea9cf662aa29be6c9bba56901c73e14a3f462c6"),
    "RN50_concept_matrix.pt": (ASSETS / "RN50_concept_matrix.pt", "55dedd882b04450243319ad84dc6a8e9be3c991bb9570f9bcd631b8683d5e345"),
    "RN50_classname_embs.pt": (ASSETS / "RN50_classname_embs.pt", "7ee003b84516eb5395ed6bde77cb7be0c3f014ecd1a5ee7c6cd9d71655a06c82"),
    "RN50.pt": (RN50, "afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762"),
    "image_results.npz": (EVAL / "image_results.npz", "da0cec2f007920e01e052f1132c9ebc73a90adf694d284e76bb87c1ad6c4584a" if PIN_E01 else None),
    "probe_training.json": (EVAL / "probe_training.json", "84edf96d280f6b662a15fc657ff70b291f1eedcaf884e01c78bd848973ace64a" if PIN_E01 else None),
}
META = {  # CUB_200_2011 안 경로 -> 기대 sha256(공식 배포본)
    "images.txt": "e1cfc5ed1f4bd1b838040784b6f75c44f7a25d9b31707a3adab49ec694618c1f",
    "parts/part_locs.txt": "5be41e1e1e9165ff19632da203e30384fe8a359347c545ffc12ab99155b0415f",
    "attributes/image_attribute_labels.txt": "5ebb9782d589f41a9c046bc7c5b1365e01839308e7cf88cbe83c0fb6d5362d98",
    "bounding_boxes.txt": "c19d9f096c15564793408e5ba054b8d715a6805819d98f037c977f369ef4abd3",
    "train_test_split.txt": "8bbbfcc09b4d3c9c6e3e40c9874bd863eb6658f4f456e472df1b33d3403d2600",
}
if E("EZPC_FIXTURE") == "1":  # 작은 시험 입력에서는 메타데이터·입력 해시를 확인하지 않음
    INPUT_SHA = {k: (p, None) for k, (p, _) in INPUT_SHA.items()}
    META = {k: None for k in META}


def sha256(p, algo="sha256"):
    h = hashlib.new(algo)
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()
