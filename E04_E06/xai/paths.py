"""입력·출력 위치 설정 (모든 실험 스크립트 공용). 위치는 명령행 인자 또는 환경 변수로 받는다.

  --ezpc_code   / EZPC_CODE    EZPC 참조 구현 checkout. 여기서 `utils` 모듈(load_dataset_config, get_text_embs,
                               _encode_text)을 import 한다. 필수.
  --ezpc_assets / EZPC_ASSETS  EZPC 데이터 루트 (EZPC 저장소의 data/ 와 같은 구조):
                               CUB-200-2011/embeddings/ (공개 EZPC 임베딩), CUB-200-2011/config/, ImageNet/config/
                               기본값: <EZPC_CODE>/data
  --cub_root    / CUB_ROOT     CUB-200-2011 원본 폴더 (images/, images.txt, parts/, attributes/, bounding_boxes.txt,
                               선택: segmentations/). 기본값: <EZPC_ASSETS>/CUB-200-2011
  --ckpt        / EZPC_CKPT    공개 EZPC 체크포인트 best_A.pth. 기본값: <EZPC_CODE>/checkpoints/<CKPT_NAME>/best_A.pth
  --out         / OUT_DIR      결과 루트. 각 스크립트는 그 아래 하위 폴더에 쓴다. 기본값: ./results
"""
import os

CKPT_NAME = "CUB-200-2011_backbone_RN50_weight_5.0_epoch_10000_lr_0.01_bs_1000000"


def out_root():
    return os.environ.get("OUT_DIR") or "results"


def add_path_args(p, ckpt=True):
    p.add_argument("--ezpc_code", default=os.environ.get("EZPC_CODE"),
                   help="EZPC 참조 구현 checkout (환경 변수 EZPC_CODE)")
    p.add_argument("--ezpc_assets", default=os.environ.get("EZPC_ASSETS"),
                   help="EZPC 데이터 루트 (환경 변수 EZPC_ASSETS, 기본값 <ezpc_code>/data)")
    p.add_argument("--cub_root", default=os.environ.get("CUB_ROOT"),
                   help="CUB-200-2011 폴더 (환경 변수 CUB_ROOT, 기본값 <ezpc_assets>/CUB-200-2011)")
    if ckpt:
        p.add_argument("--ckpt", default=os.environ.get("EZPC_CKPT"),
                       help="공개 EZPC 체크포인트 best_A.pth (환경 변수 EZPC_CKPT)")


def resolve_paths(p, args):
    """빈 값에 기본값을 채우고 args.emb_dir (공개 EZPC 임베딩 폴더)를 더한다."""
    if not args.ezpc_code:
        p.error("set EZPC_CODE or pass --ezpc_code (checkout of the EZPC reference implementation)")
    args.ezpc_assets = args.ezpc_assets or os.path.join(args.ezpc_code, "data")
    args.cub_root = args.cub_root or os.path.join(args.ezpc_assets, "CUB-200-2011")
    if hasattr(args, "ckpt"):
        args.ckpt = args.ckpt or os.path.join(args.ezpc_code, "checkpoints", CKPT_NAME, "best_A.pth")
    args.emb_dir = os.path.join(args.ezpc_assets, "CUB-200-2011", "embeddings")
    return args
