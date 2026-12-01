"""보조 검증: 저자 원본 학습 코드(model.EZPC + train.optimize_param)로 A를 다시 학습한다.

task 0–2: 저자 코드 그대로 (공개 splits/RN50_seen_train_embs.pt), λ = 0.1 / 5 / 100
          → E08의 ezpc_train.py 결과(ckpt/A_lam_*.pt)와 같은지 비교
task 3  : λ=5, 학습 이미지를 "실제로 seen 종인 train 이미지"로만 다시 구성 (clean split)
          공개 RN50_train_embeddings.pt의 각 행을 E00 직접 추출 train 임베딩(이미지 ID·정답 라벨 보유)과
          최근접 매칭해 실제 종을 복원한 뒤 seen 160종 행만 사용한다.
          공개 train_ids.pt가 임베딩 순서와 어긋나 있으면(백본별 추출이 같은 파일을 덮어씀) 공개 seen split에
          unseen 종 이미지가 섞였을 수 있으므로, 그 영향을 직접 잰다.
텍스트 임베딩은 저자 학습 코드처럼 즉석 계산하는 대신 공개 캐시(RN50_classname_embs.pt, RN50_concept_matrix.pt)를
쓴다 (E00에서 직접 계산값과 cos ≥ 0.999996 확인). E08과 같은 입력을 쓰기 위함이다.
"""
import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from verify_common import import_authors, make_dataset_root

TASKS = {0: (0.1, "official_seen_train"), 1: (5.0, "official_seen_train"), 2: (100.0, "official_seen_train"),
         3: (5.0, "clean_seen_train")}


def recover_train_labels(off_train, ours_path):
    """공개 train 임베딩 각 행의 실제 종을 E00 직접 추출 임베딩과의 최근접(종 제한 없음)으로 복원."""
    o = torch.load(ours_path, map_location="cpu", weights_only=False)
    is_tr = torch.tensor(o["is_train"]).bool()
    ox = F.normalize(o["image_embs"].float()[is_tr], dim=1)
    oy = torch.tensor(o["labels"])[is_tr]
    sim = off_train @ ox.T
    best, nn = sim.max(1)
    return oy[nn], best, nn


def main(a):
    AU, AM, AT, _ = import_authors(a.repo)
    lam, mode = TASKS[a.task]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    root = make_dataset_root(Path(a.local) / "ds", a.emb_dir, a.config_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    AU.set_seed(1234)                                                     # train.py __main__과 동일
    emb = Path(a.emb_dir)
    load = lambda p: torch.load(p, map_location="cpu", weights_only=True)
    class_name_embs = load(emb / "RN50_classname_embs.pt").float().to(device)
    concept_matrix = load(emb / "RN50_concept_matrix.pt").float().to(device)
    info = {"task": a.task, "lambda": lam, "mode": mode, "authors_commit": "f4fb366"}

    if mode == "official_seen_train":
        train_x = AU.load_train_embeddings(str(root), "CUB-200-2011", "RN50")   # 저자 함수 그대로
    else:
        split = load(emb / "splits" / "class_split.pt")
        seen = set(int(c) for c in split["seen_classes"])
        off = F.normalize(load(emb / "RN50_train_embeddings.pt").float(), dim=1)
        y_rec, cos, _ = recover_train_labels(off, a.ours_embs)
        info.update({"n_official_train": len(off), "recover_cos_min": float(cos.min()),
                     "recover_cos_mean": float(cos.mean()), "n_cos_below_min": int((cos <= a.min_cos).sum())})
        if float((cos > a.min_cos).float().mean()) >= 0.95:
            keep = torch.tensor([int(c) in seen for c in y_rec]) & (cos > a.min_cos)
            train_x = off[keep]
            info["clean_source"] = "official_train_embs_with_recovered_labels"
        else:                                                            # 복원 실패: 직접 추출 임베딩 사용
            o = torch.load(a.ours_embs, map_location="cpu", weights_only=False)
            is_tr = torch.tensor(o["is_train"]).bool()
            oy = torch.tensor(o["labels"])[is_tr]
            keep = torch.tensor([int(c) in seen for c in oy])
            train_x = F.normalize(o["image_embs"].float()[is_tr], dim=1)[keep]
            info["clean_source"] = "E00_ours_train_embs"
        info["n_clean_seen_train"] = int(keep.sum())
    info["n_train"] = int(train_x.shape[0])
    print(json.dumps(info), flush=True)

    loader = DataLoader(train_x, batch_size=1_000_000, shuffle=True, pin_memory=False)   # train.py와 동일
    model = AM.EZPC(concept_matrix, lam).to(device)
    t0 = time.time()
    best_A, m_list, r_list, t_list = AT.optimize_param(model, loader, class_name_embs, a.epochs, 0.01, device)
    info.update({"train_seconds": round(time.time() - t0, 1), "final_total": t_list[-1],
                 "best_epoch": int(min(range(len(t_list)), key=lambda i: t_list[i])),
                 "best_total": float(min(t_list))})
    tag = f"task{a.task}_lam_{lam:g}_{mode}"
    torch.save(best_A.cpu(), out / f"A_{tag}.pth")
    (out / f"info_{tag}.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", type=int, required=True)
    p.add_argument("--repo", required=True)
    p.add_argument("--emb_dir", required=True)
    p.add_argument("--config_dir", required=True)
    p.add_argument("--ours_embs", required=True)
    p.add_argument("--local", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--epochs", type=int, default=10000)
    p.add_argument("--min_cos", type=float, default=0.9)
    main(p.parse_args())
