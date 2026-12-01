"""EZPC 개념 행렬 A 학습 (EZPC 저자 공개 코드의 train.py + model.py를 그대로 옮긴 것).

저자 구현과 같은 점
  - A = Φᵀ (d×m) 로 초기화, Adam(lr), 매 step 뒤 A의 열을 단위 길이로 정규화
  - loss = mse_loss(A, Φᵀ) + λ · KL(softmax(v Tᵀ) ‖ softmax(v A Aᵀ Tᵀ))   (F.kl_div(..., 'batchmean'), 온도 없음)
  - 학습 이미지: seen 160종 train 임베딩, 종 문장: 200종 전체 "a photo of {c}"
  - DataLoader(shuffle=True) 순서로 minibatch, epoch 평균 total loss가 가장 낮은 epoch 끝의 A를 best_A로 저장
  - set_seed(1234), cudnn deterministic
batch_size 기본값 1e6은 학습 이미지 수보다 커서 사실상 full batch다 (셔플은 결과에 영향 없음).
"""
import random
import time

import numpy as np
import torch
import torch.nn.functional as F


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ezpc_losses(A, phi_T, x, ty):
    matching = F.mse_loss(A, phi_T)
    clip_probs = F.softmax(x @ ty.T, dim=1)
    ezpc_log_probs = F.log_softmax(x @ A @ A.T @ ty.T, dim=1)
    recon = F.kl_div(ezpc_log_probs, clip_probs, reduction="batchmean")
    return matching, recon


def train_A(train_embs, class_embs, phi, lam, epochs=10000, lr=0.01, batch_size=1_000_000,
            seed=1234, device="cuda", log_every=500):
    """train_embs (n,d), class_embs (K,d), phi (m,d) → (best_A (d,m) cpu, log dict)."""
    set_seed(seed)
    vx = F.normalize(train_embs.float(), dim=1).to(device)
    ty = class_embs.float().to(device)
    phi_T = phi.float().T.contiguous().to(device)
    A = torch.nn.Parameter(phi_T.clone())
    opt = torch.optim.Adam([A], lr=lr)
    n = vx.shape[0]

    best = {"total": None, "epoch": -1}
    best_A = A.detach().clone()
    history = []
    t0 = time.time()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        sums = {"matching": 0.0, "recon": 0.0, "total": 0.0}
        n_batches = 0
        for s in range(0, n, batch_size):
            x = vx[perm[s:s + batch_size].to(device)]
            matching, recon = ezpc_losses(A, phi_T, x, ty)
            total = matching + lam * recon
            opt.zero_grad()
            total.backward()
            opt.step()
            with torch.no_grad():                                    # model.normalize_weights()
                A.copy_(A / (A.norm(dim=0, keepdim=True) + 1e-8))
            sums["matching"] += float(matching)
            sums["recon"] += float(recon)
            sums["total"] += float(total)
            n_batches += 1
        ep = {k: v / n_batches for k, v in sums.items()}
        # 저자 코드와 같이: 이 epoch의 (갱신 전) 평균 loss가 최저이면 갱신 후 A를 저장
        if best["total"] is None or ep["total"] < best["total"]:
            best = {"total": ep["total"], "matching": ep["matching"], "recon": ep["recon"], "epoch": epoch}
            best_A = A.detach().clone()
        if epoch % log_every == 0 or epoch == epochs - 1:
            history.append({"epoch": epoch, **ep})

    # best_A에서 다시 계산한 loss (보고용)
    with torch.no_grad():
        m_best, r_best = ezpc_losses(best_A, phi_T, vx, ty)
    log = {
        "lambda": lam, "epochs": epochs, "lr": lr, "batch_size": batch_size, "seed": seed, "n_train": n,
        "best_epoch": best["epoch"], "best_epoch_loss": best,
        "best_A_loss": {"matching": float(m_best), "recon": float(r_best),
                        "total": float(m_best + lam * r_best)},
        "history": history, "train_seconds": round(time.time() - t0, 1),
    }
    return best_A.cpu(), log
