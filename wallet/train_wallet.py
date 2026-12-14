"""WALLET 학습 — Day 1 스모크 + 본 학습 공용.

감독: 하이브리드 경계 감독 (NIB 법칙) = 0.5 * 경계평균CE + 0.5 * 최종CE
halting: 경계 k에서의 정답 도달로 자동 라벨 — BCE.
Day1 데이터: 바이트 인코딩 합성 (토크나이저 무관, 처리량/기구 검증용)
"""
import argparse, random, sys, time
import torch
import torch.nn.functional as F

torch.set_num_threads(2)
try:
    import psutil, os
    psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
except Exception:
    pass

sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel, param_count
from muon import Muon

# ---- 합성 데이터: 연쇄 산수 텍스트를 바이트 id로 (vocab 32k 중 0~255만 사용) ----

def gen_chain(rng, length):
    v0 = rng.randint(5, 50); v = v0
    parts = [f"Start with {v0}."]
    for _ in range(length):
        op = rng.choice(["add", "sub", "mul"])
        if op == "add":
            x = rng.randint(1, 40); v += x; parts.append(f"Add {x}.")
        elif op == "sub":
            hi = min(40, max(1, v - 1)); x = rng.randint(1, hi); v -= x
            parts.append(f"Subtract {x}.")
        else:
            x = rng.randint(2, 5); v *= x; parts.append(f"Multiply by {x}.")
    parts.append(f"What is the final result? The answer is {v}")
    return " ".join(parts)


def encode_bytes(text, max_len):
    ids = list(text.encode("utf-8"))[:max_len]
    return ids


def make_batch(rng, bs, max_len, pad=0):
    seqs = []
    for _ in range(bs):
        ids = encode_bytes(gen_chain(rng, rng.randint(2, 4)), max_len)
        seqs.append(ids)
    L = max(len(s) for s in seqs)
    ids = torch.full((bs, L), pad, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--d", type=int, default=768)
    ap.add_argument("--n_core", type=int, default=8)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--out", default="smoke")
    args = ap.parse_args()

    device = "cuda"
    model = WalletModel(vocab=32000, d=args.d, heads=args.heads, n_core=args.n_core).to(device)
    n_params = param_count(model)
    print(f"파라미터: {n_params/1e6:.1f}M (unique)", flush=True)

    # Muon: 2D 트랜스포머 가중치 / AdamW: 임베딩, norm, halt, pos
    muon_params, adam_params = [], []
    for name, p in model.named_parameters():
        if p.ndim == 2 and "emb" not in name and "head" not in name and "halt" not in name:
            muon_params.append(p)
        else:
            adam_params.append(p)
    opt_muon = Muon(muon_params, lr=args.lr, weight_decay=0.01)
    opt_adam = torch.optim.AdamW(adam_params, lr=3e-3, betas=(0.9, 0.95))
    print(f"Muon 파라미터 {sum(p.numel() for p in muon_params)/1e6:.1f}M / Adam {sum(p.numel() for p in adam_params)/1e6:.1f}M", flush=True)

    rng = random.Random(0)
    torch.cuda.reset_peak_memory_stats()
    t_start = time.time()
    tokens_seen = 0
    for step in range(1, args.steps + 1):
        ids = make_batch(rng, args.bs, 512).to(device)
        tokens_seen += ids.numel()
        inp, tgt = ids[:, :-1], ids[:, 1:]
        logits_b, halts_b, logits_f, halt_f = model.forward_depths(inp, args.T)

        # 하이브리드 경계 감독: 최종 위치 예측 CE
        loss_final = F.cross_entropy(logits_f.reshape(-1, logits_f.size(-1)).float(), tgt.reshape(-1))
        loss_bound = sum(
            F.cross_entropy(lb.reshape(-1, lb.size(-1)).float(), tgt.reshape(-1)) for lb in logits_b
        ) / len(logits_b)
        loss = 0.5 * loss_bound + 0.5 * loss_final

        # halting 라벨: 경계 판독이 정답과 일치하는 첫 깊이를 1로 (이후도 1 유지), 그전은 0
        with torch.no_grad():
            correct_at = []
            for lb in logits_b:
                pred = lb.argmax(-1)
                correct_at.append((pred == tgt).float().mean(dim=1, keepdim=True))  # [B,1] 시퀀스 평균 근사
            # 단순화: 경계별 정답률 기반 소프트 라벨 대신 정확하면 1 (day1 스모크는 형식 검증)
            halt_labels = torch.cat(correct_at, dim=1)  # [B,T]
        halt_pred = torch.cat([torch.sigmoid(h[:, -1:, :]).squeeze(-1) for h in halts_b], dim=1)  # [B,T] 마지막 위치만
        # 근사: 시퀀스 마지막 토큰 위치의 halt만 학습 (day1 형식 검증용)
        if halt_pred.shape == halt_labels.shape:
            loss = loss + 0.1 * F.binary_cross_entropy(halt_pred, halt_labels.detach().float()[:, -halt_pred.shape[1]:].clamp(0, 1)[:, :halt_pred.shape[1]].reshape(halt_pred.shape))

        opt_muon.zero_grad(set_to_none=True)
        opt_adam.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_muon.step()
        opt_adam.step()

        if step % 20 == 0 or step == 1:
            el = time.time() - t_start
            tps = tokens_seen / el
            mem = torch.cuda.max_memory_allocated() / 1e9
            print(f"step {step}: loss {loss.item():.3f} (final {loss_final.item():.3f} bound {loss_bound.item():.3f}) "
                  f"| {tps/1000:.1f}k tok/s | peak {mem:.1f}GB", flush=True)

    el = time.time() - t_start
    tps = tokens_seen / el
    print(f"\n=== 스모크 완료: 평균 {tps/1000:.1f}k tok/s, peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB ===", flush=True)
    # 일주일 예산 추정 (16h x 7)
    week_tokens = tps * 16 * 3600 * 7 / 1e9
    print(f"이 처리량이면 일주일 ~{week_tokens:.1f}B 토큰", flush=True)

if __name__ == "__main__":
    main()
