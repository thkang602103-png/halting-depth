"""토큰별 깊이 필요도 — halting 기반의 실존 여부 측정."""
import sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel

device = "cuda"
arr = np.memmap("C:/Users/강/Desktop/halting-depth/wallet/data/shard_000.bin", dtype=np.uint16, mode="r")
rng = np.random.RandomState(0)
seqs = np.stack([arr[o:o+257].astype(np.int64) + 3 for o in rng.randint(0, len(arr)-258, 8)])
ids = torch.tensor(seqs, device=device)
inp, tgt = ids[:, :-1], ids[:, 1:]

model = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
model.load_state_dict(torch.load("C:/Users/강/Desktop/halting-depth/wallet/uniformT_ckpt_wallet_8000.pt", weights_only=False, map_location=device)["model"])
model.eval()

@torch.no_grad()
def per_token(T=8):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = model.emb(inp) + model.pos.weight[:inp.size(1)].unsqueeze(0)
        x = emb
        for blk in model.pre: x = blk(x)
        ces = []
        for t in range(T):
            for blk in model.core: x = blk(x)
            lg = model.head(model.norm(x))
            ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), tgt.reshape(-1), reduction="none")
            ces.append(ce.reshape(tgt.shape).cpu())
    return torch.stack(ces)  # [T, B, L]

ce = per_token()
ce1, ce8, ce16 = ce[0], ce[3], ce[7]
impr = (ce1 - ce8)  # 토큰별 T1→T8 개선폭
print(f"토큰 총수: {impr.numel()}")
print(f"T1 평균 CE {ce1.mean():.3f} | T8 {ce8.mean():.3f} | T16 {ce16.mean():.3f}")
print(f"T1→T8 개선폭 분포: 평균 {impr.mean():.3f} | 표준편차 {impr.std():.3f}")
print(f"개선 큰 토큰(>1.0): {(impr > 1.0).float().mean()*100:.1f}%")
print(f"개선 거의 없음(|x|<0.1): {(impr.abs() < 0.1).float().mean()*100:.1f}%")
print(f"오히려 악화(<-0.1): {(impr < -0.1).float().mean()*100:.1f}%")
# T1에서 이미 좋은 토큰 vs 나쁜 토큰 — 깊이 필요도 상관
easy = ce1 < 1.0; hard = ce1 > 5.0
print(f"T1 쉬운 토큰(CE<1) 비율 {easy.float().mean()*100:.1f}% — 그들의 T1→T8 개선 {impr[easy].mean():.3f}")
print(f"T1 어려운 토큰(CE>5) 비율 {hard.float().mean()*100:.1f}% — 그들의 T1→T8 개선 {impr[hard].mean():.3f}")
# halting 시뮬레이션: 토큰별 최적 깊이에서 멈춘다면
best = torch.minimum(torch.minimum(ce1, ce8), ce16)
print(f"오라클 halting 평균 CE: {best.mean():.3f} (T8 고정 {ce8.mean():.3f} 대비)")
