"""halting 헤드 실전성 — 헤드 신호만으로 토큰별 조기정지 시뮬레이션."""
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
def run(T=8):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = model.emb(inp) + model.pos.weight[:inp.size(1)].unsqueeze(0)
        x = emb
        for blk in model.pre: x = blk(x)
        ces, halts = [], []
        for t in range(T):
            for blk in model.core: x = blk(x)
            if t < T - 1: x = x + emb
            z = model.norm(x)
            lg = model.head(z)
            ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), tgt.reshape(-1), reduction="none")
            ces.append(ce.reshape(tgt.shape).cpu())
            halts.append(model.halt(z).reshape(tgt.shape).cpu())
    return torch.stack(ces), torch.stack(halts)

ce, hh = run()
# 헤드 신호와 실제 개선의 상관: T1 halt logit vs 실제 T1→T4 개선
impr = ce[0] - ce[3]
h1 = hh[0]
im, hm = impr.flatten().float(), h1.flatten().float()
for q in range(4):
    lo, hi = hm.quantile(q/4), hm.quantile((q+1)/4)
    sel = (hm >= lo) & (hm <= hi)
    print(f"halt로짓 Q{q+1}: 평균 {hm[sel].mean():+.2f} → 실제 깊이 개선 {im[sel].mean():+.3f}")
# 헤드 기반 조기정지 시뮬레이션: halt 확률이 임계값 넘으면 그 깊이 출력 채택
for th in [0.0, 1.0]:
    p = torch.sigmoid(hh)
    chosen = torch.zeros_like(ce[0].float()); cost = 0; n = ce[0].numel()
    stopped = torch.zeros(ce[0].shape, dtype=torch.bool)
    for t in range(8):
        fire = (p[t] > th) & ~stopped
        chosen = torch.where(fire, ce[t].float(), chosen)
        stopped |= fire
        cost += (~stopped).float().sum().item() if t < 7 else 0
    chosen = torch.where(~stopped, ce[7].float(), chosen)  # 안 멈춘 건 최종 출력
    print(f"임계 {th}: 평균 CE {chosen.mean():.3f} | 상대 연산비용 추정 {cost/n/7*100:.0f}%  (고정T8 CE {ce[7].mean():.3f}, T4 {ce[3].mean():.3f})")
