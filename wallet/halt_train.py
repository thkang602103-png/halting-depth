"""halting 헤드 실전 훈련 + 적응정지 시뮬레이션.
본체 동결 — 토큰별 '앞으로 깊이 이득이 있는가'를 헤드가 예측하게 함."""
import sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel

device = "cuda"
torch.manual_seed(0)
model = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
model.load_state_dict(torch.load("C:/Users/강/Desktop/halting-depth/wallet/uniformT_ckpt_wallet_8000.pt", weights_only=False, map_location=device)["model"])
model.eval()
for p in model.parameters(): p.requires_grad_(False)
for p in model.halt.parameters(): p.requires_grad_(True)
opt = torch.optim.AdamW(model.halt.parameters(), lr=3e-3)

arrs = [np.memmap(f"C:/Users/강/Desktop/halting-depth/wallet/data/shard_{i:03d}.bin", dtype=np.uint16, mode="r") for i in range(31)]
rng = np.random.RandomState(1)
T, MARGIN = 8, 0.05

def sample(bs=8, seq=256):
    out = np.empty((bs, seq + 1), dtype=np.int64)
    for i in range(bs):
        a = arrs[rng.randint(len(arrs))]
        o = rng.randint(0, len(a) - seq - 1)
        out[i] = a[o:o + seq + 1].astype(np.int64) + 3
    return torch.tensor(out, device=device)

@torch.no_grad()
def depth_pass(ids):
    inp, tgt = ids[:, :-1], ids[:, 1:]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = model.emb(inp) + model.pos.weight[:inp.size(1)].unsqueeze(0)
        x = emb
        for blk in model.pre: x = blk(x)
        zs, ces = [], []
        for t in range(T):
            for blk in model.core: x = blk(x)
            if t < T - 1: x = x + emb
            z = model.norm(x)
            zs.append(z.detach())
            lg = model.head(z)
            ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), tgt.reshape(-1), reduction="none")
            ces.append(ce.reshape(tgt.shape).float().cpu())
    return zs, torch.stack(ces)  # [T,B,L]

def make_labels(ces):
    """깊이 t에서 정지 레이블: 남은 깊이의 최대 개선이 MARGIN 이하면 멈춰라(1)."""
    Tt = ces.shape[0]
    labels = torch.zeros_like(ces)
    for t in range(Tt):
        future_best = ces[t]
        for u in range(t + 1, Tt):
            future_best = torch.minimum(future_best, ces[u])
        gain = ces[t] - future_best  # 지금 멈추면 놓치는 이득
        labels[t] = (gain <= MARGIN).float()
    return labels

print("헤드 훈련 시작", flush=True)
for step in range(1, 601):
    ids = sample()
    zs, ces = depth_pass(ids)
    labels = make_labels(ces).to(device)
    tot_loss, n = 0, 0
    for t in range(T - 1):  # 마지막 깊이는 정지가 당연 — 제외
        z = zs[t]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = model.halt(z)
        loss = F.binary_cross_entropy_with_logits(h.reshape(-1).float(), labels[t].reshape(-1).to(device).float())
        opt.zero_grad(); loss.backward(); opt.step()
        tot_loss += loss.item(); n += 1
    if step % 100 == 0:
        print(f"step {step} loss {tot_loss/n:.3f}", flush=True)

# --- 적응정지 시뮬레이션 (헬드아웃 시드) ---
print("\n=== 적응정지 시뮬레이션 ===", flush=True)
rng = np.random.RandomState(777)  # 홀드아웃
ces_all, hh_all = [], []
for rep in range(4):
    ids = sample()
    zs, ces = depth_pass(ids)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        hs = [torch.sigmoid(model.halt(z).squeeze(-1).float()).cpu() for z in zs]
    ces_all.append(ces); hh_all.append(torch.stack(hs))
ce = torch.cat(ces_all, 1); hh = torch.cat(hh_all, 1)
print(f"고정 깊이 기준: T2 {ce[1].mean():.3f} | T4 {ce[3].mean():.3f} | T8 {ce[7].mean():.3f}")
best_fixed = ce[3].mean()
for th in [0.3, 0.5, 0.7]:
    chosen = torch.zeros_like(ce[0]); depth_cost = torch.zeros(ce[0].shape)
    stopped = torch.zeros(ce[0].shape, dtype=torch.bool)
    for t in range(T):
        fire = (hh[t] > th) & ~stopped
        chosen = torch.where(fire, ce[t], chosen)
        depth_cost = torch.where(fire, torch.tensor(float(t + 1)), depth_cost)
        stopped |= fire
    chosen = torch.where(~stopped, ce[T-1], chosen)
    depth_cost = torch.where(~stopped, torch.tensor(float(T)), depth_cost)
    q = chosen.mean().item(); c = depth_cost.mean().item()
    print(f"임계 {th}: CE {q:.3f} | 평균 깊이 {c:.2f} (고정T4 대비 품질 {best_fixed-q:+.3f}, 비용 {c/4*100:.0f}%)", flush=True)
