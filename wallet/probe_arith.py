"""M3 법칙 결승전: 산수(탐색 필요) vs 자연어(탐색 불필요)의 깊이 반응 비교."""
import sys, random
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel
from train_main import gen_chain, SP

device = "cuda"
rng = random.Random(7)

def arith_batch(bs=8, seq=256):
    out = torch.zeros((bs, seq + 1), dtype=torch.long)
    for i in range(bs):
        text = gen_chain(rng, rng.randint(3, 5))  # 긴 연쇄
        ids = [1] + [t + 3 for t in SP.encode(text)][:seq - 1]
        out[i, :len(ids) + 1] = torch.tensor(ids + [2])
    return out

arr = np.memmap("C:/Users/강/Desktop/halting-depth/wallet/data/shard_000.bin", dtype=np.uint16, mode="r")
r2 = np.random.RandomState(0)
natseq = np.stack([arr[o:o+257].astype(np.int64) + 3 for o in r2.randint(0, len(arr)-258, 8)])

@torch.no_grad()
def depth_curve_single(model, ids, T=16):
    inp, tgt = ids[:, :-1].to(device), ids[:, 1:].to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = model.emb(inp) + model.pos.weight[:inp.size(1)].unsqueeze(0)
        x = emb
        for blk in model.pre: x = blk(x)
        rows = []
        for t in range(T):
            for blk in model.core: x = blk(x)
            if t < T - 1: x = x + emb
            lg = model.head(model.norm(x))
            lgf = lg.reshape(-1, lg.size(-1)).float(); tgf = tgt.reshape(-1)
            msk = tgf != 0
            rows.append(round(F.cross_entropy(lgf[msk], tgf[msk]).item(), 3))
        return rows

@torch.no_grad()
def depth_curve_ts(model, ids, alpha, n_latent=3, cycles=6):
    inp, tgt = ids[:, :-1].to(device), ids[:, 1:].to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = model.emb(inp) + model.pos.weight[:inp.size(1)].unsqueeze(0)
        z = emb
        for blk in model.pre: z = blk(z)
        y = torch.zeros_like(z)
        rows = []
        for c in range(cycles):
            for i in range(n_latent):
                xw = z + y + emb
                for blk in model.core: xw = blk(xw)
                z = xw
            xw = y + z
            for blk in model.core: xw = blk(xw)
            y = y + alpha * (xw - y)
            lg = model.head(model.norm(y))
            lgf = lg.reshape(-1, lg.size(-1)).float(); tgf = tgt.reshape(-1)
            msk = tgf != 0
            rows.append(round(F.cross_entropy(lgf[msk], tgf[msk]).item(), 3))
        return rows

base = "C:/Users/강/Desktop/halting-depth/wallet/"
for name, ck in [("uniformT(단일)", "uniformT_ckpt_wallet_8000.pt"), ("segA4000(단일)", "segA_ckpt_wallet_4000.pt")]:
    m = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
    m.load_state_dict(torch.load(base + ck, weights_only=False, map_location=device)["model"]); m.eval()
    ar = depth_curve_single(m, arith_batch())
    na = depth_curve_single(m, torch.tensor(natseq))
    print(f"{name} 산수 T1/4/8/16: {[ar[i] for i in [0,3,7,15]]} | 반응 {round(ar[0]-min(ar),3)}")
    print(f"{name} 자연 T1/4/8/16: {[na[i] for i in [0,3,7,15]]} | 반응 {round(na[0]-min(na),3)}")
    del m; torch.cuda.empty_cache()

for name, ck, al in [("twostate a1.0", "alphaA1.0.pt", 1.0), ("twostate a0.3", "alphaA0.3.pt", 0.3)]:
    m = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
    m.load_state_dict(torch.load(base + ck, weights_only=False, map_location=device)["model"]); m.eval()
    ar = depth_curve_ts(m, arith_batch(), al)
    na = depth_curve_ts(m, torch.tensor(natseq), al)
    print(f"{name} 산수 c1..c6: {ar} | 반응 {round(ar[0]-min(ar),3)}")
    print(f"{name} 자연 c1..c6: {na} | 반응 {round(na[0]-min(na),3)}")
    del m; torch.cuda.empty_cache()
