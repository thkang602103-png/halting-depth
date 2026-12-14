"""B(두 상태) 정식 측정 — two-state forward로 사이클×잠복 깊이 곡면."""
import sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel

device = "cuda"
model = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
model.load_state_dict(torch.load("C:/Users/강/Desktop/halting-depth/wallet/ckpt_wallet_final.pt", weights_only=False, map_location=device)["model"])
model.eval()

arr = np.memmap("C:/Users/강/Desktop/halting-depth/wallet/data/shard_000.bin", dtype=np.uint16, mode="r")
rng = np.random.RandomState(0)
seqs = np.stack([arr[o:o+257].astype(np.int64) + 3 for o in rng.randint(0, len(arr)-258, 8)])
ids = torch.tensor(seqs, device=device)
inp, tgt = ids[:, :-1], ids[:, 1:]

@torch.no_grad()
def ts_curve(n_cycles, n_latent):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = model.emb(inp) + model.pos.weight[:inp.size(1)].unsqueeze(0)
        z = emb
        for blk in model.pre: z = blk(z)
        y = torch.zeros_like(z)
        rows = []
        for c in range(n_cycles):
            for i in range(n_latent):
                xw = z + y + emb
                for blk in model.core: xw = blk(xw)
                z = xw
            xw = y + z
            for blk in model.core: xw = blk(xw)
            y = xw
            lg = model.head(model.norm(y))
            ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), tgt.reshape(-1)).item()
            rows.append(round(ce, 3))
        return rows

print("cycles=4 latent=3 (학습 조건) — 사이클별 CE:")
print(ts_curve(4, 3))
print("cycles=8 latent=3 (2배 깊이) — 사이클별 CE:")
print(ts_curve(8, 3))
print("cycles=4 latent=6 (잠복 2배) — 사이클별 CE:")
print(ts_curve(4, 6))
