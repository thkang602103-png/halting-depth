"""α 모델 측정: 깊이 반응(사이클 1→4) + 안정성(2배 깊이 드리프트). 사용: probe_alpha.py CKPT ALPHA"""
import sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel

ckpt, alpha = sys.argv[1], float(sys.argv[2])
device = "cuda"
model = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
model.load_state_dict(torch.load(ckpt, weights_only=False, map_location=device)["model"])
model.eval()
arr = np.memmap("C:/Users/강/Desktop/halting-depth/wallet/data/shard_000.bin", dtype=np.uint16, mode="r")
rng = np.random.RandomState(0)
seqs = np.stack([arr[o:o+257].astype(np.int64) + 3 for o in rng.randint(0, len(arr)-258, 8)])
ids = torch.tensor(seqs, device=device)
inp, tgt = ids[:, :-1], ids[:, 1:]

@torch.no_grad()
def curve(n_cycles, n_latent=3):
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
            y = y + alpha * (xw - y)
            lg = model.head(model.norm(y))
            rows.append(round(F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), tgt.reshape(-1)).item(), 3))
        return rows

r4, r8 = curve(4), curve(8)
resp = round(r4[0] - r4[3], 3)
drift = round(r8[7] - r4[3], 3)
print(f"RESULT alpha={alpha}: c1..c4={r4} | c8={r8[7]} | 반응={resp} 드리프트={drift}", flush=True)
