"""판독 순서(재주입 전/후) × 모델 — 진상 규명."""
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

@torch.no_grad()
def depth_curve(ckpt, order, T=32):
    model = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
    model.load_state_dict(torch.load(ckpt, weights_only=False, map_location=device)["model"])
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = model.emb(inp) + model.pos.weight[:inp.size(1)].unsqueeze(0)
        x = emb
        for blk in model.pre: x = blk(x)
        out = []
        for t in range(1, T+1):
            for blk in model.core: x = blk(x)
            if order == "post" and t < T: x = x + emb   # 재주입 후 판독
            lg = model.head(model.norm(x))
            ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), tgt.reshape(-1)).item()
            out.append(ce)
            if order == "pre" and t < T: x = x + emb    # 판독 후 재주입
    return out

for name, ck in [("segA", "segA_ckpt_wallet_final.pt"), ("uniformT", "uniformT_ckpt_wallet_8000.pt")]:
    for order in ["post", "pre"]:
        c = depth_curve(f"C:/Users/강/Desktop/halting-depth/wallet/{ck}", order)
        pts = {t: round(c[t-1], 2) for t in [2, 4, 8, 16, 24, 32]}
        print(f"{name:9s} {order}: {pts}", flush=True)
