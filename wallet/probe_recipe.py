"""레시피 판정 프로브 — halting 토양 측정. 사용: probe_recipe.py name:ckpt:reinj ..."""
import sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel

device = "cuda"
arr = np.memmap("C:/Users/강/Desktop/halting-depth/wallet/data/shard_005.bin", dtype=np.uint16, mode="r")
rng = np.random.RandomState(31337)  # 고정 홀드아웃
seqs = np.stack([arr[o:o+257].astype(np.int64) + 3 for o in rng.randint(0, len(arr)-258, 32)])
ids = torch.tensor(seqs, device=device)
inp, tgt = ids[:, :-1], ids[:, 1:]

@torch.no_grad()
def profile(model, reinj, T=8):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = model.emb(inp) + model.pos.weight[:inp.size(1)].unsqueeze(0)
        x = emb
        for blk in model.pre: x = blk(x)
        ces = []
        for t in range(T):
            for blk in model.core: x = blk(x)
            if t < T - 1: x = x + reinj * emb
            lg = model.head(model.norm(x))
            ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), tgt.reshape(-1), reduction="none")
            ces.append(ce.reshape(tgt.shape).float().cpu())
    return torch.stack(ces)

base = "C:/Users/강/Desktop/halting-depth/wallet/"
print(f"{'모델':14s} {'T1':>5s} {'T2':>5s} {'T4':>5s} {'T8':>5s} | {'깊이반응':>6s} {'오라클':>6s} {'분산':>5s}")
for spec in sys.argv[1:]:
    name, ck, reinj = spec.split(":")
    m = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
    m.load_state_dict(torch.load(base + ck, weights_only=False, map_location=device)["model"]); m.eval()
    ce = profile(m, float(reinj))
    c1, c2, c4, c8 = ce[0].mean(), ce[1].mean(), ce[3].mean(), ce[7].mean()
    resp = (ce[0] - ce[3]).mean()
    impr = ce[0] - ce[3]
    oracle = torch.minimum(torch.minimum(ce[0], ce[3]), ce[7]).mean()
    print(f"{name:14s} {c1:.3f} {c2:.3f} {c4:.3f} {c8:.3f} | {resp:+.3f} {oracle-c4:+.3f} {impr.std():.3f}", flush=True)
    del m; torch.cuda.empty_cache()
