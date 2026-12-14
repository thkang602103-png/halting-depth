"""학습 중 eval의 정확한 복제 — 시퀀스 길이/샘플링까지 동일하게."""
import sys, random
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel

device = "cuda"
model = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
model.load_state_dict(torch.load("C:/Users/강/Desktop/halting-depth/wallet/segA_ckpt_wallet_2000.pt", weights_only=False, map_location=device)["model"])
model.eval()

# 학습 eval과 동일: 자연배치 8개, seq 512
arrs = [np.memmap(f"C:/Users/강/Desktop/halting-depth/wallet/data/shard_{i:03d}.bin", dtype=np.uint16, mode="r") for i in range(31)]
rng = random.Random(2026)
bs, seq = 8, 512
out = np.empty((bs, seq + 1), dtype=np.int64)
for i in range(bs):
    a = arrs[rng.randrange(len(arrs))]
    off = rng.randrange(0, len(a) - seq - 1)
    out[i] = a[off:off + seq + 1].astype(np.int64) + 3
ev = torch.tensor(out, device=device)
einp, etgt = ev[:, :-1], ev[:, 1:]

with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    emb = model.emb(einp) + model.pos.weight[:einp.size(1)].unsqueeze(0)
    x = emb
    for blk in model.pre: x = blk(x)
    depth_loss = []
    for t in range(8):
        for blk in model.core: x = blk(x)
        if t < 7: x = x + emb
        lg = model.head(model.norm(x))
        ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), etgt.reshape(-1))
        depth_loss.append(round(ce.item(), 3))
    print("정확복제 eval T1..T8:", depth_loss)
