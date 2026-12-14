"""HRM 메커니즘 사전 검증: 수렴 후 리셋(emb 재주입 강화/상태 재초기화)이 계산을 되살리는가?"""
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
def reset_test(ckpt):
    model = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
    model.load_state_dict(torch.load(ckpt, weights_only=False, map_location=device)["model"])
    model.eval()
    out = {}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = model.emb(inp) + model.pos.weight[:inp.size(1)].unsqueeze(0)
        def ce(x):
            lg = model.head(model.norm(x))
            return round(F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), tgt.reshape(-1)).item(), 3)
        # 시나리오 1: 표준 연속 반복 (기준선)
        x = emb
        for blk in model.pre: x = blk(x)
        ces = []
        for t in range(16):
            for blk in model.core: x = blk(x)
            if t < 15: x = x + emb
            ces.append(ce(x))
        out["연속반복"] = [ces[1], ces[3], ces[7], ces[15]]
        # 시나리오 2: 4회마다 상태 리셋 (x = emb + 약한 이전 상태)
        x = emb
        for blk in model.pre: x = blk(x)
        ces2 = []
        for t in range(16):
            if t > 0 and t % 4 == 0:
                x = emb + 0.3 * x  # 리셋: 입력으로 재초기화 + 잔여 기억
            for blk in model.core: x = blk(x)
            if t < 15: x = x + emb
            ces2.append(ce(x))
        out["4회마다리셋"] = [ces2[1], ces2[3], ces2[7], ces2[15]]
        # 시나리오 3: 완전 리셋 (x = emb)
        x = emb
        for blk in model.pre: x = blk(x)
        ces3 = []
        for t in range(16):
            if t > 0 and t % 4 == 0:
                x = emb
            for blk in model.core: x = blk(x)
            if t < 15: x = x + emb
            ces3.append(ce(x))
        out["완전리셋"] = [ces3[1], ces3[3], ces3[7], ces3[15]]
    return out

for name, ck in [("uniformT", "uniformT_ckpt_wallet_8000.pt")]:
    r = reset_test(f"C:/Users/강/Desktop/halting-depth/wallet/{ck}")
    print(f"== {name} (T2/T4/T8/T16 CE) ==")
    for k, v in r.items():
        print(f"  {k}: {v}")
