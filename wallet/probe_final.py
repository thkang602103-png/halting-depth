"""최종 통제 판정: ctrlT1(비반복 용량통제) vs noreinj(재주입제거) — 중첩 산수 + 자연어 깊이 곡선."""
import sys, random
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel
from train_main import SP

device = "cuda"

def build_expr(rng, d):
    if d == 0 or rng.random() < 0.15:
        v = rng.randint(2, 9); return str(v), v
    la, va = build_expr(rng, d - 1); lb, vb = build_expr(rng, d - 1)
    op = rng.choice(["+", "*"])
    v = va + vb if op == "+" else va * vb
    return f"({la} {op} {lb})", v

def batch_nested(rng, bs, seq, depth):
    out = torch.zeros((bs, seq + 1), dtype=torch.long)
    am = torch.zeros((bs, seq + 1), dtype=torch.bool)
    for i in range(bs):
        s, v = build_expr(rng, depth)
        text = f"Evaluate {s}. The answer is {v}."
        ids = [1] + [t + 3 for t in SP.encode(text)][:seq - 1]
        pi = len(SP.encode(text[:text.index("The answer is") + len("The answer is")]))
        out[i, :len(ids) + 1] = torch.tensor(ids + [2])
        am[i, pi + 1:len(ids)] = True
    return out, am

arr = np.memmap("C:/Users/강/Desktop/halting-depth/wallet/data/shard_000.bin", dtype=np.uint16, mode="r")
r0 = np.random.RandomState(0)
nat = torch.tensor(np.stack([arr[o:o+257].astype(np.int64) + 3 for o in r0.randint(0, len(arr)-258, 8)]))

@torch.no_grad()
def curve(model, ids, am, T, reinj):
    inp, tgt = ids[:, :-1].to(device), ids[:, 1:].to(device)
    am2 = am[:, 1:].reshape(-1).to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = model.emb(inp) + model.pos.weight[:inp.size(1)].unsqueeze(0)
        x = emb
        for blk in model.pre: x = blk(x)
        rows = []
        for t in range(T):
            for blk in model.core: x = blk(x)
            if t < T - 1: x = x + reinj * emb
            lg = model.head(model.norm(x))
            lgf = lg.reshape(-1, lg.size(-1)).float(); tgf = tgt.reshape(-1)
            if am2.any():
                rows.append(round(F.cross_entropy(lgf[am2], tgf[am2]).item(), 3))
            else:
                rows.append(round(F.cross_entropy(lgf, tgf).item(), 3))
        return rows

base = "C:/Users/강/Desktop/halting-depth/wallet/"
tests = []
if len(sys.argv) > 1:
    for spec in sys.argv[1:]:
        name, ck, reinj = spec.split(":")
        tests.append((name, ck, float(reinj)))
am_none = torch.zeros((8, 257), dtype=torch.bool)
for name, ck, reinj in tests:
    m = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
    m.load_state_dict(torch.load(base + ck, weights_only=False, map_location=device)["model"]); m.eval()
    na = curve(m, nat, am_none, 16, reinj)
    print(f"{name} 자연 T1/4/8/16: {[na[i] for i in [0,3,7,15]]} | 반응 {round(na[0]-min(na),3)}", flush=True)
    for d in [2, 3]:
        rng = random.Random(100 + d)
        ids, am = batch_nested(rng, 8, 192, d)
        r = curve(m, ids, am, 16, reinj)
        print(f"{name} 중첩{d} T1/2/4/8/16: {[r[i] for i in [0,1,3,7,15]]} | 반응 {round(r[0]-min(r),3)}", flush=True)
    del m; torch.cuda.empty_cache()
