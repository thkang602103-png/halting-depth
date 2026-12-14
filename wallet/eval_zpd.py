"""난이도 교정 프로브 — 판별 구간(ZPD)을 찾는다. 학습 없이 기존 체크포인트로."""
import sys, random
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel
from train_main import SP

device = "cuda"

def build_easy(rng, d, ops, lo, hi):
    if d == 0 or rng.random() < 0.15:
        v = rng.randint(lo, hi); return str(v), v
    la, va = build_easy(rng, d - 1, ops, lo, hi); lb, vb = build_easy(rng, d - 1, ops, lo, hi)
    op = rng.choice(ops)
    v = va + vb if op == "+" else va * vb
    return f"({la} {op} {lb})", v

VARIANTS = {
    "덧셈만d2":     lambda r: build_easy(r, 2, ["+"], 2, 9),
    "덧셈만d3":     lambda r: build_easy(r, 3, ["+"], 2, 5),
    "덧곱d2작은수": lambda r: build_easy(r, 2, ["+", "*"], 2, 5),
    "현행d2~3":     lambda r: build_easy(r, r.choice([2,3]), ["+", "*"], 2, 9),
}

@torch.no_grad()
def run(model, ids, T, use_sc):
    inp = ids[:, :-1].to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = model.emb(inp) + model.pos.weight[:inp.size(1)].unsqueeze(0)
        x = emb
        for blk in model.pre: x = blk(x)
        for t in range(T):
            for blk in model.core: x = blk(x)
            if t < T - 1 and use_sc:
                psc = F.softmax(model.head(model.norm(x)), dim=-1)
                x = x + psc @ model.emb.weight
        lg = model.head(model.norm(x))
    return lg.float().argmax(-1).cpu()

base = "C:/Users/강/Desktop/halting-depth/wallet/"
MODELS = [("ctrlT1", "on_ctrl.pt", 1, False), ("plainT8", "plainft.pt", 8, False),
          ("plainT16", "plainft.pt", 16, False), ("scT8", "scft.pt", 8, True), ("scT16", "scft.pt", 16, True)]
seq, N = 192, 200

for vname, gen in VARIANTS.items():
    rng = random.Random(42)
    texts = []
    for i in range(N):
        s, v = gen(rng)
        texts.append(f"Evaluate {s}. The answer is {v}.")
    line = [vname]
    for mname, ck, T, use_sc in MODELS:
        m = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
        m.load_state_dict(torch.load(base + ck, weights_only=False, map_location=device)["model"]); m.eval()
        correct = 0
        for b0 in range(0, N, 25):
            batch = texts[b0:b0+25]
            ids = torch.zeros((len(batch), seq + 1), dtype=torch.long)
            masks = []
            for i, text in enumerate(batch):
                enc = [1] + [t + 3 for t in SP.encode(text)][:seq - 1]
                ids[i, :len(enc) + 1] = torch.tensor(enc + [2])
                pi = len(SP.encode(text[:text.index("The answer is") + len("The answer is")]))
                masks.append((pi + 1, len(enc) - 1))
            pred = run(m, ids, T, use_sc)
            for i in range(len(batch)):
                a, b = masks[i]
                if b <= a: continue
                tgt = ids[i, a+1:b+1]; pr = pred[i, a:b]
                if (pr[:len(tgt)] == tgt[:len(tgt)]).all(): correct += 1
        line.append(f"{mname} {correct/2:.0f}%")
        del m; torch.cuda.empty_cache()
    print(" | ".join(line), flush=True)
