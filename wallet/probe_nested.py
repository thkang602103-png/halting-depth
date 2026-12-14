"""진짜 결승전: 중첩 괄호 산수 — 얕으면 못 푸는 과제에서 깊이 반응 판정."""
import sys, random
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel
from train_main import SP

device = "cuda"

def gen_nested(rng, depth):
    """중첩 괄호 수식 생성. depth 만큼 괄호가 겹침."""
    def expr(d):
        if d == 0 or rng.random() < 0.3:
            return str(rng.randint(2, 9)), rng.randint(2, 9) if False else None
        # 리프 또는 합성
        if rng.random() < 0.4 or d == 0:
            v = rng.randint(2, 9); return str(v), v
        a, va = expr(d - 1); b, vb = expr(d - 1)
        op = rng.choice(["+", "*"])
        v = va + vb if op == "+" else va * vb
        return f"({a} {op} {b})", v
    # 리프 보장을 위해 직접 구성
    def build(d):
        if d == 0:
            v = rng.randint(2, 9); return str(v), v
        if rng.random() < 0.25:
            v = rng.randint(2, 9); return str(v), v
        la, va = build(d - 1); lb, vb = build(d - 1)
        op = rng.choice(["+", "*"])
        v = va + vb if op == "+" else va * vb
        return f"({la} {op} {lb})", v
    s, v = build(depth)
    return f"Evaluate {s}. The answer is {v}.", v

def batch_nested(rng, bs, seq, depth):
    out = torch.zeros((bs, seq + 1), dtype=torch.long)
    ans_mask = torch.zeros((bs, seq + 1), dtype=torch.bool)
    for i in range(bs):
        text, v = gen_nested(rng, depth)
        ids = [1] + [t + 3 for t in SP.encode(text)][:seq - 1]
        # 정답 숫자 위치 마스킹: "The answer is" 이후 토큰들
        prefix_ids = SP.encode(text[:text.index("The answer is") + len("The answer is")])
        lo = len(prefix_ids) + 1  # +3 오프셋/BOS 보정은 근사 — 마스크는 넉넉히
        out[i, :len(ids) + 1] = torch.tensor(ids + [2])
        ans_mask[i, lo:len(ids)] = True
    return out, ans_mask

@torch.no_grad()
def masked_ce_single(model, ids, am, T=16):
    inp, tgt = ids[:, :-1].to(device), ids[:, 1:].to(device)
    am = am[:, 1:].to(device)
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
            msk = am.reshape(-1)
            rows.append(round(F.cross_entropy(lgf[msk], tgf[msk]).item(), 3) if msk.any() else float("nan"))
        return rows

base = "C:/Users/강/Desktop/halting-depth/wallet/"
for depth in [2, 3]:
    rng = random.Random(100 + depth)
    ids, am = batch_nested(rng, 8, 192, depth)
    for name, ck in [("nestedFT", "ckpt_wallet_final.pt")]:
        m = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
        m.load_state_dict(torch.load(base + ck, weights_only=False, map_location=device)["model"]); m.eval()
        r = masked_ce_single(m, ids, am)
        print(f"중첩{depth} {name}: T1/2/4/8/16 정답CE = {[r[i] for i in [0,1,3,7,15]]} | 반응 {round(r[0]-min(r),3)}", flush=True)
        del m; torch.cuda.empty_cache()
# 샘플 출력
print("예시:", gen_nested(random.Random(1), 3)[0][:120])
