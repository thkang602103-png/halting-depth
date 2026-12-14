"""500문제 정확도 평가 — teacher-forced 정답 토큰 exact match. 사용: eval_exact.py name:ckpt:T ..."""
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

@torch.no_grad()
def run(model, ids, T):
    inp = ids[:, :-1].to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = model.emb(inp) + model.pos.weight[:inp.size(1)].unsqueeze(0)
        x = emb
        for blk in model.pre: x = blk(x)
        lg = None
        for t in range(T):
            for blk in model.core: x = blk(x)
            if t < T - 1:
                zsc = model.norm(x)
                psc = F.softmax(model.head(zsc), dim=-1)
                if USE_SC:
                    x = x + psc @ model.emb.weight
        lg = model.head(model.norm(x))
    return lg.float().argmax(-1).cpu()

USE_SC = False
base = "C:/Users/강/Desktop/halting-depth/wallet/"

# 문제 생성: 중첩2~3 혼합 500문제, 고정 시드
rng = random.Random(999)
probs, seq = [], 192
for i in range(500):
    d = rng.choice([2, 3])
    s, v = build_expr(rng, d)
    probs.append(f"Evaluate {s}. The answer is {v}.")

for spec in sys.argv[1:]:
    name, ck, T, sc = spec.split(":")
    T = int(T); USE_SC = sc == "sc"
    m = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
    m.load_state_dict(torch.load(base + ck, weights_only=False, map_location=device)["model"]); m.eval()
    tok_correct, tok_total, prob_correct = 0, 0, 0
    for b0 in range(0, 500, 25):
        batch = probs[b0:b0+25]
        ids = torch.zeros((len(batch), seq + 1), dtype=torch.long)
        masks, answers = [], []
        for i, text in enumerate(batch):
            enc = [1] + [t + 3 for t in SP.encode(text)][:seq - 1]
            ids[i, :len(enc) + 1] = torch.tensor(enc + [2])
            pi = len(SP.encode(text[:text.index("The answer is") + len("The answer is")]))
            ans_start, ans_end = pi + 1, len(enc) - 1  # 정답 숫자 토큰 구간 (EOS 직전까지)
            masks.append((ans_start, ans_end))
        pred = run(m, ids, T)
        for i in range(len(batch)):
            a, b = masks[i]
            if b <= a: continue
            tgt = ids[i, a+1:b+1]  # teacher-forced shift
            pr = pred[i, a:b]
            n = len(tgt)
            tok_correct += (pr[:n] == tgt[:n]).sum().item(); tok_total += n
            if (pr[:n] == tgt[:n]).all(): prob_correct += 1
    print(f"RESULT {name} T{T}{'sc' if USE_SC else ''}: 정답토큰정확도 {tok_correct/max(tok_total,1)*100:.1f}% | 문제완전정답 {prob_correct}/500 = {prob_correct/5:.1f}%", flush=True)
    del m; torch.cuda.empty_cache()
