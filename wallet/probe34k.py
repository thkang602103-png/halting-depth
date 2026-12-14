"""34k 체크포인트 진단 — 생성 시연 + 심층 깊이 붕괴 곡선 + 상태 드리프트."""
import sys
import numpy as np, torch, torch.nn.functional as F
import sentencepiece as spm
sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel

device = "cuda"
model = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
ck = torch.load("C:/Users/강/Desktop/halting-depth/wallet/segA_ckpt_wallet_final.pt", weights_only=False, map_location=device)
model.load_state_dict(ck["model"])
model.eval()
sp = spm.SentencePieceProcessor("C:/Users/강/Desktop/halting-depth/wallet/tokenizer.model")

def enc(t): return [1] + [x + 3 for x in sp.encode(t)]
def dec(ids): return sp.decode([max(0, i - 3) for i in ids if i >= 3])

# --- 1. 생성 시연: T=4 깊이로 greedy 40토큰 ---
@torch.no_grad()
def generate(prompt, T, n=40):
    ids = enc(prompt)
    for _ in range(n):
        x = torch.tensor([ids], device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lb, hb, lf, hf = model.forward_depths(x, T)
        nxt = lf[0, -1].argmax().item()
        if nxt in (0, 2): break
        ids.append(nxt)
    return dec(ids)

print("=== 생성 시연 (T=4, greedy) ===")
for p in ["Once upon a time", "The little girl", "Start with 20. Add 5. Multiply by 2. What is the final result? The answer is"]:
    print(f"\n[{p}]")
    print(generate(p, 4)[:300])

# --- 2. 심층 깊이 곡선 T1..32 + 상태 드리프트 ---
print("\n=== 심층 깊이 T1..32: CE와 상태 잔차 ===")
arr = np.memmap("C:/Users/강/Desktop/halting-depth/wallet/data/shard_000.bin", dtype=np.uint16, mode="r")
rng = np.random.RandomState(0)
seqs = np.stack([arr[o:o+257].astype(np.int64) + 3 for o in rng.randint(0, len(arr)-258, 8)])
ids = torch.tensor(seqs, device=device)
inp, tgt = ids[:, :-1], ids[:, 1:]
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    emb = model.emb(inp) + model.pos.weight[:inp.size(1)].unsqueeze(0)
    x = emb
    for blk in model.pre: x = blk(x)
    prev = None
    for t in range(1, 33):
        for blk in model.core: x = blk(x)
        x_inj = x + emb
        z = model.norm(x)
        lg = model.head(z)
        ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), tgt.reshape(-1)).item()
        resid = (z - prev).norm(dim=-1).mean().item() if prev is not None else float("nan")
        prev = z.clone()
        x = x_inj
        print(f"T{t:2d}: CE {ce:.3f} | 잔차 {resid:.3f}")
