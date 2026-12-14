"""벤치 v3 — bf16 CE(업캐스트 없음) + 코어 gradient checkpointing."""
import sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel
from muon import Muon
from torch.utils.checkpoint import checkpoint

device = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True

# 코어 블록을 checkpoint로 감싼 forward를 직접 구현
def forward_ckpt(model, ids, T):
    B, L = ids.shape
    emb = model.emb(ids) + model.pos.weight[:L].unsqueeze(0)
    x = emb
    for blk in model.pre:
        x = blk(x)
    logits_out = []
    for t in range(T):
        for blk in model.core:
            x = checkpoint(blk, x, use_reentrant=False)
        if t < T - 1:
            x = x + emb
        z = model.norm(x)
        logits_out.append(model.head(z))
    xf = x
    for blk in model.post:
        xf = blk(xf)
    return logits_out, model.head(model.norm(xf))

def run(bs, SEQ, T, compile_flag):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model = WalletModel(vocab=32000, d=768, heads=12, n_core=8).to(device)
    fwd = forward_ckpt
    muon_params = [p for n, p in model.named_parameters() if p.ndim == 2 and "emb" not in n and "halt" not in n]
    adam_params = [p for n, p in model.named_parameters() if not (p.ndim == 2 and "emb" not in n and "halt" not in n)]
    opt_m = Muon(muon_params, lr=0.02)
    opt_a = torch.optim.AdamW(adam_params, lr=3e-3)
    ids = torch.randint(0, 255, (bs, SEQ + 1), device=device)
    def step():
        inp, tgt = ids[:, :-1], ids[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lb, lf = fwd(model, inp, T)
            loss = 0.5 * sum(F.cross_entropy(l.reshape(-1, l.size(-1)), tgt.reshape(-1)) for l in lb) / len(lb) \
                 + 0.5 * F.cross_entropy(lf.reshape(-1, lf.size(-1)), tgt.reshape(-1))
        opt_m.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
        loss.backward(); opt_m.step(); opt_a.step()
    try:
        for _ in range(2): step()
        torch.cuda.synchronize()
        t0 = time.time(); n, tokens = 10, 0
        for _ in range(n):
            step(); tokens += ids.numel()
        torch.cuda.synchronize()
        el = time.time() - t0
        tps = tokens / el
        mem = torch.cuda.max_memory_allocated() / 1e9
        print(f"RESULT bs={bs} seq={SEQ} T={T}: {tps/1000:.1f}k tok/s | peak {mem:.1f}GB | week {tps*16*3600*7/1e9:.2f}B", flush=True)
    except torch.OutOfMemoryError:
        print(f"RESULT bs={bs} seq={SEQ} T={T}: OOM", flush=True)
    del model

run(16, 512, 4, False)
run(24, 512, 4, False)
