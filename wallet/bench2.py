import sys, time
import torch
import torch.nn.functional as F
sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel
from muon import Muon
from torch.utils.checkpoint import checkpoint

device = "cuda"
torch.backends.cuda.matmul.allow_tf32 = True

def run(bs, SEQ, T, ckpt_on):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    model = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
    muon_p = [p for n, p in model.named_parameters() if p.ndim == 2 and "emb" not in n and "halt" not in n]
    adam_p = [p for n, p in model.named_parameters() if not (p.ndim == 2 and "emb" not in n and "halt" not in n)]
    opt_m = Muon(muon_p, lr=0.02); opt_a = torch.optim.AdamW(adam_p, lr=3e-3)
    ids = torch.randint(0, 32000, (bs, SEQ + 1), device=device)

    def fwd(inp):
        emb = model.emb(inp) + model.pos.weight[:inp.size(1)].unsqueeze(0)
        x = emb
        for blk in model.pre: x = blk(x)
        lout = []
        for t in range(T):
            for blk in model.core:
                x = checkpoint(blk, x, use_reentrant=False) if ckpt_on else blk(x)
            if t < T - 1: x = x + emb
            lout.append(model.head(model.norm(x)))
        xf = x
        for blk in model.post: xf = blk(xf)
        return lout, model.head(model.norm(xf))

    def step():
        inp, tgt = ids[:, :-1], ids[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lb, lf = fwd(inp)
            loss = 0.5 * sum(F.cross_entropy(l.reshape(-1, l.size(-1)), tgt.reshape(-1)) for l in lb) / len(lb) \
                 + 0.5 * F.cross_entropy(lf.reshape(-1, lf.size(-1)), tgt.reshape(-1))
        opt_m.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
        loss.backward(); opt_m.step(); opt_a.step()
    try:
        for _ in range(2): step()
        torch.cuda.synchronize()
        t0 = time.time(); tokens = 0
        for _ in range(8):
            step(); tokens += ids.numel()
        torch.cuda.synchronize()
        tps = tokens / (time.time() - t0)
        print(f"RESULT bs={bs} ckpt={int(ckpt_on)}: {tps/1000:.1f}k tok/s | peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB | week {tps*16*3600*7/1e9:.2f}B", flush=True)
    except torch.OutOfMemoryError:
        print(f"RESULT bs={bs} ckpt={int(ckpt_on)}: OOM", flush=True)
    del model, opt_m, opt_a

run(8, 512, 4, False)
run(8, 512, 4, True)
run(12, 512, 4, True)
