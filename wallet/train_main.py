"""WALLET 본 학습 — 자연텍스트(샤드) + 합성 추론 실시간 혼합.

감독: 0.5*경계평균 + 0.5*최종 (NIB 하이브리드) / halting BCE는 경계정답 자동라벨
평가: 주기적으로 깊이 T=1..8 판독 손실 비교 — 깊이 다이얼 신호 관측
"""
import argparse, glob, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(4)
try:
    import psutil
    psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
except Exception:
    pass

sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
from wallet_model import WalletModel, param_count
from muon import Muon
from torch.utils.checkpoint import checkpoint

torch.backends.cuda.matmul.allow_tf32 = True
device = "cuda"
DATA = "C:/Users/강/Desktop/halting-depth/wallet/data"

# ---------- 데이터 ----------

def load_shard(idx):
    return np.memmap(f"{DATA}/shard_{idx:03d}.bin", dtype=np.uint16, mode="r")

def natural_batch(shards, rng, bs, seq):
    out = np.empty((bs, seq + 1), dtype=np.int64)
    for i in range(bs):
        arr = shards[rng.randrange(len(shards))]
        off = rng.randrange(0, len(arr) - seq - 1)
        out[i] = arr[off:off + seq + 1].astype(np.int64) + 3  # +3: PAD0,BOS1,EOS2 자리 확보
    return torch.from_numpy(out)

import sentencepiece as spm
SP = spm.SentencePieceProcessor("C:/Users/강/Desktop/halting-depth/wallet/tokenizer.model")

def gen_chain(rng, length):
    """중첩 괄호 수식 — 재귀 합성이 필수인 과제."""
    def build(d):
        if d == 0 or rng.random() < 0.15:
            v = rng.randint(2, 9); return str(v), v
        la, va = build(d - 1); lb, vb = build(d - 1)
        op = rng.choice(["+", "*"])
        v = va + vb if op == "+" else va * vb
        return f"({la} {op} {lb})", v
    s, v = build(length)  # length 인자를 중첩 깊이로 재활용
    return f"Evaluate {s}. The answer is {v}."

def synth_batch(rng, bs, seq):
    # 포장: 한 시퀀스에 문제 여러 개 — 유효 산수 토큰 5~8배
    out = torch.zeros((bs, seq + 1), dtype=torch.long)
    for i in range(bs):
        stream = []
        while len(stream) < seq + 1:
            text = gen_chain(rng, rng.randint(2, 4))
            stream += [1] + [t + 3 for t in SP.encode(text)] + [2]
        out[i] = torch.tensor(stream[:seq + 1])
    return out

# ---------- 모델 forward (checkpoint) ----------

def forward_ckpt(model, ids, T, reinj=1.0):
    B, L = ids.shape
    emb = model.emb(ids) + model.pos.weight[:L].unsqueeze(0)
    x = emb
    for blk in model.pre:
        x = blk(x)
    logits_out, halt_out = [], []
    for t in range(T):
        for blk in model.core:
            x = checkpoint(blk, x, use_reentrant=False)
        if t < T - 1:
            x = x + reinj * emb
        z = model.norm(x)
        logits_out.append(model.head(z))
        halt_out.append(model.halt(z))
    xf = x
    for blk in model.post:
        xf = blk(xf)
    zf = model.norm(xf)
    return logits_out, halt_out, model.head(zf), model.halt(zf)


def forward_seg(model, ids, n_seg, seg_len, reinj=1.0, sc=False):
    """분할 심층 감독: seg_len회 반복 후 detach — 세그먼트별 그래프 독립.
    총 깊이 n_seg*seg_len, 메모리는 한 세그먼트 분만."""
    B, L = ids.shape
    emb = model.emb(ids) + model.pos.weight[:L].unsqueeze(0)
    x = emb
    for blk in model.pre:
        x = blk(x)
    logits_out, halt_out = [], []
    total_iters = n_seg * seg_len
    it = 0
    for s in range(n_seg):
        for t in range(seg_len):
            for blk in model.core:
                x = checkpoint(blk, x, use_reentrant=False)
            it += 1
            if t == seg_len - 1:  # 세그먼트 끝에서만 판독 (TRM식 — 메모리 8분의 1)
                z = model.norm(x)
                logits_out.append(model.head(z))
                halt_out.append(model.halt(z))
            if it < total_iters:
                if sc:
                    with torch.no_grad():  # 답 재주입 — detach해도 입력 통로로는 학습됨, 메모리 안전
                        zsc = model.norm(x)
                        psc = F.softmax(model.head(zsc), dim=-1)
                        x = x + psc @ model.emb.weight
                else:
                    x = x + reinj * emb
        if s < n_seg - 1:
            x = x.detach()  # 세그먼트 경계 — 여기서 그래디언트 절단
    xf = x
    for blk in model.post:
        xf = blk(xf)
    zf = model.norm(xf)
    return logits_out, halt_out, model.head(zf), model.halt(zf)


def forward_twostate(model, ids, n_cycles, n_latent, alpha=1.0, reinj=1.0):
    n_cycles, n_latent = int(n_cycles), int(n_latent)
    """TRM식 두 상태 분리: z(작업상태, n회 반복) / y(답상태, 사이클당 1회 갱신).
    답 판독은 y에서만 — 추론 부식 전에 답을 커밋하는 구조.
    사이클 경계에서 y,z detach하지 않음 (메모리상 n_cycles* n_latent 총량으로 조정)."""
    B, L = ids.shape
    emb = model.emb(ids) + model.pos.weight[:L].unsqueeze(0)
    z = emb
    for blk in model.pre:
        z = blk(z)
    y = torch.zeros_like(z)
    logits_out, halt_out = [], []
    for c in range(n_cycles):
        for i in range(n_latent):
            xw = z + y + emb  # TRM 원형: 네트워크 출력이 곧 새 상태
            for blk in model.core:
                xw = checkpoint(blk, xw, use_reentrant=False)
            z = xw
        xw = y + z
        for blk in model.core:
            xw = checkpoint(blk, xw, use_reentrant=False)
        y = y + alpha * (xw - y)  # 커밋 속도 다이얼
        zy = model.norm(y)
        logits_out.append(model.head(zy))
        halt_out.append(model.halt(zy))
    xf = y
    for blk in model.post:
        xf = blk(xf)
    zf = model.norm(xf)
    return logits_out, halt_out, model.head(zf), model.halt(zf)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--rand_T", type=int, nargs=2, default=None, help="랜덤 깊이 [min max]")
    ap.add_argument("--uniform", action="store_true", help="잠금 제거: 모든 경계+최종 균등 손실")
    ap.add_argument("--fp32", action="store_true", help="대조군: 삼진 양자화 끔")
    ap.add_argument("--seg_len", type=int, default=0, help="분할 감독 세그먼트 길이 (0=끔)")
    ap.add_argument("--n_seg", type=int, nargs=2, default=[1,3], help="세그먼트 수 범위")
    ap.add_argument("--twostate", type=float, nargs="+", default=None, help="두 상태 분리 [+커밋속도]")
    ap.add_argument("--synth_ratio", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--save_every", type=int, default=2000)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--resume", default="")
    ap.add_argument("--reinj", type=float, default=1.0, help="입력 재주입 강도")
    ap.add_argument("--sc", action="store_true", help="답 재주입 (self-conditioning)")
    ap.add_argument("--curriculum", action="store_true", help="깊이 커리큘럼: 상한 2→4→8 점진 확장")
    ap.add_argument("--depth_weighted", action="store_true", help="깊은 판독에 큰 가중치")
    args = ap.parse_args()

    shards = sorted(glob.glob(f"{DATA}/shard_*.bin"))
    assert shards, "데이터 샤드 없음 — prep_data.py 먼저"
    arrs = [load_shard(i) for i in range(len(shards))]
    print(f"데이터 샤드 {len(arrs)}개", flush=True)

    if args.fp32:
        import wallet_model as wm
        wm.TERNARY = False
    model = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
    print(f"파라미터 {param_count(model)/1e6:.1f}M", flush=True)
    muon_p = [p for n, p in model.named_parameters() if p.ndim == 2 and "emb" not in n and "halt" not in n]
    adam_p = [p for n, p in model.named_parameters() if not (p.ndim == 2 and "emb" not in n and "halt" not in n)]
    opt_m = Muon(muon_p, lr=args.lr, weight_decay=0.01)
    opt_a = torch.optim.AdamW(adam_p, lr=3e-3, betas=(0.9, 0.95))

    rng = random.Random(2026)
    step0 = 0
    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, weights_only=False)
        model.load_state_dict(ck["model"]); opt_m.load_state_dict(ck["muon"]); opt_a.load_state_dict(ck["adam"])
        step0 = ck["step"]; print(f"resume from step {step0}", flush=True)

    logf = open(f"{DATA}/../train_log.jsonl", "a", encoding="utf-8")
    t0, tokens = time.time(), 0
    loss_h = torch.tensor(0.0)
    for step in range(step0 + 1, args.steps + 1):
        lr_scale = min(1.0, step / args.warmup)
        for g in opt_m.param_groups: g["lr"] = args.lr * lr_scale
        for g in opt_a.param_groups: g["lr"] = 3e-3 * lr_scale

        if rng.random() < args.synth_ratio:
            ids = synth_batch(rng, args.bs, args.seq)
        else:
            ids = natural_batch(arrs, rng, args.bs, args.seq)
        ids = ids.to(device)
        tokens += ids.numel()
        inp, tgt = ids[:, :-1], ids[:, 1:]

        T = rng.randint(args.rand_T[0], args.rand_T[1]) if args.rand_T else args.T
        if args.curriculum:
            frac = step / max(args.steps, 1)
            hi = 2 if frac < 0.33 else (4 if frac < 0.66 else 8)
            T = rng.randint(1, hi)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.twostate:
                al = args.twostate[2] if len(args.twostate) > 2 else 1.0
                lb, hb, lf, hf = forward_twostate(model, inp, args.twostate[0], args.twostate[1], al)
            elif args.seg_len:
                ns = rng.randint(args.n_seg[0], args.n_seg[1])
                lb, hb, lf, hf = forward_seg(model, inp, ns, args.seg_len, args.reinj, args.sc)
            else:
                lb, hb, lf, hf = forward_ckpt(model, inp, T, args.reinj)
            pad_mask = tgt != 0
            def masked_ce(lg):
                ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="none")
                return (ce * pad_mask.reshape(-1)).sum() / pad_mask.sum().clamp(min=1)
            loss_b = sum(masked_ce(l) for l in lb) / len(lb)
            loss_f = masked_ce(lf)
            if args.depth_weighted:
                ws = [i + 1 for i in range(len(lb))] + [len(lb) + 1]
                loss = sum(w * masked_ce(l) for w, l in zip(ws, lb + [lf])) / sum(ws)
            elif args.uniform:
                loss = (sum(masked_ce(l) for l in lb) + loss_f) / (len(lb) + 1)
            else:
                loss = 0.5 * loss_b + 0.5 * loss_f
            with torch.no_grad():
                labels = []
                prev_correct = torch.zeros(inp.size(0), device=device)
                for l in lb:
                    last = tgt[:, -1]
                    pred = l[:, -1].argmax(-1)
                    correct = ((pred == last) | (prev_correct > 0.5)).float()
                    labels.append(correct)
                    prev_correct = correct
                halt_t = torch.stack(labels, dim=1)
            halt_logits = torch.cat([hb[k][:, -1, 0:1] for k in range(len(hb))], dim=1)
            loss_h = F.binary_cross_entropy_with_logits(halt_logits, halt_t)
            loss = loss + 0.05 * loss_h

        opt_m.zero_grad(set_to_none=True); opt_a.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt_m.step(); opt_a.step()

        if step % 100 == 0:
            el = time.time() - t0
            msg = dict(step=step, loss=round(loss.item(), 3), final=round(loss_f.item(), 3),
                       bound=round(loss_b.item(), 3), halt=round(loss_h.item(), 3),
                       tps=round(tokens / el), mem=round(torch.cuda.max_memory_allocated() / 1e9, 1))
            print(msg, flush=True)
            logf.write(str(msg) + "\n"); logf.flush()

        if step % args.eval_every == 0:
            model.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                ev = natural_batch(arrs, rng, 8, args.seq).to(device)
                einp, etgt = ev[:, :-1], ev[:, 1:]
                emb = model.emb(einp) + model.pos.weight[:einp.size(1)].unsqueeze(0)
                x = emb
                for blk in model.pre: x = blk(x)
                depth_loss = []
                for t in range(8):
                    for blk in model.core: x = blk(x)
                    if t < 7: x = x + args.reinj * emb
                    lg = model.head(model.norm(x))
                    ce = F.cross_entropy(lg.reshape(-1, lg.size(-1)).float(), etgt.reshape(-1))
                    depth_loss.append(round(ce.item(), 3))
                xf = x
                for blk in model.post: xf = blk(xf)
                ce = F.cross_entropy(model.head(model.norm(xf)).reshape(-1, 32003).float(), etgt.reshape(-1))
                print(f"[eval step {step}] depth T1..T8: {depth_loss} | post+final: {round(ce.item(),3)}", flush=True)
            model.train()

        if step % args.save_every == 0:
            torch.save(dict(model=model.state_dict(), muon=opt_m.state_dict(), adam=opt_a.state_dict(), step=step),
                       f"{DATA}/../ckpt_wallet_{step}.pt")

    torch.save(dict(model=model.state_dict(), muon=opt_m.state_dict(), adam=opt_a.state_dict(), step=args.steps),
               f"{DATA}/../ckpt_wallet_final.pt")
    print("DONE", flush=True)

if __name__ == "__main__":
    main()
