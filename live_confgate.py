"""conf-gate 실제 구현 + 홀드아웃 라이브 검증.

흐름(문제마다):
  1. T=1 prefill에서 첫 반복의 digit 확신도 측정
  2. conf >= 0.7 → 즉시 T1으로 답 생성 (얕게 끝냄)
  3. conf < 0.7  → T=8로 재구성해 깊게 생성 (셔플/계산 기회)
홀드아웃: seed 2026의 새 문제. 고정 baseline은 T1(동일 생성), T8은 기존 n=50 참조.
"""
import json, random, sys, time, torch
torch.set_num_threads(2)
try:
    import psutil, os
    psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
except Exception: pass
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, "C:/Users/강/Desktop/agi12/looped")
sys.path.insert(0, "C:/Users/강/Desktop/agi12")
from looped_model import build_schedule, restore_layers, partition_counts
from train_v2 import gen_errfix
from particle_engine import extract_answer

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "C:/Users/강/Desktop/agi12/looped/ckpt_errfix"
THETA = 0.7
N_PER = 10
LENGTHS = (2, 4, 12, 16)

def prompt_text(tok, q):
    msgs = [{"role": "system", "content": "Answer with ONLY the final number in exactly this format: 'The answer is <number>'. No explanation, no steps."},
            {"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def conf_t1(model, tok, q):
    p_ids = tok(prompt_text(tok, q), add_special_tokens=False).input_ids
    prefix = tok("The answer is", add_special_tokens=False).input_ids
    space = tok.encode(" ", add_special_tokens=False)[0]
    ids = torch.tensor([p_ids + prefix + [space]], device="cuda")
    out = model(input_ids=ids, output_hidden_states=True)
    h = out.hidden_states[22][:, -1, :]
    z = model.lm_head(model.model.norm(h)).float()
    probs = torch.softmax(z, dim=-1)
    dids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    dp = {d: probs[0, dids[d]].item() for d in range(10)}
    b = max(dp, key=dp.get)
    return dp[b], b

@torch.no_grad()
def gen_answer(model, tok, q):
    ids = tok(prompt_text(tok, q), return_tensors="pt").to("cuda")
    out = model.generate(**ids, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
    text = tok.decode(out[0][ids.input_ids.shape[1]:], skip_special_tokens=True)
    return extract_answer(text, strict=True) or extract_answer(text)

def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
    model.eval()
    p, r, c = partition_counts(model.config.num_hidden_layers)

    rng = random.Random(2026)  # 홀드아웃 — 튜닝 seed 777 아님
    problems = []
    for L in LENGTHS:
        for _ in range(N_PER):
            q, g = gen_errfix(rng, L)
            problems.append({"L": L, "q": q, "gold": g})

    print(f"홀드아웃 {len(problems)}문제 라이브 검증 (theta={THETA})", flush=True)
    results = []
    for i, prob in enumerate(problems):
        # phase 1: T=1 스케줄 — 확신도 + T1 답
        saved = build_schedule(model, p, r, c, 1, wrap_for_generation=True)
        conf, probe_digit = conf_t1(model, tok, prob["q"])
        t1_ans = gen_answer(model, tok, prob["q"])
        restore_layers(model, saved)

        shallow = conf >= THETA
        if shallow:
            final_ans, used = t1_ans, 1
        else:
            saved = build_schedule(model, p, r, c, 8, wrap_for_generation=True)
            final_ans = gen_answer(model, tok, prob["q"])
            restore_layers(model, saved)
            used = 8

        ok = str(final_ans) == str(prob["gold"])
        t1ok = str(t1_ans) == str(prob["gold"])
        mark = "O" if ok else "X"
        t1mark = "O" if t1ok else "X"
        decision = "SHALLOW" if shallow else "DEEP>>>"
        print(f"[{i+1:>2}/{len(problems)}] L{prob['L']:>2} conf={conf:.2f} {decision} T8답={final_ans} gold={prob['gold']} {mark} (T1답={t1_ans} {t1mark})", flush=True)
        results.append({"L": prob["L"], "conf": conf, "shallow": shallow, "ans": str(final_ans),
                        "t1_ans": str(t1_ans), "gold": str(prob["gold"]), "ok": ok, "t1ok": t1ok, "iters": used})

    json.dump(results, open("live_confgate_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n=== 최종 집계 (홀드아웃) ===")
    for L in LENGTHS:
        g = [x for x in results if x["L"] == L]
        gate_acc = sum(x["ok"] for x in g) / len(g)
        t1_acc = sum(x["t1ok"] for x in g) / len(g)
        mi = sum(x["iters"] for x in g) / len(g)
        nshallow = sum(x["shallow"] for x in g)
        print(f"L{L:>2}: conf-gate {gate_acc:.2f} @ {mi:.1f}iters | fixed-T1 {t1_acc:.2f} @1iter | 얕게끝낸비율 {nshallow}/{len(g)}")
    ga = sum(x["ok"] for x in results) / len(results)
    ta = sum(x["t1ok"] for x in results) / len(results)
    mi = sum(x["iters"] for x in results) / len(results)
    print(f"전체: conf-gate {ga:.2f} @ {mi:.1f}iters | fixed-T1 {ta:.2f} @1iter")
    print("(참조: 기존 n=50 측정 fixed-T8 — L2 0.74, L16 0.58, 전부 8iters)")

if __name__ == "__main__":
    main()
