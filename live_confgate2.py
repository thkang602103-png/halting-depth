"""conf-gate v2 — 스팬 확신도(답 숫자 토큰 전체의 최저 확률) 버전.

v1의 결함 수정: 첫째 자리만 보던 프로브 → 생성 중 실제 답 스팬 전체의 min prob.
"""
import json, random, sys, torch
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
EXPECT = ("The", " answer", " is", " ")

def prompt_text(tok, q):
    msgs = [{"role": "system", "content": "Answer with ONLY the final number in exactly this format: 'The answer is <number>'. No explanation, no steps."},
            {"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def gen_with_conf(model, tok, q):
    """그리디 생성 + 답 스팬 확신도(숫자 토큰들의 min prob)."""
    ids = tok(prompt_text(tok, q), return_tensors="pt").to("cuda")
    out = model.generate(**ids, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id,
                         output_scores=True, return_dict_in_generate=True)
    gen = out.sequences[0][ids.input_ids.shape[1]:]
    text = tok.decode(gen, skip_special_tokens=True)
    ans = extract_answer(text, strict=True) or extract_answer(text)

    toks = [tok.decode([t.item()]) for t in gen]
    probs = []
    for i, t in enumerate(gen):
        sc = torch.softmax(out.scores[i][0].float(), dim=-1)
        probs.append(sc[t.item()].item())
    # 포맷 확인 후 숫자 스팬 확신도: 인덱스 4~eos 전까지
    conf = 0.0
    if len(toks) > 5 and tuple(toks[:4]) == EXPECT:
        span_probs = []
        for i in range(4, len(toks)):
            if "im_end" in toks[i] or toks[i] == "<|endoftext|>":
                break
            span_probs.append(probs[i])
        if span_probs:
            conf = min(span_probs)
    return ans, conf, text

def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
    model.eval()
    p, r, c = partition_counts(model.config.num_hidden_layers)

    rng = random.Random(2026)  # v1과 동일 홀드아웃 — 비교 가능
    problems = []
    for L in LENGTHS:
        for _ in range(N_PER):
            q, g = gen_errfix(rng, L)
            problems.append({"L": L, "q": q, "gold": g})

    print(f"홀드아웃 {len(problems)}문제 — 스팬 확신도 버전 (theta={THETA})", flush=True)
    results = []
    for i, prob in enumerate(problems):
        saved = build_schedule(model, p, r, c, 1, wrap_for_generation=True)
        t1_ans, conf, _ = gen_with_conf(model, tok, prob["q"])
        restore_layers(model, saved)

        shallow = conf >= THETA
        if shallow:
            final_ans, used = t1_ans, 1
        else:
            saved = build_schedule(model, p, r, c, 8, wrap_for_generation=True)
            final_ans, _, _ = gen_with_conf(model, tok, prob["q"])
            restore_layers(model, saved)
            used = 8

        ok = str(final_ans) == str(prob["gold"])
        t1ok = str(t1_ans) == str(prob["gold"])
        mark = "O" if ok else "X"
        t1mark = "O" if t1ok else "X"
        decision = "SHALLOW" if shallow else "DEEP>>>"
        print(f"[{i+1:>2}/{len(problems)}] L{prob['L']:>2} spanconf={conf:.2f} {decision} 최종답={final_ans} gold={prob['gold']} {mark} (T1답={t1_ans} {t1mark})", flush=True)
        results.append({"L": prob["L"], "conf": conf, "shallow": shallow, "ans": str(final_ans),
                        "t1_ans": str(t1_ans), "gold": str(prob["gold"]), "ok": ok, "t1ok": t1ok, "iters": used})

    json.dump(results, open("live_confgate2_results.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("\n=== 최종 집계 (스팬 확신도, 홀드아웃) ===")
    for L in LENGTHS:
        g = [x for x in results if x["L"] == L]
        gate_acc = sum(x["ok"] for x in g) / len(g)
        t1_acc = sum(x["t1ok"] for x in g) / len(g)
        mi = sum(x["iters"] for x in g) / len(g)
        print(f"L{L:>2}: conf-gate {gate_acc:.2f} @ {mi:.1f}iters | fixed-T1 {t1_acc:.2f} @1iter")
    ga = sum(x["ok"] for x in results) / len(results)
    ta = sum(x["t1ok"] for x in results) / len(results)
    mi = sum(x["iters"] for x in results) / len(results)
    print(f"전체: conf-gate {ga:.2f} @ {mi:.1f}iters | fixed-T1 {ta:.2f} @1iter")
    print("(v1 첫자리 프로브: 전체 0.80 @ 2.4iters | 참조 fixed-T8: L2 0.74, L16 0.58 @8iter)")

    # 다자리 답 서브셋 분석
    multi = [x for x in results if len(str(x["gold"])) > 1]
    if multi:
        mg = sum(x["ok"] for x in multi) / len(multi)
        mt = sum(x["t1ok"] for x in multi) / len(multi)
        print(f"두자리 gold 서브셋({len(multi)}개): gate {mg:.2f} vs T1 {mt:.2f}")

if __name__ == "__main__":
    main()
