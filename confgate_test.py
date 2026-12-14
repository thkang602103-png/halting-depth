"""T1 확신도 기반 깊이 게이팅 — 사후 시뮬레이션.

규칙: conf(T1) >= θ 이면 T1 답 채택(얕게 끝냄), 아니면 T8까지 감(셔플 기회).
비교: fixed-T1, fixed-T8, stable-2 (기존 halting).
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

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "C:/Users/강/Desktop/agi12/looped/ckpt_errfix"

def prompt_text(tok, q):
    msgs = [{"role": "system", "content": "Answer with ONLY the final number in exactly this format: 'The answer is <number>'. No explanation, no steps."},
            {"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

@torch.no_grad()
def conf_at_t1(model, tok, q):
    """T=1 forward에서의 정답 자리 digit 확신도(최대 digit 확률)."""
    p_ids = tok(prompt_text(tok, q), add_special_tokens=False).input_ids
    prefix_ids = tok("The answer is", add_special_tokens=False).input_ids
    space_id = tok.encode(" ", add_special_tokens=False)[0]
    ids = torch.tensor([p_ids + prefix_ids + [space_id]], device="cuda")
    out = model(input_ids=ids, output_hidden_states=True)
    h = out.hidden_states[22][:, -1, :]  # 반복1 경계 (전주6+코어16)
    z = model.lm_head(model.model.norm(h)).float()
    probs = torch.softmax(z, dim=-1)
    digit_ids = [tok.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
    dprobs = {d: probs[0, digit_ids[d]].item() for d in range(10)}
    best = max(dprobs, key=dprobs.get)
    return dprobs[best], best

def main():
    rng = random.Random(777)
    evalset = {}
    for L in [2, 12, 16]:
        evalset[L] = [gen_errfix(rng, 2 if L == 2 else L) for _ in range(50)]

    ada = json.load(open("C:/Users/강/Desktop/agi12/results/adaptive_depth.json", encoding="utf-8"))

    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
    model.eval()
    n_p, n_r, n_c = partition_counts(model.config.num_hidden_layers)
    orig = build_schedule(model, n_p, n_r, n_c, 1, wrap_for_generation=False)

    report = {}
    for Lkey, L in (("L2", 2), ("L16", 16)):
        sub = ada[Lkey]
        golds, matrix = sub["golds"], sub["matrix"]
        confs = []
        for i, (q, g) in enumerate(evalset[L][:len(golds)]):
            c, d = conf_at_t1(model, tok, q)
            confs.append(c)
            if (i+1) % 25 == 0: print(f"L{L} {i+1}/{len(golds)}", flush=True)

        rows = []
        for theta in (0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
            correct, iters = 0, []
            for c, m, g in zip(confs, matrix, golds):
                if c >= theta:
                    chosen, used = m[0], 1
                else:
                    chosen, used = m[7], 8
                correct += str(chosen) == str(g)
                iters.append(used)
            rows.append((theta, correct/len(golds), sum(iters)/len(iters)))
        fixed1 = sum(str(m[0]) == str(g) for m, g in zip(matrix, golds))/len(golds)
        fixed8 = sum(str(m[7]) == str(g) for m, g in zip(matrix, golds))/len(golds)
        report[Lkey] = {"fixed1": fixed1, "fixed8": fixed8, "gate": rows}
        print(f"\n=== {Lkey} (n={len(golds)}) ===")
        print(f"fixed-T1: {fixed1:.2f} (1 iter) | fixed-T8: {fixed8:.2f} (8 iter)")
        for theta, acc, mi in rows:
            print(f"conf-gate theta={theta}: acc {acc:.2f} mean_iters {mi:.1f}")
    restore_layers(model, orig)
    json.dump(report, open("confgate_results.json", "w"), indent=1)

if __name__ == "__main__":
    main()
