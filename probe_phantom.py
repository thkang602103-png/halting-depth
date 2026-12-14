"""팬텀 발병 문제 vs 대조군 — 정적 프로브 비교."""
import json, sys, torch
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
from rattle import measure_one, MODEL, ADAPTER, TMAX

def main():
    probs = json.load(open("phantom_problems.json", encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(MODEL)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
    model.eval()
    n_p, n_r, n_c = partition_counts(model.config.num_hidden_layers)
    orig = build_schedule(model, n_p, n_r, n_c, TMAX, wrap_for_generation=False)

    out = {"flippers": [], "controls": []}
    for group in ("flippers", "controls"):
        for p in probs[group]:
            r = measure_one(model, tok, p["q"], "cuda")
            r.update({"idx": p["idx"], "traj": p["traj"]})
            out[group].append(r)
    json.dump(out, open("phantom_probe.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    restore_layers(model, orig)

    print("=== 팬텀 문제 (생성에서 뒤집히는 것들) ===")
    for r in out["flippers"]:
        conf = " ".join(f"{d['digit_prob']:.2f}" for d in r["per_depth"])
        rr = " ".join(f"{x:.0f}" for x in r["rattle"])
        print(f"idx{r['idx']:>2} 생성궤적{''.join(r['traj'])} conf=[{conf}] rattle=[{rr}]")
    print()
    print("=== 대조군 (전 깊이 정답 유지) ===")
    for r in out["controls"]:
        conf = " ".join(f"{d['digit_prob']:.2f}" for d in r["per_depth"])
        rr = " ".join(f"{x:.0f}" for x in r["rattle"])
        print(f"idx{r['idx']:>2} 생성궤적{''.join(r['traj'])} conf=[{conf}] rattle=[{rr}]")

if __name__ == "__main__":
    main()
