"""동전의 떨림 측정 — 수렴(떨림 소멸)과 phantom error 발병의 시간적 정렬 검증.

예측(사전 등록):
  쉬운 무오류 문제에서, 깊이별 답 판독이 정답(0)에서 벗어나기 시작하는 깊이는
  잔차 ||h_{k+1}-h_k||가 소멸하는 깊이와 일치하거나 그 직후다.
  일치하지 않으면 이론 폐기.

방법:
  프롬프트 + "The answer is" 강제 공급 후 T=8 단일 forward.
  경계 감독으로 학습된 모델이므로 한 패스에서 깊이 1~8의 판독과 hidden state를 동시 획득.
"""
import json, os, random, sys
import torch

torch.set_num_threads(2)
try:
    import psutil
    psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
except Exception:
    pass

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "C:/Users/강/Desktop/agi12/looped")
sys.path.insert(0, "C:/Users/강/Desktop/agi12")
from looped_model import build_schedule, restore_layers, partition_counts
from train_v2 import gen_errfix

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ADAPTER = "C:/Users/강/Desktop/agi12/looped/ckpt_errfix"
TMAX = 8
OUT = "C:/Users/강/Desktop/halting-depth/rattle_results.json"

def prompt_text(tok, q):
    msgs = [{"role": "system", "content": "Answer with ONLY the final number in exactly this format: 'The answer is <number>'. No explanation, no steps."},
            {"role": "user", "content": q}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def measure_one(model, tok, q, device):
    """T=8 단일 forward로 깊이별 판독 + 떨림 곡선 획득."""
    text = prompt_text(tok, q)
    p_ids = tok(text, add_special_tokens=False).input_ids
    prefix_ids = tok("The answer is", add_special_tokens=False).input_ids
    space_id = tok.encode(" ", add_special_tokens=False)[0]
    ids = torch.tensor([p_ids + prefix_ids + [space_id]], device=device)
    out = model(input_ids=ids, output_hidden_states=True)
    hs = out.hidden_states  # [0]=emb, [j]=layer j 출력, 길이 = n_layers+1

    n_layers = model.config.num_hidden_layers
    # 논리 구조: 전주6 코어16xT 후주6 — 반복 k 경계는 논리 레이어 6+16k
    bounds = [6 + 16 * k for k in range(1, TMAX + 1)]
    assert bounds[-1] + 6 == n_layers, f"경계 정합 실패: {bounds[-1]}+6 != {n_layers}"

    norm = model.model.norm
    head = model.lm_head

    last = -1  # 마지막 위치("is" 직후) — 다음 토큰 = 숫자
    digit_ids = []
    for d in range(10):
        e = tok.encode(str(d), add_special_tokens=False)
        digit_ids.append(e[0] if len(e) == 1 else None)

    per_depth = []
    rattles = []
    prev_h = None
    for k, b in enumerate(bounds, 1):
        h = hs[b][:, last, :]  # [1, hidden]
        z = head(norm(h))     # [1, vocab]
        probs = torch.softmax(z.float(), dim=-1)
        dprobs = {}
        for d in range(10):
            if digit_ids[d] is not None:
                dprobs[d] = probs[0, digit_ids[d]].item()
        best_d = max(dprobs, key=dprobs.get)
        top_token = tok.decode([probs[0].argmax().item()])
        per_depth.append({
            "depth": k,
            "digit": best_d,
            "digit_prob": dprobs[best_d],
            "digit_mass": sum(dprobs.values()),
            "top_token": top_token,
        })
        if prev_h is not None:
            rattles.append((h - prev_h).norm().item())
        prev_h = h.clone()

    # 기준 스케일: 첫 반복 전이의 크기로 정규화는 분석 때 수행
    return {"per_depth": per_depth, "rattle": rattles, "seq_len": ids.shape[1]}


def gen_bucketed(seed, n_per=10):
    """L2(쉬움)/L8(어려움) x 무오류/오류 버킷으로 문제 생성."""
    rng = random.Random(seed)
    buckets = {(2, True): [], (2, False): [], (8, True): [], (8, False): []}
    while any(len(v) < n_per for v in buckets.values()):
        L = rng.choice([2, 8])
        q, ans = gen_errfix(rng, L)
        key = (L, ans == 0)
        if len(buckets[key]) < n_per and ans < 10:
            buckets[key].append({"q": q, "gold": ans, "L": L, "no_error": ans == 0})
    return [p for v in buckets.values() for p in v]


def main():
    device = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL)
    print("모델 로드 중...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map=device)
    model = PeftModel.from_pretrained(base, ADAPTER).merge_and_unload()
    model.eval()

    n_p, n_r, n_c = partition_counts(model.config.num_hidden_layers)
    print(f"분할: 전주{n_p} 코어{n_r} 후주{n_c} — T={TMAX} 스케줄 구성", flush=True)
    orig = build_schedule(model, n_p, n_r, n_c, TMAX, wrap_for_generation=False)

    probs = gen_bucketed(seed=0, n_per=10)
    print(f"문제 {len(probs)}개 측정 시작", flush=True)

    results = []
    for i, p in enumerate(probs):
        r = measure_one(model, tok, p["q"], device)
        r.update({"gold": p["gold"], "L": p["L"], "no_error": p["no_error"], "q": p["q"][:80]})
        results.append(r)
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(probs)} 완료", flush=True)

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    print(f"저장: {OUT}", flush=True)

    # === 즉석 판정 ===
    print("\n=== 깊이별 판독 + 떨림 (무오류 L2 샘플 3개) ===")
    shown = 0
    for r in results:
        if r["no_error"] and r["L"] == 2 and shown < 3:
            shown += 1
            digits = "".join(str(d["digit"]) for d in r["per_depth"])
            rr = " ".join(f"{x:.1f}" for x in r["rattle"])
            print(f"gold={r['gold']} digits@T1-8=[{digits}] rattle=[{rr}]")

    print("\n=== 팬텀 발병 vs 수렴 정렬 (무오류 문제 전체) ===")
    rows = []
    for r in results:
        if not r["no_error"]:
            continue
        digits = [d["digit"] for d in r["per_depth"]]
        # 팬텀 발병: 정답(0)에서 벗어나 계속 벗어나는 첫 깊이
        onset = None
        for k in range(1, 8):
            if all(digits[j] != 0 for j in range(k, 8)):
                onset = k + 1
                break
        # 수렴: 떨림이 초기의 20% 이하로 떨어지는 첫 깊이
        r0 = max(r["rattle"][0], 1e-9)
        conv = None
        for k, x in enumerate(r["rattle"]):
            if x < 0.2 * r0:
                conv = k + 2  # rattle[k]는 반복 k+1→k+2 전이
                break
        rows.append({"L": r["L"], "onset": onset, "conv": conv, "digits": "".join(map(str, digits))})
        print(f"L{r['L']} conv@{conv} phantom@{onset} digits={''.join(map(str,digits))}")

    n_phantom = sum(1 for x in rows if x["onset"])
    print(f"\n무오류 {len(rows)}개 중 팬텀 발병 {n_phantom}개")
    both = [x for x in rows if x["onset"] and x["conv"]]
    if both:
        diff = [x["onset"] - x["conv"] for x in both]
        print(f"발병-수렴 깊이 차이 평균: {sum(diff)/len(diff):+.2f} (양수=수렴 후 발병, 예측은 >=0)")
        print(f"수렴 후 발병 비율: {sum(1 for d in diff if d>=0)}/{len(diff)}")

    restore_layers(model, orig)


if __name__ == "__main__":
    main()
