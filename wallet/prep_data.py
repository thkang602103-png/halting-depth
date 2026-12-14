"""FineWeb-Edu 스트리밍 토크나이즈 — uint16 이진 샤드로 저장 (텍스트는 디스크에 남기지 않음)."""
import numpy as np, sentencepiece as spm, time, sys
from datasets import load_dataset

sp = spm.SentencePieceProcessor("C:/Users/강/Desktop/halting-depth/wallet/tokenizer.model")
OUT = "C:/Users/강/Desktop/halting-depth/wallet/data"
TARGET_TOKENS = 1_500_000_000  # 1.5B 자연텍스트 — 합성 데이터는 실시간 생성이라 이게 자연어 분량
SHARD = 50_000_000  # 50M토큰/샤드 = 100MB

ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
buf = []
n_tokens = 0
shard_idx = 0
t0 = time.time()
batch = []
BOS = sp.bos_id()

def flush_shard(buf, idx):
    arr = np.array(buf, dtype=np.uint16)
    arr.tofile(f"{OUT}/shard_{idx:03d}.bin")
    print(f"shard {idx}: {len(buf)/1e6:.0f}M tokens | total {n_tokens/1e9:.2f}B | {(time.time()-t0)/60:.0f}min", flush=True)

for ex in ds:
    batch.append(ex["text"])
    if len(batch) >= 16:
        for ids in sp.encode(batch):
            buf.append(BOS)
            buf.extend(ids)
            n_tokens += len(ids) + 1
        batch = []
        while len(buf) >= SHARD:
            flush_shard(buf[:SHARD], shard_idx)
            buf = buf[SHARD:]
            shard_idx += 1
        if n_tokens >= TARGET_TOKENS:
            break
if buf:
    flush_shard(buf, shard_idx)
print(f"DONE total {n_tokens/1e9:.2f}B tokens in {(time.time()-t0)/3600:.1f}h", flush=True)
