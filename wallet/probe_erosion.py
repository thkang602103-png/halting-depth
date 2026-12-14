"""입력 의존성 소멸 측정 — 고정점 퇴화가 본질인가 감독 부재인가.

측정 A (교란 민감도): 입력의 10번째 토큰 하나만 바꾼 쌍 — 최종 위치 상태의 차이가
   깊이에 따라 상대적으로 줄면(기하급수) 수축이 입력 정보를 닦아내는 것.
측정 B (쌍 수렴): 서로 다른 입력들의 최종 위치 상태 간 거리 분포 — 깊이에 따라
   서로 다른 입력끼리 가까워지면(분산 붕괴) 고정점이 입력 비의존적이라는 증거.
"""
import sys
import numpy as np, torch
sys.path.insert(0, "C:/Users/강/Desktop/halting-depth/wallet")
import wallet_model as wm
from wallet_model import WalletModel

device = "cuda"
model = WalletModel(vocab=32003, d=768, heads=12, n_core=8).to(device)
ck = torch.load("C:/Users/강/Desktop/halting-depth/wallet/uniformT_ckpt_wallet_8000.pt", weights_only=False, map_location=device)
model.load_state_dict(ck["model"])
model.eval()

arr = np.memmap("C:/Users/강/Desktop/halting-depth/wallet/data/shard_000.bin", dtype=np.uint16, mode="r")
rng = np.random.RandomState(7)
SEQ = 256

@torch.no_grad()
def depth_states(ids, T=32):
    """각 깊이에서 최종 위치의 정규화 상태 z를 수집. 입력 재주입 포함 학습과 동일 조건."""
    ids = ids.to(device)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        emb = model.emb(ids) + model.pos.weight[:ids.size(1)].unsqueeze(0)
        x = emb
        for blk in model.pre: x = blk(x)
        zs = []
        for t in range(T):
            for blk in model.core: x = blk(x)
            z = model.norm(x)[:, -1].float()  # 최종 위치만
            zs.append(z.cpu())
            if t < T - 1: x = x + emb
    return zs

# --- 측정 A: 교란 민감도 ---
base = torch.tensor(arr[1000:1000+SEQ].astype(np.int64) + 3).unsqueeze(0)
pert = base.clone()
pert[0, 10] = (base[0, 10] + 5000) % 32000 + 3  # 10번째 토큰 교체
za = depth_states(base)
zb = depth_states(pert)
print("=== A: 단일 토큰 교란의 최종위치 잔상 (비율) ===")
d0 = (zb[0] - za[0]).norm().item()
for t in [0, 1, 2, 3, 4, 5, 7, 11, 15, 19, 23, 27, 31]:
    d = (zb[t] - za[t]).norm().item()
    print(f"T{t+1:2d}: {d/d0:.3f} (절대 {d:.2f})")

# --- 측정 B: 서로 다른 입력 간 쌍거리 비율 ---
seqs = torch.stack([torch.tensor(arr[o:o+SEQ].astype(np.int64) + 3) for o in rng.randint(2000, 500000, 6)])
zall = depth_states(seqs)
print("\n=== B: 서로 다른 입력 6개 간 평균 쌍거리 (T1 대비 비율) ===")
def mean_pairdist(z):
    ds = []
    for i in range(len(z)):
        for j in range(i+1, len(z)):
            ds.append((z[i] - z[j]).norm().item())
    return sum(ds)/len(ds)
d1 = mean_pairdist(zall[0])
for t in [0, 1, 2, 3, 4, 5, 7, 11, 15, 19, 23, 27, 31]:
    d = mean_pairdist(zall[t])
    print(f"T{t+1:2d}: {d/d1:.3f} (절대 {d:.2f})")
