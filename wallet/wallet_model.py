"""WALLET 모델 — 삼진 루프 네이티브 트랜스포머.

태생 장치 세 가지:
  1. 삼진 BitLinear — 모든 트랜스포머 선형층 {-1,0,+1} QAT (STE), 첫 스텝부터
  2. 공유 코어 반복 + 경계 동시 판독 — 한 패스로 깊이 1..T 동시 학습
  3. halting 헤더 — 반복 경계마다 "멈춤 확률" 출력, 라벨은 경계 판독 정답에서 자동 생성
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------- 삼진 선형 (BitNet b1.58 스타일) ----------

def ternary_quant(w):
    """per-output-channel absmean 스케일 삼진화. STE는 forward에서 처리."""
    s = w.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
    return (w / s).round().clamp(-1, 1) * s


TERNARY = True

class BitLinear(nn.Linear):
    def forward(self, x):
        if not TERNARY:
            return F.linear(x, self.weight, self.bias)
        qw = ternary_quant(self.weight)
        w = self.weight + (qw - self.weight).detach()  # STE
        return F.linear(x, w, self.bias)


# ---------- 블록 ----------

class Block(nn.Module):
    def __init__(self, d, heads, mlp_ratio=4):
        super().__init__()
        self.n1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        # MultiheadAttention의 in/out proj를 삼진으로 — in_proj는 통합 가중치라 개별 적용 어려워
        # 수동 attention으로 대체하지 않고, qkv/out을 직접 구성하는 쪽이 깔끔하지만
        # day1 스켈레톤에서는 nn.MultiheadAttention을 유지하되 out_proj만 삼진화하는 대신
        # 아래 커스텀 구현 사용
        raise_if_builtin = True  # unused marker

    def forward(self, *a, **k):
        raise NotImplementedError


class TernBlock(nn.Module):
    """삼진 네이티브 트랜스포머 블록 (pre-norm)."""
    def __init__(self, d, heads, mlp_ratio=4):
        super().__init__()
        self.d, self.heads = d, heads
        self.hd = d // heads
        self.n1 = nn.LayerNorm(d)
        self.qkv = BitLinear(d, d * 3, bias=False)
        self.proj = BitLinear(d, d, bias=False)
        self.n2 = nn.LayerNorm(d)
        self.fc1 = BitLinear(d, d * mlp_ratio, bias=False)
        self.fc2 = BitLinear(d * mlp_ratio, d, bias=False)

    def forward(self, x, attn_mask=None):
        B, L, D = x.shape
        h = self.n1(x)
        qkv = self.qkv(h).reshape(B, L, 3, self.heads, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).reshape(B, L, D)
        x = x + self.proj(a)
        x = x + self.fc2(F.gelu(self.fc1(self.n2(x))))
        return x


class WalletModel(nn.Module):
    """전주 n_pre + 공유 코어 n_core(반복) + 후주 n_post. 임베딩 tied."""

    def __init__(self, vocab=32000, d=768, heads=12, n_pre=2, n_core=8, n_post=2, max_len=2048):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.pre = nn.ModuleList([TernBlock(d, heads) for _ in range(n_pre)])
        self.core = nn.ModuleList([TernBlock(d, heads) for _ in range(n_core)])
        self.post = nn.ModuleList([TernBlock(d, heads) for _ in range(n_post)])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight  # tied
        self.halt = nn.Linear(d, 1)  # halting 헤더 — fp16 유지, 작음
        nn.init.normal_(self.emb.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        nn.init.normal_(self.halt.weight, std=0.02)
        nn.init.zeros_(self.halt.bias)

    def forward_depths(self, ids, T, reinforce_input=True):
        """T회 반복 한 패스. 반환: (logits_per_depth[T], halt_per_depth[T])
        logits_per_depth[k] = k+1회 반복 시점 경계 판독 (마지막은 후주 통과 후).
        reinforce_input: 매 반복마다 입력 임베딩 재주입 (루프 안정화 문헌의 injection)"""
        B, L = ids.shape
        emb = self.emb(ids) + self.pos.weight[:L].unsqueeze(0)
        x = emb
        for blk in self.pre:
            x = blk(x)
        logits_out, halt_out = [], []
        for t in range(T):
            for blk in self.core:
                x = blk(x)
            if reinforce_input and t < T - 1:
                x = x + emb  # 상태에 입력 재주입 — 깊이 강건성
            z = self.norm(x)
            logits_out.append(self.head(z))
            halt_out.append(self.halt(z))
        # 최종: 후주 통과 판독
        xf = x
        for blk in self.post:
            xf = blk(xf)
        zf = self.norm(xf)
        logits_final = self.head(zf)
        halt_final = self.halt(zf)
        return logits_out, halt_out, logits_final, halt_final


def param_count(m):
    return sum(p.numel() for p in m.parameters())
