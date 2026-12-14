# 문헌 스캔 — 깊이 고정/고정점/halting (2026-12-12)

## 직격: Cofone, "Where the Loss Is Applied Shapes the Timing of Looped LMs" (zenodo 24201545)
사전등록 + 51개 모델 통제 실험 + Lean 증명. 우리 현상의 정확한 문헌:
- **고정 깊이 손실은 궤적을 그 깊이에 "타이밍"한다**: r에서 수축 최대, r 이후 나선형 이탈+손실 상승.
  r=6~12에선 손실이 올랐다가 다시 내려가는 진동(한 바퀴 ≈ 학습 깊이 2배).
- **랜덤 깊이 또는 매 루프 손실: 잠금 없음** — r~2r 구간 손실 상승 최대 0.003~0.015 nats
  (고정 깊이 모델은 0.02~0.51).
- **업데이트 스케일링 r/r'로 재학습 없이 착지점 이동** 가능 — 깊이 제어의 새 도구.
- 정리: 깊이 평균 손실은 판독 방향으로 상태를 가둔다.
- github.com/LeonardoCofone/looped-lm-timing (코드+레지스트리 공개)

### 우리 데이터와의 정합성
- wallet 하이브리드 손실 = 0.5×경계평균 + 0.5×**고정 T4 최종**. 고정 깊이 성분이 절반
  → "부분 잠금" 예측과 우리의 관찰(최적점이 항상 T3~4, 이후 중간 정도 악화)이 정확히 일치.
- 랜덤 깊이 이어학습이 못 푼 이유: 34k 스텝 동안 설치된 타이밍을 5k로 못 지움.
  Cofone 통제는 전부 백지부터. 우리의 다음 실험은 백지 재학습 또는 final 가중치 제거.

## halting 관련
- **FPRM (arXiv 2606.18206)**: 고정점 수렴을 end-to-end halting으로 사용 — 우리 halting-native와
  가장 가까운 선행. 차별점 후보: 삼진과의 결합, "과도기 최적점"에서의 멈춤(고정점이 아니라).
- **Two-Scale Latent Dynamics (2509.23314)**: 루프 내 세밀 정제(나선) + 블록 간 드리프트의 이중 스케일.
  스텝 크기의 2차 차분 기반 early-exit이 KL 종료(Geiping)보다 우수 — 우리 conf-gate보다 나은 후보 신호.
- **Coconut (2502.05171, Meta)**: 매 스텝 입력 주입 + 랜덤 초기 상태가 수렴 안정화와 경로 독립성 촉진
  (Bansal 2022, Anil 2022 인용) — 우리의 x+emb 재주입 설계를 문헌이 지지.

## 변환/안정성
- **LoopUS (2605.11011)**: pretrained 중간 블록 순진 재적용 시 hidden-state drift — 게이트 보간으로 해결.
  (우리 ckpt_errfix 변환 작업의 drift 현상과 동일 계열)
- **Stability and Generalization in Looped Transformers (2604.15259)**: chess/sudoku/prefix-sum,
  안정성 프레임워크가 다운스트림 성능 예측. internal recall 지표.
- **Mechanistic Analysis of Looped Reasoning (2604.11791, Blayney et al)**: 루프 추론의 메커니즘 분석.

## 미해결로 남는 우리의 자리
1. 삼진×루프 잠금 동역학 — Cofone 전부 fp. 양자화가 수축/잠금에 미치는 영향 무주공산 그대로.
2. 과도기 최적 vs 고정점 — 언어 고정점이 퇴화적인가(우리의 T32 데이터), 아니면 잠금 탓인가
   → 백지+매 루프 손실+final 제거 실험이면 분리 가능.
3. halting의 존재 이유 재정의: 잠금이 없어지면 곡선이 평탄 → halting은 정확도 보호가 아니라
   연산 절약 수단으로 의미가 이동 (두 역할은 다른 설계).
