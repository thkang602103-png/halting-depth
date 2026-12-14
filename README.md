# halting-depth: WALLET — 삼진 × 반복 깊이 × halting-native 초경량 LM

> **English abstract**: We train WALLET, a 111M-parameter ternary (1.58-bit) recurrent-depth language model on a single consumer GPU (RTX 4070 Super 12GB), and measure — not assume — what recurrence depth actually does. Headline findings: (1) depth degradation is *convergence degeneration*, not noise: states converge to fixed points that preserve inputs but lose computed answers; (2) depth is only used where supervision reaches — it never emerges from task demands; every static supervision scheme creates its own shortcut (instant answers, timing lock-in, or unsupervised decay); (3) on equal parameters and data, a single-pass control beats recurrence in quality while recurrence spends 8-24x compute — recurrence's only winning axis is *per-token adaptive compute*, whose substrate we verify exists; (4) testbed integrity matters more than testbeds: 85%-padding arithmetic data and copy-contaminated packing invalidated an entire line of experiments before we caught it. All measurements, scripts, and negative results are included.

12GB 로컬 GPU 하나로 111M 삼진(1.58bit) 반복-깊이 언어 모델을 처음부터 훈련하고, **반복 깊이가 실제로 무엇을 하는지를 가정이 아니라 측정으로** 추적한 연구 기록입니다. 성공한 결과보다 측정된 실패가 더 많으며, 둘 다 전부 포함합니다.

## 모델 개요

- **WALLET**: d768, 전주 2층 + 공유 코어 8층(T회 반복) + 후주 2층, vocab 32k, 111.1M 파라미터
- 삼진 BitLinear(QAT, STE), Muon+AdamW, bf16 autocast, RTX 4070 Super 12GB에서 bs4/seq512로 훈련
- halting 헤드 내장(토큰별 조기 정지), 경계 동시 감독
- 데이터: FineWeb-Edu 1.5B 토큰 로컬 샤드 + 합성 산수(중첩 괄호)

## 확정된 것 / 기각된 것

| 측정 | 결과 |
|---|---|
| 깊이 악화는 노이즈/발산인가? | **기각** — 상태는 수렴하는데(residual 감소) 성능이 악화. 수렴 자체의 퇴화 |
| 고정점은 입력을 잊는가? | **기각** — 입력 교란 잔상 T32에서 오히려 증폭(1.0→1.12). 잊는 건 답 방향뿐 |
| 삼진 양자화 편향이 드리프트 원인인가? | **기각** — fp32 대조도 동일 기울기(0.0066 vs 0.0070) |
| Cofone 잠금 법칙이 삼진에서 성립? | **확인** — 고정T4 잠금 0.0185~0.0246/step, 균등+랜덤 0.0070으로 3배 감소 |
| 깊이는 과제 필요에 반응하는가(M3)? | **기각** — 감독이 닿는 곳까지만 사용. 학습 최대 깊이에서 정확히 멈춤 |
| 두 상태 분리(y/z)가 해법? | **기각** — 모든 α에서 즉답 꼼수. 완벽 안정이나 깊이 무감(반응 ~0.01) |
| 분할 심층 감독(detach)? | **부분 확인** — 사상 첫 단조 개선이나 late collapse로 붕괴(STRM 문헌과 일치) |
| 재주입 제거 → 깊이 부활? | **미확정** — 절제 대조가 confounded. 재검증 필요(아래 참조) |
| 반복이 비반복을 이기는가? | **기각** — 같은 파라미터/데이터에서 단일 통과 통제가 품질 우위, 반복은 연산 8~24배 |
| 토큰별 깊이 필요도가 다른가? | **확인** — 쉬운 토큰 +0.016 vs 어려운 토큰 +0.115. halting 토양 실존 |
| 적응정지가 실제 이득? | **미달** — 훈련된 헤드의 적응 곡선이 고정 깊이 곡선과 겹침. 오라클 상한(0.18 nats) 미달 |

## 이론 — 측정으로 세운 다섯 원리

### 1. 과도기 계산 원리
계산은 수렴이 아니라 과도기에 산다. 수축 반복에서 고정점은 입력을 기억하되 도출된 답을 잃는다 — **수렴은 계산의 완료가 아니라 사망**이다. 저수지 컴퓨팅, HRM(빠른 수렴+리셋), DEQ 불안정화 문헌이 같은 벽의 다른 면이다.

### 2. 지름길 보존 법칙
어떤 정적 감독 구조든 모델은 깊이를 우회하는 지름길을 찾는다: 전깊이 감독→즉답, 고정 깊이→잠금, 부분 깊이→무제약 퇴화. 지름길은 소멸하지 않고 형태만 바꾼다. 깊이 계산을 얻으려면 손실이 움직이는 표적이거나, 지름길이 구조적으로 불가능해야 한다.

### 3. 깊이 감독 필요성
신경망은 깊이가 필요한지 모른다 — 아는 것은 손실뿐이다. 깊이 사용량 = 감독 도달 깊이이며, 스스로는 한 치도 넘지 않는다.

### 4. 적응성 축
반복의 경제학은 "더 잘하기"가 아니라 "필요한 곳에만 쓰기"다. 고정 깊이는 구조적으로 토큰별 분배가 불가능하다 — 반복이 이길 수 있는 유일한 축이다.

### 5. halting 상품 정리
토큰별 정지의 이득은 깊이 프로파일의 함수다: **얕은 깊이가 유능하면서(균등 전깊이 감독) 깊이 차이는 커야 한다**. 두 조건은 각각 따로 확인됐으나 한 몸에 담긴 적이 없다 — 이것이 다음 실험의 설계다.

## 시험대 오염 기록 (재현 연구자를 위해)

이 프로젝트의 가장 비싼 교훈은 측정 장치에 관한 것이다:

1. **패딩 희석**: 산수 훈련 데이터의 85%가 패딩이었다(시퀀스당 문제 1개). 며칠치 산수 실험이 희석된 데이터 위에서 돌았다. 포장으로 시퀀스당 15개까지 올려 유효 처리량 15배.
2. **복사 오염**: 포장 시퀀스에서 모델은 "계산" 대신 "앞 문제 참조"를 배울 수 있다 — 훈련 손실 0.8인데 독립 문제 정답률 2~3%인 괴리로 발각.
3. **잡음 바닥**: 완전정답 2~3% 구간에서의 모델 간 차이는 무의미. 구조 개선 측정은 과제가 "반쯤 풀리는" 난이도(zone of proximal development)에서만 가능.
4. **CE는 거짓말을 한다**: 정답 토큰 CE 1.1은 그럴듯해 보이지만 완전정답률 한 자릿수와 양립한다. 판정은 exact match로.

## 실험 연대기 (주요 측정 로그 전부 보존)

- `fixedT4 → uniformT` — 잠금 해소 검증 (Cofone/EXP-004 법칙의 삼진 재현)
- `segA` — 분할 심층 감독: 단조 개선 성취, late collapse로 붕괴
- `alpha scan (twostate)` — 커밋 속도 무의미, 즉답 꼼수 확정
- `noreinj / on_recur / on_ctrl` — 재주입 절제와 동일조건 정면 대결
- `halt_train` — halting 헤드 실전 훈련 + 적응정지 시뮬레이션
- 각 `probe_*.py` — 측정 장치들: 깊이 곡선, 침식 분석, 토큰별 깊이 필요도 등

## 열린 질문 (다음 실험)

1. 균등 전깊이 감독 + 재주입 제거 + halting 동시 훈련 — halting 상품 정리의 직접 검증
2. 학습법 배틀로얄: 깊이 커리큘럼 vs 깊이 가중 손실 vs 자기증류
3. 깊이=미래 거리 감독 (깊이에게만 가능한 일을 부여 — 지름길 보존 법칙의 구조적 우회)

## 재현

```bash
pip install torch sentencepiece numpy
python wallet/prep_data.py   # FineWeb-Edu 스트리밍 토크나이즈 (수 시간)
python wallet/train_main.py --steps 12000 --bs 4 --uniform --rand_T 1 8 --reinj 0.0
python wallet/probe_recipe.py "mine:ckpt_wallet_final.pt:0.0"
```

체크포인트와 데이터는 용량상 미포함. 모든 측정 스크립트와 로그는 포함.

## 관련 연구
- [recursive-reasoner](https://github.com/thkang602103-png/recursive-reasoner) — 반복 깊이 법칙의 전신 (스도쿠)
- [local-rag](https://github.com/thkang602103-png/local-rag) — 지식 외부화의 조건
