#!/bin/bash
# A 완료 감지 → B 스모크 → B 본학습 자동 체인
cd /c/Users/강/Desktop/halting-depth/wallet
while ! grep -q "^DONE" train_segA.log 2>/dev/null; do sleep 60; done
echo "[orch] A 완료 감지 — B 스모크" >> orchestrate.log
python train_main.py --steps 30 --bs 4 --twostate 4 3 --uniform --save_every 1000 --eval_every 1000 > smoke_B.log 2>&1
if grep -q "^DONE" smoke_B.log; then
  echo "[orch] B 스모크 통과 — 본학습" >> orchestrate.log
  # 체크포인트 충돌 방지: A의 산출물 이름 변경
  for f in ckpt_wallet_*.pt; do [ -f "$f" ] && mv "$f" "segA_$f"; done
  python train_main.py --steps 6000 --bs 4 --twostate 4 3 --uniform --save_every 2000 --eval_every 2000 > train_twoB.log 2>&1
  echo "[orch] B 완료" >> orchestrate.log
else
  echo "[orch] B 스모크 실패 — 중단" >> orchestrate.log
fi
