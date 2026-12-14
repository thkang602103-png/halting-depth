#!/bin/bash
cd /c/Users/강/Desktop/halting-depth/wallet
rm -f ckpt_wallet_*.pt overnight_results.log
# A: 재주입 제거 반복 — 백지부터 12000스텝
python train_main.py --steps 12000 --bs 4 --seg_len 8 --synth_ratio 0.5 --uniform --reinj 0.0 --save_every 4000 --eval_every 4000 > train_on_recur.log 2>&1
[ -f ckpt_wallet_final.pt ] && mv ckpt_wallet_final.pt on_recur.pt && echo "recur done" >> overnight_results.log
rm -f ckpt_wallet_*.pt
# B: 비반복 통제 — 백지부터 12000스텝 동일 조건
python train_main.py --steps 12000 --bs 4 --T 1 --synth_ratio 0.5 --uniform --reinj 0.0 --save_every 4000 --eval_every 4000 > train_on_ctrl.log 2>&1
[ -f ckpt_wallet_final.pt ] && mv ckpt_wallet_final.pt on_ctrl.pt && echo "ctrl done" >> overnight_results.log
echo ALLDONE >> overnight_results.log
