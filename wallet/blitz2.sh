#!/bin/bash
cd /c/Users/강/Desktop/halting-depth/wallet
rm -f blitz2_results.log ckpt_wallet_*.pt
# 실험1: 용량 통제 — T1 비반복 미세조정 (중첩 산수 50%)
python train_main.py --steps 10500 --bs 4 --T 1 --synth_ratio 0.5 --uniform --resume uniformT_ckpt_wallet_8000.pt --save_every 2500 --eval_every 2500 > train_ctrl.log 2>&1
[ -f ckpt_wallet_final.pt ] && mv ckpt_wallet_final.pt ctrlT1.pt && echo "ctrl done" >> blitz2_results.log
rm -f ckpt_wallet_*.pt
# 실험2: 재주입 제거 — reinj 0 세그먼트 감독 미세조정
python train_main.py --steps 10500 --bs 4 --seg_len 8 --synth_ratio 0.5 --uniform --reinj 0.0 --resume uniformT_ckpt_wallet_8000.pt --save_every 2500 --eval_every 2500 > train_noreinj.log 2>&1
[ -f ckpt_wallet_final.pt ] && mv ckpt_wallet_final.pt noreinj.pt && echo "noreinj done" >> blitz2_results.log
echo ALLDONE >> blitz2_results.log
