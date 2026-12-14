#!/bin/bash
cd /c/Users/강/Desktop/halting-depth/wallet
rm -f sc_results.log ckpt_wallet_*.pt
# A: SC(답 재주입) 미세조정 2500스텝
python train_main.py --steps 14500 --bs 4 --seg_len 8 --synth_ratio 0.5 --uniform --reinj 0.0 --sc --resume on_recur.pt --save_every 100000 --eval_every 100000 > train_scft.log 2>&1
[ -f ckpt_wallet_final.pt ] && mv ckpt_wallet_final.pt scft.pt && echo "scft done" >> sc_results.log
rm -f ckpt_wallet_*.pt
# B: 대조 — 같은 스텝 무SC 미세조정
python train_main.py --steps 14500 --bs 4 --seg_len 8 --synth_ratio 0.5 --uniform --reinj 0.0 --resume on_recur.pt --save_every 100000 --eval_every 100000 > train_plainft.log 2>&1
[ -f ckpt_wallet_final.pt ] && mv ckpt_wallet_final.pt plainft.pt && echo "plainft done" >> sc_results.log
# 평가: ctrl(T1) / plain(T8,T16) / scft(T8 무SC추론, T8 SC추론)
python eval_exact.py "ctrl:on_ctrl.pt:1:x" "plainT8:plainft.pt:8:x" "plainT16:plainft.pt:16:x" "scT8asIs:scft.pt:8:x" "scT8sc:scft.pt:8:sc" "scT16sc:scft.pt:16:sc" 2>/dev/null | grep RESULT >> sc_results.log
echo ALLDONE >> sc_results.log
