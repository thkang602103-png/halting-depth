#!/bin/bash
cd /c/Users/강/Desktop/halting-depth/wallet
rm -f sc_results2.log ckpt_wallet_*.pt
python train_main.py --steps 14500 --bs 4 --seg_len 8 --synth_ratio 0.5 --uniform --reinj 0.0 --sc --resume on_recur.pt --save_every 100000 --eval_every 100000 > train_scft2.log 2>&1
[ -f ckpt_wallet_final.pt ] && mv ckpt_wallet_final.pt scft2.pt && echo "scft2 done" >> sc_results2.log
rm -f ckpt_wallet_*.pt
python train_main.py --steps 14500 --bs 4 --seg_len 8 --synth_ratio 0.5 --uniform --reinj 0.0 --resume on_recur.pt --save_every 100000 --eval_every 100000 > train_plainft2.log 2>&1
[ -f ckpt_wallet_final.pt ] && mv ckpt_wallet_final.pt plainft2.pt && echo "plainft2 done" >> sc_results2.log
python eval_exact.py "ctrl:on_ctrl.pt:1:x" "plainT8:plainft2.pt:8:x" "plainT16:plainft2.pt:16:x" "scT8sc:scft2.pt:8:sc" "scT16sc:scft2.pt:16:sc" "scT8noSC:scft2.pt:8:x" 2>/dev/null | grep RESULT >> sc_results2.log
echo ALLDONE >> sc_results2.log
