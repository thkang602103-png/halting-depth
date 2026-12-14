#!/bin/bash
cd /c/Users/강/Desktop/halting-depth/wallet
for A in 1.0 0.3 0.1; do
  rm -f ckpt_wallet_*.pt
  python train_main.py --steps 4000 --bs 4 --twostate 4 3 $A --uniform --save_every 2000 --eval_every 2000 > train_a$A.log 2>&1
  if [ -f ckpt_wallet_final.pt ]; then
    python probe_alpha.py ckpt_wallet_final.pt $A 2>/dev/null | grep RESULT >> alpha_results.log
    mv ckpt_wallet_final.pt alphaA$A.pt
  else
    echo "RESULT alpha=$A: TRAINING FAILED" >> alpha_results.log
  fi
done
echo ALLDONE >> alpha_results.log
