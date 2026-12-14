#!/bin/bash
cd /c/Users/강/Desktop/halting-depth/wallet
rm -f battle_results.log ckpt_wallet_*.pt
# A: 균등 전깊이 + 재주입 제거 (종합 레시피)
python train_main.py --steps 6000 --bs 4 --uniform --rand_T 1 8 --reinj 0.0 --synth_ratio 0 --save_every 100000 --eval_every 100000 > tr_A.log 2>&1
[ -f ckpt_wallet_final.pt ] && mv ckpt_wallet_final.pt armA.pt && echo "A done" >> battle_results.log
rm -f ckpt_wallet_*.pt
# B: 깊이 커리큘럼 + 재주입 제거
python train_main.py --steps 6000 --bs 4 --curriculum --rand_T 1 8 --reinj 0.0 --synth_ratio 0 --save_every 100000 --eval_every 100000 > tr_B.log 2>&1
[ -f ckpt_wallet_final.pt ] && mv ckpt_wallet_final.pt armB.pt && echo "B done" >> battle_results.log
rm -f ckpt_wallet_*.pt
# C: 깊이 가중 손실 + 재주입 제거
python train_main.py --steps 6000 --bs 4 --depth_weighted --rand_T 1 8 --reinj 0.0 --synth_ratio 0 --save_every 100000 --eval_every 100000 > tr_C.log 2>&1
[ -f ckpt_wallet_final.pt ] && mv ckpt_wallet_final.pt armC.pt && echo "C done" >> battle_results.log
# 판정: 통제 포함 나란히
python probe_recipe.py "ctrl고정:on_ctrl.pt:0.0" "uniformT재주입:uniformT_ckpt_wallet_8000.pt:1.0" "A종합:armA.pt:0.0" "B커리큘럼:armB.pt:0.0" "C깊이가중:armC.pt:0.0" 2>/dev/null | grep -v 모델 >> battle_results.log
echo ALLDONE >> battle_results.log
