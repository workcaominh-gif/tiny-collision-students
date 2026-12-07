#!/usr/bin/env bash
# One launcher for the training box (RTX 4090, 24 GB). Paths = the work layout: work/{code,data,out,scores}.
#   bash fastvit_v2_launch.sh prep     # ONCE: A+ teacher cache (logit, emb, 4x4 tok; future targets are read from it) for Nexar train/val/test windows
#   bash fastvit_v2_launch.sh round1   # 7 variants AT THE SAME TIME, one process each, 45 min budget, then the waterfall picks the winner
#   bash fastvit_v2_launch.sh joint    # h_joint_mid + i_joint_early, 40 min, joint 16-frame variants
#   bash fastvit_v2_launch.sh status   # table: variant, minutes, best val, last val
# Needs on the box (see docs/PLAN_V2.md): data/versionAplus_final.pt (88 MB).
set -u
R=work; C=$R/code; D=$R/data; O=$R/out/v2; S=$R/scores; NX=$D/clips224
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH=$C; mkdir -p $O $S
SYNC="${V2_SYNC_CMD:-}"   # e.g. rclone copy $O remote:v2_out --tpslimit 4 ; the trainer runs it every 10 min
COMMON="--nexar-cache $NX --nexar-only --workers 5 --budget-min ${BUDGET:-45} --ckpt-min 5 --badas-nexar $D/teacher_soft_train.json"
cmd=${1:-status}
run() { # name, extra flags
  n=$1; shift; mkdir -p $O/$n
  [ -f $O/$n/v2_best.json ] && { echo "$n already finished"; return; }
  echo "$@" > $O/$n/flags.txt
  V2_SYNC_CMD="$SYNC" nohup python $C/fastvit_v2_train.py $COMMON --out $O/$n "$@" > $O/$n/stdout.log 2>&1 &
  echo "started $n pid $!"
}
case $cmd in
prep)
  python $C/fastvit_v2_teacher.py labelled --nexar-cache $NX --parts train,val,test --ckpt $D/versionAplus_final.pt --code-dir $C --out $S/aplus_lab.pt --batch 64 --max-min 45 ;;
round1)
  T="--teacher-cache $S/aplus_lab.pt"; KD="--kd $S/kdvn_s2.npz"
  # a = last night's recipe approximated in v2 code (one window per clip, global token only, kd_vn logits, no feature KD); the real v1 run is also in results.
  run a_base      $KD --single-window --no-spatial --lam-emb 0 --lam-tok 0 --batch 16 --crop 1
  run b_seq       $KD --no-spatial --lam-emb 0 --lam-tok 0 --batch 6 --crop 1
  run c_spatial   $KD --lam-emb 0 --lam-tok 0 --batch 6 --crop 1
  run d_featkd    $T --lam-emb 1 --lam-tok 1 --batch 6 --crop 1
  run e_future    $T --lam-emb 1 --lam-tok 1 --lam-fut 1 --batch 6 --crop 1
  run f_all       $T --lam-emb 1 --lam-tok 1 --lam-fut 1 --batch 6 --crop 0.9
  run g_all_sa12  $T --lam-emb 1 --lam-tok 1 --lam-fut 1 --batch 4 --crop 0.9 --backbone fastvit_sa12.apple_in1k
  echo "round 1 launched; waterfall: nohup bash $C/fastvit_v2_launch.sh waterfall &" ;;
waterfall)  # waits for round 1, picks the best EMA val, continues it for 50 min (round 2); with $UNLAB set, round 3 adds the unlabelled shards
  while pgrep -f fastvit_v2_train.py >/dev/null; do sleep 30; done
  best=$(python $C/fastvit_v2_status.py --best $O)
  echo "winner of round 1: $best"
  cp -r $O/$best $O/r2_$best 2>/dev/null; rm -f $O/r2_$best/v2_best.json
  FLAGS=$(python $C/fastvit_v2_status.py --flags $best)   # flags of the winner, kept in its flags.txt
  BUDGET=50 python $C/fastvit_v2_train.py $COMMON $FLAGS --out $O/r2_$best --init $O/$best/ema_last.pt --fresh --lr 1.5e-4 > $O/r2_$best/stdout.log 2>&1
  if [ -n "${UNLAB:-}" ]; then
    mkdir -p $O/r3_$best
    python $C/fastvit_v2_train.py $COMMON $FLAGS --unlab $UNLAB --out $O/r3_$best --init $O/r2_$best/ema_last.pt --fresh --lr 1.5e-4 > $O/r3_$best/stdout.log 2>&1
  fi ;;
joint)  # joint 16-frame variants, 40 min each, same time; memory: batch 3 x accum 2 (effective 6), K=4 windows/clip, encoder recompute (UNVERIFIED fit in ~8 GB)
  T="--teacher-cache $S/aplus_lab.pt"
  J="$T --lam-emb 1 --lam-tok 1 --lam-fut 1 --crop 0.9 --batch 3 --accum 2 --k-windows 4 --grad-ckpt --head-d 192 --head-layers 4"
  COMMON="${COMMON/--budget-min ${BUDGET:-45}/--budget-min 40}"
  run h_joint_mid   $J --joint mid
  run i_joint_early $J --joint early ;;
status) python $C/fastvit_v2_status.py $O ;;
esac
