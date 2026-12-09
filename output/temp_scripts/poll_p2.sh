#!/usr/bin/env bash
# 轮询 Round8-P2 计划约束解码：O 格 8 个 + G 格 8 个
REMOTE="ssh -o BatchMode=yes -o ConnectTimeout=15 -p <SERVER_PORT> <SERVER_USER>@<SERVER_HOST>"
while true; do
  out=$($REMOTE 'RUNS=/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110/runs/OP13_PYRAMID_V1;
    o=0; g=0;
    for s in 20270211 20270225 20270301 20270315; do for a in shared experts; do
      f="$RUNS/S${s}_${a}/PLAN_O_DEV.jsonl"; [ -f "$f" ] && [ "$(wc -l < $f)" -ge 4140 ] && o=$((o+1));
      f="$RUNS/S${s}_${a}/PLAN_G_DEV.jsonl"; [ -f "$f" ] && [ "$(wc -l < $f)" -ge 4140 ] && g=$((g+1));
    done; done;
    echo "O:$o G:$g";
    ps -ef | grep p2_driver | grep -v grep | wc -l' 2>/dev/null)
  o=$(echo "$out" | grep -oE 'O:[0-9]+' | cut -d: -f2)
  g=$(echo "$out" | grep -oE 'G:[0-9]+' | cut -d: -f2)
  alive=$(echo "$out" | tail -1 | tr -d '\r ')
  echo "$(date '+%F %T') O_done=${o:-?}/8 G_done=${g:-?}/8 drivers=${alive:-?}"
  if [ "${o:-0}" -ge 8 ] && [ "${g:-0}" -ge 8 ]; then echo "P2_COMPLETE"; exit 0; fi
  if [ "${alive:-1}" -eq 0 ]; then echo "P2_DRIVERS_EXITED (O=${o:-?} G=${g:-?})"; exit 2; fi
  sleep 600
done
