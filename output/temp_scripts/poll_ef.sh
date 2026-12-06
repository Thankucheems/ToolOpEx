#!/usr/bin/env bash
REMOTE="ssh -o BatchMode=yes -o ConnectTimeout=15 -p <SERVER_PORT> <SERVER_USER>@<SERVER_HOST>"
while true; do
  out=$($REMOTE 'RUNS=/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110/runs/OP13_PYRAMID_V1;
    done_n=0; for c in E F; do for s in 20270211 20270225 20270301 20270315; do for a in shared experts; do
      f="$RUNS/S${s}_${a}/${c}_DEV.jsonl";
      if [ -f "$f" ] && [ "$(wc -l < $f)" -ge 4140 ]; then done_n=$((done_n+1)); fi; done; done; done;
    echo "DONE:$done_n";
    ps -ef | grep ef_driver | grep -v grep | wc -l' 2>/dev/null)
  done_n=$(echo "$out" | grep -oE 'DONE:[0-9]+' | cut -d: -f2)
  alive=$(echo "$out" | tail -1 | tr -d '\r ')
  echo "$(date '+%F %T') ef_done=${done_n:-?}/16 drivers=${alive:-?}"
  if [ "${done_n:-0}" -ge 16 ]; then echo "EF_COMPLETE"; exit 0; fi
  if [ "${alive:-1}" -eq 0 ] && [ "${done_n:-0}" -lt 16 ]; then echo "EF_STALLED"; exit 2; fi
  sleep 600
done
