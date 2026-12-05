#!/usr/bin/env bash
# 轮询 OP13 多种子队列直至最后任务 (S20270315_experts) 完成
REMOTE="ssh -o BatchMode=yes -o ConnectTimeout=15 -p <SERVER_PORT> <SERVER_USER>@<SERVER_HOST>"
BASE="/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110/runs/OP13_PYRAMID_V1"
while true; do
  out=$($REMOTE "cd $BASE && \
    echo EXITS:; ls S20270315_shared/EXIT.json S20270315_experts/EXIT.json 2>/dev/null | wc -l; \
    echo DONE:; ls S*_shared/DONE.json S*_experts/DONE.json 2>/dev/null | wc -l; \
    echo ALIVE:; ps -ef | grep -E 'operation_(baselines\.queue|pyramid)' | grep -v grep | wc -l" 2>/dev/null)
  exits=$(echo "$out" | sed -n 's/^EXITS://;2p' | tr -d '\r ')
  done_n=$(echo "$out" | sed -n 's/^DONE://;4p' | tr -d '\r ')
  alive=$(echo "$out" | sed -n 's/^ALIVE://;6p' | tr -d '\r ')
  echo "$(date '+%F %T') done_tasks=${done_n:-?}/8 last_pair_exits=${exits:-?}/2 procs_alive=${alive:-?}"
  if [ "${exits:-0}" -ge 2 ] && [ "${done_n:-0}" -ge 8 ]; then echo "QUEUE_COMPLETE"; exit 0; fi
  if [ "${alive:-1}" -eq 0 ] && [ "${exits:-0}" -lt 2 ]; then echo "QUEUE_STALLED_OR_DEAD"; exit 2; fi
  sleep 300
done
