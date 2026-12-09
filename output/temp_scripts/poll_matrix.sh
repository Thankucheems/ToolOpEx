#!/usr/bin/env bash
REMOTE="ssh -o BatchMode=yes -o ConnectTimeout=15 -p <SERVER_PORT> <SERVER_USER>@<SERVER_HOST>"
while true; do
  out=$($REMOTE 'RUNS=/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110/runs/OP13_PYRAMID_V1;
    done_n=0;
    for f in S20270211_experts/MATRIX_off_DEV.jsonl S20270211_experts/MATRIX_infer_DEV.jsonl S20270211_experts/MATRIX_transform_DEV.jsonl S20270211_experts/MATRIX_inclusion_DEV.jsonl S20270211_experts/MATRIX_zero_DEV.jsonl S20270211_experts/MATRIX_shuffle_DEV.jsonl S20270211_experts/MATRIX_scale_0.25_DEV.jsonl S20270211_experts/MATRIX_scale_0.5_DEV.jsonl S20270211_experts/MATRIX_scale_2.0_DEV.jsonl S20270211_experts/MATRIX_scale_4.0_DEV.jsonl S20270225_experts/MATRIX_off_DEV.jsonl S20270225_experts/MATRIX_infer_DEV.jsonl S20270225_experts/MATRIX_transform_DEV.jsonl S20270225_experts/MATRIX_inclusion_DEV.jsonl S20270225_experts/MATRIX_scale_0.5_DEV.jsonl S20270225_experts/MATRIX_scale_2.0_DEV.jsonl; do
      if [ -f "$RUNS/$f" ] && [ "$(wc -l < $RUNS/$f)" -ge 4140 ]; then done_n=$((done_n+1)); fi; done;
    echo "DONE:$done_n";
    ps -ef | grep m_driver | grep -v grep | wc -l' 2>/dev/null)
  done_n=$(echo "$out" | grep -oE 'DONE:[0-9]+' | cut -d: -f2)
  alive=$(echo "$out" | tail -1 | tr -d '\r ')
  echo "$(date '+%F %T') matrix_done=${done_n:-?}/16 drivers=${alive:-?}"
  if [ "${done_n:-0}" -ge 16 ]; then echo "MATRIX_COMPLETE"; exit 0; fi
  if [ "${alive:-1}" -eq 0 ] && [ "${done_n:-0}" -lt 16 ]; then echo "MATRIX_STALLED"; exit 2; fi
  sleep 600
done
