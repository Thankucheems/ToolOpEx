#!/bin/bash
K=/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110
L=$K/runs/OP16_BIND/logs
until [ -f $L/SMOKE_DONE ]; do sleep 10; done
if grep -q "WORKER_EXIT 0" $L/SMOKE.log && grep -q "PROBE_EXIT 0" $L/SMOKE.log; then
  cd /user_home/<SERVER_USER>/Project/PaperMaker
  export CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP7_residual_20261108/deps
  /opt/anaconda3/bin/python3 -u -m TokMem_OP8_composable_20261110.operation_bind.worker_bind shared 20270211 --variant VD --max-steps 1 --limit 8 --val-cap 8 --cells L,P,G --sens-stride 400 --tag _SMOKE > $L/SMOKE_VD.log 2>&1
  echo WORKER_VD_EXIT $? >> $L/SMOKE_VD.log
else
  echo "SKIPPED: first smoke did not pass" > $L/SMOKE_VD.log
fi
touch $L/SMOKE2_DONE
