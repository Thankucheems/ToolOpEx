#!/bin/bash
cd /user_home/<SERVER_USER>/Project/PaperMaker
export CUDA_VISIBLE_DEVICES=2 PYTHONPATH=/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP7_residual_20261108/deps
P=/opt/anaconda3/bin/python3
K=/user_home/<SERVER_USER>/Project/PaperMaker/TokMem_OP8_composable_20261110
L=$K/runs/OP16_BIND/logs/SMOKE.log
$P -u -m TokMem_OP8_composable_20261110.operation_bind.worker_bind shared 20270211 --variant VB --b1-steps 12 --max-steps 3 --limit 12 --val-cap 12 --cells L,Z,P,N,O,G --sens-stride 400 --b1-context 1 --tag _SMOKE > $L 2>&1
echo WORKER_EXIT $? >> $L
$P -u $K/d4_probe.py --steps 12 --limit 90 --eval-every 6 --tag _SMOKE >> $L 2>&1
echo PROBE_EXIT $? >> $L
touch $K/runs/OP16_BIND/logs/SMOKE_DONE
