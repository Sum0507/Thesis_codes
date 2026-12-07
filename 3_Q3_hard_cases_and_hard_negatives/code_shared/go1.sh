#!/bin/bash
# run (or continue) one CNN seed: go1.sh <seed>
S=/tmp/claude-0/-home-user/63f2e648-8eba-5c13-9082-845e448af74e/scratchpad
cd $S/run_cnn
RESUME=1 IN=$S/kg/inzip OUT=$S/run_cnn PYTHONPATH=$S/nrm python3 $S/kg/v4_trackb_run.py cnn 0 $1 >> cnn_$1.log 2>&1
echo "exit $? seed $1"; grep -c . results_v4_proposed_cnn_$1.csv
