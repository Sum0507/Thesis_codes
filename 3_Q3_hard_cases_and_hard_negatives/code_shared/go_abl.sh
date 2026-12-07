#!/bin/bash
# run (or continue) one ablation stream: go_abl.sh <conds>
S=/tmp/claude-0/-home-user/63f2e648-8eba-5c13-9082-845e448af74e/scratchpad
cd $S/run_abl
RESUME=1 MAXRUNS=3 THREADS=2 IN=$S/kg/inzip OUT=$S/run_abl PYTHONPATH=$S/nrm python3 $S/kg/v4_cnn_ablation.py abl 0 $1 >> abl_$1.log 2>&1
echo "exit $? $1"; grep -c . results_v4_proposed_abl_${1//,/-}.csv
