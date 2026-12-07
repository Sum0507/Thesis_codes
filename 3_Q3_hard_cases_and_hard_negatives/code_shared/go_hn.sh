#!/bin/bash
S=/tmp/claude-0/-home-user/63f2e648-8eba-5c13-9082-845e448af74e/scratchpad; cd $S/run_hn$1
SEEDA=$1 RESUME=1 MAXRUNS=3 THREADS=2 IN=$S/kg/inzip OUT=$S/run_hn$1 PYTHONPATH=$S/nrm python3 $S/kg/v4_cnn_ablation.py abl 0 HN >> hn.log 2>&1
echo "exit $? seed $1 runs $(grep -c 'seed '$1 hn.log)"
