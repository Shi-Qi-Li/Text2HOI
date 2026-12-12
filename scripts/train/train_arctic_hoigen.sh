#!/bin/bash
# Train every Text2HOI module on ARCTIC's training split + hoi_gen (configs/config_arctic_hoigen.yaml), one after
# another, with the commands and settings of the ARCTIC split run (outputs/arctic_split; the arctic lines of
# scripts/train/*.sh): length predictor, contact estimator + point encoder (dataset.augm=True), Text2HOI
# (texthom.iteration 30000, the default), refiner. Each step needs the weights of the ones before it.
# Weights and logs go to outputs/arctic_hoigen/. A failed step stops the chain.
#
#   CUDA_VISIBLE_DEVICES=3 setsid nohup bash scripts/train/train_arctic_hoigen.sh > /dev/null 2>&1 &
#   tail -f outputs/arctic_hoigen/logs/chain.log
#
# Start at a later step with FROM=contact_estimator|texthom|refiner.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=${PY:-/home/lishiqi/miniconda3/envs/text2hoi/bin/python}
LOG=outputs/arctic_hoigen/logs
mkdir -p "$LOG"
FROM=${FROM:-seq_cvae}
started=0

run() {
    local name=$1; shift
    [[ $name == "$FROM" ]] && started=1
    if [[ $started == 0 ]]; then echo "$(date '+%F %T') skip $name" >> "$LOG/chain.log"; return; fi
    echo "$(date '+%F %T') start $name (GPU ${CUDA_VISIBLE_DEVICES:-all}): $*" >> "$LOG/chain.log"
    "$PY" "$@" > "$LOG/$name.log" 2>&1 &
    echo $! > "$LOG/$name.pid"
    if wait $!; then
        echo "$(date '+%F %T') done $name" >> "$LOG/chain.log"
    else
        echo "$(date '+%F %T') FAILED $name (exit $?), see $LOG/$name.log" >> "$LOG/chain.log"
        exit 1
    fi
}

CFG=(--config-name config_arctic_hoigen texthom.obj_nfeats=10)
QUIET=(hydra.output_subdir=null hydra/job_logging=disabled hydra/hydra_logging=disabled)
echo "$(date '+%F %T') chain start, pid $$" >> "$LOG/chain.log"
run seq_cvae          train/train_seq_cvae.py          "${CFG[@]}" dataset.augm=True "${QUIET[@]}"
run contact_estimator train/train_contact_estimator.py "${CFG[@]}" dataset.augm=True "${QUIET[@]}"
run texthom           train/train_texthom.py           "${CFG[@]}"
run refiner           train/train_refiner.py           "${CFG[@]}" result_show_freq=50 save_pth_freq=200 \
                      'text=[Grasp box with both hands.]'
echo "$(date '+%F %T') chain done" >> "$LOG/chain.log"
