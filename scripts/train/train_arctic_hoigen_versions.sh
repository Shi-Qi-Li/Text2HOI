#!/bin/bash
# Train all Text2HOI modules of one ARCTIC + hoi_gen version, one after another, on one GPU:
#   it2700   same optimizer steps as the ARCTIC-only split run    (configs/config_arctic_hoigen_it2700.yaml)
#   it11300  same ARCTIC samples as the ARCTIC-only split run     (configs/config_arctic_hoigen_it11300.yaml)
#
#   CUDA_VISIBLE_DEVICES=0 setsid nohup bash scripts/train/train_arctic_hoigen_versions.sh it2700 > /dev/null 2>&1 &
#   tail -f outputs/arctic_hoigen_it2700/logs/chain.log
#
# Commands as for the ARCTIC split (augmentation for the length predictor and the contact estimator only). A failed
# step stops the chain. PREFIX=arctic_split_ ... ep275 trains the ARCTIC-only control of it2700
# (configs/config_arctic_split_ep275.yaml: its epochs without hoi_gen). FROM=contact_estimator|texthom|refiner starts at a later step, TO=... stops after a step.
set -euo pipefail
cd "$(dirname "$0")/../.."
VERSION=${1:?usage: $0 it2700|it11300}
PY=${PY:-/home/lishiqi/miniconda3/envs/text2hoi/bin/python}
NAME=${PREFIX:-arctic_hoigen_}$VERSION
LOG=outputs/$NAME/logs
FROM=${FROM:-seq_cvae}
TO=${TO:-refiner}
[[ -f configs/config_$NAME.yaml ]]
mkdir -p "$LOG"
note() { echo "$(date '+%F %T') $*" >> "$LOG/chain.log"; }
started=0

run() {
    local name=$1; shift
    if [[ $name == "$FROM" ]]; then started=1; fi
    if [[ $started == 0 ]]; then note "skip $name"; return 0; fi
    note "start $name (GPU ${CUDA_VISIBLE_DEVICES:-all}): $*"
    "$PY" "$@" > "$LOG/$name.log" 2>&1 &
    local pid=$! code=0
    echo $pid > "$LOG/$name.pid"
    wait $pid || code=$?
    if [[ $code != 0 ]]; then note "FAILED $name (exit $code), see $LOG/$name.log"; exit 1; fi
    note "done $name"
    if [[ $name == "$TO" ]]; then note "chain done (TO=$TO)"; exit 0; fi
}

CFG=(--config-name "config_$NAME")
QUIET=(hydra.output_subdir=null hydra/job_logging=disabled hydra/hydra_logging=disabled)
note "chain start, pid $$"
run seq_cvae          train/train_seq_cvae.py          "${CFG[@]}" dataset.augm=True "${QUIET[@]}"
run contact_estimator train/train_contact_estimator.py "${CFG[@]}" dataset.augm=True "${QUIET[@]}"
run texthom           train/train_texthom.py           "${CFG[@]}"
run refiner           train/train_refiner.py           "${CFG[@]}" result_show_freq=50 save_pth_freq=200 \
                      'text=[Grasp box with both hands.]'
