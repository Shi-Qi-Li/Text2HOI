#!/bin/bash
# Evaluate one ARCTIC + hoi_gen version on ARCTIC's s10 test split, with the protocol of eval_arctic_split.sh: the
# ARCTIC-only classifier, the same seeds and settings, REPEATS=20 repeats, metrics with and without the refiner.
# Waits until the version's refiner is trained, then uses every GPU that is free at that moment.
#
#   setsid nohup bash scripts/eval/eval_arctic_hoigen_versions.sh it2700 > /dev/null 2>&1 &
#   tail -f outputs/arctic_hoigen_it2700/logs/eval.log      # result: outputs/arctic_hoigen_it2700/eval/comparison.md
#
# PREFIX=arctic_split_ ... ep275 evaluates the ARCTIC-only control (configs/config_arctic_split_ep275.yaml).
# Further arguments are hydra overrides for all eval scripts. NOWAIT=1 starts at once, OUT=... changes the folder,
# EVAL_GPUS="2 3" picks the GPUs instead of the free ones.
set -euo pipefail
cd "$(dirname "$0")/../.."
VERSION=${1:?usage: $0 it2700|it11300 [hydra overrides]}; shift
PY=${PY:-/home/lishiqi/miniconda3/envs/text2hoi/bin/python}
REPEATS=${REPEATS:-20}
NAME=${PREFIX:-arctic_hoigen_}$VERSION
CHAIN=outputs/$NAME/logs/chain.log
OUT=${OUT:-outputs/$NAME/eval}
LOG=${LOGDIR:-outputs/$NAME/logs}
export CUDA_DEVICE_ORDER=PCI_BUS_ID TQDM_DISABLE=1
mkdir -p "$LOG" "$OUT"
note() { echo "$(date '+%F %T') $*" >> "$LOG/eval.log"; }
trap 'code=$?; [[ $code == 0 ]] || note "FAILED (exit $code)"' EXIT

if [[ -z ${NOWAIT:-} ]]; then
    note "waiting for $VERSION to finish training, pid $$"
    missing=0
    until grep -q " done refiner$" "$CHAIN"; do
        if grep -q " FAILED " "$CHAIN"; then note "training failed, see $CHAIN"; exit 1; fi
        # neither done nor failed but no chain process for 3 checks: it was killed
        if pgrep -f "train_arctic_hoigen_versions.sh $VERSION" > /dev/null; then missing=0; else missing=$((missing + 1)); fi
        if [[ $missing -ge 3 ]]; then note "the training chain is gone without finishing, see $CHAIN"; exit 1; fi
        sleep 60
    done
fi

# free GPUs: less than 1 GB in use
free_gpus() { nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1000 {print $1}'; }
sleep 10
GPUS=(${EVAL_GPUS:-$(free_gpus)})   # EVAL_GPUS="2 3" uses these GPUs even if they are in use
while [[ ${#GPUS[@]} == 0 ]]; do note "no free GPU, checking again in 5 min"; sleep 300; GPUS=($(free_gpus)); done
N=${#GPUS[@]}; if [[ $N -gt $REPEATS ]]; then N=$REPEATS; fi

ARGS=(--config-name "config_$NAME" "evaluation.save_root=$OUT" "$@"
      hydra.output_subdir=null hydra/job_logging=disabled hydra/hydra_logging=disabled)
wait_all() { local code=0 p; for p in "$@"; do wait "$p" || code=$?; done; return $code; }

note "generation: $REPEATS repeats on GPUs ${GPUS[*]:0:$N}"
pids=(); start=0
for ((i = 0; i < N; i++)); do
    count=$((REPEATS / N + (i < REPEATS % N ? 1 : 0)))
    CUDA_VISIBLE_DEVICES=${GPUS[i]} "$PY" eval/generate.py "${ARGS[@]}" \
        evaluation.generation.start_repeat=$start evaluation.generation.repeats=$count \
        > "$LOG/eval_generate_$i.log" 2>&1 &
    pids+=($!); start=$((start + count))
done
wait_all "${pids[@]}"
[[ $(ls "$OUT"/generation/repeat_*.npz | wc -l) == "$REPEATS" ]]

note "metrics, refined and coarse"
CUDA_VISIBLE_DEVICES=${GPUS[0]} "$PY" eval/evaluate.py "${ARGS[@]}" evaluation.metrics.stage=refined \
    > "$LOG/eval_metrics_refined.log" 2>&1 & p1=$!
CUDA_VISIBLE_DEVICES=${GPUS[$((N > 1 ? 1 : 0))]} "$PY" eval/evaluate.py "${ARGS[@]}" evaluation.metrics.stage=coarse \
    > "$LOG/eval_metrics_coarse.log" 2>&1 & p2=$!
wait_all $p1 $p2
"$PY" scripts/eval/compare_versions.py --out "$OUT/comparison.md" "this run=$OUT"
note "done, see $OUT/comparison.md"
