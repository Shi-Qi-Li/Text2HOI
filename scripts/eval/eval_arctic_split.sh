# Evaluation on the ARCTIC subject split (test subject s10), see "Evaluation" in README.md.
# Needs the split models in outputs/arctic_split/ (texthom, refiner, seq_cvae, contact, pointfeat).
H="hydra.output_subdir=null hydra/job_logging=disabled hydra/hydra_logging=disabled"

# 1. Action classifier (evaluator), trained on the train subjects. ~2 min.
python eval/train_action_classifier.py --config-name config_arctic_split $H

# 2. 20 generation repeats of the 337 test motions, ~4.5 min per repeat on one H100.
#    Split the repeats over GPUs with start_repeat / repeats.
TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=0 python eval/generate.py --config-name config_arctic_split \
    evaluation.generation.start_repeat=0 evaluation.generation.repeats=10 $H &
TQDM_DISABLE=1 CUDA_VISIBLE_DEVICES=1 python eval/generate.py --config-name config_arctic_split \
    evaluation.generation.start_repeat=10 evaluation.generation.repeats=10 $H &
wait

# 3. Metrics with the refiner (Text2HOI) and without it (Text2HOI* in JointHOI). ~15 min each.
python eval/evaluate.py --config-name config_arctic_split $H
python eval/evaluate.py --config-name config_arctic_split evaluation.metrics.stage=coarse $H
