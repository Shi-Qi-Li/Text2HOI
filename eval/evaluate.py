"""Compute the evaluation metrics of the real test motions (GT) and of the generated repeats.

Text2HOI (Sec. 4.3): Accuracy (top-3; top-1 is also reported), FID, Diversity, Multimodality,
mean and 95% confidence interval over 20 repeats. Multimodality_IMoS is Multimodality as IMoS's code
computes it (lib/evaluation/metrics.multimodality_imos). The physical realism score (ManipNet) is not
implemented. JointHOI: IV (cm^3), ID (cm), CR (%) (lib/evaluation/physics.py).

Usage (after eval/train_action_classifier.py and eval/generate.py):
    python eval/evaluate.py --config-name config_arctic_split
    python eval/evaluate.py --config-name config_arctic_split evaluation.metrics.stage=coarse  # w/o refiner
"""
import os
import os.path as osp
import sys
sys.path.append(osp.dirname(osp.abspath(osp.dirname(__file__))))

import glob
import json
import time

import numpy as np
import hydra
from omegaconf import OmegaConf
from easydict import EasyDict as edict

import torch

from lib.models.mano import build_mano_aa
from lib.models.object import build_object_model
from lib.evaluation.data import load_motion_set
from lib.evaluation.classifier import MotionFeaturizer
from lib.evaluation.metrics import (
    topk_accuracy, fid, diversity, multimodality, multimodality_imos, mean_and_conf_interval,
)
from lib.evaluation.physics import PhysicsEvaluator, summarize_physics

METRICS = ["Acc_top1", "Acc_top3", "FID", "Diversity", "Multimodality", "Multimodality_IMoS", "IV", "ID", "CR"]


def imos_rng(seed, r):
    """Own random stream for Multimodality_IMoS, so the other metrics' draws stay as they were."""
    return np.random.default_rng([seed, r, 1])


def physics_metrics(evaluator, motions):
    results = []
    for i in range(len(motions["nframes"])):
        T = int(motions["nframes"][i])
        hands = {}
        if motions["is_lhand"][i]:
            hands["left"] = torch.as_tensor(motions["x_lhand"][i, :T])
        if motions["is_rhand"][i]:
            hands["right"] = torch.as_tensor(motions["x_rhand"][i, :T])
        results.append(evaluator.evaluate_sequence(
            str(motions["object_name"][i]), torch.as_tensor(motions["x_obj"][i, :T]), hands))
    return summarize_physics(results)


def summarize(per_repeat):
    out = {}
    for m in METRICS:
        values = [r[m] for r in per_repeat if m in r]
        if values:
            mean, ci = mean_and_conf_interval(values)
            out[m] = {"mean": mean, "ci95": ci, "n": len(values), "values": values}
    return out


def print_table(rows):
    header = "| Method | " + " | ".join(METRICS) + " |"
    print(header)
    print("|" + "---|" * (len(METRICS) + 1))
    for name, summary in rows:
        cells = []
        for m in METRICS:
            if m in summary:
                cells.append(f"{summary[m]['mean']:.4f} ± {summary[m]['ci95']:.4f}")
            else:
                cells.append("-")
        print(f"| {name} | " + " | ".join(cells) + " |")


@hydra.main(version_base=None, config_path="../configs", config_name="config")
@torch.no_grad()
def main(config):
    config = edict(OmegaConf.to_object(config))
    data_config = config.dataset
    dataset_name = data_config.name
    cfg = config.evaluation.metrics
    assert data_config.get("test_data_path"), "dataset config has no test_data_path (use e.g. dataset=arctic_split)"
    assert cfg.stage in ["refined", "coarse"], cfg.stage
    device = "cuda"

    lhand_layer = build_mano_aa(is_rhand=False, flat_hand=data_config.flat_hand).to(device)
    rhand_layer = build_mano_aa(is_rhand=True, flat_hand=data_config.flat_hand).to(device)
    object_model = build_object_model(data_config.data_obj_pc_path)
    featurizer = MotionFeaturizer(config.evaluation.classifier.weight_path, lhand_layer, rhand_layer, device)
    print(f"classifier {config.evaluation.classifier.weight_path}: {featurizer.cfg}")
    physics = None
    if cfg.physics:
        physics = PhysicsEvaluator(
            data_config, object_model, lhand_layer, rhand_layer,
            voxel_pitch=cfg.voxel_pitch, contact_thresh=cfg.contact_thresh, device=device,
        )

    gt = load_motion_set(data_config.test_data_path, dataset_name, data_config.max_nframes, object_model)
    labels = torch.as_tensor([featurizer.label_to_idx[a] for a in gt["action_label"]])
    gt_logits, gt_emb = featurizer(gt["x_lhand"], gt["x_rhand"], gt["nframes"], gt["is_lhand"], gt["is_rhand"])

    files = sorted(glob.glob(osp.join(cfg.gen_dir, "repeat_*.npz")))
    assert files, f"no generated motions in {cfg.gen_dir} (run eval/generate.py)"
    print(f"{len(files)} generated repeats in {cfg.gen_dir}, stage: {cfg.stage}")

    # GT row: accuracy is deterministic; diversity and multimodality draw fresh random pairs per repeat.
    gt_acc = topk_accuracy(gt_logits, labels)
    gt_rows = []
    for r in range(len(files)):
        rng = np.random.default_rng(cfg.seed + r)
        gt_rows.append({
            "Acc_top1": gt_acc[1], "Acc_top3": gt_acc[3],
            "Diversity": diversity(gt_emb, cfg.diversity_times, rng),
            "Multimodality": multimodality(gt_emb, gt["action_label"], cfg.multimodality_times, rng),
            "Multimodality_IMoS": multimodality_imos(
                gt_emb, gt_logits.argmax(1).numpy(), len(featurizer.labels), cfg.multimodality_times,
                imos_rng(cfg.seed, r)),
        })
    if physics is not None:
        start = time.time()
        gt_phys = physics_metrics(physics, gt)
        print(f"GT physics {gt_phys} ({time.time() - start:.0f}s)")
        for row in gt_rows:
            row.update(gt_phys)

    gen_rows = []
    for r, path in enumerate(files):
        with np.load(path, allow_pickle=True) as f:
            gen = {k: f[k] for k in f.files}
        assert (gen["text_key"] == gt["text_key"]).all(), f"{path} does not match {data_config.test_data_path}"
        motions = {
            "x_lhand": gen[f"{cfg.stage}_lhand"], "x_rhand": gen[f"{cfg.stage}_rhand"], "x_obj": gen["obj"],
            "nframes": gen["nframes"], "is_lhand": gen["is_lhand"], "is_rhand": gen["is_rhand"],
            "object_name": gen["object_name"],
        }
        logits, emb = featurizer(motions["x_lhand"], motions["x_rhand"], motions["nframes"],
                                 motions["is_lhand"], motions["is_rhand"])
        acc = topk_accuracy(logits, labels)
        rng = np.random.default_rng(cfg.seed + r)
        row = {
            "Acc_top1": acc[1], "Acc_top3": acc[3], "FID": fid(gt_emb, emb),
            "Diversity": diversity(emb, cfg.diversity_times, rng),
            # each generated motion belongs to the action class of the test motion it was generated for
            "Multimodality": multimodality(emb, gt["action_label"], cfg.multimodality_times, rng),
            # IMoS's code: grouped by the classifier's predicted class, divided by all its classes
            "Multimodality_IMoS": multimodality_imos(
                emb, logits.argmax(1).numpy(), len(featurizer.labels), cfg.multimodality_times,
                imos_rng(cfg.seed, r)),
        }
        if physics is not None and r < cfg.physics_repeats:
            start = time.time()
            row.update(physics_metrics(physics, motions))
            row["physics_seconds"] = time.time() - start
        gen_rows.append(row)
        print(f"{osp.basename(path)}: " + ", ".join(f"{k} {v:.4f}" for k, v in row.items()), flush=True)

    result = {
        "gt": summarize(gt_rows),
        "generated": summarize(gen_rows),
        "files": files,
        "stage": cfg.stage,
        "classifier": {"weight_path": config.evaluation.classifier.weight_path, **featurizer.cfg},
        "settings": {k: cfg[k] for k in ["diversity_times", "multimodality_times", "voxel_pitch",
                                         "contact_thresh", "physics_repeats", "seed"]},
    }
    os.makedirs(osp.dirname(cfg.save_path), exist_ok=True)
    with open(cfg.save_path, "w") as f:
        json.dump(result, f, indent=2)
    print_table([("GT", result["gt"]), (f"Generated ({cfg.stage})", result["generated"])])
    print(f"saved {cfg.save_path}")


if __name__ == "__main__":
    main()
