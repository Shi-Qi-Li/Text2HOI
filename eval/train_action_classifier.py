"""Train the action classifier used by eval/evaluate.py (Accuracy, FID, Diversity, Multimodality).

Trains on dataset.data_path, keeps evaluation.classifier.val_ratio of every (action, object) group
for model selection (best validation top-1), and reports the accuracy on the real test motions
(dataset.test_data_path), i.e. the "GT" row of the paper's tables.

Usage (from the repo root):
    python eval/train_action_classifier.py --config-name config_arctic_split
"""
import os
import os.path as osp
import sys
sys.path.append(osp.dirname(osp.abspath(osp.dirname(__file__))))

import json
from collections import defaultdict

import numpy as np
import hydra
from omegaconf import OmegaConf
from easydict import EasyDict as edict

import torch
import torch.nn.functional as F

from lib.models.mano import build_mano_aa
from lib.models.object import build_object_model
from lib.evaluation.data import load_motion_set
from lib.evaluation.classifier import (
    INPUT_DIMS, ActionClassifier, build_classifier_input,
)
from lib.evaluation.metrics import topk_accuracy


def stratified_split(groups, val_ratio, rng):
    by_group = defaultdict(list)
    for i, g in enumerate(groups):
        by_group[g].append(i)
    train_idx, val_idx = [], []
    for g in sorted(by_group):
        idx = rng.permutation(by_group[g])
        n_val = int(round(val_ratio * len(idx)))
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    return np.sort(train_idx), np.sort(val_idx)


def to_device(motions, idx, label_to_idx, device):
    return {
        "x_lhand": torch.as_tensor(motions["x_lhand"][idx], device=device),
        "x_rhand": torch.as_tensor(motions["x_rhand"][idx], device=device),
        "nframes": torch.as_tensor(motions["nframes"][idx], device=device),
        "is_lhand": torch.as_tensor(motions["is_lhand"][idx], device=device),
        "is_rhand": torch.as_tensor(motions["is_rhand"][idx], device=device),
        "label": torch.as_tensor([label_to_idx[l] for l in motions["action_label"][idx]], device=device),
    }


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(config):
    config = edict(OmegaConf.to_object(config))
    data_config = config.dataset
    dataset_name = data_config.name
    cfg = config.evaluation.classifier
    print(OmegaConf.to_yaml(OmegaConf.create(dict(cfg))))
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = "cuda"

    object_model = build_object_model(data_config.data_obj_pc_path)
    motions = load_motion_set(data_config.data_path, dataset_name, data_config.max_nframes, object_model)
    labels = sorted(set(motions["action_label"].tolist()))
    label_to_idx = {l: i for i, l in enumerate(labels)}
    print(f"{len(labels)} action classes: {labels}")

    groups = [f"{a}|{o}" for a, o in zip(motions["action_label"], motions["object_name"])]
    train_idx, val_idx = stratified_split(groups, cfg.val_ratio, rng)
    print(f"train {len(train_idx)}, val {len(val_idx)} motions from {data_config.data_path}")
    train = to_device(motions, train_idx, label_to_idx, device)
    val = to_device(motions, val_idx, label_to_idx, device)

    test = None
    if data_config.get("test_data_path"):
        test_motions = load_motion_set(data_config.test_data_path, dataset_name, data_config.max_nframes, object_model)
        unknown = set(test_motions["action_label"].tolist()) - set(labels)
        assert not unknown, f"test actions not seen in training: {unknown}"
        test = to_device(test_motions, np.arange(len(test_motions["nframes"])), label_to_idx, device)

    lhand_layer = rhand_layer = None
    if cfg.input == "joints":
        lhand_layer = build_mano_aa(is_rhand=False, flat_hand=data_config.flat_hand).to(device)
        rhand_layer = build_mano_aa(is_rhand=True, flat_hand=data_config.flat_hand).to(device)

    def make_input(d, idx, random):
        return build_classifier_input(
            d["x_lhand"][idx], d["x_rhand"][idx], d["nframes"][idx],
            d["is_lhand"][idx], d["is_rhand"][idx],
            cfg.input, cfg.num_frames, random=random,
            lhand_layer=lhand_layer, rhand_layer=rhand_layer,
        )

    model = ActionClassifier(INPUT_DIMS[cfg.input], len(labels), cfg.hidden_dim, cfg.num_layers, cfg.kernel_size).to(device)
    with torch.no_grad():  # input normalization statistics from the training motions
        inp = torch.cat([make_input(train, torch.arange(s, min(s + 512, len(train_idx)), device=device), False)
                         for s in range(0, len(train_idx), 512)])
        model.mean.copy_(inp.flatten(0, 1).mean(0))
        model.std.copy_(inp.flatten(0, 1).std(0).clamp(min=1e-4))
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    @torch.no_grad()
    def evaluate(d):
        model.eval()
        n = len(d["label"])
        logits = torch.cat([model(make_input(d, torch.arange(s, min(s + 512, n), device=device), False))[0]
                            for s in range(0, n, 512)])
        loss = F.cross_entropy(logits, d["label"]).item()
        acc = topk_accuracy(logits.cpu(), d["label"].cpu())
        return {"loss": loss, "top1": acc[1], "top3": acc[3]}

    save_path = cfg.weight_path
    os.makedirs(osp.dirname(save_path), exist_ok=True)
    ckpt_config = {k: cfg[k] for k in ["input", "num_frames", "hidden_dim", "num_layers", "kernel_size"]}
    best = None
    n_train = len(train_idx)
    for epoch in range(cfg.epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        total = 0.0
        for s in range(0, n_train - cfg.batch_size + 1, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            logits, _ = model(make_input(train, idx, True))
            loss = F.cross_entropy(logits, train["label"][idx])
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # as IMoS
            optimizer.step()
            total += loss.item() * len(idx)
        val_metrics = evaluate(val)
        score = (val_metrics["top1"], -val_metrics["loss"])
        if best is None or score > best[0]:
            best = (score, epoch, val_metrics)
            torch.save({"model": model.state_dict(), "config": ckpt_config, "labels": labels,
                        "epoch": epoch, "val": val_metrics}, save_path)
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"epoch {epoch + 1:4d} | train loss {total / n_train:.4f} | val loss {val_metrics['loss']:.4f} "
                  f"top1 {val_metrics['top1']:.4f} top3 {val_metrics['top3']:.4f} | best epoch {best[1] + 1}")

    model.load_state_dict(torch.load(save_path)["model"])
    summary = {"best_epoch": best[1] + 1, "labels": labels, "val": evaluate(val), "config": ckpt_config}
    if test is not None:
        summary["test_gt"] = evaluate(test)
    print(json.dumps(summary, indent=2))
    with open(osp.splitext(save_path)[0] + "_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved {save_path}")


if __name__ == "__main__":
    main()
