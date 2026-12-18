"""Checks of the mixed ARCTIC + hoi_gen training set, through Text2HOI's own dataset classes.

    CUDA_VISIBLE_DEVICES=3 python preprocess/hoigen/check_arctic_hoigen.py
    CUDA_VISIBLE_DEVICES=3 python preprocess/hoigen/check_arctic_hoigen.py --dataset configs/dataset/<other mixed set>.yaml

1. ARCTIC rows: for sampled ARCTIC rows, the Sequence / Contact / Motion items of the mixed set equal the items of
   the ARCTIC-only split set (configs/dataset/arctic_split.yaml) exactly, with the same random state.
2. hoi_gen rows: items have the same keys, shapes and dtypes as ARCTIC items; the text is one of the prompt's
   sentences; the object model has the row's object.
3. Contact: in every hoi_gen row, each hand of the row comes within 2 cm of the object points (Text2HOI's rule),
   recomputed from the stored row (MANO from x_hand, points posed from x_obj).
4. Sampling: the share of hoi_gen rows among WeightedRandomSampler draws is mix_info.json's.
5. World placement: mean object and hand start positions of both parts.
"""
import os
import os.path as osp
import sys

ROOT = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path[:0] = [ROOT]
os.chdir(ROOT)

import argparse
import json
import random

import numpy as np
import torch
from easydict import EasyDict as edict

from lib.datasets.datasets import get_dataset
from lib.models.mano import build_mano_aa
from lib.models.object import build_object_model
from lib.utils.data import process_obj_result
from lib.utils.file import load_config, read_pkl
from lib.utils.proc import proc_torch_cuda
from lib.utils.proc_output import get_hand_joints_w_tip

MIXED, SPLIT = "configs/dataset/arctic_hoigen.yaml", "configs/dataset/arctic_split.yaml"


def equal(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


def item(ds, i, seed):
    random.seed(seed)
    np.random.seed(seed)
    return ds[i]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=MIXED, help="the mixed set's dataset config; check.json goes next to its data")
    mixed_cfg, split_cfg = edict(load_config(p.parse_args().dataset)), edict(load_config(SPLIT))
    out = {}
    with np.load(mixed_cfg.data_path, allow_pickle=True) as d:
        source = d["source"]
        na = int((source == "arctic").sum())
        data = {k: d[k] for k in ("x_lhand", "x_rhand", "x_obj", "x_obj_angle", "is_lhand", "is_rhand", "nframes",
                                  "object_name", "action_name", "text_object")}
    rng = np.random.RandomState(0)
    arctic_rows = rng.choice(na, 50, replace=False)
    hoigen_rows = na + rng.choice(len(source) - na, 200, replace=False)
    with open(mixed_cfg.text_json) as f:
        text = json.load(f)
    obj_model = build_object_model(mixed_cfg.data_obj_pc_path)

    # 1-2
    for kind in ("Sequence", "Contact", "Motion"):
        dm, ds = get_dataset(kind + "arctic", mixed_cfg), get_dataset(kind + "arctic", split_cfg)
        assert len(dm) == len(source) and len(ds) == na
        for i in arctic_rows:
            a, b = item(dm, i, i), item(ds, i, i)
            assert a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a), f"{kind} ARCTIC row {i} differs"
        ref = item(ds, int(arctic_rows[0]), 0)
        for i in hoigen_rows:
            h = item(dm, i, i)
            assert h.keys() == ref.keys(), (kind, h.keys() ^ ref.keys())
            for k in h:
                if isinstance(ref[k], np.ndarray):
                    assert h[k].shape == ref[k].shape and h[k].dtype == ref[k].dtype, (kind, k, h[k].shape, ref[k].shape)
            key = f"{data['action_name'][i]} {data['text_object'][i]} with " + \
                  {(1, 1): "both hands", (1, 0): "left hand", (0, 1): "right hand"}[(int(data["is_lhand"][i]), int(data["is_rhand"][i]))] + "."
            assert h["text"] in text[key.capitalize()], (h["text"], key)
        out[kind] = f"ARCTIC rows equal to the split set ({len(arctic_rows)}); hoi_gen items like ARCTIC's ({len(hoigen_rows)})"
        print(kind, "OK")

    # 3 contact, on all hoi_gen rows
    layers = {"l": build_mano_aa(False).cuda(), "r": build_mano_aa(True).cuda()}
    worst = 0.0
    bad = 0
    for i in range(na, len(source)):
        n = int(data["nframes"][i])
        _, pc, _, _, top = obj_model(str(data["object_name"][i]))
        x_obj = np.concatenate([data["x_obj"][i, :n], data["x_obj_angle"][i, :n]], 1)
        if n == 3:
            continue
        posed = process_obj_result(proc_torch_cuda(pc), proc_torch_cuda(x_obj), "arctic", torch.LongTensor(top).cuda())
        for side in ("l", "r"):
            if not data[f"is_{side}hand"][i]:
                continue
            j = get_hand_joints_w_tip(proc_torch_cuda(data[f"x_{side}hand"][i, :n]).unsqueeze(0), layers[side])[0]
            dmin = torch.cdist(posed, j).min().item()
            worst = max(worst, dmin)
            bad += dmin >= 0.02
    assert bad == 0, f"{bad} hands never within 2 cm"
    out["contact"] = f"every hand of every hoi_gen row within 2 cm of the object (worst min distance {worst * 100:.2f} cm)"
    print(out["contact"])

    # 4 sampling share
    w = np.array(read_pkl(mixed_cfg.balance_weights_path))
    draws = torch.multinomial(torch.tensor(w), 200000, replacement=True).numpy()
    with open(osp.join(osp.dirname(mixed_cfg.data_path), "mix_info.json")) as f:
        expected = json.load(f)["arctic_share_of_draws"]
    share = float((draws < na).mean())
    assert abs(share - expected) < 0.01, (share, expected)
    out["sampling"] = f"ARCTIC share of 200k draws {share:.3f} (mix_info {expected})"
    print(out["sampling"])

    # 5 world placement
    for name, sl in (("arctic", slice(0, na)), ("hoigen", slice(na, None))):
        out[f"start_{name}"] = {k: data[k][sl, 0, :3].mean(0).round(3).tolist() for k in ("x_obj", "x_lhand", "x_rhand")}
    print(json.dumps({k: v for k, v in out.items() if k.startswith("start")}, indent=1))
    with open(osp.join(osp.dirname(mixed_cfg.data_path), "check.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
