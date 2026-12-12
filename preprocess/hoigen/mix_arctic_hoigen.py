"""ARCTIC training rows + hoi_gen rows -> one Text2HOI training set (data/arctic_hoigen).

Run from the repo root (text2hoi env, CPU) after convert_hoigen.py:

    python preprocess/hoigen/mix_arctic_hoigen.py

* Rows: every row of ARCTIC's training split (data/arctic/split/data_train.npz, subjects s01, s02, s04-s09)
  unchanged, then every hoi_gen row (data/hoigen/data.npz). ARCTIC's test split (s10) is not touched and stays the
  test set (configs/dataset/arctic_hoigen.yaml points at data/arctic/split/*_test.*).
* Columns: ARCTIC's, plus text_object (the object's name in the text; for hoi_gen rows object_name is a point-cloud
  key such as aoc-laptop-007), source (arctic / hoigen), seq_name and frame_start (hoi_gen clip and first frame;
  '' and -1 for ARCTIC). source_index is the row in the part's own file. Frames are padded to the longer part.
* obj.pkl: ARCTIC's objects and hoi_gen's (keys never collide). text.json: ARCTIC's and hoi_gen's sentences (a
  key in both, e.g. "Open laptop with both hands.", must have the same four sentences, and does).
* Sampling (balance_weights_train.pkl): Text2HOI balances its prompts (each row weighs 1 / rows of its prompt).
  Here that holds within each part, and the parts get --arctic_share of the draws (default: the natural share,
  ARCTIC rows / all rows, as BimArt's mixed training used every window of both parts once).
"""
import os
import os.path as osp
import sys

ROOT = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
sys.path[:0] = [ROOT, osp.dirname(osp.abspath(__file__))]
os.chdir(ROOT)

import argparse
import json
import pickle
from collections import Counter

import numpy as np

from lib.utils.proc_arctic import process_text

OBJECT_KEYS = ("lcf_idx", "lcov_idx", "lchj_idx", "ldist_value", "rcf_idx", "rcov_idx", "rchj_idx", "rdist_value")
MAX_NFRAMES = 150


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arctic_train", default="data/arctic/split/data_train.npz")
    p.add_argument("--arctic_text", default="data/arctic/text.json")
    p.add_argument("--arctic_obj", default="data/arctic/obj.pkl")
    p.add_argument("--hoigen_dir", default="data/hoigen")
    p.add_argument("--out_dir", default="data/arctic_hoigen")
    p.add_argument("--arctic_share", type=float, default=None,
                   help="share of ARCTIC rows among the draws (default: ARCTIC rows / all rows)")
    return p.parse_args()


def load(path):
    with np.load(path, allow_pickle=True) as f:
        return {k: f[k] for k in f.files}


def text_keys(d):
    return [process_text(a, o, l, r, None, return_key=True)
            for a, o, l, r in zip(d["action_name"], d["text_object"], d["is_lhand"], d["is_rhand"])]


def main():
    args = parse_args()
    arctic = load(args.arctic_train)
    hoigen = load(osp.join(args.hoigen_dir, "data.npz"))
    na, nh = len(arctic["nframes"]), len(hoigen["nframes"])

    arctic["text_object"] = arctic["object_name"]
    arctic["source"] = np.array(["arctic"] * na)
    arctic["seq_name"] = np.array([""] * na)
    arctic["frame_start"] = np.full(na, -1, np.int64)
    hoigen["source_index"] = np.arange(nh, dtype=np.int64)
    keys = list(arctic.keys())
    assert set(keys) == set(hoigen.keys()), set(keys) ^ set(hoigen.keys())

    T = max(arctic["x_obj"].shape[1], hoigen["x_obj"].shape[1], MAX_NFRAMES)
    mixed = {}
    for k in keys:
        a, h = arctic[k], hoigen[k]
        if k in OBJECT_KEYS:
            out = np.empty(na + nh, dtype=object)
            out[:na], out[na:] = list(a), list(h)
        elif a.ndim >= 2 and a.dtype == np.float32:  # per-frame arrays: pad frames
            out = np.zeros((na + nh, T) + a.shape[2:], np.float32)
            out[:na, :a.shape[1]] = a
            out[na:, :h.shape[1]] = h
        else:
            out = np.concatenate([a, h])
        mixed[k] = out

    # checks: each part's rows are its own rows exactly (padding is zeros)
    for k in keys:
        for part, sl in ((arctic, slice(0, na)), (hoigen, slice(na, na + nh))):
            if k in OBJECT_KEYS:
                ok = all(np.array_equal(x, y) for x, y in zip(mixed[k][sl], part[k]))
            elif mixed[k].ndim >= 2 and mixed[k].dtype == np.float32:
                n = part[k].shape[1]
                ok = np.array_equal(mixed[k][sl, :n], part[k]) and not mixed[k][sl, n:].any()
            else:
                ok = np.array_equal(mixed[k][sl], part[k])
            assert ok, f"{k} differs from the part's own rows"

    os.makedirs(args.out_dir, exist_ok=True)
    np.savez(osp.join(args.out_dir, "data_train.npz"), **mixed)

    # objects
    with open(args.arctic_obj, "rb") as f:
        obj_a = pickle.load(f)
    with open(osp.join(args.hoigen_dir, "obj.pkl"), "rb") as f:
        obj_h = pickle.load(f)
    assert not set(obj_a["obj_pcs"]) & set(obj_h["obj_pcs"])
    obj = {"object_name": list(obj_a["object_name"]) + list(obj_h["object_name"])}
    for k in ("obj_pcs", "obj_pc_normals", "obj_pc_top", "point_sets", "obj_path"):
        obj[k] = {**obj_a[k], **obj_h[k]}
    with open(osp.join(args.out_dir, "obj.pkl"), "wb") as f:
        pickle.dump(obj, f)
    missing = sorted(set(mixed["object_name"]) - set(obj["obj_pcs"]))
    assert not missing, missing[:5]

    # text
    with open(args.arctic_text) as f:
        text = json.load(f)
    with open(osp.join(args.hoigen_dir, "text.json")) as f:
        text_h = json.load(f)
    shared = sorted(set(text) & set(text_h))
    for k in shared:
        assert text[k] == text_h[k], (k, text[k], text_h[k])
    text.update(text_h)
    with open(osp.join(args.out_dir, "text.json"), "w") as f:
        json.dump(text, f)

    keys_a, keys_h = text_keys(arctic), text_keys(hoigen)
    all_keys = keys_a + keys_h
    assert not set(all_keys) - set(text)
    count = dict(Counter(all_keys))
    length = {}
    for k, nf in zip(all_keys, mixed["nframes"]):
        length.setdefault(k, []).append(min(int(nf), MAX_NFRAMES))
    with open(osp.join(args.out_dir, "text_count_train.json"), "w") as f:
        json.dump(count, f)
    with open(osp.join(args.out_dir, "text_length_train.json"), "w") as f:
        json.dump(length, f)

    # sampling weights: Text2HOI's 1 / rows-of-the-prompt within each part, parts scaled to the share
    share_a = na / (na + nh) if args.arctic_share is None else args.arctic_share
    weights = []
    for part_keys, share in ((keys_a, share_a), (keys_h, 1 - share_a)):
        c = Counter(part_keys)
        weights += [share / len(c) / c[k] for k in part_keys]
    weights = np.array(weights)
    with open(osp.join(args.out_dir, "balance_weights_train.pkl"), "wb") as f:
        pickle.dump(weights.tolist(), f)

    data_num, text_num = na + nh, len(count)
    epochs = {name: int(np.ceil(it / (data_num / text_num) / 50.0) * 50)
              for name, it in (("seq_cvae", 1000), ("contact", 10000), ("texthom", 30000), ("refiner", 3000))}
    info = {
        "rows": {"arctic": na, "hoigen": nh, "total": data_num},
        "text_num": {"arctic": len(set(keys_a)), "hoigen": len(set(keys_h)), "shared": len(set(keys_a) & set(keys_h)),
                     "total": text_num},
        "shared_prompts": sorted(set(keys_a) & set(keys_h)),
        "arctic_share_of_draws": round(float(weights[:na].sum() / weights.sum()), 4),
        "frames_stored": T,
        "config": {"data_num": data_num, "text_num": text_num},
        "epochs_at_default_iterations (iteration / (data_num / text_num), rounded up to 50)": epochs,
        "steps_per_epoch (batch 64, drop_last)": data_num // 64,
        "sources": {"arctic": args.arctic_train, "hoigen": osp.join(args.hoigen_dir, "data.npz")},
    }
    with open(osp.join(args.out_dir, "mix_info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "shared_prompts"}, indent=1))
    print("shared prompts:", len(info["shared_prompts"]), info["shared_prompts"][:10])


if __name__ == "__main__":
    main()
