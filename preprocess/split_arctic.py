"""Split the preprocessed ARCTIC data (data/arctic/data.npz) by subject.

Default split follows the authors (https://github.com/JunukCha/Text2HOI/issues/8):
train on s01, s02, s04-s09 and test on s10 (s03 has no public ground truth).

data.npz does not store the subject of each motion, so the subject is recovered by replaying
the segment selection of preprocess/preprocessing_arctic.py on the raw ARCTIC sequences and
text descriptions. Every row is checked against the raw object pose before anything is written.

Usage (from the repo root):
    python preprocess/split_arctic.py \
        --raw_root /path/to/arctic/raw_seqs --desc_root /path/to/arctic/description
"""
import os
import os.path as osp
import sys
sys.path.append(osp.dirname(osp.abspath(osp.dirname(__file__))))

import argparse
import glob
import json
import pickle
from collections import Counter

import numpy as np

from constants.arctic_constants import arctic_obj_name, subj_list, not_save_list
from lib.utils.file import load_config
from lib.utils.proc_arctic import process_text


def replay_segments(raw_root, desc_root):
    """Same order and skip rules as preprocessing_arctic.preprocessing_data."""
    segments = []  # (subject, sequence, start_frame, end_frame, action_name, object_name)
    for subj in subj_list:
        for object_name in arctic_obj_name:
            hand_paths = sorted(glob.glob(osp.join(raw_root, subj, f"{object_name}*.mano.npy")))
            obj_paths = sorted(glob.glob(osp.join(raw_root, subj, f"{object_name}*.object.npy")))
            for _, obj_path in zip(hand_paths, obj_paths):
                basename = osp.basename(obj_path).replace(".object.npy", "")
                with open(osp.join(desc_root, subj, basename, "description.txt"), "r") as f:
                    lines = f.readlines()
                for line in lines:
                    if line == "\n":
                        continue
                    start_end_frame, action_name, _, _ = line.split(" ")
                    action_name = action_name.replace(",", "")
                    if f"{action_name} {object_name}" in not_save_list:
                        continue
                    start_frame, end_frame = start_end_frame.split("-")
                    start_frame, end_frame = int(start_frame) - 1, int(end_frame)
                    if end_frame - start_frame < 20:
                        continue
                    segments.append((subj, basename, start_frame, end_frame, action_name, object_name))
    return segments


def check_segments(segments, data, raw_root):
    n = len(data["nframes"])
    if len(segments) != n:
        raise RuntimeError(f"replayed {len(segments)} segments but data.npz has {n} rows")
    object_name, action_name, nframes = data["object_name"], data["action_name"], data["nframes"]
    obj_trans0, obj_angle0 = data["x_obj"][:, 0, :3], data["x_obj_angle"][:, 0, 0]
    raw_cache = {}
    bad = []
    for i, (subj, basename, s, e, action, obj) in enumerate(segments):
        if (subj, basename) not in raw_cache:
            raw_cache[(subj, basename)] = np.load(osp.join(raw_root, subj, f"{basename}.object.npy"))
        raw = raw_cache[(subj, basename)]  # [angle, rot(3), trans(3) in mm]
        ok = (object_name[i] == obj and action_name[i] == action and nframes[i] == e - s
              and np.allclose(obj_trans0[i], raw[s, 4:7] / 1000, atol=1e-4)
              and np.allclose(obj_angle0[i], raw[s, 0], atol=1e-4))
        if not ok:
            bad.append(i)
    if bad:
        raise RuntimeError(f"{len(bad)} rows do not match the raw data, e.g. rows {bad[:10]}")


def text_keys(data, idx):
    return [
        process_text(data["action_name"][i], data["object_name"][i],
                     data["is_lhand"][i], data["is_rhand"][i],
                     text_descriptions=None, return_key=True)
        for i in idx
    ]


def text_stats(data, idx):
    """Same as preprocessing_balance_weights / preprocessing_text2length, restricted to idx."""
    keys = text_keys(data, idx)
    text_count = dict(Counter(keys))
    balance_weights = [1 / text_count[k] for k in keys]
    text_length = {}
    for k, i in zip(keys, idx):
        text_length.setdefault(k, []).append(min(int(data["nframes"][i]), 150))
    return balance_weights, text_count, text_length


def main():
    arctic_config = load_config("configs/dataset/arctic.yaml")
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_root", default=arctic_config.root)
    parser.add_argument("--desc_root", default=arctic_config.text_root)
    parser.add_argument("--data_path", default=arctic_config.data_path)
    parser.add_argument("--test_subjects", nargs="+", default=["s10"])
    parser.add_argument("--out_dir", default="data/arctic/split")
    args = parser.parse_args()

    with np.load(args.data_path, allow_pickle=True) as f:
        data = {k: f[k] for k in f.files}
    n = len(data["nframes"])

    segments = replay_segments(args.raw_root, args.desc_root)
    check_segments(segments, data, args.raw_root)
    subject = np.array([seg[0] for seg in segments])
    print("rows per subject:", dict(Counter(subject.tolist())))

    # The re-implemented text statistics must reproduce the released files on the full data.
    bw_full, t2c_full, t2l_full = text_stats(data, np.arange(n))
    with open(arctic_config.balance_weights_path, "rb") as f:
        assert np.allclose(bw_full, pickle.load(f)), "balance weights differ from released file"
    with open(arctic_config.t2c_json, "r") as f:
        assert t2c_full == json.load(f), "text counts differ from released file"
    with open(arctic_config.t2l_json, "r") as f:
        assert t2l_full == json.load(f), "text lengths differ from released file"

    is_test = np.isin(subject, args.test_subjects)
    os.makedirs(args.out_dir, exist_ok=True)
    for split, idx in [("train", np.where(~is_test)[0]), ("test", np.where(is_test)[0])]:
        split_data = {k: v[idx] for k, v in data.items()}
        split_data["subject"] = subject[idx]
        split_data["source_index"] = idx  # row in the full data.npz
        np.savez(osp.join(args.out_dir, f"data_{split}.npz"), **split_data)

        balance_weights, text_count, text_length = text_stats(data, idx)
        with open(osp.join(args.out_dir, f"balance_weights_{split}.pkl"), "wb") as f:
            pickle.dump(balance_weights, f)
        with open(osp.join(args.out_dir, f"text_count_{split}.json"), "w") as f:
            json.dump(text_count, f)
        with open(osp.join(args.out_dir, f"text_length_{split}.json"), "w") as f:
            json.dump(text_length, f)
        subjects = sorted(set(subject[idx].tolist()))
        print(f"{split}: subjects {subjects}, data_num {len(idx)}, text_num {len(text_count)}")

    train_texts = set(text_keys(data, np.where(~is_test)[0]))
    unseen = sorted(set(text_keys(data, np.where(is_test)[0])) - train_texts)
    print(f"test prompts not in train: {unseen}")


if __name__ == "__main__":
    main()
