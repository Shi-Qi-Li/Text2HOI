"""Generate one motion per test motion (dataset.test_data_path), evaluation.generation.repeats times.

Same pipeline as demo/demo.py (length prediction -> contact map -> diffusion -> refiner), with two
differences for evaluation: the object and the hand type come from the test motion instead of
being searched from the text with CLIP, and the prompt is a random paraphrase of the test motion's
text (as during training, lib/utils/proc_*.process_text). Each repeat r uses seed + r and is
saved to <save_dir>/repeat_<r>.npz, so repeats can be split over processes/GPUs:

    CUDA_VISIBLE_DEVICES=0 python eval/generate.py --config-name config_arctic_split \
        evaluation.generation.start_repeat=0 evaluation.generation.repeats=10
    CUDA_VISIBLE_DEVICES=1 python eval/generate.py --config-name config_arctic_split \
        evaluation.generation.start_repeat=10 evaluation.generation.repeats=10
"""
import os
import os.path as osp
import sys
sys.path.append(osp.dirname(osp.abspath(osp.dirname(__file__))))

import json
import time

import numpy as np
import hydra
from omegaconf import OmegaConf
from easydict import EasyDict as edict

import torch

from lib.models.mano import build_mano_aa
from lib.models.object import build_object_model
from lib.networks.clip import load_and_freeze_clip, encoded_text
from lib.utils.demo_utils import get_valid_mask_bunch
from lib.utils.file import read_json
from lib.utils.model_utils import (
    build_refiner,
    build_model_and_diffusion,
    build_seq_cvae,
    build_pointnetfeat,
    build_contact_estimator,
)
from lib.utils.proc import (
    pc_normalize,
    proc_obj_feat_final,
    proc_cond_contact_estimator,
    proc_refiner_input,
)
from lib.evaluation.data import load_motion_set


@hydra.main(version_base=None, config_path="../configs", config_name="config")
@torch.no_grad()
def main(config):
    config = edict(OmegaConf.to_object(config))
    data_config = config.dataset
    dataset_name = data_config.name
    gen_cfg = config.evaluation.generation
    assert data_config.get("test_data_path"), "dataset config has no test_data_path (use e.g. dataset=arctic_split)"
    max_nframes = data_config.max_nframes
    hand_nfeats = config.texthom.hand_nfeats
    obj_nfeats = config.texthom.obj_nfeats
    device = torch.device("cuda")

    lhand_layer = build_mano_aa(is_rhand=False, flat_hand=data_config.flat_hand).cuda()
    rhand_layer = build_mano_aa(is_rhand=True, flat_hand=data_config.flat_hand).cuda()
    refiner = build_refiner(config, test=True)
    texthom, diffusion = build_model_and_diffusion(config, lhand_layer, rhand_layer, test=True)
    clip_model = load_and_freeze_clip(config.clip.clip_version).cuda()
    seq_cvae = build_seq_cvae(config, test=True)
    pointnet = build_pointnetfeat(config, test=True)
    contact_estimator = build_contact_estimator(config, test=True)
    object_model = build_object_model(data_config.data_obj_pc_path)

    test = load_motion_set(data_config.test_data_path, dataset_name, max_nframes, object_model)
    text_descriptions = read_json(data_config.text_json)
    n = len(test["nframes"])
    print(f"{n} test motions from {data_config.test_data_path}")

    # Object point clouds, as in lib/datasets/*.py (Motion*.__getitem__).
    obj_info = {}
    for name in sorted(set(test["object_name"].tolist())):
        out = object_model(name)
        obj_pc, obj_pc_normal = out[1], out[2]
        normalized_obj_pc, obj_cent, obj_scale = pc_normalize(obj_pc, return_params=True)
        obj_info[name] = {
            "obj_pc": obj_pc, "obj_pc_normal": obj_pc_normal,
            "normalized_obj_pc": normalized_obj_pc, "obj_cent": obj_cent, "obj_scale": obj_scale,
            "obj_pc_top_idx": out[4] if dataset_name == "arctic" else None,
        }
    stack = lambda key, idx: torch.as_tensor(
        np.stack([obj_info[test["object_name"][i]][key] for i in idx]), dtype=torch.float32, device=device)

    os.makedirs(gen_cfg.save_dir, exist_ok=True)
    weights = {k: config[k].weight_path for k in ["texthom", "refiner", "seq_cvae", "contact", "pointfeat"]}
    for r in range(gen_cfg.start_repeat, gen_cfg.start_repeat + gen_cfg.repeats):
        start_time = time.time()
        seed = gen_cfg.seed + r
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        texts = np.array([rng.choice(text_descriptions[k]) for k in test["text_key"]])
        out = {k: np.zeros((n, max_nframes, hand_nfeats), dtype=np.float32)
               for k in ["coarse_lhand", "coarse_rhand", "refined_lhand", "refined_rhand"]}
        out["obj"] = np.zeros((n, max_nframes, obj_nfeats), dtype=np.float32)
        durations = np.zeros(n, dtype=np.int64)
        n_clamped = 0
        for s in range(0, n, gen_cfg.batch_size):
            idx = np.arange(s, min(s + gen_cfg.batch_size, n))
            is_lhand, is_rhand = test["is_lhand"][idx], test["is_rhand"][idx]
            enc_text = encoded_text(clip_model, texts[idx].tolist())
            normalized_obj_pc = stack("normalized_obj_pc", idx)
            obj_pc, obj_pc_normal = stack("obj_pc", idx), stack("obj_pc_normal", idx)
            obj_cent, obj_scale = stack("obj_cent", idx), stack("obj_scale", idx)
            obj_pc_top_idx = None
            if dataset_name == "arctic":
                obj_pc_top_idx = stack("obj_pc_top_idx", idx).long()
            npts = normalized_obj_pc.shape[1]
            obj_feat = pointnet(normalized_obj_pc)

            if gen_cfg.use_gt_length:
                duration = torch.as_tensor(test["nframes"][idx], device=device)
            else:
                duration = (seq_cvae.decode(enc_text) * 150).long().view(-1)
            n_clamped += int(((duration < 2) | (duration > max_nframes)).sum())
            duration = duration.clamp(2, max_nframes)
            valid_mask_lhand, valid_mask_rhand, valid_mask_obj = get_valid_mask_bunch(
                is_lhand, is_rhand, max_nframes, duration)

            obj_feat_final, est_contact_map = proc_obj_feat_final(
                contact_estimator, obj_scale, obj_cent, obj_feat, enc_text, npts,
                config.texthom.use_obj_scale_centroid, config.contact.use_scale,
                config.texthom.use_contact_feat,
            )
            coarse_lhand, coarse_rhand, coarse_obj = diffusion.sampling(
                texthom, obj_feat_final, enc_text, max_nframes, hand_nfeats, obj_nfeats,
                valid_mask_lhand, valid_mask_rhand, valid_mask_obj, device=device,
            )
            if est_contact_map is None:
                condition = proc_cond_contact_estimator(
                    obj_scale, obj_feat, enc_text, npts, config.contact.use_scale)
                est_contact_map = (contact_estimator.decode(condition)[..., 0] > 0.5).long()
            input_lhand, input_rhand, refined_obj = proc_refiner_input(
                coarse_lhand, coarse_rhand, coarse_obj, lhand_layer, rhand_layer,
                obj_pc, obj_pc_normal, valid_mask_lhand, valid_mask_rhand, valid_mask_obj,
                est_contact_map, dataset_name, obj_pc_top_idx=obj_pc_top_idx,
            )
            refined_lhand, refined_rhand = refiner(
                input_lhand, input_rhand,
                valid_mask_lhand=valid_mask_lhand, valid_mask_rhand=valid_mask_rhand,
            )
            # Keep only the generated frames of the interacting hands (the rest is masked noise).
            for key, x, mask in [
                ("coarse_lhand", coarse_lhand, valid_mask_lhand), ("coarse_rhand", coarse_rhand, valid_mask_rhand),
                ("refined_lhand", refined_lhand, valid_mask_lhand), ("refined_rhand", refined_rhand, valid_mask_rhand),
                ("obj", refined_obj, valid_mask_obj),
            ]:
                out[key][idx] = (x * mask[..., None]).cpu().numpy()
            durations[idx] = duration.cpu().numpy()
            print(f"repeat {r} | {idx[-1] + 1}/{n} motions | {time.time() - start_time:.0f}s", flush=True)

        save_path = osp.join(gen_cfg.save_dir, f"repeat_{r:02d}.npz")
        np.savez(
            save_path, **out, nframes=durations, text=texts,
            text_key=test["text_key"], object_name=test["object_name"],
            is_lhand=test["is_lhand"], is_rhand=test["is_rhand"],
            info=json.dumps({"seed": seed, "use_gt_length": gen_cfg.use_gt_length,
                             "test_data_path": data_config.test_data_path, "weights": weights}),
        )
        print(f"saved {save_path} ({time.time() - start_time:.0f}s, {n_clamped} lengths clamped to [2, {max_nframes}])")


if __name__ == "__main__":
    main()
