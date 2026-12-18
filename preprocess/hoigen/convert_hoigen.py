"""hoi_gen MANO motions -> Text2HOI's ARCTIC data format (data/hoigen).

Run from the repo root in the `text2hoi` env, on one GPU (as preprocessing_arctic.py):

    CUDA_VISIBLE_DEVICES=3 python preprocess/hoigen/convert_hoigen.py --workers 32

Which clips: the 1,457 hoi_gen clips BimArt's converter exported (BIMART_RAW below,
preprocess/hoigen/export.py there): exactly one moving object joint, revolute or continuous. That is the object
Text2HOI's ARCTIC code knows: a two-part template whose top part turns about the template's z axis through its
origin (lib/utils/data.process_obj_result), posed by [translation, rot6d, angle] per frame.

What is reused from BimArt's export (verified, see its README): the template frame ("gravity" rule: origin on the
hinge, z along it, a positive angle opens horizontal hinges, y = world up / x = toward the person) and the
template points (4,000 surface samples, part 0 = moving, with a mesh on them), and the world frame (hoi_gen's y-up
world turned +90 deg about x into ARCTIC's: z up, person facing -y). BimArt's export keeps only the hold span of a
clip; Text2HOI's "grasp" rows need the reach before it, so the full 360 frames are rebuilt here from hoi_gen's
MANO file with BimArt's formulas, and checked against BimArt's export on every frame it kept.

Per clip:
  * object state: R = R_base A-rotated @ template axes, t = R_base hinge + t_base, angle = sigma (q - q_ref),
    shifted by a multiple of 2 pi (same posed object) so the clip's angles are centred near 0 like ARCTIC's.
  * hands: MANO, betas 0, root rotation/translation rotated about the root joint (BimArt's rotate_mano), hand pose
    relative to MANO's mean (Text2HOI's ARCTIC layer has flat_hand_mean=False; hoi_gen stores it absolute).
  * rows: hoigen_segments.clip_events (phase runs -> grasp / open / close / ... / lift / place, ARCTIC-style hand
    variants; open vs close from the phase note, else from the template's geometry), then Text2HOI's own feature code on each row (transform_hand_to_xdata, transform_obj_to_xdata,
    get_contact_info_arctic on the 1,024 object points posed by process_obj_result). A row is dropped when one of
    its hands never comes within Text2HOI's 2 cm of the object (ARCTIC's preprocessing asserts this instead).
  * object points: 1,024 farthest points of the template points (Text2HOI's farthest_point_sample, as
    preprocessing_object does on ARCTIC's mesh vertices), the moving part = top.
  * world placement: one translation for all hoi_gen data, so that the mean object position at the start of a row
    equals ARCTIC's training mean (hoi_gen's table sits ~0.4 m farther from the origin than ARCTIC's).

Outputs (data/hoigen): data.npz (the keys of data/arctic/data.npz, plus text_object, subject, source, seq_name,
frame_start), obj.pkl (data/arctic/obj.pkl's format), text.json, text_count.json, text_length.json,
balance_weights.pkl, rows.jsonl, skipped.jsonl, clips.jsonl, info.json, object_vtemplates/<key>/{mesh.obj (mm),
parts.json} (ARCTIC's layout).
"""
import os
import os.path as osp
import sys

ROOT = osp.dirname(osp.dirname(osp.dirname(osp.abspath(__file__))))
HERE = osp.dirname(osp.abspath(__file__))
sys.path[:0] = [ROOT, HERE]
os.chdir(ROOT)

import argparse
import json
import pickle
import time
import xml.etree.ElementTree as ET
from collections import Counter
from multiprocessing import Pool

import numpy as np
import trimesh
import yaml
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

import hoigen_segments as hs

# BimArt's 2026-12-06 gravity export, which data/hoigen was built from (BimArt renamed it when it re-exported
# data/hoigen_raw on 2026-12-12 with a new opening-direction rule; data built from that one was tried and dropped,
# see README.md)
BIMART_RAW = "/data/lishiqi/BimArt/data/hoigen_raw_gravity_before_20261211"
CATALOG = "/data/lishiqi/art/hoi_gen/_DATA/catalog.jsonl"
ARCTIC_TRAIN = "data/arctic/split/data_train.npz"
A_WORLD = R.from_euler("x", 90, degrees=True).as_matrix()  # BimArt export.WORLDS["arctic"]
NUM_POINTS = 1024
MAX_NFRAMES = 150       # Text2HOI's window; arrays are padded to at least this many frames
STATE_TOL = 1e-5        # agreement with BimArt's export on its frames (rad, m)
POSE_TOL = 1e-4         # posed points / MANO vertices vs BimArt's independent reconstruction (m)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bimart_raw", default=BIMART_RAW)
    p.add_argument("--catalog", default=CATALOG)
    p.add_argument("--arctic_train", default=ARCTIC_TRAIN, help="ARCTIC training rows, for the world placement")
    p.add_argument("--out_dir", default="data/hoigen")
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--limit", type=int, default=0, help="first N clips only (testing)")
    return p.parse_args()


# ------------------------------------------------------------------ CPU part, per clip (worker processes)
_MANO_NP = {}


def init_worker(mano_np):
    _MANO_NP.update(mano_np)


def rotate_mano(A, global_orient, transl, j0):
    """BimArt export.rotate_mano: the same hand after the world rotation A about the origin (v = R (u - J0) + J0 + t)."""
    rot = R.from_matrix(A @ R.from_rotvec(global_orient).as_matrix()).as_rotvec()
    return rot, (j0 + transl) @ A.T - j0


def template_normals(verts, faces):
    """Vertex normals of the template mesh; vertices without faces take their nearest neighbour's."""
    mesh = trimesh.Trimesh(verts, faces, process=False)
    n = np.asarray(mesh.vertex_normals, np.float64).copy()
    ok = np.linalg.norm(n, axis=1) > 0.5
    if not ok.all():
        _, j = cKDTree(verts[ok]).query(verts[~ok])
        n[~ok] = n[ok][j]
    return n


def revolute_limits(urdf, joint):
    """(lower, upper) of a revolute joint in the URDF, or None."""
    for j in ET.parse(urdf).getroot().iter("joint"):
        if j.get("name") == joint:
            lim = j.find("limit")
            if j.get("type") == "revolute" and lim is not None and lim.get("lower") is not None:
                return float(lim.get("lower")), float(lim.get("upper"))
    return None


def process_clip(args):
    c, cat_row, bimart_raw = args
    t0 = time.time()
    meta = {"seq": c["seq"], "key": c["key"], "folder": c["folder"], "subject": c["subject"],
            "object": cat_row["object_name"].lower(), "interaction": cat_row["primary_interaction"],
            "joint": c["joint"], "joint_type": c["joint_type"]}
    z = np.load(c["source_npz"], allow_pickle=True)
    tdir = osp.join(bimart_raw, "meta", "object_vtemplates", c["key"])
    with open(osp.join(tdir, "info.json")) as f:
        info = json.load(f)
    tmpl = np.load(osp.join(tdir, "template.npz"))
    frame = info["clip"]["template_frame"]
    sigma, q_ref = float(frame["sigma"]), float(info["clip"]["q_ref"])
    names = [str(n) for n in z["object_joint_names"]]
    q = z["object_qpos"][:, names.index(c["joint"])].astype(np.float64)

    # object state in ARCTIC's world, all frames (BimArt export.export_clip)
    base = z["object_base_pose"].astype(np.float64)
    R_WB = A_WORLD @ base[:, :3, :3]
    t_WB = base[:, :3, 3] @ A_WORLD.T
    RM = np.array(info["template_axes_base"], np.float64)
    p = np.array(info["hinge_point_base"], np.float64)
    Rg = R_WB @ RM
    tg = R_WB @ p + t_WB
    angle = sigma * (q - q_ref)

    # check against BimArt's export on its frames [lo, hi]
    lo, hi = info["clip"]["frame_lo"], info["clip"]["frame_hi"]
    stem = osp.join(bimart_raw, "raw_seqs", c["subject"], c["seq"])
    bo = np.load(stem + ".object.npy").astype(np.float64)
    sl = slice(lo, hi + 1)
    err = {"angle": np.abs(bo[:, 0] - angle[sl]).max(),
           "rot": np.abs(R.from_rotvec(bo[:, 1:4]).as_matrix() - Rg[sl]).max(),
           "trans": np.abs(bo[:, 4:7] / 1000 - tg[sl]).max()}

    # angle shift by 2 pi k: the template turned by 2 pi k is the same object
    k = int(np.round((angle.min() + angle.max()) / 2 / (2 * np.pi)))
    angle_w = angle - 2 * np.pi * k

    # hands
    bm = np.load(stem + ".mano.npy", allow_pickle=True).item()
    mano = {}
    for side in ("left", "right"):
        j0, hands_mean = _MANO_NP[side]
        rot, trans = rotate_mano(A_WORLD, z[side + "_global_orient"].astype(np.float64),
                                 z[side + "_transl"].astype(np.float64), j0)
        pose = z[side + "_hand_pose"].astype(np.float64) - hands_mean
        mano[side] = {"rot": rot, "pose": pose, "trans": trans}
        err[side + "_rot"] = np.abs(R.from_rotvec(bm[side]["rot"]).as_matrix() - R.from_rotvec(rot[sl]).as_matrix()).max()
        err[side + "_pose"] = np.abs(bm[side]["pose"] - pose[sl]).max()
        err[side + "_trans"] = np.abs(bm[side]["trans"] - trans[sl]).max()
    err = {k_: float(v) for k_, v in err.items()}

    # template, its normals, and the part gap for the open/close direction
    verts, faces, parts = tmpl["verts"].astype(np.float64), tmpl["faces"].astype(np.int64), tmpl["parts"].astype(np.int64)
    normals = template_normals(verts, faces)
    top_pts = verts[parts == 0]
    static_tree = cKDTree(verts[parts == 1])

    def gap_fn(qq):
        a = sigma * (qq - q_ref)
        return float(static_tree.query(top_pts @ R.from_rotvec((0, 0, -a)).as_matrix().T)[0].mean())

    spec_path = osp.join(osp.dirname(str(z["source_motion"])), "spec.yaml")
    spec_phases = None
    if osp.exists(spec_path):
        with open(spec_path) as f:
            spec_phases = yaml.safe_load(f).get("phases")
    limits = revolute_limits(info["urdf"], c["joint"])  # None for continuous joints: the clip's own range
    q_closed = hs.closed_pose(gap_fn, *(limits or (q.min(), q.max())))
    rows, skipped = hs.clip_events(z["phase"], z["hand_state"], q, tg, cat_row["primary_interaction"],
                                   c["joint"], spec_phases, int(z["fps"]), gap_fn, q_closed)
    meta.update(angle_shift_2pi=k, q_closed=q_closed, joint_limits=limits, check_err=err,
                spec=osp.exists(spec_path), cpu_s=round(time.time() - t0, 2))
    check = dict(np.load(stem + ".check.npz"))
    check["frames"] = check["frames"] + lo
    return {"meta": meta, "rows": rows, "skipped": skipped, "Rg": Rg, "tg": tg, "angle": angle_w, "mano": mano,
            "verts": verts, "faces": faces, "parts": parts, "normals": normals, "check": check}


# ------------------------------------------------------------------ GPU part (main process), Text2HOI's own code
def main():
    args = parse_args()
    import torch
    from lib.models.mano import build_mano_aa
    from lib.utils.data import process_obj_result
    from lib.utils.frame import align_frame
    from lib.utils.rot import axis_angle_to_rotmat
    from lib.utils.proc import (proc_numpy, proc_torch_cuda, transform_hand_to_xdata, transform_xdata_to_joints,
                                transform_obj_to_xdata, farthest_point_sample)
    from lib.utils.proc_arctic import process_hand_keypoints, get_contact_info_arctic

    layers = {"left": build_mano_aa(is_rhand=False, flat_hand=False),
              "right": build_mano_aa(is_rhand=True, flat_hand=False)}
    mano_np = {}  # root joint at betas 0 and the mean hand pose, for the CPU workers
    for side, layer in layers.items():
        j0 = proc_numpy(layer.J_regressor[0] @ layer.v_template).astype(np.float64)
        mano_np[side] = (j0, proc_numpy(layer.hand_mean).astype(np.float64))

    clips = [json.loads(l) for l in open(osp.join(args.bimart_raw, "clips.jsonl"))]
    if args.limit:
        clips = clips[:args.limit]
    catalog = {}
    for l in open(args.catalog):
        r = json.loads(l)
        catalog[r["uid"]] = r
    jobs = [(c, catalog[c["folder"].replace("__", "/", 1)], args.bimart_raw) for c in clips]

    out_dir = args.out_dir
    os.makedirs(osp.join(out_dir, "object_vtemplates"), exist_ok=True)
    total = {k: [] for k in ("x_lhand", "x_rhand", "j_lhand", "j_rhand", "x_obj", "x_obj_angle",
                             "lhand_beta", "rhand_beta", "lhand_org", "rhand_org")}
    lists = {k: [] for k in ("lcf_idx", "lcov_idx", "lchj_idx", "ldist_value", "rcf_idx", "rcov_idx", "rchj_idx",
                             "rdist_value", "is_lhand", "is_rhand", "object_name", "action_name", "nframes",
                             "text_object", "subject", "seq_name", "frame_start")}
    obj = {"object_name": [], "obj_pcs": {}, "obj_pc_normals": {}, "obj_pc_top": {}, "point_sets": {}, "obj_path": {}}
    row_meta, skipped_all, clip_rows, worst = [], [], [], Counter()
    t_start = time.time()

    def to_np(x):
        return proc_numpy(x).astype(np.float32)

    with Pool(args.workers, initializer=init_worker, initargs=(mano_np,)) as pool:  # forked before CUDA starts
        layers = {s: l.cuda() for s, l in layers.items()}
        for ci, res in enumerate(pool.imap(process_clip, jobs, chunksize=2)):
            m = res["meta"]
            key = m["key"]
            for k_, v in m["check_err"].items():
                worst[k_] = max(worst[k_], v)
            if max(m["check_err"].values()) > STATE_TOL:
                raise RuntimeError(f"{m['seq']}: differs from BimArt's export {m['check_err']}")

            # object points (Text2HOI's FPS on the template points), as preprocessing_object
            verts_t = proc_torch_cuda(res["verts"]).unsqueeze(0)
            point_set = proc_numpy(farthest_point_sample(verts_t, NUM_POINTS)[0])
            pc = res["verts"][point_set].astype(np.float32)
            top = (1 - res["parts"][point_set]).astype(np.int64)  # 1 = moving (top) part, as ARCTIC's obj.pkl
            obj["object_name"].append(key)
            obj["obj_pcs"][key] = pc
            obj["obj_pc_normals"][key] = res["normals"][point_set].astype(np.float32)
            obj["obj_pc_top"][key] = top
            obj["point_sets"][key] = point_set
            obj["obj_path"][key] = f"{key}/mesh.obj"
            vt_dir = osp.join(out_dir, "object_vtemplates", key)
            os.makedirs(vt_dir, exist_ok=True)
            trimesh.Trimesh(res["verts"] * 1000, res["faces"], process=False).export(osp.join(vt_dir, "mesh.obj"))
            with open(osp.join(vt_dir, "parts.json"), "w") as f:
                json.dump(res["parts"].tolist(), f)  # ARCTIC's convention: 0 = top (moving), 1 = bottom

            pc_t, top_t = proc_torch_cuda(pc), torch.LongTensor(top).cuda()
            Rg, tg, angle = res["Rg"], res["tg"], res["angle"]
            ext = np.concatenate([Rg, tg[:, :, None]], 2)  # [T, 3, 4]
            hp = {s: np.concatenate([res["mano"][s]["rot"], res["mano"][s]["pose"]], 1) for s in ("left", "right")}
            tr = {s: res["mano"][s]["trans"] for s in ("left", "right")}

            # checks: Text2HOI's posing / MANO layer vs BimArt's independent reconstruction (hoi_gen link poses,
            # hoi_gen's MANO rotated as a point set), at 3 frames
            chk = res["check"]
            f = chk["frames"]
            # 4 frames, not 3: lib/utils/rot.rot6d_to_rotmat calls torch.cross without dim, which crosses along
            # the batch axis when the batch has exactly 3 rows
            f4 = np.concatenate([f, f[:1]])
            x_obj_c = proc_torch_cuda(np.concatenate([transform_obj_to_xdata(ext[f4]), angle[f4, None]], 1))
            posed = to_np(process_obj_result(pc_t, x_obj_c, "arctic", top_t))[:len(f)]
            m["check_err"]["points_vs_bimart"] = float(np.abs(posed - chk["obj_points_world"][:, point_set]).max())
            for s in ("left", "right"):
                hpt = proc_torch_cuda(hp[s][f])
                v = layers[s](torch.zeros(len(f), 10).cuda(), hpt[:, :3], hpt[:, 3:]).vertices
                v = to_np(v + proc_torch_cuda(tr[s][f]).unsqueeze(1))
                m["check_err"][s + "_verts_vs_bimart"] = float(np.abs(v - chk[s + "_verts"]).max())
            for k_ in ("points_vs_bimart", "left_verts_vs_bimart", "right_verts_vs_bimart"):
                worst[k_] = max(worst[k_], m["check_err"][k_])
                if m["check_err"][k_] > POSE_TOL:
                    raise RuntimeError(f"{m['seq']}: {k_} {m['check_err'][k_]:.2e} m")

            # rows: Text2HOI features once per event, then the hand variants
            events = {}
            for r in res["rows"]:
                events.setdefault((r["start"], r["end"]), []).append(r)
            n_kept = 0
            for (s, e), rs in events.items():
                lp, rp = hp["left"][s:e], hp["right"][s:e]
                lt, rt = tr["left"][s:e], tr["right"][s:e]
                beta = np.zeros((e - s, 10))
                x_obj = transform_obj_to_xdata(ext[s:e])
                x_obj10 = proc_torch_cuda(np.concatenate([x_obj, angle[s:e, None]], 1))
                obj_pc_tf = process_obj_result(pc_t, x_obj10, "arctic", top_t)  # [T, 1024, 3]
                (lcf, lcov, lchj, ldv, rcf, rcov, rchj, rdv, has_l, has_r) = get_contact_info_arctic(
                    lp, beta, lt, rp, beta, rt, obj_pc_tf, layers["left"], layers["right"])
                feats = None
                for r in rs:
                    if (r["is_lhand"] and not has_l) or (r["is_rhand"] and not has_r):
                        skipped_all.append(dict(r, seq=m["seq"], reason="a hand of the row never comes within 2 cm"))
                        continue
                    if feats is None:
                        x_l = transform_hand_to_xdata(lt, lp)
                        x_r = transform_hand_to_xdata(rt, rp)
                        feats = {
                            "x_lhand": x_l, "x_rhand": x_r,
                            "j_lhand": transform_xdata_to_joints(x_l, layers["left"]),
                            "j_rhand": transform_xdata_to_joints(x_r, layers["right"]),
                            "x_obj": x_obj, "x_obj_angle": angle[s:e, None].astype(np.float32),
                            "lhand_beta": beta.astype(np.float32), "rhand_beta": beta.astype(np.float32),
                            "lhand_org": to_np(process_hand_keypoints(lp, beta, lt, layers["left"])[:, 0]),
                            "rhand_org": to_np(process_hand_keypoints(rp, beta, rt, layers["right"])[:, 0]),
                        }
                    for k_, v in feats.items():
                        total[k_].append(np.array(v, np.float32))  # a copy per row (offset added in place)
                    for k_, v in (("lcf_idx", lcf), ("lcov_idx", lcov), ("lchj_idx", lchj), ("ldist_value", ldv),
                                  ("rcf_idx", rcf), ("rcov_idx", rcov), ("rchj_idx", rchj), ("rdist_value", rdv)):
                        lists[k_].append(v)
                    text_key = hs.text_key(r["verb"], m["object"], r["is_lhand"], r["is_rhand"])
                    for k_, v in (("is_lhand", r["is_lhand"]), ("is_rhand", r["is_rhand"]), ("object_name", key),
                                  ("action_name", r["verb"]), ("nframes", e - s), ("text_object", m["object"]),
                                  ("subject", m["subject"]), ("seq_name", m["seq"]), ("frame_start", s)):
                        lists[k_].append(v)
                    row_meta.append({"row": len(row_meta), "seq": m["seq"], "key": key, "start": s, "end": e,
                                     "phase": r["phase"], "acting": r["acting"], "verb": r["verb"], "rule": r["rule"],
                                     "is_lhand": r["is_lhand"], "is_rhand": r["is_rhand"], "text": text_key,
                                     "object": m["object"], "note": r["note"]})
                    n_kept += 1
            skipped_all += [dict(sk, seq=m["seq"]) for sk in res["skipped"]]
            m["rows"] = n_kept
            clip_rows.append(m)
            if (ci + 1) % 100 == 0 or ci + 1 == len(jobs):
                print(f"{ci + 1}/{len(jobs)} clips, {len(row_meta)} rows, {time.time() - t_start:.0f} s", flush=True)

    # world placement: one translation, mean object start = ARCTIC's training mean
    with np.load(args.arctic_train, allow_pickle=True) as d:
        arctic_mean = d["x_obj"][:, 0, :3].astype(np.float64).mean(0)
    hoigen_mean = np.mean([x[0, :3] for x in total["x_obj"]], 0)
    offset = (arctic_mean - hoigen_mean).astype(np.float32)
    for k_ in ("x_lhand", "x_rhand", "x_obj"):
        for x in total[k_]:
            x[:, :3] += offset
    for k_ in ("j_lhand", "j_rhand"):
        for x in total[k_]:
            x += offset
    for k_ in ("lhand_org", "rhand_org"):
        for x in total[k_]:
            x += offset

    # pad to at least Text2HOI's window (MotionARCTIC slices max_nframes frames from each row)
    n = len(row_meta)
    for k_ in total:
        total[k_].append(np.zeros((MAX_NFRAMES,) + total[k_][0].shape[1:], np.float32))
    final = align_frame(total)
    final = {k_: v[:n] for k_, v in final.items()}
    for k_ in ("lcf_idx", "lcov_idx", "lchj_idx", "ldist_value", "rcf_idx", "rcov_idx", "rchj_idx", "rdist_value"):
        arr = np.empty(n, dtype=object)
        for i, v in enumerate(lists[k_]):
            arr[i] = proc_numpy(v)
        final[k_] = arr
    final["is_lhand"] = np.array(lists["is_lhand"], np.int64)
    final["is_rhand"] = np.array(lists["is_rhand"], np.int64)
    final["nframes"] = np.array(lists["nframes"], np.int64)
    final["frame_start"] = np.array(lists["frame_start"], np.int64)
    for k_ in ("object_name", "action_name", "text_object", "subject", "seq_name"):
        final[k_] = np.array(lists[k_])
    final["source"] = np.array(["hoigen"] * n)
    np.savez(osp.join(out_dir, "data.npz"), **final)
    with open(osp.join(out_dir, "obj.pkl"), "wb") as f:
        pickle.dump(obj, f)

    # text files, Text2HOI's recipe (preprocessing_text / _balance_weights / _text2length)
    keys = [r["text"] for r in row_meta]
    text = {}
    for r in row_meta:
        if r["text"] not in text:
            text[r["text"]] = hs.text_descriptions(r["verb"], r["object"], r["is_lhand"], r["is_rhand"])
    count = dict(Counter(keys))
    length = {}
    for r in row_meta:
        length.setdefault(r["text"], []).append(min(r["end"] - r["start"], MAX_NFRAMES))
    with open(osp.join(out_dir, "text.json"), "w") as f:
        json.dump(text, f)
    with open(osp.join(out_dir, "text_count.json"), "w") as f:
        json.dump(count, f)
    with open(osp.join(out_dir, "text_length.json"), "w") as f:
        json.dump(length, f)
    with open(osp.join(out_dir, "balance_weights.pkl"), "wb") as f:
        pickle.dump([1 / count[k_] for k_ in keys], f)
    for name, items in (("rows.jsonl", row_meta), ("skipped.jsonl", skipped_all), ("clips.jsonl", clip_rows)):
        with open(osp.join(out_dir, name), "w") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
    summary = {
        "clips": len(clip_rows), "clips_with_rows": int(sum(1 for m in clip_rows if m["rows"])),
        "rows": n, "text_num": len(count), "max_nframes_stored": int(final["x_obj"].shape[1]),
        "verbs": dict(Counter(lists["action_name"]).most_common()),
        "hands": {"both": int(((final["is_lhand"] == 1) & (final["is_rhand"] == 1)).sum()),
                  "left": int(((final["is_lhand"] == 1) & (final["is_rhand"] == 0)).sum()),
                  "right": int(((final["is_lhand"] == 0) & (final["is_rhand"] == 1)).sum())},
        "direction_rule": dict(Counter(r["rule"] for r in row_meta)),
        "skipped": dict(Counter(s_["reason"] for s_ in skipped_all)),
        "nframes_percentiles_0_10_50_90_100": np.percentile(final["nframes"], [0, 10, 50, 90, 100]).tolist(),
        "world_offset_m": offset.tolist(), "arctic_train_mean_obj_start": arctic_mean.tolist(),
        "hoigen_mean_obj_start_before_offset": hoigen_mean.tolist(),
        "angle_shifted_clips": int(sum(1 for m in clip_rows if m["angle_shift_2pi"])),
        "worst_check_err": dict(worst), "source": args.bimart_raw, "seconds": round(time.time() - t_start, 1),
    }
    with open(osp.join(out_dir, "info.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
