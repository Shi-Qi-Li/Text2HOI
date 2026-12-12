"""Hand-object physical plausibility metrics used by JointHOI (ECCV 2026).

* IV, interpenetration volume (cm^3), and ID, interpenetration depth (cm), follow LatentHOI
  (projects/mdm_hand/engine/evaluation/metrics/metrics.py in jojo23333/LatetHOI), which in turn
  follows GraspTTA. Per frame and per hand:
    - a hand vertex penetrates if it is inside the object mesh;
    - frames without a penetrating vertex count as volume 0 and depth 0;
    - depth = largest distance from a penetrating hand vertex to the object surface;
    - volume = (number of object surface voxels, pitch 5 mm, whose centre is inside the hand
      mesh) * pitch^3.
  IV and ID are the per-frame means, averaged over all (sequence, active hand) pairs.
* CR, contact ratio (%), follows BimArt (quant_eval/bimart_metrics.py, ContactPercentageMetric):
  among frames t where the object moves (max vertex displacement to frame t+1 > 1e-5 m), the
  share of frames where some vertex of an active hand is inside the object or within 5 mm of
  its surface. Frames are pooled over all sequences.

Differences from those implementations (all on the GPU, so every frame can be evaluated):
* Inside tests use the generalized winding number instead of single-ray parity: 4 of the 11
  ARCTIC object meshes are not watertight, which makes parity unreliable.
* The MANO mesh is closed at the wrist (16 boundary edges) before testing points against it.
* The surface voxels of the posed object are computed like trimesh's voxelize_subdivide (used by
  LatentHOI): subdivide the mesh until every edge is shorter than pitch / 2, round the vertices to
  the world voxel grid, keep the unique cells. The subdivision is done once on the canonical mesh;
  each subdivided vertex is stored as barycentric weights on its source face and posed from the
  posed object vertices, which gives the same points as subdividing the posed mesh. Only the few
  ARCTIC faces spanning the two parts, which articulation stretches, are not subdivided further.
"""
import json
import math
import os.path as osp

import numpy as np
import torch
import trimesh
from pytorch3d.loss.point_mesh_distance import point_face_distance

from lib.utils.data import process_hand_result, process_obj_result

# pytorch3d's point-triangle kernel uses absolute epsilons (and a 5e-3 minimum triangle area) that
# break for millimetre-sized triangles expressed in metres: a point 3 mm from a vertex can come out
# at distance 0. Run it in millimetres instead.
_DIST_SCALE = 1000.0
_MIN_TRIANGLE_AREA = 1e-6  # mm^2


def winding_numbers(points, tris, max_pairs=1 << 24):
    """Generalized winding number of each point w.r.t. a triangle soup.

    points: [B, P, 3], tris: [B, F, 3, 3] -> [B, P]. |w| ~ 1 inside a closed surface, ~ 0 outside.
    """
    B, P, _ = points.shape
    if B > 1 and B * P > max_pairs:
        half = B // 2
        return torch.cat([
            winding_numbers(points[:half], tris[:half], max_pairs),
            winding_numbers(points[half:], tris[half:], max_pairs),
        ])
    F = tris.shape[1]
    chunk = max(1, max_pairs // (B * P))
    w = points.new_zeros(B, P)
    for s in range(0, F, chunk):
        rel = tris[:, None, s:s + chunk] - points[:, :, None, None]  # [B, P, f, 3, 3]
        a, b, c = rel.unbind(-2)
        la, lb, lc = a.norm(dim=-1), b.norm(dim=-1), c.norm(dim=-1)
        det = (a * torch.cross(b, c, dim=-1)).sum(-1)
        den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
        w += torch.atan2(det, den).sum(-1)  # solid angle / 2
    return w / (2 * math.pi)


def points_inside(points, tris, max_pairs=1 << 24):
    return winding_numbers(points, tris, max_pairs).abs() > 0.5


def point_to_surface_distance(points, tris):
    """Unsigned distance from each point to the closest triangle (exact). [B,P,3], [B,F,3,3] -> [B,P]."""
    B, P, _ = points.shape
    F = tris.shape[1]
    device = points.device
    points_first_idx = torch.arange(B, device=device) * P
    tris_first_idx = torch.arange(B, device=device) * F
    sq = point_face_distance(
        (points.reshape(-1, 3) * _DIST_SCALE).contiguous(), points_first_idx,
        (tris.reshape(-1, 3, 3) * _DIST_SCALE).contiguous(), tris_first_idx,
        P, _MIN_TRIANGLE_AREA,
    )
    return sq.clamp(min=0).sqrt().reshape(B, P) / _DIST_SCALE


def close_mano_faces(faces):
    """Close the wrist hole of MANO with a fan around a new vertex (index = number of vertices).

    Returns the closed faces and the boundary-loop vertex ids (the fan centre is their mean).
    """
    faces = np.asarray(faces, dtype=np.int64)
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edge_set = set(map(tuple, edges.tolist()))
    boundary = np.array([e for e in edges.tolist() if (e[1], e[0]) not in edge_set])
    center = faces.max() + 1
    fan = np.stack([boundary[:, 1], boundary[:, 0], np.full(len(boundary), center)], axis=1)
    loop_ids = np.unique(boundary)
    return np.concatenate([faces, fan]), loop_ids


def load_object_mesh(data_config, object_model, object_name):
    """Canonical object mesh in metres, with the articulated-part mask for ARCTIC.

    Uses the same files and conventions as lib/utils/demo_utils.get_object_hand_info.
    """
    obj_root = data_config.obj_root
    if data_config.name == "arctic":
        obj_file = osp.join(obj_root, object_name, "mesh.obj")
    elif data_config.name == "grab":
        obj_file = osp.join(obj_root, f"{object_name}.ply")
    else:  # h2o: the mesh the object point cloud in obj.pkl was sampled from
        obj_file = object_model.obj_path[object_name]
        if not osp.exists(obj_file):
            obj_file = osp.join(obj_root, obj_file)
    mesh = trimesh.load(obj_file, process=False, maintain_order=True)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    top_idx = None
    if data_config.name == "arctic":
        verts = verts / 1000  # mm -> m
        with open(osp.join(obj_root, object_name, "parts.json"), "r") as f:
            top_idx = 1 - np.array(json.load(f))  # 1 = articulated (top) part
    return verts, np.asarray(mesh.faces, dtype=np.int64), top_idx


class PhysicsEvaluator:
    def __init__(
        self, data_config, object_model, lhand_layer, rhand_layer,
        voxel_pitch=0.005, contact_thresh=0.005, move_thresh=1e-5, device="cuda",
    ):
        self.data_config = data_config
        self.dataset_name = data_config.name
        self.object_model = object_model
        self.layers = {"left": lhand_layer, "right": rhand_layer}
        self.voxel_pitch = voxel_pitch
        self.contact_thresh = contact_thresh
        self.move_thresh = move_thresh
        self.device = device
        self.hand_faces = {}
        for side, layer in self.layers.items():
            faces, loop_ids = close_mano_faces(layer.faces)
            self.hand_faces[side] = (
                torch.as_tensor(faces, device=device),
                torch.as_tensor(loop_ids, device=device),
            )
        self.objects = {}

    def get_object(self, object_name):
        if object_name not in self.objects:
            verts, faces, top_idx = load_object_mesh(self.data_config, self.object_model, object_name)
            # Dense surface points for voxelization (trimesh voxelize_subdivide, edge_factor 2), as
            # barycentric weights on the original faces so they can be posed like the vertices.
            surf, surf_faces, face_idx = trimesh.remesh.subdivide_to_size(
                verts, faces, max_edge=self.voxel_pitch / 2, max_iter=10, return_index=True)
            src_face = np.zeros(len(surf), dtype=np.int64)
            src_face[surf_faces.ravel()] = np.repeat(face_idx, 3)
            bary = trimesh.triangles.points_to_barycentric(verts[faces[src_face]], surf)
            bad = ~np.isfinite(bary).all(1)  # degenerate source faces
            bary[bad] = [1.0, 0.0, 0.0]
            to = lambda x, dtype=torch.float32: None if x is None else torch.as_tensor(x, dtype=dtype, device=self.device)
            self.objects[object_name] = {
                "verts": to(verts), "faces": to(faces, torch.long), "top_idx": to(top_idx, torch.long),
                "surf_vidx": to(faces[src_face], torch.long), "surf_bary": to(bary),
            }
        return self.objects[object_name]

    def voxel_volume(self, obj, obj_verts, hand_verts, hand_tris, frames, chunk=16):
        """Volume (m^3) of the posed object's surface voxels inside the closed hand mesh, for each frame."""
        pitch = self.voxel_pitch
        volume = {}
        for s in range(0, len(frames), chunk):
            fr = frames[s:s + chunk]
            surf = (obj_verts[fr][:, obj["surf_vidx"]] * obj["surf_bary"][None, :, :, None]).sum(2)  # [c, N, 3]
            for j, t in enumerate(fr):
                lo = hand_verts[t].amin(0) - pitch
                hi = hand_verts[t].amax(0) + pitch
                pts = surf[j][((surf[j] >= lo) & (surf[j] <= hi)).all(1)]
                if len(pts) == 0:
                    volume[t] = 0.0
                    continue
                centers = torch.unique(torch.round(pts / pitch), dim=0) * pitch
                volume[t] = points_inside(centers[None], hand_tris[t:t + 1]).sum().item() * pitch ** 3
        return volume

    def hand_mesh(self, side, x_hand):
        verts, _ = process_hand_result(self.layers[side], x_hand)  # [T, 778, 3]
        faces, loop_ids = self.hand_faces[side]
        center = verts[:, loop_ids].mean(1, keepdim=True)
        return verts, torch.cat([verts, center], dim=1)[:, faces]  # verts, closed triangles

    @torch.no_grad()
    def evaluate_sequence(self, object_name, x_obj, hands):
        """x_obj: [T, 9 or 10] object params; hands: {"left"/"right": [T, 99]} for the active hands.

        Returns per-hand per-frame volume (m^3) and depth (m), and the CR frame counts.
        """
        obj = self.get_object(object_name)
        x_obj = x_obj.to(self.device).float()
        T = x_obj.shape[0]
        obj_verts = process_obj_result(obj["verts"], x_obj, self.dataset_name, obj["top_idx"])
        obj_tris = obj_verts[:, obj["faces"]]  # [T, F, 3, 3]
        contact = torch.zeros(T, dtype=torch.bool, device=self.device)
        result = {}
        for side, x_hand in hands.items():
            hand_verts, hand_tris = self.hand_mesh(side, x_hand.to(self.device).float())
            inside = points_inside(hand_verts, obj_tris)
            dist = point_to_surface_distance(hand_verts, obj_tris)
            depth = torch.where(inside, dist, torch.zeros_like(dist)).amax(1)
            volume = np.zeros(T)
            pen_frames = torch.nonzero(inside.any(1)).flatten().tolist()  # volume stays 0 elsewhere
            for t, v in self.voxel_volume(obj, obj_verts, hand_verts, hand_tris, pen_frames).items():
                volume[t] = v
            contact |= (inside | (dist < self.contact_thresh)).any(1)
            result[side] = {"volume": volume, "depth": depth.cpu().numpy()}
        if T > 1:
            moving = (obj_verts[1:] - obj_verts[:-1]).abs().flatten(1).amax(1) > self.move_thresh
            cr_frames = int(moving.sum())
            cr_contact = int((moving & contact[:-1]).sum())
        else:
            cr_frames, cr_contact = 0, 0
        return {"hands": result, "cr_frames": cr_frames, "cr_contact": cr_contact}


def summarize_physics(seq_results):
    """IV (cm^3), ID (cm): mean over (sequence, active hand) of the per-frame mean. CR (%): pooled."""
    ivs, ids = [], []
    cr_frames = cr_contact = 0
    for res in seq_results:
        for hand in res["hands"].values():
            ivs.append(hand["volume"].mean())
            ids.append(hand["depth"].mean())
        cr_frames += res["cr_frames"]
        cr_contact += res["cr_contact"]
    return {
        "IV": float(np.mean(ivs)) * 1e6 if ivs else float("nan"),
        "ID": float(np.mean(ids)) * 100 if ids else float("nan"),
        "CR": 100.0 * cr_contact / cr_frames if cr_frames else float("nan"),
    }
