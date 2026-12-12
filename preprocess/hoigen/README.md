# hoi_gen data for Text2HOI (mixed with ARCTIC)

Converts hoi_gen's MANO motions into Text2HOI's ARCTIC data format and mixes them with ARCTIC's training split.
ARCTIC's own files, configs and the ARCTIC-only runs are untouched: the mixed data lives in new folders
(`data/hoigen`, `data/arctic_hoigen`), the mixed runs write to `outputs/arctic_hoigen_*/`, and ARCTIC's test split
(s10) stays the test set.

| File | What it does |
| --- | --- |
| `convert_hoigen.py` | hoi_gen clips -> rows in ARCTIC's format (`data/hoigen`), Text2HOI's own feature code, checked against BimArt's export |
| `hoigen_segments.py` | phase labels -> text-labelled rows (verbs, hands, the open/close direction), prompt sentences |
| `mix_arctic_hoigen.py` | ARCTIC training rows + hoi_gen rows -> `data/arctic_hoigen` (data, objects, prompts, sampling weights) |
| `check_arctic_hoigen.py` | checks through Text2HOI's dataset classes (see below) |
| `../../configs/dataset/arctic_hoigen.yaml`, `../../configs/config_arctic_hoigen.yaml` | the mixed dataset and run config |
| `../../scripts/train/train_arctic_hoigen.sh` | trains the four modules one after another |

One change outside these files: `lib/datasets/arctic.py` reads an optional `text_object` column (the object's name
in the prompt; hoi_gen rows' `object_name` is a point-cloud key such as `aoc-laptop-007`). ARCTIC's files have no
such column, so ARCTIC data loads exactly as before (checked item by item, below).

## Run

From the repo root, env `text2hoi`:

```bash
CUDA_VISIBLE_DEVICES=3 python preprocess/hoigen/convert_hoigen.py --workers 32   # ~6 min -> data/hoigen (5 GB)
python preprocess/hoigen/mix_arctic_hoigen.py                                   # ~3 min -> data/arctic_hoigen (9 GB)
CUDA_VISIBLE_DEVICES=3 python preprocess/hoigen/check_arctic_hoigen.py          # ALL CHECKS PASSED
CUDA_VISIBLE_DEVICES=3 setsid nohup bash scripts/train/train_arctic_hoigen.sh > /dev/null 2>&1 &
```

`mix_arctic_hoigen.py` prints `data_num` / `text_num`, which go into `configs/dataset/arctic_hoigen.yaml`
(Text2HOI computes its epochs from them).

## Which clips

The 1,457 clips BimArt's converter exported (`/data/lishiqi/BimArt/data/hoigen_raw`, see its
`preprocess/hoigen/README.md`): exactly one moving joint, revolute or continuous (aoc 782, articraft 415, artiverse
225, physag3d 35; 309 prismatic and 7 mimic clips are out). That is the object Text2HOI's ARCTIC code handles: a
two-part template whose top part turns about the template's z axis (`lib/utils/data.process_obj_result`), posed by
translation, rot6d and an angle per frame (`texthom.obj_nfeats=10`).

## How a clip is converted

* **Object frame, template, world**: BimArt's, reused as they are. Template frame "gravity" (origin on the hinge,
  z along it; horizontal hinges y = world up, vertical hinges x = toward the person), 4,000 surface samples with a
  mesh on them, part 0 = moving. hoi_gen's world (y up, person facing +z) turned +90 deg about x into ARCTIC's
  (z up, person facing -y). ARCTIC's own objects keep ARCTIC's frames (their turn about the hinge is
  object-specific; re-framing them, as BimArt's mixed run did, would change the ARCTIC rows).
* **All frames**: BimArt's export keeps only the hold span of a clip; "grasp" rows need the reach before it, so the
  full 360 frames are rebuilt from hoi_gen's MANO file with BimArt's formulas and compared with BimArt's export on
  every frame it kept (all 1,457 clips: angle 9e-7 rad, rotation 1.2e-7, translation 6e-8 m, MANO 1.3e-7), and
  Text2HOI's own posing / MANO layer against BimArt's independent reconstruction at 3 frames per clip (object
  points 2.1e-7 m, hand vertices 1.2e-7 m).
* **Angle**: `sigma (q - q_ref)` as BimArt; 12 clips whose angles sit far from 0 (multi-turn joints) are shifted by
  a multiple of 2 pi (the same posed object), so angles stay in a range like ARCTIC's.
* **Hands**: MANO, betas 0, root rotation and translation rotated about the root joint; hand pose relative to
  MANO's mean (Text2HOI's ARCTIC layer has `flat_hand_mean=False`).
* **Object points** (`obj.pkl`): 1,024 farthest points of the template points with Text2HOI's
  `farthest_point_sample`, as `preprocessing_object` does on ARCTIC's mesh vertices; top = moving part. The template
  mesh is also written in ARCTIC's layout (`object_vtemplates/<key>/mesh.obj` in mm, `parts.json`).
* **World placement**: one translation for all hoi_gen rows (0.079, 0.405, -0.035 m) so that their mean object
  position at a row's start equals ARCTIC's training mean (hoi_gen's table is ~0.4 m farther from the origin).
  Hand start positions then agree within ~4 cm (left hand 0.30 / 0.06 / 1.10 vs ARCTIC 0.27 / 0.10 / 1.07 m).
* **Features**: Text2HOI's own code on each row (`transform_hand_to_xdata`, `transform_xdata_to_joints`,
  `transform_obj_to_xdata`, `process_hand_keypoints`, `get_contact_info_arctic` on the 1,024 points posed by
  `process_obj_result`).

## Rows and prompts (phase-based)

ARCTIC's rows are its `description.txt` segments: short actions (20 frames at least, median 30) with a verb and the
hands, and the same frames listed under several hands ("40-59 grasp, both hands / left hand / right hand").
hoi_gen labels every frame with each hand's phase (`left:hold:l_base|right:articulate:r_arm:elbow_hinge`), so a row
is one phase event (`hoigen_segments.clip_events`):

| hoi_gen phase | verb |
| --- | --- |
| reach | grasp |
| articulate (the moving joint) | by the object's catalog interaction: open / close (hinge_open, drawer), unfold / fold, open / squeeze (pivot_squeeze), pull / push (levers), extend / retract, press / release, pull / release (triggers); one verb for adjust, twist, spin, turn, crank, flip |
| move | lift / place / move, by the object's own motion (up, down, sideways; 2 cm at least) |
| hold, release, rest | no row (ARCTIC has none) |

* Events: the runs of one phase type of each hand; overlapping runs of the two hands are one event of both hands.
  Events shorter than 20 frames are dropped (ARCTIC's rule), as are articulate events that turn the joint less
  than 5 deg and articulate runs of joints that do not move.
* Hands, ARCTIC style: both hands act -> rows "both hands", "left hand", "right hand"; one acts while the other
  holds (attached in half the frames or more) -> "both hands" and the acting hand; one acts, the other is free ->
  the acting hand. A row is dropped when one of its hands never comes within 2 cm of the object (1 row).
* Open or close: the phase note's own words when they say it (open, unfold, spread, extend... / close, shut, fold,
  squeeze, together...); otherwise two geometric rules on the template that must agree (the moving part ends
  farther from the static part; the joint ends farther from its most closed pose, the smallest gap within the URDF
  limits). On the 1,683 events whose notes decide, each geometric rule agrees with the note 85-86%, the two
  together 88% (the joint limit the clip starts nearest to, BimArt's `q_ref`, only 69%, and 33% on laptops, whose
  URDF zero is often the upright lid). When they disagree, mostly mid-range moves ("tilt the screen back to a
  viewing angle"), the verb is "adjust". `rows.jsonl` keeps the rule and the note of every row.
* Object name in the prompt: the catalog's `object_name` (188 names: laptop 258 clips, scissors 113, bottle 70...).
* Prompt and its four sentences: exactly ARCTIC's (`preprocessing_arctic.preprocessing_text`), e.g.
  "Open laptop with both hands." / "Opening laptop with both hands." / "Both hands open laptop." /
  "Laptop is opened with both hands." The 34 prompts both datasets have (laptop, microwave, scissors...) get the
  same sentences.

Result (2026-12-09): 13,611 hoi_gen rows from all 1,457 clips, 1,688 prompts; rows 20-92 frames (median 36,
ARCTIC 30); verbs grasp 5,285, open 1,956, adjust 1,173, close 1,090, squeeze 830, lift 650, place 637, twist 488,
...; hands both 5,241, left 3,146, right 5,224. `info.json` has all counts, `skipped.jsonl` every dropped event.

## Mixed set (`data/arctic_hoigen`)

* Rows: ARCTIC's 4,260 training rows unchanged, then the 13,611 hoi_gen rows: `data_num` 17,871, `text_num` 1,814
  (160 ARCTIC + 1,688 hoi_gen - 34 shared). Extra columns `text_object`, `source`, `seq_name`, `frame_start`.
* Sampling: Text2HOI balances prompts (a row weighs 1 / rows of its prompt). That holds within each dataset, and the
  datasets get their natural share of the draws (ARCTIC 23.8% = its share of the rows), like BimArt's mixed
  training, which used every window of both datasets once. `--arctic_share` changes it.
* Test: ARCTIC's s10 split (`data/arctic/split/*_test.*`), the same as `config_arctic_split`. The eval config scores
  with the ARCTIC-only classifier (`outputs/arctic_split/eval/classifier/classifier.pth`), so both models' numbers
  are comparable.

## Checks (`check_arctic_hoigen.py`, `data/arctic_hoigen/check.json`)

* ARCTIC rows: Sequence / Contact / Motion items of the mixed set equal those of the ARCTIC-only split set exactly
  (50 rows, same random state).
* hoi_gen rows: items have ARCTIC's keys, shapes and dtypes; the text is one of the prompt's sentences.
* Contact: every hand of every hoi_gen row comes within 2 cm of the object (recomputed from the stored row).
* Sampling share of 200k draws as intended (0.236 vs 0.238).

## Training

Text2HOI trains for `iteration / (data_num / text_num)` epochs, i.e. `iteration` samples per prompt on average
(optimizer steps = iteration * text_num / batch size). The mixed set has 11 times ARCTIC's prompts, so equal
`iteration` is not equal training. Two versions are aligned with the ARCTIC-only split run in all four modules:

| | ARCTIC split | `it2700`: same steps | `it11300`: same ARCTIC samples | 30,000 iterations |
| --- | --- | --- | --- | --- |
| length predictor: iteration / epochs | 1,000 / 50 | 116 / 12 | 400 / 50 | 1,000 / 150 |
| contact estimator + point encoder | 10,000 / 400 | 930 / 95 | 3,900 / 400 | 10,000 / 1,050 |
| Text2HOI | 30,000 / 1,150 | 2,700 / 275 | 11,300 / 1,150 | 30,000 / 3,050 |
| refiner | 3,000 / 150 | 350 / 36 | 1,400 / 150 | 3,000 / 350 |
| steps per epoch | 66 | 279 | 279 | 279 |
| Text2HOI steps (vs ARCTIC split) | 75,900 | 76,725 (1.01x) | 320,850 (4.2x) | 850,950 (11.2x) |
| Text2HOI ARCTIC samples (vs ARCTIC split) | 4.86 M | 1.17 M (0.24x) | 4.90 M (1.01x) | 12.98 M (2.7x) |

An epoch draws data_num rows, 23.8% of them ARCTIC = ~4,260, as many as an ARCTIC-only epoch; equal epochs are
therefore equal ARCTIC samples.

```bash
CUDA_VISIBLE_DEVICES=0 setsid nohup bash scripts/train/train_arctic_hoigen_versions.sh it2700  > /dev/null 2>&1 &
CUDA_VISIBLE_DEVICES=1 setsid nohup bash scripts/train/train_arctic_hoigen_versions.sh it11300 > /dev/null 2>&1 &
```

Configs `configs/config_arctic_hoigen_{it2700,it11300}.yaml`, weights and logs `outputs/arctic_hoigen_{...}/`
(`logs/chain.log` for the steps); `FROM=texthom` restarts at a later step. The commands are the ARCTIC split's
(`dataset.augm=True` for the length predictor and the contact estimator only). The 30,000-iteration run
(`config_arctic_hoigen`, `scripts/train/train_arctic_hoigen.sh`) was stopped at Text2HOI epoch ~357 on 2026-12-10 in
favour of these two and its outputs were deleted.

Two opt-in settings these configs use (the defaults leave every other run as it was):
* `epoch_multiple: 1` (it2700): the train scripts round epochs up to a multiple of 50 by default, which would give
  the length predictor 4.2x and the refiner 1.4x the ARCTIC split's steps.
* `dataset.sparse_dist_map: True` (both): the hand-object distance maps (0.09% nonzero, 1.6 GB per batch) go through
  the loader as their nonzero entries and are filled in on the GPU. Batches are identical (25 batches of the mixed
  and of the ARCTIC split set compared); a Text2HOI epoch takes 88 s instead of ~155 s on an H100.

## Evaluation on ARCTIC's s10 split

```bash
setsid nohup bash scripts/eval/eval_arctic_hoigen_versions.sh it2700 > /dev/null 2>&1 &   # or it11300
python scripts/eval/compare_versions.py                                                    # table of all runs so far
```

The script waits for the version's refiner, then runs the ARCTIC split's protocol (`eval_arctic_split.sh`: same test
motions, prompts, seeds, 20 repeats, the ARCTIC-only classifier) on the free GPUs and writes
`outputs/arctic_hoigen_<version>/eval/comparison.md`; log `logs/eval.log`. Checked with the ARCTIC split's own weights
under a version config: motions and metrics of repeats 0 and 1 equal the baseline's exactly.

Control for `it2700`: ARCTIC only with the same epochs, i.e. the same ARCTIC samples without hoi_gen
(`configs/config_arctic_split_ep275.yaml`, `outputs/arctic_split_ep275/`):

```bash
PREFIX=arctic_split_ CUDA_VISIBLE_DEVICES=0 setsid nohup bash scripts/train/train_arctic_hoigen_versions.sh ep275 > /dev/null 2>&1 &
PREFIX=arctic_split_ setsid nohup bash scripts/eval/eval_arctic_hoigen_versions.sh ep275 > /dev/null 2>&1 &
```

## Results on ARCTIC's s10 split (2026-12-10/12)

Refined motions, 20 repeats, mean (95% interval about +-0.01 for accuracy, +-0.2 for IV); one training run each.
Full tables, also without the refiner: `outputs/<run>/eval/comparison.md` (`scripts/eval/compare_versions.py`).

| Run | ARCTIC samples | Acc top-1 | Acc top-3 | FID | IV (cm^3) | ID (cm) | CR (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ground truth | | 0.872 | 0.964 | | 1.84 | 0.251 | 94.5 |
| ARCTIC only (`config_arctic_split`) | 1x | 0.840 | 0.934 | 0.032 | 7.66 | 0.613 | 95.5 |
| mixed `it11300` | 1x | 0.866 | 0.941 | 0.032 | 9.17 | 0.619 | 94.7 |
| ARCTIC only `ep275` (control) | 0.24x | 0.699 | 0.910 | 0.058 | 9.69 | 0.631 | 89.2 |
| mixed `it2700` | 0.24x | 0.679 | 0.862 | 0.047 | 6.35 | 0.523 | 85.9 |

* At equal ARCTIC samples, hoi_gen raises accuracy (top-1 +0.026 paired over the test motions, 95% interval
  +0.007..+0.046; open 0.84 -> 0.91, capsule machine 0.57 -> 0.87, notebook 0.64 -> 0.77) and leaves FID and contact
  unchanged, but penetration (IV) is higher; place, phone and scissors get worse.
* With a quarter of the ARCTIC samples the accuracy drop comes from the missing ARCTIC data (control), and hoi_gen
  lowers IV and FID but also contact and top-3 accuracy.

