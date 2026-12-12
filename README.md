# Text2HOI
Official code of Text2HOI: Text-guided 3D Motion Generation for Hand-Object Interaction in CVPR 2024<br>
[Arxiv paper](https://arxiv.org/pdf/2404.00562v2.pdf). / [Project page](https://junukcha.github.io/project/text2hoi/).

## Data
| **Dataset**                 | **Resource**                                                                                                                                 |
|-----------------------------|----------------------------------------------------------------------------------------------------------------------------------------------|
| **H2O**                     | [Download](https://h2odataset.ethz.ch/)                                                                                                      |
| **GRAB**                    | [Download](https://grab.is.tue.mpg.de/index.html)                                                                                            |
| **ARCTIC**                  | [Download](https://github.com/zc-alexfan/arctic/blob/master/docs/data/README.md#download-full-arctic)                                        |
| **ARCTIC Text Description** | [Download](https://drive.google.com/file/d/18AtaBpQa9Z9pnQTkjObgOHjSSijT59gz/view?usp=sharing)                                               |
| **MANO**                    | [Download](https://mano.is.tue.mpg.de/)                                                                                                      |
| **Object Pickle File**      | [Download](https://drive.google.com/drive/folders/1-bnfGdKPb-iqkjrO7kIJe72BmqUqDzyI?usp=sharing)                                             |

### Preprocessing GRAB object
GRAB objects have so many vertiecs. So we reduce the number of vertices to 4,000.
```
python preprocessing_grab_object.py
```

### Folder Tree for Demo
```
data
├─ h2o
│  ├─ obj.pkl
│  └─ object
│     ├─ book
│     ├─ cappuccino
│     ├─ chips
│     ├─ cocoa
│     ├─ espresso
│     ├─ lotion
│     ├─ milk
│     └─ spray
|
├─ grab
│  ├─ obj.pkl
│  ├─ processed_object_meshes
│  └─ contact_meshes
│     ├─ airplane.ply
│     ├─ alarmclock.ply
│     ├─ apple.ply
│     ├─ banana.ply
│     ...
|
├─ arctic
│  ├─ obj.pkl
│  └─ downloads/data/meta/object_vtemplates
│     ├─ box
│     ├─ capsulemachine
│     ├─ espressomachine
│     ├─ ketchup
│     ...
│
└─ mano
   └─ mano_v1_2
      └─ models
         ├─ info.txt
         ├─ LICENSE.txt
         ├─ MANO_LEFT.pkl
         └─ MANO_RIGHT.pkl
```

## Checkpoints
[Download](https://drive.google.com/drive/folders/1bfYF94-dVy-mA0n4cIRb_wI4ohPC6KK5?usp=sharing)
```
checkpoints
├─ h2o
├─ grab
└─ arctic
```

## Installation
```
source scripts/install.sh
```

## Demo
```
source scripts/demo.sh
```

## Train
### Folder Tree for Preprocessing
```
data
├─ h2o
│  ├─ object
│  ├─ subject1
│  ├─ subject2
│  └─ subject3
|
├─ grab
│  ├─ contact_meshes
│  ├─ processed_object_meshes
│  ├─ s1
│  ├─ s2
│  ├─ ...
│  └─ s10
│
├─ arctic
│  └─ downloads
│     └─ data
│        ├─ raw_seqs
|        ├─ description   # (Download available in the 'Data - Arctic' section above or in the 'For Future Work' section below.)
│        └─ meta
│           └─ object_vtemplates
│
└─ mano
   └─ mano_v1_2
      └─ models
         ├─ info.txt
         ├─ LICENSE.txt
         ├─ MANO_LEFT.pkl
         └─ MANO_RIGHT.pkl
```

### Data preparation (preprocessing)
```
python preprocessing.py
```
Alternatively, you can download the preprocessed data files, [Download](https://drive.google.com/drive/folders/1vQXrplvS9fukMqHBH7JOne5DoaqTCL5w?usp=sharing).

```
data
├─ h2o
│  ├─ balance_weights.pkl
│  ├─ data.npz
│  ├─ obj.pkl
│  ├─ text.json
│  ├─ text_count.json
│  └─ text_length.json
|
├─ grab
│  ├─ balance_weights.pkl
│  ├─ data.npz
│  ├─ obj.pkl
│  ├─ text.json
│  ├─ text_count.json
│  └─ text_length.json
│
└─ arctic
   ├─ balance_weights.pkl
   ├─ data.npz
   ├─ obj.pkl
   ├─ text.json
   ├─ text_count.json
   └─ text_length.json
```

### Train Text2HOI
```
source scripts/train/train_texthom.sh
```

### Train Refiner
```
source scripts/train/train_refiner.sh
```

## Evaluation
Not part of the official release; re-implemented from the paper (Sec. 4.3) and from the public
code it builds on. Needs a dataset config with a test split (`test_data_path`, e.g. `arctic_split`).
```
source scripts/eval/eval_arctic_split.sh
```
1. `eval/train_action_classifier.py`: trains the action classifier (the evaluator) on the train
   split and reports its accuracy on the real test motions (the GT row).
2. `eval/generate.py`: generates one motion per test motion, 20 times (seed + repeat), with the full
   pipeline of `demo/demo.py`. The object and hand type come from the test motion, the prompt is a
   random paraphrase of its text and the length comes from the length predictor
   (`evaluation.generation.use_gt_length=True` uses the GT length instead). The coarse (before the
   refiner) and refined motions are both saved.
3. `eval/evaluate.py`: computes the metrics for GT and for the generated motions (mean ± 95%
   confidence interval over the repeats) and writes `metrics_<stage>.json`.

| Metric | Definition |
|---|---|
| Accuracy (top-1 / top-3) ↑ | Classifier accuracy on the action label (ARCTIC, H2O: verb, 11 classes; GRAB: intent, 29). |
| FID ↓ | Fréchet distance between the classifier embeddings of all real and all generated test motions. |
| Diversity → | Mean embedding distance of 200 random pairs of motions (Action2Motion Eq. 10, as in IMoS). |
| Multimodality ↑ | Mean embedding distance of 20 random pairs of motions of the same action class, averaged over classes (Action2Motion Eq. 11, as in IMoS). Text2HOI marks it ↑, IMoS → (closer to GT). |
| Multimodality_IMoS | The same as IMoS's code computes it (`calculate_multimodality_`): motions grouped by the classifier's predicted action instead of the one they were generated for, and divided by all the classifier's classes (11 for ARCTIC) even if fewer occur, so on ARCTIC's s10 split (7 actions) it is lower. Use it to compare with papers that ran IMoS's code. |
| IV (cm³) ↓ | Interpenetration volume (JointHOI, following LatentHOI): object surface voxels (5 mm) inside the hand, per frame and hand. |
| ID (cm) ↓ | Interpenetration depth (JointHOI, following LatentHOI): largest distance of a hand vertex inside the object to its surface. |
| CR (%) → GT | Contact ratio (JointHOI, following BimArt): share of frames where the object moves that have a hand vertex inside or within 5 mm of the object. |

The physical realism score of the paper (ManipNet-based) is not implemented.

Classifier: IMoS's LSTM classifier (2-layer LSTM, hidden 128, Conv1d on the last state, linear head,
embedding = tanh(·)·0.1) as adapted to two hands by the JointHOI authors
([issue](https://github.com/smk11602/JointHOI/issues/1)): normalized inputs, Adam (lr 5e-4),
batch 64. The default input (`evaluation.classifier.input=joints`, 15 frames) is the one prepared by
`lib/utils/proc_output.get_action_classifier_input` in this repository: both hands' 21 joints
relative to the first-frame wrist. `input=params num_frames=30` uses JointHOI's input (both hands'
MANO parameters, 198-D), which on the ARCTIC subject split generalizes poorly to the test subject.

## For Future Work
[Text description for Arctic](https://drive.google.com/file/d/18AtaBpQa9Z9pnQTkjObgOHjSSijT59gz/view?usp=sharing).
