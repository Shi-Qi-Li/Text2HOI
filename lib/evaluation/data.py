"""Load preprocessed motions (data*.npz) in a dataset-independent form for evaluation."""
import numpy as np

from lib.utils.proc_arctic import process_text as process_text_arctic
from lib.utils.proc_grab import process_text as process_text_grab
from lib.utils.proc_h2o import process_text as process_text_h2o


def get_action_label(dataset_name, action_name):
    """Action class of a motion: the verb for ARCTIC (11 classes) and H2O (11), the intent for GRAB (29)."""
    if dataset_name == "grab":
        return str(action_name)
    return str(action_name).split(" ")[0]


def load_motion_set(data_path, dataset_name, max_nframes=150, object_model=None):
    """Returns a dict of numpy arrays, one row per motion.

    Motions longer than max_nframes are cut to their first max_nframes frames (the generator can
    not produce longer motions). The hand of a motion that does not interact (is_*hand == 0) is
    zeroed, as in lib/datasets/*.py.
    """
    with np.load(data_path, allow_pickle=True) as data:
        data = {k: data[k] for k in data.files}
    n = len(data["nframes"])
    action_name = data["action_name"].astype(str)
    is_lhand = data["is_lhand"].astype(np.int64)
    is_rhand = data["is_rhand"].astype(np.int64)

    if "object_name" in data:  # arctic
        object_name = data["object_name"].astype(str)
    elif "obj_name" in data:  # grab
        object_name = data["obj_name"].astype(str)
    else:  # h2o stores the object index of obj.pkl
        assert object_model is not None, "object_model is needed to name H2O objects"
        object_name = np.array([object_model.object_name[int(i)] for i in data["object_idx"]])

    text_key = []
    for i in range(n):
        if dataset_name == "arctic":
            key = process_text_arctic(action_name[i], object_name[i], is_lhand[i], is_rhand[i], None, return_key=True)
        elif dataset_name == "grab":
            key = process_text_grab(action_name[i], data["proc_obj_name"][i], is_lhand[i], is_rhand[i], None, return_key=True)
        else:
            key = process_text_h2o(action_name[i], is_lhand[i], is_rhand[i], None, return_key=True)
        text_key.append(key)

    nframes = np.minimum(data["nframes"].astype(np.int64), max_nframes)
    x_lhand = data["x_lhand"][:, :max_nframes].astype(np.float32).copy()
    x_rhand = data["x_rhand"][:, :max_nframes].astype(np.float32).copy()
    x_obj = data["x_obj"][:, :max_nframes].astype(np.float32)
    if "x_obj_angle" in data:  # arctic articulation angle
        x_obj = np.concatenate([x_obj, data["x_obj_angle"][:, :max_nframes].astype(np.float32)], axis=2)
    x_lhand[is_lhand == 0] = 0
    x_rhand[is_rhand == 0] = 0
    # Zero the padding after each motion.
    pad = np.arange(x_lhand.shape[1])[None] >= nframes[:, None]
    x_lhand[pad] = 0
    x_rhand[pad] = 0

    return {
        "x_lhand": x_lhand, "x_rhand": x_rhand, "x_obj": x_obj, "nframes": nframes,
        "is_lhand": is_lhand, "is_rhand": is_rhand,
        "action_name": action_name, "object_name": object_name,
        "action_label": np.array([get_action_label(dataset_name, a) for a in action_name]),
        "text_key": np.array(text_key),
    }
