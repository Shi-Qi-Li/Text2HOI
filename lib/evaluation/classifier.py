"""RNN action classifier used as the feature extractor for Accuracy / FID / Diversity / Multimodality.

Text2HOI (Sec. 4.3) trains "a standard RNN-based action classifier ... as in IMoS". The
architecture follows IMoS (src/models/action_rec.py, LSTM_Action_Classifier) as adapted to
two-hand motion by the JointHOI authors (https://github.com/smk11602/JointHOI/issues/1):
two-layer LSTM (hidden 128) -> Conv1d(kernel 3) on the last hidden state -> linear classifier,
inputs normalized with the training mean/std, Adam (lr 5e-4), batch size 64. As in IMoS, the
motion embedding used by FID/Diversity/Multimodality is tanh(conv output) * 0.1.

Two per-frame input representations:
* "params" (JointHOI): both hands' 3D translation + 16x6D rotations, 198-D.
* "joints" (Text2HOI's unused helper lib/utils/proc_output.get_action_classifier_input): both
  hands' 21 joints relative to the wrist of the interacting hand in the first sampled frame, 126-D.
A non-interacting hand is all zeros. Each motion is resampled to num_frames frames spread
evenly over its length (with random jitter inside each segment during training), as done by
lib/utils/proc_output.select_from_groups.
"""
import numpy as np
import torch
import torch.nn as nn

from lib.utils.proc_output import get_hand_joints_w_tip

INPUT_DIMS = {"params": 198, "joints": 126}


def sample_frame_indices(lengths, num_frames, random=False):
    """[B] lengths -> [B, num_frames] frame indices covering each motion evenly."""
    lengths = lengths.float().clamp(min=1)
    pos = torch.arange(num_frames, device=lengths.device).float()[None]  # [1, W]
    if random:
        # one random frame inside each of the num_frames equal segments
        idx = (pos + torch.rand(len(lengths), num_frames, device=lengths.device)) / num_frames * lengths[:, None]
    else:
        # evenly spaced from the first to the last frame
        idx = pos / max(num_frames - 1, 1) * (lengths[:, None] - 1)
        idx = idx.round()
    return idx.long().clamp(min=0, max=None).minimum(lengths[:, None].long() - 1)


def build_classifier_input(
    x_lhand, x_rhand, lengths, is_lhand, is_rhand,
    input_type, num_frames, random=False, lhand_layer=None, rhand_layer=None,
):
    """x_*hand: [B, T, 99] hand params, lengths/is_*hand: [B] -> [B, num_frames, D]."""
    idx = sample_frame_indices(lengths, num_frames, random)
    gather = lambda x: torch.gather(x, 1, idx[..., None].expand(-1, -1, x.shape[-1]))
    lhand, rhand = gather(x_lhand), gather(x_rhand)
    lmask = is_lhand.bool()[:, None, None]
    rmask = is_rhand.bool()[:, None, None]
    if input_type == "params":
        feats = [lhand * lmask, rhand * rmask]
    elif input_type == "joints":
        B, W = idx.shape
        lj = get_hand_joints_w_tip(lhand, lhand_layer)  # [B, W, 21, 3]
        rj = get_hand_joints_w_tip(rhand, rhand_layer)
        origin = torch.where(rmask[..., None], rj[:, :1, :1], lj[:, :1, :1])  # first-frame wrist
        feats = [((lj - origin) * lmask[..., None]).reshape(B, W, -1),
                 ((rj - origin) * rmask[..., None]).reshape(B, W, -1)]
    else:
        raise ValueError(f"unknown classifier input {input_type}")
    return torch.cat(feats, dim=-1)


class ActionClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dim=128, num_layers=2, kernel_size=3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.conv = nn.Conv1d(1, 1, kernel_size, stride=1, padding=kernel_size // 2)
        self.fc = nn.Linear(hidden_dim, num_classes)
        self.register_buffer("mean", torch.zeros(input_dim))
        self.register_buffer("std", torch.ones(input_dim))

    def forward(self, x):
        """x: [B, W, D] unnormalized input -> logits [B, C], motion embedding [B, hidden]."""
        x = (x - self.mean) / self.std
        out, _ = self.lstm(x)
        y = self.conv(out[:, -1:]).squeeze(1)  # last step [B, 1, hidden] -> [B, hidden]
        return self.fc(y), torch.tanh(y) * 0.1


class MotionFeaturizer:
    """Classifier + its input settings, loaded from a checkpoint written by eval/train_action_classifier.py."""

    def __init__(self, weight_path, lhand_layer=None, rhand_layer=None, device="cuda"):
        ckpt = torch.load(weight_path, map_location=device)
        self.cfg = ckpt["config"]
        self.labels = list(ckpt["labels"])
        self.label_to_idx = {l: i for i, l in enumerate(self.labels)}
        self.model = ActionClassifier(
            INPUT_DIMS[self.cfg["input"]], len(self.labels),
            self.cfg["hidden_dim"], self.cfg["num_layers"], self.cfg["kernel_size"],
        ).to(device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.lhand_layer, self.rhand_layer = lhand_layer, rhand_layer
        self.device = device

    @torch.no_grad()
    def __call__(self, x_lhand, x_rhand, lengths, is_lhand, is_rhand, batch_size=256):
        """numpy/torch motions -> (logits [N, C], embeddings [N, hidden]) as torch tensors on CPU."""
        to = lambda a, dtype=torch.float32: torch.as_tensor(np.asarray(a), dtype=dtype)
        x_lhand, x_rhand = to(x_lhand), to(x_rhand)
        lengths, is_lhand, is_rhand = to(lengths, torch.long), to(is_lhand, torch.long), to(is_rhand, torch.long)
        logits, embs = [], []
        for s in range(0, len(lengths), batch_size):
            sl = slice(s, s + batch_size)
            inp = build_classifier_input(
                x_lhand[sl].to(self.device), x_rhand[sl].to(self.device), lengths[sl].to(self.device),
                is_lhand[sl].to(self.device), is_rhand[sl].to(self.device),
                self.cfg["input"], self.cfg["num_frames"], random=False,
                lhand_layer=self.lhand_layer, rhand_layer=self.rhand_layer,
            )
            lg, emb = self.model(inp)
            logits.append(lg.cpu())
            embs.append(emb.cpu())
        return torch.cat(logits), torch.cat(embs)
