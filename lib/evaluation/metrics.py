"""Accuracy, FID, Diversity and Multimodality on classifier embeddings.

Text2HOI uses the metrics "as used in IMoS"; IMoS follows ACTOR and Action2Motion, whose paper
(Guo et al., ACM MM 2020, Sec. 4.2.1) gives the Diversity and Multimodality formulas.
"""
import numpy as np
import torch
from scipy import linalg


def topk_accuracy(logits, labels, ks=(1, 3)):
    """logits: [N, C], labels: [N] class indices -> {k: accuracy}."""
    labels = torch.as_tensor(labels)
    topk = logits.topk(max(ks), dim=1).indices
    hit = topk == labels[:, None]
    return {k: hit[:, :k].any(1).float().mean().item() for k in ks}


def activation_statistics(emb):
    emb = np.asarray(emb, dtype=np.float64)
    return emb.mean(0), np.cov(emb, rowvar=False)


def frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Same as IMoS src/evaluate/evaluate_statistical_metrics.calculate_frechet_distance."""
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"imaginary component {np.max(np.abs(covmean.imag))}")
        covmean = covmean.real
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean))


def fid(emb_real, emb_gen):
    """Frechet distance between the embeddings of all real and all generated motions."""
    return frechet_distance(*activation_statistics(emb_real), *activation_statistics(emb_gen))


def diversity(emb, times=200, rng=None):
    """Action2Motion Eq. 10 (used by ACTOR, IMoS calculate_diversity_): two random subsets of
    `times` (S_d = 200) motions from the whole set, mean distance between paired embeddings."""
    rng = np.random.default_rng() if rng is None else rng
    emb = torch.as_tensor(emb)
    first = rng.integers(0, len(emb), times)
    second = rng.integers(0, len(emb), times)
    return (emb[first] - emb[second]).norm(dim=1).mean().item()


def multimodality(emb, labels, times=20, rng=None):
    """Action2Motion Eq. 11 (used by ACTOR, IMoS calculate_multimodality_): for each action class c
    in the set, two random subsets of `times` (S_l = 20) motions of class c; the paired embedding
    distances are summed over classes and divided by C * S_l.

    As in the reference code, the two motions of a pair are drawn independently, so they can be the
    same motion. C counts the classes present in the set (the reference code assumes all classes are
    present). labels are the action classes the motions were generated for (IMoS's evaluation
    passes the classifier's predicted classes instead).
    """
    rng = np.random.default_rng() if rng is None else rng
    emb = torch.as_tensor(emb)
    labels = np.asarray(labels)
    classes = np.unique(labels)
    total = 0.0
    for c in classes:
        idx = np.nonzero(labels == c)[0]
        first = rng.choice(idx, times)
        second = rng.choice(idx, times)
        total += (emb[first] - emb[second]).norm(dim=1).sum().item()
    return total / (len(classes) * times)


def multimodality_imos(emb, pred_labels, num_labels, times=20, rng=None, max_draws=10000):
    """IMoS's calculate_multimodality_ (src/evaluate/evaluate_statistical_metrics.py), as written there,
    for numbers comparable with papers that use IMoS's code. It differs from multimodality() in:
    * motions are grouped by the classifier's PREDICTED class (IMoS's eval.py passes y_pred, the
      classifier output for each generated motion), not the class they were generated for;
    * every one of the classifier's num_labels classes has a quota of `times` pairs, and the sum is
      divided by times * num_labels even when a class never fills its quota (e.g. a class absent from
      the set), after the loop gives up at max_draws first draws (IMoS's count <= 10000).
    pred_labels: [N] predicted class indices (argmax of the classifier output). Diversity is the same
    in IMoS and here (diversity()).
    """
    rng = np.random.default_rng() if rng is None else rng
    emb = torch.as_tensor(emb)
    pred = np.asarray(pred_labels)
    n = len(pred)
    quotas = np.repeat(times, num_labels)
    total, count = 0.0, 0
    while np.any(quotas > 0) and count <= max_draws:
        count += 1
        first = rng.integers(0, n)
        label = pred[first]
        if not quotas[label]:
            continue
        second = rng.integers(0, n)
        while pred[second] != label:
            second = rng.integers(0, n)
        quotas[label] -= 1
        total += (emb[first] - emb[second]).norm().item()
    return total / (times * num_labels)


def mean_and_conf_interval(values):
    """Mean and 95% confidence half-width over repeated runs (1.96 * std / sqrt(n), as in T2M)."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2:
        return float(values.mean()), 0.0
    return float(values.mean()), float(1.96 * values.std() / np.sqrt(len(values)))
