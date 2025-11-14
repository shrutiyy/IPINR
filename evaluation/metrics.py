import numpy as np
from scipy.spatial import cKDTree


def dice_score(pred_mask, true_mask, eps=1e-6):
    p = (pred_mask > 0.5)
    t = (true_mask > 0.5)
    inter = np.logical_and(p, t).sum()
    return (2 * inter + eps) / (p.sum() + t.sum() + eps)


def precision_score(pred_mask, true_mask, eps=1e-6):
    p = (pred_mask > 0.5)
    t = (true_mask > 0.5)
    tp = np.logical_and(p, t).sum()
    fp = np.logical_and(p, np.logical_not(t)).sum()
    return tp / (tp + fp + eps)


def hausdorff95(pred_mask, true_mask, max_points=10000):
    """
    Memory-safe 95% Hausdorff Distance between binary masks using KD-trees.
    Downsamples large masks to avoid huge NxM pairwise matrices.
    """
    P = np.argwhere(pred_mask > 0.5)
    T = np.argwhere(true_mask > 0.5)

    if len(P) == 0 or len(T) == 0:
        return np.nan

    # Downsample for speed and memory safety
    if len(P) > max_points:
        idx = np.random.choice(len(P), max_points, replace=False)
        P = P[idx]
    if len(T) > max_points:
        idx = np.random.choice(len(T), max_points, replace=False)
        T = T[idx]

    tree_P = cKDTree(P)
    tree_T = cKDTree(T)

    d_P_to_T, _ = tree_P.query(T, k=1)
    d_T_to_P, _ = tree_T.query(P, k=1)

    dists = np.concatenate([d_P_to_T, d_T_to_P])
    return np.percentile(dists, 95)


def stsr_metric(jac_det, true_mask, eps=1e-6):
    vals = jac_det[true_mask > 0.5]
    if vals.size == 0:
        return np.nan
    m = vals.mean()
    return m * m


def jacobian_stats(jac_det):
    neg = 100.0 * np.mean(jac_det < 0)
    return jac_det.mean(), jac_det.std(), neg
