
import numpy as np
from dtw import dtw
from sklearn.metrics import accuracy_score


def eval_q1_presence(df, pred):

    if pred is None:
        return None

    y = df["Label"].values
    gt = int(np.sum(y) > 0)

    raw_score = accuracy_score([gt], [pred])

    # random guessing has accuracy 0.5
    adjusted_score = 2 * raw_score - 1

    return {
        "raw_score": raw_score,
        "adjusted_score": adjusted_score,
        "parsed": "YES" if pred == 1 else "NO",   
    }


def count_segments(binary_array):
    count = 0
    in_seg = False

    for v in binary_array:
        if v == 1 and not in_seg:
            count += 1
            in_seg = True
        elif v == 0:
            in_seg = False

    return count


def eval_q2_cardinality(df, pred):
    if pred is None:
        return None

    try:
        pred = int(pred)
    except (ValueError, TypeError):
        raise ValueError(
            f"Invalid cardinality prediction: {pred!r} "
            f"(type: {type(pred).__name__})"
        )

    # valid answers are between 1 and 5
    if pred < 1:
        pred = 1
    elif pred > 5:
        pred = 5

    y = df["Label"].values
    gt = count_segments(y)

    raw_score = 1 - abs(gt - pred) / 4

    # expected score of a uniform random guess
    random_baseline = np.mean([
        1 - abs(gt - r) / 4
        for r in range(1, 6)
    ])

    adjusted_score = (
        raw_score - random_baseline
    ) / (
        1 - random_baseline
    )

    adjusted_score = np.clip(adjusted_score, -1, 1)

    return {
        "raw_score": raw_score,
        "adjusted_score": adjusted_score,
        "parsed": pred
    }


def eval_q3_localization(df, pred):

    if pred is None:
        return None

    try:
        pred = int(pred)
    except (ValueError, TypeError):
        raise ValueError(
            f"Invalid cardinality prediction: {pred!r} "
            f"(type: {type(pred).__name__})"
        )

    T = len(df)

    # keep the predicted index inside the window
    if pred < 0:
        pred = 0
    elif pred > T - 1:
        pred = T - 1

    y = df["Label"].values.astype(int)

    anomaly_idx = np.where(y == 1)[0]

    if len(anomaly_idx) == 0:
        return None

    start = anomaly_idx[0]
    end = anomaly_idx[-1]

    l = end - start + 1

    # tolerance thresholds, relative to the anomaly length
    alpha = 0.3
    beta = 0.7
    sigma = (beta - alpha) * l / 2.0

    # distance from anomaly interval
    if pred < start:
        d = start - pred
    elif pred > end:
        d = pred - end
    else:
        d = 0

    # raw score (Gaussian kernel)
    if d <= alpha * l:

        raw_score = 1.0

    elif d <= beta * l:

        raw_score = np.exp(
            -((d - alpha * l) ** 2) /
            (2 * sigma ** 2)
        )

    else:

        raw_score = 0.0

    # anomaly ratio in the window
    rho = l / T

    random_baseline = 2.08 * rho

    adjusted_score = (
        raw_score - random_baseline
    ) / (
        1 - random_baseline
    )

    adjusted_score = np.clip(adjusted_score, -1, 1)

    return {
        "raw_score": raw_score,
        "adjusted_score": adjusted_score,
        "parsed": pred
    }


def dtw_dist(a, b):
    a = np.array(a).reshape(-1, 1)
    b = np.array(b).reshape(-1, 1)

    alignment = dtw(a, b, dist_method="euclidean")
    return alignment.distance


def eval_q4_dimension(df, cfg, pred):

    if pred is None:
        return None

    if isinstance(pred, (int, np.integer)):
        pred = [int(pred)]

    gt_dims = set(cfg["labels"]["sampled_dimensions"])

    # keep only the sampled dimensions that are anomalous in this window
    gt = set()
    for d in gt_dims:
        col = f"label_{d}"
        if col in df.columns and df[col].sum() > 0:
            gt.add(d)

    # map original dimension ids to the indices shown to the model
    if "sampled_dimensions" in cfg["labels"]:
        visible_dims = cfg["labels"]["sampled_dimensions"]
        rev_map = {d: i for i, d in enumerate(visible_dims)}

        gt_vis = set()
        for d in gt:
            if d in rev_map:
                gt_vis.add(rev_map[d])

        gt = gt_vis

    pred = set(pred)

    print("pred (VIS space):", pred)

    # raw Jaccard
    if len(gt) == 0 and len(pred) == 0:
        raw_score = 1.0

    elif len(gt) == 0 or len(pred) == 0:
        raw_score = 0.0

    else:
        raw_score = len(gt & pred) / len(gt | pred)

    # ----------------------------
    # Chance correction
    # ----------------------------

    # expected Jaccard when each of the D dimensions is picked with probability 0.5
    D = 10
    m = len(gt)

    random_baseline = 0.0

    from math import comb

    for x in range(m + 1):

        px = comb(m, x) * (0.5 ** m)

        for y in range(D - m + 1):

            py = comb(D - m, y) * (0.5 ** (D - m))

            if m + y > 0:
                random_baseline += (
                    (x / (m + y)) * px * py
                )

    adjusted_score = (
        raw_score - random_baseline
    ) / (
        1 - random_baseline
    )

    adjusted_score = np.clip(adjusted_score, -1, 1)

    return {
        "raw_score": raw_score,
        "adjusted_score": adjusted_score,
        "parsed": sorted(pred)
    }


def extract_anomaly_segments(y):
    y = np.asarray(y).astype(int)

    segments = []
    start = None

    for i, v in enumerate(y):
        if v == 1 and start is None:
            start = i
        elif v == 0 and start is not None:
            segments.append((start, i - 1))
            start = None

    if start is not None:
        segments.append((start, len(y) - 1))

    return segments
