import numpy as np

DISCOUNTS = 1.0 / np.log2(np.arange(2, 12))


def group_starts(sizes):
    return np.r_[0, np.cumsum(sizes)[:-1]]


def dcg_at_10(y_true, scores, sizes):
    scores_f = np.asarray(scores, dtype=float)
    assert np.isfinite(scores_f).all(), "nan/inf in scores"
    # стабильная сортировка сохраняет исходный порядок item_id при равенстве скоров
    g = np.repeat(np.arange(len(sizes)), sizes)
    order = np.lexsort((-scores_f, g))
    pos = np.arange(len(y_true)) - np.repeat(group_starts(sizes), sizes)
    keep = pos < 10
    return np.bincount(
        g[keep],
        weights=y_true[order[keep]] * DISCOUNTS[pos[keep]],
        minlength=len(sizes),
    )


def ndcg_at_10(y_true, scores, sizes):
    ideal = dcg_at_10(y_true, y_true, sizes)
    actual = dcg_at_10(y_true, scores, sizes)
    mask = ideal > 0
    return actual[mask] / ideal[mask]
