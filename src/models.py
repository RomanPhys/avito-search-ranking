import lightgbm as lgb
import numpy as np
import polars as pl

from src.config import THREADS
from src.metrics import dcg_at_10, group_starts

# топ-16 категорий трейна для one-hot в MLP
TOP_CATS = (27, 10, 97, 19, 20, 101, 29, 39, 30, 21, 84, 5, 32, 36, 90, 28)


def concat_datasets(batches):
    x = pl.concat([b[0] for b in batches])
    y = np.concatenate([b[1] for b in batches]) if batches[0][1] is not None else None
    sizes = np.concatenate([b[2] for b in batches])
    row_ids = np.concatenate([b[3] for b in batches])
    return x, y, sizes, row_ids


def train_listwise_lgbm(
    train_data,
    valid_data,
    feature_cols,
    num_rounds=65,
    seed=13,
    prior_weight=0.36,
    num_leaves=10,
    query_weights=None,
):
    x_tr, y_tr, sizes, _ = train_data
    x_val = valid_data[0]

    ptr = group_starts(sizes)
    q_idx = np.repeat(np.arange(len(sizes)), sizes)
    ideal = dcg_at_10(y_tr, y_tr, sizes)
    labels = y_tr / ideal[q_idx]
    mass = np.add.reduceat(labels, ptr)[q_idx]
    offset = prior_weight * x_tr["appeal"].to_numpy().clip(-3.5, 4.0)
    row_w = 1.0 if query_weights is None else query_weights[q_idx]

    # softmax cross-entropy по выдаче под target / IDCG@10
    def listwise_obj(preds, _ds):
        s = preds + offset
        prob = np.exp(s - np.maximum.reduceat(s, ptr)[q_idx])
        prob /= np.add.reduceat(prob, ptr)[q_idx]
        grad = row_w * (prob * mass - labels)
        hess = row_w * (prob * (1.0 - prob) * mass + 1e-6)
        return grad, hess

    ds = lgb.Dataset(
        x_tr.select(feature_cols).to_numpy(),
        label=y_tr,
        group=sizes,
        feature_name=feature_cols,
        categorical_feature=["category"] if "category" in feature_cols else [],
    )
    params = dict(
        objective=listwise_obj,
        metric="None",
        boosting="gbdt",
        learning_rate=0.087,
        num_leaves=num_leaves,
        max_bin=96,
        lambda_l2=9,
        min_sum_hessian_in_leaf=10,
        min_data_in_leaf=200,
        feature_fraction=0.92,
        seed=seed,
        verbosity=-1,
        num_threads=THREADS,
        force_col_wise=True,
        deterministic=True,
    )
    bst = lgb.train(params, ds, num_boost_round=num_rounds)
    base_val = prior_weight * x_val["appeal"].to_numpy().clip(-3.5, 4.0)
    return base_val + bst.predict(
        x_val.select(feature_cols).to_numpy(),
        num_iteration=num_rounds,
        num_threads=THREADS,
        raw_score=True,
    )


def train_propensity_lgbm(train_data, valid_data, feature_cols, row_weights, seed=75):
    x_tr, y_tr, _, _ = train_data
    x_val = valid_data[0]
    ds = lgb.Dataset(
        x_tr.select(feature_cols).to_numpy(),
        label=(y_tr > 0).astype(np.int32),
        weight=row_weights,
        feature_name=feature_cols,
        categorical_feature=["category"],
    )
    params = dict(
        objective="binary",
        verbosity=-1,
        num_leaves=13,
        learning_rate=0.072,
        lambda_l2=3,
        max_bin=128,
        min_data_in_leaf=105,
        min_sum_hessian_in_leaf=4,
        feature_fraction=0.91,
        force_col_wise=True,
        deterministic=True,
        metric="None",
        num_threads=THREADS,
        seed=seed,
    )
    bst = lgb.train(params, ds, num_boost_round=123)
    return bst.predict(x_val.select(feature_cols).to_numpy(), raw_score=True, num_threads=THREADS)


def train_pointwise_ce_lgbm(train_data, valid_data, feature_cols, query_weights):
    x_tr, y_tr, sizes, _ = train_data
    y_scaled = y_tr / np.repeat(dcg_at_10(y_tr, y_tr, sizes).clip(1.0, None), sizes)
    ds = lgb.Dataset(
        x_tr.to_numpy(),
        label=y_scaled,
        weight=np.repeat(query_weights, sizes),
        feature_name=feature_cols,
        categorical_feature=["category"],
    )
    params = dict(
        objective="cross_entropy",
        metric="None",
        learning_rate=0.093,
        num_leaves=19,
        lambda_l2=5,
        min_sum_hessian_in_leaf=10,
        feature_fraction=0.88,
        seed=234,
        max_bin=96,
        force_col_wise=True,
        deterministic=True,
        verbosity=-1,
        num_threads=THREADS,
    )
    bst = lgb.train(params, ds, num_boost_round=184)
    return bst.predict(valid_data[0].to_numpy(), raw_score=True, num_threads=THREADS)


def _mlp_features(batch, extended=True):
    df = batch[0]

    def col(name):
        return df[name].to_numpy()

    cols = [
        col("appeal"),
        col("fixed") - col("appeal"),
        col("match"),
        col("detail") * 4,
        col("budget"),
        np.log1p(col("returning")) * 2,
        col("fresh"),
        col("price"),
        np.abs(col("price")),
        (col("avg_p") - 0.15) * 8,
        col("dispersion") - 0.7,
        col("front"),
        col("length") / 3,
        col("typical") * 3,
        col("fair"),
        col("active"),
        (col("cv") - 0.23) * 6,
        np.log1p(col("size") / 30) - 0.65,
        col("known") - 0.7,
        np.isfinite(col("budget")) - 0.5,
        col("freq_cat") * 0.35 - 0.5,
        col("signed") * 0.5,
        np.log1p(col("copies")) - 0.69,
    ]
    cols.extend([col("category") == k for k in TOP_CATS])

    if extended:
        extra_scaled = [
            ("discount", 1), ("anomaly", 1), ("turnover", 0.65),
            ("reference", 40), ("generic", 4), ("worth", 1),
            ("recall", 3), ("precision", 3), ("numbers", 1.5),
            ("anchor", 1.5), ("cheap", 1), ("nearby", 1),
            ("center", 5), ("affinity", 3), ("intent", 3),
        ]
        cols.extend(col(k) * scale for k, scale in extra_scaled)

    return np.ascontiguousarray(
        np.nan_to_num(np.column_stack(cols), nan=0.0).clip(-4.0, 4.0),
        dtype=np.float32,
    )


def train_listwise_mlp(
    train_data,
    valid_data,
    seed=64,
    epochs=12,
    width=48,
    activation_type="tanh",
    extended=True,
):
    x_tr = _mlp_features(train_data, extended=extended)
    x_val = _mlp_features(valid_data, extended=extended)
    _, y_tr, sizes, _ = train_data

    n_feats = x_tr.shape[1]
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=(n_feats, width)).astype(np.float32) * np.float32(1.0 / np.sqrt(n_feats))
    b1 = np.zeros(width, dtype=np.float32)
    w2 = rng.normal(size=width).astype(np.float32) * np.float32(0.035)
    params = [w1, b1, w2]
    m_buf = [np.zeros_like(p) for p in params]
    v_buf = [np.zeros_like(p) for p in params]

    ideal = dcg_at_10(y_tr, y_tr, sizes)
    ptr = group_starts(sizes)
    labels = (y_tr / np.repeat(ideal, sizes)).astype(np.float32)
    mass = np.add.reduceat(labels, ptr)
    offset_tr = np.clip(x_tr[:, 0], -3.5, 4.0) * 0.36
    offset_val = np.clip(x_val[:, 0], -3.5, 4.0) * 0.36

    def act(h):
        return np.tanh(h) if activation_type == "tanh" else np.maximum(h, 0.15 * h)

    def predict_val():
        chunks = [
            act(x_val[i : i + 25000] @ params[0] + params[1]) @ params[2]
            for i in range(0, len(x_val), 25000)
        ]
        return offset_val + np.concatenate(chunks)

    step_cnt = 0
    snapshots = []
    for epoch in range(epochs):
        order = rng.permutation(len(sizes))
        lr = 0.009 * (1.0 - epoch / (epochs * 1.25))
        for start in range(0, len(order), 256):
            g_batch = order[start : start + 256]
            ns = sizes[g_batch]
            idx = group_starts(ns)
            g_rep = np.repeat(np.arange(len(g_batch)), ns)
            row_ids = (ptr[g_batch] - idx)[g_rep] + np.arange(len(g_rep))

            xb = x_tr[row_ids]
            h = act(xb @ params[0] + params[1])
            logits = h @ params[2] + offset_tr[row_ids]
            prob = np.exp(logits - np.maximum.reduceat(logits, idx)[g_rep])
            grad = (
                prob * (mass[g_batch] / np.add.reduceat(prob, idx))[g_rep] - labels[row_ids]
            ) / len(g_batch)

            dw2 = h.T @ grad
            dh = grad[:, None] * params[2]
            if activation_type == "tanh":
                dh *= 1.0 - h * h
            else:
                dh *= np.where(h >= 0, 1.0, 0.15).astype(np.float32)
            grads = (xb.T @ dh, dh.sum(0), dw2)

            step_cnt += 1
            bias_corr = np.sqrt(1.0 - 0.99**step_cnt) / (1.0 - 0.9**step_cnt)
            for p_arr, m_arr, v_arr, g_arr in zip(params, m_buf, v_buf, grads):
                m_arr *= 0.9
                m_arr += 0.1 * g_arr
                v_arr *= 0.99
                v_arr += 0.01 * g_arr * g_arr
                p_arr *= 1.0 - lr * 0.015
                p_arr -= lr * bias_corr * m_arr / (np.sqrt(v_arr) + 1e-7)

        if epoch in (epochs // 2 - 1, epochs - 1):
            snapshots.append(predict_val())

    return 0.35 * snapshots[0] + 0.65 * snapshots[-1]
