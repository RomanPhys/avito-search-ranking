import gc
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from multiprocessing import get_context
from zlib import crc32

import lightgbm as lgb
import numpy as np
import polars as pl
from scipy import sparse

from src.config import CACHE_DIR, TEST_DAYS, THREADS, TRAIN_DAYS
from src.text_utils import adjust_pctr, extract_words, norm_token, tokenize_norm

C = pl.col

GUIDE_COLS = [
    "match", "budget", "returning", "fresh", "price", "category", "front",
    "length", "fair", "recent", "old", "precision", "numbers", "cheap",
    "center", "intent", "caps", "rounded",
]


def _title_ngrams(text):
    toks = tuple(norm_token(w) for w in extract_words(text))
    return set(toks).union(a + "_" + b for a, b in zip(toks, toks[1:]))


def _build_title_csr(titles):
    doc_toks = [_title_ngrams(s) for s in titles]
    freq = Counter(w for t in doc_toks for w in t)
    vocab = {w: idx for idx, w in enumerate(sorted(w for w, cnt in freq.items() if cnt >= 4))}
    indices = []
    indptr = [0]
    for toks in doc_toks:
        indices.extend(sorted(vocab[w] for w in toks if w in vocab))
        indptr.append(len(indices))
    return sparse.csr_matrix(
        (
            np.ones(len(indices), dtype=np.float32),
            np.array(indices, dtype=np.int32),
            np.array(indptr, dtype=np.int32),
        ),
        shape=(len(doc_toks), len(vocab)),
    )


def _solve_cg_ridge(x_tr, y_tr, x_val, reg=22.0, steps=14):
    # предобусловленный CG для быстрой многовыходной ridge по sparse-матрице
    xt = x_tr.T.tocsr()
    precond = 1.0 / (np.array(xt.sum(1)) + reg)
    r = xt @ y_tr
    w = np.zeros_like(r)
    p = r * precond
    rz = (p * r).sum(0)
    for _ in range(steps):
        ap = xt @ (x_tr @ p) + reg * p
        alpha = rz / ((p * ap).sum(0) + 1e-16)
        w += p * alpha
        r -= ap * alpha
        z = r * precond
        rz_new = (z * r).sum(0)
        p = z + p * (rz_new / (rz + 1e-16))
        rz = rz_new
    return x_val @ w


def build_market_features(days):
    t0 = time.monotonic()
    cols = ["category", "item_id", "price", "title", "item_age_days", "pctr", "g", "day"]
    df = pl.concat([pl.read_parquet(CACHE_DIR / f"d{i}.parquet", columns=cols) for i in days])
    appeal = pl.concat(
        [pl.read_parquet(CACHE_DIR / f"features{i}.parquet", columns=["appeal"]) for i in days]
    )["appeal"]
    df = df.with_columns(appeal)

    log_p = C("price").fill_null(0).clip(10, 1e8).log()
    log_age = C("item_age_days").log1p()
    cat_day = ["category", "day"]

    def center(x):
        return x - x.mean().over(cat_day)

    targets = (
        df.select(
            center(log_p).alias("price"),
            center(log_age).alias("age"),
            center(C("pctr")).alias("p"),
            C("appeal").clip(-3, 4),
        )
        .to_numpy()
        .astype(np.float32)
    )
    targets = np.nan_to_num(targets)

    names = df.select(C("title").fill_null("").str.to_lowercase().alias("t"))
    uniq = names.unique(maintain_order=True).with_row_index("j")
    mat_uniq = _build_title_csr(uniq["t"].to_list())
    row_map = names.join(uniq, on="t", maintain_order="left")["j"].to_numpy()
    x_mat = mat_uniq[row_map]
    del mat_uniq, names, uniq

    folds = df.select(C("item_id").hash(seed=234) % 2).to_series().to_numpy()
    oof = np.zeros_like(targets)
    for fold in range(2):
        oof[folds == fold] = _solve_cg_ridge(
            x_mat[folds != fold], targets[folds != fold], x_mat[folds == fold]
        )

    def rel_g(x):
        return x - x.mean().over(["day", "g"])

    merged = df.with_columns(
        *[pl.Series(f"s{j}", col) for j, col in enumerate(oof.T)],
        pl.Series("lp", targets[:, 0]),
        pl.Series("oa", targets[:, 1]),
    )
    price_resid = C("lp") - C("s0")
    out = merged.select(
        rel_g(price_resid).alias("discount"),
        rel_g(price_resid.abs()).alias("anomaly"),
        rel_g(C("oa") - C("s1")).alias("turnover"),
        rel_g(C("s2")).alias("reference"),
        rel_g(C("s3")).alias("generic"),
        rel_g(C("s0")).alias("worth"),
    ).cast(pl.Float32)

    for day in days:
        out.filter(df["day"] == day).write_parquet(CACHE_DIR / f"market{day}.parquet")
    print(f"[market] days={days} shape={x_mat.shape} ({time.monotonic() - t0:.1f}s)", flush=True)


@lru_cache(maxsize=300000)
def _hash_tok(token):
    return crc32(token.encode()) % 524288


def load_hashed_text_matrix(day):
    path = CACHE_DIR / f"smalltext{day}.npz"
    if path.exists():
        return sparse.load_npz(path)

    df = pl.read_parquet(CACHE_DIR / f"d{day}.parquet", columns=["title", "query"])
    indptr = [0]
    indices = []
    for q_str, t_str in zip(df["query"].to_list(), df["title"].to_list()):
        q_toks = tokenize_norm(q_str)
        t_toks = tokenize_norm(t_str)
        q_set = set(q_toks)
        t_set = set(t_toks)
        feats = {_hash_tok(w) for w in t_set}
        feats.update(_hash_tok(a + "_" + b) for a, b in zip(t_toks, t_toks[1:]))
        feats.update(_hash_tok("~" + w) for w in t_set & q_set)
        if q_toks and t_toks:
            feats.add(_hash_tok("#" + q_toks[0] + "^" + t_toks[0]))
            feats.add(_hash_tok("$" + t_toks[0]))
        indices.extend(sorted(feats))
        indptr.append(len(indices))

    mat = sparse.csr_matrix(
        (
            np.ones(len(indices), dtype=np.float32),
            np.array(indices, dtype=np.int32),
            np.array(indptr, dtype=np.int32),
        ),
        shape=(len(df), 524288),
    )
    sparse.save_npz(path, mat, compressed=False)
    return mat


def fit_distill_teacher(day):
    t0 = time.monotonic()
    a_mat = load_hashed_text_matrix(day)
    df = pl.read_parquet(
        CACHE_DIR / f"d{day}.parquet",
        columns=["g", "pctr", "title", "item_id", "price"],
    )
    g = df["g"].to_numpy()
    sizes = np.bincount(g)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]

    weights = df.select(pl.len().over("item_id").cast(pl.Float32).pow(-0.65)).to_series().to_numpy()
    w_sum = np.add.reduceat(weights, starts)[g]

    def weighted_center(vec):
        return weights * (vec - np.add.reduceat(vec * weights, starts)[g] / w_sum)

    p_adj = adjust_pctr(C("pctr"))
    z_p = (p_adj - p_adj.mean().over("g")) / (p_adj.std(ddof=0).over("g") + 0.006)
    y = df.select(z_p.clip(-2.5, 3.5)).to_series().to_numpy().astype(np.float32)

    at = a_mat.T.tocsr()
    reg = 67.0
    diag = at @ weights + reg
    coef = np.zeros(a_mat.shape[1], dtype=np.float32)
    resid = at @ weighted_center(y)
    z_dir = resid / diag
    rz = z_dir @ resid
    for _ in range(10):
        hz = at @ weighted_center(a_mat @ z_dir) + reg * z_dir
        step = rz / (z_dir @ hz + 1e-14)
        coef += step * z_dir
        resid -= step * hz
        h = resid / diag
        rz_new = resid @ h
        z_dir = h + (rz_new / (rz + 1e-14)) * z_dir
        rz = rz_new

    np.save(CACHE_DIR / f"teacher{day}.npy", coef)
    print(f"[distill] day={day} ({time.monotonic() - t0:.1f}s)", flush=True)


def score_distill_day(day):
    x_mat = load_hashed_text_matrix(day)
    n_teachers = min(3, day - 1)
    coefs = np.column_stack([np.load(CACHE_DIR / f"teacher{i}.npy") for i in range(n_teachers)])
    preds = x_mat @ coefs
    g = pl.read_parquet(CACHE_DIR / f"d{day}.parquet", columns=["g"])["g"].to_numpy()
    sizes = np.bincount(g)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    centered = preds - (np.add.reduceat(preds, starts, axis=0) / sizes[:, None])[g]
    np.save(CACHE_DIR / f"teachscore{day}.npy", centered.astype(np.float32))


def _load_item_snapshot(day):
    df = pl.read_parquet(
        CACHE_DIR / f"d{day}.parquet",
        columns=["item_id", "price", "pctr", "day", "g"],
    )
    p_adj = adjust_pctr(C("pctr"))
    z_p = (p_adj - p_adj.mean().over("g")) / (p_adj.std(ddof=0).over("g") + 0.006)
    return df.select(
        C("item_id").hash().alias("id"),
        C("price").clip(10, 1e9).log().alias("price"),
        C("day"),
        z_p.alias("z"),
    )


def build_item_history(day, n_train_days):
    cur = _load_item_snapshot(day).with_row_index("index")
    ref = pl.concat([_load_item_snapshot(k) for k in range(n_train_days)])
    joined = cur.join(ref, on="id", suffix="2")
    agg = joined.group_by("index").agg(
        C("price2").mean().alias("prior"),
        C("z2").filter(C("day2") < 3).mean().alias("prior_z"),
    )
    out = (
        cur.select("index", "price")
        .join(agg, on="index", how="left", maintain_order="left")
        .select(
            C("prior_z"),
            (C("price") - C("prior")).clip(-1.5, 1.5).alias("bargain"),
        )
        .cast(pl.Float32)
    )
    out.write_parquet(CACHE_DIR / f"ads{day}_{n_train_days}.parquet")


def _load_guide_frame(day):
    feats = pl.concat(
        [pl.read_parquet(CACHE_DIR / f"{k}{day}.parquet") for k in ("features", "intent", "kin", "shape")],
        how="horizontal",
    )
    meta = pl.read_parquet(
        CACHE_DIR / f"d{day}.parquet",
        columns=["price", "g", "query", "user_logcat_view_share_7d"],
    ).select(
        "g",
        C("price").log1p().alias("absprice"),
        C("query").fill_null("").str.len_chars().alias("qlen"),
        C("user_logcat_view_share_7d"),
    )
    return feats.select("fixed", *GUIDE_COLS).hstack(meta).cast(pl.Float32)


def build_guide_features(n_early_days, target_days):
    # регрессия на ранний относительный pctr без самого pctr во входах
    train_df = pl.concat([_load_guide_frame(i) for i in range(n_early_days)])
    feat_cols = [col for col in train_df.columns if col not in ("g", "fixed")]
    ds = lgb.Dataset(
        train_df.select(feat_cols).to_numpy(),
        label=train_df["fixed"].to_numpy().clip(-3, 4),
        feature_name=feat_cols,
        categorical_feature=["category"],
    )
    params = dict(
        objective="regression",
        metric="None",
        learning_rate=0.098,
        num_leaves=26,
        lambda_l2=25,
        min_data_in_leaf=400,
        feature_fraction=0.86,
        seed=558,
        max_bin=96,
        force_col_wise=True,
        deterministic=True,
        verbosity=-1,
        num_threads=THREADS,
    )
    bst = lgb.train(params, ds, num_boost_round=147)
    del train_df, ds
    gc.collect()

    for day in target_days:
        val_df = _load_guide_frame(day)
        preds = bst.predict(val_df.select(feat_cols).to_numpy(), num_threads=THREADS)
        tmp = val_df.select("g", "fixed").with_columns(pl.Series("z", preds))
        centered = C("z") - C("z").mean().over("g")
        out = tmp.select(
            centered.alias("guide"),
            (C("fixed") - centered).alias("resid"),
        ).cast(pl.Float32)
        out.write_parquet(CACHE_DIR / f"leanref{day}.parquet")


def run_market_features():
    for day in TRAIN_DAYS:
        build_market_features([day])
    build_market_features(list(TEST_DAYS))

    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(2, THREADS), mp_context=ctx) as pool:
        list(pool.map(fit_distill_teacher, range(3)))
        list(pool.map(score_distill_day, [2, 3, 4, *TEST_DAYS]))

    for day in TEST_DAYS:
        build_item_history(day, 5)
    for day, n_tr in [(2, 1), (3, 2), (4, 3), (4, 4)]:
        build_item_history(day, n_tr)

    build_guide_features(3, [4, *TEST_DAYS])
    build_guide_features(1, [2])
    build_guide_features(2, [3])
