import gc
from functools import lru_cache

import numpy as np
import polars as pl

from src.config import CACHE_DIR, TEST_DAYS
from src.fe_context import SERIES_PENALTY
from src.models import (
    concat_datasets,
    train_listwise_lgbm,
    train_listwise_mlp,
    train_pointwise_ce_lgbm,
    train_propensity_lgbm,
)

C = pl.col

BASE_COLS = [
    "appeal", "budget", "returning", "fresh", "price",
    "match", "detail", "category", "avg_p", "dispersion",
]
TEXT_COLS = BASE_COLS + [
    "front", "typical", "length", "fair", "active",
    "recent", "known", "raw_fixed", "cv",
]
EVENT_COLS = [
    "dp", "trust", "time", "eq", "cnt", "level", "spread",
    "outlier", "earlier", "elapsed", "crest", "bottom", "priority", "share",
]
EXTRA_COLS = ["original", "p2", "error", "earliest", "times", "confidence", "order", "lift"]
AUX_COLS = ["dp", "trust", "time", "eq", "cnt", "spread", "outlier", "earlier", "elapsed", "width", "priority"]
ROAD_COLS = [
    "firstd", "firstz", "firstt", "firsto", "peak", "maxz", "floor",
    "persistence", "delayed", "wait", "gap", "prevd", "prevt", "prevz",
    "late", "early", "frac",
]
MARKET_COLS = ["discount", "anomaly", "turnover", "reference", "generic", "worth"]
KIN_COLS = ["precision", "numbers", "anchor", "cheap", "center", "affinity", "intent", "recall", "nearby"]

POINT_COLS = [
    "appeal", "match", "price", "budget", "fresh", "category", "avg_p", "dispersion",
    "raw_fixed", "cv", "front", "length", "typical", "recent", "active", "fair", "returning",
    "recall", "precision", "numbers", "anchor", "cheap", "nearby", "center", "affinity",
    "intent", "worth", "anomaly", "generic", "discount",
    "time", "trust", "eq", "cnt", "spread", "outlier", "earlier", "elapsed", "width",
    "priority", "peak", "firstz", "firstt", "persistence", "delayed", "prevz", "gap", "dp",
    "rewrite", "prior_query", "other_price", "other_terms", "peer_price", "peer_words",
    "own_both", "proxy", "shared",
    "rounded", "ending", "caps", "chars", "spec",
]


@lru_cache(maxsize=10)
def active_query_mask(day):
    if day >= 5:
        return None
    df = pl.read_parquet(CACHE_DIR / f"d{day}.parquet", columns=["target", "g"])
    return df.select(C("target").sum().over("g") > 0).to_series()


def _day_query_weights(batches):
    # дням 3-4 даем вес 3x, там распределение pctr ближе к тесту
    w = np.repeat(
        [1.0 if i < 3 else 3.0 for i in range(len(batches))],
        [len(b[2]) for b in batches],
    )
    return w / w.mean()


def _load_paired_day(day, mode="1_42", only_repeats=False):
    meta_cols = ["row_id", "g"] + (["target"] if day < 5 else [])
    meta = pl.read_parquet(CACHE_DIR / f"d{day}.parquet", columns=meta_cols)
    parts = [
        pl.read_parquet(CACHE_DIR / f"features{day}.parquet"),
        pl.read_parquet(CACHE_DIR / f"intent{day}.parquet"),
        pl.read_parquet(CACHE_DIR / f"event{mode}_{day}.parquet"),
    ]
    df = pl.concat(parts, how="horizontal").with_columns((C("crest") - C("bottom")).alias("width"))

    if only_repeats:
        keep = df["dp"].is_not_null()
    elif day < 5:
        keep = active_query_mask(day)
    else:
        keep = None

    if keep is not None:
        df = df.filter(keep)
        meta = meta.filter(keep)

    sizes = np.bincount(meta["g"].to_numpy())
    y = meta["target"].to_numpy() if day < 5 else None
    return df, y, sizes[sizes > 0], meta["row_id"].to_numpy()


def _load_full_day(day, mode="1_42"):
    df, y, sizes, row_ids = _load_paired_day(day, mode=mode)
    extra_tables = [
        pl.read_parquet(CACHE_DIR / f"market{day}.parquet"),
        pl.read_parquet(CACHE_DIR / f"path{mode}_{day}.parquet"),
        pl.read_parquet(CACHE_DIR / f"kin{day}.parquet"),
    ]
    mask = active_query_mask(day)
    for tbl in extra_tables:
        df = df.hstack(tbl.filter(mask) if mask is not None else tbl)
    return df, y, sizes, row_ids


def _load_repeat_subset(day, with_path=False):
    df, y, sizes, row_ids = _load_paired_day(day, mode="1_42", only_repeats=True)
    if with_path:
        keep = pl.read_parquet(CACHE_DIR / f"event1_42_{day}.parquet", columns=["dp"])["dp"].is_not_null()
        path_df = pl.read_parquet(CACHE_DIR / f"path1_42_{day}.parquet").filter(keep)
        df = df.hstack(path_df)
    return df, y, sizes, row_ids


def _load_point_day(day, mode="1_42", only_active=False):
    meta_cols = ["g", "row_id"] + (["target"] if day < 5 else [])
    meta = pl.read_parquet(CACHE_DIR / f"d{day}.parquet", columns=meta_cols)
    prefixes = ["features", "intent", "market", "kin", "shape"] + [
        f"{p}{mode}_" for p in ("event", "path", "session", "social")
    ]
    df = pl.concat([pl.read_parquet(CACHE_DIR / f"{p}{day}.parquet") for p in prefixes], how="horizontal")
    df = df.with_columns((C("crest") - C("bottom")).alias("width")).select(POINT_COLS)

    if day < 5 and only_active:
        mask = active_query_mask(day)
        df = df.filter(mask)
        meta = meta.filter(mask)

    sizes = np.bincount(meta["g"].to_numpy())
    y = meta["target"].to_numpy() if day < 5 else None
    return df, y, sizes[sizes > 0], meta["row_id"].to_numpy()


def _propensity_correction(n_train_days, val_batch, extra_cols, with_path):
    batches = [_load_repeat_subset(i, with_path=with_path) for i in range(n_train_days)]
    tr = concat_datasets(batches)
    row_w = np.repeat([1 if i < 3 else 3 for i in range(n_train_days)], [len(b[0]) for b in batches])
    base_feats = BASE_COLS + ["known", "size"]

    has_repeat = val_batch[0]["dp"].is_not_null()
    val_sub = (val_batch[0].filter(has_repeat), None, None, None)
    p0 = train_propensity_lgbm(tr, val_sub, base_feats, row_w, seed=75)
    p1 = train_propensity_lgbm(tr, val_sub, base_feats + extra_cols, row_w, seed=75)

    out = np.zeros(len(val_batch[0]), dtype=float)
    out[has_repeat.to_numpy()] = np.clip(p1 - p0, -2.8, 5.4)
    return out


def _read_postproc_terms(day, n_train_days, modes):
    mask = active_query_mask(day)

    def load_stacked(prefix, cols):
        chunks = []
        for m in modes:
            part = pl.read_parquet(CACHE_DIR / f"{prefix}{m}_{day}.parquet", columns=cols)
            chunks.append(part.filter(mask) if mask is not None else part)
        return pl.concat(chunks)

    sess = load_stacked("session", ["rewrite", "prior_query", "other_price", "other_terms"])
    soc = load_stacked("social", ["peer_price", "peer_words", "own_price", "own_words", "proxy", "shared"])
    evt = load_stacked("event", ["trust", "cnt", "time", "dp", "original"])

    ads = pl.read_parquet(CACHE_DIR / f"ads{day}_{n_train_days}.parquet", columns=["prior_z", "bargain"])
    teacher = np.load(CACHE_DIR / f"teachscore{day}.npy")[:, : min(n_train_days, 3)].mean(1)
    neigh = pl.read_parquet(CACHE_DIR / f"neighbors{day}.parquet")
    guide = pl.read_parquet(CACHE_DIR / f"leanref{day}.parquet", columns=["guide"])
    series = pl.read_parquet(CACHE_DIR / f"series{day}.parquet", columns=["series"])

    if mask is not None:
        m_np = mask.to_numpy()
        ads = ads.filter(mask)
        teacher = teacher[m_np]
        neigh = neigh.filter(mask)
        guide = guide.filter(mask)
        series = series.filter(mask)

    joined = sess.hstack(soc).hstack(evt)

    def val(name):
        return joined[name].fill_null(0).to_numpy()

    terms = (
        0.55 * val("rewrite")
        + 0.35 * val("prior_query")
        + 0.58 * val("other_price")
        + 0.30 * val("other_terms")
    )
    co = 0.50 * val("peer_price") + 0.50 * val("peer_words")
    near = 0.50 * val("own_price") + 0.50 * val("own_words")
    rise = 0.45 * (val("proxy") + val("shared"))

    trust = val("trust")
    dt = val("time")
    conf = (trust >= 2) * np.where((trust == 3) | (val("cnt") > 1), 1.0, 0.65)
    latency = np.clip(dt / 40.0, 0.05, 1.0) * np.where(dt > 3600, 0.6, 1.0)
    flat = conf * latency * np.maximum(0.0, 1.0 - 2.0 * val("proxy"))

    prior = (
        0.14 * ads["prior_z"].fill_null(0).to_numpy().clip(-2.0, 3.0)
        - 0.45 * ads["bargain"].fill_null(0).to_numpy().clip(-0.8, 0.8)
    )
    ctx_corr = (
        0.25 * (neigh["by_price"] + neigh["by_both"]).to_numpy()
        + 0.04 * neigh["advantage"].to_numpy()
        + 0.11 * guide["guide"].to_numpy()
        - SERIES_PENALTY * series["series"].to_numpy()
    )

    # срез ложного скачка dp при переходе исходного pctr через границы 0.23 / 0.28
    pctr_edge_fix = (
        (evt["trust"].fill_null(0).to_numpy() >= 2)
        & (evt["dp"].fill_null(0).to_numpy() > 0.035)
        & (np.abs(evt["original"].fill_null(1.0).to_numpy()) < 0.006)
    )

    n_modes = len(modes)
    return dict(
        terms=terms,
        co=co,
        near=near,
        rise=rise,
        flat=flat,
        prior=np.tile(prior, n_modes),
        teacher=np.tile(teacher, n_modes),
        context=np.tile(ctx_corr, n_modes),
        edge_fix=-0.90 * pctr_edge_fix.astype(float),
    )


def fit_and_predict(n_train_days, target_days, modes=("1_42",)):
    train_batches = [_load_full_day(i) for i in range(n_train_days)]
    tr_full = concat_datasets(train_batches)
    q_weights = _day_query_weights(train_batches)
    val_single = concat_datasets([_load_full_day(d) for d in target_days])

    print(f"[fit] mlp train=0..{n_train_days - 1} target={target_days}", flush=True)
    mlp_pred = 0.5 * (
        train_listwise_mlp(tr_full, val_single, seed=64, width=48, activation_type="tanh", extended=True)
        + train_listwise_mlp(tr_full, val_single, seed=127, width=48, activation_type="relu", extended=True)
    )

    val_full = (
        val_single
        if len(modes) == 1 and modes[0] == "1_42"
        else concat_datasets([_load_full_day(d, m) for m in modes for d in target_days])
    )
    del train_batches, val_single
    gc.collect()

    print("[fit] listwise lgbm (pair, market, deep)", flush=True)
    pair_pred = train_listwise_lgbm(tr_full, val_full, BASE_COLS + EVENT_COLS, num_rounds=119, num_leaves=12, seed=47)
    mkt_cols = TEXT_COLS + EVENT_COLS + EXTRA_COLS + MARKET_COLS
    market_pred = train_listwise_lgbm(
        tr_full, val_full, mkt_cols, num_rounds=138, num_leaves=14, seed=15, query_weights=q_weights
    )
    deep_cols = (
        TEXT_COLS
        + ["turnover", "anomaly", "discount", "worth", "generic", "reference"]
        + KIN_COLS
        + AUX_COLS
        + ROAD_COLS
        + ["level", "p2", "original", "error", "lift"]
    )
    deep_pred = train_listwise_lgbm(
        tr_full, val_full, deep_cols, num_rounds=145, num_leaves=14, seed=230, query_weights=q_weights
    )
    del tr_full
    gc.collect()

    print("[fit] propensity lgbm", flush=True)
    delta_corr = _propensity_correction(n_train_days, val_full, AUX_COLS, with_path=False)
    path_corr = _propensity_correction(n_train_days, val_full, AUX_COLS + ROAD_COLS, with_path=True)

    base_score = (
        0.3 * pair_pred
        + 0.2 * market_pred
        + 0.2 * deep_pred
        + 0.3 * (np.tile(mlp_pred, len(modes)) + 0.5 * (delta_corr + path_corr))
    )
    y_val, sizes_val, row_ids_val = val_full[1], val_full[2], val_full[3]
    del val_full
    gc.collect()

    print("[fit] pointwise ce + active listwise lgbm", flush=True)
    pt_all_batches = [_load_point_day(i, only_active=False) for i in range(n_train_days)]
    pt_all_w = _day_query_weights(pt_all_batches)
    pt_all_tr = concat_datasets(pt_all_batches)
    del pt_all_batches
    pt_val = concat_datasets([_load_point_day(d, m, only_active=True) for m in modes for d in target_days])
    allrows_pred = train_pointwise_ce_lgbm(pt_all_tr, pt_val, POINT_COLS, pt_all_w)
    del pt_all_tr
    gc.collect()

    pt_act_batches = [_load_point_day(i, only_active=True) for i in range(n_train_days)]
    pt_act_w = _day_query_weights(pt_act_batches)
    pt_act_tr = concat_datasets(pt_act_batches)
    del pt_act_batches
    active_pred = train_listwise_lgbm(
        pt_act_tr, pt_val, POINT_COLS, num_rounds=155, num_leaves=14, seed=631, query_weights=pt_act_w
    )
    del pt_act_tr, pt_val
    gc.collect()

    parts = [_read_postproc_terms(d, n_train_days, modes) for d in target_days]
    post = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}

    prior = post["prior"] + 0.25 * post["teacher"]
    direct = base_score + post["terms"] + post["co"] + post["near"] + post["rise"] + prior
    blended = 0.64 * direct + 0.18 * (allrows_pred + active_pred + 2.0 * prior) - 0.55 * post["flat"]
    final_score = blended + post["context"] + post["edge_fix"]

    return final_score, y_val, sizes_val, row_ids_val


def predict_test():
    scores, _, _, row_ids = fit_and_predict(
        n_train_days=5,
        target_days=list(TEST_DAYS),
        modes=("1_42",),
    )
    return scores, row_ids
