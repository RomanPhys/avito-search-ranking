import math
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from multiprocessing import get_context

import numpy as np
import polars as pl

from src.config import ALL_DAYS, CACHE_DIR, THREADS
from src.text_utils import (
    adjust_pctr,
    char_trigrams,
    extract_words,
    norm_token,
    stem_word,
    tokenize_norm,
)

C = pl.col


def _gmean(x):
    return x.mean().over("g")


def _grel(x):
    return x - _gmean(x)


def _gstd(x):
    return x.std(ddof=0).over("g")


def _gz(x, eps):
    return _grel(x) / (_gstd(x) + eps)


def _lexical_scores(query, titles):
    q_toks = extract_words(query)
    q_roots = sorted(set(map(stem_word, q_toks)))
    q_grams = sorted(char_trigrams(q_toks))

    t_toks = [extract_words(t) for t in titles]
    n = len(t_toks)
    mean_len = sum(map(len, t_toks)) / n or 1.0

    root_sets = [set(map(stem_word, t)) for t in t_toks]
    root_df = Counter(w for s in root_sets for w in s)
    root_idf = {w: math.log((n + 1) / (root_df[w] + 0.5)) for w in q_roots}

    gram_sets = [char_trigrams(t) for t in t_toks]
    gram_df = Counter(u for s in gram_sets for u in s)
    gram_w = {u: 1.0 / math.sqrt(max(1, gram_df[u])) for u in q_grams if gram_df[u]}

    rows = []
    for toks, roots, grams in zip(t_toks, root_sets, gram_sets):
        hit = sum(root_idf[w] for w in q_roots if w in roots)
        bm25 = 2.2 * hit / (1.0 + 1.2 * (0.25 + 0.75 * len(toks) / mean_len))
        soft = sum(gram_w[u] for u in gram_w if u in grams) / max(1, len(q_grams)) ** 0.5
        soft /= ((3.0 + len(grams)) / (3.0 + len(q_grams))) ** 0.25
        prec = len(set(toks) & set(q_toks)) / max(1, len(toks))
        rows.append((bm25, soft, prec))
    return rows


def build_base_features(day):
    t0 = time.monotonic()
    df = pl.read_parquet(CACHE_DIR / f"d{day}.parquet").drop("target", strict=False)
    sizes = np.bincount(df["g"].to_numpy())
    queries = df["query"].to_list()
    titles = df["title"].to_list()

    txt_arr = np.empty((len(df), 3), dtype=np.float32)
    pos = 0
    for sz in sizes:
        end = pos + int(sz)
        txt_arr[pos:end] = _lexical_scores(queries[pos], titles[pos:end])
        pos = end

    txt_df = pl.DataFrame(txt_arr, schema=["bm", "soft", "precision"], orient="row")

    log_price = C("price").log1p()
    price_gap = log_price - log_price.median().over("g")
    budget_dist = C("price_vs_user_logcat_median_7d").abs().clip(0, 4)
    log_age = C("item_age_days").log1p()
    p = C("pctr")

    cv = (_gstd(p) / (_gmean(p) + 1e-5)).clip(0.08, 0.55)
    appeal = _gz(p, 0.0001) * (cv / 0.28).sqrt()
    lex_match = (_gz(C("bm"), 0.4) + _gz(C("soft"), 0.12)) * 0.5
    rel_prec = _grel(C("precision"))

    out = (
        df.hstack(txt_df)
        .select(
            appeal.alias("appeal"),
            (-_gz(budget_dist, 0.25)).alias("budget"),
            C("user_item_views_7d").fill_null(0).clip(0, 5).alias("returning"),
            (-_gz(log_age, 0.45)).alias("fresh"),
            price_gap.clip(-4, 4).alias("price"),
            lex_match.alias("match"),
            (rel_prec - 0.23 * lex_match).alias("detail"),
            C("category"),
            _gmean(p).alias("avg_p"),
            _gstd(log_price).alias("dispersion"),
            p,
        )
        .cast(pl.Float32)
    )
    out.write_parquet(CACHE_DIR / f"features{day}.parquet")
    print(f"[base] day={day} rows={len(df)} ({time.monotonic() - t0:.1f}s)", flush=True)


def _intent_scores(query, titles):
    q_norm = tuple(map(norm_token, extract_words(query)))
    q_set = set(q_norm)
    t_norms = [tuple(map(norm_token, extract_words(t))) for t in titles]
    t_sets = [set(t) for t in t_norms]
    n = len(t_sets)

    df_cnt = Counter(w for s in t_sets for w in s)
    common_w = {w: math.log1p(v) for w, v in df_cnt.items()}
    q_w = {
        u: (0.5 + math.log((n + 1) / (df_cnt[u] + 1))) * (1.5 if u.isnumeric() else 1.0)
        for u in q_set
    }
    q_sum = sum(q_w.values()) or 1.0

    rows = []
    for toks, t_set in zip(t_norms, t_sets):
        matched = q_set & t_set
        early = sum(q_w[k] / (1.0 + 0.25 * toks.index(k)) for k in matched) / q_sum
        extra = t_set - q_set
        typical = sum(common_w[k] for k in extra) / max(1, len(extra)) / math.log1p(n)
        signal = (sum(q_w[k] for k in matched) / q_sum) ** 2 / (1.0 + 0.09 * len(extra))
        exact_prefix = float(bool(q_norm) and toks[: len(q_norm)] == q_norm)
        rows.append((early, typical, signal, len(toks), exact_prefix))
    return rows


def build_intent_features(day):
    t0 = time.monotonic()
    df = pl.read_parquet(CACHE_DIR / f"d{day}.parquet").drop("target", strict=False)
    sizes = np.bincount(df["g"].to_numpy())
    queries = df["query"].to_list()
    titles = df["title"].to_list()

    arr = np.empty((len(df), 5), dtype=np.float32)
    pos = 0
    for sz in sizes:
        end = pos + int(sz)
        arr[pos:end] = _intent_scores(queries[pos], titles[pos:end])
        pos = end

    df = df.hstack(
        pl.DataFrame(arr, schema=["first", "typical", "signal", "length", "exact"], orient="row")
    )

    p_adj = adjust_pctr(C("pctr"))
    cv = (_gstd(p_adj) / (_gmean(p_adj) + 1e-5)).clip(0.08, 0.55)
    fixed_z = _gz(p_adj, 0.0001) * (cv / 0.28).sqrt()

    log_price = C("price").log1p()
    hist_cat = C("user_logcat_views_7d").fill_null(0).log1p()
    lp_user = C("price_vs_user_logcat_median_7d")
    title_copies = pl.len().over("g", "title")
    item_hours = C("user_item_hours_since_view")

    # референсная цена по релевантным тайтлам, чтобы аксессуары не сбивали медиану
    rel_w = (3.0 * C("signal")).exp()
    ref_price = (log_price * rel_w).sum().over("g") / rel_w.sum().over("g")
    fair_gap = log_price - ref_price

    out = df.select(
        fixed_z.alias("fixed"),
        (C("pctr") - p_adj).alias("flip"),
        p_adj.alias("raw_fixed"),
        (p_adj - p_adj.max().over("g")).alias("headroom"),
        cv.alias("cv"),
        _gz(C("first"), 0.18).alias("front"),
        _gz(C("signal"), 0.08).alias("literal"),
        _grel(C("length")).alias("length"),
        _grel(C("typical")).alias("typical"),
        C("exact"),
        (-_gz(fair_gap.abs(), 0.23)).alias("fair"),
        _grel(hist_cat).alias("active"),
        hist_cat.alias("freq_cat"),
        (item_hours - C("user_logcat_hours_since_view")).alias("since"),
        lp_user.clip(-5, 5).alias("signed"),
        (
            C("user_item_views_7d").fill_null(0).log1p()
            / (item_hours.fill_null(0) + 5.0).pow(0.25)
        ).alias("recent"),
        title_copies.alias("copies"),
        C("user_known").alias("known"),
        pl.len().over("g").alias("size"),
        C("item_age_days").log1p().alias("old"),
    ).cast(pl.Float32)

    out.write_parquet(CACHE_DIR / f"intent{day}.parquet")
    print(f"[intent] day={day} rows={len(out)} ({time.monotonic() - t0:.1f}s)", flush=True)


def build_shape_features(day):
    df = pl.read_parquet(
        CACHE_DIR / f"d{day}.parquet",
        columns=["g", "price", "title", "user_logcat_views_7d", "item_age_days"],
    )

    title = C("title").fill_null("")
    price = C("price").fill_null(0)
    roundness = (
        pl.when(price < 10).then(-2.0)
        .when(price % 1000 == 0).then(4.0)
        .when(price % 100 == 0).then(3.0)
        .when(price % 50 == 0).then(2.0)
        .when(price % 10 == 0).then(1.0)
        .otherwise(0.0)
    )
    log_age = C("item_age_days").clip(0.1, 4000).log()
    in_cat_mask = C("user_logcat_views_7d").fill_null(0) > 0

    out = df.select(
        _grel(roundness).alias("rounded"),
        _grel((price % 10 == 9).cast(pl.Float32)).alias("ending"),
        _grel(title.str.count_matches(r"[А-ЯA-Z]") / (1 + title.str.len_chars())).alias("caps"),
        _grel(title.str.len_chars().cast(pl.Float32).log1p()).alias("chars"),
        _grel(title.str.count_matches(r"\d+") / (1 + title.str.len_chars())).alias("spec"),
        _grel(in_cat_mask.cast(pl.Float32)).alias("in_cat"),
        (log_age - log_age.median().over("g")).abs().alias("odd_age"),
        (C("item_age_days") < 2.0).cast(pl.Float32).alias("newday"),
    ).cast(pl.Float32)

    out.write_parquet(CACHE_DIR / f"shape{day}.parquet")


def _kin_group(q_toks, t_toks, corpus_freq, log_price, seen, appeal):
    n = len(t_toks)
    vocab = {w: idx for idx, w in enumerate(sorted(set(chain.from_iterable(t_toks)).union(q_toks)))}
    if not vocab:
        return np.zeros((n, 9), dtype=np.float32)

    bow = np.zeros((n, len(vocab)), dtype=np.float32)
    for row_i, toks in enumerate(t_toks):
        for w in toks:
            bow[row_i, vocab[w]] = 1.0

    idf = np.array(
        [max(1.0, math.log(1200000.0 / (corpus_freq[w] + 2))) for w in vocab],
        dtype=np.float32,
    )
    q_mask = np.array([w in q_toks for w in vocab], dtype=np.float32)
    num_mask = np.array([w.isdigit() for w in vocab], dtype=np.float32)

    qw = idf * q_mask
    row_w = bow @ idf
    covered = bow @ qw
    prec = covered / (row_w + 1.5)
    recall = covered / (qw.sum() + 0.1)
    num_match = (bow @ (num_mask * q_mask)) / max((num_mask * q_mask).sum(), 1.0)
    anchor = bow[:, vocab[q_toks[0]]] if q_toks else np.zeros(n, dtype=np.float32)

    normed = bow * np.sqrt(idf)[None, :] / np.sqrt(row_w[:, None] + 0.01)
    sim = np.clip(normed @ normed.T, 0.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    sim3 = sim ** 3
    mass = sim3.sum(axis=1)

    cheap = (sim3 @ log_price - mass * log_price) / (mass + 0.35)
    nearby = (sim3 @ appeal - mass * appeal) / (mass + 0.70)
    center = sim.mean(axis=1)
    u_seen = seen / np.maximum(1.0, seen.sum())
    affinity = sim @ u_seen

    strength = np.exp(4.5 * recall + 2.0 * prec)
    strength /= strength.sum()
    price_agree = np.exp(-np.abs(log_price[:, None] - log_price[None, :]) / 0.65)
    intent = price_agree @ strength

    return np.column_stack([recall, prec, num_match, anchor, cheap, nearby, center, affinity, intent])


def build_kin_features(day):
    t0 = time.monotonic()
    df = pl.read_parquet(
        CACHE_DIR / f"d{day}.parquet",
        columns=["price", "item_age_days", "title", "query", "user_item_views_7d", "g"],
    )
    appeal = (
        pl.read_parquet(CACHE_DIR / f"features{day}.parquet", columns=["appeal"])["appeal"]
        .to_numpy()
        .clip(-3, 4)
    )
    titles = list(map(tokenize_norm, df["title"].to_list()))
    corpus_freq = Counter(chain.from_iterable(titles))
    queries = df["query"].to_list()
    log_price = np.log(df["price"].fill_null(0).to_numpy().clip(10, 1e8)).astype(np.float32)
    seen = df["user_item_views_7d"].fill_null(0).to_numpy().clip(0, 1).astype(np.float32)

    out_arr = np.empty((len(df), 9), dtype=np.float32)
    pos = 0
    for sz in np.bincount(df["g"].to_numpy()):
        end = pos + int(sz)
        out_arr[pos:end] = _kin_group(
            tokenize_norm(queries[pos]),
            titles[pos:end],
            corpus_freq,
            log_price[pos:end],
            seen[pos:end],
            appeal[pos:end],
        )
        pos = end

    names = [
        "recall", "precision", "numbers", "anchor",
        "cheap", "nearby", "center", "affinity", "intent",
    ]
    tmp = pl.DataFrame(out_arr, schema=names, orient="row").with_columns(df["g"])
    centered = tmp.select(*[_grel(C(col)).alias(col) for col in names])
    centered.write_parquet(CACHE_DIR / f"kin{day}.parquet")
    print(f"[kin] day={day} ({time.monotonic() - t0:.1f}s)", flush=True)


def run_listing_features():
    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(5, THREADS), mp_context=ctx) as pool:
        list(pool.map(build_base_features, ALL_DAYS))
    with ProcessPoolExecutor(max_workers=min(3, THREADS), mp_context=ctx) as pool:
        list(pool.map(build_intent_features, ALL_DAYS))
    for day in ALL_DAYS:
        build_shape_features(day)
    with ProcessPoolExecutor(max_workers=min(3, THREADS), mp_context=ctx) as pool:
        list(pool.map(build_kin_features, ALL_DAYS))
