import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from multiprocessing import get_context

import numpy as np
import polars as pl

from src.config import CACHE_DIR, TEST_DAYS, THREADS
from src.text_utils import tokenize_norm

SERIES_PENALTY = 0.37


def _title_sim_matrix(grp_titles, corpus_freq):
    vocab = {w: j for j, w in enumerate(sorted(set(chain.from_iterable(grp_titles))))}
    if not vocab:
        return None

    bow = np.zeros((len(grp_titles), len(vocab)), dtype=np.float32)
    for j, toks in enumerate(grp_titles):
        for w in toks:
            bow[j, vocab[w]] = 1.0

    idf = np.array(
        [max(1.0, np.log(1.2e6 / (corpus_freq[w] + 2))) for w in vocab],
        dtype=np.float32,
    )
    normed = bow * np.sqrt(idf) / (bow @ idf + 0.1)[:, None] ** 0.5
    sim = (normed @ normed.T).clip(0.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    return sim


def build_neighbors(day):
    t0 = time.monotonic()
    df = pl.read_parquet(CACHE_DIR / f"d{day}.parquet", columns=["g", "title", "price"])
    titles = list(map(tokenize_norm, df["title"].to_list()))
    corpus_freq = Counter(chain.from_iterable(titles))
    log_p = np.log(df["price"].to_numpy().clip(6, 1e8)).astype(np.float32)
    pctr_z = pl.read_parquet(CACHE_DIR / f"intent{day}.parquet", columns=["fixed"])["fixed"].to_numpy().clip(-3, 4)
    lex_m = pl.read_parquet(CACHE_DIR / f"features{day}.parquet", columns=["match"])["match"].to_numpy().clip(-3, 4)

    cols = np.zeros((len(df), 3), dtype=np.float32)
    pos = 0
    for sz in np.bincount(df["g"].to_numpy()):
        lo, hi = pos, pos + int(sz)
        pos = hi
        sl = slice(lo, hi)
        sim = _title_sim_matrix(titles[sl], corpus_freq)
        if sim is None:
            continue

        x = log_p[sl]
        p_diff = x[:, None] - x[None, :]
        p_kern = np.exp(-np.abs(p_diff) / 0.50)
        np.fill_diagonal(p_kern, 0.0)

        w_price = p_kern / (p_kern.sum(1, keepdims=True) + 1.5)
        w_joint = np.sqrt(p_kern) * sim
        w_joint /= w_joint.sum(1, keepdims=True) + 0.65

        m_diff = lex_m[sl][:, None] - lex_m[sl][None, :]
        better = (p_diff < -0.08) & (m_diff >= -0.10)
        sim2 = sim ** 2
        up = (sim2 * better).sum(1)
        down = (sim2 * better.T).sum(1)

        cols[sl, 0] = w_price @ pctr_z[sl]
        cols[sl, 1] = w_joint @ pctr_z[sl]
        cols[sl, 2] = np.log1p(up) - np.log1p(down)

    pl.DataFrame(cols, schema=["by_price", "by_both", "advantage"], orient="row").write_parquet(
        CACHE_DIR / f"neighbors{day}.parquet"
    )
    print(f"[neighbors] day={day} ({time.monotonic() - t0:.1f}s)", flush=True)


def build_series(day):
    t0 = time.monotonic()
    df = pl.read_parquet(
        CACHE_DIR / f"d{day}.parquet",
        columns=["g", "title", "price", "item_age_days"],
    )
    titles = list(map(tokenize_norm, df["title"].to_list()))
    corpus_freq = Counter(chain.from_iterable(titles))
    log_p = np.log(df["price"].to_numpy().clip(6, 1e8)).astype(np.float32)
    age_sec = df["item_age_days"].to_numpy() * 86400.0

    out = np.zeros((len(df), 4), dtype=np.float32)
    pos = 0
    for sz in np.bincount(df["g"].to_numpy()):
        lo, hi = pos, pos + int(sz)
        pos = hi
        sl = slice(lo, hi)

        gap = np.abs(age_sec[sl, None] - age_sec[sl][None, :])
        np.fill_diagonal(gap, 1e12)
        out[sl, 0] = gap.min(1)

        sim = _title_sim_matrix(titles[sl], corpus_freq)
        if sim is None:
            continue

        p_diff = np.abs(log_p[sl, None] - log_p[sl][None, :])
        p_kern = np.exp(-p_diff / 0.50)
        np.fill_diagonal(p_kern, 0.0)

        # штраф за пачки похожих объявлений с близким временем публикации
        kernel = (0.20 + 0.80 * sim) * (0.35 + 0.65 * p_kern)
        out[sl, 1] = np.log1p((np.exp(-gap / 1800.0) * kernel).sum(1))
        out[sl, 2] = np.log1p((sim * np.exp(-p_diff / 0.03)).sum(1))
        out[sl, 3] = np.log1p((sim > 0.85).sum(1))

    pl.DataFrame(
        out,
        schema=["min_gap_seconds", "series", "same_price", "similar_title"],
        orient="row",
    ).write_parquet(CACHE_DIR / f"series{day}.parquet")
    print(f"[series] day={day} ({time.monotonic() - t0:.1f}s)", flush=True)


def run_context_features():
    days = [2, 3, 4, *TEST_DAYS]
    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(3, THREADS), mp_context=ctx) as pool:
        list(pool.map(build_neighbors, days))
        list(pool.map(build_series, days))
