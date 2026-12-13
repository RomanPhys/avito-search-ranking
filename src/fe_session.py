import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import polars as pl

from src.config import ALL_DAYS, CACHE_DIR, THREADS, VAL_SEEDS
from src.text_utils import adjust_pctr, tokenize_norm

C = pl.col

SESSION_COLS = [
    "g", "category", "location_id", "query", "title", "price",
    "user_known", "user_views_7d", "user_logcat_views_7d",
    "user_logcat_median_view_price_7d", "user_logcat_hours_since_view",
    "user_item_views_7d", "item_id", "item_age_days", "pctr",
]


def _extract_repeat_pairs(df, section=None):
    frame = df.with_row_index("i").select(
        "i",
        "item_id",
        "g",
        C("query").fill_null("").str.to_lowercase().str.strip_chars().hash().alias("q"),
        C("location_id").alias("loc"),
        C("user_views_7d").fill_null(-1).alias("v"),
        adjust_pctr(C("pctr")).alias("p"),
        C("pctr").alias("orig"),
        (C("item_age_days") * 86400).alias("a"),
        (C("user_logcat_hours_since_view") * 3600).alias("h"),
        C("user_known").fill_null(0).alias("known"),
        pl.len().over("g").alias("size"),
    )
    if section is not None:
        frame = frame.with_columns(pl.Series("section", section))

    keys = ["g", "g2"]
    join_keys = ["section", "item_id"] if section is not None else "item_id"
    pairs = frame.join(frame, on=join_keys, suffix="2").filter(C("a2") > C("a"))

    pairs = pairs.with_columns(
        (C("a2") - C("a")).alias("dt"),
        (C("p2") - C("p")).alias("dp"),
        (C("orig2") - C("orig")).alias("original"),
        pl.len().over(keys).alias("cnt"),
        (C("v") == C("v2")).alias("views"),
        (C("loc") == C("loc2")).alias("place"),
        (C("q") == C("q2")).alias("eq"),
    ).with_columns(
        C("dt").median().over(keys).alias("time"),
        C("dp").median().over(keys).alias("level"),
    )

    # сверка сдвига часов с последнего просмотра и возраста объявления
    clock_match = (
        (C("h2") - C("h") - C("time")).abs() < (3 + 0.00000015 * C("a"))
    ).fill_null(False)
    is_close = C("views") & (
        clock_match | (C("place") & (C("time") < 14400)) | (C("eq") & (C("time") < 900))
    )

    pairs = pairs.with_columns(
        (C("dp") - C("level")).alias("r"),
        clock_match.alias("clock"),
        is_close.alias("close"),
        (C("time") - C("dt")).abs().alias("error"),
    ).with_columns(
        C("r").abs().median().over(keys).alias("spread"),
        (C("views").cast(pl.Int8) + C("close").cast(pl.Int8) + C("clock").cast(pl.Int8)).alias("trust"),
        C("dp").rank("average", descending=True).over(keys).alias("order"),
    )

    conf = ((C("cnt").cast(pl.Float64) - 1) / 5).clip(0, 1)
    pairs = pairs.with_columns(
        (C("dp") - C("level") * conf).alias("lift"),
        (C("r") / (0.001 + C("spread"))).clip(-60, 60).alias("outlier"),
    ).with_columns(
        (
            (C("lift") - 0.002).clip(-0.012, 0.035) / (0.009 + C("spread")) ** 0.65
            + 0.42 * C("trust")
            + 0.13 * C("eq")
            + 0.07 * C("cnt").log()
            - 0.05 * C("time").log1p()
            - 0.22 * (C("time") < 5)
            - 0.2 * (C("error") > 60)
        ).alias("value")
    )
    return frame, pairs


def _load_repeat_pairs(day, parts, seed):
    df = pl.read_parquet(CACHE_DIR / f"d{day}.parquet").drop("target", strict=False)
    g = df["g"].to_numpy()
    section = np.random.default_rng(seed + day).integers(parts, size=g[-1] + 1)[g] if parts > 1 else None
    return _extract_repeat_pairs(df, section)


def build_events(day, parts=1, seed=42):
    frame, pairs = _load_repeat_pairs(day, parts, seed)

    main_sorted = pairs.sort(["i", "value", "g2"], descending=[False, True, False])
    before = (
        pairs.sort(["i2", "time", "g"])
        .group_by("i2")
        .agg(
            C("time").first().alias("elapsed"),
            C("close").first().alias("related"),
            C("lift").first().alias("earlier"),
            pl.len().alias("previous"),
        )
    )
    keep_cols = [
        "dp", "lift", "trust", "time", "eq", "cnt", "level",
        "spread", "outlier", "order", "p2", "original", "error",
    ]
    after = main_sorted.group_by("i").agg(
        *[C(col).first() for col in keep_cols],
        pl.len().alias("times"),
        C("time").min().alias("earliest"),
        C("dp").filter(C("close")).max().alias("crest"),
        C("dp").filter(C("close")).min().alias("bottom"),
    )

    out = (
        frame.select("i", "g")
        .join(after, on="i", how="left", maintain_order="left")
        .join(before, left_on="i", right_on="i2", how="left", maintain_order="left")
        .with_columns(
            C("dp").is_not_null().mean().over("g").alias("share"),
            C("trust").max().over("g").alias("confidence"),
            C("lift").rank("average", descending=True).over("g").alias("priority"),
        )
        .drop(["i", "g"])
        .cast(pl.Float32)
    )
    out.write_parquet(CACHE_DIR / f"event{parts}_{seed}_{day}.parquet")


def build_pathway(day, parts=1, seed=42):
    frame, pairs = _load_repeat_pairs(day, parts, seed)
    keys = ["g", "g2"]

    # снимаем линейный наклон изменения pctr относительно исходного уровня
    pairs = pairs.with_columns(
        (C("p") - C("p").median().over(keys)).alias("dx"),
        (C("r").abs() <= 2.5 * C("spread") + 0.00015).alias("fit"),
    ).with_columns(
        (
            (C("dx") * C("r") * C("fit")).sum().over(keys)
            / (0.0008 + (C("dx").pow(2) * C("fit")).sum().over(keys))
        ).alias("slope")
    ).with_columns(
        (C("lift") - C("slope") * C("dx")).alias("delta")
    ).with_columns(
        C("delta").abs().median().over(keys).alias("mad"),
        (C("cnt") / C("size")).alias("overlap"),
    ).with_columns(
        (C("delta") / (0.00009 + C("mad"))).clip(-300, 300).alias("snr"),
        (C("delta") / (0.004 + C("mad"))).clip(-9, 9).alias("rare"),
    )

    close_pairs = pairs.filter(C("close")).sort(["i", "time", "g2"])
    prev_agg = (
        close_pairs.sort(["i2", "time", "g"])
        .group_by("i2")
        .agg(
            C("delta").first().alias("prevd"),
            C("snr").first().alias("prevz"),
            C("time").first().alias("prevt"),
            C("overlap").first().alias("prevo"),
            C("rare").max().alias("beforepeak"),
        )
    )
    next_agg = close_pairs.group_by("i").agg(
        C("delta").first().alias("firstd"),
        C("snr").first().alias("firstz"),
        C("time").first().alias("firstt"),
        C("overlap").first().alias("firsto"),
        C("rare").max().alias("peak"),
        C("snr").max().alias("maxz"),
        C("rare").min().alias("floor"),
        C("rare").mean().alias("persistence"),
        C("delta").filter(C("time") > 35).first().alias("delayed"),
        C("time").filter(C("rare") > 1.3).first().alias("wait"),
        (C("rare") > 1.3).mean().alias("votes"),
    )

    out = (
        frame.select("i", "g")
        .join(prev_agg, left_on="i", right_on="i2", how="left", maintain_order="left")
        .join(next_agg, on="i", how="left", maintain_order="left")
        .with_columns(
            (C("peak") - C("peak").max().over("g")).alias("gap"),
            (C("firstt") - C("firstt").min().over("g")).alias("late"),
            (C("prevt") - C("prevt").min().over("g")).alias("early"),
            C("peak").is_not_null().mean().over("g").alias("frac"),
        )
        .drop(["i", "g"])
        .cast(pl.Float32)
    )
    out.write_parquet(CACHE_DIR / f"path{parts}_{seed}_{day}.parquet")


def find_query_pairs(df, parts, seed):
    grp = df.group_by("g", maintain_order=True).agg(
        C("location_id").first().alias("loc"),
        C("query").first().fill_null("").str.strip_chars().str.to_lowercase().alias("q"),
        C("user_views_7d").first().alias("v"),
        C("user_logcat_views_7d").median().alias("n"),
        C("user_logcat_median_view_price_7d").median().alias("b"),
        C("user_logcat_hours_since_view").median().alias("h"),
        C("category").first().alias("cat"),
        C("price").median().clip(8, 1e8).log().alias("price"),
        C("user_known").first().alias("known"),
    )
    grp = grp.with_columns(
        pl.Series("part", np.random.default_rng(seed).integers(parts, size=len(grp)))
    )
    filled = grp.with_columns(C("n").fill_null(-1), C("b").fill_null(-1), C("v").fill_null(-1))
    join_keys = ["loc", "part", "v", "n", "b"]

    pairs = filled.join(filled, on=join_keys, suffix="2").filter(
        (C("g") != C("g2"))
        & (
            (C("q") == C("q2"))
            | (
                (C("n") > 0)
                & (C("b") > 0)
                & (C("v") >= 3)
                & (C("cat") == C("cat2"))
                & ((C("h") - C("h2")).abs() < 5)
            )
        )
    )
    eq = C("q") == C("q2")
    pairs = (
        pairs.with_columns(eq.alias("eq"), (C("h2") - C("h")).alias("dt"))
        .with_columns((C("dt").abs().fill_null(0.2) + 0.01 * eq).alias("gap"))
        .sort(["g", "gap", "g2"])
        .with_columns((~C("eq")).cum_sum().over("g").alias("num"))
        .filter(C("eq") | (C("num") <= 5))
    )
    return pairs.select("g", "g2", "eq", "dt", "price2", "q2"), grp


def build_session_context(day, parts=1, seed=42):
    t0 = time.monotonic()
    df = pl.read_parquet(CACHE_DIR / f"d{day}.parquet", columns=SESSION_COLS)
    pairs, grp = find_query_pairs(df, parts, seed + day)

    titles = df["title"].to_list()
    queries = grp["q"].to_list()
    log_price = np.log(df["price"].to_numpy().clip(8, None))
    ptr = np.r_[0, np.cumsum(np.bincount(df["g"].to_numpy()))]
    viewed = df["user_item_views_7d"].fill_null(0).to_numpy() > 0
    item_hash = df["item_id"].hash().to_numpy()

    feats = np.zeros((len(df), 7), dtype=np.float32)
    for sub in pairs.partition_by("g", maintain_order=True):
        g_idx = sub["g"][0]
        lo, hi = ptr[g_idx : g_idx + 2]
        peer_gs = sub["g2"].to_numpy()
        rewrites = sub.filter(~C("eq"))
        if len(rewrites):
            anchor = set(tokenize_norm(queries[g_idx]))
            later_w, earlier_w = set(), set()
            for q2, dt in rewrites.select("q2", "dt").rows():
                (later_w if (dt or 0) > 0 else earlier_w).update(set(tokenize_norm(q2)) - anchor)
            if later_w or earlier_w:
                for ix in range(lo, hi):
                    t_set = set(tokenize_norm(titles[ix]))
                    feats[ix, 0] = len(t_set & later_w) / (len(later_w) ** 0.5 + 0.25)
                    feats[ix, 1] = len(t_set & earlier_w) / (len(earlier_w) ** 0.5 + 0.25)

        med_price = np.median(sub["price2"].to_numpy())
        feats[lo:hi, 2] = np.exp(-np.abs(log_price[lo:hi] - med_price))
        feats[lo:hi, 3] = np.abs(log_price[lo:hi] - med_price).clip(0, 3)

        seen_idx = np.concatenate([np.flatnonzero(viewed[ptr[j] : ptr[j + 1]]) + ptr[j] for j in peer_gs])
        if len(seen_idx):
            seen_idx = seen_idx[np.unique(item_hash[seen_idx], return_index=True)[1]]
            seen_idx = seen_idx[~np.isin(item_hash[seen_idx], item_hash[lo:hi])]
            if len(seen_idx):
                feats[lo:hi, 4] = np.exp(
                    -np.abs(log_price[lo:hi, None] - log_price[seen_idx][None, :]) / 0.5
                ).mean(1)
                seen_tags = [set(tokenize_norm(titles[j])) for j in seen_idx]
                for ix in range(lo, hi):
                    tk = set(tokenize_norm(titles[ix]))
                    feats[ix, 5] = max(len(tk & w) / max(len(tk | w), 1) for w in seen_tags)
        feats[lo:hi, 6] = min(len(peer_gs), 10)

    col_names = ["rewrite", "prior_query", "center_price", "outside", "other_price", "other_terms", "steps"]
    out = pl.DataFrame(feats, schema=col_names, orient="row").with_columns(df["g"])
    out = out.select(*[(C(k) - C(k).mean().over("g")).alias(k) for k in col_names[:-1]], "steps")
    out.write_parquet(CACHE_DIR / f"session{parts}_{seed}_{day}.parquet")
    print(f"[session] day={day} parts={parts} seed={seed} ({time.monotonic() - t0:.1f}s)", flush=True)


def build_social_features(day, parts=1, seed=42):
    t0 = time.monotonic()
    df = pl.read_parquet(CACHE_DIR / f"d{day}.parquet", columns=SESSION_COLS)
    pairs, _ = find_query_pairs(df, parts, seed + day)
    path_df = pl.read_parquet(CACHE_DIR / f"path{parts}_{seed}_{day}.parquet")
    evt_df = pl.read_parquet(CACHE_DIR / f"event{parts}_{seed}_{day}.parquet")

    def col_np(frame, name):
        return frame[name].fill_null(0).to_numpy()

    sig = np.maximum(col_np(path_df, "peak") * 0.95, col_np(path_df, "persistence"))
    proxy = np.where(
        col_np(path_df, "firstt") < 5,
        0.0,
        np.minimum(np.maximum(sig - 0.6, 0.0) * 0.35, 1.0),
    )
    proxy = np.maximum(
        proxy,
        np.where(
            (col_np(evt_df, "trust") > 1) & (col_np(evt_df, "time") > 15) & (col_np(evt_df, "cnt") < 4),
            np.clip((col_np(evt_df, "lift") - 0.012) / 0.035, 0.0, 0.72),
            0.0,
        ),
    )

    titles = df["title"].to_list()
    item_hash = df["item_id"].hash().to_numpy()
    log_price = np.log(df["price"].to_numpy().clip(8, None))
    ptr = np.r_[0, np.cumsum(np.bincount(df["g"].to_numpy()))]
    n_groups = len(ptr) - 1

    clusters = [[] for _ in range(n_groups)]
    for gi, gj in pairs.select("g", "g2").rows():
        clusters[gi].append(gj)
    hot_items = [np.flatnonzero(proxy[ptr[j] : ptr[j + 1]] > 0.12) + ptr[j] for j in range(n_groups)]

    out_arr = np.zeros((len(df), 8), dtype=np.float32)
    for g_idx, peers in enumerate(clusters):
        lo, hi = ptr[g_idx : g_idx + 2]
        peer_hits = [hot_items[j] for j in peers if len(hot_items[j])]
        if peer_hits:
            all_idx = np.concatenate(peer_hits)
            idx = all_idx[np.argsort(-proxy[all_idx])]
            idx = idx[np.unique(item_hash[idx], return_index=True)[1]]
            same = item_hash[lo:hi, None] == item_hash[idx][None, :]
            out_arr[lo:hi, 0] = (same * proxy[idx][None, :]).max(1)
            idx = idx[~same.any(0)]
        else:
            idx = []

        for targets, offset in [(idx, 1), (hot_items[g_idx], 4)]:
            if len(targets) == 0:
                continue
            w = proxy[targets].copy()
            qual = w.max()
            w /= w.sum()
            gap = np.abs(log_price[lo:hi, None] - log_price[targets][None, :])
            p_sim = np.exp(-gap / 0.48)
            t_sets = [set(tokenize_norm(titles[j])) for j in targets]
            w_sim = np.zeros_like(gap)
            for row_i in range(lo, hi):
                s1 = set(tokenize_norm(titles[row_i]))
                w_sim[row_i - lo] = [len(s1 & s2) / max(1, len(s1 | s2)) for s2 in t_sets]

            for col_i, mat in [(offset, p_sim), (offset + 1, w_sim), (offset + 2, p_sim * w_sim)]:
                val = mat @ w
                if offset == 4:
                    val[targets - lo] = val.mean()
                out_arr[lo:hi, col_i] = qual * (val - val.mean())

        out_arr[lo:hi, 7] = proxy[lo:hi]

    schema = ["shared", "peer_price", "peer_words", "peer_both", "own_price", "own_words", "own_both", "proxy"]
    pl.DataFrame(out_arr, schema=schema, orient="row").write_parquet(
        CACHE_DIR / f"social{parts}_{seed}_{day}.parquet"
    )
    print(f"[social] day={day} parts={parts} seed={seed} ({time.monotonic() - t0:.1f}s)", flush=True)


def _social_worker(args):
    build_social_features(*args)


def run_session_features(include_val_splits=True):
    for day in ALL_DAYS:
        build_events(day, parts=1, seed=42)
        build_pathway(day, parts=1, seed=42)
        build_session_context(day, parts=1, seed=42)
        if include_val_splits and day in (2, 3, 4):
            for seed in VAL_SEEDS:
                build_events(day, parts=3, seed=seed)
                build_pathway(day, parts=3, seed=seed)
                build_session_context(day, parts=3, seed=seed)

    tasks = [
        (day, parts, seed)
        for day in ALL_DAYS
        for parts, seeds in [
            (1, [42]),
            (3, list(VAL_SEEDS) if (include_val_splits and day in (2, 3, 4)) else []),
        ]
        for seed in seeds
    ]
    ctx = get_context("spawn")
    with ProcessPoolExecutor(max_workers=min(2, THREADS), mp_context=ctx) as pool:
        list(pool.map(_social_worker, tasks))
