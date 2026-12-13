import polars as pl

from src.config import ALL_DAYS, CACHE_DIR, DATA_DIR


def prepare_daily_cache():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dtypes = {
        "price": pl.Float64,
        "user_logcat_median_view_price_7d": pl.Float64,
    }

    for part in ("train", "test"):
        df = pl.read_csv(
            DATA_DIR / f"{part}.csv.gz",
            infer_schema_length=10000,
            schema_overrides=dtypes,
        )
        print(f"[prep] {part}: {df.shape}", flush=True)

        if part == "test":
            sub_keys = pl.read_csv(
                DATA_DIR / "sample_submission.csv",
                columns=["search_id", "item_id"],
            )
            assert df.select(["search_id", "item_id"]).equals(sub_keys), "test/sample_submission mismatch"

        df = df.with_row_index("row_id")
        for day in sorted(df["day"].unique().to_list()):
            chunk = (
                df.filter(pl.col("day") == day)
                .with_columns(pl.col("search_id").rle_id().alias("g"))
            )
            chunk.write_parquet(CACHE_DIR / f"d{day}.parquet")
        del df

    for day in ALL_DAYS:
        assert (CACHE_DIR / f"d{day}.parquet").exists(), f"missing day {day}"
