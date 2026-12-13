import base64
import hashlib
import subprocess
import sys
import zlib

import numpy as np
import polars as pl

from src.config import DATA_DIR, OUTPUT_DIR
from src.metrics import group_starts


def save_and_pack_submission(preds, row_ids, tag="final"):
    assert np.isfinite(preds).all(), "nan/inf in predictions"

    scores = np.empty(len(row_ids), dtype=np.float64)
    scores[row_ids] = preds

    keys = ["search_id", "item_id"]
    sample = pl.read_csv(DATA_DIR / "sample_submission.csv", columns=keys)
    assert len(sample) == len(scores), f"length mismatch: {len(scores)} vs {len(sample)}"

    out_dir = OUTPUT_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "submission.csv"
    txt_path = out_dir / "submission-top10.txt"

    sample.with_columns(pl.Series("score", scores)).write_csv(csv_path)
    if txt_path.exists():
        txt_path.unlink()

    subprocess.run(
        [
            sys.executable,
            str(DATA_DIR / "pack_submission.py"),
            str(csv_path),
            "--candidates",
            str(DATA_DIR / "test.csv.gz"),
            "--output",
            str(txt_path),
        ],
        check=True,
    )

    _verify_packed(sample, scores, txt_path)
    return txt_path


def _verify_packed(keys_df, scores, txt_path):
    header, _, b64 = txt_path.read_text("ascii").splitlines()
    assert header == "BOOTCAMP-TOP10-1", f"unexpected header: {header}"

    group_sizes = keys_df["search_id"].rle().struct.field("len").to_numpy()
    dtype = "u1" if group_sizes.max() <= 256 else "<u2" if group_sizes.max() <= 65536 else "<u4"
    decoded = np.frombuffer(zlib.decompress(base64.b64decode(b64, validate=True)), dtype=dtype)
    expected = np.concatenate(
        [
            np.argsort(-scores[i : i + k], kind="stable")[:10]
            for i, k in zip(group_starts(group_sizes), group_sizes)
        ]
    )
    np.testing.assert_array_equal(expected, decoded)
    sha = hashlib.sha256(txt_path.read_bytes()).hexdigest()
    print(f"[submit] packed OK: {len(keys_df)} rows, {len(group_sizes)} searches -> {txt_path} (sha256={sha[:12]})")
