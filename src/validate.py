import numpy as np
import pandas as pd

from src.config import OUTPUT_DIR, VAL_FOLDS, VAL_MODES
from src.metrics import ndcg_at_10
from src.pipeline import fit_and_predict


def run_validation():
    rows = []
    n_modes = len(VAL_MODES)

    for val_day, n_train in VAL_FOLDS:
        scores, y_all, sizes_all, _ = fit_and_predict(
            n_train_days=n_train,
            target_days=[val_day],
            modes=VAL_MODES,
        )
        n_rows = len(scores) // n_modes
        n_groups = len(sizes_all) // n_modes

        y_day = y_all[:n_rows]
        sizes_day = sizes_all[:n_groups]

        mode_scores = [
            ndcg_at_10(y_day, scores[i * n_rows : (i + 1) * n_rows], sizes_day).mean()
            for i in range(n_modes)
        ]
        day_mean = float(np.mean(mode_scores))
        rows.append({
            "val_day": val_day,
            "train_days": f"0..{n_train - 1}",
            "queries": n_groups,
            "ndcg_mean": day_mean,
            "ndcg_std": float(np.std(mode_scores)),
        })
        print(f"[val] day={val_day} (train 0..{n_train - 1}): NDCG@10 = {day_mean:.6f}", flush=True)

    summary = pd.DataFrame(rows)
    print(f"\nMean NDCG@10 (days 2-4): {summary['ndcg_mean'].mean():.6f}", flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUTPUT_DIR / "validation_summary.csv", index=False)
    return summary
