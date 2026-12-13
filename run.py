import argparse

from src.data_prep import prepare_daily_cache
from src.fe_context import run_context_features
from src.fe_listing import run_listing_features
from src.fe_market import run_market_features
from src.fe_session import run_session_features
from src.pipeline import predict_test
from src.submission import save_and_pack_submission
from src.validate import run_validation


def parse_args():
    parser = argparse.ArgumentParser(description="Avito search ranking pipeline")
    parser.add_argument("--skip-prep", action="store_true", help="skip csv -> parquet step")
    parser.add_argument("--skip-features", action="store_true", help="use cached features from cache/")
    parser.add_argument("--validate", action="store_true", help="run validation on days 2-4")
    parser.add_argument("--only-validate", action="store_true", help="run only validation without submission")
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.skip_prep:
        prepare_daily_cache()

    if not args.skip_features:
        run_listing_features()
        run_market_features()
        run_session_features(include_val_splits=(args.validate or args.only_validate))
        run_context_features()

    if args.validate or args.only_validate:
        run_validation()

    if not args.only_validate:
        scores, row_ids = predict_test()
        save_and_pack_submission(scores, row_ids, tag="final")


if __name__ == "__main__":
    main()
