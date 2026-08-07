"""Runs the full benchmark pipeline end-to-end: download -> OCR -> train x3
-> evaluate. Each stage (other than OCR, which has its own internal resume
logic) is skipped if its output already exists, so this is safe to re-run
after an interruption. Pass --force to re-run every stage regardless.

Usage:
    python run_all.py
    python run_all.py --force
"""
import argparse
import os

import config


def run_stage(name, output_exists, module_main, force):
    if output_exists and not force:
        print(f"[skip] {name} (output already exists, use --force to re-run)")
        return
    print(f"\n=== {name} ===")
    module_main()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-run every stage regardless of existing output")
    args = parser.parse_args()

    import download_dataset
    import extract_text
    import evaluate
    import train_distilbert
    import train_minilm
    import train_tfidf_svm

    run_stage("download_dataset", os.path.exists(config.LABELS_CSV), download_dataset.main, args.force)

    # extract_text.py has its own row-level resume logic, so always invoke it --
    # it's a fast no-op if the parquet is already complete.
    print("\n=== extract_text ===")
    extract_text.main()

    run_stage(
        "train_tfidf_svm",
        os.path.exists(os.path.join(config.RESULTS_DIR, "metrics_tfidf_svm.json")),
        train_tfidf_svm.main,
        args.force,
    )
    run_stage(
        "train_distilbert",
        os.path.exists(os.path.join(config.RESULTS_DIR, "metrics_distilbert.json")),
        train_distilbert.main,
        args.force,
    )
    run_stage(
        "train_minilm",
        os.path.exists(os.path.join(config.RESULTS_DIR, "metrics_minilm.json")),
        train_minilm.main,
        args.force,
    )

    print("\n=== evaluate ===")
    evaluate.main()


if __name__ == "__main__":
    main()
