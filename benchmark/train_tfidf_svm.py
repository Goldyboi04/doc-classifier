"""Baseline: TF-IDF + LinearSVC, mirroring backend/app/services/classifier.py's
hyperparameters exactly so this is a fair comparison against production.

Usage:
    python train_tfidf_svm.py
"""
import os
import time

import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import config
from common import load_ocr_data, save_results

MODEL_NAME = "tfidf_svm"


def build_pipeline():
    tfidf_params = {
        "max_features": 10000,
        "ngram_range": (1, 2),
        "sublinear_tf": True,
        "strip_accents": "unicode",
        "stop_words": "english",
        "min_df": 2,
        "max_df": 0.95,
    }
    base_svc = LinearSVC(max_iter=10000, class_weight="balanced", random_state=config.RANDOM_SEED)
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**tfidf_params)),
            ("clf", CalibratedClassifierCV(base_svc, cv=3)),
        ]
    )


def main():
    train_df, test_df = load_ocr_data()
    print(f"train={len(train_df)} test={len(test_df)}")

    pipeline = build_pipeline()

    start = time.time()
    pipeline.fit(train_df["text"], train_df["label"])
    train_seconds = time.time() - start

    start = time.time()
    y_pred = pipeline.predict(test_df["text"])
    infer_seconds_per_doc = (time.time() - start) / max(len(test_df), 1)

    model_path = os.path.join(config.MODELS_DIR, f"{MODEL_NAME}.joblib")
    joblib.dump(pipeline, model_path)
    print(f"Saved model -> {model_path}")

    save_results(
        MODEL_NAME,
        test_df["label"].tolist(),
        list(y_pred),
        test_df["image_path"].tolist(),
        train_seconds,
        infer_seconds_per_doc,
    )


if __name__ == "__main__":
    main()
