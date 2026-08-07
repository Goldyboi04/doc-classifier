"""MiniLM embeddings (frozen sentence-transformers encoder) + a lightweight
LogisticRegression head. Unlike train_distilbert.py, the encoder itself is
NOT fine-tuned -- this arm answers "how good are off-the-shelf embeddings
plus a cheap classifier" as a comparison point.

Usage:
    python train_minilm.py
"""
import os
import time

import joblib
import torch
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression

import config
from common import load_ocr_data, save_results

MODEL_NAME = "minilm"
ENCODER_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    train_df, test_df = load_ocr_data()
    print(f"train={len(train_df)} test={len(test_df)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")
    encoder = SentenceTransformer(ENCODER_NAME, device=device)

    start = time.time()
    train_emb = encoder.encode(
        train_df["text"].tolist(), batch_size=64, show_progress_bar=True, convert_to_numpy=True
    )
    embed_seconds = time.time() - start

    clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=config.RANDOM_SEED)
    start = time.time()
    clf.fit(train_emb, train_df["label"])
    train_seconds = embed_seconds + (time.time() - start)

    start = time.time()
    test_emb = encoder.encode(
        test_df["text"].tolist(), batch_size=64, show_progress_bar=True, convert_to_numpy=True
    )
    y_pred = clf.predict(test_emb)
    infer_seconds_per_doc = (time.time() - start) / max(len(test_df), 1)

    model_path = os.path.join(config.MODELS_DIR, f"{MODEL_NAME}_clf.joblib")
    joblib.dump(clf, model_path)
    print(f"Saved classifier head -> {model_path}")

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
