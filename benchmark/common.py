"""Shared helpers for the three train_*.py scripts: loading the OCR'd
train/test split and writing out metrics/predictions in a consistent format
that evaluate.py can compare across models.
"""
import json
import os

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, precision_recall_fscore_support

import config


def load_ocr_data():
    df = pd.read_parquet(config.OCR_TEXT_PARQUET)
    df["text"] = df["text"].fillna("")
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    return train_df, test_df


def save_results(model_name, y_true, y_pred, image_paths, train_seconds, infer_seconds_per_doc):
    y_true = list(y_true)
    y_pred = list(y_pred)

    acc = accuracy_score(y_true, y_pred)
    precision_w, recall_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    precision_m, recall_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(config.NUM_CLASSES)),
        target_names=config.RVL_CDIP_LABELS,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "model": model_name,
        "accuracy": acc,
        "precision_weighted": precision_w,
        "recall_weighted": recall_w,
        "f1_weighted": f1_w,
        "precision_macro": precision_m,
        "recall_macro": recall_m,
        "f1_macro": f1_m,
        "train_seconds": train_seconds,
        "infer_seconds_per_doc": infer_seconds_per_doc,
        "test_samples": len(y_true),
        "per_class_report": report,
    }
    metrics_path = os.path.join(config.RESULTS_DIR, f"metrics_{model_name}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    preds_df = pd.DataFrame(
        {
            "image_path": image_paths,
            "y_true": y_true,
            "y_pred": y_pred,
            "true_label": [config.RVL_CDIP_LABELS[l] for l in y_true],
            "pred_label": [config.RVL_CDIP_LABELS[l] for l in y_pred],
        }
    )
    preds_path = os.path.join(config.RESULTS_DIR, f"preds_{model_name}.csv")
    preds_df.to_csv(preds_path, index=False)

    print(f"[{model_name}] accuracy={acc:.4f} f1_weighted={f1_w:.4f} f1_macro={f1_m:.4f}")
    print(f"  -> {metrics_path}\n  -> {preds_path}")
    return metrics
