"""Compares the three trained models: metrics table, confusion-matrix
heatmaps, and error analysis (most-confused class pairs + misclassified
samples), rolled up into results/REPORT.md.

Usage:
    python evaluate.py
"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix

import config

MODEL_NAMES = ["tfidf_svm", "distilbert", "minilm"]
MODEL_LABELS = {
    "tfidf_svm": "TF-IDF + SVM",
    "distilbert": "DistilBERT (fine-tuned)",
    "minilm": "MiniLM + LogisticRegression",
}


def load_metrics():
    metrics = {}
    for name in MODEL_NAMES:
        path = os.path.join(config.RESULTS_DIR, f"metrics_{name}.json")
        if not os.path.exists(path):
            print(f"WARNING: missing {path}, skipping {name}")
            continue
        with open(path, encoding="utf-8") as f:
            metrics[name] = json.load(f)
    return metrics


def load_preds():
    preds = {}
    for name in MODEL_NAMES:
        path = os.path.join(config.RESULTS_DIR, f"preds_{name}.csv")
        if os.path.exists(path):
            preds[name] = pd.read_csv(path)
    return preds


def plot_confusion(name, df):
    cm = confusion_matrix(df["y_true"], df["y_pred"], labels=list(range(config.NUM_CLASSES)))
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        cm,
        annot=False,
        cmap="Blues",
        xticklabels=config.RVL_CDIP_LABELS,
        yticklabels=config.RVL_CDIP_LABELS,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — {MODEL_LABELS.get(name, name)}")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    out_path = os.path.join(config.RESULTS_DIR, f"confusion_{name}.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def error_analysis(name, df, top_n_pairs=10):
    errors = df[df["y_true"] != df["y_pred"]].copy()
    errors_path = os.path.join(config.RESULTS_DIR, f"errors_{name}.csv")
    errors.to_csv(errors_path, index=False)

    pair_counts = (
        errors.groupby(["true_label", "pred_label"])
        .size()
        .reset_index(name="count")
        .sort_values("count", ascending=False)
    )
    top_pairs = pair_counts.head(top_n_pairs)
    return errors, errors_path, top_pairs


def comparison_table(metrics):
    rows = []
    for name, m in metrics.items():
        rows.append(
            {
                "model": MODEL_LABELS.get(name, name),
                "accuracy": m["accuracy"],
                "precision_weighted": m["precision_weighted"],
                "recall_weighted": m["recall_weighted"],
                "f1_weighted": m["f1_weighted"],
                "f1_macro": m["f1_macro"],
                "train_seconds": m["train_seconds"],
                "infer_ms_per_doc": m["infer_seconds_per_doc"] * 1000,
            }
        )
    return pd.DataFrame(rows).sort_values("f1_weighted", ascending=False)


def main():
    metrics = load_metrics()
    preds = load_preds()

    if not metrics:
        print("No metrics found -- run the train_*.py scripts first.")
        return

    table = comparison_table(metrics)
    table_path = os.path.join(config.RESULTS_DIR, "comparison_table.csv")
    table.to_csv(table_path, index=False)
    print(table.to_string(index=False))

    report_lines = [
        "# RVL-CDIP Model Comparison Report",
        "",
        f"Test set: {next(iter(metrics.values()))['test_samples']} held-out documents across {config.NUM_CLASSES} classes.",
        "",
        "## Metrics",
        "",
        table.to_markdown(index=False, floatfmt=".4f"),
        "",
    ]

    best_model = table.iloc[0]["model"]
    report_lines += [f"**Best F1 (weighted): {best_model}**", ""]

    for name, df in preds.items():
        cm_path = plot_confusion(name, df)
        errors, errors_path, top_pairs = error_analysis(name, df)
        report_lines += [
            f"## {MODEL_LABELS.get(name, name)}",
            "",
            f"![confusion matrix]({os.path.basename(cm_path)})",
            "",
            f"{len(errors)} misclassified / {len(df)} test samples "
            f"({len(errors) / len(df):.1%} error rate). Full list: `{os.path.basename(errors_path)}`",
            "",
            "Most-confused class pairs:",
            "",
            top_pairs.to_markdown(index=False),
            "",
        ]

    report_lines += [
        "## Recommendation",
        "",
        f"Based on weighted F1, **{best_model}** performed best on this benchmark. "
        "Consider training time and per-document inference latency (above) when choosing "
        "which approach to promote into the live classifier service.",
    ]

    report_path = os.path.join(config.RESULTS_DIR, "REPORT.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"\nReport written -> {report_path}")


if __name__ == "__main__":
    main()
