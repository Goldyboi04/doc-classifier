"""GPU-accelerated OCR (EasyOCR) over the sampled RVL-CDIP images.

Resumable: images already present in ocr_text.parquet are skipped, and
progress is checkpointed every CHECKPOINT_EVERY images so an interrupted run
doesn't lose work. This is the slowest stage of the pipeline (expect
1-a few hours for ~10,000 images even on GPU) — safe to run unattended.

Usage:
    python extract_text.py
"""
import os

import easyocr
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import config

CHECKPOINT_EVERY = 200


def resize_for_ocr(image, max_dim=config.OCR_RESIZE_MAX_DIM):
    w, h = image.size
    longer = max(w, h)
    if longer <= max_dim:
        return image
    scale = max_dim / longer
    return image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


def load_existing():
    if os.path.exists(config.OCR_TEXT_PARQUET):
        return pd.read_parquet(config.OCR_TEXT_PARQUET)
    return pd.DataFrame(columns=["image_path", "split", "label", "text"])


def checkpoint(existing_df, new_rows):
    if not new_rows:
        return existing_df
    combined = pd.concat(
        [existing_df, pd.DataFrame(new_rows)], ignore_index=True
    ).drop_duplicates(subset="image_path", keep="last")
    combined.to_parquet(config.OCR_TEXT_PARQUET, index=False)
    return combined


def main():
    labels_df = pd.read_csv(config.LABELS_CSV)
    existing_df = load_existing()
    done_paths = set(existing_df["image_path"])

    todo_df = labels_df[~labels_df["image_path"].isin(done_paths)]
    print(f"{len(done_paths)} already OCR'd, {len(todo_df)} remaining")

    if todo_df.empty:
        print("Nothing to do.")
        return

    reader = easyocr.Reader(["en"], gpu=True)

    pending_rows = []
    for _, row in tqdm(todo_df.iterrows(), total=len(todo_df), desc="OCR"):
        image = Image.open(row["image_path"])
        if image.mode != "L":
            image = image.convert("L")
        image = resize_for_ocr(image)

        result = reader.readtext(_to_numpy(image), detail=0, paragraph=True)
        text = " ".join(result).strip()

        pending_rows.append(
            {
                "image_path": row["image_path"],
                "split": row["split"],
                "label": row["label"],
                "text": text,
            }
        )

        if len(pending_rows) >= CHECKPOINT_EVERY:
            existing_df = checkpoint(existing_df, pending_rows)
            pending_rows = []

    existing_df = checkpoint(existing_df, pending_rows)
    print(f"Done. {len(existing_df)} rows -> {config.OCR_TEXT_PARQUET}")

    empty_count = (existing_df["text"].str.strip() == "").sum()
    if empty_count:
        print(f"WARNING: {empty_count} images produced no OCR text")


def _to_numpy(pil_image):
    return np.array(pil_image.convert("RGB"))


if __name__ == "__main__":
    main()
