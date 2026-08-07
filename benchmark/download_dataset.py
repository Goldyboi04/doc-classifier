"""Stratified sample of ~10,000 RVL-CDIP images from the chainyo/rvl-cdip
mirror on Hugging Face, which stores the dataset as class-grouped Parquet
shards (119 train shards, 15 test shards) instead of one monolithic
archive: each class occupies a contiguous run of shards (~20,000
images/class over ~7.4 train shards of ~2,690 rows each). Since we only
need 500/125 images per class, we jump straight to the shard where each
class is estimated to start instead of scanning every shard sequentially.

(The canonical aharley/rvl_cdip mirror packs everything into a single ~40GB
tar.gz with no per-class structure, which forces a full sequential
re-scan per split -- impractical for a ~10k-image stratified subset.)

Resumable: if a class already has >= target_per_class images on disk, it's
skipped entirely (no network calls).

Usage:
    python download_dataset.py
"""
import csv
import io
import os
import time

import pandas as pd
from PIL import Image

import config

REPO_BASE = "https://huggingface.co/datasets/chainyo/rvl-cdip/resolve/main/data"
TRAIN_SHARDS = 119
TEST_SHARDS = 15

# how many shards to keep decoded in memory at once (boundary shards get reused
# across adjacent classes; each shard is ~150-200MB decoded, so keep this small)
SHARD_CACHE_SIZE = 3


def shard_url(split, index, total):
    return f"{REPO_BASE}/{split}-{index:05d}-of-{total:05d}.parquet"


def fetch_shard(url, retries=6, backoff_seconds=5):
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            return pd.read_parquet(url)
        except Exception as exc:  # transient network resets / flaky CDN edges happen on large HTTP downloads
            last_exc = exc
            wait = backoff_seconds * attempt
            print(f"    retry {attempt}/{retries} after error: {exc} (waiting {wait}s)", flush=True)
            time.sleep(wait)
    raise last_exc


def existing_images(class_dir):
    if not os.path.isdir(class_dir):
        return []
    return sorted(f for f in os.listdir(class_dir) if f.endswith(".png"))


def save_image(row, class_dir, index):
    image = Image.open(io.BytesIO(row["image"]["bytes"]))
    if image.mode != "L":
        image = image.convert("L")
    image_path = os.path.join(class_dir, f"{index:04d}.png")
    image.save(image_path)
    return image_path


def sample_split(split, total_shards, target_per_class, out_split_name):
    shards_per_class = total_shards / config.NUM_CLASSES
    rows = []
    shard_cache = {}  # shard_idx -> DataFrame, small LRU-ish cache

    def get_shard(idx):
        if idx not in shard_cache:
            print(f"[{out_split_name}] downloading shard {idx}/{total_shards}", flush=True)
            shard_cache[idx] = fetch_shard(shard_url(split, idx, total_shards))
            while len(shard_cache) > SHARD_CACHE_SIZE:
                shard_cache.pop(next(iter(shard_cache)))
        return shard_cache[idx]

    for label in range(config.NUM_CLASSES):
        label_name = config.RVL_CDIP_LABELS[label]
        class_dir = os.path.join(config.IMAGES_DIR, out_split_name, label_name)
        os.makedirs(class_dir, exist_ok=True)

        existing = existing_images(class_dir)
        if len(existing) >= target_per_class:
            print(f"[{out_split_name}] {label_name}: {len(existing)} already on disk, skipping", flush=True)
            for fname in existing[:target_per_class]:
                rows.append(
                    {
                        "image_path": os.path.join(class_dir, fname),
                        "split": out_split_name,
                        "label": label,
                        "label_name": label_name,
                    }
                )
            continue

        count = len(existing)
        shard_idx = max(0, int(label * shards_per_class) - 1)
        print(f"[{out_split_name}] {label_name}: need {target_per_class - count} more, starting near shard {shard_idx}", flush=True)

        while count < target_per_class and shard_idx < total_shards:
            df = get_shard(shard_idx)
            matches = df[df["label"] == label]
            for _, row in matches.iterrows():
                if count >= target_per_class:
                    break
                image_path = save_image(row, class_dir, count)
                rows.append(
                    {
                        "image_path": image_path,
                        "split": out_split_name,
                        "label": label,
                        "label_name": label_name,
                    }
                )
                count += 1
            shard_idx += 1

        if count < target_per_class:
            print(f"WARNING: only found {count}/{target_per_class} for '{label_name}' in '{out_split_name}'", flush=True)

    return rows


def main():
    all_rows = []
    all_rows += sample_split("train", TRAIN_SHARDS, config.TRAIN_PER_CLASS, "train")
    all_rows += sample_split("test", TEST_SHARDS, config.TEST_PER_CLASS, "test")

    with open(config.LABELS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["image_path", "split", "label", "label_name"]
        )
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"Saved {len(all_rows)} images -> {config.LABELS_CSV}", flush=True)


if __name__ == "__main__":
    main()
