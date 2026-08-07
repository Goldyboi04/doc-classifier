import os

BENCHMARK_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BENCHMARK_DIR, "data")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
RESULTS_DIR = os.path.join(BENCHMARK_DIR, "results")
MODELS_DIR = os.path.join(BENCHMARK_DIR, "models")

LABELS_CSV = os.path.join(DATA_DIR, "labels.csv")
OCR_TEXT_PARQUET = os.path.join(DATA_DIR, "ocr_text.parquet")

# RVL-CDIP label order is fixed by the dataset (index == label id).
RVL_CDIP_LABELS = [
    "letter",
    "form",
    "email",
    "handwritten",
    "advertisement",
    "scientific_report",
    "scientific_publication",
    "specification",
    "file_folder",
    "news_article",
    "budget",
    "invoice",
    "presentation",
    "questionnaire",
    "resume",
    "memo",
]
NUM_CLASSES = len(RVL_CDIP_LABELS)

# chainyo/rvl-cdip: class-grouped Parquet shards, not the monolithic
# aharley/rvl_cdip tar.gz (see download_dataset.py for why).
HF_DATASET_NAME = "chainyo/rvl-cdip"

# ~10,000 total images, sampled from the dataset's own train/test splits (no leakage).
TRAIN_PER_CLASS = 500   # 500 * 16 = 8,000
TEST_PER_CLASS = 125    # 125 * 16 = 2,000

OCR_RESIZE_MAX_DIM = 1500  # longer edge, px

RANDOM_SEED = 42

for _dir in (DATA_DIR, IMAGES_DIR, RESULTS_DIR, MODELS_DIR):
    os.makedirs(_dir, exist_ok=True)
