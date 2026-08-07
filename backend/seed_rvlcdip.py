"""
seed_rvlcdip.py — Seeds the production classifier with the RVL-CDIP
16-class document-type taxonomy, using real OCR'd training text pulled
from the benchmark/ model comparison (benchmark/data/ocr_text.parquet,
train split), then trains the initial model via the app's own
classifier.train() -- the exact same TF-IDF + LinearSVC pipeline and
hyperparameters validated in benchmark/results/REPORT.md.

Replaces seed_training_data.py / seed_production_data.py, which seeded a
6-category business-domain taxonomy (legal, medical, scientific, business,
technology, education) that no longer matches the app's categories.

Prerequisites:
    1. Start MySQL:  docker-compose up -d mysql
    2. Apply the schema (categories are also seeded there): the mysql
       container runs backend/migrations/schema.sql automatically on
       first init via docker-entrypoint-initdb.d.

Usage:
    cd backend && python seed_rvlcdip.py
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app import create_app, db
from app.models import Category, TrainingData
from app.services.classifier import classifier

# Mirrors backend/migrations/schema.sql's seed INSERT -- kept here too so
# this script works standalone against a DB that hasn't run schema.sql's
# seed block yet (e.g. a pre-existing volume from before this change).
CATEGORIES = [
    ("letter", "Personal or business correspondence", "#ef4444"),
    ("form", "Structured forms and applications", "#f97316"),
    ("email", "Email correspondence and threads", "#f59e0b"),
    ("handwritten", "Handwritten notes and documents", "#eab308"),
    ("advertisement", "Advertisements, flyers, and promotional material", "#84cc16"),
    ("scientific_report", "Scientific and technical reports", "#22c55e"),
    ("scientific_publication", "Scientific publications and journal articles", "#10b981"),
    ("specification", "Technical specifications and standards documents", "#14b8a6"),
    ("file_folder", "File folder covers and index sheets", "#06b6d4"),
    ("news_article", "News articles and press clippings", "#0ea5e9"),
    ("budget", "Budgets and financial planning documents", "#3b82f6"),
    ("invoice", "Invoices and billing statements", "#6366f1"),
    ("presentation", "Slide decks and presentation materials", "#8b5cf6"),
    ("questionnaire", "Questionnaires and surveys", "#a855f7"),
    ("resume", "Resumes and CVs", "#d946ef"),
    ("memo", "Internal memos and notices", "#ec4899"),
]

TRAINING_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seed_data", "rvlcdip_training.csv")


def seed_categories():
    existing = {cat.name for cat in Category.query.all()}
    added = 0
    for name, description, color in CATEGORIES:
        if name in existing:
            continue
        db.session.add(Category(name=name, description=description, color=color))
        added += 1
    if added:
        db.session.commit()
    print(f"Categories: {added} added, {len(CATEGORIES) - added} already present ({len(CATEGORIES)} total).")


def seed_training_data():
    existing_count = TrainingData.query.count()
    if existing_count >= len(CATEGORIES) * 100:
        print(f"Training data already has {existing_count} samples. Skipping seed.")
        return

    if not os.path.exists(TRAINING_CSV):
        raise FileNotFoundError(
            f"{TRAINING_CSV} not found. Export it from benchmark/data/ocr_text.parquet "
            "(train split) first -- see benchmark/README.md."
        )

    categories = {cat.name: cat.id for cat in Category.query.all()}

    added = 0
    skipped = 0
    with open(TRAINING_CSV, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = row["text_content"].strip()
            cat_id = categories.get(row["category_name"])
            if not text or not cat_id:
                skipped += 1
                continue
            db.session.add(TrainingData(text_content=text, category_id=cat_id, source="seed"))
            added += 1

    db.session.commit()
    print(f"Training data: {added} samples added ({skipped} skipped -- empty text or unknown category).")


def train_initial_model():
    result = classifier.train(notes="Initial model -- RVL-CDIP 16-class taxonomy, seeded from benchmark/ OCR text")
    m = result["metrics"]
    print(
        f"Trained {result['version']}: accuracy={m['accuracy']:.4f} "
        f"precision={m['precision']:.4f} recall={m['recall']:.4f} f1={m['f1']:.4f} "
        f"({result['training_samples']} samples, {result['feature_count']} features, "
        f"{len(result['categories'])} categories)"
    )


def main():
    app = create_app()
    with app.app_context():
        seed_categories()
        seed_training_data()
        classifier.init_app(app)
        train_initial_model()


if __name__ == "__main__":
    main()
