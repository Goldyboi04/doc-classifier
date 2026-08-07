# DocClassifier — AI Document Classification System

A full-stack web application that classifies documents using TF-IDF vectorization and a calibrated Linear SVM. Features an automated retraining pipeline with drift detection, model versioning with rollback, and a dark-themed glassmorphic UI.

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│  Frontend (HTML/CSS/JS)                                      │
│  Single-page app with hash routing                           │
│  Dashboard · Upload · Documents · Training · Analytics       │
├──────────────────────────────────────────────────────────────┤
│  Flask REST API (13 endpoints)                               │
│  /api/documents  /api/classify  /api/training                │
├──────────────────────────────────────────────────────────────┤
│  Service Layer                                               │
│  DocumentService · DocumentClassifier · Retrainer            │
├──────────────────────────────────────────────────────────────┤
│  ML Pipeline                          │  MySQL 8.0           │
│  TF-IDF → LinearSVC (Calibrated)      │  5 Normalized Tables │
│  Stratified K-Fold CV                 │  10 Indexes          │
│  APScheduler (6h auto-retrain)        │  FULLTEXT Search     │
└──────────────────────────────────────────────────────────────┘
```

## Tech Stack

| Layer     | Technology                              |
|-----------|----------------------------------------|
| Frontend  | HTML5, CSS3 (custom dark theme), Vanilla JS |
| Backend   | Python 3.11, Flask 3.1                  |
| Database  | MySQL 8.0, SQLAlchemy ORM              |
| ML        | Scikit-learn (TF-IDF + CalibratedClassifierCV(LinearSVC)) |
| Scheduler | APScheduler (background retraining)    |
| Container | Docker, Docker Compose                 |

## Quick Start

### 1. Start MySQL

```bash
docker-compose up -d mysql
```

### 2. Install Python Dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 3. Seed Training Data

```bash
python seed_rvlcdip.py
```

This seeds the 16 RVL-CDIP document-type categories (letter, form, invoice, resume, memo, etc.) and ~8,000 labeled training samples — real OCR'd text sourced from the [`benchmark/`](benchmark/README.md) model comparison — then trains the initial model.

### 4. Run the Application

```bash
python run.py
```

Open [http://localhost:5000](http://localhost:5000) in your browser. `seed_rvlcdip.py` already trained and activated the initial model — no separate training step needed. To retrain later (e.g. after adding manual training samples), use **Training → Retrain Now** in the UI, or:

```bash
curl -X POST http://localhost:5000/api/training/retrain -H "Content-Type: application/json" -d '{"force": true}'
```

### Full Docker Setup

Runs MySQL and the backend (which also serves the frontend) as containers:

```bash
docker-compose up -d --build
```

One-time seed (categories, training data, initial model), run inside the backend container:

```bash
docker exec docclassifier-backend python seed_rvlcdip.py
```

Open [http://localhost:8080](http://localhost:8080) in your browser.

## API Reference

### Documents
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/documents` | List documents (paginated, filterable) |
| GET | `/api/documents/:id` | Get document with full details |
| POST | `/api/documents/upload` | Upload & auto-classify a document |
| DELETE | `/api/documents/:id` | Delete a document |
| PUT | `/api/documents/:id/label` | Manually label a document |
| GET | `/api/documents/stats` | Dashboard statistics |

### Classification
| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/classify/text` | Classify raw text |
| POST | `/api/classify/batch` | Batch classify (up to 100 texts) |

### Training & Models
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/api/training/data` | List training data |
| POST | `/api/training/data` | Add training sample |
| POST | `/api/training/retrain` | Trigger model retraining |
| GET | `/api/training/models` | List all model versions |
| POST | `/api/training/models/:id/activate` | Set model as active |
| GET | `/api/training/drift` | Get drift/confidence report |
| GET | `/api/training/categories` | List categories |

## ML Pipeline Details

- **Feature Extraction**: TF-IDF with 10,000 max features, (1,2)-gram range, sublinear TF, English stop words
- **Classifier**: LinearSVC wrapped in CalibratedClassifierCV for probability estimates
- **Validation**: Stratified K-Fold cross-validation (adaptive fold count)
- **Metrics**: Accuracy, Precision, Recall, F1 (weighted)
- **Versioning**: Every trained model is saved with metrics; only promoted if it improves on the active model
- **Retraining**: APScheduler checks every 6 hours; triggers retrain on confidence drift or new training data

## Database Schema

5 normalized tables with 10 targeted indexes:

- `categories` — Document categories with color coding
- `documents` — Uploaded files with extracted text and classification
- `training_data` — Labeled text samples (seed, manual, confirmed_prediction)
- `model_versions` — Trained model records with metrics and version control
- `predictions` — Prediction audit log tied to document and model version

## Benchmark: Model Comparison (RVL-CDIP)

The [`benchmark/`](benchmark/README.md) module is a standalone research pipeline that
compares three document-classification approaches on a stratified 10,000-image
subset of [RVL-CDIP](https://huggingface.co/datasets/chainyo/rvl-cdip) (16 document
classes: letter, form, invoice, resume, memo, etc.), evaluated on a 2,000-document
held-out test set:

| Model | Accuracy | F1 (weighted) | Train time | Inference/doc |
|---|---|---|---|---|
| DistilBERT (fine-tuned) | 71.8% | 0.719 | 176s (GPU) | 1.7ms |
| TF-IDF + SVM | 70.2% | 0.701 | 6s (CPU) | 0.2ms |
| MiniLM + LogisticRegression | 62.0% | 0.613 | 11s (GPU) | 1.2ms |

Pipeline: Parquet-shard dataset acquisition → GPU OCR (EasyOCR) → three training
scripts → confusion matrices / error analysis / comparison report. See
[`benchmark/README.md`](benchmark/README.md) for setup and how to reproduce, and
[`benchmark/results/REPORT.md`](benchmark/results/REPORT.md) for the full write-up.

**The winning TF-IDF+SVM approach now powers the live classifier** — the production
app's categories were switched to RVL-CDIP's 16 document types, seeded with the same
OCR'd training text (`seed_rvlcdip.py`, see Quick Start above).

## Project Structure

```
doc-classifier/
├── frontend/
│   ├── index.html      # SPA shell with navigation
│   ├── index.css       # Dark theme design system
│   └── app.js          # API client, router, 5 pages
├── backend/
│   ├── app/
│   │   ├── __init__.py         # Flask factory + APScheduler
│   │   ├── config.py           # Configuration
│   │   ├── models/
│   │   │   ├── document.py     # Category, Document, TrainingData
│   │   │   └── ml_model.py     # ModelVersion, Prediction
│   │   ├── routes/
│   │   │   ├── documents.py    # Document CRUD endpoints
│   │   │   ├── classify.py     # Classification endpoints
│   │   │   └── training.py     # Training & model management
│   │   ├── services/
│   │   │   ├── classifier.py   # TF-IDF + SVM pipeline
│   │   │   ├── retrainer.py    # Drift detection & auto-retrain
│   │   │   └── document_service.py  # Document business logic
│   │   └── utils/
│   │       ├── text_extraction.py   # PDF/DOCX/TXT extraction
│   │       └── validators.py        # Input validation
│   ├── migrations/
│   │   └── schema.sql          # MySQL schema with indexes
│   ├── run.py                  # Entry point
│   ├── seed_rvlcdip.py         # Seeds 16 RVL-CDIP categories + ~8K samples, trains initial model
│   ├── seed_data/
│   │   └── rvlcdip_training.csv  # Training text exported from benchmark/ OCR output
│   ├── Dockerfile
│   └── requirements.txt
├── benchmark/                   # Standalone RVL-CDIP model comparison (see above)
│   ├── download_dataset.py     # Stratified sample from HF Parquet shards
│   ├── extract_text.py         # GPU OCR (EasyOCR), checkpointed/resumable
│   ├── train_tfidf_svm.py      # Baseline: TF-IDF + LinearSVC
│   ├── train_distilbert.py     # Fine-tuned DistilBERT (GPU)
│   ├── train_minilm.py         # Frozen MiniLM embeddings + LogisticRegression
│   ├── evaluate.py             # Comparison report, confusion matrices
│   ├── run_all.py              # End-to-end orchestrator
│   ├── results/                # Metrics, confusion matrices, REPORT.md
│   └── requirements.txt
├── docker-compose.yml
├── .env
└── README.md
```

## License

MIT
