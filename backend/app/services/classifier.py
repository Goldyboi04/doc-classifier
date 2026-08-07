import os
import logging
import joblib
import numpy as np
from datetime import datetime, timezone
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_validate

from app import db
from app.models import Category, TrainingData, ModelVersion

logger = logging.getLogger('doc_classifier.classifier')


class DocumentClassifier:
    """Production ML pipeline for document classification using TF-IDF + LinearSVC."""

    def __init__(self, app=None):
        self.app = app
        self.pipeline = None
        self.category_map = {}  # id -> name
        self.reverse_map = {}   # name -> id

    def init_app(self, app):
        self.app = app
        self._load_active_model()

    def _load_active_model(self):
        """Load the currently active model from disk."""
        try:
            active = ModelVersion.query.filter_by(is_active=True).first()
            if active and os.path.exists(active.file_path):
                saved = joblib.load(active.file_path)
                self.pipeline = saved['pipeline']
                self.category_map = saved['category_map']
                self.reverse_map = {v: k for k, v in self.category_map.items()}
                logger.info(f"Loaded active model: {active.version}")
                return True
        except Exception as e:
            logger.error(f"Failed to load model: {e}", exc_info=True)
        return False

    def train(self, notes=None):
        """Train a new model on all available training data.
        
        Returns dict with model metrics and version info.
        """
        # Fetch training data
        training_records = TrainingData.query.all()
        if len(training_records) < 10:
            raise ValueError(f"Not enough training data ({len(training_records)} samples). Need at least 10.")

        # Build category mapping from DB
        categories = Category.query.all()
        self.category_map = {cat.id: cat.name for cat in categories}
        self.reverse_map = {v: k for k, v in self.category_map.items()}

        # Prepare data
        texts = [r.text_content for r in training_records]
        labels = [self.category_map[r.category_id] for r in training_records]

        logger.info(f"Training on {len(texts)} samples across {len(set(labels))} categories")

        # Build pipeline: TF-IDF -> CalibratedClassifierCV(LinearSVC)
        # CalibratedClassifierCV wraps LinearSVC to produce probability estimates
        base_svc = LinearSVC(
            max_iter=10000,
            class_weight='balanced',
            random_state=42
        )
        
        tfidf_params = {
            'max_features': self.app.config.get('TFIDF_MAX_FEATURES', 10000),
            'ngram_range': self.app.config.get('TFIDF_NGRAM_RANGE', (1, 2)),
            'sublinear_tf': True,
            'strip_accents': 'unicode',
            'stop_words': 'english',
            'min_df': 2,
            'max_df': 0.95,
        }

        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(**tfidf_params)),
            ('clf', CalibratedClassifierCV(base_svc, cv=3)),
        ])

        # Cross-validation to compute metrics
        unique_labels = list(set(labels))
        n_splits = min(self.app.config.get('CV_FOLDS', 5), len(unique_labels))
        n_splits = min(n_splits, min(np.bincount([unique_labels.index(l) for l in labels])))
        n_splits = max(n_splits, 2)

        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        cv_results = cross_validate(
            self.pipeline, texts, labels, cv=cv,
            scoring=['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted'],
            return_train_score=False
        )

        metrics = {
            'accuracy': float(np.mean(cv_results['test_accuracy'])),
            'precision': float(np.mean(cv_results['test_precision_weighted'])),
            'recall': float(np.mean(cv_results['test_recall_weighted'])),
            'f1': float(np.mean(cv_results['test_f1_weighted'])),
        }

        logger.info(f"CV metrics - Accuracy: {metrics['accuracy']:.4f}, F1: {metrics['f1']:.4f}")

        # Train final model on ALL data
        self.pipeline.fit(texts, labels)

        # Get feature count from vectorizer
        feature_count = len(self.pipeline.named_steps['tfidf'].vocabulary_)

        # Determine version number
        latest = ModelVersion.query.order_by(ModelVersion.id.desc()).first()
        version_num = 1 if not latest else int(latest.version.replace('v', '')) + 1
        version = f"v{version_num}"

        # Save model to disk
        model_path = os.path.join(self.app.config['MODEL_DIR'], f"model_{version}.joblib")
        joblib.dump({
            'pipeline': self.pipeline,
            'category_map': self.category_map,
            'trained_at': datetime.now(timezone.utc).isoformat(),
        }, model_path)

        # Deactivate all previous models
        ModelVersion.query.update({ModelVersion.is_active: False})

        # Create new model version record
        model_record = ModelVersion(
            version=version,
            file_path=model_path,
            accuracy=metrics['accuracy'],
            precision_score=metrics['precision'],
            recall_score=metrics['recall'],
            f1_score=metrics['f1'],
            training_samples=len(texts),
            feature_count=feature_count,
            is_active=True,
            notes=notes or f"Trained on {len(texts)} samples across {len(unique_labels)} categories",
        )
        db.session.add(model_record)
        db.session.commit()

        logger.info(f"Model {version} trained and saved. Accuracy: {metrics['accuracy']:.4f}")

        return {
            'version': version,
            'metrics': metrics,
            'training_samples': len(texts),
            'feature_count': feature_count,
            'categories': unique_labels,
        }

    def predict(self, text):
        """Classify a single text document.
        
        Returns dict with predicted category info and confidence scores.
        """
        if self.pipeline is None:
            if not self._load_active_model():
                raise RuntimeError("No trained model available. Please train a model first.")

        # Get prediction and probabilities
        predicted_label = self.pipeline.predict([text])[0]
        probabilities = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.classes_

        # Build confidence scores for all categories
        confidence_scores = {}
        for cls, prob in zip(classes, probabilities):
            cat_id = self.reverse_map.get(cls)
            confidence_scores[cls] = {
                'category_id': cat_id,
                'category_name': cls,
                'confidence': float(prob),
            }

        predicted_cat_id = self.reverse_map.get(predicted_label)
        top_confidence = float(max(probabilities))

        return {
            'predicted_category_id': predicted_cat_id,
            'predicted_category': predicted_label,
            'confidence': top_confidence,
            'all_scores': confidence_scores,
        }

    def predict_batch(self, texts):
        """Classify multiple texts at once."""
        if self.pipeline is None:
            if not self._load_active_model():
                raise RuntimeError("No trained model available.")

        results = []
        predicted_labels = self.pipeline.predict(texts)
        probabilities = self.pipeline.predict_proba(texts)

        for text, label, probs in zip(texts, predicted_labels, probabilities):
            top_confidence = float(max(probs))
            cat_id = self.reverse_map.get(label)
            results.append({
                'predicted_category_id': cat_id,
                'predicted_category': label,
                'confidence': top_confidence,
            })

        return results

    @property
    def is_loaded(self):
        return self.pipeline is not None


# Singleton instance
classifier = DocumentClassifier()
