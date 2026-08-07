import logging
from datetime import datetime, timezone, timedelta
from sqlalchemy import func

from app import db
from app.models import Document, TrainingData, ModelVersion, Prediction
from app.services.classifier import classifier

logger = logging.getLogger('doc_classifier.retrainer')


class Retrainer:
    """Automated retraining pipeline with drift detection and version control."""

    def __init__(self, app=None):
        self.app = app

    def init_app(self, app):
        self.app = app

    def check_should_retrain(self):
        """Check if retraining is warranted based on prediction confidence drift.
        
        Returns (should_retrain, reason).
        """
        threshold = self.app.config.get('RETRAIN_CONFIDENCE_THRESHOLD', 0.6)

        # Check recent prediction confidence
        recent_cutoff = datetime.now(timezone.utc) - timedelta(days=7)
        recent_preds = Prediction.query.filter(
            Prediction.predicted_at >= recent_cutoff
        ).all()

        if len(recent_preds) < 10:
            return False, "Not enough recent predictions to assess drift"

        avg_confidence = sum(p.confidence for p in recent_preds) / len(recent_preds)

        if avg_confidence < threshold:
            return True, f"Average confidence dropped to {avg_confidence:.2f} (threshold: {threshold})"

        # Check if there's significant new manual training data since last model
        active_model = ModelVersion.query.filter_by(is_active=True).first()
        if active_model:
            new_training = TrainingData.query.filter(
                TrainingData.created_at > active_model.trained_at,
                TrainingData.source.in_(['manual', 'confirmed_prediction'])
            ).count()

            if new_training >= 50:
                return True, f"{new_training} new training samples added since last model"

        return False, "No retraining needed"

    def retrain(self, force=False, notes=None):
        """Execute retraining pipeline.
        
        1. Check if retraining is warranted (unless force=True)
        2. Train new model
        3. Compare against active model
        4. Promote only if improved (unless force=True)
        """
        if not force:
            should_retrain, reason = self.check_should_retrain()
            if not should_retrain:
                return {'retrained': False, 'reason': reason}

        # Get current active model metrics for comparison
        active_model = ModelVersion.query.filter_by(is_active=True).first()
        old_accuracy = active_model.accuracy if active_model else 0

        logger.info(f"Starting retraining (force={force}). Previous accuracy: {old_accuracy:.4f}")

        # Train new model
        result = classifier.train(notes=notes)

        # Check if new model is better
        new_accuracy = result['metrics']['accuracy']
        improved = new_accuracy >= old_accuracy

        if not improved and not force:
            # Rollback: reactivate old model
            new_model = ModelVersion.query.filter_by(version=result['version']).first()
            new_model.is_active = False
            if active_model:
                active_model.is_active = True
            db.session.commit()
            classifier._load_active_model()

            logger.warning(
                f"New model {result['version']} ({new_accuracy:.4f}) did not improve "
                f"on active ({old_accuracy:.4f}). Rolled back."
            )

            return {
                'retrained': True,
                'promoted': False,
                'reason': f"New model ({new_accuracy:.4f}) did not improve on active ({old_accuracy:.4f})",
                'new_version': result['version'],
                'metrics': result['metrics'],
            }

        logger.info(
            f"Model {result['version']} promoted. "
            f"Accuracy: {new_accuracy:.4f} (delta: {new_accuracy - old_accuracy:+.4f})"
        )

        return {
            'retrained': True,
            'promoted': True,
            'version': result['version'],
            'metrics': result['metrics'],
            'training_samples': result['training_samples'],
            'improvement': new_accuracy - old_accuracy if old_accuracy else None,
        }

    def get_drift_report(self):
        """Generate a report on model performance drift."""
        active_model = ModelVersion.query.filter_by(is_active=True).first()
        if not active_model:
            return {'status': 'no_model', 'message': 'No active model found'}

        # Confidence over last 30 days in weekly buckets
        buckets = []
        for weeks_ago in range(4, -1, -1):
            start = datetime.now(timezone.utc) - timedelta(weeks=weeks_ago + 1)
            end = datetime.now(timezone.utc) - timedelta(weeks=weeks_ago)

            avg = db.session.query(func.avg(Prediction.confidence)).filter(
                Prediction.predicted_at.between(start, end)
            ).scalar()

            count = Prediction.query.filter(
                Prediction.predicted_at.between(start, end)
            ).count()

            buckets.append({
                'week': f"-{weeks_ago}w" if weeks_ago > 0 else "current",
                'avg_confidence': float(avg) if avg else None,
                'prediction_count': count,
            })

        should_retrain, reason = self.check_should_retrain()

        return {
            'active_model': active_model.to_dict(),
            'confidence_trend': buckets,
            'should_retrain': should_retrain,
            'reason': reason,
        }


# Singleton
retrainer = Retrainer()
