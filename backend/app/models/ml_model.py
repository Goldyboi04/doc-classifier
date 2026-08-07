from app import db
from datetime import datetime, timezone


def _utcnow():
    return datetime.now(timezone.utc)


class ModelVersion(db.Model):
    __tablename__ = 'model_versions'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    version = db.Column(db.String(50), nullable=False, unique=True)
    file_path = db.Column(db.String(500), nullable=False)
    accuracy = db.Column(db.Float)
    precision_score = db.Column(db.Float)
    recall_score = db.Column(db.Float)
    f1_score = db.Column(db.Float)
    training_samples = db.Column(db.Integer)
    feature_count = db.Column(db.Integer)
    is_active = db.Column(db.Boolean, default=False)
    trained_at = db.Column(db.DateTime, default=_utcnow)
    notes = db.Column(db.Text)

    predictions = db.relationship('Prediction', backref='model_version', lazy='dynamic')

    def to_dict(self):
        return {
            'id': self.id,
            'version': self.version,
            'accuracy': self.accuracy,
            'precision_score': self.precision_score,
            'recall_score': self.recall_score,
            'f1_score': self.f1_score,
            'training_samples': self.training_samples,
            'feature_count': self.feature_count,
            'is_active': self.is_active,
            'trained_at': self.trained_at.isoformat() if self.trained_at else None,
            'notes': self.notes,
        }


class Prediction(db.Model):
    __tablename__ = 'predictions'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    document_id = db.Column(db.Integer, db.ForeignKey('documents.id', ondelete='CASCADE'),
                            nullable=False)
    model_version_id = db.Column(db.Integer, db.ForeignKey('model_versions.id', ondelete='CASCADE'),
                                 nullable=False)
    category_id = db.Column(db.Integer, db.ForeignKey('categories.id', ondelete='CASCADE'),
                            nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    predicted_at = db.Column(db.DateTime, default=_utcnow)

    category = db.relationship('Category')

    def to_dict(self):
        return {
            'id': self.id,
            'document_id': self.document_id,
            'model_version': self.model_version.version if self.model_version else None,
            'category': self.category.to_dict() if self.category else None,
            'confidence': self.confidence,
            'predicted_at': self.predicted_at.isoformat() if self.predicted_at else None,
        }
