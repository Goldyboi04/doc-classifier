from app import db
from datetime import datetime, timezone


def _utcnow():
    return datetime.now(timezone.utc)


class Category(db.Model):
    __tablename__ = 'categories'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    name = db.Column(db.String(100), nullable=False, unique=True)
    description = db.Column(db.Text)
    color = db.Column(db.String(7), default='#6366f1')
    created_at = db.Column(db.DateTime, default=_utcnow)

    documents = db.relationship('Document', backref='category', lazy='dynamic')
    training_data = db.relationship('TrainingData', backref='category', lazy='dynamic')

    def to_dict(self):
        return {
            'id': self.id,
            'name': self.name,
            'description': self.description,
            'color': self.color,
            'created_at': self.created_at.isoformat() if self.created_at else None,
            'document_count': self.documents.count(),
        }


class Document(db.Model):
    __tablename__ = 'documents'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    filename = db.Column(db.String(255), nullable=False)
    original_filename = db.Column(db.String(255), nullable=False)
    file_path = db.Column(db.String(500), nullable=False)
    file_size = db.Column(db.Integer, nullable=False)
    mime_type = db.Column(db.String(100))
    extracted_text = db.Column(db.Text)
    category_id = db.Column(db.Integer, db.ForeignKey('categories.id', ondelete='SET NULL'))
    confidence_score = db.Column(db.Float)
    is_manually_labeled = db.Column(db.Boolean, default=False)
    uploaded_at = db.Column(db.DateTime, default=_utcnow)
    classified_at = db.Column(db.DateTime)

    predictions = db.relationship('Prediction', backref='document', lazy='dynamic',
                                  cascade='all, delete-orphan')

    def to_dict(self, include_text=False):
        result = {
            'id': self.id,
            'filename': self.original_filename,
            'file_size': self.file_size,
            'mime_type': self.mime_type,
            'category': self.category.to_dict() if self.category else None,
            'confidence_score': self.confidence_score,
            'is_manually_labeled': self.is_manually_labeled,
            'uploaded_at': self.uploaded_at.isoformat() if self.uploaded_at else None,
            'classified_at': self.classified_at.isoformat() if self.classified_at else None,
        }
        if include_text:
            result['extracted_text'] = self.extracted_text
        return result


class TrainingData(db.Model):
    __tablename__ = 'training_data'

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    text_content = db.Column(db.Text, nullable=False)
    category_id = db.Column(db.Integer, db.ForeignKey('categories.id', ondelete='CASCADE'),
                            nullable=False)
    source = db.Column(db.Enum('seed', 'manual', 'confirmed_prediction'), default='manual')
    created_at = db.Column(db.DateTime, default=_utcnow)

    def to_dict(self):
        return {
            'id': self.id,
            'text_preview': self.text_content[:200] + '...' if len(self.text_content) > 200 else self.text_content,
            'category': self.category.to_dict() if self.category else None,
            'source': self.source,
            'created_at': self.created_at.isoformat() if self.created_at else None,
        }
