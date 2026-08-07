import os
import logging
from datetime import datetime, timezone
from werkzeug.utils import secure_filename
from sqlalchemy import text as sql_text

from app import db
from app.models import Document, Prediction, ModelVersion
from app.utils.text_extraction import extract_text, get_mime_type
from app.utils.validators import sanitize_filename
from app.services.classifier import classifier

logger = logging.getLogger('doc_classifier.document_service')


class DocumentService:
    """Business logic for document upload, classification, and management."""

    @staticmethod
    def upload_and_classify(file, upload_dir, auto_classify=True):
        """Upload a document, extract text, and optionally classify it.
        
        Returns the created Document instance.
        """
        original_name = secure_filename(file.filename)
        safe_name = sanitize_filename(original_name)
        file_path = os.path.join(upload_dir, safe_name)

        try:
            # Save file
            file.save(file_path)
            file_size = os.path.getsize(file_path)

            # Extract text
            extracted_text = extract_text(file_path)

            # Create document record
            doc = Document(
                filename=safe_name,
                original_filename=original_name,
                file_path=file_path,
                file_size=file_size,
                mime_type=get_mime_type(original_name),
                extracted_text=extracted_text,
            )

            db.session.add(doc)
            db.session.flush()  # Get the ID

            # Auto-classify if model is available
            prediction_result = None
            if auto_classify and classifier.is_loaded:
                try:
                    prediction_result = classifier.predict(extracted_text)
                    doc.category_id = prediction_result['predicted_category_id']
                    doc.confidence_score = prediction_result['confidence']
                    doc.classified_at = datetime.now(timezone.utc)

                    # Record prediction
                    active_model = ModelVersion.query.filter_by(is_active=True).first()
                    if active_model:
                        pred = Prediction(
                            document_id=doc.id,
                            model_version_id=active_model.id,
                            category_id=prediction_result['predicted_category_id'],
                            confidence=prediction_result['confidence'],
                        )
                        db.session.add(pred)
                except Exception as e:
                    logger.error(f"Classification failed for document {doc.id}: {e}", exc_info=True)

            db.session.commit()
            logger.info(f"Uploaded document: {original_name} (id={doc.id})")
            return doc, prediction_result

        except Exception as e:
            # Clean up orphaned file on failure
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.debug(f"Cleaned up orphaned file: {file_path}")
            raise

    @staticmethod
    def get_documents(page=1, per_page=20, category_id=None, search=None):
        """Get paginated list of documents with optional filtering."""
        query = Document.query

        if category_id:
            query = query.filter(Document.category_id == category_id)

        if search:
            # Use MySQL FULLTEXT index for real full-text search
            query = query.filter(
                sql_text("MATCH(extracted_text) AGAINST(:search IN BOOLEAN MODE)")
            ).params(search=search)

        query = query.order_by(Document.uploaded_at.desc())
        pagination = query.paginate(page=page, per_page=per_page, error_out=False)

        return {
            'documents': [d.to_dict() for d in pagination.items],
            'total': pagination.total,
            'page': pagination.page,
            'pages': pagination.pages,
            'per_page': per_page,
        }

    @staticmethod
    def get_document(doc_id):
        """Get a single document with full details."""
        doc = Document.query.get_or_404(doc_id)
        result = doc.to_dict(include_text=True)

        # Include prediction history
        predictions = Prediction.query.filter_by(document_id=doc_id).order_by(
            Prediction.predicted_at.desc()
        ).all()
        result['predictions'] = [p.to_dict() for p in predictions]

        return result

    @staticmethod
    def label_document(doc_id, category_id):
        """Manually label or correct a document's classification."""
        doc = Document.query.get_or_404(doc_id)
        doc.category_id = category_id
        doc.is_manually_labeled = True
        doc.classified_at = datetime.now(timezone.utc)
        db.session.commit()
        return doc

    @staticmethod
    def delete_document(doc_id):
        """Delete a document and its file."""
        doc = Document.query.get_or_404(doc_id)
        # Remove file from disk
        if os.path.exists(doc.file_path):
            os.remove(doc.file_path)
        db.session.delete(doc)
        db.session.commit()
        logger.info(f"Deleted document {doc_id}: {doc.original_filename}")
        return True

    @staticmethod
    def get_stats():
        """Get dashboard statistics."""
        from sqlalchemy import func
        from app.models import Category

        total_docs = Document.query.count()
        classified_docs = Document.query.filter(Document.category_id.isnot(None)).count()
        manually_labeled = Document.query.filter_by(is_manually_labeled=True).count()

        # Average confidence
        avg_confidence = db.session.query(func.avg(Document.confidence_score)).filter(
            Document.confidence_score.isnot(None)
        ).scalar()

        # Category distribution
        category_stats = db.session.query(
            Category.name,
            Category.color,
            func.count(Document.id)
        ).outerjoin(Document).group_by(Category.id).all()

        # Active model info
        active_model = ModelVersion.query.filter_by(is_active=True).first()

        # Recent documents
        recent = Document.query.order_by(Document.uploaded_at.desc()).limit(5).all()

        # Training data count
        from app.models import TrainingData
        training_count = TrainingData.query.count()

        return {
            'total_documents': total_docs,
            'classified_documents': classified_docs,
            'manually_labeled': manually_labeled,
            'avg_confidence': float(avg_confidence) if avg_confidence else 0,
            'category_distribution': [
                {'name': name, 'color': color, 'count': count}
                for name, color, count in category_stats
            ],
            'active_model': active_model.to_dict() if active_model else None,
            'recent_documents': [d.to_dict() for d in recent],
            'training_data_count': training_count,
        }
