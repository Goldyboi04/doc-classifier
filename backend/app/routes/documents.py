from flask import Blueprint, request, jsonify, current_app
from app.services.document_service import DocumentService
from app.utils.validators import validate_upload

documents_bp = Blueprint('documents', __name__)


@documents_bp.route('', methods=['GET'])
def list_documents():
    """List documents with pagination and filtering."""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 20, type=int)
    category_id = request.args.get('category_id', type=int)
    search = request.args.get('search', type=str)

    result = DocumentService.get_documents(
        page=page, per_page=per_page,
        category_id=category_id, search=search
    )
    return jsonify(result)


@documents_bp.route('/<int:doc_id>', methods=['GET'])
def get_document(doc_id):
    """Get a single document with full details."""
    result = DocumentService.get_document(doc_id)
    return jsonify(result)


@documents_bp.route('/upload', methods=['POST'])
def upload_document():
    """Upload and classify a document."""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400

    file = request.files['file']
    is_valid, error = validate_upload(file)
    if not is_valid:
        return jsonify({'error': error}), 400

    try:
        doc, prediction = DocumentService.upload_and_classify(
            file, current_app.config['UPLOAD_DIR']
        )
        result = doc.to_dict()
        if prediction:
            result['classification'] = prediction
        return jsonify(result), 201
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@documents_bp.route('/<int:doc_id>', methods=['DELETE'])
def delete_document(doc_id):
    """Delete a document."""
    try:
        DocumentService.delete_document(doc_id)
        return jsonify({'message': 'Document deleted'}), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@documents_bp.route('/<int:doc_id>/label', methods=['PUT'])
def label_document(doc_id):
    """Manually label or correct a document's classification."""
    data = request.get_json()
    if not data or 'category_id' not in data:
        return jsonify({'error': 'category_id is required'}), 400

    try:
        doc = DocumentService.label_document(doc_id, data['category_id'])

        # Optionally add to training data
        if data.get('add_to_training', False) and doc.extracted_text:
            from app import db
            from app.models import TrainingData
            td = TrainingData(
                text_content=doc.extracted_text,
                category_id=data['category_id'],
                source='confirmed_prediction',
            )
            db.session.add(td)
            db.session.commit()

        return jsonify(doc.to_dict())
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@documents_bp.route('/stats', methods=['GET'])
def get_stats():
    """Get dashboard statistics."""
    stats = DocumentService.get_stats()
    return jsonify(stats)
