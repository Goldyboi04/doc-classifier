from flask import Blueprint, request, jsonify
from app import db
from app.models import TrainingData, Category, ModelVersion
from app.services.classifier import classifier
from app.services.retrainer import retrainer

training_bp = Blueprint('training', __name__)


@training_bp.route('/data', methods=['GET'])
def list_training_data():
    """List training data with pagination and category breakdown."""
    page = request.args.get('page', 1, type=int)
    per_page = request.args.get('per_page', 50, type=int)
    category_id = request.args.get('category_id', type=int)

    query = TrainingData.query
    if category_id:
        query = query.filter_by(category_id=category_id)

    query = query.order_by(TrainingData.created_at.desc())
    pagination = query.paginate(page=page, per_page=per_page, error_out=False)

    # Category breakdown
    from sqlalchemy import func
    breakdown = db.session.query(
        Category.name, Category.color, func.count(TrainingData.id)
    ).join(TrainingData).group_by(Category.id).all()

    return jsonify({
        'data': [td.to_dict() for td in pagination.items],
        'total': pagination.total,
        'page': pagination.page,
        'pages': pagination.pages,
        'category_breakdown': [
            {'name': name, 'color': color, 'count': count}
            for name, color, count in breakdown
        ],
    })


@training_bp.route('/data', methods=['POST'])
def add_training_data():
    """Add new training sample."""
    data = request.get_json()
    if not data:
        return jsonify({'error': 'Request body is required'}), 400

    text = data.get('text', '').strip()
    category_id = data.get('category_id')

    if not text or len(text) < 10:
        return jsonify({'error': 'Text must be at least 10 characters'}), 400
    if not category_id:
        return jsonify({'error': 'category_id is required'}), 400

    # Verify category exists
    category = Category.query.get(category_id)
    if not category:
        return jsonify({'error': 'Invalid category_id'}), 400

    td = TrainingData(
        text_content=text,
        category_id=category_id,
        source='manual',
    )
    db.session.add(td)
    db.session.commit()

    return jsonify(td.to_dict()), 201


@training_bp.route('/retrain', methods=['POST'])
def retrain_model():
    """Trigger model retraining."""
    data = request.get_json() or {}
    force = data.get('force', True)
    notes = data.get('notes', '')

    try:
        result = retrainer.retrain(force=force, notes=notes)
        return jsonify(result)
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@training_bp.route('/models', methods=['GET'])
def list_models():
    """List all model versions with metrics."""
    models = ModelVersion.query.order_by(ModelVersion.trained_at.desc()).all()
    return jsonify({
        'models': [m.to_dict() for m in models],
        'total': len(models),
    })


@training_bp.route('/models/<int:model_id>/activate', methods=['POST'])
def activate_model(model_id):
    """Set a model version as active."""
    model = ModelVersion.query.get_or_404(model_id)

    # Deactivate all others
    ModelVersion.query.update({ModelVersion.is_active: False})
    model.is_active = True
    db.session.commit()

    # Reload the active model
    classifier._load_active_model()

    return jsonify(model.to_dict())


@training_bp.route('/drift', methods=['GET'])
def get_drift_report():
    """Get model performance drift report."""
    report = retrainer.get_drift_report()
    return jsonify(report)


@training_bp.route('/categories', methods=['GET'])
def list_categories():
    """List all categories."""
    categories = Category.query.all()
    return jsonify({'categories': [c.to_dict() for c in categories]})
