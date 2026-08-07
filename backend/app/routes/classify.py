from flask import Blueprint, request, jsonify
from app.services.classifier import classifier
from app.utils.validators import validate_text_input

classify_bp = Blueprint('classify', __name__)


@classify_bp.route('/text', methods=['POST'])
def classify_text():
    """Classify raw text input."""
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({'error': 'text field is required'}), 400

    is_valid, error = validate_text_input(data['text'])
    if not is_valid:
        return jsonify({'error': error}), 400

    try:
        result = classifier.predict(data['text'])
        return jsonify(result)
    except RuntimeError as e:
        return jsonify({'error': str(e)}), 503
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@classify_bp.route('/batch', methods=['POST'])
def classify_batch():
    """Classify multiple texts at once."""
    data = request.get_json()
    if not data or 'texts' not in data:
        return jsonify({'error': 'texts array is required'}), 400

    texts = data['texts']
    if not isinstance(texts, list) or len(texts) == 0:
        return jsonify({'error': 'texts must be a non-empty array'}), 400

    if len(texts) > 100:
        return jsonify({'error': 'Maximum 100 texts per batch'}), 400

    try:
        results = classifier.predict_batch(texts)
        return jsonify({'results': results, 'count': len(results)})
    except RuntimeError as e:
        return jsonify({'error': str(e)}), 503
    except Exception as e:
        return jsonify({'error': str(e)}), 500
