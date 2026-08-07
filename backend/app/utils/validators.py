import os
from werkzeug.utils import secure_filename


ALLOWED_EXTENSIONS = {'txt', 'pdf', 'docx'}


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def validate_upload(file):
    """Validate an uploaded file. Returns (is_valid, error_message)."""
    if not file or file.filename == '':
        return False, 'No file selected'

    if not allowed_file(file.filename):
        exts = ', '.join(ALLOWED_EXTENSIONS)
        return False, f'File type not allowed. Supported: {exts}'

    return True, None


def sanitize_filename(filename):
    """Sanitize filename and make it unique."""
    import uuid
    safe_name = secure_filename(filename)
    name, ext = os.path.splitext(safe_name)
    unique_name = f"{name}_{uuid.uuid4().hex[:8]}{ext}"
    return unique_name


def validate_text_input(text, min_length=10):
    """Validate text input for classification."""
    if not text or not text.strip():
        return False, 'Text content is required'
    if len(text.strip()) < min_length:
        return False, f'Text must be at least {min_length} characters'
    return True, None
