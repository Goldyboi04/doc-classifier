import os
import re
import PyPDF2
import docx


def extract_text(file_path):
    """Extract text content from a file based on its extension."""
    ext = os.path.splitext(file_path)[1].lower()

    extractors = {
        '.txt': _extract_txt,
        '.pdf': _extract_pdf,
        '.docx': _extract_docx,
    }

    extractor = extractors.get(ext)
    if not extractor:
        raise ValueError(f"Unsupported file type: {ext}")

    raw_text = extractor(file_path)
    return clean_text(raw_text)


def _extract_txt(file_path):
    encodings = ['utf-8', 'latin-1', 'cp1252']
    for enc in encodings:
        try:
            with open(file_path, 'r', encoding=enc) as f:
                return f.read()
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError("Could not decode text file with any supported encoding")


def _extract_pdf(file_path):
    text_parts = []
    with open(file_path, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    return '\n'.join(text_parts)


def _extract_docx(file_path):
    doc = docx.Document(file_path)
    return '\n'.join(paragraph.text for paragraph in doc.paragraphs if paragraph.text.strip())


def clean_text(text):
    """Normalize text for ML processing."""
    if not text:
        return ''
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove non-printable characters
    text = re.sub(r'[^\x20-\x7E\n]', '', text)
    # Strip leading/trailing whitespace
    text = text.strip()
    return text


def get_mime_type(filename):
    """Get MIME type from filename extension."""
    ext = os.path.splitext(filename)[1].lower()
    mime_map = {
        '.txt': 'text/plain',
        '.pdf': 'application/pdf',
        '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
    }
    return mime_map.get(ext, 'application/octet-stream')
