import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    SECRET_KEY = os.getenv('FLASK_SECRET_KEY', 'dev-secret-key')
    
    # MySQL via PyMySQL
    MYSQL_USER = os.getenv('MYSQL_USER', 'docuser')
    MYSQL_PASSWORD = os.getenv('MYSQL_PASSWORD', 'docpass123')
    MYSQL_HOST = os.getenv('MYSQL_HOST', '127.0.0.1')
    MYSQL_PORT = os.getenv('MYSQL_PORT', '3307')
    MYSQL_DATABASE = os.getenv('MYSQL_DATABASE', 'doc_classifier')
    
    SQLALCHEMY_DATABASE_URI = (
        f"mysql+pymysql://{MYSQL_USER}:{MYSQL_PASSWORD}"
        f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}"
        f"?charset=utf8mb4"
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    SQLALCHEMY_ENGINE_OPTIONS = {
        'pool_size': 10,
        'pool_recycle': 3600,
        'pool_pre_ping': True,
    }
    
    # File uploads
    BASE_DIR = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
    UPLOAD_DIR = os.path.join(BASE_DIR, os.getenv('UPLOAD_DIR', 'uploads'))
    MODEL_DIR = os.path.join(BASE_DIR, os.getenv('MODEL_DIR', 'models'))
    MAX_CONTENT_LENGTH = int(os.getenv('MAX_CONTENT_LENGTH', 16 * 1024 * 1024))
    
    ALLOWED_EXTENSIONS = {'txt', 'pdf', 'docx'}
    
    # ML defaults
    TFIDF_MAX_FEATURES = 10000
    TFIDF_NGRAM_RANGE = (1, 2)
    MIN_TRAINING_SAMPLES = 50
    RETRAIN_CONFIDENCE_THRESHOLD = 0.6
    CV_FOLDS = 5
