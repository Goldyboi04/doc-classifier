import os
import logging
from flask import Flask
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(name)s] %(levelname)s: %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)
logger = logging.getLogger('doc_classifier')


def _resolve_frontend_path():
    """Resolve the frontend directory path (works in both dev and Docker)."""
    # Docker: mounted at /frontend
    if os.path.isdir('/frontend'):
        return '/frontend'
    # Local dev: relative to backend/app/
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    local = os.path.join(os.path.dirname(base), 'frontend')
    if os.path.isdir(local):
        return local
    return None


def create_app():
    frontend_path = _resolve_frontend_path()
    app = Flask(
        __name__,
        static_folder=frontend_path,
        static_url_path='/',
    )
    app.config.from_object('app.config.Config')

    # Ensure directories exist
    os.makedirs(app.config['UPLOAD_DIR'], exist_ok=True)
    os.makedirs(app.config['MODEL_DIR'], exist_ok=True)

    # Extensions
    CORS(app, resources={r"/api/*": {"origins": "*"}})
    db.init_app(app)

    # Register blueprints
    from app.routes.documents import documents_bp
    from app.routes.classify import classify_bp
    from app.routes.training import training_bp

    app.register_blueprint(documents_bp, url_prefix='/api/documents')
    app.register_blueprint(classify_bp, url_prefix='/api/classify')
    app.register_blueprint(training_bp, url_prefix='/api/training')

    # Health check
    @app.route('/api/health')
    def health():
        return {'status': 'ok'}

    # Serve frontend
    if frontend_path:
        @app.route('/')
        def index():
            return app.send_static_file('index.html')

    # Initialize database and ML services
    with app.app_context():
        db.create_all()  # Create tables if they don't exist (local dev)

        from app.services.classifier import classifier
        from app.services.retrainer import retrainer
        classifier.init_app(app)
        retrainer.init_app(app)

    # Start automated retraining scheduler
    _start_scheduler(app)

    logger.info("Document Classifier application initialized")
    return app


def _start_scheduler(app):
    """Start APScheduler for automated retraining checks."""
    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        from app.services.retrainer import retrainer

        scheduler = BackgroundScheduler()

        def scheduled_retrain():
            with app.app_context():
                should, reason = retrainer.check_should_retrain()
                if should:
                    logger.info(f"Scheduled retraining triggered: {reason}")
                    result = retrainer.retrain(force=False)
                    logger.info(f"Retraining result: {result}")
                else:
                    logger.debug(f"Retraining check: {reason}")

        # Check every 6 hours
        scheduler.add_job(scheduled_retrain, 'interval', hours=6, id='auto_retrain')
        scheduler.start()
        logger.info("APScheduler started — retraining checks every 6 hours")
    except Exception as e:
        logger.warning(f"Failed to start scheduler: {e}")
