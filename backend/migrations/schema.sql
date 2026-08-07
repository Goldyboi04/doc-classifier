-- Document Classification App - MySQL Schema
-- Normalized with proper indexing for high-read workloads

CREATE TABLE IF NOT EXISTS categories (
    id INT AUTO_INCREMENT PRIMARY KEY,
    name VARCHAR(100) NOT NULL UNIQUE,
    description TEXT,
    color VARCHAR(7) DEFAULT '#6366f1',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_name (name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS documents (
    id INT AUTO_INCREMENT PRIMARY KEY,
    filename VARCHAR(255) NOT NULL,
    original_filename VARCHAR(255) NOT NULL,
    file_path VARCHAR(500) NOT NULL,
    file_size INT NOT NULL,
    mime_type VARCHAR(100),
    extracted_text LONGTEXT,
    category_id INT,
    confidence_score FLOAT,
    is_manually_labeled BOOLEAN DEFAULT FALSE,
    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    classified_at TIMESTAMP NULL,
    FOREIGN KEY (category_id) REFERENCES categories(id) ON DELETE SET NULL,
    INDEX idx_category (category_id),
    INDEX idx_uploaded (uploaded_at),
    INDEX idx_confidence (confidence_score),
    FULLTEXT INDEX idx_fulltext (extracted_text)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS training_data (
    id INT AUTO_INCREMENT PRIMARY KEY,
    text_content LONGTEXT NOT NULL,
    category_id INT NOT NULL,
    source ENUM('seed', 'manual', 'confirmed_prediction') DEFAULT 'manual',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (category_id) REFERENCES categories(id) ON DELETE CASCADE,
    INDEX idx_category (category_id),
    INDEX idx_source (source)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS model_versions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    version VARCHAR(50) NOT NULL UNIQUE,
    file_path VARCHAR(500) NOT NULL,
    accuracy FLOAT,
    precision_score FLOAT,
    recall_score FLOAT,
    f1_score FLOAT,
    training_samples INT,
    feature_count INT,
    is_active BOOLEAN DEFAULT FALSE,
    trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    notes TEXT,
    INDEX idx_active (is_active),
    INDEX idx_trained (trained_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

CREATE TABLE IF NOT EXISTS predictions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    document_id INT NOT NULL,
    model_version_id INT NOT NULL,
    category_id INT NOT NULL,
    confidence FLOAT NOT NULL,
    predicted_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE,
    FOREIGN KEY (model_version_id) REFERENCES model_versions(id) ON DELETE CASCADE,
    FOREIGN KEY (category_id) REFERENCES categories(id) ON DELETE CASCADE,
    INDEX idx_document (document_id),
    INDEX idx_model (model_version_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_unicode_ci;

-- Seed categories (RVL-CDIP 16-class document-type taxonomy)
INSERT INTO categories (name, description, color) VALUES
('letter', 'Personal or business correspondence', '#ef4444'),
('form', 'Structured forms and applications', '#f97316'),
('email', 'Email correspondence and threads', '#f59e0b'),
('handwritten', 'Handwritten notes and documents', '#eab308'),
('advertisement', 'Advertisements, flyers, and promotional material', '#84cc16'),
('scientific_report', 'Scientific and technical reports', '#22c55e'),
('scientific_publication', 'Scientific publications and journal articles', '#10b981'),
('specification', 'Technical specifications and standards documents', '#14b8a6'),
('file_folder', 'File folder covers and index sheets', '#06b6d4'),
('news_article', 'News articles and press clippings', '#0ea5e9'),
('budget', 'Budgets and financial planning documents', '#3b82f6'),
('invoice', 'Invoices and billing statements', '#6366f1'),
('presentation', 'Slide decks and presentation materials', '#8b5cf6'),
('questionnaire', 'Questionnaires and surveys', '#a855f7'),
('resume', 'Resumes and CVs', '#d946ef'),
('memo', 'Internal memos and notices', '#ec4899')
ON DUPLICATE KEY UPDATE name=name;
