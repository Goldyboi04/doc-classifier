/* ═══════════════════════════════════════════════════════════
   DocClassifier — Frontend Application
   SPA with hash routing, API client, and 5 pages
   ═══════════════════════════════════════════════════════════ */

(() => {
    'use strict';

    // ── Config ───────────────────────────────────────────────
    const API_BASE = '/api';

    // ── API Client ───────────────────────────────────────────
    const api = {
        async request(method, path, body, isFormData = false) {
            const opts = { method, headers: {} };
            if (body && !isFormData) {
                opts.headers['Content-Type'] = 'application/json';
                opts.body = JSON.stringify(body);
            } else if (body && isFormData) {
                opts.body = body;
            }
            const res = await fetch(`${API_BASE}${path}`, opts);
            const data = await res.json();
            if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
            return data;
        },
        getStats: () => api.request('GET', '/documents/stats'),
        getDocuments: (params) => api.request('GET', `/documents?${new URLSearchParams(params)}`),
        getDocument: (id) => api.request('GET', `/documents/${id}`),
        uploadDocument: (form) => api.request('POST', '/documents/upload', form, true),
        deleteDocument: (id) => api.request('DELETE', `/documents/${id}`),
        labelDocument: (id, b) => api.request('PUT', `/documents/${id}/label`, b),
        classifyText: (text) => api.request('POST', '/classify/text', { text }),
        getTrainingData: (p) => api.request('GET', `/training/data?${new URLSearchParams(p)}`),
        addTrainingData: (b) => api.request('POST', '/training/data', b),
        retrain: (b) => api.request('POST', '/training/retrain', b),
        getModels: () => api.request('GET', '/training/models'),
        activateModel: (id) => api.request('POST', `/training/models/${id}/activate`),
        getDrift: () => api.request('GET', '/training/drift'),
        getCategories: () => api.request('GET', '/training/categories'),
        health: () => api.request('GET', '/health'),
    };

    // ── Toasts ───────────────────────────────────────────────
    function showToast(message, type = 'info') {
        const container = document.getElementById('toast-container');
        const toast = document.createElement('div');
        toast.className = `toast toast--${type}`;
        const icons = { success: '✓', error: '✕', info: 'ℹ' };
        toast.innerHTML = `<span>${icons[type] || ''}</span><span>${message}</span>`;
        container.appendChild(toast);
        setTimeout(() => {
            toast.classList.add('removing');
            setTimeout(() => toast.remove(), 300);
        }, 4000);
    }

    // ── Modal ────────────────────────────────────────────────
    function openModal(title, bodyHTML) {
        document.getElementById('modal-title').textContent = title;
        document.getElementById('modal-body').innerHTML = bodyHTML;
        document.getElementById('modal-overlay').classList.add('visible');
    }

    function closeModal() {
        document.getElementById('modal-overlay').classList.remove('visible');
    }

    document.getElementById('modal-close').addEventListener('click', closeModal);
    document.getElementById('modal-overlay').addEventListener('click', (e) => {
        if (e.target === e.currentTarget) closeModal();
    });

    // ── Helpers ──────────────────────────────────────────────
    function formatBytes(bytes) {
        if (!bytes) return '—';
        if (bytes < 1024) return `${bytes} B`;
        if (bytes < 1048576) return `${(bytes / 1024).toFixed(1)} KB`;
        return `${(bytes / 1048576).toFixed(1)} MB`;
    }

    function formatDate(iso) {
        if (!iso) return '—';
        const d = new Date(iso);
        return d.toLocaleDateString('en-US', { month: 'short', day: 'numeric', year: 'numeric' });
    }

    function formatDateTime(iso) {
        if (!iso) return '—';
        const d = new Date(iso);
        return d.toLocaleDateString('en-US', {
            month: 'short', day: 'numeric', year: 'numeric',
            hour: 'numeric', minute: '2-digit',
        });
    }

    function pct(v) { return v != null ? `${(v * 100).toFixed(1)}%` : '—'; }

    function confidenceColor(c) {
        if (c >= 0.8) return 'var(--accent-green)';
        if (c >= 0.5) return 'var(--accent-amber)';
        return 'var(--accent-red)';
    }

    function categoryColor(cat) {
        const map = {
            letter: '#ef4444', form: '#f97316', email: '#f59e0b', handwritten: '#eab308',
            advertisement: '#84cc16', scientific_report: '#22c55e', scientific_publication: '#10b981',
            specification: '#14b8a6', file_folder: '#06b6d4', news_article: '#0ea5e9',
            budget: '#3b82f6', invoice: '#6366f1', presentation: '#8b5cf6',
            questionnaire: '#a855f7', resume: '#d946ef', memo: '#ec4899',
        };
        return (cat && map[cat.toLowerCase()]) || cat?.color || '#6366f1';
    }

    function renderCategoryBadge(cat) {
        if (!cat) return '<span class="meta-text">Unclassified</span>';
        const color = cat.color || categoryColor(cat.name);
        return `<span class="category-badge">
            <span class="category-badge__dot" style="background:${color}"></span>
            ${cat.name}
        </span>`;
    }

    function renderConfidence(val) {
        if (val == null) return '<span class="meta-text">—</span>';
        const color = confidenceColor(val);
        const w = Math.round(val * 100);
        return `<span class="confidence-meter">
            <span class="confidence-meter__bar">
                <span class="confidence-meter__fill" style="width:${w}%;background:${color}"></span>
            </span>
            <span class="confidence-meter__value" style="color:${color}">${pct(val)}</span>
        </span>`;
    }

    // ── Router ───────────────────────────────────────────────
    const pages = { dashboard: renderDashboard, upload: renderUpload, documents: renderDocuments, training: renderTraining, analytics: renderAnalytics };
    let currentPage = null;

    function navigate() {
        const hash = location.hash.slice(1) || 'dashboard';
        const page = hash.split('/')[0];
        if (!pages[page]) { location.hash = '#dashboard'; return; }

        // Update nav
        document.querySelectorAll('.nav-item').forEach(n => n.classList.toggle('active', n.dataset.page === page));
        currentPage = page;

        // Render
        const main = document.getElementById('main-content');
        main.innerHTML = '<div class="loading-page"><div class="spinner spinner--lg"></div></div>';
        pages[page](main);
    }

    window.addEventListener('hashchange', navigate);

    // ── Model Status ─────────────────────────────────────────
    async function updateModelStatus() {
        try {
            const data = await api.getModels();
            const active = data.models?.find(m => m.is_active);
            const el = document.getElementById('model-status');
            if (active) {
                el.innerHTML = `<div class="status-dot status-dot--active"></div><span>${active.version} · ${pct(active.accuracy)}</span>`;
            } else {
                el.innerHTML = `<div class="status-dot status-dot--inactive"></div><span>No model loaded</span>`;
            }
        } catch { /* silent */ }
    }

    // ────────────────────────────────────────────────────────
    //  DASHBOARD PAGE
    // ────────────────────────────────────────────────────────
    async function renderDashboard(main) {
        try {
            const stats = await api.getStats();
            const modelsData = await api.getModels();
            const activeModel = stats.active_model;

            main.innerHTML = `
                <div class="page-header animate-in">
                    <h1 class="page-header__title">Dashboard</h1>
                    <p class="page-header__subtitle">System overview and classification performance</p>
                </div>

                <div class="stats-grid">
                    <div class="stat-card animate-in" style="--stat-accent:var(--accent-primary)">
                        <div class="stat-card__label">Total Documents</div>
                        <div class="stat-card__value">${stats.total_documents.toLocaleString()}</div>
                        <div class="stat-card__sub">${stats.classified_documents} classified</div>
                    </div>
                    <div class="stat-card animate-in" style="--stat-accent:var(--accent-green)">
                        <div class="stat-card__label">Avg Confidence</div>
                        <div class="stat-card__value">${stats.avg_confidence ? pct(stats.avg_confidence) : '—'}</div>
                        <div class="stat-card__sub">${stats.manually_labeled} manually labeled</div>
                    </div>
                    <div class="stat-card animate-in" style="--stat-accent:var(--accent-amber)">
                        <div class="stat-card__label">Training Samples</div>
                        <div class="stat-card__value">${stats.training_data_count.toLocaleString()}</div>
                        <div class="stat-card__sub">Across ${stats.category_distribution.length} categories</div>
                    </div>
                    <div class="stat-card animate-in" style="--stat-accent:var(--accent-blue)">
                        <div class="stat-card__label">Active Model</div>
                        <div class="stat-card__value">${activeModel ? activeModel.version : '—'}</div>
                        <div class="stat-card__sub">${activeModel ? pct(activeModel.accuracy) + ' accuracy' : 'No model trained'}</div>
                    </div>
                </div>

                <div class="grid-2">
                    <div class="card animate-in">
                        <div class="card__header">
                            <span class="card__title">Category Distribution</span>
                        </div>
                        <div class="chart-bars" id="dashboard-chart">
                            ${renderDistributionChart(stats.category_distribution)}
                        </div>
                    </div>

                    <div class="card animate-in">
                        <div class="card__header">
                            <span class="card__title">Model Performance</span>
                        </div>
                        ${activeModel ? `
                            <div class="model-card__metrics">
                                <div class="metric-mini">
                                    <div class="metric-mini__label">Accuracy</div>
                                    <div class="metric-mini__value text-green">${pct(activeModel.accuracy)}</div>
                                </div>
                                <div class="metric-mini">
                                    <div class="metric-mini__label">Precision</div>
                                    <div class="metric-mini__value text-blue">${pct(activeModel.precision_score)}</div>
                                </div>
                                <div class="metric-mini">
                                    <div class="metric-mini__label">Recall</div>
                                    <div class="metric-mini__value text-amber">${pct(activeModel.recall_score)}</div>
                                </div>
                                <div class="metric-mini">
                                    <div class="metric-mini__label">F1 Score</div>
                                    <div class="metric-mini__value text-primary-accent">${pct(activeModel.f1_score)}</div>
                                </div>
                            </div>
                            <div class="mt-12 meta-text">
                                Trained on ${activeModel.training_samples?.toLocaleString() || '—'} samples ·
                                ${activeModel.feature_count?.toLocaleString() || '—'} features ·
                                ${formatDate(activeModel.trained_at)}
                            </div>
                        ` : '<div class="empty-state"><div class="empty-state__title">No Model Trained</div><div class="empty-state__subtitle">Go to Training → Retrain to create your first model</div></div>'}
                    </div>
                </div>

                <div class="card animate-in">
                    <div class="card__header">
                        <span class="card__title">Recent Documents</span>
                        <a href="#documents" class="btn btn--secondary btn--sm">View All</a>
                    </div>
                    ${stats.recent_documents.length ? `
                        <div class="table-wrapper">
                            <table class="data-table">
                                <thead>
                                    <tr><th>Filename</th><th>Category</th><th>Confidence</th><th>Size</th><th>Uploaded</th></tr>
                                </thead>
                                <tbody>
                                    ${stats.recent_documents.map(d => `
                                        <tr>
                                            <td class="fw-700 truncate" style="max-width:200px">${d.filename}</td>
                                            <td>${renderCategoryBadge(d.category)}</td>
                                            <td>${renderConfidence(d.confidence_score)}</td>
                                            <td class="meta-text">${formatBytes(d.file_size)}</td>
                                            <td class="meta-text">${formatDate(d.uploaded_at)}</td>
                                        </tr>
                                    `).join('')}
                                </tbody>
                            </table>
                        </div>
                    ` : '<div class="empty-state"><div class="empty-state__title">No documents yet</div><div class="empty-state__subtitle">Upload your first document to get started</div></div>'}
                </div>
            `;

            // Animate chart bars after render
            setTimeout(() => animateChartBars(), 100);
        } catch (err) {
            main.innerHTML = `<div class="empty-state"><div class="empty-state__title">Cannot reach backend</div><div class="empty-state__subtitle">${err.message}<br>Make sure the Flask server is running on port 5000</div></div>`;
        }
    }

    function renderDistributionChart(distribution) {
        if (!distribution?.length) return '<div class="empty-state"><div class="empty-state__subtitle">No category data</div></div>';
        const max = Math.max(...distribution.map(d => d.count), 1);
        return distribution.map(d => `
            <div class="chart-bar">
                <span class="chart-bar__label">${d.name}</span>
                <div class="chart-bar__track">
                    <div class="chart-bar__fill" data-width="${(d.count / max) * 100}" style="width:0%;background:${d.color}"></div>
                </div>
                <span class="chart-bar__count">${d.count}</span>
            </div>
        `).join('');
    }

    function animateChartBars() {
        document.querySelectorAll('.chart-bar__fill[data-width]').forEach(el => {
            requestAnimationFrame(() => { el.style.width = el.dataset.width + '%'; });
        });
    }

    // ────────────────────────────────────────────────────────
    //  UPLOAD PAGE
    // ────────────────────────────────────────────────────────
    async function renderUpload(main) {
        let categories = [];
        try { categories = (await api.getCategories()).categories || []; } catch { }

        main.innerHTML = `
            <div class="page-header animate-in">
                <h1 class="page-header__title">Upload & Classify</h1>
                <p class="page-header__subtitle">Drag and drop documents or paste text for instant AI classification</p>
            </div>

            <div class="grid-2">
                <div>
                    <div class="card animate-in">
                        <div class="card__header"><span class="card__title">File Upload</span></div>
                        <div class="upload-zone" id="upload-zone">
                            <input type="file" id="file-input" accept=".txt,.pdf,.docx" hidden>
                            <div class="upload-zone__icon">
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                                    <path d="M12 16V4m0 0l-4 4m4-4l4 4"/>
                                    <path d="M20 16v2a2 2 0 01-2 2H6a2 2 0 01-2-2v-2"/>
                                </svg>
                            </div>
                            <div class="upload-zone__title">Drop your document here</div>
                            <div class="upload-zone__subtitle">or click to browse</div>
                            <div class="upload-zone__formats">
                                <span class="format-tag">.txt</span>
                                <span class="format-tag">.pdf</span>
                                <span class="format-tag">.docx</span>
                            </div>
                        </div>
                        <div id="upload-progress" class="mt-12" style="display:none">
                            <div class="d-flex align-center gap-8">
                                <div class="spinner"></div>
                                <span class="meta-text">Uploading and classifying...</span>
                            </div>
                        </div>
                    </div>

                    <div class="classify-text-section animate-in">
                        <div class="card">
                            <div class="card__header"><span class="card__title">Classify Text</span></div>
                            <div class="form-group">
                                <textarea class="form-textarea" id="classify-text-input" placeholder="Paste document text here for instant classification..." rows="5"></textarea>
                            </div>
                            <button class="btn btn--primary w-full" id="classify-text-btn">
                                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2l3.09 6.26L22 9.27l-5 4.87L18.18 22 12 18.27 5.82 22 7 14.14 2 9.27l6.91-1.01L12 2z"/></svg>
                                Classify
                            </button>
                        </div>
                    </div>
                </div>

                <div id="classification-result" class="animate-in">
                    <div class="card">
                        <div class="empty-state">
                            <div class="empty-state__icon">
                                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5">
                                    <path d="M9 12h6M9 16h6M13 3H6a2 2 0 00-2 2v14a2 2 0 002 2h12a2 2 0 002-2V8l-5-5z"/>
                                    <path d="M14 3v4a1 1 0 001 1h4"/>
                                </svg>
                            </div>
                            <div class="empty-state__title">Upload or paste to classify</div>
                            <div class="empty-state__subtitle">Results will appear here</div>
                        </div>
                    </div>
                </div>
            </div>
        `;

        // Wire up drag-and-drop
        const zone = document.getElementById('upload-zone');
        const fileInput = document.getElementById('file-input');

        zone.addEventListener('click', () => fileInput.click());
        zone.addEventListener('dragover', (e) => { e.preventDefault(); zone.classList.add('dragover'); });
        zone.addEventListener('dragleave', () => zone.classList.remove('dragover'));
        zone.addEventListener('drop', (e) => {
            e.preventDefault();
            zone.classList.remove('dragover');
            if (e.dataTransfer.files.length) handleFileUpload(e.dataTransfer.files[0]);
        });
        fileInput.addEventListener('change', () => {
            if (fileInput.files.length) handleFileUpload(fileInput.files[0]);
        });

        // Classify text button
        document.getElementById('classify-text-btn').addEventListener('click', handleTextClassify);
    }

    async function handleFileUpload(file) {
        const prog = document.getElementById('upload-progress');
        prog.style.display = 'block';

        try {
            const form = new FormData();
            form.append('file', file);
            const result = await api.uploadDocument(form);
            prog.style.display = 'none';
            showToast(`Document uploaded: ${result.filename}`, 'success');
            renderClassificationResult(result, result.classification);
            updateModelStatus();
        } catch (err) {
            prog.style.display = 'none';
            showToast(err.message, 'error');
        }
    }

    async function handleTextClassify() {
        const textarea = document.getElementById('classify-text-input');
        const text = textarea.value.trim();
        if (text.length < 10) { showToast('Text must be at least 10 characters', 'error'); return; }

        const btn = document.getElementById('classify-text-btn');
        btn.disabled = true;
        btn.innerHTML = '<div class="spinner"></div> Classifying...';

        try {
            const result = await api.classifyText(text);
            renderClassificationResult(null, result);
        } catch (err) {
            showToast(err.message, 'error');
        } finally {
            btn.disabled = false;
            btn.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 2l3.09 6.26L22 9.27l-5 4.87L18.18 22 12 18.27 5.82 22 7 14.14 2 9.27l6.91-1.01L12 2z"/></svg> Classify';
        }
    }

    function renderClassificationResult(doc, prediction) {
        const container = document.getElementById('classification-result');
        if (!prediction) {
            container.innerHTML = '<div class="card"><div class="empty-state"><div class="empty-state__title">No classification result</div></div></div>';
            return;
        }

        const color = categoryColor(prediction.predicted_category);
        const scores = prediction.all_scores ? Object.values(prediction.all_scores).sort((a, b) => b.confidence - a.confidence) : [];

        container.innerHTML = `
            <div class="card classification-result">
                <div class="result-header">
                    <div class="result-header__badge" style="background:${color}20;color:${color}">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                            <path d="M12 2l3.09 6.26L22 9.27l-5 4.87L18.18 22 12 18.27 5.82 22 7 14.14 2 9.27l6.91-1.01L12 2z"/>
                        </svg>
                    </div>
                    <div class="result-header__info">
                        <h3 style="color:${color};text-transform:capitalize">${prediction.predicted_category}</h3>
                        <p>${doc ? doc.filename : 'Text Classification'} · ${pct(prediction.confidence)} confidence</p>
                    </div>
                </div>

                ${scores.length ? `
                    <div class="card__title mb-12">All Scores</div>
                    <div class="scores-grid">
                        ${scores.map((s, i) => `
                            <div class="score-item ${i === 0 ? 'top-score' : ''}">
                                <div class="score-item__name">${s.category_name}</div>
                                <div class="score-item__value" style="color:${categoryColor(s.category_name)}">${pct(s.confidence)}</div>
                            </div>
                        `).join('')}
                    </div>
                ` : ''}

                ${doc ? `
                    <div class="mt-24 meta-text">
                        File: ${doc.filename} · Size: ${formatBytes(doc.file_size)} · Type: ${doc.mime_type || '—'}
                    </div>
                ` : ''}
            </div>
        `;
    }

    // ────────────────────────────────────────────────────────
    //  DOCUMENTS PAGE
    // ────────────────────────────────────────────────────────
    let docsState = { page: 1, perPage: 15, categoryId: null, search: '' };

    async function renderDocuments(main) {
        let categories = [];
        try { categories = (await api.getCategories()).categories || []; } catch { }

        main.innerHTML = `
            <div class="page-header animate-in">
                <h1 class="page-header__title">Documents</h1>
                <p class="page-header__subtitle">Browse, search, and manage classified documents</p>
            </div>

            <div class="toolbar animate-in">
                <div class="search-bar" style="width:280px">
                    <svg class="search-bar__icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                        <circle cx="11" cy="11" r="8"/><path d="M21 21l-4.35-4.35"/>
                    </svg>
                    <input class="search-bar__input" id="doc-search" type="text" placeholder="Search documents..." value="${docsState.search}">
                </div>
                <select class="form-select" id="doc-category-filter" style="width:180px">
                    <option value="">All Categories</option>
                    ${categories.map(c => `<option value="${c.id}" ${docsState.categoryId == c.id ? 'selected' : ''}>${c.name}</option>`).join('')}
                </select>
                <div class="toolbar__spacer"></div>
                <a href="#upload" class="btn btn--primary btn--sm">
                    <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 5v14M5 12h14"/></svg>
                    Upload
                </a>
            </div>

            <div class="card animate-in">
                <div id="documents-table-area">
                    <div class="loading-page"><div class="spinner spinner--lg"></div></div>
                </div>
            </div>
        `;

        // Search
        let searchTimeout;
        document.getElementById('doc-search').addEventListener('input', (e) => {
            clearTimeout(searchTimeout);
            searchTimeout = setTimeout(() => {
                docsState.search = e.target.value;
                docsState.page = 1;
                loadDocumentsTable();
            }, 400);
        });

        document.getElementById('doc-category-filter').addEventListener('change', (e) => {
            docsState.categoryId = e.target.value || null;
            docsState.page = 1;
            loadDocumentsTable();
        });

        loadDocumentsTable();
    }

    async function loadDocumentsTable() {
        const area = document.getElementById('documents-table-area');
        if (!area) return;

        try {
            const params = { page: docsState.page, per_page: docsState.perPage };
            if (docsState.categoryId) params.category_id = docsState.categoryId;
            if (docsState.search) params.search = docsState.search;

            const data = await api.getDocuments(params);
            if (!data.documents.length) {
                area.innerHTML = '<div class="empty-state"><div class="empty-state__title">No documents found</div><div class="empty-state__subtitle">Try adjusting your filters or upload a new document</div></div>';
                return;
            }

            area.innerHTML = `
                <div class="table-wrapper">
                    <table class="data-table" id="docs-table">
                        <thead>
                            <tr>
                                <th>Filename</th>
                                <th>Category</th>
                                <th>Confidence</th>
                                <th>Source</th>
                                <th>Size</th>
                                <th>Uploaded</th>
                                <th>Actions</th>
                            </tr>
                        </thead>
                        <tbody>
                            ${data.documents.map(d => `
                                <tr>
                                    <td class="fw-700 truncate" style="max-width:220px">${d.filename}</td>
                                    <td>${renderCategoryBadge(d.category)}</td>
                                    <td>${renderConfidence(d.confidence_score)}</td>
                                    <td>${d.is_manually_labeled ? '<span class="source-badge source-badge--manual">Manual</span>' : '<span class="source-badge source-badge--seed">Auto</span>'}</td>
                                    <td class="meta-text">${formatBytes(d.file_size)}</td>
                                    <td class="meta-text">${formatDate(d.uploaded_at)}</td>
                                    <td>
                                        <div class="d-flex gap-8">
                                            <button class="btn btn--secondary btn--sm" onclick="window.__viewDoc(${d.id})">View</button>
                                            <button class="btn btn--danger btn--sm" onclick="window.__deleteDoc(${d.id})">Delete</button>
                                        </div>
                                    </td>
                                </tr>
                            `).join('')}
                        </tbody>
                    </table>
                </div>
                ${renderPagination(data.page, data.pages, data.total)}
            `;
        } catch (err) {
            area.innerHTML = `<div class="empty-state"><div class="empty-state__subtitle">Error: ${err.message}</div></div>`;
        }
    }

    function renderPagination(page, totalPages, total) {
        if (totalPages <= 1) return '';
        let btns = '';
        btns += `<button class="pagination__btn" onclick="window.__docsPage(${page - 1})" ${page <= 1 ? 'disabled' : ''}>‹ Prev</button>`;
        for (let i = 1; i <= totalPages; i++) {
            if (totalPages > 7 && i > 3 && i < totalPages - 2 && Math.abs(i - page) > 1) {
                if (i === 4) btns += '<span class="pagination__info">…</span>';
                continue;
            }
            btns += `<button class="pagination__btn ${i === page ? 'active' : ''}" onclick="window.__docsPage(${i})">${i}</button>`;
        }
        btns += `<button class="pagination__btn" onclick="window.__docsPage(${page + 1})" ${page >= totalPages ? 'disabled' : ''}>Next ›</button>`;
        return `<div class="pagination"><span class="pagination__info">${total} total</span>${btns}</div>`;
    }

    // Global handlers for inline onclick
    window.__docsPage = (p) => { docsState.page = p; loadDocumentsTable(); };
    window.__deleteDoc = async (id) => {
        if (!confirm('Delete this document permanently?')) return;
        try { await api.deleteDocument(id); showToast('Document deleted', 'success'); loadDocumentsTable(); }
        catch (err) { showToast(err.message, 'error'); }
    };
    window.__viewDoc = async (id) => {
        try {
            const doc = await api.getDocument(id);
            openModal(doc.filename, `
                <div class="d-flex align-center gap-8 mb-12">
                    ${renderCategoryBadge(doc.category)}
                    ${renderConfidence(doc.confidence_score)}
                </div>
                <div class="meta-text mb-12">
                    Size: ${formatBytes(doc.file_size)} · Type: ${doc.mime_type || '—'} · Uploaded: ${formatDateTime(doc.uploaded_at)}
                    ${doc.is_manually_labeled ? ' · Manually labeled' : ''}
                </div>
                ${doc.extracted_text ? `
                    <div class="form-group">
                        <label>Extracted Text</label>
                        <div class="form-textarea" style="max-height:200px;overflow-y:auto;font-size:0.8rem;color:var(--text-secondary)">${doc.extracted_text.substring(0, 2000)}${doc.extracted_text.length > 2000 ? '...' : ''}</div>
                    </div>
                ` : ''}
                ${doc.predictions?.length ? `
                    <label style="font-size:0.8rem;font-weight:600;color:var(--text-secondary);display:block;margin-bottom:6px">Prediction History</label>
                    ${doc.predictions.map(p => `
                        <div class="d-flex align-center justify-between" style="padding:6px 0;border-bottom:1px solid var(--border-subtle)">
                            <span class="meta-text">${p.model_version} · ${renderCategoryBadge(p.category)}</span>
                            <span class="meta-text">${pct(p.confidence)} · ${formatDate(p.predicted_at)}</span>
                        </div>
                    `).join('')}
                ` : ''}
            `);
        } catch (err) { showToast(err.message, 'error'); }
    };

    // ────────────────────────────────────────────────────────
    //  TRAINING PAGE
    // ────────────────────────────────────────────────────────
    async function renderTraining(main) {
        main.innerHTML = `
            <div class="page-header animate-in">
                <h1 class="page-header__title">Training & Models</h1>
                <p class="page-header__subtitle">Manage training data, retrain the classifier, and view model history</p>
            </div>

            <div class="grid-2">
                <div>
                    <div class="card animate-in mb-24">
                        <div class="card__header">
                            <span class="card__title">Retrain Model</span>
                        </div>
                        <p class="meta-text mb-12">Train a new model version on all available training data. The new model is only promoted if it improves on the current one.</p>
                        <div class="form-group">
                            <label>Training Notes (optional)</label>
                            <input class="form-input" id="retrain-notes" placeholder="e.g., Added 50 new legal samples">
                        </div>
                        <button class="btn btn--primary" id="retrain-btn">
                            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
                                <path d="M12 6V4m0 2a2 2 0 100 4 2 2 0 000-4zm0 12v2m0-2a2 2 0 100-4 2 2 0 000 4z"/>
                            </svg>
                            Retrain Now
                        </button>
                        <div id="retrain-result" class="mt-12"></div>
                    </div>

                    <div class="card animate-in">
                        <div class="card__header">
                            <span class="card__title">Add Training Data</span>
                        </div>
                        <div class="form-group">
                            <label>Category</label>
                            <select class="form-select" id="training-category"></select>
                        </div>
                        <div class="form-group">
                            <label>Text Content</label>
                            <textarea class="form-textarea" id="training-text" placeholder="Paste a document text sample..." rows="4"></textarea>
                        </div>
                        <button class="btn btn--secondary" id="add-training-btn">Add Sample</button>
                    </div>
                </div>

                <div>
                    <div class="card animate-in">
                        <div class="card__header">
                            <span class="card__title">Model History</span>
                        </div>
                        <div id="model-history">
                            <div class="loading-page"><div class="spinner"></div></div>
                        </div>
                    </div>
                </div>
            </div>

            <div class="card animate-in">
                <div class="card__header">
                    <span class="card__title">Training Data</span>
                    <span class="meta-text" id="training-data-count"></span>
                </div>
                <div id="training-data-area">
                    <div class="loading-page"><div class="spinner"></div></div>
                </div>
            </div>
        `;

        // Load categories into dropdown
        try {
            const cats = (await api.getCategories()).categories || [];
            const sel = document.getElementById('training-category');
            sel.innerHTML = cats.map(c => `<option value="${c.id}">${c.name}</option>`).join('');
        } catch { }

        // Retrain button
        document.getElementById('retrain-btn').addEventListener('click', async () => {
            const btn = document.getElementById('retrain-btn');
            const notes = document.getElementById('retrain-notes').value;
            btn.disabled = true;
            btn.innerHTML = '<div class="spinner"></div> Training...';
            const resultDiv = document.getElementById('retrain-result');

            try {
                const result = await api.retrain({ force: true, notes });
                if (result.retrained && result.promoted) {
                    resultDiv.innerHTML = `<div class="toast toast--success" style="position:static;animation:none">✓ Model ${result.version} trained — Accuracy: ${pct(result.metrics.accuracy)} · F1: ${pct(result.metrics.f1)}</div>`;
                    showToast(`Model ${result.version} promoted!`, 'success');
                } else if (result.retrained && !result.promoted) {
                    resultDiv.innerHTML = `<div class="toast toast--info" style="position:static;animation:none">ℹ ${result.reason}</div>`;
                    showToast('Model trained but not promoted (no improvement)', 'info');
                } else {
                    resultDiv.innerHTML = `<div class="toast toast--info" style="position:static;animation:none">ℹ ${result.reason}</div>`;
                }
                updateModelStatus();
                loadModelHistory();
            } catch (err) {
                resultDiv.innerHTML = `<div class="toast toast--error" style="position:static;animation:none">✕ ${err.message}</div>`;
                showToast(err.message, 'error');
            } finally {
                btn.disabled = false;
                btn.innerHTML = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 6V4m0 2a2 2 0 100 4 2 2 0 000-4zm0 12v2m0-2a2 2 0 100-4 2 2 0 000 4z"/></svg> Retrain Now';
            }
        });

        // Add training data button
        document.getElementById('add-training-btn').addEventListener('click', async () => {
            const text = document.getElementById('training-text').value.trim();
            const categoryId = document.getElementById('training-category').value;
            if (text.length < 10) { showToast('Text must be at least 10 characters', 'error'); return; }

            try {
                await api.addTrainingData({ text, category_id: parseInt(categoryId) });
                document.getElementById('training-text').value = '';
                showToast('Training sample added', 'success');
                loadTrainingData();
            } catch (err) { showToast(err.message, 'error'); }
        });

        loadModelHistory();
        loadTrainingData();
    }

    async function loadModelHistory() {
        const area = document.getElementById('model-history');
        if (!area) return;
        try {
            const data = await api.getModels();
            if (!data.models?.length) {
                area.innerHTML = '<div class="empty-state"><div class="empty-state__subtitle">No models trained yet</div></div>';
                return;
            }
            area.innerHTML = data.models.map(m => `
                <div class="model-card ${m.is_active ? 'active' : ''}" style="margin-bottom:12px">
                    <div class="d-flex align-center justify-between">
                        <div>
                            <div class="model-card__version">${m.version}</div>
                            <div class="model-card__date">${formatDateTime(m.trained_at)} · ${m.training_samples?.toLocaleString() || '—'} samples</div>
                        </div>
                        ${!m.is_active ? `<button class="btn btn--secondary btn--sm" onclick="window.__activateModel(${m.id})">Activate</button>` : ''}
                    </div>
                    <div class="model-card__metrics">
                        <div class="metric-mini"><div class="metric-mini__label">Acc</div><div class="metric-mini__value text-green">${pct(m.accuracy)}</div></div>
                        <div class="metric-mini"><div class="metric-mini__label">Prec</div><div class="metric-mini__value text-blue">${pct(m.precision_score)}</div></div>
                        <div class="metric-mini"><div class="metric-mini__label">Rec</div><div class="metric-mini__value text-amber">${pct(m.recall_score)}</div></div>
                        <div class="metric-mini"><div class="metric-mini__label">F1</div><div class="metric-mini__value text-primary-accent">${pct(m.f1_score)}</div></div>
                    </div>
                    ${m.notes ? `<div class="mt-12 meta-text">${m.notes}</div>` : ''}
                </div>
            `).join('');
        } catch (err) {
            area.innerHTML = `<div class="empty-state"><div class="empty-state__subtitle">Error: ${err.message}</div></div>`;
        }
    }

    window.__activateModel = async (id) => {
        try {
            await api.activateModel(id);
            showToast('Model activated', 'success');
            updateModelStatus();
            loadModelHistory();
        } catch (err) { showToast(err.message, 'error'); }
    };

    async function loadTrainingData() {
        const area = document.getElementById('training-data-area');
        const countEl = document.getElementById('training-data-count');
        if (!area) return;

        try {
            const data = await api.getTrainingData({ page: 1, per_page: 20 });
            if (countEl) countEl.textContent = `${data.total} total samples`;

            if (!data.data?.length) {
                area.innerHTML = '<div class="empty-state"><div class="empty-state__subtitle">No training data. Run seed_training_data.py or add samples above.</div></div>';
                return;
            }

            area.innerHTML = `
                ${data.category_breakdown?.length ? `
                    <div class="d-flex gap-8 flex-wrap mb-12">
                        ${data.category_breakdown.map(b => `
                            <span class="category-badge">
                                <span class="category-badge__dot" style="background:${b.color}"></span>
                                ${b.name}: ${b.count}
                            </span>
                        `).join('')}
                    </div>
                ` : ''}
                <div class="table-wrapper">
                    <table class="data-table">
                        <thead><tr><th>Text Preview</th><th>Category</th><th>Source</th><th>Added</th></tr></thead>
                        <tbody>
                            ${data.data.map(td => `
                                <tr>
                                    <td class="truncate" style="max-width:400px;font-size:0.8rem">${td.text_preview}</td>
                                    <td>${renderCategoryBadge(td.category)}</td>
                                    <td><span class="source-badge source-badge--${td.source}">${td.source}</span></td>
                                    <td class="meta-text">${formatDate(td.created_at)}</td>
                                </tr>
                            `).join('')}
                        </tbody>
                    </table>
                </div>
            `;
        } catch (err) {
            area.innerHTML = `<div class="empty-state"><div class="empty-state__subtitle">Error: ${err.message}</div></div>`;
        }
    }

    // ────────────────────────────────────────────────────────
    //  ANALYTICS PAGE
    // ────────────────────────────────────────────────────────
    async function renderAnalytics(main) {
        main.innerHTML = `
            <div class="page-header animate-in">
                <h1 class="page-header__title">Analytics & Drift</h1>
                <p class="page-header__subtitle">Monitor model performance and confidence trends over time</p>
            </div>
            <div id="analytics-content"><div class="loading-page"><div class="spinner spinner--lg"></div></div></div>
        `;

        try {
            const drift = await api.getDrift();
            const modelsData = await api.getModels();

            const hasModel = drift.active_model;
            const trend = drift.confidence_trend || [];

            document.getElementById('analytics-content').innerHTML = `
                <div class="stats-grid animate-in">
                    <div class="stat-card" style="--stat-accent:${drift.should_retrain ? 'var(--accent-red)' : 'var(--accent-green)'}">
                        <div class="stat-card__label">Drift Status</div>
                        <div class="stat-card__value" style="font-size:1.2rem;color:${drift.should_retrain ? 'var(--accent-red)' : 'var(--accent-green)'}">
                            ${drift.should_retrain ? 'Retrain Recommended' : 'Stable'}
                        </div>
                        <div class="stat-card__sub">${drift.reason || '—'}</div>
                    </div>
                    <div class="stat-card" style="--stat-accent:var(--accent-primary)">
                        <div class="stat-card__label">Active Model</div>
                        <div class="stat-card__value">${hasModel ? drift.active_model.version : '—'}</div>
                        <div class="stat-card__sub">${hasModel ? formatDate(drift.active_model.trained_at) : 'No model'}</div>
                    </div>
                    <div class="stat-card" style="--stat-accent:var(--accent-green)">
                        <div class="stat-card__label">Model Accuracy</div>
                        <div class="stat-card__value">${hasModel ? pct(drift.active_model.accuracy) : '—'}</div>
                        <div class="stat-card__sub">F1: ${hasModel ? pct(drift.active_model.f1_score) : '—'}</div>
                    </div>
                    <div class="stat-card" style="--stat-accent:var(--accent-amber)">
                        <div class="stat-card__label">Total Models</div>
                        <div class="stat-card__value">${modelsData.total || 0}</div>
                        <div class="stat-card__sub">Versions trained</div>
                    </div>
                </div>

                <div class="grid-2">
                    <div class="card animate-in">
                        <div class="card__header">
                            <span class="card__title">Confidence Trend (5 Weeks)</span>
                        </div>
                        <div class="drift-chart">
                            <div class="drift-chart__bars">
                                ${trend.map(b => {
                const h = b.avg_confidence ? Math.max(b.avg_confidence * 100, 5) : 5;
                const color = b.avg_confidence ? confidenceColor(b.avg_confidence) : 'var(--text-tertiary)';
                return `
                                        <div class="drift-bar">
                                            <div class="drift-bar__value">${b.avg_confidence ? pct(b.avg_confidence) : '—'}</div>
                                            <div class="drift-bar__column" style="height:${h}%;background:${color};opacity:${b.prediction_count ? 1 : 0.3}"></div>
                                        </div>
                                    `;
            }).join('')}
                            </div>
                            <div class="drift-chart__labels">
                                ${trend.map(b => `<div class="drift-chart__label">${b.week}<br><span style="font-size:0.6rem">${b.prediction_count} preds</span></div>`).join('')}
                            </div>
                        </div>
                    </div>

                    <div class="card animate-in">
                        <div class="card__header">
                            <span class="card__title">Model Accuracy Timeline</span>
                        </div>
                        ${modelsData.models?.length ? `
                            <div class="drift-chart">
                                <div class="drift-chart__bars">
                                    ${modelsData.models.slice().reverse().slice(-8).map(m => {
                const h = m.accuracy ? Math.max(m.accuracy * 100, 5) : 5;
                const color = m.is_active ? 'var(--accent-green)' : 'var(--accent-primary)';
                return `
                                            <div class="drift-bar">
                                                <div class="drift-bar__value">${pct(m.accuracy)}</div>
                                                <div class="drift-bar__column" style="height:${h}%;background:${color}"></div>
                                            </div>
                                        `;
            }).join('')}
                                </div>
                                <div class="drift-chart__labels">
                                    ${modelsData.models.slice().reverse().slice(-8).map(m => `
                                        <div class="drift-chart__label">${m.version}${m.is_active ? '<br>●' : ''}</div>
                                    `).join('')}
                                </div>
                            </div>
                        ` : '<div class="empty-state"><div class="empty-state__subtitle">Train models to see accuracy timeline</div></div>'}
                    </div>
                </div>

                ${hasModel ? `
                    <div class="card animate-in">
                        <div class="card__header"><span class="card__title">Active Model Details</span></div>
                        <div class="model-card__metrics">
                            <div class="metric-mini"><div class="metric-mini__label">Accuracy</div><div class="metric-mini__value text-green">${pct(drift.active_model.accuracy)}</div></div>
                            <div class="metric-mini"><div class="metric-mini__label">Precision</div><div class="metric-mini__value text-blue">${pct(drift.active_model.precision_score)}</div></div>
                            <div class="metric-mini"><div class="metric-mini__label">Recall</div><div class="metric-mini__value text-amber">${pct(drift.active_model.recall_score)}</div></div>
                            <div class="metric-mini"><div class="metric-mini__label">F1 Score</div><div class="metric-mini__value text-primary-accent">${pct(drift.active_model.f1_score)}</div></div>
                        </div>
                        <div class="mt-12 meta-text">
                            ${drift.active_model.training_samples?.toLocaleString() || '—'} training samples ·
                            ${drift.active_model.feature_count?.toLocaleString() || '—'} TF-IDF features ·
                            Trained ${formatDateTime(drift.active_model.trained_at)}
                        </div>
                        ${drift.active_model.notes ? `<div class="mt-12 meta-text" style="font-style:italic">"${drift.active_model.notes}"</div>` : ''}
                    </div>
                ` : ''}
            `;
        } catch (err) {
            document.getElementById('analytics-content').innerHTML = `
                <div class="empty-state">
                    <div class="empty-state__title">Cannot load analytics</div>
                    <div class="empty-state__subtitle">${err.message}</div>
                </div>
            `;
        }
    }

    // ── Boot ─────────────────────────────────────────────────
    updateModelStatus();
    navigate();
})();
