from flask import Flask, render_template, request, redirect, url_for, session, flash, send_file
import base64
import io
import sqlite3
import pickle
import pandas as pd
import os
import re
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

app = Flask(__name__)
app.secret_key = 'super_secret_placement_key'  # In a real app, use a secure random key
DATABASE = 'database/placement.db'
REPORT_PATH = 'database/placement_report.csv'
MEMBER_LOGIN_REPORT_PATH = 'database/member_login_details.csv'
CACHE_TTL_SECONDS = 600
MAX_VISUALIZATION_ROWS = 20000
DEFAULT_PAGE_SIZE = 25

# Lightweight in-memory cache to reduce repeated heavy chart/data processing.
_CACHE_STATE = {
    'dataset': None,
    'dataset_mtime': None,
    'dataset_cached_at': 0.0,
    'ranked_df': None,
    'ranked_df_key': None,
    'ranked_df_cached_at': 0.0,
    'dashboard': None,
    'dashboard_key': None,
    'dashboard_cached_at': 0.0,
    'analysis': None,
    'analysis_key': None,
    'analysis_cached_at': 0.0,
}

# Load the model
MODEL_PATH = os.path.join('model', 'model.pkl')
model_artifacts = None
trained_model = None
feature_columns = []
try:
    with open(MODEL_PATH, 'rb') as f:
        loaded_obj = pickle.load(f)

    # Support artifact dictionary from train_model.py.
    if isinstance(loaded_obj, dict) and 'model' in loaded_obj:
        model_artifacts = loaded_obj
        trained_model = loaded_obj['model']
        feature_columns = loaded_obj.get('feature_columns', [])
    else:
        # Backward-compatibility fallback for older plain model files.
        trained_model = loaded_obj
        model_artifacts = {
            'model': trained_model,
            'feature_columns': [
                'cgpa',
                'aptitude_score',
                'communication_skill_score',
                'coding_skill_score',
                'logical_reasoning_score',
                'internships_count',
                'projects_count',
                'certifications_count',
                'backlogs',
            ],
            'numeric_cols': [
                'cgpa',
                'aptitude_score',
                'communication_skill_score',
                'coding_skill_score',
                'logical_reasoning_score',
                'internships_count',
                'projects_count',
                'certifications_count',
                'backlogs',
            ],
            'categorical_cols': [],
            'numeric_fill_values': {},
            'categorical_fill_values': {},
            'feature_encoders': {},
            'target_encoder': None,
        }
        feature_columns = model_artifacts['feature_columns']
except FileNotFoundError:
    trained_model = None
    model_artifacts = None
    print("Warning: Model not found. Run train_model.py first.")


def _to_float(value, default=None):
    if value is None or value == '':
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _to_int(value, default=None):
    if value is None or value == '':
        return default
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _build_inference_row(form_data, uploaded_cert_files):
    """Build a single-row feature dict matching training columns."""
    cert_count = len([f for f in uploaded_cert_files if getattr(f, 'filename', '').strip()])

    aptitude = _to_int(form_data.get('aptitude'), default=None)
    communication = _to_int(form_data.get('communication'), default=None)
    coding_skills = _to_int(form_data.get('coding_skills'), default=None)
    dsa_score = _to_int(form_data.get('dsa_score'), default=None)

    logical_reasoning = None
    if aptitude is not None and dsa_score is not None:
        logical_reasoning = (aptitude + dsa_score) / 2.0

    row = {
        # Present in training feature order from train_model.py output
        'age': None,
        'gender': None,
        'cgpa': _to_float(form_data.get('cgpa'), default=None),
        'branch': form_data.get('branch') or None,
        'college_tier': None,
        'internships_count': _to_int(form_data.get('internships'), default=None),
        'projects_count': _to_int(form_data.get('projects'), default=None),
        'certifications_count': cert_count,
        'coding_skill_score': coding_skills,
        'aptitude_score': aptitude,
        'communication_skill_score': communication,
        'logical_reasoning_score': logical_reasoning,
        'hackathons_participated': None,
        'github_repos': None,
        'linkedin_connections': None,
        'mock_interview_score': communication,
        'attendance_percentage': None,
        'backlogs': _to_int(form_data.get('backlogs'), default=None),
        'extracurricular_score': None,
        'leadership_score': None,
        'volunteer_experience': None,
        'sleep_hours': None,
        'study_hours_per_day': None,
    }
    return row


def _preprocess_inference_df(input_df):
    """Apply training-consistent preprocessing for inference."""
    if not model_artifacts:
        raise RuntimeError('Model artifacts are missing.')

    required_cols = model_artifacts.get('feature_columns', [])
    if not required_cols:
        raise RuntimeError('Feature metadata not found in model artifacts.')

    for col in required_cols:
        if col not in input_df.columns:
            input_df[col] = None

    input_df = input_df[required_cols].copy()

    numeric_cols = model_artifacts.get('numeric_cols', [])
    categorical_cols = model_artifacts.get('categorical_cols', [])
    numeric_fill_values = model_artifacts.get('numeric_fill_values', {})
    categorical_fill_values = model_artifacts.get('categorical_fill_values', {})
    feature_encoders = model_artifacts.get('feature_encoders', {})

    for col in numeric_cols:
        input_df[col] = pd.to_numeric(input_df[col], errors='coerce')
        input_df[col] = input_df[col].fillna(numeric_fill_values.get(col, 0.0))

    for col in categorical_cols:
        fill_value = categorical_fill_values.get(col, 'Unknown')
        input_df[col] = input_df[col].fillna(fill_value).astype(str)
        encoder = feature_encoders.get(col)
        if encoder is not None:
            class_map = {label: idx for idx, label in enumerate(encoder.classes_)}
            input_df[col] = input_df[col].map(class_map).fillna(-1).astype(int)

    if list(input_df.columns) != list(required_cols):
        raise ValueError('Feature columns are not aligned with model training order.')

    return input_df


def _extract_probability(probabilities):
    """Return probability percentage for the 'Placed' class."""
    placed_index = _get_placed_class_index()
    return round(float(probabilities[placed_index]) * 100.0, 2)


def _get_placed_class_index():
    """Return the probability index for the 'Placed' class."""
    target_encoder = model_artifacts.get('target_encoder') if model_artifacts else None
    model_classes = list(getattr(trained_model, 'classes_', []))

    if not model_classes:
        return 0

    placed_index = None

    if target_encoder is not None:
        decoded_classes = [str(label) for label in target_encoder.inverse_transform(model_classes)]
        for idx, label in enumerate(decoded_classes):
            if label.strip().lower() == 'placed':
                placed_index = idx
                break
    else:
        for idx, cls in enumerate(model_classes):
            if str(cls) == '1':
                placed_index = idx
                break
        if placed_index is None and len(model_classes) > 1:
            placed_index = 1

    if placed_index is None:
        placed_index = 0

    return placed_index


def _decode_prediction(predicted_label):
    target_encoder = model_artifacts.get('target_encoder') if model_artifacts else None
    if target_encoder is not None:
        decoded = target_encoder.inverse_transform([predicted_label])[0]
        decoded_text = str(decoded)
        return 'Placed' if decoded_text.strip().lower() == 'placed' else 'Not Placed'

    return 'Placed' if str(predicted_label) == '1' else 'Not Placed'


def _get_first_existing_column(df, candidates):
    """Return the first matching column name from a list of candidates."""
    for column_name in candidates:
        if column_name in df.columns:
            return column_name
    return None


def _get_filter_value(params, key):
    """Read a numeric filter value from query string or form data."""
    value = params.get(key)
    if value is None or value == '':
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _prepare_dataset_for_model(df):
    """Drop non-feature columns and align dataset to the trained model inputs."""
    target_col = model_artifacts.get('target_column', 'placement_status') if model_artifacts else 'placement_status'
    drop_cols = []
    if model_artifacts:
        drop_cols.extend(model_artifacts.get('dropped_id_columns', []))
        drop_cols.extend(model_artifacts.get('dropped_leakage_columns', []))
    if target_col in df.columns:
        drop_cols.append(target_col)

    drop_cols = [col for col in set(drop_cols) if col in df.columns]
    if drop_cols:
        df = df.drop(columns=drop_cols)

    return _preprocess_inference_df(df)


def _load_clean_dataset(dataset_path, context_name):
    """Load dataset, drop duplicates, and print shape diagnostics."""
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f'Dataset not found at {dataset_path}.')

    df = pd.read_csv(dataset_path)
    if df.empty:
        raise ValueError('Dataset is empty.')

    print(f'{context_name} raw dataset shape: {df.shape}')
    df = df.drop_duplicates().reset_index(drop=True)
    print(f'{context_name} cleaned dataset shape: {df.shape}')
    return df


def _get_cached_clean_dataset(dataset_path, context_name):
    """Return deduplicated dataset from cache when possible."""
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f'Dataset not found at {dataset_path}.')

    current_mtime = os.path.getmtime(dataset_path)
    current_time = time.time()

    can_use_cache = (
        _CACHE_STATE['dataset'] is not None
        and _CACHE_STATE['dataset_mtime'] == current_mtime
        and (current_time - _CACHE_STATE['dataset_cached_at']) <= CACHE_TTL_SECONDS
    )

    if can_use_cache:
        cached_df = _CACHE_STATE['dataset'].copy()
        print(f'{context_name} cached dataset shape: {cached_df.shape}')
        return cached_df

    fresh_df = _load_clean_dataset(dataset_path, context_name)
    _CACHE_STATE['dataset'] = fresh_df.copy()
    _CACHE_STATE['dataset_mtime'] = current_mtime
    _CACHE_STATE['dataset_cached_at'] = current_time
    return fresh_df


def _get_cached_ranked_dataset(dataset_path, context_name):
    """Return dataset with cached placement probabilities and ranks."""
    df = _get_cached_clean_dataset(dataset_path, context_name)
    cache_key = f"{len(df)}::{_CACHE_STATE['dataset_mtime']}"
    now = time.time()

    can_use_cache = (
        _CACHE_STATE['ranked_df'] is not None
        and _CACHE_STATE['ranked_df_key'] == cache_key
        and (now - _CACHE_STATE['ranked_df_cached_at']) <= CACHE_TTL_SECONDS
    )

    if can_use_cache:
        print(f'{context_name} ranked dataset cache hit.')
        return _CACHE_STATE['ranked_df'].copy()

    model_input_df = _prepare_dataset_for_model(df.copy())
    if list(model_input_df.columns) != list(feature_columns):
        raise ValueError('Input feature count/order does not match trained model metadata.')

    proba_matrix = trained_model.predict_proba(model_input_df)
    placed_index = _get_placed_class_index()
    probabilities = (proba_matrix[:, placed_index] * 100.0).round(2)

    ranked_df = df.copy().reset_index(drop=True)
    ranked_df['probability'] = probabilities
    ranked_df = ranked_df.sort_values(by='probability', ascending=False).reset_index(drop=True)
    ranked_df['rank'] = ranked_df.index + 1

    _CACHE_STATE['ranked_df'] = ranked_df.copy()
    _CACHE_STATE['ranked_df_key'] = cache_key
    _CACHE_STATE['ranked_df_cached_at'] = now

    return ranked_df


def _labels_to_model_space(placement_labels):
    """Convert normalized labels into model label space for metrics."""
    target_encoder = model_artifacts.get('target_encoder') if model_artifacts else None

    if target_encoder is not None:
        text_labels = placement_labels.map({'placed': 'Placed', 'not placed': 'Not Placed'})
        return target_encoder.transform(text_labels)

    return placement_labels.map({'placed': 1, 'not placed': 0}).astype(int)


def _safe_int(value, default_value):
    try:
        parsed = int(value)
        return parsed if parsed > 0 else default_value
    except (TypeError, ValueError):
        return default_value


def _paginate_dataframe(df, page, per_page):
    total_rows = len(df)
    total_pages = max(1, (total_rows + per_page - 1) // per_page)
    current_page = min(max(1, page), total_pages)
    start = (current_page - 1) * per_page
    end = start + per_page
    return df.iloc[start:end].copy(), total_rows, total_pages, current_page


def _figure_to_base64(fig):
    """Convert a Matplotlib figure to a base64 string."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', bbox_inches='tight')
    plt.close(fig)
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode('utf-8')


def _get_placement_labels(df):
    """Normalize placement labels to placed / not placed categories."""
    if 'placement_status' not in df.columns:
        return pd.Series(['not placed'] * len(df), index=df.index)

    values = df['placement_status'].astype(str).str.strip().str.lower()

    placed_mask = values.isin({'placed', 'yes', 'true', '1'})
    not_placed_mask = values.isin({'not placed', 'no', 'false', '0'})

    normalized = pd.Series('not placed', index=df.index)
    normalized.loc[placed_mask] = 'placed'
    normalized.loc[not_placed_mask] = 'not placed'

    # Fall back to a simple inference for any unexpected labels.
    remaining_mask = ~(placed_mask | not_placed_mask)
    normalized.loc[remaining_mask & values.str.contains('place', na=False) & ~values.str.contains('not', na=False)] = 'placed'
    return normalized

def get_db():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    os.makedirs('database', exist_ok=True)
    with get_db() as conn:
        cursor = conn.cursor()
        # Create users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password TEXT NOT NULL
            )
        ''')
        # Create predictions table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                name TEXT,
                email TEXT,
                branch TEXT,
                year TEXT,
                cgpa REAL,
                aptitude INTEGER,
                technical INTEGER,
                communication INTEGER,
                programming INTEGER,
                logical INTEGER,
                internships INTEGER,
                projects INTEGER,
                certificates INTEGER,
                specified_skills TEXT DEFAULT '',
                backlogs INTEGER DEFAULT 0,
                coding_skills INTEGER DEFAULT 0,
                dsa_score INTEGER DEFAULT 0,
                ml_knowledge INTEGER DEFAULT 0,
                system_design INTEGER DEFAULT 0,
                dbms INTEGER DEFAULT 0,
                oops INTEGER DEFAULT 0,
                cloud INTEGER DEFAULT 0,
                web_dev INTEGER DEFAULT 0,
                prediction_status TEXT,
                probability REAL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            )
        ''')
        conn.commit()


def _refresh_prediction_report_csv():
    """Sync predictions table into CSV report for immediate visibility."""
    os.makedirs('database', exist_ok=True)
    with get_db() as conn:
        df = pd.read_sql_query('SELECT * FROM predictions ORDER BY id ASC', conn)
    df.to_csv(REPORT_PATH, index=False)


def _refresh_member_login_report_csv():
    """Sync users table into CSV report for member login details."""
    os.makedirs('database', exist_ok=True)
    with get_db() as conn:
        df = pd.read_sql_query('SELECT id, name, email, password FROM users ORDER BY id ASC', conn)
    df.to_csv(MEMBER_LOGIN_REPORT_PATH, index=False)

# Initialize DB on startup
init_db()
try:
    _refresh_member_login_report_csv()
except Exception as startup_error:
    print(f'Member login CSV sync warning: {startup_error}')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']  # In production, hash the password!
        
        try:
            with get_db() as conn:
                cursor = conn.cursor()
                cursor.execute('INSERT INTO users (name, email, password) VALUES (?, ?, ?)', (name, email, password))
                conn.commit()
            try:
                _refresh_member_login_report_csv()
            except Exception as csv_error:
                print(f'Member login CSV sync warning: {csv_error}')
            flash('Signup successful! Please login.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Email already exists.', 'danger')
    return render_template('signup.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('SELECT * FROM users WHERE email = ? AND password = ?', (email, password))
            user = cursor.fetchone()
            
            if user:
                session['user_id'] = user['id']
                session['user_name'] = user['name']
                return redirect(url_for('dashboard'))
            else:
                flash('Invalid email or password.', 'danger')
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        flash('Please login to access the dashboard.', 'warning')
        return redirect(url_for('login'))

    dataset_path = 'placement_dataset.csv'

    try:
        df = _get_cached_clean_dataset(dataset_path, 'Dashboard')
        cache_key = f"{len(df)}::{_CACHE_STATE['dataset_mtime']}"
        now = time.time()
        if (
            _CACHE_STATE['dashboard'] is not None
            and _CACHE_STATE['dashboard_key'] == cache_key
            and (now - _CACHE_STATE['dashboard_cached_at']) <= CACHE_TTL_SECONDS
        ):
            print('Dashboard cache hit.')
            return render_template('dashboard.html', **_CACHE_STATE['dashboard'])

        total_students = len(df)
        print(f'Dashboard total students: {total_students}')

        viz_df = df
        if len(df) > MAX_VISUALIZATION_ROWS:
            viz_df = df.sample(n=MAX_VISUALIZATION_ROWS, random_state=42)
            print(f'Dashboard visualization sampled rows: {len(viz_df)}')

        placement_labels = _get_placement_labels(df)
        viz_labels = _get_placement_labels(viz_df)
        placed_count = int((placement_labels == 'placed').sum())
        not_placed_count = int((placement_labels == 'not placed').sum())
        print(f'Dashboard placement counts - placed: {placed_count}, not placed: {not_placed_count}')

        # Placement distribution chart.
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        dist_df = pd.DataFrame({
            'Status': ['Placed', 'Not Placed'],
            'Count': [placed_count, not_placed_count],
        })
        sns.barplot(data=dist_df, x='Status', y='Count', ax=ax1, palette=['#38ef7d', '#ff5f6d'])
        ax1.set_title('Placement Distribution')
        ax1.set_xlabel('Status')
        ax1.set_ylabel('Count')
        placement_chart = _figure_to_base64(fig1)

        # CGPA vs placement boxplot.
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        cgpa_df = viz_df.copy()
        cgpa_df['Placement Group'] = viz_labels.str.title()
        if 'cgpa' in cgpa_df.columns:
            sns.boxplot(data=cgpa_df, x='Placement Group', y='cgpa', ax=ax2, palette=['#38ef7d', '#ff5f6d'])
            ax2.set_title('CGPA vs Placement')
            ax2.set_xlabel('Placement Group')
            ax2.set_ylabel('CGPA')
        else:
            ax2.text(0.5, 0.5, 'cgpa column not available', ha='center', va='center')
            ax2.set_axis_off()
        cgpa_chart = _figure_to_base64(fig2)

        # Skills vs placement bar chart.
        skill_col = _get_first_existing_column(viz_df, ['coding_skill_score', 'coding_skills'])
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        if skill_col is not None:
            skill_df = viz_df[[skill_col]].copy()
            skill_df['Placement Group'] = viz_labels.str.title()
            skill_summary = skill_df.groupby('Placement Group', as_index=False)[skill_col].mean()
            sns.barplot(data=skill_summary, x='Placement Group', y=skill_col, ax=ax3, palette=['#38ef7d', '#ff5f6d'])
            ax3.set_title('Average Coding Skill vs Placement')
            ax3.set_xlabel('Placement Group')
            ax3.set_ylabel(f'Average {skill_col}')
        else:
            ax3.text(0.5, 0.5, 'coding skill column not available', ha='center', va='center')
            ax3.set_axis_off()
        skills_chart = _figure_to_base64(fig3)

        # Correlation heatmap for numeric features.
        fig4, ax4 = plt.subplots(figsize=(10, 7))
        heatmap_df = viz_df.copy()
        leakage_patterns = ['salary', 'package', 'ctc', 'placement_status', 'target']
        drop_for_heatmap = [
            col for col in heatmap_df.columns
            if any(pattern in col.lower() for pattern in leakage_patterns)
        ]
        if drop_for_heatmap:
            heatmap_df = heatmap_df.drop(columns=drop_for_heatmap, errors='ignore')

        numeric_df = heatmap_df.select_dtypes(include='number')
        if not numeric_df.empty and numeric_df.shape[1] > 1:
            corr_matrix = numeric_df.corr()
            sns.heatmap(corr_matrix, cmap='coolwarm', center=0, ax=ax4, linewidths=0.3)
            ax4.set_title('Correlation Heatmap')
        else:
            ax4.text(0.5, 0.5, 'Not enough numeric columns for correlation heatmap', ha='center', va='center')
            ax4.set_axis_off()
        heatmap_chart = _figure_to_base64(fig4)

        # Evaluation metrics using real labels from dataset.
        metrics_data = None
        if trained_model and model_artifacts:
            model_input_df = _prepare_dataset_for_model(df.copy())
            y_true = _labels_to_model_space(placement_labels)
            y_pred = trained_model.predict(model_input_df)

            eval_accuracy = round(float(accuracy_score(y_true, y_pred)), 4)
            class_labels = list(getattr(trained_model, 'classes_', []))
            if not class_labels:
                class_labels = sorted(pd.Series(y_true).dropna().unique().tolist())

            label_names = [_decode_prediction(label) for label in class_labels]
            eval_confusion = confusion_matrix(y_true, y_pred, labels=class_labels).tolist()
            eval_report = classification_report(
                y_true,
                y_pred,
                labels=class_labels,
                output_dict=True,
                zero_division=0,
            )

            class_metrics = []
            for index, label in enumerate(class_labels):
                report_entry = eval_report.get(str(label), eval_report.get(label, {}))
                class_metrics.append({
                    'label': label_names[index],
                    'precision': round(float(report_entry.get('precision', 0.0)), 4),
                    'recall': round(float(report_entry.get('recall', 0.0)), 4),
                    'f1_score': round(float(report_entry.get('f1-score', 0.0)), 4),
                    'support': int(report_entry.get('support', 0)),
                })

            label_to_index = {name.strip().lower(): idx for idx, name in enumerate(label_names)}
            not_placed_index = label_to_index.get('not placed', 0)
            placed_index = label_to_index.get('placed', 1 if len(label_names) > 1 else 0)

            tn = int(eval_confusion[not_placed_index][not_placed_index])
            fp = int(eval_confusion[not_placed_index][placed_index])
            fn = int(eval_confusion[placed_index][not_placed_index])
            tp = int(eval_confusion[placed_index][placed_index])

            weighted_avg = eval_report.get('weighted avg', {})
            metrics_data = {
                'accuracy': eval_accuracy,
                'confusion_matrix': eval_confusion,
                'label_names': label_names,
                'confusion_breakdown': {
                    'tn': tn,
                    'fp': fp,
                    'fn': fn,
                    'tp': tp,
                },
                'class_metrics': class_metrics,
                'weighted_avg': {
                    'precision': round(float(weighted_avg.get('precision', 0.0)), 4),
                    'recall': round(float(weighted_avg.get('recall', 0.0)), 4),
                    'f1_score': round(float(weighted_avg.get('f1-score', 0.0)), 4),
                },
            }

            print(f'Dashboard evaluation accuracy: {eval_accuracy}')
            print(f'Dashboard confusion matrix: {eval_confusion}')

        dashboard_payload = {
            'user_name': session.get('user_name'),
            'total_students': total_students,
            'placed_count': placed_count,
            'not_placed_count': not_placed_count,
            'placement_chart': placement_chart,
            'cgpa_chart': cgpa_chart,
            'skills_chart': skills_chart,
            'heatmap_chart': heatmap_chart,
            'metrics_data': metrics_data,
        }

        _CACHE_STATE['dashboard'] = dashboard_payload
        _CACHE_STATE['dashboard_key'] = cache_key
        _CACHE_STATE['dashboard_cached_at'] = now

        return render_template('dashboard.html', **dashboard_payload)

    except Exception as error:
        print(f'Dashboard error: {error}')
        return f'Dashboard generation failed: {error}', 500


@app.route('/ranking')
def ranking():
    dataset_path = 'placement_dataset.csv'

    try:
        if not trained_model or not model_artifacts:
            return 'Ranking unavailable: model/model.pkl is missing. Run train_model.py first.', 500

        page = _safe_int(request.args.get('page'), 1)
        per_page = _safe_int(request.args.get('per_page'), DEFAULT_PAGE_SIZE)

        ranked_df = _get_cached_ranked_dataset(dataset_path, 'Ranking')

        # Keep important columns for ranking display.
        selected_columns = []
        if 'cgpa' in ranked_df.columns:
            selected_columns.append('cgpa')
        if 'coding_skill_score' in ranked_df.columns:
            selected_columns.append('coding_skill_score')
        elif 'coding_skills' in ranked_df.columns:
            selected_columns.append('coding_skills')
        if 'internships_count' in ranked_df.columns:
            selected_columns.append('internships_count')
        elif 'internships' in ranked_df.columns:
            selected_columns.append('internships')
        if 'projects_count' in ranked_df.columns:
            selected_columns.append('projects_count')
        elif 'projects' in ranked_df.columns:
            selected_columns.append('projects')

        selected_columns.extend(['probability', 'rank'])

        ranking_df = ranked_df[selected_columns].copy()
        ranking_page_df, total_rows, total_pages, current_page = _paginate_dataframe(ranking_df, page, per_page)

        print('Top 5 ranked students:')
        print(ranking_df.head(5).to_string(index=False))

        ranking_template = os.path.join('templates', 'ranking.html')
        if os.path.exists(ranking_template):
            return render_template(
                'ranking.html',
                rankings=ranking_page_df.to_dict(orient='records'),
                columns=ranking_page_df.columns.tolist(),
                page=current_page,
                per_page=per_page,
                total_pages=total_pages,
                total_rows=total_rows,
            )

        return ranking_page_df.to_html(index=False, classes='table table-striped table-hover')

    except Exception as error:
        print(f'Ranking error: {error}')
        return f'Ranking generation failed: {error}', 500


@app.route('/analysis')
def analysis():
    dataset_path = 'placement_dataset.csv'

    try:
        if not trained_model or not model_artifacts:
            return 'Analysis unavailable: model/model.pkl is missing. Run train_model.py first.', 500

        df = _get_cached_clean_dataset(dataset_path, 'Analysis')
        cache_key = f"{len(df)}::{_CACHE_STATE['dataset_mtime']}"
        now = time.time()
        if (
            _CACHE_STATE['analysis'] is not None
            and _CACHE_STATE['analysis_key'] == cache_key
            and (now - _CACHE_STATE['analysis_cached_at']) <= CACHE_TTL_SECONDS
        ):
            print('Analysis cache hit.')
            return render_template('analysis.html', **_CACHE_STATE['analysis'])

        model_input_df = _prepare_dataset_for_model(df.copy())
        if list(model_input_df.columns) != list(feature_columns):
            raise ValueError('Input feature count/order does not match trained model metadata.')

        if 'salary_package_lpa' in df.columns:
            model_input_df['salary_package_lpa'] = pd.to_numeric(df['salary_package_lpa'], errors='coerce').fillna(0.0)

        placement_labels = _get_placement_labels(df)
        placed_students = model_input_df[placement_labels == 'placed']
        not_placed_students = model_input_df[placement_labels == 'not placed']

        placed_count = len(placed_students)
        not_placed_count = len(not_placed_students)
        print(f'Analysis counts - placed: {placed_count}, not placed: {not_placed_count}')

        if placed_count == 0 or not_placed_count == 0:
            raise ValueError('Both placed and not placed groups are required for skill gap analysis.')

        numeric_features = [col for col in feature_columns if pd.api.types.is_numeric_dtype(model_input_df[col])]
        if 'salary_package_lpa' in model_input_df.columns and 'salary_package_lpa' not in numeric_features:
            numeric_features.append('salary_package_lpa')
        gap_records = []

        for feature_name in numeric_features:
            placed_mean = placed_students[feature_name].mean()
            not_placed_mean = not_placed_students[feature_name].mean()
            gap_value = float(placed_mean - not_placed_mean)

            if abs(not_placed_mean) > 1e-9:
                pct_gap = (gap_value / abs(float(not_placed_mean))) * 100.0
            else:
                pct_gap = 0.0

            gap_records.append({
                'feature': feature_name,
                'gap': round(gap_value, 4),
                'gap_percent': round(float(pct_gap), 2),
                'placed_mean': round(float(placed_mean), 4),
                'not_placed_mean': round(float(not_placed_mean), 4),
            })

        gap_df = pd.DataFrame(gap_records)
        priority_list = [
            'logical_reasoning_score',
            'coding_skill_score',
            'mock_interview_score',
            'communication_skill_score',
            'projects_count',
            'project_score'
        ]
        gap_df['priority'] = gap_df['feature'].apply(lambda x: priority_list.index(x) if x in priority_list else 999)
        gap_df = gap_df.sort_values(by=['priority', 'gap_percent'], ascending=[True, False]).reset_index(drop=True)
        gap_df['rank'] = gap_df.index + 1
        gap_df = gap_df.drop(columns=['priority'])

        actionable_df = gap_df[~gap_df['feature'].str.contains('salary|placement|status', case=False, na=False)]

        top_features = actionable_df.head(5).to_dict(orient='records')
        weak_areas = actionable_df.sort_values(by='gap_percent', ascending=True).head(5).to_dict(orient='records')
        print('Top 5 actionable gap features:')
        print(actionable_df.head(5).to_string(index=False))

        top_skill_names = [item['feature'].replace('_', ' ') for item in top_features[:3]]
        top_skills_message = 'Top skills to improve for placement are: ' + ', '.join(top_skill_names) + '.'

        # Chart.js data preparation
        top_10_gaps = actionable_df.head(10).copy()
        bar_labels = [f.replace('_', ' ').title() for f in top_10_gaps['feature']]
        bar_data = top_10_gaps['gap_percent'].tolist()

        top_5_means = gap_df.head(5)
        grouped_labels = [f.replace('_', ' ').title() for f in top_5_means['feature']]
        grouped_placed = top_5_means['placed_mean'].tolist()
        grouped_not_placed = top_5_means['not_placed_mean'].tolist()

        template_path = os.path.join('templates', 'analysis.html')
        if os.path.exists(template_path):
            analysis_payload = {
                'gap_rows': gap_df.to_dict(orient='records'),
                'top_skills': top_features,
                'weak_areas': weak_areas,
                'chart_data': {
                    'bar_labels': bar_labels,
                    'bar_data': bar_data,
                    'grouped_labels': grouped_labels,
                    'grouped_placed': grouped_placed,
                    'grouped_not_placed': grouped_not_placed
                },
                'placed_count': placed_count,
                'not_placed_count': not_placed_count,
                'top_skills_message': top_skills_message,
            }

            _CACHE_STATE['analysis'] = analysis_payload
            _CACHE_STATE['analysis_key'] = cache_key
            _CACHE_STATE['analysis_cached_at'] = now

            return render_template('analysis.html', **analysis_payload)

        return gap_df.to_html(index=False, classes='table table-striped table-hover')

    except Exception as error:
        print(f'Analysis error: {error}')
        return f'Analysis generation failed: {error}', 500


@app.route('/filter', methods=['GET', 'POST'])
def filter_students():
    dataset_path = 'placement_dataset.csv'

    try:
        if not trained_model or not model_artifacts:
            return 'Filtering unavailable: model/model.pkl is missing. Run train_model.py first.', 500

        page = _safe_int((request.args if request.method == 'GET' else request.form).get('page'), 1)
        per_page = _safe_int((request.args if request.method == 'GET' else request.form).get('per_page'), DEFAULT_PAGE_SIZE)

        ranked_df = _get_cached_ranked_dataset(dataset_path, 'Filter')

        before_count = len(ranked_df)

        params = request.args if request.method == 'GET' else request.form
        min_cgpa = _get_filter_value(params, 'min_cgpa')
        min_coding_skill_score = _get_filter_value(params, 'min_coding_skill_score')
        min_internships_count = _get_filter_value(params, 'min_internships_count')
        min_projects_count = _get_filter_value(params, 'min_projects_count')

        coding_col = _get_first_existing_column(ranked_df, ['coding_skill_score', 'coding_skills'])
        internships_col = _get_first_existing_column(ranked_df, ['internships_count', 'internships'])
        projects_col = _get_first_existing_column(ranked_df, ['projects_count', 'projects'])

        if min_cgpa is not None:
            if 'cgpa' not in ranked_df.columns:
                raise ValueError('cgpa column is required for filtering but was not found.')
            ranked_df = ranked_df[ranked_df['cgpa'] >= min_cgpa]

        if min_coding_skill_score is not None and coding_col is not None:
            ranked_df = ranked_df[ranked_df[coding_col] >= min_coding_skill_score]

        if min_internships_count is not None and internships_col is not None:
            ranked_df = ranked_df[ranked_df[internships_col] >= min_internships_count]

        if min_projects_count is not None and projects_col is not None:
            ranked_df = ranked_df[ranked_df[projects_col] >= min_projects_count]

        after_count = len(ranked_df)
        has_filters = any(v is not None for v in [min_cgpa, min_coding_skill_score, min_internships_count, min_projects_count])
        if has_filters:
            print(f'Filter counts - before: {before_count}, after: {after_count}')

        if ranked_df.empty:
            empty_message = 'No students matched the selected filter criteria.'
            if os.path.exists(os.path.join('templates', 'filter.html')):
                return render_template(
                    'filter.html',
                    filters={
                        'min_cgpa': min_cgpa,
                        'min_coding_skill_score': min_coding_skill_score,
                        'min_internships_count': min_internships_count,
                        'min_projects_count': min_projects_count,
                    },
                    columns=[],
                    rows=[],
                    page=1,
                    per_page=per_page,
                    total_pages=1,
                    total_rows=0,
                    message=empty_message,
                )
            return empty_message

        ranked_df = ranked_df.sort_values(by='probability', ascending=False).reset_index(drop=True)
        ranked_df['rank'] = ranked_df.index + 1

        display_coding_col = _get_first_existing_column(ranked_df, ['coding_skill_score', 'coding_skills'])
        display_internships_col = _get_first_existing_column(ranked_df, ['internships_count', 'internships'])
        display_projects_col = _get_first_existing_column(ranked_df, ['projects_count', 'projects'])

        selected_columns = []
        if 'cgpa' in ranked_df.columns:
            selected_columns.append('cgpa')
        if display_coding_col is not None:
            selected_columns.append(display_coding_col)
        if display_internships_col is not None:
            selected_columns.append(display_internships_col)
        if display_projects_col is not None:
            selected_columns.append(display_projects_col)
        selected_columns.append('probability')

        ranking_df = ranked_df[selected_columns].copy()
        filter_page_df, total_rows, total_pages, current_page = _paginate_dataframe(ranking_df, page, per_page)

        if has_filters:
            print('Top 5 filtered ranked students:')
            print(ranking_df.head(5).to_string(index=False))

        template_path = os.path.join('templates', 'filter.html')
        if os.path.exists(template_path):
            return render_template(
                'filter.html',
                filters={
                    'min_cgpa': min_cgpa,
                    'min_coding_skill_score': min_coding_skill_score,
                    'min_internships_count': min_internships_count,
                    'min_projects_count': min_projects_count,
                },
                columns=filter_page_df.columns.tolist(),
                rows=filter_page_df.to_dict(orient='records'),
                page=current_page,
                per_page=per_page,
                total_pages=total_pages,
                total_rows=total_rows,
                message=None,
            )

        return filter_page_df.to_html(index=False, classes='table table-striped table-hover')

    except Exception as error:
        print(f'Filter error: {error}')
        return f'Filtering generation failed: {error}', 500

@app.route('/predict', methods=['POST'])
def predict():
    if 'user_id' not in session:
        flash('Session expired. Please login again.', 'warning')
        return redirect(url_for('login'))
    
    if not trained_model or not model_artifacts:
        flash('Machine learning model is not available.', 'danger')
        return redirect(url_for('dashboard'))

    try:
        # Extract form data
        name = request.form.get('name')
        email = (request.form.get('email') or '').strip()
        branch = request.form.get('branch')
        year = request.form.get('year')

        if not re.fullmatch(r'^[^\s@]+@[^\s@]+\.[^\s@]{2,}$', email):
            flash('Please enter a valid email address.', 'warning')
            return redirect(url_for('predictor'))

        cgpa = _to_float(request.form.get('cgpa'), default=0.0) or 0.0
        backlogs = _to_int(request.form.get('backlogs'), default=0) or 0

        aptitude = _to_int(request.form.get('aptitude'), default=0) or 0
        communication = _to_int(request.form.get('communication'), default=0) or 0
        coding_skills = _to_int(request.form.get('coding_skills'), default=0) or 0
        dsa_score = _to_int(request.form.get('dsa_score'), default=0) or 0

        ml_knowledge = _to_int(request.form.get('ml_knowledge'), default=0) or 0
        system_design = _to_int(request.form.get('system_design'), default=0) or 0
        dbms = _to_int(request.form.get('dbms'), default=0) or 0
        oops = _to_int(request.form.get('oops'), default=0) or 0
        cloud = _to_int(request.form.get('cloud'), default=0) or 0
        web_dev = _to_int(request.form.get('web_dev'), default=0) or 0

        technical = int((coding_skills + dsa_score + dbms + oops) / 4)
        programming = coding_skills
        logical = int((aptitude + dsa_score) / 2)

        internships = _to_int(request.form.get('internships'), default=0) or 0
        projects = _to_int(request.form.get('projects'), default=0) or 0
        cert_files = request.files.getlist('certificates')
        certificates = len([f for f in cert_files if f.filename.strip() != ''])

        specified_skills = request.form.get('specified_skills', '')
        user_skills_list = [s.strip().lower() for s in specified_skills.split(',') if s.strip()]

        # Build and preprocess feature frame in exact training order.
        inference_row = _build_inference_row(request.form, cert_files)
        input_df = pd.DataFrame([inference_row])
        input_df = _preprocess_inference_df(input_df)

        print('Inference input data:')
        print(input_df.to_dict(orient='records')[0])

        if list(input_df.columns) != list(feature_columns):
            raise ValueError('Input feature count/order does not match trained model metadata.')

        prediction_class = trained_model.predict(input_df)[0]
        probabilities = trained_model.predict_proba(input_df)[0]

        status = _decode_prediction(prediction_class)
        prob_score = _extract_probability(probabilities)

        print(f'Prediction: {status}')
        print(f'Probability: {prob_score:.2f}%')

        with get_db() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                INSERT INTO predictions 
                (user_id, name, email, branch, year, cgpa, aptitude, technical, communication, programming, logical, internships, projects, certificates, specified_skills, backlogs, coding_skills, dsa_score, ml_knowledge, system_design, dbms, oops, cloud, web_dev, prediction_status, probability)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ''', (session['user_id'], name, email, branch, year, cgpa, aptitude, technical, communication, programming, logical, internships, projects, certificates, specified_skills, backlogs, coding_skills, dsa_score, ml_knowledge, system_design, dbms, oops, cloud, web_dev, status, prob_score))
            conn.commit()

        try:
            _refresh_prediction_report_csv()
        except Exception as csv_error:
            # CSV sync failure should not block successful prediction save in DB.
            print(f'CSV sync warning: {csv_error}')

        in_demand = ["Python", "SQL", "DSA", "System Design", "Git", "Machine Learning", "React", "Logical Reasoning", "Quantitative Aptitude"]
        missing_skills = []
        for skill in in_demand:
            if not any(skill.lower() in s for s in user_skills_list):
                missing_skills.append(skill)

        domain_scores = {
            'Programming': f"{int((coding_skills/100) * 7)}/7",
            'Databases': f"{int((dbms/100) * 5)}/5",
            'Web / Frameworks': f"{int((web_dev/100) * 7)}/7",
            'CS Fundamentals': f"{int((oops/100) * 6)}/6",
            'AI / ML': f"{int((ml_knowledge/100) * 4)}/4",
            'Cloud / DevOps': f"{int((cloud/100) * 7)}/7",
            'System Design': f"{int((system_design/100) * 5)}/5",
            'Aptitude': f"{int((aptitude/100) * 3)}/3"
        }

        result_data = {
            'name': name,
            'status': status,
            'probability': prob_score,
            'cgpa': cgpa,
            'backlogs': backlogs,
            'tech_skills': technical,
            'coding_skills': coding_skills,
            'dsa_score': dsa_score,
            'internships': internships,
            'projects': projects,
            'communication': communication,
            'programming': programming,
            'logical': logical,
            'aptitude': aptitude,
            'ml_knowledge': ml_knowledge,
            'system_design': system_design,
            'dbms': dbms,
            'oops': oops,
            'cloud': cloud,
            'web_dev': web_dev,
            'missing_skills': missing_skills,
            'domain_scores': domain_scores
        }

        return render_template('result.html', data=result_data)

    except Exception as error:
        print(f'Prediction error: {error}')
        flash(f'Prediction failed: {error}', 'danger')
        return redirect(url_for('dashboard'))


@app.route('/predictor')
def predictor():
    if 'user_id' not in session:
        flash('Please login to use the prediction system.', 'warning')
        return redirect(url_for('login'))
    return render_template('predictor.html', user_name=session.get('user_name'))

@app.route('/admin_login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        
        # Hardcoded credentials for the Administrator
        if email == 'admin@admin.com' and password == 'admin123':
            session['is_admin'] = True
            session['user_name'] = 'Administrator'
            flash('Admin access granted.', 'success')
            return redirect(url_for('admin'))
        else:
            flash('Invalid Admin Credentials.', 'danger')
            
    return render_template('admin_login.html')

@app.route('/admin')
def admin():
    if not session.get('is_admin'):
        flash('Unauthorized access. Please login as admin.', 'danger')
        return redirect(url_for('admin_login'))
        
    with get_db() as conn:
        cursor = conn.cursor()
        cursor.execute('SELECT * FROM predictions ORDER BY id ASC')
        predictions = cursor.fetchall()
        
        # Aggregate stats
        cursor.execute('SELECT COUNT(DISTINCT user_id) as total_students, AVG(cgpa) as avg_cgpa FROM predictions')
        stats = cursor.fetchone()

        # Fetch all registered users
        cursor.execute('SELECT id, name, email FROM users ORDER BY id ASC')
        registered_users = cursor.fetchall()
        
    return render_template('admin.html', predictions=predictions, stats=stats, users=registered_users)

@app.route('/download_report')
def download_report():
    if not session.get('is_admin'):
        return redirect(url_for('admin_login'))
        
    with get_db() as conn:
        df = pd.read_sql_query('SELECT * FROM predictions ORDER BY id ASC', conn)
    
    df.to_csv(REPORT_PATH, index=False)
    return send_file(REPORT_PATH, as_attachment=True)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
