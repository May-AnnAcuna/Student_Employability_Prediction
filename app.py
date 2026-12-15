
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)
from flask import (
    Flask, render_template, request,
    redirect, url_for, session, flash, Response
)
import pandas as pd
import joblib
import sqlite3
import os
import json
import re
import tempfile
import uuid

from pathlib import Path
from datetime import datetime
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "employability_model.pkl"
DATASET_PATH = BASE_DIR / "dataset" / "Student-Employability-Datasets.csv"
DB_PATH = BASE_DIR / "students.db"

# Development settings - change before deployment
app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY", "change-this-development-secret"
)

ADMIN_USERNAME = os.environ.get("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD_HASH = generate_password_hash(
    os.environ.get("ADMIN_PASSWORD", "Admin@12345")
)

model = joblib.load(MODEL_PATH)

FEATURES = [
    "GENERAL APPEARANCE",
    "MANNER OF SPEAKING",
    "PHYSICAL CONDITION",
    "MENTAL ALERTNESS",
    "SELF-CONFIDENCE",
    "ABILITY TO PRESENT IDEAS",
    "COMMUNICATION SKILLS",
    "Student Performance Rating"
]


def load_dataset_stats():
    """Load class counts and percentages from the training dataset CSV."""
    if not DATASET_PATH.exists():
        return {
            "total": 0,
            "employable": 0,
            "less_employable": 0,
            "employable_pct": 0.0,
            "less_pct": 0.0,
        }
    df = pd.read_csv(DATASET_PATH)
    total = int(len(df))
    employable = int((df["CLASS"] == "Employable").sum())
    less_employable = int((df["CLASS"] == "LessEmployable").sum())
    employable_pct = round(employable / total * 100, 1) if total > 0 else 0.0
    less_pct = round(less_employable / total * 100, 1) if total > 0 else 0.0
    return {
        "total": total,
        "employable": employable,
        "less_employable": less_employable,
        "employable_pct": employable_pct,
        "less_pct": less_pct,
    }


DATASET_STATS = load_dataset_stats()
PREVIEW_DIR = Path(tempfile.gettempdir()) / "student_employability_previews"
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


def _normalize_col(name):
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


FEATURE_DB_COLS = [
    ("GENERAL APPEARANCE", "general_appearance"),
    ("MANNER OF SPEAKING", "manner_of_speaking"),
    ("PHYSICAL CONDITION", "physical_condition"),
    ("MENTAL ALERTNESS", "mental_alertness"),
    ("SELF-CONFIDENCE", "self_confidence"),
    ("ABILITY TO PRESENT IDEAS", "ability_to_present_ideas"),
    ("COMMUNICATION SKILLS", "communication_skills"),
    ("Student Performance Rating", "student_performance_rating"),
]

FEATURE_ALIASES = {
    "general_appearance": "GENERAL APPEARANCE",
    "manner_of_speaking": "MANNER OF SPEAKING",
    "physical_condition": "PHYSICAL CONDITION",
    "mental_alertness": "MENTAL ALERTNESS",
    "self_confidence": "SELF-CONFIDENCE",
    "ability_to_present_ideas": "ABILITY TO PRESENT IDEAS",
    "communication_skills": "COMMUNICATION SKILLS",
    "student_performance_rating": "Student Performance Rating",
}


def _slug_email(student_id):
    slug = re.sub(r"[^a-z0-9]+", "-", student_id.lower()).strip("-") or "student"
    return f"{slug}@dataset.local"


def _normalize_class(raw_val):
    if pd.isna(raw_val):
        return None
    text = re.sub(r"[^a-z]", "", str(raw_val).strip().lower())
    if text == "employable":
        return "Employable"
    if text in ("lessemployable", "notemployable"):
        return "LessEmployable"
    return None


def prepare_dataset_rows(df, duplicate_mode="skip", db=None):
    """Validate and classify rows from a CSV/XLSX DataFrame for preview or import."""
    col_map = {_normalize_col(col): col for col in df.columns}

    name_col = col_map.get("name_of_student") or col_map.get("full_name") or col_map.get("student_name")
    id_col = col_map.get("student_id")
    email_col = col_map.get("email")
    class_col = col_map.get("class") or col_map.get("prediction")

    missing = []
    if not name_col and not id_col:
        missing.append("Name of Student (or student_id / full_name)")
    for alias, feat_name in FEATURE_ALIASES.items():
        if alias not in col_map:
            missing.append(feat_name)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    close_db = False
    if db is None:
        db = get_db()
        close_db = True

    existing_ids = {
        row[0] for row in db.execute("SELECT student_id FROM students").fetchall()
    }
    if close_db:
        db.close()

    seen_in_file = set()
    prepared = []

    for idx, row in df.iterrows():
        row_num = int(idx) + 2
        raw_name = str(row[name_col]).strip() if name_col and pd.notna(row[name_col]) else ""
        raw_id = str(row[id_col]).strip() if id_col and pd.notna(row[id_col]) else ""

        student_id = raw_id or raw_name
        full_name = raw_name or raw_id
        email = (
            str(row[email_col]).strip().lower()
            if email_col and pd.notna(row[email_col]) and str(row[email_col]).strip()
            else _slug_email(student_id)
        )

        if not student_id or not full_name:
            prepared.append({
                "row_num": row_num,
                "student_id": student_id or "—",
                "full_name": full_name or "—",
                "email": email,
                "scores": {},
                "prediction": "—",
                "status": "invalid",
                "reason": "Missing student name or ID",
            })
            continue

        scores = {}
        invalid_reason = None
        for alias, feat_name in FEATURE_ALIASES.items():
            raw_score = row[col_map[alias]]
            try:
                val = int(float(raw_score))
                if not 1 <= val <= 5:
                    raise ValueError
                scores[feat_name] = val
            except (ValueError, TypeError):
                invalid_reason = f"Invalid score in {feat_name} (must be 1-5)"
                break

        if invalid_reason:
            prepared.append({
                "row_num": row_num,
                "student_id": student_id,
                "full_name": full_name,
                "email": email,
                "scores": scores,
                "prediction": "—",
                "status": "invalid",
                "reason": invalid_reason,
            })
            continue

        prediction = _normalize_class(row[class_col]) if class_col else None
        if prediction is None:
            input_df = pd.DataFrame([scores], columns=FEATURES)
            prediction = str(model.predict(input_df)[0])

        is_dup = (student_id in existing_ids) or (student_id in seen_in_file)
        seen_in_file.add(student_id)

        if is_dup:
            status = "update" if duplicate_mode == "update" else "skip"
            reason = "Existing Student ID (will update)" if status == "update" else "Existing Student ID (will skip)"
        else:
            status = "new"
            reason = "Ready to import"

        prepared.append({
            "row_num": row_num,
            "student_id": student_id,
            "full_name": full_name,
            "email": email,
            "scores": scores,
            "prediction": prediction,
            "status": status,
            "reason": reason,
        })

    return prepared


def commit_dataset_rows(rows, filename, duplicate_mode="skip", db=None):
    """Persist prepared dataset rows into students and assessments tables and log the import."""
    close_db = False
    if db is None:
        db = get_db()
        close_db = True

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    imported_count = 0
    updated_count = 0
    skipped_count = 0

    for item in rows:
        status = item["status"]
        if status in ("skip", "invalid"):
            skipped_count += 1
            continue

        scores = item["scores"]
        score_vals = [scores[feat] for feat, _ in FEATURE_DB_COLS]

        existing = db.execute(
            "SELECT id FROM students WHERE student_id = ?",
            (item["student_id"],)
        ).fetchone()

        if existing:
            if duplicate_mode == "skip":
                skipped_count += 1
                continue
            student_db_id = existing["id"]
            db.execute(
                "UPDATE students SET full_name = ? WHERE id = ?",
                (item["full_name"], student_db_id)
            )
            latest_assessment = db.execute(
                "SELECT id FROM assessments WHERE student_db_id = ? ORDER BY id DESC LIMIT 1",
                (student_db_id,)
            ).fetchone()
            if latest_assessment:
                db.execute("""
                    UPDATE assessments SET
                        general_appearance = ?,
                        manner_of_speaking = ?,
                        physical_condition = ?,
                        mental_alertness = ?,
                        self_confidence = ?,
                        ability_to_present_ideas = ?,
                        communication_skills = ?,
                        student_performance_rating = ?,
                        prediction = ?,
                        assessment_date = ?
                    WHERE id = ?
                """, (*score_vals, item["prediction"], now_str, latest_assessment["id"]))
            else:
                db.execute("""
                    INSERT INTO assessments (
                        student_db_id,
                        general_appearance, manner_of_speaking, physical_condition,
                        mental_alertness, self_confidence, ability_to_present_ideas,
                        communication_skills, student_performance_rating,
                        prediction, assessment_date
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (student_db_id, *score_vals, item["prediction"], now_str))
            updated_count += 1
        else:
            email = item["email"]
            if db.execute("SELECT 1 FROM students WHERE email = ?", (email,)).fetchone():
                email = f"{uuid.uuid4().hex[:6]}-{email}"

            cur = db.execute("""
                INSERT INTO students (student_id, full_name, email, password_hash, created_at)
                VALUES (?, ?, ?, ?, ?)
            """, (
                item["student_id"],
                item["full_name"],
                email,
                generate_password_hash(item["student_id"]),
                now_str,
            ))
            student_db_id = cur.lastrowid
            db.execute("""
                INSERT INTO assessments (
                    student_db_id,
                    general_appearance, manner_of_speaking, physical_condition,
                    mental_alertness, self_confidence, ability_to_present_ideas,
                    communication_skills, student_performance_rating,
                    prediction, assessment_date
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (student_db_id, *score_vals, item["prediction"], now_str))
            imported_count += 1

    db.execute("""
        INSERT INTO dataset_imports (
            filename, total_rows, imported_rows, skipped_rows,
            updated_rows, duplicate_mode, status, imported_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        filename,
        len(rows),
        imported_count,
        skipped_count,
        updated_count,
        duplicate_mode,
        "Completed",
        now_str,
    ))
    db.commit()
    if close_db:
        db.close()

    return {
        "total": len(rows),
        "imported": imported_count,
        "updated": updated_count,
        "skipped": skipped_count,
    }


# ─── DATABASE ────────────────────────────────────────────────────────────────

def initialize_database():
    connection = sqlite3.connect(DB_PATH)

    # Student accounts table
    connection.execute("""
        CREATE TABLE IF NOT EXISTS students (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id TEXT UNIQUE NOT NULL,
            full_name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

    # Assessments table (with optional student link)
    connection.execute("""
        CREATE TABLE IF NOT EXISTS assessments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_db_id INTEGER,
            general_appearance INTEGER,
            manner_of_speaking INTEGER,
            physical_condition INTEGER,
            mental_alertness INTEGER,
            self_confidence INTEGER,
            ability_to_present_ideas INTEGER,
            communication_skills INTEGER,
            student_performance_rating INTEGER,
            prediction TEXT,
            assessment_date TEXT,
            FOREIGN KEY (student_db_id) REFERENCES students(id)
        )
    """)

    # Dataset import history table
    connection.execute("""
        CREATE TABLE IF NOT EXISTS dataset_imports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            total_rows INTEGER NOT NULL,
            imported_rows INTEGER NOT NULL,
            skipped_rows INTEGER NOT NULL,
            updated_rows INTEGER NOT NULL,
            duplicate_mode TEXT NOT NULL,
            status TEXT NOT NULL,
            imported_at TEXT NOT NULL
        )
    """)

    # Migration: add student_db_id column if it doesn't exist yet
    try:
        connection.execute(
            "ALTER TABLE assessments ADD COLUMN student_db_id INTEGER"
        )
    except sqlite3.OperationalError:
        pass  # Column already exists

    connection.commit()

    # Seed initial dataset CSV records into SQLite if not yet imported
    connection.row_factory = sqlite3.Row
    import_count = connection.execute(
        "SELECT COUNT(*) FROM dataset_imports"
    ).fetchone()[0]
    if import_count == 0 and DATASET_PATH.exists():
        df_seed = pd.read_csv(DATASET_PATH)
        seed_rows = prepare_dataset_rows(df_seed, duplicate_mode="skip", db=connection)
        commit_dataset_rows(seed_rows, DATASET_PATH.name, duplicate_mode="skip", db=connection)

    connection.close()


def get_db():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


# ─── ACCESS DECORATORS ───────────────────────────────────────────────────────

def admin_required(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        if not session.get("admin_logged_in"):
            return redirect(url_for("admin_login"))
        return function(*args, **kwargs)
    return wrapper


def student_required(function):
    @wraps(function)
    def wrapper(*args, **kwargs):
        if not session.get("student_logged_in"):
            flash("Please log in to continue.", "info")
            return redirect(url_for("student_login"))
        return function(*args, **kwargs)
    return wrapper


# ─── LANDING PAGE ────────────────────────────────────────────────────────────

@app.route("/")
def home():
    if session.get("student_logged_in"):
        return redirect(url_for("assess"))
    return render_template("index.html", dataset_stats=DATASET_STATS)


# ─── STUDENT REGISTRATION ────────────────────────────────────────────────────

@app.route("/register", methods=["GET", "POST"])
def register():
    if session.get("student_logged_in"):
        return redirect(url_for("assess"))

    error = None

    if request.method == "POST":
        student_id = request.form.get("student_id", "").strip()
        full_name  = request.form.get("full_name", "").strip()
        email      = request.form.get("email", "").strip().lower()
        password   = request.form.get("password", "")
        confirm    = request.form.get("confirm_password", "")

        if not all([student_id, full_name, email, password, confirm]):
            error = "All fields are required."
        elif password != confirm:
            error = "Passwords do not match."
        elif len(password) < 6:
            error = "Password must be at least 6 characters."
        else:
            try:
                db = get_db()
                db.execute("""
                    INSERT INTO students
                        (student_id, full_name, email, password_hash, created_at)
                    VALUES (?, ?, ?, ?, ?)
                """, (
                    student_id,
                    full_name,
                    email,
                    generate_password_hash(password),
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                ))
                db.commit()
                db.close()
                flash("Account created! Please log in.", "success")
                return redirect(url_for("student_login"))
            except sqlite3.IntegrityError:
                error = "Student ID or email is already registered."

    return render_template("register.html", error=error)


# ─── STUDENT LOGIN ───────────────────────────────────────────────────────────

@app.route("/login", methods=["GET", "POST"])
def student_login():
    if session.get("student_logged_in"):
        return redirect(url_for("assess"))

    error = None
    success = session.pop("_flashed_success", None)

    if request.method == "POST":
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        db = get_db()
        student = db.execute(
            "SELECT * FROM students WHERE email = ?", (email,)
        ).fetchone()
        db.close()

        if student and check_password_hash(student["password_hash"], password):
            session["student_logged_in"] = True
            session["student_db_id"]     = student["id"]
            session["student_name"]      = student["full_name"]
            session["student_id_no"]     = student["student_id"]
            return redirect(url_for("assess"))

        error = "Invalid email or password."

    # Read flash messages manually (to avoid context issues)
    flashed = session.pop("_flashes", [])
    success_msg = next((m for cat, m in flashed if cat == "success"), None)

    return render_template("student_login.html", error=error, success=success_msg)


# ─── STUDENT LOGOUT ──────────────────────────────────────────────────────────

@app.route("/logout")
@student_required
def student_logout():
    session.pop("student_logged_in", None)
    session.pop("student_db_id", None)
    session.pop("student_name", None)
    session.pop("student_id_no", None)
    flash("You have been logged out.", "info")
    return redirect(url_for("student_login"))


# ─── ASSESSMENT FORM (students only) ─────────────────────────────────────────

@app.route("/assess")
@student_required
def assess():
    return render_template("assess.html")


# ─── PREDICTION ──────────────────────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
@student_required
def predict():
    try:
        scores = {
            feature: int(request.form[feature])
            for feature in FEATURES
        }

        input_data = pd.DataFrame([scores], columns=FEATURES)
        prediction = model.predict(input_data)[0]

        db = get_db()
        db.execute("""
            INSERT INTO assessments (
                student_db_id,
                general_appearance,
                manner_of_speaking,
                physical_condition,
                mental_alertness,
                self_confidence,
                ability_to_present_ideas,
                communication_skills,
                student_performance_rating,
                prediction,
                assessment_date
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session.get("student_db_id"),
            scores[FEATURES[0]],
            scores[FEATURES[1]],
            scores[FEATURES[2]],
            scores[FEATURES[3]],
            scores[FEATURES[4]],
            scores[FEATURES[5]],
            scores[FEATURES[6]],
            scores[FEATURES[7]],
            prediction,
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))
        db.commit()
        db.close()

        return render_template("assess.html", prediction=prediction, scores=scores)

    except (ValueError, KeyError):
        return render_template(
            "assess.html",
            error="Please complete all assessment fields correctly."
        )


# ─── STUDENT HISTORY (own records only) ──────────────────────────────────────

@app.route("/my-history")
@student_required
def my_history():
    db = get_db()
    records = db.execute("""
        SELECT * FROM assessments
        WHERE student_db_id = ?
        ORDER BY id DESC
    """, (session["student_db_id"],)).fetchall()
    db.close()
    return render_template("student_history.html", records=records)


# ─── ADMIN LOGIN ──────────────────────────────────────────────────────────────

@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    error = None

    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")

        if (
            username == ADMIN_USERNAME
            and check_password_hash(ADMIN_PASSWORD_HASH, password)
        ):
            session["admin_logged_in"] = True
            return redirect(url_for("admin_dashboard"))

        error = "Invalid username or password."

    return render_template("admin_login.html", error=error)


# ─── ADMIN ANALYTICS HELPER ──────────────────────────────────────────────────

# ─── MACHINE LEARNING MODEL COMPARISON ─────────────────────────────

@app.route("/admin/model-comparison")
@admin_required
def model_comparison():

    if not DATASET_PATH.exists():
        flash("Dataset not found.", "error")
        return redirect(url_for("admin_dashboard"))

    df = pd.read_csv(DATASET_PATH)

    # Prepare features and target
    X = df[FEATURES].apply(pd.to_numeric, errors="coerce")

    y = df["CLASS"].apply(_normalize_class)

    # Remove invalid or missing records
    valid = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid]
    y = y.loc[valid]

    if len(X) < 10 or y.nunique() < 2:
        flash("Not enough valid dataset records for comparison.", "error")
        return redirect(url_for("admin_dashboard"))

    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Define machine learning models
    models = {
        "K-Nearest Neighbors (KNN)": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(
                n_neighbors=min(5, len(X_train))
            ))
        ]),

        "Naive Bayes": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", GaussianNB())
        ])
    }

    results = []

    for name, clf in models.items():

        clf.fit(X_train, y_train)
        predictions = clf.predict(X_test)

        results.append({
            "name": name,
            "accuracy": round(accuracy_score(
                y_test, predictions
            ) * 100, 2),

            "precision": round(precision_score(
                y_test,
                predictions,
                pos_label="Employable",
                zero_division=0
            ) * 100, 2),

            "recall": round(recall_score(
                y_test,
                predictions,
                pos_label="Employable",
                zero_division=0
            ) * 100, 2),

            "f1_score": round(f1_score(
                y_test,
                predictions,
                pos_label="Employable",
                zero_division=0
            ) * 100, 2)
        })

    best_model = max(results, key=lambda item: item["accuracy"])

    return render_template(
        "model_comparison.html",
        active_page="model_comparison",
        results=results,
        best_model=best_model
    )
SKILL_COLUMNS = [
    ("general_appearance",         "General Appearance"),
    ("manner_of_speaking",         "Manner of Speaking"),
    ("physical_condition",         "Physical Condition"),
    ("mental_alertness",           "Mental Alertness"),
    ("self_confidence",            "Self-Confidence"),
    ("ability_to_present_ideas",   "Ability to Present Ideas"),
    ("communication_skills",       "Communication Skills"),
    ("student_performance_rating", "Performance Rating"),
]


def fetch_analytics_summary(db):
    """Compute overall counts, skill averages, and top weaknesses from assessments."""
    total = db.execute("SELECT COUNT(*) FROM assessments").fetchone()[0]
    employable = db.execute(
        "SELECT COUNT(*) FROM assessments WHERE prediction = ?", ("Employable",)
    ).fetchone()[0]
    less_employable = db.execute(
        "SELECT COUNT(*) FROM assessments WHERE prediction = ?", ("LessEmployable",)
    ).fetchone()[0]
    total_students = db.execute("SELECT COUNT(*) FROM students").fetchone()[0]

    employable_pct = round(employable / total * 100, 1) if total > 0 else 0.0
    less_pct = round(100 - employable_pct, 1) if total > 0 else 0.0

    skill_averages = []
    for col, label in SKILL_COLUMNS:
        stats = db.execute(f"""
            SELECT
                ROUND(AVG(CAST({col} AS REAL)), 2),
                MIN({col}),
                MAX({col}),
                ROUND(AVG(CASE WHEN {col} >= 4 THEN 100.0 ELSE 0.0 END), 1),
                ROUND(AVG(CASE WHEN prediction = 'Employable' THEN CAST({col} AS REAL) END), 2),
                ROUND(AVG(CASE WHEN prediction = 'LessEmployable' THEN CAST({col} AS REAL) END), 2)
            FROM assessments
            WHERE {col} IS NOT NULL
        """).fetchone()
        skill_averages.append({
            "label": label,
            "col": col,
            "avg": float(stats[0]) if stats[0] is not None else 0.0,
            "min": int(stats[1]) if stats[1] is not None else 0,
            "max": int(stats[2]) if stats[2] is not None else 0,
            "strong_pct": float(stats[3]) if stats[3] is not None else 0.0,
            "emp_avg": float(stats[4]) if stats[4] is not None else 0.0,
            "less_avg": float(stats[5]) if stats[5] is not None else 0.0,
        })

    weaknesses = sorted(skill_averages, key=lambda x: x["avg"])[:3]
    return {
        "total": total,
        "employable": employable,
        "less_employable": less_employable,
        "total_students": total_students,
        "employable_pct": employable_pct,
        "less_pct": less_pct,
        "skill_averages": skill_averages,
        "weaknesses": weaknesses,
    }


# ─── ADMIN DASHBOARD ─────────────────────────────────────────────────────────

@app.route("/admin")
@admin_required
def admin_dashboard():
    db = get_db()
    summary = fetch_analytics_summary(db)

    recent_records = db.execute("""
        SELECT
            a.id,
            COALESCE(s.full_name, 'Anonymous') AS full_name,
            COALESCE(s.student_id, '—') AS student_id,
            a.prediction,
            a.assessment_date
        FROM assessments a
        LEFT JOIN students s ON a.student_db_id = s.id
        ORDER BY a.id DESC
        LIMIT 10
    """).fetchall()
    db.close()

    return render_template(
        "admin_dashboard.html",
        active_page="dashboard",
        records=recent_records,
        dataset_stats=DATASET_STATS,
        **summary,
    )


# ─── FULL PREDICTION HISTORY / STUDENT RECORDS (admin only) ──────────────────

@app.route("/history")
@admin_required
def history():
    search_query = request.args.get("q", "").strip()
    pred_filter = request.args.get("prediction", "").strip()

    where_clauses = []
    params = []
    if search_query:
        like = f"%{search_query}%"
        where_clauses.append("(COALESCE(s.full_name, '') LIKE ? OR COALESCE(s.student_id, '') LIKE ?)")
        params.extend([like, like])
    if pred_filter in ("Employable", "LessEmployable"):
        where_clauses.append("a.prediction = ?")
        params.append(pred_filter)

    where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""

    db = get_db()
    total_students = db.execute("SELECT COUNT(*) FROM students").fetchone()[0]
    records = db.execute(f"""
        SELECT
            a.id,
            COALESCE(s.full_name, 'Anonymous') AS full_name,
            COALESCE(s.student_id, '—') AS student_id,
            a.general_appearance,
            a.manner_of_speaking,
            a.physical_condition,
            a.mental_alertness,
            a.self_confidence,
            a.ability_to_present_ideas,
            a.communication_skills,
            a.student_performance_rating,
            a.prediction,
            a.assessment_date
        FROM assessments a
        LEFT JOIN students s ON a.student_db_id = s.id
        {where_sql}
        ORDER BY a.id DESC
    """, params).fetchall()
    db.close()
    return render_template(
        "history.html",
        active_page="records",
        records=records,
        total_students=total_students,
        search_query=search_query,
        pred_filter=pred_filter,
    )


# ─── ADMIN ANALYTICS PAGES ───────────────────────────────────────────────────

@app.route("/admin/analytics/<view>")
@admin_required
def admin_analytics(view):
    valid_views = {
        "skills": ("analytics_skills", "Skill Analysis", "Compare skill scores between Employable and Less Employable students"),
        "ranking": ("analytics_ranking", "Student Ranking", "Students ranked by overall employability skill average"),
        "at-risk": ("analytics_at_risk", "At-Risk Students", "Students predicted as Less Employable and their lowest-scoring skills"),
        "rate": ("analytics_rate", "Employability Rate", "Employable vs Less Employable rate across dataset and database records"),
        "performance": ("analytics_performance", "Skill Performance", "Detailed breakdown of min, max, average, and proficiency rate per skill"),
    }
    if view not in valid_views:
        return redirect(url_for("admin_dashboard"))

    active_page, page_title, page_subtitle = valid_views[view]
    db = get_db()
    summary = fetch_analytics_summary(db)

    all_assessments = db.execute("""
        SELECT
            a.id,
            COALESCE(s.full_name, 'Anonymous') AS full_name,
            COALESCE(s.student_id, '—') AS student_id,
            a.general_appearance,
            a.manner_of_speaking,
            a.physical_condition,
            a.mental_alertness,
            a.self_confidence,
            a.ability_to_present_ideas,
            a.communication_skills,
            a.student_performance_rating,
            a.prediction,
            a.assessment_date,
            ROUND((
                COALESCE(a.general_appearance, 0) +
                COALESCE(a.manner_of_speaking, 0) +
                COALESCE(a.physical_condition, 0) +
                COALESCE(a.mental_alertness, 0) +
                COALESCE(a.self_confidence, 0) +
                COALESCE(a.ability_to_present_ideas, 0) +
                COALESCE(a.communication_skills, 0) +
                COALESCE(a.student_performance_rating, 0)
            ) / 8.0, 2) AS avg_score
        FROM assessments a
        LEFT JOIN students s ON a.student_db_id = s.id
        ORDER BY avg_score DESC, a.id DESC
    """).fetchall()
    db.close()

    ranked_rows = []
    at_risk_rows = []
    for row in all_assessments:
        item = dict(row)
        weak_list = [
            label for col, label in SKILL_COLUMNS
            if item.get(col) is not None and int(item[col]) <= 3
        ]
        item["weak_skills"] = weak_list
        ranked_rows.append(item)
        if item["prediction"] == "LessEmployable":
            at_risk_rows.append(item)

    return render_template(
        "analytics.html",
        view=view,
        active_page=active_page,
        page_title=page_title,
        page_subtitle=page_subtitle,
        ranked_rows=ranked_rows,
        at_risk_rows=at_risk_rows,
        dataset_stats=DATASET_STATS,
        **summary,
    )


# ─── DATASET UPLOAD & IMPORT (admin only) ────────────────────────────────────

@app.route("/admin/datasets/upload", methods=["GET", "POST"])
@admin_required
def dataset_upload():
    db = get_db()
    upload_history = db.execute(
        "SELECT * FROM dataset_imports ORDER BY id DESC LIMIT 10"
    ).fetchall()
    db.close()

    preview = None
    preview_token = None
    duplicate_mode = "skip"
    filename = None
    error = None

    flashed = session.pop("_flashes", [])
    success_msg = next((m for cat, m in flashed if cat == "success"), None)
    error_flash = next((m for cat, m in flashed if cat == "error"), None)
    if error_flash:
        error = error_flash

    if request.method == "POST":
        duplicate_mode = request.form.get("duplicate_mode", "skip")
        if duplicate_mode not in ("skip", "update"):
            duplicate_mode = "skip"

        uploaded = request.files.get("dataset_file")
        if not uploaded or not uploaded.filename:
            error = "Please choose a .csv or .xlsx file to upload."
        else:
            filename = secure_filename(uploaded.filename)
            ext = Path(filename).suffix.lower()
            if ext not in (".csv", ".xlsx"):
                error = "Unsupported file format. Please upload a .csv or .xlsx file."
            else:
                try:
                    df = pd.read_csv(uploaded) if ext == ".csv" else pd.read_excel(uploaded)
                    if df.empty:
                        error = "The uploaded dataset file is empty."
                    else:
                        rows = prepare_dataset_rows(df, duplicate_mode=duplicate_mode)
                        preview_token = uuid.uuid4().hex
                        preview_path = PREVIEW_DIR / f"{preview_token}.json"
                        preview_path.write_text(
                            json.dumps({
                                "filename": filename,
                                "duplicate_mode": duplicate_mode,
                                "rows": rows,
                            }),
                            encoding="utf-8",
                        )
                        preview = {
                            "filename": filename,
                            "total": len(rows),
                            "new_count": sum(1 for r in rows if r["status"] == "new"),
                            "update_count": sum(1 for r in rows if r["status"] == "update"),
                            "skip_count": sum(1 for r in rows if r["status"] == "skip"),
                            "invalid_count": sum(1 for r in rows if r["status"] == "invalid"),
                            "rows": rows[:50],
                        }
                except Exception as exc:
                    error = f"Could not read dataset: {exc}"

    return render_template(
        "dataset_upload.html",
        active_page="dataset_upload",
        upload_history=upload_history,
        preview=preview,
        preview_token=preview_token,
        duplicate_mode=duplicate_mode,
        error=error,
        success=success_msg,
    )


@app.route("/admin/datasets/confirm", methods=["POST"])
@admin_required
def dataset_confirm():
    token = request.form.get("preview_token", "").strip()
    if not re.fullmatch(r"[a-f0-9]{32}", token):
        flash("Preview session expired or invalid. Please upload again.", "error")
        return redirect(url_for("dataset_upload"))

    preview_path = PREVIEW_DIR / f"{token}.json"
    if not preview_path.exists():
        flash("Preview file no longer exists. Please upload again.", "error")
        return redirect(url_for("dataset_upload"))

    payload = json.loads(preview_path.read_text(encoding="utf-8"))
    preview_path.unlink(missing_ok=True)

    summary = commit_dataset_rows(
        payload["rows"],
        payload["filename"],
        duplicate_mode=payload["duplicate_mode"],
    )
    flash(
        f"Import completed for {payload['filename']}: "
        f"{summary['imported']} imported, {summary['updated']} updated, {summary['skipped']} skipped.",
        "success",
    )
    return redirect(url_for("dataset_upload"))


@app.route("/admin/datasets/cancel", methods=["POST"])
@admin_required
def dataset_cancel():
    token = request.form.get("preview_token", "").strip()
    if re.fullmatch(r"[a-f0-9]{32}", token):
        (PREVIEW_DIR / f"{token}.json").unlink(missing_ok=True)
    return redirect(url_for("dataset_upload"))


@app.route("/admin/datasets/sample-template")
@admin_required
def dataset_sample_template():
    sample_csv = (
        "Name of Student,GENERAL APPEARANCE,MANNER OF SPEAKING,PHYSICAL CONDITION,"
        "MENTAL ALERTNESS,SELF-CONFIDENCE,ABILITY TO PRESENT IDEAS,COMMUNICATION SKILLS,"
        "Student Performance Rating,CLASS\n"
        "Student Sample 1,4,5,4,5,5,5,5,5,Employable\n"
        "Student Sample 2,4,4,4,4,4,4,3,5,Employable\n"
        "Student Sample 3,3,3,3,2,3,3,3,5,LessEmployable\n"
    )
    return Response(
        sample_csv,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sample_employability_dataset.csv"},
    )


@app.route("/admin/datasets/history")
@admin_required
def dataset_history():
    db = get_db()
    imports = db.execute("SELECT * FROM dataset_imports ORDER BY id DESC").fetchall()
    db.close()
    return render_template(
        "import_history.html",
        active_page="import_history",
        imports=imports,
    )


# ─── ADD STUDENT (admin only) ────────────────────────────────────────────────

@app.route("/admin/students/add", methods=["GET", "POST"])
@admin_required
def admin_add_student():
    error = None
    success = None

    if request.method == "POST":
        student_id = request.form.get("student_id", "").strip()
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "").strip() or student_id
        include_assessment = request.form.get("include_assessment") == "1"

        if not student_id or not full_name:
            error = "Student ID and Full Name are required."
        else:
            if not email:
                email = _slug_email(student_id)
            try:
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                db = get_db()
                cur = db.execute("""
                    INSERT INTO students (student_id, full_name, email, password_hash, created_at)
                    VALUES (?, ?, ?, ?, ?)
                """, (student_id, full_name, email, generate_password_hash(password), now_str))
                student_db_id = cur.lastrowid

                if include_assessment:
                    scores = {feat: int(request.form[feat]) for feat in FEATURES}
                    prediction = str(model.predict(pd.DataFrame([scores], columns=FEATURES))[0])
                    score_vals = [scores[feat] for feat, _ in FEATURE_DB_COLS]
                    db.execute("""
                        INSERT INTO assessments (
                            student_db_id,
                            general_appearance, manner_of_speaking, physical_condition,
                            mental_alertness, self_confidence, ability_to_present_ideas,
                            communication_skills, student_performance_rating,
                            prediction, assessment_date
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (student_db_id, *score_vals, prediction, now_str))
                    success = f"Added student {full_name} ({student_id}) with prediction: {prediction}."
                else:
                    success = f"Added student {full_name} ({student_id})."

                db.commit()
                db.close()
            except sqlite3.IntegrityError:
                error = "Student ID or email is already registered."
            except (ValueError, KeyError):
                error = "Please complete all assessment scores (1-5) when adding an assessment."

    return render_template(
        "add_student.html",
        active_page="add_student",
        error=error,
        success=success,
    )


# ─── ADMIN LOGOUT ─────────────────────────────────────────────────────────────

@app.route("/admin/logout")
@admin_required
def admin_logout():
    session.clear()
    return redirect(url_for("admin_login"))


if __name__ == "__main__":
    initialize_database()
    app.run(debug=True)
