import hmac
import json
import logging
import os
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import tensorflow as tf
from flask import (
    Flask,
    abort,
    make_response,
    redirect,
    render_template,
    request,
    send_file,
    send_from_directory,
    session,
    url_for,
)
from PIL import Image, ImageOps, UnidentifiedImageError
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
from werkzeug.utils import secure_filename

app = Flask(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent
UPLOAD_FOLDER = Path(os.getenv("UPLOAD_FOLDER", str(PROJECT_ROOT / "static" / "uploads")))
MODEL_PATH = PROJECT_ROOT / "models" / "efficientnet_best_model.keras"
CLASS_NAMES_PATH = PROJECT_ROOT / "reports" / "class_names.json"
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(PROJECT_ROOT / "data" / "predictions.sqlite3")))

IMAGE_SIZE = (224, 224)
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG"}
MODEL_COMPARISON = [
    {"name": "CNN", "accuracy": 88.85, "precision": 89.78, "recall": 88.75, "f1": 88.88},
    {"name": "MobileNetV2", "accuracy": 95.56, "precision": 95.71, "recall": 95.53, "f1": 95.51},
    {"name": "EfficientNetB0", "accuracy": 97.64, "precision": 97.68, "recall": 97.62, "f1": 97.61},
]

app.config.update(
    SECRET_KEY=os.getenv("FLASK_SECRET_KEY") or secrets.token_hex(32),
    UPLOAD_FOLDER=str(UPLOAD_FOLDER),
    DATABASE=str(DATABASE_PATH),
    MAX_CONTENT_LENGTH=5 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("COOKIE_SECURE", "0").lower() in {"1", "true", "yes"},
)
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

with CLASS_NAMES_PATH.open("r", encoding="utf-8") as file:
    class_names = json.load(file)

logger.info("Loading EfficientNetB0 model...")
model = tf.keras.models.load_model(str(MODEL_PATH))
if len(class_names) != model.output_shape[-1]:
    raise RuntimeError(
        f"Class-name count ({len(class_names)}) does not match "
        f"model outputs ({model.output_shape[-1]})."
    )
logger.info("EfficientNetB0 loaded with %s classes.", len(class_names))


@contextmanager
def get_db_connection():
    connection = sqlite3.connect(app.config["DATABASE"])
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def init_db():
    database_path = Path(app.config["DATABASE"])
    database_path.parent.mkdir(parents=True, exist_ok=True)
    with get_db_connection() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                alternatives_json TEXT NOT NULL,
                care_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


init_db()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def prepare_image(image_path):
    with Image.open(image_path) as source:
        source.verify()

    with Image.open(image_path) as source:
        if source.width * source.height > MAX_IMAGE_PIXELS:
            raise ValueError("Image dimensions exceed the supported limit.")
        image = ImageOps.exif_transpose(source).convert("RGB")
        image = image.resize(IMAGE_SIZE, Image.Resampling.LANCZOS)

    return np.expand_dims(np.asarray(image, dtype=np.float32), axis=0)


def get_care_advice(disease_name):
    parts = disease_name.split("___", 1)
    crop = parts[0].replace("_", " ")
    condition = parts[1].replace("_", " ").strip() if len(parts) == 2 else disease_name
    label = disease_name.lower()

    if "healthy" in label:
        return {
            "crop": crop,
            "disease": "Healthy",
            "status": "Healthy",
            "symptoms": "No common visual disease pattern was detected by the model.",
            "summary": "No disease pattern was detected in this leaf.",
            "actions": [
                "Continue regular watering and balanced fertilization.",
                "Inspect leaves weekly and remove damaged foliage.",
                "Maintain good airflow and avoid overhead watering.",
            ],
            "prevention": "Keep monitoring conditions and practice clean field management.",
        }

    if any(term in label for term in ("greening", "yellow", "mosaic", "curl")):
        category = "Viral disease"
        symptoms = "May include leaf yellowing, mosaic patterns, curling, or stunted growth."
        actions = [
            "Remove severely infected plants and isolate nearby susceptible plants.",
            "Control whiteflies, aphids, and other sap-feeding insects.",
            "Disinfect tools and do not reuse infected plant material.",
            "Contact a local agricultural specialist for approved removal or resistant varieties.",
        ]
    elif "mite" in label or "spider" in label:
        category = "Mite infestation"
        symptoms = "May include fine leaf stippling, bronzing, webbing, or dry damaged foliage."
        actions = [
            "Rinse foliage with water to reduce mite populations.",
            "Remove heavily infested leaves and dispose of them away from the crop.",
            "Apply a suitable miticide or horticultural oil according to local label directions.",
            "Avoid excessive nitrogen and preserve beneficial insects.",
        ]
    elif "bacterial" in label:
        category = "Bacterial disease"
        symptoms = "May include water-soaked or angular leaf spots, sometimes with yellowing or dark edges."
        actions = [
            "Remove and destroy infected plant parts promptly.",
            "Avoid overhead irrigation and keep foliage dry.",
            "Use disease-free seed or transplants and sanitize tools.",
            "Use only locally approved copper or bactericide products, following the label.",
        ]
    elif any(term in label for term in ("powdery", "mildew", "mold", "rust", "scab", "blight", "spot", "scorch")):
        category = "Fungal or fungal-like disease"
        if "powdery" in label or "mildew" in label:
            symptoms = "May include pale or powdery growth and discolored patches on leaves."
        elif "rust" in label:
            symptoms = "May include orange, brown, or rust-colored spots or pustules on leaf surfaces."
        else:
            symptoms = "May include discolored leaf spots, lesions, yellowing, or damaged leaf tissue."
        actions = [
            "Prune affected leaves and improve air circulation.",
            "Keep leaves dry and water at the soil level.",
            "Remove fallen infected leaves and sanitize pruning tools.",
            "Apply an appropriate registered fungicide and follow its label exactly.",
        ]
    else:
        category = "Plant disease"
        symptoms = f"Possible visual symptoms vary; the model class label is {condition}."
        actions = [
            "Isolate the affected plant and remove badly damaged tissue.",
            "Improve airflow, drainage, and field sanitation.",
            "Avoid unnecessary fertilizer or water stress.",
            "Have a local agricultural expert confirm the diagnosis before chemical treatment.",
        ]

    return {
        "crop": crop,
        "disease": condition,
        "status": category,
        "symptoms": symptoms,
        "summary": f"The detected condition is {condition}.",
        "actions": actions,
        "prevention": "Use resistant varieties, crop rotation, clean tools, and consistent scouting to reduce recurrence.",
    }


def get_csrf_token():
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_urlsafe(32)
    return session["csrf_token"]


@app.before_request
def protect_state_changes():
    if request.method == "POST":
        expected = session.get("csrf_token")
        supplied = request.form.get("csrf_token") or request.headers.get("X-CSRF-Token")
        if not expected or not supplied or not hmac.compare_digest(expected, supplied):
            abort(400, description="The form expired. Reload the page and try again.")


@app.after_request
def add_security_headers(response):
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self' blob: data:; "
        "style-src 'self' 'unsafe-inline'; script-src 'self';",
    )
    if request.is_secure:
        response.headers.setdefault("Strict-Transport-Security", "max-age=31536000")
    return response


def read_prediction(row):
    record = dict(row)
    record["alternatives"] = json.loads(record.pop("alternatives_json"))
    record["care"] = json.loads(record.pop("care_json"))
    return record


def dashboard_context():
    plant_filter = request.args.get("plant", "").strip()
    disease_filter = request.args.get("disease", "").strip()
    where = []
    parameters = []
    if plant_filter:
        where.append("prediction LIKE ?")
        parameters.append(f"{plant_filter}%")
    if disease_filter:
        where.append("prediction LIKE ?")
        parameters.append(f"%{disease_filter}%")
    query = "SELECT * FROM predictions"
    if where:
        query += " WHERE " + " AND ".join(where)
    query += " ORDER BY created_at DESC, id DESC LIMIT 10"

    with get_db_connection() as connection:
        total = connection.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        healthy = connection.execute(
            "SELECT COUNT(*) FROM predictions WHERE prediction LIKE '%healthy'"
        ).fetchone()[0]
        history = [
            read_prediction(row)
            for row in connection.execute(query, parameters).fetchall()
        ]
        plant_rows = connection.execute(
            """
            SELECT substr(prediction, 1, instr(prediction, '___') - 1) AS plant,
                   COUNT(*) AS count
            FROM predictions
            GROUP BY plant
            ORDER BY count DESC, plant
            LIMIT 6
            """
        ).fetchall()
        daily_rows = connection.execute(
            """
            SELECT substr(created_at, 1, 10) AS day, COUNT(*) AS count
            FROM predictions
            GROUP BY day
            ORDER BY day DESC
            LIMIT 7
            """
        ).fetchall()

    plants = sorted({name.split("___", 1)[0] for name in class_names})
    diseases = sorted({
        name.split("___", 1)[1]
        for name in class_names
        if "___" in name and "healthy" not in name.lower()
    })
    analytics = [
        {"name": row["plant"].replace("_", " "), "count": row["count"]}
        for row in plant_rows
    ]
    daily = [{"day": row["day"], "count": row["count"]} for row in reversed(daily_rows)]
    return {
        "csrf_token": get_csrf_token(),
        "stats": {
            "total": total,
            "healthy": healthy,
            "diseased": total - healthy,
            "classes": len(class_names),
        },
        "history": history,
        "plants": plants,
        "diseases": diseases,
        "plant_filter": plant_filter,
        "disease_filter": disease_filter,
        "analytics": analytics,
        "daily": daily,
        "model_comparison": MODEL_COMPARISON,
    }


@app.route("/")
def home():
    return render_template("index.html", **dashboard_context())


@app.route("/health")
def health():
    return {"status": "ok", "classes": len(class_names), "model": "EfficientNetB0"}, 200


@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], Path(filename).name)


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "No image uploaded.", 400
    uploaded_file = request.files["file"]
    if not uploaded_file.filename:
        return "No file selected.", 400
    if not allowed_file(uploaded_file.filename):
        return "Invalid image format. Upload a JPEG or PNG image.", 400

    filename = secure_filename(uploaded_file.filename)
    unique_filename = f"{uuid.uuid4().hex}_{filename or 'plant-image'}"
    image_path = Path(app.config["UPLOAD_FOLDER"]) / unique_filename

    try:
        uploaded_file.save(image_path)
        with Image.open(image_path) as source:
            if source.format not in ALLOWED_IMAGE_FORMATS:
                raise ValueError("The uploaded file must be a JPEG or PNG image.")
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ValueError("Image dimensions exceed the supported limit.")
            source.verify()

        image_array = prepare_image(image_path)
        predictions = model.predict(image_array, verbose=0)
        scores = np.asarray(predictions[0])
        if scores.ndim != 1 or scores.size != len(class_names) or not np.isfinite(scores).all():
            raise ValueError("The model returned an invalid prediction.")
        top_indices = np.argsort(scores)[-3:][::-1]
        predicted_index = int(top_indices[0])
        disease_name = class_names[predicted_index]
        confidence = round(float(scores[predicted_index] * 100), 2)
        alternatives = [
            {
                "name": class_names[index].replace("___", " - ").replace("_", " "),
                "confidence": round(float(scores[index] * 100), 2),
            }
            for index in top_indices
        ]
        care = get_care_advice(disease_name)
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        with get_db_connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO predictions
                    (filename, prediction, confidence, alternatives_json, care_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    unique_filename,
                    disease_name,
                    confidence,
                    json.dumps(alternatives),
                    json.dumps(care),
                    created_at,
                ),
            )
            prediction_id = cursor.lastrowid
    except (UnidentifiedImageError, OSError) as error:
        image_path.unlink(missing_ok=True)
        logger.info("Rejected unreadable uploaded image: %s", error)
        return "The uploaded file is not a valid readable image.", 400
    except ValueError as error:
        image_path.unlink(missing_ok=True)
        return str(error), 400
    except Exception:
        image_path.unlink(missing_ok=True)
        logger.exception("Prediction failed")
        return "Unable to process this image. Please try another JPEG or PNG.", 500

    return redirect(url_for("prediction_detail", prediction_id=prediction_id, _anchor="result"))


@app.route("/history/<int:prediction_id>")
def prediction_detail(prediction_id):
    with get_db_connection() as connection:
        row = connection.execute(
            "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
        ).fetchone()
    if row is None:
        abort(404)
    return render_template(
        "index.html",
        **dashboard_context(),
        detail=read_prediction(row),
    )


@app.route("/history/<int:prediction_id>/report")
def download_report(prediction_id):
    with get_db_connection() as connection:
        row = connection.execute(
            "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
        ).fetchone()
    if row is None:
        abort(404)
    record = read_prediction(row)
    buffer = BytesIO()
    document = SimpleDocTemplate(buffer, pagesize=letter, title="Plant Disease Prediction Report")
    styles = getSampleStyleSheet()
    label = escape(record["prediction"].replace("___", " - ").replace("_", " "))
    content = [
        Paragraph("Plant Disease AI — Prediction Report", styles["Title"]),
        Spacer(1, 16),
        Paragraph(f"<b>Plant / condition:</b> {label}", styles["BodyText"]),
        Paragraph(f"<b>Confidence:</b> {record['confidence']:.2f}%", styles["BodyText"]),
        Paragraph(f"<b>Analyzed:</b> {record['created_at']}", styles["BodyText"]),
        Spacer(1, 12),
        Paragraph(f"<b>Symptoms to look for:</b> {escape(record['care']['symptoms'])}", styles["BodyText"]),
        Spacer(1, 12),
        Paragraph("Top predictions", styles["Heading2"]),
    ]
    prediction_table = Table(
        [["Prediction", "Confidence"]] + [
            [escape(item["name"]), f"{item['confidence']:.2f}%"]
            for item in record["alternatives"]
        ],
        colWidths=[360, 120],
    )
    prediction_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#087a43")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#d9e7de")),
        ("PADDING", (0, 0), (-1, -1), 8),
    ]))
    content.extend([prediction_table, Spacer(1, 14), Paragraph("Care recommendations", styles["Heading2"])])
    content.extend(Paragraph(f"- {escape(action)}", styles["BodyText"]) for action in record["care"]["actions"])
    content.extend([
        Spacer(1, 8),
        Paragraph("<b>Prevention:</b> " + escape(record["care"]["prevention"]), styles["BodyText"]),
        Spacer(1, 12),
        Paragraph("AI predictions are informational and should be confirmed by an agricultural specialist.", styles["Italic"]),
    ])
    document.build(content)
    buffer.seek(0)
    response = make_response(send_file(
        buffer,
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"plant-prediction-{prediction_id}.pdf",
    ))
    return response


@app.route("/history/<int:prediction_id>/delete", methods=["POST"])
def delete_prediction(prediction_id):
    with get_db_connection() as connection:
        row = connection.execute(
            "SELECT filename FROM predictions WHERE id = ?", (prediction_id,)
        ).fetchone()
        if row is None:
            abort(404)
        connection.execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))

    upload_root = Path(app.config["UPLOAD_FOLDER"]).resolve()
    image_path = (upload_root / Path(row["filename"]).name).resolve()
    if image_path.parent == upload_root:
        image_path.unlink(missing_ok=True)
    return redirect(url_for("home", _anchor="history"))


@app.errorhandler(413)
def request_too_large(error):
    logger.info("Rejected oversized request: %s", error)
    return "Upload is too large. The maximum file size is 5 MB.", 413


@app.errorhandler(400)
def bad_request(error):
    return error.description, 400


if __name__ == "__main__":
    app.run(
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "5000")),
        debug=False,
    )
