# Plant Disease AI

Plant Disease AI is a Flask-based web application that predicts plant leaf health or disease from a JPEG or PNG image. The application uses a trained EfficientNetB0 model to classify 38 supported crop and disease classes, records predictions in SQLite, and provides symptom summaries, care actions, prevention advice, prediction history, analytics, and downloadable PDF reports.

The application is designed for local use and deployment on Render. It is a decision-support tool; predictions should be confirmed by an agricultural professional before applying treatments.

---

## Table of contents

1. [Key capabilities](#key-capabilities)
2. [Supported classes](#supported-classes)
3. [Model comparison](#model-comparison)
4. [Application architecture](#application-architecture)
5. [Project structure](#project-structure)
6. [Requirements](#requirements)
7. [Local setup](#local-setup)
8. [Running the application](#running-the-application)
9. [Configuration](#configuration)
10. [Prediction workflow](#prediction-workflow)
11. [Web routes](#web-routes)
12. [Data storage](#data-storage)
13. [Training and evaluation](#training-and-evaluation)
14. [Dataset utilities](#dataset-utilities)
15. [Testing](#testing)
16. [Deployment](#deployment)
17. [Troubleshooting](#troubleshooting)
18. [Limitations and responsible use](#limitations-and-responsible-use)

---

## Key capabilities

### Prediction dashboard

- Uploads JPEG or PNG leaf images by file selection or drag and drop.
- Previews the selected image before submission.
- Resizes images to the model's required 224 x 224 RGB input.
- Returns the top predicted class and confidence percentage.
- Displays the top three prediction alternatives.
- Uses the detected crop and condition to present a tailored status, symptoms summary, care actions, and prevention guidance.

### Prediction history

- Stores every completed prediction in SQLite.
- Keeps the uploaded image, predicted class, confidence, alternatives, care information, and creation time.
- Supports filtering history by plant and disease.
- Displays the latest 10 matching records on the dashboard.
- Opens a detailed prediction page.
- Generates a PDF report for each saved prediction.
- Deletes a prediction and its associated uploaded image.

### Analytics

- Shows total, healthy, diseased, and supported-class statistics.
- Reports prediction counts for the most frequently represented plants.
- Displays daily prediction activity.
- Presents comparative evaluation metrics for CNN, MobileNetV2, and EfficientNetB0.

### Security and validation

- Limits individual multipart uploads to 5 MB.
- Checks file extension, image format, integrity, dimensions, and pixel count.
- Rejects unreadable or corrupt images.
- Requires a CSRF token for state-changing POST requests.
- Stores session cookies with HTTP-only, SameSite=Lax, and optional secure-cookie settings.
- Adds common browser security headers, including CSP, frame protection, MIME protection, and HSTS when served over HTTPS.

---

## Supported classes

The application exposes 38 output classes. They cover healthy leaves and disease categories across:

- Apple
- Blueberry
- Cherry
- Corn
- Grape
- Orange
- Peach
- Pepper
- Potato
- Raspberry
- Soybean
- Squash
- Strawberry
- Tomato

Representative classes include Apple Apple Scab, Potato Early Blight, Tomato Late Blight, Tomato Target Spot, Tomato Mosaic Virus, Grape Esca, Corn Common Rust, and healthy classes for each applicable crop.

The complete class-name list is stored in `reports/class_names.json`. Each class name uses the format:

```text
Crop___Condition
```

For example:

```text
Apple___Apple_scab
Tomato___Late_blight
Peach___healthy
```

The application validates at startup that the number of class names exactly matches the model's output size.

---

## Model comparison

The included evaluation data compares the CNN, MobileNetV2, and EfficientNetB0 approaches:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| CNN | 88.85% | 89.78% | 88.75% | 88.88% |
| MobileNetV2 | 95.56% | 95.71% | 95.53% | 95.51% |
| EfficientNetB0 | 97.64% | 97.68% | 97.62% | 97.61% |

EfficientNetB0 is the model loaded by the web application. The active model file is:

```text
models/efficientnet_best_model.keras
```

Detailed CNN and model evaluation reports are available in `reports/`.

---

## Application architecture

```text
Browser
  |
  | HTTP / multipart image upload
  v
Flask routes in app.py
  |
  +--> Pillow image validation and preprocessing
  |
  +--> TensorFlow / Keras EfficientNetB0 model
  |
  +--> Care-advice generation
  |
  +--> SQLite prediction storage
  |
  +--> Jinja dashboard in templates/index.html
  |
  +--> Static uploads and PDF report generation
```

The application has a single primary Python module, `app.py`. It initializes the Flask application, loads the model and class names, creates the SQLite database, defines routes, applies security controls, and generates PDF reports.

The frontend consists of:

- `templates/index.html` for the Jinja-rendered dashboard and prediction detail view.
- `static/style.css` for layout and responsive styling.
- `static/script.js` for upload interaction and dashboard behavior.

---

## Project structure

```text
Plant_Disease_Prediction/
|-- app.py                         # Flask application and API routes
|-- requirements.txt               # Python dependencies
|-- render.yaml                    # Render deployment configuration
|-- README.md                      # Project documentation
|-- data/
|   `-- predictions.sqlite3        # Default prediction database
|-- models/
|   |-- efficientnet_best_model.keras
|   |-- mobilenet_best_model.keras
|   `-- cnn_best_model.keras
|-- reports/
|   |-- class_names.json
|   |-- model_comparison.csv
|   |-- train_class_distribution.csv
|   |-- valid_class_distribution.csv
|   `-- *_classification_report.txt
|-- src/
|   |-- train_*.py                 # Model-training utilities
|   |-- evaluate_*.py              # Model-evaluation utilities
|   |-- compare_models.py
|   |-- analyze_dataset.py
|   |-- check_dataset.py
|   `-- preprocess_data.py
|-- static/
|   |-- style.css
|   |-- script.js
|   `-- uploads/                   # Uploaded prediction images
|-- templates/
|   `-- index.html
`-- tests/
    |-- test_app.py
    |-- test_analyze_dataset.py
    `-- test_check_dataset.py
```

---

## Requirements

- Windows 10 or Windows 11
- Python 3.12 recommended
- PowerShell
- A virtual environment
- Sufficient memory for TensorFlow model loading

The Python dependencies are declared in `requirements.txt`:

- Flask 3
- TensorFlow 2.20 or later in the TensorFlow 2.x line
- NumPy 2
- Pillow 11 or 12
- Matplotlib
- Pandas
- scikit-learn
- seaborn
- ReportLab
- Gunicorn

---

## Local setup

Open PowerShell in the project root and create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Confirm that the active model and class-name files exist:

```text
models\efficientnet_best_model.keras
reports\class_names.json
```

---

## Running the application

Start the development server:

```powershell
.\.venv\Scripts\Activate.ps1
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

The health endpoint is available at:

```text
http://127.0.0.1:5000/health
```

Example response:

```json
{
  "status": "ok",
  "classes": 38,
  "model": "EfficientNetB0"
}
```

---

## Configuration

The application uses environment variables for sensitive values and configurable storage paths.

| Variable | Purpose | Default |
|---|---|---|
| `FLASK_SECRET_KEY` | Signs Flask session cookies | Random value generated at startup |
| `DATABASE_PATH` | SQLite database location | `data/predictions.sqlite3` |
| `UPLOAD_FOLDER` | Uploaded-image directory | `static/uploads` |
| `COOKIE_SECURE` | Requires HTTPS-secured session cookies | `0` |
| `HOST` | Development-server host | `127.0.0.1` |
| `PORT` | Development-server port | `5000` |
| `LOG_LEVEL` | Python logging level | `INFO` |
| `PLANT_DATASET_DIR` | Dataset root used by training utilities | Legacy Windows location, or `dataset/` |

PowerShell examples:

```powershell
$env:FLASK_SECRET_KEY = "replace-with-a-long-random-private-value"
$env:DATABASE_PATH = "C:\data\predictions.sqlite3"
$env:UPLOAD_FOLDER = "C:\data\uploads"
$env:COOKIE_SECURE = "1"
python app.py
```

For persistence across application restarts or deployments, set `FLASK_SECRET_KEY` to a fixed private value. If it changes, existing browser sessions will be invalidated.

---

## Prediction workflow

1. The browser loads the dashboard and receives a CSRF token in the Flask session.
2. The user selects or drags a JPEG or PNG image.
3. The browser previews the selected file.
4. The server checks the POST token and file metadata.
5. The server saves the file temporarily under `UPLOAD_FOLDER`.
6. Pillow verifies that the file is readable and in an allowed format.
7. Pillow applies EXIF orientation, converts the image to RGB, and resizes it to 224 x 224 pixels.
8. TensorFlow produces a probability distribution over all 38 classes.
9. The server selects the highest-probability class and the next two alternatives.
10. Crop and condition information is converted into care guidance.
11. The prediction and its uploaded image are saved.
12. The browser is redirected to the prediction detail page.

Validation limits:

- Maximum request size: 5 MB
- Allowed extensions: `.jpg`, `.jpeg`, and `.png`
- Allowed decoded formats: JPEG and PNG
- Maximum image dimensions: 25 megapixels
- Model input: 224 x 224 RGB

---

## Web routes

| Method | Route | Description |
|---|---|---|
| `GET` | `/` | Dashboard, analytics, filters, and prediction history |
| `GET` | `/health` | Application and model health status |
| `POST` | `/predict` | Upload and classify an image |
| `GET` | `/uploads/<filename>` | Serve an uploaded image |
| `GET` | `/history/<id>` | View prediction details |
| `GET` | `/history/<id>/report` | Download a PDF prediction report |
| `POST` | `/history/<id>/delete` | Delete a prediction and uploaded image |

The `/predict` and delete routes require a valid CSRF token. The CSRF token can be submitted as `csrf_token` in form data or `X-CSRF-Token` in the request headers.

---

## Data storage

### SQLite database

The default database is:

```text
data/predictions.sqlite3
```

The `predictions` table contains:

- `id`
- `filename`
- `prediction`
- `confidence`
- `alternatives_json`
- `care_json`
- `created_at`

The database is initialized automatically when `app.py` starts.

### Uploaded images

Uploaded images are stored in:

```text
static/uploads
```

Filename handling adds a UUID prefix and uses Werkzeug's `secure_filename()` before saving the file.

### Backup and deletion

Back up both the SQLite database and upload directory together. Deleting a prediction removes both its database row and matching uploaded file.

---

## Training and evaluation

The `src/` directory contains utilities for training and evaluating the included model families.

Examples:

```powershell
python src\train_cnn.py
python src\train_mobilenet.py
python src\train_efficientnet.py
```

Evaluation examples:

```powershell
python src\evaluate_cnn.py
python src\evaluate_mobilenet.py
python src\evaluate_efficientnet.py
python src\compare_models.py
```

Refer to each script's command-line arguments before running it, as dataset paths, epochs, batch sizes, and output locations may differ by implementation.

---

## Dataset utilities

Set the dataset root with `PLANT_DATASET_DIR`:

```powershell
$env:PLANT_DATASET_DIR = "D:\datasets\New Plant Diseases Dataset"
```

The dataset root should contain:

```text
train\
valid\
```

Analyze the dataset and write reports:

```powershell
python -m src.analyze_dataset
python -m src.analyze_dataset --dataset-dir "D:\datasets\New Plant Diseases Dataset" --output-dir reports
```

Check the dataset structure:

```powershell
python src\check_dataset.py
```

If `PLANT_DATASET_DIR` is unset, scripts use an existing legacy Windows dataset location when available and otherwise fall back to `dataset\` in the project root.

The analysis process can generate class-count CSV files and charts in `reports/`.

---

## Testing

Run the test suite with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests cover:

- Dashboard rendering
- Health endpoint output
- Missing and invalid uploads
- Oversized requests
- CSRF enforcement
- Valid prediction storage
- Prediction detail and history filters
- PDF report creation
- Prediction deletion
- Security headers
- Dataset utilities

For a faster single-module check:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_app -v
```

---

## Deployment

The repository includes `render.yaml` for a Render Blueprint deployment.

The Render configuration defines:

- Python web service
- Python 3.12.8
- Gunicorn with one worker and two threads
- A 120-second request timeout
- A 10 GB persistent disk mounted at `/var/data`
- Persistent SQLite storage at `/var/data/predictions.sqlite3`
- Persistent uploads at `/var/data/uploads`
- Secure HTTPS cookies
- A generated `FLASK_SECRET_KEY`

Deployment steps:

1. Commit the project to a GitHub, GitLab, or other supported Git provider.
2. Ensure model and report files are included in the repository.
3. Create a Render account and confirm the selected plan and pricing.
4. Create a Render Blueprint from `render.yaml`.
5. Review and approve the persistent disk and web service settings.
6. Deploy the service.
7. Open `/health` on the deployed host to verify model loading.

The application uses one Gunicorn worker because TensorFlow loads the model into process memory. Additional workers should be introduced only after validating that the hosting instance has enough memory.

The persistent disk is important because the local database and upload directory may not survive service restarts or rebuilds unless they are stored outside the ephemeral application filesystem.

---

## Troubleshooting

### TensorFlow model fails to load

Verify that the model file exists:

```text
models/efficientnet_best_model.keras
```

Check that TensorFlow is installed in the active environment and that the process has sufficient memory.

### Class count mismatch

The startup process raises an error if `reports/class_names.json` contains a different number of entries from the model output. Confirm that the JSON file belongs to the deployed model.

### Upload is rejected

Accepted uploads must:

- Use `.jpg`, `.jpeg`, or `.png`
- Contain a valid JPEG or PNG image
- Be smaller than 5 MB
- Contain fewer than 25 million pixels

### Dashboard has no history

Confirm that `DATABASE_PATH` points to a writable location and that `init_db()` can create the SQLite file.

### Uploaded image is missing

Confirm that `UPLOAD_FOLDER` exists and is writable. In deployments, use a persistent disk rather than a temporary application directory.

### CSRF validation fails

Reload the page to obtain a current session and token. A state-changing POST must include `csrf_token` or the `X-CSRF-Token` header.

### Secure-cookie configuration

Set `COOKIE_SECURE=1` only when the application is reachable through HTTPS. Keeping it enabled on plain HTTP can prevent sessions from working as expected.

---

## Limitations and responsible use

- The model can identify only the 38 classes represented in `reports/class_names.json`.
- A prediction is a probability-based estimate, not a laboratory diagnosis.
- Image quality, lighting, leaf coverage, crop stage, and environmental conditions can affect accuracy.
- Evaluation metrics describe test behavior and do not guarantee performance in every field or greenhouse.
- Care guidance is general and may not account for local regulations, pesticide restrictions, crop varieties, or climate.
- Agricultural chemicals and treatments should be selected only under approved local guidance and label directions.
- For serious, widespread, or uncertain disease symptoms, contact a qualified agricultural extension service or plant-health professional.
