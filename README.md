# MLForge - End-to-End Data Science & MLOps Workbench

**MLForge** is a local-first, CPU-friendly workbench that takes a user-provided tabular dataset through data profiling, quality checks, exploratory analysis, leakage-conscious preprocessing, baseline/candidate model training, evaluation, experiment tracking, model registration, inference, and basic drift checks.

It is built as a modular application rather than a notebook or a single Python script. The frontend is Streamlit; the backend and model-serving API are FastAPI; scikit-learn pipelines encapsulate preprocessing and models; SQLite persists application metadata; MLflow tracks experiments; Docker Compose packages the complete local stack.

> **Scope decision:** The original specification listed many distinct ML problem families and optional infrastructure. This release implements a coherent first product for **tabular supervised classification and regression**. It does not pretend to support image, text, time-series, graph, recommendation, clustering, or anomaly-detection workloads. See [Included vs deferred](#included-vs-deferred) before planning an extension.

---

## 1. What you can do

1. Upload CSV, XLSX, XLS, Parquet, or JSON datasets.
2. Capture source, supplied license information, and privacy classification.
3. Generate a dataset profile: dimensions, dtypes, missingness, unique values, summary statistics, IQR outliers, correlations, memory usage, and duplicate co
unt.
4. Run heuristic quality checks for missingness, constant columns, high-cardinality columns, infinite values, and duplicate rows.
5. Explore numeric and categorical features with interactive Plotly charts.
6. Explicitly choose classification or regression, the target column, and input features.
7. Compare a baseline and candidate pipelines:
   - Classification: most-frequent baseline, Logistic Regression, Random Forest.
   - Regression: mean baseline, Ridge Regression, Random Forest Regressor.
8. Automatically impute missing values, scale numeric inputs, and one-hot encode categorical inputs within the scikit-learn pipeline.
9. Select the candidate using the validation partition and evaluate the selected model on a separate, held-out test partition.
10. Record experiment parameters, metrics, code commit (when available), dataset checksum, and artifacts in MLflow.
11. Register the trained pipeline locally with a model card, metrics, feature list, and reference sample.
12. Manually promote a model to Production; promoting another model archives the previous Production version.
13. Run single-row or batch predictions through FastAPI.
14. Compare current feature distributions against a model's reference sample using the Kolmogorov–Smirnov test (numeric) and chi-square test (categorical).
15. Use DVC optionally to version data and reproduce the sample profiling pipeline.

## 2. Architecture

```mermaid
flowchart LR
  U[User] --> UI[Streamlit UI]
  UI --> API[FastAPI]
  API --> ING[Ingestion / Profiling]
  API --> JOB[Project / Training Jobs]
  JOB --> SK[scikit-learn Pipelines]
  SK --> REG[Local Model Registry]
  JOB --> MLF[MLflow Tracking]
  API --> DB[(SQLite)]
  ING --> FS[(Persistent Storage)]
  REG --> FS
  API --> INF[Cached Inference]
  API --> DRIFT[Drift Checks]
```

More design detail and lifecycle diagrams are in [`docs/architecture.md`](docs/architecture.md).

### Repository layout

```text
mlforge/
├── frontend/
│   ├── app.py                 # Streamlit application
│   └── api_client.py          # HTTP client for FastAPI
├── mlforge/
│   ├── api/                   # FastAPI routes and request schemas
│   ├── core/                  # Settings, logging, optional API-key guard
│   ├── data/                  # File loading, profiling, quality checks
│   ├── ml/                    # Preprocessing, training, metrics, monitoring
│   ├── services/              # SQLite persistence
│   └── cli.py                 # DVC-friendly command line helper
├── tests/                     # Unit and API tests
├── configs/                   # Example training and monitoring configuration
├── data/raw/                  # Synthetic sample dataset
├── storage/                   # Runtime datasets, models, reports, SQLite DB
├── scripts/                   # Sample-data generator
├── docs/architecture.md
├── dvc.yaml                   # Optional DVC profiling stage
├── params.yaml
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

## 3. Requirements

### Local development

- Python **3.11** (recommended) or newer supported by the dependencies.
- 4 GB RAM minimum for small/medium tabular datasets; 8 GB+ recommended.
- Disk space for uploaded source datasets, model artifacts, and MLflow logs.
- Git recommended; Docker Desktop / Docker Engine optional.

Core training runs on CPU. No GPU, cloud account, external API key, PostgreSQL, Redis, or Kubernetes cluster is required.

### Supported input formats

| Format | Extension | Notes |
|---|---|---|
| CSV | `.csv` | Parsed with pandas; headers must be unique after trimming |
| Excel | `.xlsx`, `.xls` | Requires Excel reader dependencies |
| Parquet | `.parquet` | Requires PyArrow |
| JSON | `.json` | Supports JSON records/lines and regular JSON supported by pandas |

ZIP archives are not accepted in this release. Extract files yourself and upload the intended dataset; this avoids ambiguous archive contents and unsafe extraction behavior.

---

## 4. Run locally (Windows, macOS, or Linux)

### Step 1 - Get the source code

```bash
git clone https://github.com/perfectdoomsday/studious-doodle.git
cd mlforge
```

Or download and extract the project ZIP, then open a terminal in the extracted `mlforge` folder.

### Step 2 - Create a virtual environment

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, you can activate for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### Step 3 - Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### Step 4 - Configure environment

Copy the example environment file.

**PowerShell:**

```powershell
Copy-Item .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

The defaults are suitable for local development. `API_KEY` is blank by default, so the API is open to processes that can reach the local port. Set a long random key before exposing the API beyond your machine. The same `API_KEY` is read by the Streamlit frontend and sent to the backend.

Use Python's built-in secrets module (cryptographically secure):
```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```
This generates a secure, random API key of approximately 64 characters.
Copy the output into your .env file

Useful settings:

| Variable | Default | Purpose |
|---|---|---|
| `STORAGE_DIR` | `./storage` | Uploaded data, model artifacts, and runtime storage |
| `DATABASE_PATH` | `./storage/mlforge.db` | SQLite metadata database |
| `MAX_UPLOAD_MB` | `100` | Maximum accepted upload size |
| `RANDOM_SEED` | `42` | Default split seed |
| `API_KEY` | empty | Optional shared API key for protected API routes |
| `MLFLOW_TRACKING_URI` | `file:./mlruns` | Local MLflow tracking backend |
| `MLFLOW_EXPERIMENT_NAME` | `MLForge Experiments` | MLflow experiment name |
| `API_BASE_URL` | `http://127.0.0.1:8000` | Backend address used by Streamlit |

### Step 5 - Start the API

Open Terminal 1 in the project root:

```bash
uvicorn mlforge.api.main:app --reload --host 127.0.0.1 --port 8000
```

Check:

- Health: <http://127.0.0.1:8000/api/v1/health>
- Swagger / OpenAPI: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>

### Step 6 - Start the Streamlit frontend

Open Terminal 2 in the project root and activate the same virtual environment:

```bash
streamlit run frontend/app.py
```

Open <http://localhost:8501>.

The application is now running locally. Keep both terminals running while using it.

### Step 7 - (Optional) Open MLflow

Open Terminal 3:

```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Open <http://127.0.0.1:5000> to inspect experiment runs. When `MLFLOW_TRACKING_URI` points at a remote tracking server instead, use that server's UI URL.

---

## 5. First end-to-end run

A synthetic example dataset is included at `data/raw/sample_churn.csv`. It contains 800 artificial rows and intentionally includes some missing values to demonstrate the quality checks and imputation flow.

1. Start the API and Streamlit UI as described above.
2. Open **Dataset Workspace**.
3. Upload `data/raw/sample_churn.csv`.
4. Review the generated profile and quality findings. The target is not inferred automatically.
5. Open **EDA Studio** to inspect distributions and numeric correlations.
6. Open **Model Lab**.
7. Select the sample dataset.
8. Set target column to `churned`.
- Choose the correct ML task based on what you want to predict:
- Prediction objective	| ML task |	Target column
- Predict whether a customer will churn	|	Classification	|	churned
- Predict customer monthly expenditure	|	Regression	|	monthly_spend
- Predict customer tenure	|	Regression	|	tenure_months
9. Set task type to **classification**.
10. Keep the other columns selected as features or remove any features that are not appropriate.
11. Give the project a name and start training.
12. The backend fits a baseline and candidate models, selects using validation performance, refits the selected pipeline on train + validation, and scores once on the holdout test set.
13. Review the test metrics and model ID.
14. Open **Experiments** to compare runs, **Model Registry** to inspect the model card, and **Prediction Playground** to try a JSON row or batch CSV.
15. Open **Monitoring** and compare a second dataset upload against the model's saved reference sample.
16. Promote a model to Production only after reviewing its metrics, limitations, and intended use.

You can regenerate the synthetic sample data at any time:

```bash
python scripts/generate_sample_data.py
```

This overwrites only `data/raw/sample_churn.csv`.

---

## 6. Docker deployment

Docker Compose starts four components: Streamlit, FastAPI, an MLflow tracking server, and their persistent volumes. It does not require a local Python environment.

### Step 1 - Install Docker

Install Docker Desktop (Windows/macOS) or Docker Engine + the Docker Compose plugin (Linux), then verify:

```bash
docker --version
docker compose version
```

### Step 2 - Configure `.env`

Copy `.env.example` to `.env`. For a shared machine, set `API_KEY` to a long random secret. Keep `.env` out of Git.

### Step 3 - Build and start

```bash
docker compose up --build -d
```

Check service state:

```bash
docker compose ps
```

View logs:

```bash
docker compose logs -f api frontend mlflow
```

Open:

- Streamlit: <http://localhost:8501>
- FastAPI docs: <http://127.0.0.1:8000/docs>
- MLflow: <http://127.0.0.1:5000>

In Compose, API and MLflow ports bind to loopback only. Streamlit publishes port 8501. Uploaded data, model files, SQLite metadata, and MLflow artifacts are stored in named Docker volumes and survive container recreation.

Stop containers without deleting data:

```bash
docker compose down
```

Stop containers **and delete persistent volumes** (destructive; removes datasets, models, metadata, and MLflow runs):

```bash
docker compose down -v
```

Rebuild after changing dependencies or application code:

```bash
docker compose up --build -d
```

### Deploying to a Linux server / VPS

A safe baseline is a single Linux VM with Docker Compose:

1. Install Docker Engine and the Compose plugin.
2. Clone the repository onto the server.
3. Create a strong `.env` and set `API_KEY`; do not commit the file.
4. Run `docker compose up --build -d`.
5. Put Streamlit behind an HTTPS reverse proxy (Caddy, Nginx, or Traefik) with TLS and an authentication layer appropriate to your organization.
6. Keep API port 8000 and MLflow port 5000 private; they are bound to `127.0.0.1` in the supplied Compose file. Do not publish them directly to the internet.
7. Restrict inbound firewall traffic to SSH and the HTTPS reverse proxy.
8. Back up the named volumes and test restoration. The database, model artifacts, uploaded data, and experiment artifacts are persistent application state.
9. Monitor disk usage: uploaded files and model artifacts accumulate over time.

**Important:** The included Streamlit UI is a single-workspace interface, not a multi-user identity provider. A shared API key is not a substitute for per-user authentication, authorization, audit controls, or tenant isolation. Do not expose the UI to an untrusted public audience without additional access control. Use a reverse proxy / identity-aware gateway, HTTPS, backups, restricted network access, and an operational process for updating dependencies.

### Example Caddy reverse proxy

If your DNS points to the server and Caddy is installed, a minimal site block might look like:

```caddy
mlforge.example.com {
    basicauth {
        analyst <bcrypt-hash-generated-by-caddy>
    }
    reverse_proxy 127.0.0.1:8501
}
```

Generate the password hash with `caddy hash-password`; do not put a plain-text password in the Caddyfile. This example adds one shared gate only. For real teams, use your organization’s SSO / identity-aware proxy and per-user access controls.

---

## 7. API overview

All routes are under `/api/v1`. Interactive API details are available at `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/health` | Health probe |
| `POST` | `/datasets/upload` | Upload and profile a dataset |
| `GET` | `/datasets` | List uploaded datasets |
| `GET` | `/datasets/{id}/profile` | Retrieve profile |
| `GET` | `/datasets/{id}/quality` | Retrieve quality report |
| `GET` | `/datasets/{id}/preview` | Preview up to 500 rows |
| `POST` | `/projects` | Create a task/target/features configuration |
| `GET` | `/projects` | List projects |
| `POST` | `/projects/{id}/train` | Queue a training job (HTTP 202) |
| `GET` | `/jobs/{id}` | Poll job status and result |
| `GET` | `/experiments` | List experiment runs |
| `GET` | `/experiments/{id}` | Inspect an experiment |
| `GET` | `/models` | List locally registered models |
| `GET` | `/models/{id}` | Get model metadata and metrics |
| `GET` | `/models/{id}/card` | Get model card |
| `POST` | `/models/{id}/promote` | Explicitly promote to Production |
| `POST` | `/models/{id}/predict` | Single/batch inference |
| `POST` | `/models/{id}/evaluate?dataset_id=...` | Evaluate against a labeled dataset |
| `GET` | `/models/{id}/explain` | Retrieve permutation feature importance |
| `POST` | `/models/{id}/monitor` | Compare feature distributions with reference data |
| `GET` | `/monitoring/overview` | Counts and recent job states |

### Prediction example

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/models/<MODEL_ID>/predict" \
  -H "Content-Type: application/json" \
  -d '{"rows":[{"customer_age":35,"monthly_spend":740,"tenure_months":18,"support_tickets_90d":1,"contract_type":"annual","internet_service":"fiber","city_tier":"tier_1"}]}'
```

When `API_KEY` is configured, add:

```bash
-H "X-API-Key: <YOUR_API_KEY>"
```

Batch requests accept up to 10,000 records per API call. The feature schema is derived from the selected project's feature list; missing required fields are rejected, and extra fields are ignored.

---

## 8. Data splitting, leakage prevention, and evaluation

The first release supports independent-row supervised tasks and uses a deterministic random split:

- 60% training partition.
- 20% validation partition.
- 20% final test partition.
- Stratification is used for classification when class counts permit.

The preprocessing steps are fitted inside the model pipeline using training data only. Models are compared using validation metrics. The selected model is then refitted on training + validation and evaluated on the holdout test set. The test split is not used in candidate selection.

Classification selection metric: weighted F1. Reported metrics include accuracy, weighted precision/recall/F1, macro F1, and confusion matrix.

Regression selection metric: R². Reported metrics include MAE, RMSE, and R².

The app does not infer the target column. Users must select target and features explicitly. Quality heuristics can surface suspicious columns, but cannot establish the absence of target leakage. Review identifiers, post-outcome features, data collection time, sampling, and domain semantics before interpreting model quality.

**Not suitable without adaptation:** time-dependent data, repeated measurements, customer/entity grouping, data with temporal leakage risk, or cases requiring a specialized group/time split. Do not use random splitting for such a dataset without redesigning the split strategy.

---

## 9. DVC setup (optional)

DVC is optional and is not required to run the application. It versions datasets and pipeline outputs; Git versions source and small metadata files.

From the repository root:

```bash
# Initialize Git if this is a fresh extracted folder
git init
git add .
git commit -m "Initial MLForge project"

# Install DVC with local filesystem support
pip install "dvc>=3,<4"
dvc init

# Add the synthetic source dataset to DVC tracking
dvc add data/raw/sample_churn.csv
git add data/raw/sample_churn.csv.dvc .gitignore .dvc .dvcignore dvc.yaml params.yaml
git commit -m "Track sample dataset with DVC"

# Reproduce the profiling stage
dvc repro
```

`dvc.yaml` contains a small profile-generation stage. It is an example pipeline, not a full ML training DAG. Add a remote appropriate to your storage system and access controls, for example:

```bash
dvc remote add -d storage s3://<bucket>/<path>
# Configure credentials via your cloud CLI / environment; do not commit secrets.
dvc push
```

For sensitive data, define retention, encryption, access controls, data residency, and cleanup before configuring a remote. Do not push confidential datasets to a personal or public remote.

---

## 10. MLflow tracking

### Local development

The default `.env` setting stores tracking data under `./mlruns`:

```dotenv
MLFLOW_TRACKING_URI=file:./mlruns
MLFLOW_EXPERIMENT_NAME=MLForge Experiments
```

Launch the UI:

```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

Every training run logs task/target, selected model, dataset ID and checksum, random seed, feature count, Git commit where available, numeric test metrics, model card, metrics report, and the fitted scikit-learn model artifact. If MLflow is unavailable, the local MLForge model and experiment persistence continues; the tracking failure is logged rather than deleting a valid trained model.

### Docker Compose

Compose runs MLflow as a separate tracking service with a SQLite backend and served artifacts. The API container points to `http://mlflow:5000`. The MLflow host port is bound to loopback.

---

## 11. Monitoring and retraining policy

The drift endpoint compares a registered model's saved training reference sample to a user-selected current dataset:

- Numeric features: two-sample Kolmogorov–Smirnov test.
- Categorical features: chi-square test of category counts.

The default significance threshold is `p < 0.05`, configurable per request. The report lists each feature's test, p-value, sample sizes, and drift flag.

A small p-value indicates evidence of a distribution difference under the test assumptions. It does **not** prove that model performance has degraded, that a feature is harmful, or that the model should be retrained. For robust monitoring, account for multiple testing, sample-size sensitivity, seasonal patterns, feature dependencies, data quality, and-when available-`ground-truth outcomes. This release does not automatically retrain or switch production models.

---

## 12. Testing and code quality

Install dependencies, then run:

```bash
pytest
ruff check .
```

Format code:

```bash
ruff format .
```

A GitHub Actions workflow runs Ruff, Pytest, and a Docker build on pushes and pull requests. Tests use small synthetic DataFrames and do not require GPU hardware or production datasets.

---

## 13. Configuration and storage

Runtime storage defaults to the `storage/` directory:

```text
storage/
├── mlforge.db
├── datasets/<dataset-id>.<extension>
├── models/<model-id>/
│   ├── pipeline.joblib
│   ├── metrics.json
│   ├── model_card.json
│   └── reference.csv
└── reports/
```

Do not commit user datasets, credentials, model artifacts, or MLflow runs. The repository `.gitignore` excludes runtime storage and local tracking directories. In Docker, data is stored in named volumes.

---

## 14. Troubleshooting

### `ModuleNotFoundError: mlforge` or `frontend`

Run commands from the repository root with the virtual environment active, then:

```bash
pip install -e .
```

### Streamlit says the API is unavailable

Confirm the API is running at `http://127.0.0.1:8000/api/v1/health`. Check `API_BASE_URL` in `.env`, restart Streamlit after changing environment values, and confirm port 8000 is not in use.

### `401 Missing or invalid API key`

Ensure `API_KEY` in `.env` is identical for the backend and Streamlit process. If you change `.env`, restart both processes. Health probes are intentionally public.

### Excel or Parquet parsing fails

Reinstall dependencies from `requirements.txt`. Excel support uses `openpyxl` (and `xlrd` for legacy `.xls`); Parquet uses `pyarrow`.

### Training says the dataset is too small

The initial workflow requires at least 30 rows with a non-null target to create train, validation, and test partitions. Use a larger appropriate dataset; do not duplicate rows merely to bypass the check.

### Target column has one class

Classification needs at least two target classes. Check the selected target and whether filtering or missing target values removed one of the classes.

### High-cardinality target error

This release is intended for ordinary classification targets, not entity IDs or near-unique labels. Consider whether you have selected an identifier instead of the outcome variable.

### Docker service is unhealthy

Run `docker compose ps` and `docker compose logs api mlflow frontend`. Check `.env`, Docker disk space, port conflicts, and whether containers have finished their first-time build.

### MLflow is not tracking locally

Check `MLFLOW_TRACKING_URI`, confirm the process can write to `./mlruns`, and inspect API logs. MLflow tracking is optional for local artifact persistence; local model registration is independent.

### Dataset/model storage has grown too large

Back up required artifacts, then use an explicit retention process to remove old data/model versions. Do not delete files manually while models or records are in active use. Docker named volumes are removed only by `docker compose down -v`.

---

## 15. Included vs deferred

### Implemented in this release

- FastAPI backend and OpenAPI docs.
- Streamlit analyst interface.
- CSV/XLSX/XLS/Parquet/JSON ingestion.
- Profiling and heuristic quality checks.
- Interactive tabular EDA.
- Classification and regression project setup.
- Leakage-conscious preprocessing pipelines.
- Baseline and classical model candidates.
- Validation-based candidate selection and holdout test evaluation.
- Permutation feature importance.
- MLflow tracking and local model registry.
- Model card artifact.
- Model promotion and previous-version archival.
- Single-row and batch inference.
- Statistical data drift comparison.
- SQLite persistence and Docker Compose deployment.
- Optional DVC profiling stage, Pytest, Ruff, and GitHub Actions.

### Deferred intentionally

| Feature | Reason |
|---|---|
| NLP / CV / image / text models | Different data ingestion, representation, compute, and evaluation contracts |
| Time-series / group-based splits | Requires timestamp/entity semantics; random split could leak information |
| Clustering / anomaly detection / recommendation | Different project configuration and evaluation workflows from supervised prediction |
| Deep learning / PyTorch / GPU | Not needed for the current tabular baseline; increases installation and compute burden |
| XGBoost / LightGBM / CatBoost | Additional optional engines; scikit-learn models provide a usable first workflow |
| Optuna hyperparameter optimization | Add after the validation/search budget and per-model search spaces are configurable |
| SHAP / LIME / Captum | Permutation importance provides a first model-agnostic explanation path without heavy add-ons |
| Evidently | Current drift module uses explicit statistical tests; a dedicated monitoring framework can be introduced later |
| Apache Airflow / Kubeflow | Local training is currently a single background task; distributed/scheduled DAG orchestration is premature |
| Redis / Celery | No independent worker fleet is included in the single-machine release |
| PostgreSQL | SQLite is appropriate for the initial single-workspace deployment |
| Kubernetes | Docker Compose is the supported first deployment target |
| Multi-user RBAC / SSO | The UI is single-workspace; production multi-user operation requires identity, tenancy, and audit design |
| Automatic retraining / deployment | Drift alone is not sufficient evidence to replace a model; approval remains manual |

These are future extensions, not features secretly stubbed behind inactive buttons.

---

## 16. Production-readiness limitations

This is a strong local/portfolio foundation, not a certified enterprise platform. Before using it for regulated or consequential decisions, add appropriate authentication and per-user authorization, tenant isolation, encrypted storage, secrets management, immutable audit logs, retention controls, robust time/group splitting, fairness and subgroup evaluation, model approval policy, model artifact signing, worker isolation/limits, observability, backup/restore drills, load testing, and domain-specific validation. Never use model output as the sole basis for decisions that materially affect people's rights, finances, health, or access to services without qualified human review and appropriate governance.

## License

No license is assigned by this project package. Add a license file only after deciding which license and ownership terms apply.
