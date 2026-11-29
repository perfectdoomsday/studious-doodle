# MLForge: Detailed MLOps Project Report

**Project:** MLForge - End-to-End Data Science and MLOps Workbench  
**Version:** 0.1.0  
**Primary use case:** Local tabular supervised classification and regression  
**Repository:** [perfectdoomsday/studious-doodle](https://github.com/perfectdoomsday/studious-doodle)

---

## 1. Executive Summary

### Project overview

MLForge is a local-first, CPU-friendly workbench that manages the lifecycle of tabular machine-learning projects. It combines data ingestion, profiling, quality assessment, exploratory analysis, model training, experiment tracking, model registration, inference, and basic drift monitoring in a modular application.

The system is divided into a Streamlit frontend and a FastAPI backend. The frontend provides the analyst workflow, while the backend owns dataset storage, project configuration, training jobs, model persistence, API inference, and monitoring logic. scikit-learn pipelines perform preprocessing and model training, SQLite stores application metadata, and MLflow records experiments and artifacts.

### Problem statement

Building a machine-learning model is only part of a usable ML system. Teams also need a reproducible way to ingest datasets, validate data quality, preserve holdout data, compare candidates, track experiments, register the selected model, serve predictions, and review whether incoming data is changing.

MLForge addresses this need for a single-machine, tabular-ML environment. It intentionally supports ordinary classification and regression problems rather than every ML problem family. This keeps the implementation coherent and suitable for learning, prototyping, internal data-science work, and portfolio demonstration.

### Objectives

The project had the following objectives:

1. Provide a clear, end-to-end workflow from upload to prediction.
2. Keep target selection and feature selection explicit rather than inferred.
3. Include a baseline and candidate models for meaningful model comparison.
4. Prevent preprocessing leakage by fitting transformations inside scikit-learn pipelines.
5. Separate validation from final test evaluation.
6. Persist metrics, model artifacts, model cards, split information, and experiments.
7. Make model promotion an explicit, auditable action.
8. Offer basic distribution monitoring without implying that drift automatically proves model failure.
9. Package the complete local stack with Docker Compose.
10. Apply automated linting and testing through GitHub Actions.

### Outcomes

The implemented system provides:

- Dataset upload for CSV, XLSX, XLS, Parquet, and JSON.
- Dataset profiling and heuristic quality reports.
- Interactive tabular EDA.
- Training for baseline, linear, and random-forest candidates.
- A 60/20/20 train, validation, and test split.
- Holdout test evaluation and permutation feature importance.
- Local model and experiment registries backed by SQLite.
- MLflow run tracking and model/model-card artifact logging.
- Manual Production promotion with archival of the previous Production model.
- Single-row and batch prediction endpoints.
- Numeric and categorical distribution drift checks.
- Dockerized API, frontend, and MLflow services.
- Unit and API test coverage for loading, profiling, metrics, and health/error behavior.

The current release is a strong local MLOps foundation, not an enterprise-certified system. Authentication, multi-user tenancy, fairness governance, immutable audit trails, distributed workers, and cloud infrastructure can be added as future work.

---

## 2. Introduction

### Background

Many prototype ML projects stop at model fitting in a notebook. This produces datasets, metrics, and serialized objects that are difficult to reproduce or operate. MLForge presents the common stages of a tabular ML lifecycle as separate application components with persistent state and API boundaries.

The project uses classical, dependency-light methods so that training can run on a CPU and remain understandable. It does not require a GPU, cloud account, database server, message broker, or Kubernetes cluster for local use.

### Motivation

The principal motivation is to demonstrate practical MLOps principles rather than only a training algorithm:

- Data and source metadata should be retained.
- Data transformations should be versioned with the fitted model.
- Validation and test partitions should have distinct roles.
- Runs should have traceable parameters and metrics.
- Model artifacts should include documentation and limitations.
- Deployment and monitoring should be separate, observable functions.
- Operational errors should be recoverable and visible.

### Business problem

An organization that repeatedly receives tabular data needs a consistent process for deciding whether a prediction model is suitable and for exposing validated predictions. Manual spreadsheet workflows and notebook-specific code make this process inconsistent.

The included synthetic churn dataset demonstrates one possible business use: predicting whether a customer may churn from demographic, contract, service, spending, and support features. The app does not assign the target itself; an analyst explicitly chooses `churned` and the appropriate feature columns.

The project is a reusable workbench architecture. Another tabular use case can be substituted if it has a valid target and representative features.

### Scope

The first release supports:

- Independent rows.
- Binary or multiclass tabular classification.
- Numeric and categorical tabular regression.
- User-created projects.
- Background in-process training.
- Local and Docker-based deployment.
- Statistical drift review.
- Manual promotion.

The release excludes, or does not fully implement, time-series forecasting, group-aware modeling, natural-language processing, computer vision, recommendation, clustering, anomaly detection, deep learning, distributed hyperparameter search, automatic retraining, and Kubernetes-native deployment.

---

## 3. System Architecture

### High-level architecture

MLForge uses a three-tier application topology:

1. **Presentation tier:** Streamlit renders the analyst interface.
2. **Application tier:** FastAPI manages API validation and application operations.
3. **Persistence/ML tier:** SQLite, filesystem storage, scikit-learn, and MLflow retain state and produce artifacts.

```mermaid
flowchart LR
    User[Analyst] --> UI[Streamlit frontend]
    UI -->|JSON/HTTP| API[FastAPI API]
    API --> Upload[Dataset ingestion and profiling]
    API --> Projects[Projects and training jobs]
    Projects --> Splits[Train / validation / test split]
    Splits --> Pipeline[Preprocessing and candidate pipelines]
    Pipeline --> Metrics[Evaluation and model card]
    Metrics --> Registry[Local model registry]
    Pipeline --> MLflow[MLflow tracking]
    API --> SQLite[(SQLite metadata)]
    Registry --> Disk[(Filesystem model artifacts)]
    Upload --> Disk
    API --> Inference[Prediction and monitoring]
```

### Component responsibilities

| Component | Responsibility |
|---|---|
| `frontend/app.py` | Navigation, upload, EDA, training controls, experiment/model views, prediction, and monitoring |
| `frontend/api_client.py` | HTTP communication and optional API-key header |
| `mlforge/api/main.py` | FastAPI application creation, CORS, lifespan, and database initialization |
| `mlforge/api/routes.py` | Dataset, project, job, experiment, model, inference, and monitoring operations |
| `mlforge/api/schemas.py` | Pydantic request schemas |
| `mlforge/data/loader.py` | File validation, parsing, checksum generation, and upload limits |
| `mlforge/data/profiling.py` | Dataset summaries and heuristic quality checks |
| `mlforge/ml/preprocessing.py` | Numeric and categorical preprocessing |
| `mlforge/ml/training.py` | Splitting, candidate fitting, selection, refit, artifact creation, and MLflow logging |
| `mlforge/ml/metrics.py` | Classification and regression metrics |
| `mlforge/ml/monitoring.py` | Statistical distribution comparison |
| `mlforge/services/store.py` | SQLite schema and persistence helpers |
| `mlforge/core/config.py` | Environment settings and storage paths |
| `mlforge/core/security.py` | Optional shared API-key guard |

### Data flow

1. The user uploads a supported file in Streamlit.
2. FastAPI checks the extension and size limit.
3. The file is saved under `storage/datasets/<uuid><extension>`.
4. The loader parses the file and validates the rows and column names.
5. The backend calculates a SHA-256 checksum and a profile/quality report.
6. Dataset metadata is stored in SQLite.
7. The analyst creates a project by selecting the task, target, and features.
8. Training removes rows with null targets, converts infinite values to missing values, and creates partitions.
9. Candidate pipelines are fitted on training data and compared on validation data.
10. The selected candidate is refitted on train plus validation.
11. The refitted pipeline is evaluated once on the holdout test partition.
12. Model artifacts, metrics, a model card, reference data, and split indices are written to disk.
13. MLflow receives parameters, metrics, and artifacts.
14. SQLite receives experiment and model records.
15. The analyst may promote a model; promotion archives the previous Production model.
16. Prediction requests load a cached joblib pipeline and receive the required feature schema.
17. Monitoring compares the current dataset with the model's saved reference sample.

### Storage layout

```text
storage/
├── mlforge.db
├── datasets/
│   └── <dataset-id>.<extension>
├── models/
│   └── <model-id>/
│       ├── pipeline.joblib
│       ├── reference.csv
│       ├── metrics.json
│       ├── model_card.json
│       └── split_indices.json
└── reports/

mlruns/
└── Local MLflow tracking data
```

---

## 4. Technology Stack

### Core language and application framework

| Area | Technology | Purpose |
|---|---|---|
| Language | Python 3.11+ | Application runtime |
| API | FastAPI | REST endpoints and OpenAPI documentation |
| ASGI server | Uvicorn | Development and container API serving |
| Frontend | Streamlit | Analyst-facing workbench |
| Data manipulation | pandas, NumPy | Loading, transformation, profiling, and arrays |
| Machine learning | scikit-learn | Pipelines, preprocessing, baselines, and classical models |
| Statistical tests | SciPy | KS and chi-square drift tests |
| Artifact serialization | joblib | Fitted pipeline persistence |
| Data validation | Pydantic 2 | API request models |
| HTTP client | requests | Streamlit-to-API communication |

### Data and file formats

- CSV through pandas
- XLSX/XLS through openpyxl/xlrd
- Parquet through PyArrow
- JSON records/lines or regular JSON
- SQLite for application metadata

### MLOps tools

| Tool | Implementation |
|---|---|
| MLflow | Experiment parameters, test metrics, model/model-card artifacts, and optional tracking server |
| DVC | Optional sample profiling stage and data versioning workflow |
| Docker | Portable application image |
| Docker Compose | MLflow, API, and frontend orchestration |
| GitHub Actions | Ruff, pytest, and Docker build CI |
| Ruff | Python linting and formatting |
| pytest | Unit and API testing |

The project deliberately avoids heavy or premature infrastructure. Redis, Celery, PostgreSQL, Kubernetes, a workflow orchestrator, and a full cloud deployment stack are not required by the current implementation.

### Runtime dependencies

The dependency set is declared in `requirements.txt` with bounded major-version ranges. Highlights include FastAPI, Uvicorn, Streamlit, pandas, NumPy, scikit-learn, SciPy, MLflow, joblib, Plotly, PyArrow, openpyxl, xlrd, pydantic, and pytest/ruff/mypy tooling.

---

## 5. Dataset and Data Engineering

### Supported data sources

The initial implementation accepts files uploaded through the Streamlit interface or HTTP multipart upload.

| Format | Extension | Reader |
|---|---|---|
| CSV | `.csv` | `pandas.read_csv` |
| Excel | `.xlsx`, `.xls` | `pandas.read_excel` |
| Parquet | `.parquet` | `pandas.read_parquet` |
| JSON | `.json` | JSON-lines first, regular JSON as fallback |

Archive formats such as ZIP are intentionally unsupported. Files must be extracted before upload to avoid ambiguous archive handling.

### Collection and metadata

The upload endpoint records:

- Original filename
- UUID-based immutable storage filename
- Source description supplied by the user
- Supplied license information
- Privacy classification
- Upload byte size
- Upload timestamp
- Row and column counts
- Dataset SHA-256 checksum

The API does not independently verify license claims or privacy classifications.

### File validation

The loader rejects:

- Unsupported extensions
- Empty files
- Empty datasets
- Files with no columns
- Duplicate column names after trimming whitespace
- Uploads exceeding `MAX_UPLOAD_MB`, which defaults to 100 MB

The parser also replaces classification target treatment with explicit feature/target validation in project creation.

### Profiling

For every column, profiling reports:

- Pandas dtype
- Missing count
- Missing percentage
- Non-null unique count
- Unique percentage
- Representative sample values
- Numeric mean, standard deviation, minimum, median, maximum, and IQR outlier count

The dataset-level report includes:

- Row count
- Column count
- Memory usage
- Duplicate-row count
- Numeric correlation matrix

### Data quality validation

Heuristic quality checks identify:

- Missing values
- Constant or near-constant columns
- High-cardinality columns
- Infinite numeric values
- Duplicate rows

Issues have low, medium, or high severity. A high-severity issue marks the quality report as not passed, but it does not block all training operations; it serves as a review signal.

The quality report explicitly warns that it cannot establish target leakage, representativeness, sampling bias, or fitness for a business decision.

### Preprocessing

Numeric features use:

1. Median imputation
2. Standard scaling

Categorical features use:

1. Most-frequent imputation
2. One-hot encoding
3. Unknown-category support through `handle_unknown="ignore"`

The `ColumnTransformer` is embedded in each model pipeline. It is fitted using training data only, preserving the fitted preprocessing state for later inference.

### Versioning

Git is recommended for source and configuration. DVC is optional for dataset artifacts. The repository provides a sample profiling stage in `dvc.yaml`.

Every upload also receives a SHA-256 checksum. The checksum is stored with the dataset and recorded in model cards and MLflow parameters. This supports traceability from a run back to the exact uploaded file contents.

### Synthetic sample dataset

`data/raw/sample_churn.csv` contains 800 synthetic customer rows and eight columns:

| Column | Meaning | Type |
|---|---|---|
| `customer_age` | Customer age | Numeric |
| `monthly_spend` | Monthly spend | Numeric |
| `tenure_months` | Customer tenure | Numeric |
| `support_tickets_90d` | Recent support tickets | Numeric |
| `contract_type` | Monthly, annual, or two-year contract | Categorical |
| `internet_service` | Fiber, DSL, or none | Categorical |
| `city_tier` | City tier | Categorical |
| `churned` | Target label: `yes` or `no` | Categorical |

The generator introduces 14 missing values in `monthly_spend` and 14 in `internet_service` to demonstrate profiling and imputation.

---

## 6. Exploratory Data Analysis

### EDA interface

The EDA Studio page supports:

- Dataset selection
- Feature distribution histograms for numeric columns
- Category count charts for categorical columns
- Numeric scatter plots
- Numeric Pearson correlation matrices
- Data preview
- Downloadable HTML chart output

EDA previews are limited to 500 rows to keep the interface responsive, while dataset profiling operates on the full uploaded dataset.

### Sample observations

The bundled synthetic dataset has 800 rows and 8 columns:

- `customer_age`: mean approximately 46.39
- `monthly_spend`: mean approximately 841.09
- `tenure_months`: mean approximately 37.14
- `support_tickets_90d`: mean approximately 1.27
- `contract_type`: monthly is the most frequent category
- `internet_service`: fiber is the most frequent category
- `city_tier`: tier 2 is the most frequent category
- `churned`: 492 `no` and 308 `yes`

The target distribution is moderately imbalanced: approximately 61.5% `no` and 38.5% `yes`.

### EDA limitations

The current EDA implementation does not provide:

- Automated univariate dashboard generation
- Conditional bivariate summaries
- Automated drift baselines
- Fairness/disparate-impact plots
- Advanced missingness relationship analysis
- Causality testing

The interface appropriately cautions that correlations and associations are not causal evidence.

---

## 7. Model Development

### Supported tasks

The user must explicitly select one of:

- `classification`
- `regression`

The target and feature columns are validated against the stored dataset. A feature cannot be both an input and target, duplicate feature names are rejected, and unknown columns are rejected.

### Feature engineering

The feature engineering stage is intentionally simple and generic:

- Infinite numeric values are converted to missing values.
- Null targets are removed before splitting.
- Numeric datetime columns are converted to strings.
- Numeric features are median-imputed and standardized.
- Categorical features are most-frequent-imputed and one-hot encoded.

No manual domain feature engineering is included. Numeric/categorical inferral is determined from the training frame.

### Dataset splitting

The default split is:

- 60% training
- 20% validation
- 20% final test

For classification, stratification is applied where class frequencies and partition sizes permit it. The split is deterministic through a configurable random seed.

For the 800-row synthetic sample, the resulting partitions are:

- 480 training rows
- 160 validation rows
- 160 test rows

This split is appropriate for independent rows. It must be redesigned for temporal, grouped, or repeated-measurement data.

### Candidate models

#### Classification

| Candidate | Purpose |
|---|---|
| Most-frequent baseline | Lower-bound comparison |
| Logistic regression | Interpretable linear baseline with balanced class weights |
| Random forest classifier | Nonlinear candidate with balanced subsampling |

#### Regression

| Candidate | Purpose |
|---|---|
| Mean baseline | Lower-bound comparison |
| Ridge regression | Regularized linear baseline |
| Random forest regressor | Nonlinear candidate |

### Hyperparameter tuning

The system uses fixed configuration and no automated search framework:

- Logistic regression: `max_iter=1500`, balanced class weights
- Ridge regression: `alpha=1.0`
- Random forest: 250 trees and minimum leaf size of 2
- Random seed: 42 by default

Automated hyperparameter optimization with Optuna, grid search, or randomized search is deliberately deferred. The project can add a configurable search space later, but the current implementation does not claim to tune hyperparameters.

### Selection and refit

Candidate pipelines are fitted on the training partition. Validation predictions generate the selection metric:

- Weighted F1 for classification
- R² for regression

The selected candidate is refitted on training plus validation data. The test partition is evaluated once after selection and refit.

This prevents the test partition from influencing candidate choice.

### Minimum data rules

Training requires at least:

- 30 usable rows
- A non-null target
- At least two classification classes
- No more than 30 target classes
- At least one feature column

These thresholds provide guardrails but do not replace domain-specific validity checks.

---

## 8. Experiment Tracking

### MLflow integration

Every training run attempts to create an MLflow run and log:

- Task type
- Target
- Selected model
- Dataset ID
- Dataset SHA-256 checksum
- Random seed
- Feature count
- Git commit, if available
- Numeric test metrics
- Model card
- Metrics JSON
- Split-indices JSON
- Fitted scikit-learn pipeline

The tracking URI is configurable. Local runs use `file:./mlruns`; Docker Compose uses the MLflow server at `http://mlflow:5000`.

### Failure policy

MLflow tracking is non-blocking. If the tracking service is unavailable, the local model and SQLite experiment records are still completed, and the tracking failure is logged. This prevents a remote observability dependency from deleting a valid locally trained model.

### Local SQLite experiment state

SQLite keeps experiment records containing:

- Experiment UUID
- Project and job IDs
- Model ID
- Status
- Metrics JSON
- Summary JSON
- Creation time

Job state has queued, running, completed, and failed values. The `/api/v1/jobs/{job_id}` endpoint allows the frontend to poll job progress.

### Model comparison

The experiment view compares validation and test metrics. For each candidate, the run stores a validation metrics record and a selection score.

The bundled sample report shows:

| Model | Validation weighted F1 |
|---|---:|
| Most-frequent baseline | 0.4730 |
| Logistic regression | 0.7082 |
| Random forest | 0.7348 |

The random forest was selected using validation weighted F1.

---

## 9. Model Evaluation

### Classification metrics

MLForge reports:

- Accuracy
- Weighted precision
- Weighted recall
- Weighted F1
- Macro F1
- Confusion matrix
- Ordered labels

Precision, recall, and F1 use `zero_division=0` to avoid undefined metric behavior in sparse classes.

The confusion matrix is stored as a list in the same order as the returned labels.

### Regression metrics

For regression, the system reports:

- Mean absolute error
- Root mean squared error
- R²

R² is omitted when fewer than two true values are available.

### Explainability

The system calculates permutation importance on the held-out test partition with five repeats. It reports mean importance and standard deviation for each selected feature.

The model card and API caution that permutation importance indicates model reliance, not causality.

### Bundled sample results

The example evaluation for the synthetic churn dataset reports:

| Metric | Test result |
|---|---:|
| Accuracy | 0.6375 |
| Weighted precision | 0.6335 |
| Weighted recall | 0.6375 |
| Weighted F1 | 0.6351 |
| Macro F1 | 0.6133 |

The test confusion matrix is:

```text
               Predicted no  Predicted yes
Actual no              71             27
Actual yes             31             31
```

Labels: `no`, `yes`.

This represents 71 true negatives and 31 true positives, with 27 false positives and 31 false negatives.

### Feature importance result

The example report ranks `tenure_months`, `support_tickets_90d`, `customer_age`, `monthly_spend`, `contract_type`, `internet_service`, and `city_tier` in descending permutation importance.

### ROC-AUC

ROC-AUC is not currently implemented or logged. The system also does not log per-class precision/recall, probability calibration, precision-recall curves, or model-specific uncertainty metrics.

These metrics are recommended future enhancements, especially for probability-sensitive or imbalanced classification workloads.

### Limitations

- Results depend on one random split.
- There is no cross-validation.
- There are no confidence intervals.
- Subgroup metrics are not reported.
- Calibration is not assessed.
- Performance is representative only of the supplied dataset.
- The synthetic sample is not a production benchmark.

---

## 10. Model Versioning and Registry

### Local registry

MLForge maintains a model table in SQLite. A registered model contains:

- Model UUID
- Project ID
- Candidate name
- Task type
- Filesystem pipeline path
- Status
- Metrics JSON
- Metadata JSON
- Creation time
- Promotion time

Status values include `development`, `production`, and `archived`.

### Artifact structure

Each model receives a dedicated directory containing:

- `pipeline.joblib`: fitted preprocessing and estimator pipeline
- `reference.csv`: up to 2,000 training/validation rows
- `metrics.json`: selection comparison, test metrics, importance, split sizes, and elapsed time
- `model_card.json`: intended use, dataset identity, features, split, limitations, and governance notes
- `split_indices.json`: original row indices for train, validation, and test partitions

### Promotion policy

Promotion is a manual API action. Calling the promotion endpoint:

1. Verifies that the model exists.
2. Archives every currently Production model.
3. Sets the target model to Production.
4. Records the promotion timestamp.

The endpoint does not automatically validate metric thresholds or regulatory approval. It also does not deploy traffic to a separate serving cluster. Promotion changes application registry state only.

### Model lifecycle

```text
Training -> Development -> Review -> Production
                         \
                          -> Archived
```

When a model is promoted while another is Production, the previous model is archived. Multiple archived models can remain stored until an explicit cleanup policy is introduced.

### Versioning limitations

- There is no immutable release package identifier beyond the UUID and checksum.
- Artifact signing and provenance attestation are absent.
- Rollback is manual.
- MLflow model-registry stage aliases are not used.
- Retention policies do not yet remove old model directories.
- The registry is not isolated across tenants.

---

## 11. Containerization

### Docker image

The `Dockerfile` uses `python:3.11-slim` and:

1. Defines Python bytecode and buffering environment variables.
2. Sets `/app` as the working directory.
3. Installs build tools required by some Python dependencies.
4. Copies the manifest and source.
5. Installs requirements and the package.
6. Creates storage directories.
7. Exposes ports 8000, 8501, and 5000.
8. Defaults to Uvicorn serving FastAPI on port 8000.

MLflow, the API, and Streamlit use the same base image with different Compose commands.

### Docker Compose topology

Docker Compose creates:

- `mlflow`: tracking server
- `api`: FastAPI backend
- `frontend`: Streamlit UI
- `mlforge_storage`: uploaded data, SQLite, and model artifacts
- `mlflow_data`: MLflow SQLite backend
- `mlflow_artifacts`: model and report artifacts

### Service dependencies

The API waits for a healthy MLflow service. The frontend waits for a healthy API. Health checks use Python standard-library HTTP requests.

Port exposure follows a secure local baseline:

- MLflow and API bind to loopback.
- Streamlit publishes port 8501.

### Environment management

Settings are loaded from environment variables and `.env` through `python-dotenv`.

Important variables include:

- `STORAGE_DIR`
- `DATABASE_PATH`
- `MAX_UPLOAD_MB`
- `RANDOM_SEED`
- `API_KEY`
- `MLFLOW_TRACKING_URI`
- `MLFLOW_EXPERIMENT_NAME`
- `API_BASE_URL`

Container overrides set storage paths and the internal MLflow/API addresses.

### Persistence

Named volumes preserve application state and MLflow state across container recreation. `docker compose down` does not delete volumes. `docker compose down -v` removes them and is therefore destructive.

### Limitations

- The image is not scanned in CI.
- There is no pinned OS package digest or SBOM.
- No non-root container user is configured.
- The image is not signed.
- There is no multi-stage build or CI registry push.
- Compose is a local/single-host orchestration solution, not an HA deployment.

---

## 12. API Development

### API style

FastAPI provides:

- OpenAPI documentation at `/docs`
- ReDoc at `/redoc`
- Pydantic 2 request validation
- HTTP 202 responses for queued training
- Structured 400, 401, 404, 415, and 422 errors

All application routes use `/api/v1`.

### Endpoint groups

#### Health and monitoring

- `GET /health`
- `GET /monitoring/overview`

#### Dataset operations

- `POST /datasets/upload`
- `GET /datasets`
- `GET /datasets/{id}/profile`
- `GET /datasets/{id}/quality`
- `GET /datasets/{id}/preview`

#### Project and job operations

- `POST /projects`
- `GET /projects`
- `POST /projects/{id}/train`
- `GET /jobs/{id}`

#### Experiment operations

- `GET /experiments`
- `GET /experiments/{id}`

#### Model operations

- `GET /models`
- `GET /models/{id}`
- `GET /models/{id}/card`
- `POST /models/{id}/promote`
- `POST /models/{id}/predict`
- `POST /models/{id}/evaluate`
- `GET /models/{id}/explain`
- `POST /models/{id}/monitor`

### Request validation

`ProjectCreate` validates project name length, task type, target column, feature list length, and random seed. It additionally performs route-level checks for:

- Existing dataset
- Nonblank project name
- Unique features
- Existing target column
- Target not reused as a feature
- Known feature columns

`PredictionRequest` limits rows to 1–10,000 and accepts arbitrary feature dictionaries. Required model features are then checked explicitly.

`MonitorRequest` limits the p-value threshold to an open interval between zero and one.

### Inference

The prediction route:

1. Verifies the model exists.
2. Loads model metadata.
3. Builds a pandas DataFrame from submitted rows.
4. Rejects missing required features.
5. Keeps only the feature columns from model metadata.
6. Loads the fitted joblib pipeline.
7. Runs `predict`.
8. Calculates the maximum class probability when `predict_proba` is available.
9. Returns predictions, confidence, count, model ID, and latency.

Batch requests accept up to 10,000 rows. Extra fields are ignored.

### Error handling

- Unsupported dataset type: HTTP 415
- Invalid file/data upload: HTTP 400
- Unknown registry resource: HTTP 404
- Invalid project/request schema: HTTP 422
- Invalid authentication: HTTP 401
- Prediction failure: HTTP 400 with a controlled detail message

### CORS

CORS allows all origins but disallows credentials and only allows GET and POST methods. This is suitable for local access but not a complete production security policy.

---

## 13. CI/CD Pipeline

### Implemented CI

The GitHub Actions workflow runs on:

- Pushes to `main` or `master`
- Pull requests

The Ubuntu runner:

1. Checks out the repository.
2. Installs Python 3.11.
3. Restores the pip cache.
4. Installs requirements.
5. Installs the project in editable mode.
6. Runs `ruff check .`.
7. Runs `pytest`.
8. Builds `mlforge-ci` with Docker.

### Make targets

The `Makefile` provides:

- `install`
- `api`
- `ui`
- `test`
- `lint`
- `format`
- `docker-up`
- `docker-down`
- `sample`

### Pipeline gaps

The current pipeline does not provide:

- Automated model retraining
- Model quality thresholds
- Data validation gates
- DVC reproduction
- MLflow run promotion
- Container registry publishing
- Image signing or vulnerability scanning
- CD to a remote server
- Approval environments
- Canary or blue-green deployment
- Rollback automation
- Test coverage reports

The Docker build proves buildability but does not publish or deploy an image.

### Recommended pipeline

A production pipeline would normally add:

1. Data/schema checks and DVC pull.
2. Unit and integration tests.
3. Training on a CI or dedicated runner.
4. Minimum metric and regression-threshold validation.
5. Artifact and model-card generation.
6. MLflow run registration.
7. Security and dependency scanning.
8. Container build and SBOM generation.
9. Staging deployment.
10. Smoke and shadow inference tests.
11. Manual or policy-driven promotion.
12. Production deployment and rollback.

---

## 14. Deployment

### Local development

Run the API:

```bash
uvicorn mlforge.api.main:app --reload --host 127.0.0.1 --port 8000
```

Run the frontend in a separate terminal:

```bash
streamlit run frontend/app.py
```

Optionally run the local MLflow UI:

```bash
mlflow ui --backend-store-uri ./mlruns --host 127.0.0.1 --port 5000
```

### Docker deployment

Create `.env`, then run:

```bash
docker compose up --build -d
```

The local endpoints are:

| Service | URL |
|---|---|
| Streamlit | `http://localhost:8501` |
| FastAPI docs | `http://127.0.0.1:8000/docs` |
| MLflow | `http://127.0.0.1:5000` |

### Linux server deployment

A recommended baseline is a single Linux VM with Docker Compose:

1. Install Docker Engine and the Compose plugin.
2. Clone the repository.
3. Create a protected `.env`.
4. Set a strong `API_KEY`.
5. Configure firewall rules.
6. Run Docker Compose.
7. Put Streamlit behind an HTTPS reverse proxy.
8. Keep API and MLflow ports private.
9. Back up Docker volumes and test restoration.
10. Monitor disk utilization.

The README includes a Caddy example that demonstrates one shared Basic Authentication gate. It is not a substitute for per-user identity or authorization.

### Deployment topology

```text
Internet
   |
HTTPS reverse proxy
   |
Streamlit :8501
   |
FastAPI :8000
   |
SQLite + filesystem storage

MLflow :5000
   |
SQLite + artifact volume
```

### Deployment caveats

- The app is suitable for a trusted local or small-VPS environment.
- The API key is a shared bearer secret, not role-based authentication.
- Streamlit is a single-workspace UI and has no tenant model.
- No TLS is configured inside the application.
- Docker volumes require backup and restore procedures.
- No horizontal scaling, queue isolation, or load balancer is included.

---

## 15. Monitoring and Observability

### Data drift monitoring

The monitoring endpoint compares model features against a saved reference sample.

For numeric features:

- Two-sample Kolmogorov-Smirnov test

For categorical features:

- Chi-square test on category counts

The default p-value threshold is 0.05. Results contain:

- Feature name
- Test method
- P-value
- Drift decision
- Reference row count
- Current row count

Insufficient data returns a method of `insufficient_data` with no drift verdict.

### Monitoring interpretation

Drift is a review signal. It does not prove that:

- Model performance has decreased
- A feature is harmful
- Retraining is required
- The production model should be replaced

The system does not automatically retrain or promote a model.

### Concept drift

Concept drift is not directly measured because the current system does not maintain a performance-monitoring loop based on actual outcomes. Concept drift requires ground-truth labels arriving after predictions.

Future monitoring should match predictions to later labels and calculate:

- Accuracy
- Precision and recall
- F1 and AUC
- Calibration error
- Per-segment performance
- Label delay

### Operational observability

The application logs:

- API errors
- Prediction failures
- MLflow tracking failures
- Training exceptions
- Job state changes

Docker health checks verify API and MLflow responsiveness. The monitoring overview reports dataset, experiment, model, and job counts.

### Observability gaps

The current system lacks:

- Centralized structured logs
- Metrics such as request rate, latency percentiles, and error rate
- Distributed tracing
- Prediction audit records
- Prometheus/OpenTelemetry integration
- Alert routing
- Drift result history
- Outcome-based concept-drift monitoring
- Dashboard access control

---

## 16. Security

### Authentication

An optional shared API key protects all application routes except the health probe. The frontend sends `X-API-Key` when `API_KEY` is configured.

Invalid or missing keys produce HTTP 401.

This design is suitable for a trusted local environment. It is not per-user authentication or role-based authorization.

### Authorization

The project does not implement:

- Users or roles
- Tenant isolation
- Fine-grained endpoint permissions
- Model ownership
- Approval workflow roles
- Audit identity

Before multi-user deployment, add an identity provider or identity-aware reverse proxy and enforce authorization in the backend.

### Secrets management

`.env` is expected to contain local secrets and is excluded by `.gitignore`. The API key and environment settings should not be committed.

Docker Compose loads `.env` for API and frontend containers. MLflow credentials, if introduced for a remote server, must use the platform secret manager or injected environment variables.

### Input validation

FastAPI/Pydantic validates project and prediction schemas. Routes additionally validate dataset existence, feature names, target names, API resources, and file types.

Other protections include:

- 100 MB default upload limit
- UUID-based upload filenames
- Unique column-name checks
- SHA-256 dataset checksums
- Model path boundary validation
- 10,000-row prediction limit
- CORS restrictions on methods

The model loader verifies that a resolved artifact path is under `settings.models_dir` before loading with joblib.

### Unsafe data considerations

Joblib deserializes Python objects. Artifacts must be loaded only from trusted storage produced by MLForge. The system also warns against exposing model paths or uploaded data to untrusted users.

### Additional security needs

Production deployment should add HTTPS, encrypted storage, network segmentation, secret rotation, secure artifact storage, artifact signing, immutable audit logs, retention/deletion controls, file malware scanning, rate limits, and dependency/container vulnerability scanning.

---

## 17. Testing

### Test suite

The repository contains four focused test modules.

#### Loader tests

`test_loader.py` verifies:

- CSV loading produces the expected shape and column names.
- Unsupported file extensions are rejected.

#### Profiling tests

`test_profiling.py` verifies:

- Dataset dimensions
- Missing-value counts and percentages
- Constant-column detection
- Missing-column detection
- Quality-report failure for high-risk issues

#### Metric tests

`test_metrics.py` verifies:

- Classification metrics and a known confusion matrix
- Regression MAE/RMSE/R² output
- Basic numeric ranges

#### API tests

`test_api.py` verifies:

- Health endpoint availability
- HTTP 404 for an unknown dataset profile

### Test commands

```bash
pytest
ruff check .
ruff format .
```

### CI tests

GitHub Actions runs Ruff and pytest on Python 3.11 and performs a Docker build.

### Testing gaps

The current suite would benefit from:

- Training end-to-end tests
- Candidate-selection tests
- Data leak regression tests
- Stratification/small-sample tests
- Model-card and artifact tests
- Promotion behavior tests
- Batch prediction limits
- API-key tests
- Invalid upload tests
- MLflow-unavailable tests
- Drift test coverage
- Test database isolation
- Coverage thresholds
- Frontend Streamlit AppTest checks
- Docker Compose health tests

The sample-data tests should remain deterministic and avoid relying on external services or GPU infrastructure.

---

## 18. Results and Discussion

### Implemented results

The repository demonstrates a complete local ML lifecycle:

- A synthetic dataset can be generated in one command.
- Data can be profiled and validated.
- Analysts can explicitly select a supervised task.
- Baseline and candidate models can be compared.
- The selected pipeline can be evaluated on a holdout partition.
- MLflow can record runs and artifacts.
- A model card and reference sample can be persisted.
- The model can be served through FastAPI.
- Basic drift can be reviewed through the UI.
- Docker Compose can run the application stack.

### Bundled benchmark

The bundled synthetic sample is illustrative rather than a claim of production performance.

On the example classification run:

- Validation weighted F1 identified random forest over the baseline and logistic regression.
- Random forest test accuracy was 63.75%.
- Test weighted F1 was 63.51%.
- Test macro F1 was 61.33%.
- The model balanced true positives and true negatives poorly enough that the result should not be used directly for consequential churn decisions.

The result confirms that the end-to-end implementation works and gives an honest baseline for synthetic data. It should not be extrapolated to real customer behavior.

### Performance characteristics

- Training runs in-process using CPU.
- Random forests use `n_jobs=-1`.
- Dataset previews are bounded to 500 rows.
- Prediction batch size is limited to 10,000 rows.
- Model inference pipelines are cached with `lru_cache` up to 32 model pipelines.
- Reference samples are bounded to 2,000 rows.

These choices support a local workbench but not arbitrary scale.

### Discussion

The strongest architectural decisions are:

- Pipeline-contained preprocessing
- Separate validation and test partitions
- Explicit target and feature selection
- Nonblocking MLflow tracking
- Immutable checksum records
- Manual model promotion
- Separation of frontend and ML/API logic
- Clear limitations in model cards and UI

The project still has no independent worker queue. Long training work runs as an in-process FastAPI background task, so a server restart or worker limit can affect training reliability.

### Known limitations

1. SQLite is not suitable for horizontal multi-user scaling.
2. The file system is not a distributed artifact store.
3. Random splits leak temporal or grouped data if applied indiscriminately.
4. Class weights and weighted metrics do not replace fairness review.
5. ROC-AUC and probability calibration are absent.
6. Cross-validation is absent.
7. Ground-truth outcomes are not used for concept drift.
8. No automated retraining policy exists.
9. The API key is not enterprise identity.
10. MLflow and artifact volume failures may need operator recovery.

---

## 19. Future Enhancements

### Data engineering

- Schema contracts and data contracts
- Great Expectations, Pydantic, or a comparable validation engine
- Dataset lineage and semantic column profiling
- Group and temporal data splits
- Incremental ingestion
- Data encryption and retention policies
- Object storage and managed databases
- DVC remotes and automated reproduction

### Model development

- Configurable hyperparameter search
- Cross-validation
- Optuna integration
- Additional classical models
- Probability calibration
- Cost-sensitive classification
- Group-aware and temporal evaluation
- Fairness and subgroup metrics
- Calibration and discrimination curves
- ROC-AUC and PR-AUC
- Confidence intervals

### Experiment management

- MLflow model registry stages
- Required metric thresholds
- Run tags and dataset lineage
- Experiment comparison UI
- Artifact signing
- Automated approval rules
- Immutable audit records

### Infrastructure

- PostgreSQL metadata backend
- Object storage for datasets and models
- Redis or a managed queue
- Celery or an orchestration system
- Kubernetes
- Helm charts
- Cloud Run, ECS, AKS, or an equivalent service
- Autoscaling workers and API replicas
- Load testing and capacity planning

### CI/CD and delivery

- Container registry publishing
- SBOM and vulnerability scanning
- Signed container images
- Automated staging deployment
- Canary and shadow serving
- Quality-gate promotion
- Rollback automation
- Deployment approvals
- Data/model drift release workflows

### Monitoring

- Prometheus/OpenTelemetry metrics
- Centralized structured logs
- Prediction latency percentiles
- Prediction audit trails
- Evidently or a comparable monitoring framework
- Ground-truth ingestion
- Concept-drift metrics
- Alerting and runbooks
- Per-segment and subgroup drift

### Security and governance

- OIDC/SSO authentication
- Role-based access control
- Tenant isolation
- Secrets managers
- TLS
- Model approval workflow
- Bias and impact assessment
- Data minimization and retention
- Dependency scanning
- Rate limiting

### Automated retraining

Any retraining loop should require:

1. Drift and data-quality review.
2. Sufficient fresh, validated, and labeled data.
3. Leakage-safe temporal/group splitting.
4. Champion/challenger evaluation.
5. Minimum metric thresholds.
6. Subgroup and fairness checks.
7. Human or policy approval.
8. Staged deployment and rollback.

Drift alone should not trigger production replacement.

---

## 20. Conclusion

MLForge demonstrates an end-to-end MLOps foundation for tabular supervised learning. It combines data profiling, quality checks, explicit project configuration, leakage-conscious pipelines, baseline/candidate comparison, holdout evaluation, experiment tracking, local model registration, API inference, drift review, containerization, testing, and CI.

The project’s most important contribution is not a particular algorithm; it is the integration of operational safeguards around classical ML. Validation-based candidate selection, held-out test evaluation, dataset checksum recording, fitted preprocessing inside pipelines, model cards, manual promotion, and MLflow integration create a clearer and more reproducible development path than a notebook-only workflow.

The sample implementation is complete enough to be run locally or in Docker Compose and can serve as a teaching, portfolio, or internal prototype platform. It should not yet be considered production-ready for regulated or consequential decisions. Those uses require stronger identity, authorization, data governance, artifact controls, monitoring, fairness evaluation, worker isolation, managed infrastructure, and operational approval processes.

The modular structure makes the project extensible. Future work can replace SQLite and the local filesystem, add secure distributed infrastructure, implement automated retraining gates, expand metrics and monitoring, and support additional ML problem classes without changing the central lifecycle principles.

---

## 21. References and Appendices

### Project references

- Project README: `README.md`
- Architecture document: `docs/architecture.md`
- Docker configuration: `Dockerfile`, `docker-compose.yml`
- DVC pipeline: `dvc.yaml`
- Training parameters: `params.yaml`, `configs/training.yaml`
- Monitoring parameters: `configs/monitoring.yaml`
- CI workflow: `.github/workflows/ci.yml`
- Sample evaluation: `reports/example_evaluation.json`
- Example model card: `reports/example_model_card.json`

### Primary technologies

- [Python](https://www.python.org/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Streamlit](https://docs.streamlit.io/)
- [pandas](https://pandas.pydata.org/docs/)
- [scikit-learn](https://scikit-learn.org/stable/)
- [SciPy](https://docs.scipy.org/doc/scipy/)
- [MLflow](https://mlflow.org/docs/latest/index.html)
- [DVC](https://dvc.org/doc)
- [Docker](https://docs.docker.com/)
- [Docker Compose](https://docs.docker.com/compose/)
- [GitHub Actions](https://docs.github.com/actions)
- [Pydantic](https://docs.pydantic.dev/)
- [Pytest](https://docs.pytest.org/)

### Research and engineering references

- Model cards and transparent model documentation
- Weighted and macro/micro classification metric definitions
- Holdout, validation, and cross-validation methodology
- Random versus stratified train/test splitting
- Train-validation-test leakage prevention
- Median and most-frequent imputation
- Standard scaling and one-hot encoding
- Kolmogorov-Smirnov and chi-square two-sample distribution tests
- Permutation feature importance
- Data drift versus concept drift

### Appendix A: Environment configuration

```dotenv
APP_ENV=local
STORAGE_DIR=./storage
DATABASE_PATH=./storage/mlforge.db
MAX_UPLOAD_MB=100
RANDOM_SEED=42
API_KEY=
MLFLOW_TRACKING_URI=file:./mlruns
MLFLOW_EXPERIMENT_NAME=MLForge Experiments
API_BASE_URL=http://127.0.0.1:8000
```

### Appendix B: Training configuration

```yaml
random_seed: 42
training:
  validation_fraction_of_train_validation: 0.25
  test_fraction: 0.20
  minimum_rows: 30
  random_forest_estimators: 250
```

### Appendix C: DVC profiling stage

```yaml
stages:
  profile_sample:
    cmd: python -m mlforge.cli profile --input data/raw/sample_churn.csv --output reports/sample_profile.json
    deps:
      - data/raw/sample_churn.csv
      - mlforge/cli.py
      - mlforge/data/loader.py
      - mlforge/data/profiling.py
    outs:
      - reports/sample_profile.json
```

### Appendix D: Example Docker deployment

```bash
docker compose up --build -d
docker compose ps
docker compose logs -f api frontend mlflow
```

Stop containers while preserving volumes:

```bash
docker compose down
```

Stop containers and delete volumes:

```bash
docker compose down -v
```

### Appendix E: Example prediction request

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/models/<MODEL_ID>/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "rows": [{
      "customer_age": 35,
      "monthly_spend": 740,
      "tenure_months": 18,
      "support_tickets_90d": 1,
      "contract_type": "annual",
      "internet_service": "fiber",
      "city_tier": "tier_1"
    }]
  }'
```