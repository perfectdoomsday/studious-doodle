# Architecture

## Design decision

MLForge is a local-first, single-workspace platform for tabular supervised learning. The Streamlit frontend talks to a FastAPI backend. The backend owns ingestion, profiling, training, model persistence, inference, and monitoring. SQLite stores metadata; uploaded datasets, reports, and trained pipelines live in a persistent storage directory. MLflow records runs and artifacts.

## System diagram

```mermaid
flowchart LR
    U[User] --> UI[Streamlit Workbench]
    UI --> API[FastAPI v1]
    API --> D[Dataset Ingestion & Profiling]
    API --> P[Project / Job Service]
    P --> T[Training & Evaluation]
    D --> FS[(Local Dataset Storage)]
    T --> ML[scikit-learn Pipelines]
    ML --> REG[Local Model Registry]
    T --> MLF[MLflow Tracking]
    API --> DB[(SQLite Metadata)]
    REG --> FS
    API --> INF[Cached Inference]
    API --> MON[Statistical Drift Checks]
    MON --> FS
```

## Data lifecycle

```mermaid
flowchart TD
    A[Upload dataset] --> B[Extension / size checks]
    B --> C[Parse and checksum]
    C --> D[Profile and quality heuristics]
    D --> E[User chooses task, target and features]
    E --> F[Split into train / validation / test]
    F --> G[Fit preprocessing on training rows]
    G --> H[Compare baseline and candidates on validation]
    H --> I[Select best candidate]
    I --> J[Refit on train + validation]
    J --> K[One-time final test evaluation]
    K --> L[Persist pipeline, metrics and model card]
    L --> M[Manual model promotion]
    M --> N[Batch / single-row API inference]
    N --> O[Compare reference/current feature distributions]
```

## Key engineering choices

- **FastAPI** separates application logic and serving from the interface and provides OpenAPI docs.
- **Streamlit** is a lightweight analyst UI; it does not contain ML business logic.
- **scikit-learn Pipeline + ColumnTransformer** keep imputers, scaling, and one-hot encoding inside the fitted estimator, reducing train/inference skew and leakage risk.
- **Validation-based selection** is separate from final holdout testing. The final test split is not used to choose a model.
- **SQLite** is adequate for a single-machine, single-workspace installation and avoids an unnecessary database service. Use a managed relational database before multi-user horizontal scaling.
- **MLflow** stores run parameters, numeric metrics, and model/evaluation artifacts. Local filesystem-backed tracking works for development; Docker Compose starts a tracking server.
- **DVC** is optional for dataset and pipeline versioning. Users initialize a remote appropriate to their data governance and storage requirements.
- **Permutation importance** is used for a dependency-light, model-agnostic first explainability view. It describes predictive reliance, not causality.
- **KS / chi-square drift tests** provide an initial statistical distribution comparison. For production monitoring, calibrate tests, thresholds, and sample sizes to the data-generating process.

## Persistence layout

```text
storage/
  mlforge.db             # datasets, projects, jobs, experiments, model metadata
  datasets/              # immutable uploaded copies (UUID filenames)
  models/<model-id>/
    pipeline.joblib      # locally generated fitted preprocessing + model pipeline
    reference.csv        # bounded feature sample for drift comparison
    metrics.json
    model_card.json
  reports/               # reserved for exported reports
mlruns/                  # local MLflow tracking data when using file backend
```

## Security boundary

This release is designed for a trusted local environment. An optional shared API key protects API endpoints, but the Streamlit UI is not a multi-user identity system. Do not expose the UI publicly without placing it behind an authenticated HTTPS reverse proxy. Keep the API and MLflow ports private. Do not load model artifacts from untrusted users: `joblib` uses Python object serialization and should only load artifacts produced and controlled by this installation.

## Deliberately deferred

Time-series/group-aware splits, NLP, computer vision, recommendation, clustering, anomaly detection, multi-label learning, deep learning, Optuna tuning, Airflow, Evidently, Redis, PostgreSQL, and Kubernetes are not part of this first usable release. They should be added only alongside the data contracts, validation, and operational requirements specific to each workload.
