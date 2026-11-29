from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.api_client import API_BASE_URL, request

st.set_page_config(page_title="MLForge | Data Science Workbench", page_icon="🧪", layout="wide")

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.7rem; padding-bottom: 2rem; }
      [data-testid="stMetric"] { background: rgba(120, 120, 120, .06); padding: 14px; border-radius: 12px; }
      .small-muted { color: #858585; font-size: .88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def api(method: str, path: str, **kwargs: Any) -> Any:
    try:
        return request(method, path, **kwargs)
    except Exception as exc:
        st.error(str(exc))
        return None


def get_datasets() -> list[dict[str, Any]]:
    return api("GET", "/datasets") or []


def get_models() -> list[dict[str, Any]]:
    return api("GET", "/models") or []


def pretty_table(data: list[dict[str, Any]]) -> None:
    if data:
        st.dataframe(pd.DataFrame(data), use_container_width=True, hide_index=True)
    else:
        st.info("No records yet.")


def render_tuning_results(metrics: dict[str, Any]) -> None:
    tuning = metrics.get("tuning") or {}
    if not tuning:
        return
    st.subheader("Hyperparameter optimization")
    if not tuning.get("enabled"):
        st.info("Optuna tuning was disabled for this training run.")
        return
    st.caption(f"Optimizer: {tuning.get('sampler', 'Optuna TPE')}")
    completed = [
        item for item in (tuning.get("results") or [])
        if item.get("status") == "completed"
    ]
    if not completed:
        st.info("No Optuna tuning results were recorded.")
        return
    rows = [{
        "Model": item.get("model"),
        "Best CV score": item.get("cv_mean_score"),
        "CV standard deviation": item.get("cv_std_score"),
        "CV folds": item.get("cv_folds"),
        "Completed trials": item.get("n_trials_completed"),
    } for item in completed]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    for item in completed:
        with st.expander(f"{item.get('model')} — best parameters"):
            st.json(item.get("best_params", {}))


st.title("MLForge")
st.caption("An end-to-end workbench for tabular data quality, classical ML, evaluation, model serving, and monitoring.")

with st.sidebar:
    st.subheader("Workspace")
    page = st.radio(
        "Navigate",
        ["Overview", "Dataset Workspace", "EDA Studio", "Model Lab", "Experiments", "Model Registry", "Prediction Playground", "Monitoring"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(f"API: `{API_BASE_URL}`")
    st.caption("Connect")
    st.link_button("GitHub", "https://github.com/perfectdoomsday", width="stretch")
    st.link_button("LinkedIn", "https://www.linkedin.com/in/harsh-kumar-mishra-7938491b4/", width="stretch")
    health = api("GET", "/health")
    if health and health.get("status") == "ok":
        st.success("API connected")
    else:
        st.warning("API unavailable")

if page == "Overview":
    st.header("Workspace overview")
    overview = api("GET", "/monitoring/overview")
    if overview:
        cols = st.columns(5)
        for col, label, value in zip(
            cols,
            ["Datasets", "Experiments", "Models", "Production", "Failed jobs"],
            [overview["datasets"], overview["experiments"], overview["models"], overview["production_models"], overview["jobs"].get("failed", 0)],
        ):
            col.metric(label, value)
        st.subheader("Training job status")
        st.bar_chart(pd.DataFrame({"Status": list(overview["jobs"].keys()), "Jobs": list(overview["jobs"].values())}).set_index("Status"))
        st.subheader("Recent pipeline jobs")
        pretty_table(overview.get("latest_jobs", []))
    st.info("Start by uploading a tabular dataset in Dataset Workspace. The target column is always selected explicitly by you.")

elif page == "Dataset Workspace":
    st.header("Dataset workspace")
    st.write("Upload CSV, Excel, Parquet, or JSON data. Files are stored locally and assigned a SHA-256 checksum.")
    with st.form("upload_form"):
        uploaded = st.file_uploader("Choose dataset", type=["csv", "xlsx", "xls", "parquet", "json"])
        source = st.text_input("Source / origin (optional)")
        license_info = st.text_input("License information (optional; not independently verified)")
        privacy = st.selectbox("Privacy classification", ["unspecified", "public", "internal", "confidential", "restricted"])
        submitted = st.form_submit_button("Upload and profile", type="primary", disabled=uploaded is None)
    if submitted and uploaded is not None:
        with st.spinner("Uploading, parsing, and profiling dataset…"):
            payload = {
                "file": (uploaded.name, uploaded.getvalue(), uploaded.type or "application/octet-stream"),
                "source": (None, source),
                "license_information": (None, license_info),
                "privacy_classification": (None, privacy),
            }
            try:
                import requests
                import os
                headers = {"Accept": "application/json"}
                api_key = os.getenv("API_KEY", "")
                if api_key:
                    headers["X-API-Key"] = api_key
                response = requests.post(f"{API_BASE_URL}/api/v1/datasets/upload", files=payload, headers=headers, timeout=120)
                if not response.ok:
                    raise RuntimeError(response.json().get("detail", response.text))
                result = response.json()
                st.session_state["selected_dataset_id"] = result["dataset_id"]
                st.session_state["dataset_preview"] = pd.DataFrame(api("GET", f"/datasets/{result['dataset_id']}/preview", params={"limit": 500}).get("rows", []))
                st.success(f"Uploaded {result['filename']} — {result['profile']['rows']:,} rows × {result['profile']['columns_count']} columns")
                st.code(f"Dataset ID: {result['dataset_id']}\nSHA-256: {result['sha256']}")
                st.subheader("Profile")
                st.json({key: value for key, value in result["profile"].items() if key != "columns"})
                st.dataframe(pd.DataFrame(result["profile"]["columns"]), use_container_width=True, hide_index=True)
                st.subheader("Data quality report")
                st.metric("Issues found", result["quality"]["issue_count"])
                pretty_table(result["quality"]["issues"])
                st.caption("Automated checks are heuristics. They cannot establish target leakage, representativeness, or fitness for a business decision.")
            except Exception as exc:
                st.error(f"Upload failed: {exc}")
    st.subheader("Stored datasets")
    datasets = get_datasets()
    pretty_table([{key: ds.get(key) for key in ["id", "filename", "rows", "columns_count", "checksum", "created_at"]} for ds in datasets])
    if datasets:
        options = {f"{ds['filename']} · {ds['rows']} rows · {ds['id'][:8]}": ds["id"] for ds in datasets}
        selected = st.selectbox("Inspect stored dataset", options.keys(), key="dataset_inspect_select")
        if st.button("Load preview and profile"):
            dataset_id = options[selected]
            st.session_state["selected_dataset_id"] = dataset_id
            preview = api("GET", f"/datasets/{dataset_id}/preview", params={"limit": 500})
            profile = api("GET", f"/datasets/{dataset_id}/profile")
            quality = api("GET", f"/datasets/{dataset_id}/quality")
            if preview:
                st.dataframe(pd.DataFrame(preview["rows"]), use_container_width=True)
                st.json({"profile": profile, "quality": quality})

elif page == "EDA Studio":
    st.header("Exploratory data analysis")
    datasets = get_datasets()
    if not datasets:
        st.info("Upload a dataset first.")
    else:
        options = {f"{ds['filename']} · {ds['id'][:8]}": ds["id"] for ds in datasets}
        selected = st.selectbox("Dataset", options.keys())
        dataset_id = options[selected]
        preview = api("GET", f"/datasets/{dataset_id}/preview", params={"limit": 500})
        if preview:
            frame = pd.DataFrame(preview["rows"])
            st.caption(f"EDA preview uses up to {len(frame):,} rows. Dataset profiling uses the full uploaded dataset.")
            left, right = st.columns(2)
            columns = frame.columns.tolist()
            with left:
                column = st.selectbox("Analyze a feature", columns)
                if pd.api.types.is_numeric_dtype(frame[column]):
                    fig = px.histogram(frame, x=column, marginal="box", title=f"Distribution of {column}")
                else:
                    counts = frame[column].astype(str).value_counts().head(25).reset_index()
                    counts.columns = [column, "count"]
                    fig = px.bar(counts, x=column, y="count", title=f"Top categories: {column}")
                st.plotly_chart(fig, use_container_width=True)
                st.download_button("Download chart as HTML", fig.to_html(full_html=True).encode(), file_name="mlforge_eda_chart.html", mime="text/html")
            with right:
                numeric = frame.select_dtypes(include="number").columns.tolist()
                if len(numeric) >= 2:
                    xcol = st.selectbox("X feature", numeric, index=0)
                    ycol = st.selectbox("Y feature", numeric, index=1)
                    st.plotly_chart(px.scatter(frame, x=xcol, y=ycol, title=f"{ycol} vs {xcol}"), use_container_width=True)
                else:
                    st.info("At least two numeric features are needed for a scatter plot.")
            numeric_frame = frame.select_dtypes(include="number")
            if numeric_frame.shape[1] >= 2:
                st.subheader("Correlation matrix")
                corr = numeric_frame.corr(numeric_only=True)
                st.plotly_chart(px.imshow(corr, text_auto=True, aspect="auto", title="Pearson correlation"), use_container_width=True)
            st.subheader("Data preview")
            st.dataframe(frame, use_container_width=True)
            st.caption("Correlations and group differences are associations, not evidence of causality.")

elif page == "Model Lab":
    st.header("Model lab")
    st.write("Create a tabular ML project and optionally optimize hyperparameters with Optuna's TPE sampler.")
    datasets = get_datasets()
    if not datasets:
        st.info("Upload a dataset before creating an ML project.")
    else:
        ds_options = {f"{ds['filename']} · {ds['id'][:8]}": ds["id"] for ds in datasets}
        with st.form("project_form"):
            selected_ds_label = st.selectbox("Dataset", ds_options.keys())
            selected_ds_id = ds_options[selected_ds_label]
            preview = api("GET", f"/datasets/{selected_ds_id}/preview", params={"limit": 5})
            columns = preview["columns"] if preview else []
            target = st.selectbox("Target column (required; not inferred)", columns)
            task = st.radio("Problem type", ["classification", "regression"], horizontal=True)
            feature_choices = [column for column in columns if column != target]
            features = st.multiselect("Input features", feature_choices, default=feature_choices)
            project_name = st.text_input("Project name", value="Tabular ML experiment")
            seed = st.number_input("Random seed", min_value=0, max_value=999999, value=42)

            st.divider()
            st.subheader("Hyperparameter optimization")
            tuning_enabled = st.checkbox(
                "Enable Optuna TPE hyperparameter tuning",
                value=False,
                help="Cross-validation runs only on the training partition. The holdout test set is reserved for final evaluation.",
            )
            available_models = (
                ["random_forest", "logistic_regression"]
                if task == "classification"
                else ["random_forest", "ridge"]
            )
            selected_models = st.multiselect(
                "Models to tune",
                options=available_models,
                default=available_models if tuning_enabled else [],
                disabled=not tuning_enabled,
            )
            c1, c2, c3 = st.columns(3)
            with c1:
                n_trials = st.number_input("Optuna trials", 1, 1000, 30, 5, disabled=not tuning_enabled)
            with c2:
                cv_folds = st.number_input("CV folds", 2, 10, 5, disabled=not tuning_enabled)
            with c3:
                timeout_seconds = st.number_input(
                    "Timeout (seconds; 0 = unlimited)", 0, 86400, 0, 60,
                    disabled=not tuning_enabled,
                )
            search_spaces_text = st.text_area(
                "Custom search spaces (JSON, optional)",
                value="{}",
                height=180,
                disabled=not tuning_enabled,
                help='Leave {} to use built-in spaces. Example: {"random_forest":{"n_estimators":{"type":"int","low":100,"high":600}}}',
            )
            st.caption("Parameter types: int, float, categorical. Custom spaces override built-in spaces for the specified model.")
            submitted = st.form_submit_button(
                "Create project and train",
                type="primary",
                disabled=not features or (tuning_enabled and not selected_models),
            )

        if submitted:
            try:
                custom_spaces = json.loads(search_spaces_text or "{}")
                if not isinstance(custom_spaces, dict):
                    raise ValueError("Custom search spaces must be a JSON object.")
                if not tuning_enabled and custom_spaces:
                    raise ValueError("Enable tuning before supplying custom search spaces.")
                tuning_payload = {
                    "enabled": bool(tuning_enabled),
                    "n_trials": int(n_trials),
                    "cv_folds": int(cv_folds),
                    "timeout_seconds": int(timeout_seconds) if timeout_seconds else None,
                    "models": selected_models if tuning_enabled else None,
                    "search_spaces": custom_spaces,
                }
                created = api("POST", "/projects", json={
                    "name": project_name,
                    "dataset_id": selected_ds_id,
                    "task_type": task,
                    "target_column": target,
                    "feature_columns": features,
                    "random_seed": int(seed),
                    "tuning": tuning_payload,
                })
                if created:
                    queued = api("POST", f"/projects/{created['project_id']}/train")
                    if queued:
                        st.info(f"Training job: {queued['job_id']}")
                        message = (
                            "Running Optuna TPE cross-validation and evaluating the selected model…"
                            if tuning_enabled else
                            "Training candidates, selecting on validation, and evaluating the holdout test set…"
                        )
                        with st.spinner(message):
                            final = None
                            for _ in range(180):
                                final = api("GET", f"/jobs/{queued['job_id']}")
                                if not final or final["status"] in {"completed", "failed"}:
                                    break
                                time.sleep(1)
                        if final and final["status"] == "completed":
                            result = final["result"]
                            st.success(f"Training complete. Selected model: {result['selected_model']}")
                            metrics = result.get("metrics", {})
                            render_tuning_results(metrics)
                            st.subheader("Model evaluation and comparison")
                            st.json(metrics)
                            st.code(
                                f"Model ID: {result['model_id']}\n"
                                f"Experiment ID: {result['experiment_id']}\n"
                                f"MLflow run ID: {result.get('mlflow_run_id') or 'Not available'}"
                            )
                        elif final and final["status"] == "failed":
                            st.error(final.get("error", "Training failed"))
                        else:
                            st.warning("Training is still running. Check the Experiments page shortly.")
            except (ValueError, json.JSONDecodeError) as exc:
                st.error(f"Invalid tuning configuration: {exc}")

elif page == "Experiments":
    st.header("Experiment tracking")
    experiments = api("GET", "/experiments") or []
    if experiments:
        rows = []
        for run in experiments:
            metrics = run.get("metrics") or {}
            test = metrics.get("test_metrics", {})
            rows.append({
                "experiment_id": run["id"],
                "status": run["status"],
                "selected_model": metrics.get("selected_model"),
                "test_f1_weighted": test.get("f1_weighted"),
                "test_r2": test.get("r2"),
                "test_mae": test.get("mae"),
                "created_at": run["created_at"],
            })
        pretty_table(rows)
        selected_id = st.selectbox("Inspect experiment", [run["id"] for run in experiments])
        selected_run = next(run for run in experiments if run["id"] == selected_id)
        render_tuning_results(selected_run.get("metrics") or {})
        st.json(selected_run)
    else:
        st.info("No experiments have been run yet.")

elif page == "Model Registry":
    st.header("Model registry")
    models = get_models()
    if not models:
        st.info("Train a model to populate the registry.")
    else:
        pretty_table([{"model_id": model["id"], "name": model["name"], "task": model["task_type"], "status": model["status"], "created_at": model["created_at"]} for model in models])
        options = {f"{model['name']} · {model['status']} · {model['id'][:8]}": model["id"] for model in models}
        selected = st.selectbox("Model details", options.keys())
        model_id = options[selected]
        detail = api("GET", f"/models/{model_id}")
        if detail:
            st.json({key: value for key, value in detail.items() if key not in {"path"}})
            if st.button("Promote to Production", type="primary", help="This is a manual action. It archives the previously promoted model."):
                promoted = api("POST", f"/models/{model_id}/promote")
                if promoted:
                    st.success(promoted["message"])
                    st.rerun()
            card = api("GET", f"/models/{model_id}/card")
            if card:
                with st.expander("Model card"):
                    st.json(card)
                st.download_button("Download model card", json.dumps(card, indent=2).encode(), file_name=f"model_{model_id}_card.json", mime="application/json")

elif page == "Prediction Playground":
    st.header("Prediction playground")
    models = get_models()
    if not models:
        st.info("Train a model first.")
    else:
        options = {f"{model['name']} · {model['status']} · {model['id'][:8]}": model["id"] for model in models}
        selected = st.selectbox("Model", options.keys())
        model_id = options[selected]
        model = api("GET", f"/models/{model_id}")
        metadata = model.get("metadata", {}) if model else {}
        features = metadata.get("features", [])
        mode = st.radio("Input mode", ["Single record (JSON)", "Batch CSV"], horizontal=True)
        if mode == "Single record (JSON)":
            example = {feature: None for feature in features}
            raw = st.text_area("Record JSON", value=json.dumps(example, indent=2), height=230)
            if st.button("Predict", type="primary"):
                try:
                    row = json.loads(raw)
                    result = api("POST", f"/models/{model_id}/predict", json={"rows": [row]})
                    if result:
                        st.success(f"Prediction: {result['predictions'][0]}")
                        if result.get("confidence"):
                            st.metric("Maximum class probability", f"{result['confidence'][0]:.3f}")
                except Exception as exc:
                    st.error(f"Invalid JSON or prediction error: {exc}")
        else:
            batch = st.file_uploader("Upload CSV for batch prediction", type=["csv"])
            if batch and st.button("Run batch inference", type="primary"):
                try:
                    frame = pd.read_csv(batch)
                    result = api("POST", f"/models/{model_id}/predict", json={"rows": frame.to_dict(orient="records")}, timeout=180)
                    if result:
                        frame["prediction"] = result["predictions"]
                        if result.get("confidence") is not None:
                            frame["confidence"] = result["confidence"]
                        st.dataframe(frame, use_container_width=True)
                        st.download_button("Download predictions", frame.to_csv(index=False).encode(), file_name="predictions.csv", mime="text/csv")
                except Exception as exc:
                    st.error(str(exc))

elif page == "Monitoring":
    st.header("Data drift monitoring")
    models = get_models()
    datasets = get_datasets()
    overview = api("GET", "/monitoring/overview")
    if overview:
        st.metric("Registered models", overview["models"])
        st.caption(f"Production models: {overview['production_models']}")
    if models and datasets:
        model_options = {f"{model['name']} · {model['id'][:8]}": model["id"] for model in models}
        data_options = {f"{ds['filename']} · {ds['id'][:8]}": ds["id"] for ds in datasets}
        selected_model = st.selectbox("Reference model", model_options.keys())
        selected_data = st.selectbox("Current dataset to compare", data_options.keys())
        threshold = st.slider("Statistical significance threshold (p-value)", 0.001, 0.20, 0.05, 0.001)
        if st.button("Run drift check", type="primary"):
            result = api("POST", f"/models/{model_options[selected_model]}/monitor", json={"dataset_id": data_options[selected_data], "p_value_threshold": threshold})
            if result:
                if result["drift_detected"]:
                    st.warning(f"Distribution changes detected in {len(result['drifted_features'])} feature(s): {', '.join(result['drifted_features'])}")
                else:
                    st.success("No statistically significant feature drift detected in the compared columns.")
                pretty_table(result["results"])
                st.caption(result["interpretation"])
    else:
        st.info("At least one trained model and one current dataset are needed for a drift comparison; the model stores its own reference feature sample.")
    st.warning("Drift is a review signal, not proof of model failure. The platform does not automatically retrain or replace production models.")
