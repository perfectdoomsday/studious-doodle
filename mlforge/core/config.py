from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    app_env: str = os.getenv("APP_ENV", "local")
    storage_dir: Path = Path(os.getenv("STORAGE_DIR", "./storage")).resolve()
    database_path: Path = Path(os.getenv("DATABASE_PATH", "./storage/mlforge.db")).resolve()
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "100"))
    random_seed: int = int(os.getenv("RANDOM_SEED", "42"))
    api_key: str = os.getenv("API_KEY", "")
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    mlflow_experiment_name: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "MLForge Experiments")

    @property
    def datasets_dir(self) -> Path:
        return self.storage_dir / "datasets"

    @property
    def models_dir(self) -> Path:
        return self.storage_dir / "models"

    @property
    def reports_dir(self) -> Path:
        return self.storage_dir / "reports"

    def ensure_directories(self) -> None:
        for path in (
            self.storage_dir,
            self.datasets_dir,
            self.models_dir,
            self.reports_dir,
            self.database_path.parent,
        ):
            path.mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
