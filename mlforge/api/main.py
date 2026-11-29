from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from mlforge.api.routes import router
from mlforge.core.logging import configure_logging
from mlforge.services.store import init_db

configure_logging()


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="MLForge API",
    description=(
        "Tabular data profiling, model training, Optuna hyperparameter "
        "optimization, evaluation, registry, and inference API."
    ),
    version="0.2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "PATCH"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")
