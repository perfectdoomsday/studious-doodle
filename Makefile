.PHONY: install api ui test lint format docker-up docker-down sample

install:
	python -m pip install --upgrade pip
	python -m pip install -r requirements.txt
	python -m pip install -e .

api:
	uvicorn mlforge.api.main:app --reload --host 127.0.0.1 --port 8000

ui:
	streamlit run frontend/app.py

test:
	pytest

lint:
	ruff check .

format:
	ruff format .

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

sample:
	python scripts/generate_sample_data.py
