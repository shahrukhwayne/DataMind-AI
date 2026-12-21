.PHONY: install run-api run-ui test cov lint format clean

install:
	pip install -r requirements/dev.txt

run-api:
	uvicorn app.main:app --app-dir backend --reload --port 8000

run-ui:
	streamlit run frontend/Home.py

test:
	pytest

cov:
	pytest --cov=backend/app --cov-report=term-missing

lint:
	ruff check .
	ruff format --check .

format:
	ruff format .
	ruff check . --fix

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov data/uploads data/*.db
