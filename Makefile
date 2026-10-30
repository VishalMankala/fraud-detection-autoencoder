.PHONY: install test lint train demo serve monitor docker-up clean

install:          ## CPU PyTorch + package + dev/tracking extras
	pip install torch --index-url https://download.pytorch.org/whl/cpu
	pip install -e ".[dev,tracking]"

lint:
	ruff check src tests

test:
	pytest

train:            ## Real dataset (downloads ~150 MB on first run)
	fraud train

demo:             ## Synthetic data, offline, ~1 minute
	fraud train --synthetic --n-boot 200

serve:
	fraud serve

score:            ## Score the example transaction against a running API
	curl -s -X POST localhost:8000/score -H 'Content-Type: application/json' -d @examples/transaction.json | python -m json.tool

mlflow:
	mlflow ui --backend-store-uri sqlite:///mlflow.db

docker-up:
	docker compose up -d --build api mlflow

clean:
	rm -rf artifacts mlruns mlflow.db .pytest_cache
