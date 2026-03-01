.PHONY: setup download train serve-api serve-ui test evaluate lint clean setup-deeprare serve-deeprare

setup:
	python -m venv venv && source venv/bin/activate && pip install -r requirements.txt

download:
	chmod +x data/download.sh && ./data/download.sh

train:
	python training/train_all.py --data-dir data/ --output-dir checkpoints/ --device cuda

train-cpu:
	python training/train_all.py --data-dir data/ --output-dir checkpoints/ --device cpu

serve-api:
	uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

serve-ui:
	streamlit run ui/app.py --server.port 8501

test:
	pytest tests/ -v

evaluate:
	python evaluation/run_rarebench_eval.py --checkpoint-dir checkpoints/
	python evaluation/coverage_gap_experiment.py --checkpoint-dir checkpoints/
	python evaluation/re_validation.py --checkpoint-dir checkpoints/
	python evaluation/progressive_degradation.py --checkpoint-dir checkpoints/

evaluate-ablation:
	python evaluation/ablation_study.py --checkpoint-dir checkpoints/

lint:
	ruff check activeraredx/ api/ cli/ training/ evaluation/ tests/
	black --check activeraredx/ api/ cli/ training/ evaluation/ tests/

format:
	ruff check --fix activeraredx/ api/ cli/ training/ evaluation/ tests/
	black activeraredx/ api/ cli/ training/ evaluation/ tests/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf build/ dist/ *.egg-info/

setup-deeprare:
	@echo "Cloning DeepRare repo..."
	test -d DeepRare || git clone https://github.com/MAGIC-AI4Med/DeepRare.git
	@echo "Downloading DeepRare database (this may take a while)..."
	huggingface-cli download Angelakeke/DeepRare --repo-type=dataset --local-dir ./DeepRare/database

serve-deeprare:
	cd deeprare_sidecar && uvicorn app:app --host 0.0.0.0 --port 8090 --reload

analyze:
	python -m cli.main analyze --hpo HP:0001382,HP:0000974,HP:0001519 --confidence 0.90
