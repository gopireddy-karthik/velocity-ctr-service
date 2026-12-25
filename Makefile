.PHONY: help install train serve benchmark test clean data analysis

help:
	@echo "Velocity CTR Service"
	@echo ""
	@echo "Available commands:"
	@echo "  make install    - Install dependencies"
	@echo "  make data DATA=path/to/Avazu_x4.zip - Build the sample database"
	@echo "  make analysis   - Run the SQL queries"
	@echo "  make train      - Train the CTR model"
	@echo "  make serve      - Run the FastAPI server"
	@echo "  make benchmark  - Run the benchmark suite"
	@echo "  make test       - Run the test suite"
	@echo "  make clean      - Clean up generated files"

install:
	pip install -r requirements.txt

install-dev:
	pip install -r requirements.txt -r requirements-dev.txt

data:
	python prepare_data.py $(DATA)

analysis:
	python analysis.py

train:
	python train.py

serve:
	uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1

benchmark:
	python benchmark.py

test:
	pytest -q

clean:
	rm -rf __pycache__ .pytest_cache .mypy_cache *.pyc ctr_model.pkl
