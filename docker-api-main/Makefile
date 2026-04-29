PYTHON = python
RAW_DATA = data/raw/titanic.csv
CLEAN_DATA = data/processed/clean.csv
X_FEATURES = features/X.csv
Y_TARGET = features/y.csv
MODEL = models/random_forest_model.pkl
PREDICTIONS = results/predictions.csv
EVAL = results/evaluation.txt

setup:
	$(PYTHON) -m pip install -r requirements.txt

download-data:
	$(PYTHON) scripts/download_data.py

preprocess: $(RAW_DATA)
	$(PYTHON) scripts/preprocess.py

features: $(CLEAN_DATA)
	$(PYTHON) scripts/feature_engineering.py

train: $(X_FEATURES) $(Y_TARGET)
	$(PYTHON) scripts/train.py

predict: $(MODEL) $(X_FEATURES)
	$(PYTHON) scripts/predict.py

evaluate: $(PREDICTIONS) $(Y_TARGET)
	$(PYTHON) scripts/evaluate.py

all: setup download-data preprocess features train predict evaluate


clean:
	rm -rf data/processed/* features/* models/* results/*
