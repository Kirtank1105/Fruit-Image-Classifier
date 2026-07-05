# Fruit Image Classifier

A FastAPI app that classifies uploaded fruit images using a trained scikit-learn model.

## Setup

```powershell
uv venv --python 3.12 .venv
uv pip install -r requirements.txt --python .venv\Scripts\python.exe
```

Or, after activating the virtual environment:

```powershell
pip install -r requirements.txt
```

## Run The App

```powershell
.\.venv\Scripts\activate
uvicorn app:app --reload
```

Open:

```text
http://127.0.0.1:8000
```

## Train The Model

Place the image dataset in these folders:

```text
train\train
test\test
```

Then run:

```powershell
.\.venv\Scripts\activate
python train_model.py
```

The training script saves:

```text
models\fruit_classifier.joblib
models\class_names.json
```

## Notes

The raw `train/` and `test/` image datasets are ignored by Git because they are large. The current trained model artifacts in `models/` are included so the app can run without retraining first.
