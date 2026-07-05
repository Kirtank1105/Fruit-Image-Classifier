from pathlib import Path
import argparse
import json
import joblib
import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "train" / "train"
TEST_DIR = BASE_DIR / "test" / "test"
MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)
MODEL_PATH = MODEL_DIR / "fruit_classifier.joblib"
CLASS_PATH = MODEL_DIR / "class_names.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_IMAGES_PER_CLASS = 10


def load_dataset(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    features = []
    labels = []

    for class_dir in sorted(dataset_dir.iterdir()):
        if not class_dir.is_dir():
            continue

        print(f"Loading {class_dir.name}...")
        image_paths = [
            path for path in class_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        image_paths = image_paths[:MAX_IMAGES_PER_CLASS]

        for image_path in image_paths:
            image = Image.open(image_path).convert("RGB")
            image = ImageOps.exif_transpose(image)
            image = image.resize((16, 16))
            flattened = np.array(image, dtype=np.float32).reshape(-1) / 255.0
            features.append(flattened)
            labels.append(class_dir.name)

    return np.array(features), np.array(labels)


def train_model(max_iter: int = 2000) -> None:
    X_train, y_train = load_dataset(TRAIN_DIR)
    X_test, y_test = load_dataset(TEST_DIR)

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                SGDClassifier(
                    loss="log_loss",
                    max_iter=max_iter,
                    tol=1e-3,
                    alpha=1e-4,
                    class_weight="balanced",
                ),
            ),
        ]
    )

    model.fit(X_train, y_train)
    accuracy = model.score(X_test, y_test)

    class_names = list(model.named_steps["classifier"].classes_)
    joblib.dump(model, MODEL_PATH)
    CLASS_PATH.write_text(json.dumps(class_names), encoding="utf-8")

    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved class names to {CLASS_PATH}")
    print(f"Test accuracy: {accuracy:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a fruit image classifier")
    parser.add_argument("--max-iter", type=int, default=2000, help="Maximum number of training iterations")
    args = parser.parse_args()
    train_model(max_iter=args.max_iter)
