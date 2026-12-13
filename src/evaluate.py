import argparse
import json
import os
from pathlib import Path

import joblib
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

from data_prep import load_data, split_data


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


def setting(name):
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Brak {name} w konfiguracji.")
    return value


def evaluate_model(model, X_test, y_test):
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, digits=4)
    return accuracy, report


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-accuracy", type=float, default=0.9)
    parser.add_argument("--metrics-path", default="metrics.json")
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = ROOT / setting("DATA_PATH")
    model_path = ROOT / setting("MODEL_PATH")
    test_size = float(setting("TEST_SIZE"))
    seed = int(setting("RANDOM_SEED"))

    data = load_data(data_path)
    _, X_test, _, y_test = split_data(data, test_size, seed)
    model = joblib.load(model_path)
    accuracy, report = evaluate_model(model, X_test, y_test)

    metrics_path = ROOT / args.metrics_path
    metrics = {
        "accuracy": round(accuracy, 4),
        "min_accuracy": args.min_accuracy,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Accuracy: {accuracy:.4f}", flush=True)
    print(report, flush=True)
    print(f"Metryki zapisano w: {metrics_path}", flush=True)

    if accuracy < args.min_accuracy:
        raise SystemExit(
            f"Accuracy {accuracy:.4f} jest niższe od progu {args.min_accuracy:.4f}."
        )
    return accuracy


if __name__ == "__main__":
    main()
