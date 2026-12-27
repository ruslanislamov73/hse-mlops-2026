import os
from pathlib import Path

from data import read_s3, split_data
from model import build_pipeline, metrics, save_model


def main():
    X_train, X_test, y_train, y_test = split_data(read_s3())
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    print(f"Train: {len(X_train)}, test: {len(X_test)}")
    print(metrics(y_test, predictions))

    folder = Path(os.getenv("MODEL_DIR", "artifacts"))
    save_model(pipeline, folder / "model.pkl")
    results = y_test.to_frame("actual").assign(prediction=predictions)
    results.to_csv(folder / "predictions.csv", index=False)
    print(f"Saved model and predictions to {folder}")


if __name__ == "__main__":
    main()
