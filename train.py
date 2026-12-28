import os
from pathlib import Path

from data import read_s3, split_data, xy
from model import build_pipeline, metrics, save_model


def main():
    train, validation, test = split_data(read_s3())
    pipeline = build_pipeline()
    pipeline.fit(*xy(train))
    print(f"Train: {len(train)}, validation: {len(validation)}, test: {len(test)}")

    folder = Path(os.getenv("MODEL_DIR", "artifacts"))
    folder.mkdir(parents=True, exist_ok=True)
    for name, part, filename in [
        ("June", validation, "baseline.csv"),
        ("September", test, "new_sample.csv"),
    ]:
        features, actual = xy(part)
        predictions = pipeline.predict(features)
        print(name, metrics(actual, predictions))
        results = actual.to_frame("actual").assign(prediction=predictions)
        results[["prediction"]].round(2).to_csv(folder / filename, index=False)
        if name == "September":
            results.to_csv(folder / "predictions.csv", index=False)

    save_model(pipeline, folder / "model.pkl")
    print(f"Saved model and predictions to {folder}")


if __name__ == "__main__":
    main()
