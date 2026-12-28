import json
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.tree import DecisionTreeRegressor

from api import app
from data import read_s3, split_data, xy
from model import build_pipeline, load_model, save_model


@pytest.fixture
def sample():
    row = json.loads(Path("request.json").read_text())
    frame = pd.DataFrame([dict(row, beds=i, listing_id=i, price=50 + 10*i)
                          for i in range(10)])
    frame["snapshot_date"] = ["2026-03-21"] * 6 + ["2026-06-19"] * 2 + ["2026-09-17"] * 2
    frame.loc[0, "beds"] = np.nan
    return frame


@pytest.fixture
def fitted(sample):
    pipeline = build_pipeline(DecisionTreeRegressor(random_state=42))
    train, _, test = split_data(sample)
    pipeline.fit(*xy(train))
    return pipeline, xy(test)[0]


def test_s3(sample, monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "demo")
    monkeypatch.setenv("S3_KEY", "tiny.csv")
    with patch("data.boto3.client") as client:
        get = client.return_value.get_object
        get.return_value = {"Body": BytesIO(sample.to_csv(index=False).encode())}
        frame = read_s3()
        get.assert_called_once_with(Bucket="demo", Key="tiny.csv")
    pd.testing.assert_frame_equal(frame, sample)
    train, val, test = split_data(frame)
    assert (len(train), len(val), len(test)) == (6, 2, 2)
    assert not {"price", "listing_id", "snapshot_date", "month"}.intersection(xy(train)[0])


def test_first_appearance(sample):
    repeated = sample.iloc[[1, 6]].assign(snapshot_date="2026-09-17")
    df = pd.concat([repeated, sample, sample.iloc[[0]]], ignore_index=True)
    train, val, test = split_data(df)
    assert set(train.index) == set(range(6))
    assert set(val.index) == {6, 7}
    assert set(test.index) == {8, 9}
    assert train.snapshot_date.max() < val.snapshot_date.min() < test.snapshot_date.min()


def test_conflicting_prices(sample):
    conflict = sample.iloc[[0]].assign(price=999)
    with pytest.raises(ValueError, match="listing_id"):
        split_data(pd.concat([sample, conflict]))


def test_march_only_rejected(sample):
    with pytest.raises(ValueError, match="listings.csv"):
        split_data(sample.iloc[:6])


def test_medians_from_march(fitted, sample):
    pipeline, _ = fitted
    imputer = pipeline["preprocessing"].named_transformers_["numbers"]
    assert imputer.statistics_[list(imputer.feature_names_in_).index("beds")] == sample.iloc[:6].beds.median()


def test_transform(fitted):
    pipeline, test = fitted
    test = test.assign(beds=np.nan, room_type="Unknown")
    matrix = pipeline["preprocessing"].transform(test)
    assert np.isfinite(matrix).all()
    assert pipeline.predict(test).shape == (len(test),)


def test_pickle(fitted, tmp_path):
    pipeline, test = fitted
    path = tmp_path / "model.pkl"
    save_model(pipeline, path)
    restored = load_model(path)
    np.testing.assert_array_equal(pipeline.predict(test), restored.predict(test))


def test_predict(fitted, tmp_path, monkeypatch):
    pipeline, test = fitted
    save_model(pipeline, tmp_path / "model.pkl")
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    row = test.iloc[0].to_dict()
    with TestClient(app) as client:
        response = client.post("/predict", json=row)
        assert response.status_code == 200
        assert response.json() == {"prediction": round(pipeline.predict(test)[0], 2)}
        assert client.post("/predict", json=dict(row, beds=-1)).status_code == 422
