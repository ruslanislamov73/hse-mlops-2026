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
from data import read_s3, split_data
from model import build_pipeline, load_model, save_model


@pytest.fixture
def sample():
    row = json.loads(Path("request.json").read_text())
    frame = pd.DataFrame([dict(row, beds=i, listing_id=i, price=50 + 10*i)
                          for i in range(10)])
    frame["snapshot_date"] = "2026-03-21"
    frame.loc[0, "beds"] = np.nan
    return frame


@pytest.fixture
def fitted(sample):
    pipeline = build_pipeline(DecisionTreeRegressor(random_state=42))
    train, test, prices, _ = split_data(sample)
    pipeline.fit(train, prices)
    return pipeline, test


def test_s3(sample, monkeypatch):
    monkeypatch.setenv("S3_BUCKET", "demo")
    monkeypatch.setenv("S3_KEY", "tiny.csv")
    with patch("data.boto3.client") as client:
        get = client.return_value.get_object
        get.return_value = {"Body": BytesIO(sample.to_csv(index=False).encode())}
        frame = read_s3()
        get.assert_called_once_with(Bucket="demo", Key="tiny.csv")
    pd.testing.assert_frame_equal(frame, sample)
    train, test, _, _ = split_data(frame)
    assert (len(train), len(test)) == (8, 2)
    assert not {"price", "listing_id", "snapshot_date"}.intersection(train.columns)
    assert train.index.intersection(test.index).empty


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
