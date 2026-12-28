import pickle
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data import CATEGORICAL, NUMERIC, SEED


def build_pipeline(regressor=None):
    preprocessing = ColumnTransformer([
        ("numbers", SimpleImputer(strategy="median"), NUMERIC),
        ("categories", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ], sparse_threshold=0)
    if regressor is None:
        regressor = RandomForestRegressor(
            n_estimators=100, min_samples_leaf=8, random_state=SEED
        )
    return Pipeline([("preprocessing", preprocessing), ("model", regressor)])


def metrics(actual, predicted):
    return {
        "mae": mean_absolute_error(actual, predicted),
        "rmse": root_mean_squared_error(actual, predicted),
        "r2": r2_score(actual, predicted),
    }


def save_model(pipeline, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as file:
        pickle.dump(pipeline, file)


def load_model(path):
    with Path(path).open("rb") as file:
        return pickle.load(file)
