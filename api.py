import os
import pickle
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)
    accommodates: int = Field(gt=0)
    bathrooms: float | None = Field(default=None, ge=0)
    bedrooms: int | None = Field(default=None, ge=0)
    beds: int | None = Field(default=None, ge=0)
    minimum_nights: int | None = Field(default=None, gt=0)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    neighbourhood_cleansed: str = Field(min_length=1)
    property_type: str = Field(min_length=1)
    room_type: str = Field(min_length=1)


@asynccontextmanager
async def lifespan(app):
    path = Path(os.getenv("MODEL_DIR", "artifacts")) / "model.pkl"
    with path.open("rb") as file:
        app.state.pipeline = pickle.load(file)
    yield


app = FastAPI(title="London nightly price", lifespan=lifespan)


@app.post("/predict")
def predict(listing: Listing):
    row = pd.DataFrame([listing.model_dump()])
    price = app.state.pipeline.predict(row)[0]
    return {"prediction": round(float(price), 2)}
