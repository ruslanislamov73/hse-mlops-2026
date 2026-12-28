import os
from contextlib import closing

import boto3
import pandas as pd
import numpy as np

NUMERIC = ["accommodates", "bathrooms", "bedrooms", "beds", "minimum_nights",
           "latitude", "longitude"]
CATEGORICAL = ["neighbourhood_cleansed", "property_type", "room_type"]
FEATURES = NUMERIC + CATEGORICAL
SEED = 42


def read_s3():
    client = boto3.client(
        "s3", region_name="ru-central1",
        endpoint_url=os.getenv("S3_ENDPOINT_URL", "https://storage.yandexcloud.net"),
    )
    response = client.get_object(
        Bucket=os.getenv("S3_BUCKET", "mlops26-course-bucket"),
        Key=os.getenv("S3_KEY", "prepared/listings.csv"),
    )
    with closing(response["Body"]) as stream:
        return pd.read_csv(stream)


def split_data(df):
    """Каждое объявление попадает только в месяц первого появления."""
    frame = df.drop_duplicates().copy()
    if frame[["listing_id", "snapshot_date"]].isna().any().any():
        raise ValueError("Нужны listing_id и snapshot_date для каждой строки")
    if not (np.isfinite(frame.price) & (frame.price > 0)).all():
        raise ValueError("Проверьте значения price")

    frame["month"] = pd.to_datetime(frame.snapshot_date).dt.strftime("%Y-%m")
    months = ["2026-03", "2026-06", "2026-09"]
    if set(frame.month) != set(months):
        raise ValueError("Ожидаются март, июнь и сентябрь 2026 из prepared/listings.csv")
    if frame.duplicated(["month", "listing_id"]).any():
        raise ValueError("Разные строки одного listing_id в одном месяце")

    first_month = frame.groupby("listing_id").month.transform("min")
    new = frame.loc[frame.month == first_month].set_index("listing_id")
    parts = [new.loc[new.month == month] for month in months]
    if any(part.empty for part in parts):
        raise ValueError("В каждом месяце нужны новые объявления")
    return parts


def xy(part):
    return part[FEATURES], part["price"]
