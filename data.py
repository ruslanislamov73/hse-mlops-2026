import os
from contextlib import closing

import boto3
import pandas as pd
from sklearn.model_selection import train_test_split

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
        Key=os.getenv("S3_KEY", "prepared/train.csv"),
    )
    with closing(response["Body"]) as stream:
        return pd.read_csv(stream)


def split_data(df):
    # У одного объявления может быть несколько снимков. Оставляем последний.
    latest = df.sort_values("snapshot_date").drop_duplicates("listing_id", keep="last")
    latest = latest.loc[latest.price > 0].sort_values("listing_id")
    return train_test_split(latest[FEATURES], latest.price, test_size=0.2, random_state=SEED)
