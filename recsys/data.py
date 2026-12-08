import pandas as pd

DATA_DIR = "data"

def load_split(name):
    return pd.read_parquet(f"{DATA_DIR}/{name}.parquet")

def load_recipes():
    return pd.read_parquet(f"{DATA_DIR}/recipes_clean.parquet")
