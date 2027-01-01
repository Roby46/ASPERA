import numpy as np
import pandas as pd
from tsfresh.feature_extraction import extract_features, MinimalFCParameters

SETTINGS = MinimalFCParameters()


def extract_tsfresh_features(series: np.ndarray, feature_prefix: str = "value"):

    ts = np.asarray(series, dtype=float)

    df = pd.DataFrame({
        "id": "series",
        "time": np.arange(len(ts)),
        "value": ts
    })

    features = extract_features(
        df,
        column_id="id",
        column_sort="time",
        column_value="value",
        default_fc_parameters=SETTINGS,
        n_jobs=0
    )

    feature_names = list(features.columns)
    feature_values = features.iloc[0].tolist()

    cleaned_values = [
        np.nan if (v is None or (isinstance(v, float) and pd.isna(v))) else v
        for v in feature_values
    ]

    return {
        "feature_names": feature_names,
        "features": cleaned_values
    }