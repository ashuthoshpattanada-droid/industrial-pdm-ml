"""Shared feature definitions and physics feature engineering for AI4I 2020."""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET_COL = "Machine failure"
DROP_COLS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]

RAW_CATEGORICAL_FEATURES = ["Type"]
RAW_NUMERIC_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
RAW_FEATURES = RAW_CATEGORICAL_FEATURES + RAW_NUMERIC_FEATURES

DERIVED_NUMERIC_FEATURES = [
    "temp_diff",
    "power_W",
    "wear_x_torque",
]

ALL_NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + DERIVED_NUMERIC_FEATURES
ALL_CATEGORICAL_FEATURES = RAW_CATEGORICAL_FEATURES


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add domain-informed physics features without mutating the input DataFrame."""
    out = df.copy()
    out["temp_diff"] = out["Process temperature [K]"] - out["Air temperature [K]"]
    out["power_W"] = (
        out["Torque [Nm]"] * out["Rotational speed [rpm]"] * (2 * np.pi / 60)
    )
    out["wear_x_torque"] = out["Tool wear [min]"] * out["Torque [Nm]"]
    return out
