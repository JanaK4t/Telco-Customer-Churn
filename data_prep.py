import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(filepath: str) -> pd.DataFrame:
    return pd.read_csv(filepath)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

# TotalCharges: imputar con MonthlyCharges (clientes nuevos)
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    ).fillna(data["MonthlyCharges"])

    if "Churn" in data.columns:
        data["Churn"] = (
            data["Churn"].astype(str).str.strip().str.lower()
            .map({"yes": 1, "no": 0})
            .astype(int)
        )

    data = data.drop_duplicates().reset_index(drop=True)
    if "customerID" in data.columns:
          data = data.drop(columns=["customerID"])
    return data


def ingenieria_req(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    if "customerID" in data.columns:
        data = data.drop(columns=["customerID"])

    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    ).fillna(data["MonthlyCharges"])

    tenure_safe = data["tenure"].replace(0, np.nan)
    avg_hist = (data["TotalCharges"] / tenure_safe).fillna(data["MonthlyCharges"])
    avg_hist = avg_hist.clip(lower=1.0)

    data["charge_diff_hist"] = data["MonthlyCharges"] - avg_hist
    data["charge_ratio_hist"] = np.log1p(data["MonthlyCharges"] / avg_hist)

    servicios_add = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    cols_presentes = [c for c in servicios_add if c in data.columns]
    data["num_servicios_add"] = (
        data[cols_presentes].eq("Yes").sum(axis=1).astype(int)
        if cols_presentes else 0
    )

    if {"Contract", "PaymentMethod"}.issubset(data.columns):
        data["high_risk_payment_contract"] = (
            (data["Contract"] == "Month-to-month")
            & (data["PaymentMethod"] == "Electronic check")
        ).astype(int)

    if {"InternetService", "TechSupport"}.issubset(data.columns):
        data["fiber_no_support"] = (
            (data["InternetService"] == "Fiber optic")
            & (data["TechSupport"] == "No")
        ).astype(int)

    if {"tenure", "Contract"}.issubset(data.columns):
        data["new_and_monthly"] = (
            (data["tenure"] <= 6)
            & (data["Contract"] == "Month-to-month")
        ).astype(int)

    assert data["charge_ratio_hist"].notna().all()
    assert data["num_servicios_add"].between(0, 6).all()

    return data


def encode_target(y: pd.Series) -> pd.Series:
    """Convierte Churn a {0,1}."""
    return (
        y.astype(str).str.strip().str.lower()
        .map({"yes": 1, "no": 0})
        .astype(int)
    )


def prepare_datasets(
    df: pd.DataFrame,
    target_col: str = "Churn",
    test_size: float = 0.2,
    random_state: int = 42,
    encode: bool = False,
    drop_first: bool = True,
):
   
    X = df.drop(columns=[target_col])

    y_raw = df[target_col]
    if y_raw.dtype == object or str(y_raw.dtype) in ("category", "string"):
        y = y_raw.map({"Yes": 1, "No": 0, 1: 1, 0: 0}).astype(int)
    else:
        y = y_raw.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y,
    )

    if encode:
        X_train = pd.get_dummies(X_train, drop_first=drop_first, dtype=int)
        X_test = pd.get_dummies(X_test, drop_first=drop_first, dtype=int)
        X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    return X_train, X_test, y_train, y_test


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary",
                                  sparse_output=False), cat_cols),
        ],
        remainder="drop",
    )