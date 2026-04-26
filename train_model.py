import os
import pickle

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def _validate_and_get_target(df: pd.DataFrame) -> str:
    """Validate expected target column and return its name."""
    target_col = "placement_status"
    if target_col not in df.columns:
        raise ValueError(f"Required target column '{target_col}' not found in dataset.")
    return target_col


def _drop_unnecessary_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Drop non-feature columns such as identifiers if present."""
    drop_candidates = ["student_id"]
    dropped = [col for col in drop_candidates if col in df.columns]
    if dropped:
        df = df.drop(columns=dropped)
    return df, dropped


def _detect_leakage_columns(columns: list[str], target_col: str) -> list[str]:
    """Detect columns that may directly leak target information."""
    leakage_keywords = [
        "salary",
        "package",
        "ctc",
        "final_result",
        "placement_result",
        "selected",
        "hired",
        "offer",
    ]
    leakage_cols: list[str] = []
    for col in columns:
        lowered = col.lower()
        if col == target_col:
            continue
        if any(keyword in lowered for keyword in leakage_keywords):
            leakage_cols.append(col)
    return leakage_cols


def _get_fill_values(
    X_train: pd.DataFrame,
) -> tuple[list[str], list[str], dict[str, float], dict[str, str]]:
    """Build train-only imputation statistics."""
    numeric_cols = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(exclude=["number"]).columns.tolist()

    numeric_fill_values: dict[str, float] = {}
    for col in numeric_cols:
        numeric_fill_values[col] = float(X_train[col].mean())

    categorical_fill_values: dict[str, str] = {}
    for col in categorical_cols:
        mode_value = X_train[col].mode(dropna=True)
        categorical_fill_values[col] = str(mode_value.iloc[0]) if not mode_value.empty else "Unknown"

    return numeric_cols, categorical_cols, numeric_fill_values, categorical_fill_values


def _apply_missing_value_fill(
    X: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    numeric_fill_values: dict[str, float],
    categorical_fill_values: dict[str, str],
) -> pd.DataFrame:
    """Apply imputation to a feature frame using precomputed values."""
    X = X.copy()
    for col in numeric_cols:
        X[col] = X[col].fillna(numeric_fill_values[col])
    for col in categorical_cols:
        X[col] = X[col].fillna(categorical_fill_values[col]).astype(str)
    return X


def _encode_categorical_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    categorical_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, LabelEncoder]]:
    """Encode categorical features with train-fitted label encoders."""
    X_train = X_train.copy()
    X_test = X_test.copy()
    label_encoders: dict[str, LabelEncoder] = {}

    for col in categorical_cols:
        encoder = LabelEncoder()
        X_train[col] = encoder.fit_transform(X_train[col].astype(str))
        class_map = {label: idx for idx, label in enumerate(encoder.classes_)}
        X_test[col] = X_test[col].astype(str).map(class_map).fillna(-1).astype(int)
        label_encoders[col] = encoder

    return X_train, X_test, label_encoders


def _encode_target(
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.Series, pd.Series, LabelEncoder | None]:
    """Encode target labels when they are categorical."""
    if pd.api.types.is_numeric_dtype(y_train):
        return y_train, y_test, None

    target_encoder = LabelEncoder()
    y_train_encoded = pd.Series(
        target_encoder.fit_transform(y_train.astype(str)),
        index=y_train.index,
    )
    class_map = {label: idx for idx, label in enumerate(target_encoder.classes_)}
    y_test_encoded = y_test.astype(str).map(class_map)
    if y_test_encoded.isnull().any():
        unknown_values = y_test[y_test_encoded.isnull()].astype(str).unique().tolist()
        raise ValueError(f"Found unseen target labels in test set: {unknown_values}")

    return y_train_encoded, y_test_encoded.astype(int), target_encoder


def train_and_save_model(
    dataset_path: str = "placement_dataset.csv",
    model_path: str = "model/model.pkl",
) -> None:
    """Train and persist a leakage-resistant placement prediction model."""
    try:
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        df = pd.read_csv(dataset_path)

        if df.empty:
            raise ValueError("Dataset is empty. Please provide a valid CSV file.")

        target_col = _validate_and_get_target(df)
        df, dropped_id_cols = _drop_unnecessary_columns(df)

        leakage_cols = _detect_leakage_columns(df.columns.tolist(), target_col)
        if leakage_cols:
            df = df.drop(columns=leakage_cols)

        X = df.drop(columns=[target_col])
        y = df[target_col]

        print("Feature columns used for training:")
        print(X.columns.tolist())

        if X.empty:
            raise ValueError("No feature columns available after preprocessing.")

        if y.nunique() < 2:
            raise ValueError("Target variable must have at least 2 classes.")

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )

        numeric_cols, categorical_cols, numeric_fill_values, categorical_fill_values = _get_fill_values(X_train)
        X_train = _apply_missing_value_fill(
            X_train,
            numeric_cols,
            categorical_cols,
            numeric_fill_values,
            categorical_fill_values,
        )
        X_test = _apply_missing_value_fill(
            X_test,
            numeric_cols,
            categorical_cols,
            numeric_fill_values,
            categorical_fill_values,
        )

        X_train, X_test, feature_encoders = _encode_categorical_features(
            X_train,
            X_test,
            categorical_cols,
        )
        y_train, y_test, target_encoder = _encode_target(y_train, y_test)

        model = RandomForestClassifier(n_estimators=300, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {accuracy:.4f}")
        if accuracy >= 0.9999:
            print("Warning: near-perfect accuracy detected. Re-check features for leakage.")

        model_dir = os.path.dirname(model_path)
        if model_dir:
            os.makedirs(model_dir, exist_ok=True)

        model_artifacts = {
            "model": model,
            "feature_columns": X.columns.tolist(),
            "numeric_cols": numeric_cols,
            "categorical_cols": categorical_cols,
            "numeric_fill_values": numeric_fill_values,
            "categorical_fill_values": categorical_fill_values,
            "feature_encoders": feature_encoders,
            "target_encoder": target_encoder,
            "target_column": target_col,
            "dropped_id_columns": dropped_id_cols,
            "dropped_leakage_columns": leakage_cols,
        }

        with open(model_path, "wb") as model_file:
            pickle.dump(model_artifacts, model_file)

        print(f"Model saved to {model_path}")

    except Exception as error:
        print(f"Error: {error}")
        raise


if __name__ == "__main__":
    train_and_save_model()
