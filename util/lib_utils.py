import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple, Union
import pandas as pd
from sklearn.model_selection import train_test_split


def train_plot_reg_params(reg_params, X_train_imp, y_train, X_cv_imp, y_cv):
    
    train_mses = []
    cv_mses = []
    models = []

    for reg_param in reg_params:

        # Create and train the model
        model = Ridge(alpha=reg_param)
        model.fit(X_train_imp, y_train)
        models.append(model)

        # Compute the training MSE
        yhat = model.predict(X_train_imp)
        train_mse = mean_squared_error(y_train, yhat) / 2
        train_mses.append(train_mse)

        # Compute the cross-validation MSE
        yhat = model.predict(X_cv_imp)
        cv_mse = mean_squared_error(y_cv, yhat) / 2
        cv_mses.append(cv_mse)

    # Plot the results
    reg_params = [str(x) for x in reg_params]
    plt.plot(reg_params, train_mses, marker='o', c='r', label='training MSEs'); 
    plt.plot(reg_params, cv_mses, marker='o', c='b', label='CV MSEs'); 
    # plt.plot(reg_params, np.repeat(baseline, len(reg_params)), linestyle='--', label='baseline')
    plt.title("lambda vs. train and CV MSEs")
    plt.xlabel("lambda"); 
    plt.ylabel("MSE"); 
    plt.legend()
    plt.show()


def make_train_val_test_splits(
    file_path: Union[str, Path],
    target_column: str,
    val_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Load a CSV or Parquet dataset and return:
    X_train, X_val, X_test, y_train, y_val, y_test
    (defaults to 60% train / 20% val / 20% test).
    """
    if val_size + test_size >= 1.0 or val_size <= 0 or test_size <= 0:
        raise ValueError("val_size and test_size must be positive and sum to less than 1.0.")

    path = Path(file_path)

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() in {".parquet", ".pq"}:
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file format: {path.suffix}")

    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in dataset.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Step 1: Hold out the test set (20% of total)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if stratify else None,
    )

    # Step 2: Split remaining data into train (60% of total) and val (20% of total)
    # Relative validation fraction inside X_temp: val_size / (1 - test_size) -> 0.2 / 0.8 = 0.25
    relative_val_size = val_size / (1.0 - test_size)

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_val_size,
        random_state=random_state,
        stratify=y_temp if stratify else None,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test   


def split_dataframe_train_val_test(
    df: pd.DataFrame,
    target_column: str,
    val_size: float = 0.2,
    test_size: float = 0.2,
    random_state: int = 42,
    stratify: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Split a pre-loaded (and feature-engineered) DataFrame into:
    X_train, X_val, X_test, y_train, y_val, y_test
    (defaults to 60% train / 20% val / 20% test).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected a pandas DataFrame, got {type(df).__name__}.")

    if df.empty:
        raise ValueError("Input DataFrame is empty.")

    if val_size + test_size >= 1.0 or val_size <= 0 or test_size <= 0:
        raise ValueError("val_size and test_size must be positive and sum to less than 1.0.")

    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in DataFrame.")

    X = df.drop(columns=[target_column])
    y = df[target_column]

    # Step 1: Hold out test set (20% of total)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if stratify else None,
    )

    # Step 2: Split remaining 80% into train (60% of total) and val (20% of total)
    relative_val_size = val_size / (1.0 - test_size)

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_val_size,
        random_state=random_state,
        stratify=y_temp if stratify else None,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test