
"""Compare five forecasting models on the prepared Walmart M5 dataset.

Dataset: 50 products from CA_1
Training: Days 35-1690
Testing: Days 1691-1940 (last 250 days)

Uses the existing project's feature engineering and inventory cost.
Does not modify the original forecasting or drift-detection files.
"""

import os
import time
import argparse

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from live_demo import build_frame, FIRST
import forecast_drift as fd

from lightgbm import LGBMRegressor

from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


FEATURES = fd.FEATURES
QUANTILE = 0.8


def pinball_loss(y, pred, q=QUANTILE):
    """Calculate quantile prediction loss."""
    error = y - pred
    return np.mean(np.maximum(q * error, (q - 1) * error))


def prepare_features(train, test):
    """Apply consistent scale-free transformations."""

    n_items = int(
        max(train["item_id"].max(), test["item_id"].max())
    ) + 1

    price_ref = (
        train.groupby("item_id")["price"]
        .mean()
        .reindex(range(n_items))
        .fillna(1.0)
        .values
    )

    price_ref = np.where(price_ref <= 0, 1.0, price_ref)

    def transform(frame):
        X = frame[FEATURES].copy()
        scale = frame["roll28"].values + 1.0

        for col in [
            "lag_7",
            "lag_14",
            "lag_28",
            "roll7",
            "roll28",
        ]:
            X[col] = frame[col].values / scale

        X["price"] = (
            frame["price"].values
            / price_ref[frame["item_id"].values]
        )

        return X.values.astype(float), scale

    X_train, train_scale = transform(train)
    X_test, test_scale = transform(test)

    y_train = (
        train["sales"].values.astype(float) / train_scale
    )

    y_test = test["sales"].values.astype(float)

    return X_train, X_test, y_train, y_test, test_scale


def load_prepared_data(args):
    """Load the existing prepared M5 TSV instead of large raw CSVs."""

    data_path = os.path.join("data", "m5_long.tsv")

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Prepared dataset not found: {data_path}"
        )

    print("Loading prepared M5 dataset...", flush=True)

    long = pd.read_csv(
        data_path,
        sep="\t",
        usecols=[
            "item_id",
            "store_id",
            "d_idx",
            "sales",
            "sell_price",
        ],
        na_values=["\\N"],
    )

    long = long[long["store_id"] == args.store].copy()

    if long.empty:
        raise ValueError(
            f"Store {args.store} was not found in prepared data."
        )

    long = long.sort_values(
        ["item_id", "d_idx"]
    ).reset_index(drop=True)

    item_count = long["item_id"].nunique()

    if item_count != args.n_items:
        raise ValueError(
            f"Expected {args.n_items} products, "
            f"but found {item_count}."
        )

    day_counts = long.groupby("item_id")["d_idx"].nunique()

    if day_counts.nunique() != 1:
        raise ValueError(
            "Products do not have equal numbers of observations."
        )

    if long.duplicated(["item_id", "d_idx"]).any():
        raise ValueError(
            "Duplicate product/day records found."
        )

    total_days = int(day_counts.iloc[0])

    # Check that every product has the same chronological day sequence.
    expected_days = np.arange(total_days)

    for item, group in long.groupby("item_id", sort=True):
        actual_days = group["d_idx"].to_numpy()

        if not np.array_equal(actual_days, expected_days):
            raise ValueError(
                f"Missing or incorrectly ordered days for {item}."
            )

    n = item_count

    hist = (
        long["sales"]
        .to_numpy(dtype=float)
        .reshape(n, total_days)
    )

    price = (
        long["sell_price"]
        .fillna(0)
        .to_numpy(dtype=float)
        .reshape(n, total_days)
    )

    print(
        f"Loaded {n} products and {total_days} days.",
        flush=True,
    )

    return hist, price


def main():

    parser = argparse.ArgumentParser(
        description="Compare forecasting models on M5 data."
    )

    parser.add_argument("--m5-dir", default="./m5")
    parser.add_argument("--store", default="CA_1")
    parser.add_argument("--n-items", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-days", type=int, default=250)

    args = parser.parse_args()

    # ---------------------------------------------------------
    # 1. Load prepared data
    # ---------------------------------------------------------

    hist, price = load_prepared_data(args)

    total_days = hist.shape[1]

    split_day = total_days - args.test_days

    if split_day <= FIRST:
        raise ValueError(
            "Not enough historical days for this split."
        )

    train_days = range(FIRST, split_day)
    test_days = range(split_day, total_days)

    print("\n===== EXPERIMENT CONFIGURATION =====")
    print(f"Store: {args.store}")
    print(f"Products: {hist.shape[0]}")
    print(f"Total days: {total_days}")
    print(f"Training days: {FIRST} to {split_day - 1}")
    print(f"Testing days: {split_day} to {total_days - 1}")

    # ---------------------------------------------------------
    # 2. Generate features using existing project function
    # ---------------------------------------------------------

    print("\nGenerating forecasting features...", flush=True)

    train = build_frame(hist, price, train_days)
    test = build_frame(hist, price, test_days)

    print(f"Training records: {len(train):,}")
    print(f"Testing records: {len(test):,}")

    (
        X_train,
        X_test,
        y_train,
        y_test,
        test_scale,
    ) = prepare_features(train, test)

    # ---------------------------------------------------------
    # 3. Define forecasting models
    # ---------------------------------------------------------

    models = {

        "LightGBM": LGBMRegressor(
            objective="quantile",
            alpha=QUANTILE,
            n_estimators=120,
            learning_rate=0.06,
            num_leaves=15,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.9,
            verbose=-1,
            n_jobs=2,
        ),

        "HistGradientBoosting": HistGradientBoostingRegressor(
            loss="quantile",
            quantile=QUANTILE,
            max_iter=120,
            learning_rate=0.06,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            random_state=42,
        ),

        "GradientBoosting": GradientBoostingRegressor(
            loss="quantile",
            alpha=QUANTILE,
            n_estimators=120,
            learning_rate=0.06,
            max_depth=3,
            random_state=42,
        ),

        "RandomForest": RandomForestRegressor(
            n_estimators=120,
            min_samples_leaf=2,
            max_features=0.9,
            n_jobs=-1,
            random_state=42,
        ),

        "LinearRegression": LinearRegression(),

    }

    # ---------------------------------------------------------
    # 4. Train and evaluate models
    # ---------------------------------------------------------

    results = []

    for name, model in models.items():

        print(f"\nTraining {name}...", flush=True)

        start = time.time()

        model.fit(X_train, y_train)

        train_seconds = time.time() - start

        pred_start = time.time()

        pred = model.predict(X_test) * test_scale

        prediction_seconds = time.time() - pred_start

        pred = np.maximum(pred, 0)

        mae = mean_absolute_error(y_test, pred)

        rmse = np.sqrt(
            mean_squared_error(y_test, pred)
        )

        pinball = pinball_loss(y_test, pred)

        inventory_cost = np.mean(
            fd.cost(y_test, pred)
        )

        results.append({
            "Model": name,
            "MAE": mae,
            "RMSE": rmse,
            "Pinball_Loss": pinball,
            "Inventory_Cost": inventory_cost,
            "Training_Time_sec": train_seconds,
            "Prediction_Time_sec": prediction_seconds,
        })

        print(
            f"MAE={mae:.4f} | "
            f"RMSE={rmse:.4f} | "
            f"Pinball={pinball:.4f} | "
            f"Inventory Cost={inventory_cost:.4f} | "
            f"Training={train_seconds:.2f}s",
            flush=True,
        )

    # ---------------------------------------------------------
    # 5. Save comparison results
    # ---------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "Inventory_Cost"
    )

    os.makedirs("results", exist_ok=True)
    os.makedirs("results/figures", exist_ok=True)

    csv_path = "results/model_comparison.csv"

    results_df.to_csv(csv_path, index=False)

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.to_string(index=False))

    # ---------------------------------------------------------
    # 6. Generate comparison charts
    # ---------------------------------------------------------

    metrics = [
        (
            "MAE",
            "Mean Absolute Error",
            "mae",
        ),
        (
            "RMSE",
            "Root Mean Squared Error",
            "rmse",
        ),
        (
            "Inventory_Cost",
            "Average Inventory Cost",
            "cost",
        ),
        (
            "Training_Time_sec",
            "Training Time (seconds)",
            "training_time",
        ),
    ]

    for column, label, filename in metrics:

        plt.figure(figsize=(9, 5))

        plt.bar(
            results_df["Model"],
            results_df[column],
        )

        plt.title(f"Model Comparison - {label}")
        plt.ylabel(label)

        plt.xticks(
            rotation=20,
            ha="right",
        )

        plt.tight_layout()

        plt.savefig(
            f"results/figures/model_{filename}.png",
            dpi=200,
        )

        plt.close()

    print("\nComparison completed successfully.")
    print(f"CSV results: {csv_path}")
    print("Charts: results/figures/")


if __name__ == "__main__":
    main()
