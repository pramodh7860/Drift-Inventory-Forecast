"""Prepare a reproducible M5 sample for the Hive inventory study."""

import argparse
import os
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--m5-dir", default="./m5")
    parser.add_argument("--store", default="CA_1")
    parser.add_argument("--out", default="data/m5_long.tsv")
    parser.add_argument("--max-items", type=int, default=50)
    parser.add_argument("--top-pool", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sales_path = os.path.join(args.m5_dir, "sales_train_evaluation.csv")
    if not os.path.exists(sales_path):
        sales_path = os.path.join(args.m5_dir, "sales_train_validation.csv")

    if not os.path.exists(sales_path):
        raise FileNotFoundError("M5 sales CSV not found.")

    print("Reading sales data...", flush=True)
    sales = pd.read_csv(sales_path)
    sales = sales[sales["store_id"] == args.store].copy()

    if sales.empty:
        raise ValueError(f"Store {args.store} was not found.")

    dcols = sorted(
        [c for c in sales.columns if c.startswith("d_")],
        key=lambda c: int(c[2:])
    )

    # Select fast-moving items, then sample reproducibly.
    sales["total_sales"] = sales[dcols].sum(axis=1)
    candidates = sales.nlargest(args.top_pool, "total_sales")
    selected = candidates.sample(
        n=min(args.max_items, len(candidates)),
        random_state=args.seed
    ).sort_values("item_id").reset_index(drop=True)

    print(f"Selected {len(selected)} items from top {len(candidates)}.", flush=True)

    # Actual M5 calendar.
    cal = pd.read_csv(os.path.join(args.m5_dir, "calendar.csv"))
    cal = cal[cal["d"].isin(dcols)].copy()
    cal["d_idx"] = cal["d"].str[2:].astype(int) - 1
    cal = cal.sort_values("d_idx").reset_index(drop=True)

    if len(cal) != len(dcols):
        raise ValueError("Calendar and sales day columns do not match.")

    # Weekly selling prices for selected items only.
    prices = pd.read_csv(os.path.join(args.m5_dir, "sell_prices.csv"))
    prices = prices[
        (prices["store_id"] == args.store)
        & prices["item_id"].isin(selected["item_id"])
    ].copy()

    price_lookup = {
        item: group.set_index("wm_yr_wk")["sell_price"].sort_index()
        for item, group in prices.groupby("item_id")
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # Write one item at a time to keep memory usage low.
    first = True
    total_rows = 0

    output_columns = [
        "item_id", "store_id", "d_idx", "date", "wm_yr_wk",
        "weekday", "wday", "month", "year", "sales", "sell_price",
        "event_name_1", "event_type_1", "event_name_2",
        "event_type_2", "snap_CA", "snap_TX", "snap_WI"
    ]

    for i, row in selected.iterrows():
        item = row["item_id"]

        item_prices = price_lookup.get(item)
        if item_prices is None:
            weekly_price = pd.Series(np.nan, index=cal.index)
        else:
            weekly_price = cal["wm_yr_wk"].map(item_prices)

        # Forward-fill only from an earlier known price.
        weekly_price = weekly_price.ffill()

        output = cal[
            [
                "d_idx", "date", "wm_yr_wk", "weekday", "wday",
                "month", "year", "event_name_1", "event_type_1",
                "event_name_2", "event_type_2",
                "snap_CA", "snap_TX", "snap_WI"
            ]
        ].copy()

        output.insert(0, "store_id", args.store)
        output.insert(0, "item_id", item)
        output["sales"] = row[dcols].to_numpy(dtype=np.int32)
        output["sell_price"] = weekly_price.to_numpy()

        output = output[output_columns]

        output.to_csv(
            args.out,
            sep="\t",
            index=False,
            header=first,
            mode="w" if first else "a",
            na_rep="\\N"
        )

        first = False
        total_rows += len(output)

        if (i + 1) % 10 == 0:
            print(f"Processed {i + 1}/{len(selected)} items.", flush=True)

    print("\nPreparation completed.")
    print("Store:", args.store)
    print("Selected items:", len(selected))
    print("Daily rows:", total_rows)
    print("Output:", args.out)


if __name__ == "__main__":
    main()
