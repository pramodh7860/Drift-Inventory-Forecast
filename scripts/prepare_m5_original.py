"""Step 1 of the Hive pipeline: turn the wide M5 sales file into a long CSV that Hive can load.

    python3 scripts/prepare_m5.py --m5-dir ./m5 --store CA_1 --out data/m5_long.csv

Output columns: item_id,store_id,d_idx,sales,sell_price   (d_idx is 0-based, d_1 -> 0)
Run it for one store (about 5.9 million rows for CA_1) so Hive stays fast on a laptop.
"""
import argparse
import os

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--m5-dir", required=True)
    p.add_argument("--store", default="CA_1")
    p.add_argument("--out", default="data/m5_long.csv")
    p.add_argument("--max-items", type=int, default=0, help="0 = all items of the store")
    a = p.parse_args()

    f = next(os.path.join(a.m5_dir, n) for n in ("sales_train_evaluation.csv", "sales_train_validation.csv")
             if os.path.exists(os.path.join(a.m5_dir, n)))
    sales = pd.read_csv(f)
    sales = sales[sales.store_id == a.store].reset_index(drop=True)
    if a.max_items:
        sales = sales.head(a.max_items)
    dcols = sorted([c for c in sales.columns if c.startswith("d_")], key=lambda c: int(c[2:]))
    cal = pd.read_csv(os.path.join(a.m5_dir, "calendar.csv"), usecols=["d", "wm_yr_wk"])
    wk = cal.set_index("d").loc[dcols, "wm_yr_wk"].values
    pr = pd.read_csv(os.path.join(a.m5_dir, "sell_prices.csv"))
    pr = pr[pr.store_id == a.store]

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    first = True
    for i, row in sales.iterrows():
        it = row["item_id"]
        s = pr[pr.item_id == it].set_index("wm_yr_wk")["sell_price"]
        price = pd.Series(wk).map(s).bfill().ffill().fillna(0.0).values
        df = pd.DataFrame({"item_id": it, "store_id": a.store, "d_idx": np.arange(len(dcols)),
                           "sales": row[dcols].values.astype(int), "sell_price": price})
        df.to_csv(a.out, mode="w" if first else "a", header=False, index=False)
        first = False
        if i % 200 == 0:
            print(f"{i}/{len(sales)} items", flush=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
