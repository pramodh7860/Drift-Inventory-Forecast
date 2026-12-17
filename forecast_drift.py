"""Core library for "Drift-Aware Inventory Forecast: A Hive Study".

Provides: data loading (M5 or synthetic), the quantile forecasting model,
the stock-out / holding cost, and the error signal used by the drift detector.
"""
import os
import time

import numpy as np
import pandas as pd

# ---- cost model: judge by stock-out cost, not error ------------------------
C_OVER = 1.0                      # holding cost per unsold unit
C_UNDER = 4.0                     # stock-out cost per missed unit
ALPHA = C_UNDER / (C_UNDER + C_OVER)   # optimal quantile = 0.8
SCALE_FREE = True                 # scale-free features (robust to level shifts)

FEATURES = ["lag_7", "lag_14", "lag_28", "roll7", "roll28", "cv28", "dow", "month", "price"]


def cost(y, f):
    """Asymmetric newsvendor cost per item: under-stock costs C_UNDER, over-stock C_OVER."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return C_UNDER * np.maximum(y - f, 0.0) + C_OVER * np.maximum(f - y, 0.0)


def norm_err(y, f):
    """Daily normalised absolute error, the input signal of the Page-Hinkley detector."""
    y, f = np.asarray(y, float), np.asarray(f, float)
    return float(np.abs(y - f).sum() / max(y.sum(), 1.0))


# ---- model -----------------------------------------------------------------
class Model:
    """Quantile regressor. Predicts the ALPHA-quantile of demand (the stock level)."""

    def __init__(self, reg, price_ref, scale_free):
        self.reg, self.price_ref, self.scale_free = reg, price_ref, scale_free

    def _x(self, fr):
        X = fr[FEATURES].copy()
        scale = fr["roll28"].values + 1.0
        if self.scale_free:
            for c in ("lag_7", "lag_14", "lag_28", "roll7", "roll28"):
                X[c] = fr[c].values / scale
            X["price"] = fr["price"].values / self.price_ref[fr["item_id"].values]
        return X.values.astype(float), scale

    def predict(self, fr):
        X, scale = self._x(fr)
        p = self.reg.predict(X)
        return p * scale if self.scale_free else p


def _make_regressor(alpha):
    try:
        import lightgbm as lgb
        return lgb.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=120,
                                 learning_rate=0.06, num_leaves=15, min_child_samples=20,
                                 subsample=0.8, subsample_freq=1, colsample_bytree=0.9,
                                 verbose=-1, n_jobs=2)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(loss="quantile", quantile=alpha, max_iter=120,
                                             learning_rate=0.06, max_leaf_nodes=15,
                                             min_samples_leaf=20, random_state=0)


def fit(frame):
    """Train on a feature frame. Returns (model, seconds)."""
    t0 = time.time()
    n_items = int(frame["item_id"].max()) + 1
    price_ref = frame.groupby("item_id")["price"].mean().reindex(range(n_items)).fillna(1.0).values
    price_ref = np.where(price_ref <= 0, 1.0, price_ref)
    m = Model(None, price_ref, SCALE_FREE)
    X, scale = m._x(frame)
    y = frame["sales"].values.astype(float)
    y = y / scale if SCALE_FREE else y
    reg = _make_regressor(ALPHA)
    reg.fit(X, y)
    m.reg = reg
    return m, time.time() - t0


# ---- data ------------------------------------------------------------------
def synthetic(n_items=60, days=3000, seed=0):
    """Item-major long frame (item_id, d, sales, price) with weekly + yearly seasonality."""
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    level = rng.gamma(2.0, 2.0, n_items) + 0.5
    wk = rng.uniform(0.2, 0.6, n_items)[:, None] * np.sin(2 * np.pi * (t[None, :] + rng.integers(0, 7, n_items)[:, None]) / 7)
    yr = rng.uniform(0.1, 0.3, n_items)[:, None] * np.sin(2 * np.pi * t[None, :] / 365 + rng.uniform(0, 6, n_items)[:, None])
    lam = np.clip(level[:, None] * (1 + wk + yr), 0.05, None)
    sales = rng.poisson(lam).astype(float)
    price = (rng.uniform(1, 10, n_items)[:, None] * (1 + 0.03 * rng.standard_normal((n_items, days)).cumsum(1) / 10)).clip(0.5)
    return pd.DataFrame({"item_id": np.repeat(np.arange(n_items), days),
                         "d": np.tile(t, n_items),
                         "sales": sales.ravel(), "price": price.ravel()})


def load_m5(m5_dir, store="CA_1", n_items=60, seed=0):
    """Real M5 data for one store. Needs sales_train_evaluation.csv (or _validation),
    calendar.csv and sell_prices.csv in m5_dir. Returns the same layout as synthetic()."""
    sp = next((os.path.join(m5_dir, f) for f in ("sales_train_evaluation.csv", "sales_train_validation.csv")
               if os.path.exists(os.path.join(m5_dir, f))), None)
    if sp is None:
        raise FileNotFoundError(f"No sales_train_*.csv found in {m5_dir}")
    sales = pd.read_csv(sp)
    sales = sales[sales.store_id == store]
    if sales.empty:
        raise ValueError(f"store {store} not found")
    dcols = [c for c in sales.columns if c.startswith("d_")]
    dcols.sort(key=lambda c: int(c[2:]))
    # pick items among the 300 best sellers (fast-moving items, as in a real replenishment study)
    top = sales.assign(tot=sales[dcols].sum(axis=1)).nlargest(300, "tot")
    top = top.sample(n=min(n_items, len(top)), random_state=seed).sort_values("item_id")
    cal = pd.read_csv(os.path.join(m5_dir, "calendar.csv"), usecols=["d", "wm_yr_wk"])
    cal["dn"] = cal["d"].str[2:].astype(int)
    cal = cal.sort_values("dn")
    cal = cal[cal.d.isin(dcols)]
    pr = pd.read_csv(os.path.join(m5_dir, "sell_prices.csv"))
    pr = pr[(pr.store_id == store) & pr.item_id.isin(top.item_id)]
    wk = cal["wm_yr_wk"].values
    mat, pmat = top[dcols].values.astype(float), np.zeros((len(top), len(dcols)))
    for i, it in enumerate(top.item_id.values):
        s = pr[pr.item_id == it].set_index("wm_yr_wk")["sell_price"]
        p = pd.Series(wk).map(s)
        p = p.ffill()
        pmat[i] = p.values
    n, T = mat.shape
    return pd.DataFrame({"item_id": np.repeat(np.arange(n), T), "d": np.tile(np.arange(T), n),
                         "sales": mat.ravel(), "price": pmat.ravel()})
