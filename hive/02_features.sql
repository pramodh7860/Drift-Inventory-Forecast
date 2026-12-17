-- Feature engineering in Hive.
-- Matches the Python build_frame() feature definitions.
-- Uses the validated, header-filtered source view.

USE m5;

DROP TABLE IF EXISTS features;

CREATE TABLE features
STORED AS PARQUET
AS
SELECT
    item_id,
    store_id,
    d_idx,
    sales,
    sell_price,
    lag_7,
    lag_14,
    lag_28,
    roll7,
    roll28,

    SQRT(GREATEST(sq28 - roll28 * roll28, 0))
        / (roll28 + 1.0) AS cv28,

    d_idx % 7 AS dow,
    CAST(FLOOR(d_idx / 30) AS INT) % 12 AS month

FROM (
    SELECT
        item_id,
        store_id,
        d_idx,
        sales,
        sell_price,

        LAG(sales, 7) OVER (
            PARTITION BY store_id, item_id
            ORDER BY d_idx
        ) AS lag_7,

        LAG(sales, 14) OVER (
            PARTITION BY store_id, item_id
            ORDER BY d_idx
        ) AS lag_14,

        LAG(sales, 28) OVER (
            PARTITION BY store_id, item_id
            ORDER BY d_idx
        ) AS lag_28,

        AVG(sales) OVER (
            PARTITION BY store_id, item_id
            ORDER BY d_idx
            ROWS BETWEEN 13 PRECEDING AND 7 PRECEDING
        ) AS roll7,

        AVG(sales) OVER (
            PARTITION BY store_id, item_id
            ORDER BY d_idx
            ROWS BETWEEN 34 PRECEDING AND 7 PRECEDING
        ) AS roll28,

        AVG(sales * sales) OVER (
            PARTITION BY store_id, item_id
            ORDER BY d_idx
            ROWS BETWEEN 34 PRECEDING AND 7 PRECEDING
        ) AS sq28

    FROM m5.sales_clean
) t

WHERE d_idx >= 35;
