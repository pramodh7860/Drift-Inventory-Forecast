-- Exploratory analytics on the cleaned M5 dataset.
USE m5;

-- 1. Weekly sales volume by store.
SELECT
    store_id,
    FLOOR(d_idx / 7) AS week,
    SUM(sales) AS units
FROM sales_clean
GROUP BY store_id, FLOOR(d_idx / 7)
ORDER BY store_id, week;

-- 2. Compare demand variability between early and late periods.
-- Early period: d_idx < 1000.
-- Late period: d_idx >= 1741.
SELECT
    store_id,
    item_id,

    STDDEV_POP(
        CASE WHEN d_idx < 1000 THEN sales END
    ) /
    (AVG(CASE WHEN d_idx < 1000 THEN sales END) + 1.0)
        AS cv_early,

    STDDEV_POP(
        CASE WHEN d_idx >= 1741 THEN sales END
    ) /
    (AVG(CASE WHEN d_idx >= 1741 THEN sales END) + 1.0)
        AS cv_late

FROM sales_clean
GROUP BY store_id, item_id
ORDER BY cv_late DESC
LIMIT 20;
