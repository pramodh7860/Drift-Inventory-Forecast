-- Hive analytics used in the paper: where does demand drift in the real M5 data?
USE m5;

-- Weekly demand level per store (look for level shifts)
SELECT store_id, FLOOR(d_idx / 7) AS week, SUM(sales) AS units
FROM sales_long GROUP BY store_id, FLOOR(d_idx / 7) ORDER BY week;

-- Per-item volatility shift: coefficient of variation, early vs last 200 days
SELECT item_id,
       STDDEV_POP(CASE WHEN d_idx < 1000 THEN sales END) / (AVG(CASE WHEN d_idx < 1000 THEN sales END) + 1) AS cv_early,
       STDDEV_POP(CASE WHEN d_idx >= 1741 THEN sales END) / (AVG(CASE WHEN d_idx >= 1741 THEN sales END) + 1) AS cv_late
FROM sales_long GROUP BY item_id ORDER BY cv_late DESC LIMIT 20;
