-- Run: hive -f hive/01_create_tables.sql
CREATE DATABASE IF NOT EXISTS m5;
USE m5;

DROP VIEW IF EXISTS sales_clean;
DROP TABLE IF EXISTS sales_long;
CREATE EXTERNAL TABLE sales_long (
  item_id    STRING,
  store_id   STRING,
  d_idx      INT,
  sales_date STRING,
  wm_yr_wk   INT,
  weekday    STRING,
  wday       INT,
  month      INT,
  year       INT,
  sales      INT,
  sell_price DOUBLE,
  event_name_1 STRING,
  event_type_1 STRING,
  event_name_2 STRING,
  event_type_2 STRING,
  snap_CA    INT,
  snap_TX    INT,
  snap_WI    INT
)
ROW FORMAT DELIMITED FIELDS TERMINATED BY '\t'
STORED AS TEXTFILE
LOCATION '/m5/sales_long'
TBLPROPERTIES (
  'skip.header.line.count'='1',
  'serialization.null.format'='\\N'
);

CREATE VIEW sales_clean AS
SELECT item_id, store_id, d_idx, sales, sell_price
FROM sales_long
WHERE d_idx IS NOT NULL;
