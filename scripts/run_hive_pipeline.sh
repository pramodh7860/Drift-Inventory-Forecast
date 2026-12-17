#!/usr/bin/env bash
# Usage: bash scripts/run_hive_pipeline.sh ./m5 CA_1
# Needs: Hadoop (HDFS) running and `hive` on PATH. Start HDFS first: start-dfs.sh
set -euo pipefail
M5_DIR="${1:-./m5}"; STORE="${2:-CA_1}"
python3 scripts/prepare_m5.py --m5-dir "$M5_DIR" --store "$STORE" --out data/m5_long.tsv
hdfs dfs -mkdir -p /m5/sales_long
hdfs dfs -put -f data/m5_long.tsv /m5/sales_long/
hive -f hive/01_create_tables.sql
hive -f hive/02_features.sql
hive -e "USE m5; SELECT COUNT(*) AS feature_rows FROM features;"
mkdir -p results
hive -e "USE m5; SELECT * FROM features LIMIT 5;" | tee results/hive_features_sample.txt
echo "Hive pipeline finished."
