# Drift-Aware Inventory Forecast

An inventory forecasting study that measures demand forecasts by **inventory cost** and tests how model performance changes when demand drifts. It compares a static model, scheduled retraining, and drift-triggered retraining using Walmart's M5 sales data or a built-in synthetic data stream.

The project includes a Python simulation with a live dashboard, reproducible experiments, an optional forecasting-model comparison, and an Apache Hive feature-engineering pipeline.

## What you'll need

- Windows 10/11 with Python 3.10 or later for the Python workflow.
- Git, if you want to clone the project.
- M5 data files only for real-data replay, model comparison, or the Hive workflow. The synthetic demo runs without them.
- WSL 2, Hadoop, and Hive only for the optional Hive workflow.

## Quick start on Windows

If you are starting from scratch, clone the repository and enter the project folder:

```powershell
git clone https://github.com/pramodh7860/Drift-Inventory-Forecast.git
Set-Location .\Drift-Inventory-Forecast
```

Open PowerShell in the project folder. Create a virtual environment and install the dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Start the dashboard with synthetic data:

```powershell
.\.venv\Scripts\python.exe .\live_demo.py --port 8000 --delay 0.1
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The simulation starts automatically. Use the dashboard controls to pause or resume it and inject demand drift. Press **Ctrl+C** in PowerShell to stop the server.

The dashboard server currently listens on all network interfaces. Run it only on a trusted machine/network; do not expose it directly to the public internet.

## Run with Walmart M5 data

The M5 competition data is not included in this repository. Download it from [Kaggle's M5 Forecasting - Accuracy page](https://www.kaggle.com/competitions/m5-forecasting-accuracy/data) and follow its terms. Extract these files into a folder named `m5` in the project root:

```text
m5/
  calendar.csv
  sell_prices.csv
  sales_train_evaluation.csv
```

If you only have `sales_train_validation.csv`, the project can use that instead. The raw M5 files and generated data are ignored by Git and will not be uploaded.

Run the live dashboard using a sample of 50 products from store `CA_1`:

```powershell
.\.venv\Scripts\python.exe .\live_demo.py `
  --m5-dir .\m5 `
  --store CA_1 `
  --n-items 50 `
  --item-seed 42 `
  --port 8050 `
  --delay 0.1
```

Open [http://127.0.0.1:8050](http://127.0.0.1:8050). Change `--store` to another M5 store, such as `CA_2`, `TX_1`, or `WI_3`, if that store is present in your data.

Useful dashboard options:

| Option | Default | Description |
| --- | ---: | --- |
| `--n-items` | `60` | Number of products to simulate or sample from M5. |
| `--item-seed` | `42` | Makes the M5 product sample reproducible. |
| `--delay` | `0.25` | Seconds between simulated days; use `0` to run as fast as possible. |
| `--port` | `8000` | Local dashboard port. |
| `--period` | `4` | Scheduled retraining interval in weeks. |
| `--cu` | `4.0` | Under-stock cost; over-stock cost is fixed at `1`. |
| `--scale-free` | off | Use demand-scale-normalized model features. |

Use `.\.venv\Scripts\python.exe .\live_demo.py --help` to see every option.

## Run the drift experiment

For a quick smoke test, run a small experiment with synthetic data:

```powershell
.\.venv\Scripts\python.exe .\experiment.py --quick
```

For the full experiment, run 10 seeds across the default drift factors (`1.0`, `1.5`, `2.0`, and `2.5`). This produces the 240 observations required by the figure-generation script:

```powershell
.\.venv\Scripts\python.exe .\experiment.py --seeds 10
```

To run that experiment against M5 data instead:

```powershell
.\.venv\Scripts\python.exe .\experiment.py `
  --m5-dir .\m5 `
  --store CA_1 `
  --seeds 10
```

The experiment writes:

- `results/results.csv` — per-seed cost and retraining measurements.
- `results/summary.md` — grouped summary table.

Generate the research figures after completing the 10-seed experiment:

```powershell
.\.venv\Scripts\python.exe .\plot_results.py
```

Figures are saved under `results/figures/`.

## Prepare data and compare forecasting models

The separate model-comparison script reads `data/m5_long.tsv`. Build that prepared sample from the raw M5 files first:

```powershell
.\.venv\Scripts\python.exe .\scripts\prepare_m5.py `
  --m5-dir .\m5 `
  --store CA_1 `
  --out .\data\m5_long.tsv `
  --max-items 50 `
  --seed 42
```

Then run the comparison (the default test period is the last 250 days):

```powershell
.\.venv\Scripts\python.exe .\model_comparison.py `
  --store CA_1 `
  --n-items 50 `
  --test-days 250
```

This writes `results/model_comparison.csv` and model-comparison charts under `results/figures/`.

## Optional: run the Hive pipeline in WSL

The Hive workflow is optional; the dashboard and experiments do not require Hadoop or Hive. It was designed for WSL Ubuntu with Hadoop and Hive installed and configured. The project has been tested with WSL Ubuntu 24.04, Hadoop 3.4.3, and Hive 4.2.1.

In WSL, open the project directory (a Windows checkout is usually available under `/mnt/c/...`). Create a Linux Python environment and install the project dependencies:

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Make sure the M5 files listed above are in the project's `m5` directory and Hadoop/Hive are configured. Then start HDFS and run the pipeline from the project root:

```bash
start-dfs.sh
jps
bash scripts/run_hive_pipeline.sh ./m5 CA_1
hive -f hive/03_analytics.sql
```

`jps` should show the Hadoop NameNode and DataNode before you continue. The pipeline prepares a 50-product TSV sample, uploads it to HDFS, creates the Hive tables and feature table, and writes a small feature sample to `results/hive_features_sample.txt`. The final Hive command runs exploratory sales and variability queries. The preparation script also supports `--max-items` and `--seed`; edit `scripts/run_hive_pipeline.sh` if you want to pass different values through the pipeline.

## How the experiment works

- **Forecast target:** the 0.8 demand quantile, matching an under-stock cost of 4 and over-stock cost of 1.
- **Inventory cost:** `4 × units short + 1 × units left over`, normalized by units sold; lower is better.
- **Strategies:** one static model, scheduled retraining every four weeks, and Page-Hinkley drift-triggered retraining.
- **Drift:** synthetically injected demand level, weekly-pattern, and volatility changes. Real M5 replay uses real sales as the base series, but the injected drift is still synthetic.
- **Features:** demand lags, rolling demand averages and variability, weekday, month, and price. Hive feature definitions are intended to match the Python feature builder.

## Project layout

```text
live_demo.py                 Simulation and local dashboard server
live_index.html               Dashboard interface
forecast_drift.py             Data loading, forecasting model, and cost functions
experiment.py                 Multi-seed drift and retraining experiment
model_comparison.py           Comparison of forecasting models on prepared M5 data
plot_results.py               Figures from the 10-seed experiment
scripts/prepare_m5.py         Reproducible M5 sample preparation
scripts/run_hive_pipeline.sh  HDFS and Hive pipeline runner
hive/                         Hive table, feature, and analytics SQL
results/                      Included experiment outputs and generated results
```

## Limitations

- Drift is injected synthetically, including when M5 is the base dataset.
- The main live experiment samples a limited number of products from one store.
- The 4:1 under-stock/over-stock cost ratio is an assumption and should be adapted to a real operation.
- Added demand volatility can increase cost even when a model adapts, so retraining cannot necessarily recover all drift-related loss.
