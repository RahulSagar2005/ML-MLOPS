# MLOps Batch Job — Rolling Mean Signal Pipeline

A minimal, reproducible MLOps-style batch job that computes a binary trading signal
from OHLCV data using a configurable rolling mean on the `close` price.

---

## Project Structure

```
.
├── run.py            # Main pipeline script
├── config.yaml       # Job configuration (seed, window, version)
├── data.csv          # Input OHLCV dataset (10,000 rows)
├── requirements.txt  # Python dependencies
├── Dockerfile        # Container definition
├── metrics.json      # Sample output from a successful run
├── run.log           # Sample log from a successful run
└── README.md         # This file
```

---

## Local Run Instructions

### Prerequisites

- Python 3.9+
- pip

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the pipeline

```bash
python run.py \
  --input    data.csv \
  --config   config.yaml \
  --output   metrics.json \
  --log-file run.log
```

All four CLI flags are required — no paths are hardcoded inside the script.

### Expected output (stdout)

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 24,
  "seed": 42,
  "status": "success"
}
```

> **Note on `rows_processed`:** With `window: 5`, the first 4 rows have no complete
> rolling window and are excluded from signal computation, giving 9,996 valid signal rows.

---

## Docker Build & Run

### Build the image

```bash
docker build -t mlops-task .
```

### Run the container

```bash
docker run --rm mlops-task
```

The container:
- Copies `data.csv` and `config.yaml` at build time
- Writes `metrics.json` and `run.log` inside the container
- Prints the final metrics JSON to stdout
- Exits with code `0` on success, non-zero on failure

### Inspect output files from the container

```bash
# Run and copy outputs to host
docker run --rm -v "$(pwd)/docker-out:/app/out" mlops-task \
  sh -c "python run.py --input data.csv --config config.yaml \
         --output out/metrics.json --log-file out/run.log \
  && cat out/metrics.json"
```

---

## Configuration (`config.yaml`)

| Key       | Type    | Description                                 |
|-----------|---------|---------------------------------------------|
| `seed`    | integer | NumPy random seed for reproducibility       |
| `window`  | integer | Rolling mean window size (rows)             |
| `version` | string  | Pipeline version tag included in output     |

---

## Signal Logic

| Condition                        | Signal |
|----------------------------------|--------|
| `close > rolling_mean`           | `1`    |
| `close <= rolling_mean` or NaN   | `0`    |

Rows where the rolling mean is NaN (the first `window - 1` rows) are **excluded**
from signal computation entirely.

---

## Example `metrics.json`

```json
{
  "version": "v1",
  "rows_processed": 9996,
  "metric": "signal_rate",
  "value": 0.4991,
  "latency_ms": 24,
  "seed": 42,
  "status": "success"
}
```

### Error output format

```json
{
  "version": "v1",
  "status": "error",
  "error_message": "Description of what went wrong",
  "latency_ms": 5
}
```

---

## Reproducibility

Results are fully deterministic given the same `data.csv` and `config.yaml`.
The seed is applied via `numpy.random.seed(seed)` at job startup.

---

## Error Handling

The pipeline handles and logs the following failure modes:

- Config file missing or malformed
- Required config keys absent (`seed`, `window`, `version`)
- Input CSV missing or unreadable
- Empty CSV
- Missing `close` column
- Non-numeric values in `close` column

In all error cases, `metrics.json` is still written with `"status": "error"` and
the script exits with a non-zero code.
