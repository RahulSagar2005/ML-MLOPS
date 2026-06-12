"""
MLOps Batch Job: Rolling Mean Signal Pipeline
Computes a binary trading signal based on close vs rolling mean.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def setup_logging(log_file: str) -> logging.Logger:
    """Configure logging to both file and stdout."""
    logger = logging.getLogger("mlops_job")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )

    # File handler
    fh = logging.FileHandler(log_file, mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    # Console handler (INFO+)
    ch = logging.StreamHandler(sys.stdout)
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


def write_metrics(output_path: str, payload: dict) -> None:
    """Write metrics dict to JSON file (always called, even on error)."""
    with open(output_path, "w") as f:
        json.dump(payload, f, indent=2)


def load_config(config_path: str) -> dict:
    """Load and validate config.yaml."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(path) as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ValueError("Config YAML must be a mapping/dict.")

    required = {"seed", "window", "version"}
    missing = required - cfg.keys()
    if missing:
        raise ValueError(f"Config missing required keys: {missing}")

    if not isinstance(cfg["seed"], int):
        raise TypeError(f"Config 'seed' must be an integer, got: {type(cfg['seed'])}")
    if not isinstance(cfg["window"], int) or cfg["window"] < 1:
        raise TypeError(f"Config 'window' must be a positive integer, got: {cfg['window']}")
    if not isinstance(cfg["version"], str) or not cfg["version"].strip():
        raise TypeError(f"Config 'version' must be a non-empty string, got: {cfg['version']!r}")

    return cfg


def load_dataset(input_path: str) -> pd.DataFrame:
    """
    Load and validate the input CSV dataset.
    Handles three common export formats from Google Sheets:
      1. Normal CSV  (col1,col2,...)
      2. Tab-separated TSV
      3. Quoted-row CSV where each entire row is wrapped in double-quotes:
            "timestamp,open,high,low,close,..."
            "2024-01-01,44910.83,..."
    """
    import csv as _csv
    import io

    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    # Read raw text to inspect the format
    try:
        with open(path, encoding="utf-8-sig") as f:
            raw = f.read()
    except Exception as e:
        raise ValueError(f"Cannot read file: {e}") from e

    lines = [l for l in raw.splitlines() if l.strip()]
    if not lines:
        raise ValueError("Input CSV is empty (no rows).")

    first_line = lines[0].strip()

    # Detect quoted-row format: line starts+ends with a quote and has commas inside
    if first_line.startswith('"') and first_line.endswith('"') and ',' in first_line[1:-1]:
        cleaned = "\n".join(l.strip().strip('"') for l in lines)
        try:
            df = pd.read_csv(io.StringIO(cleaned))
        except Exception as e:
            raise ValueError(f"Failed to parse quoted-row CSV: {e}") from e
    else:
        try:
            dialect = _csv.Sniffer().sniff(raw[:4096], delimiters=",\t|;")
            sep = dialect.delimiter
        except Exception:
            sep = ","
        try:
            df = pd.read_csv(io.StringIO(raw), sep=sep)
        except Exception as e:
            raise ValueError(f"Failed to parse CSV: {e}") from e

    if df.empty:
        raise ValueError("Input CSV is empty (no rows).")

    if "close" not in df.columns:
        raise ValueError(
            f"Required column 'close' not found. Available columns: {list(df.columns)}"
        )

    # Coerce close to numeric; raise if too many invalids
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    n_invalid = df["close"].isna().sum()
    if n_invalid == len(df):
        raise ValueError("Column 'close' contains no valid numeric values.")
    if n_invalid > 0:
        raise ValueError(
            f"Column 'close' has {n_invalid} non-numeric / NaN value(s); cannot proceed."
        )

    return df


def compute_rolling_mean(series: pd.Series, window: int) -> pd.Series:
    """
    Compute rolling mean with min_periods=window.
    The first (window-1) rows will be NaN and are excluded from signal computation.
    """
    return series.rolling(window=window, min_periods=window).mean()


def compute_signal(close: pd.Series, rolling_mean: pd.Series) -> pd.Series:
    """
    Binary signal:
      1  if close > rolling_mean
      0  otherwise (including NaN rolling_mean rows, which are excluded via dropna mask)
    Returns a Series aligned to the non-NaN rolling mean rows.
    """
    valid_mask = rolling_mean.notna()
    signal = pd.Series(np.where(close[valid_mask] > rolling_mean[valid_mask], 1, 0),
                       index=close[valid_mask].index)
    return signal


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="MLOps batch job: rolling mean signal pipeline."
    )
    parser.add_argument("--input",   required=True, help="Path to input CSV file")
    parser.add_argument("--config",  required=True, help="Path to YAML config file")
    parser.add_argument("--output",  required=True, help="Path to output metrics JSON")
    parser.add_argument("--log-file", required=True, dest="log_file",
                        help="Path to log file")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    logger = setup_logging(args.log_file)

    job_start = time.time()
    logger.info("=" * 60)
    logger.info("MLOps Batch Job STARTED")
    logger.info(f"  input   : {args.input}")
    logger.info(f"  config  : {args.config}")
    logger.info(f"  output  : {args.output}")
    logger.info(f"  log_file: {args.log_file}")
    logger.info("=" * 60)

    version = "v1"  # fallback before config load

    try:
        # ── 1. Load & validate config ─────────────────────────────────
        logger.info("Loading config...")
        cfg = load_config(args.config)
        version = cfg["version"]
        seed    = cfg["seed"]
        window  = cfg["window"]
        logger.info(f"Config loaded — version={version!r}, seed={seed}, window={window}")

        # Set global seed for reproducibility
        np.random.seed(seed)
        logger.info(f"NumPy random seed set to {seed}")

        # ── 2. Load & validate dataset ────────────────────────────────
        logger.info(f"Loading dataset from '{args.input}'...")
        df = load_dataset(args.input)
        n_rows = len(df)
        logger.info(f"Dataset loaded — {n_rows} rows, columns: {list(df.columns)}")

        # ── 3. Rolling mean ───────────────────────────────────────────
        logger.info(f"Computing rolling mean (window={window})...")
        df["rolling_mean"] = compute_rolling_mean(df["close"], window)
        n_nan = df["rolling_mean"].isna().sum()
        logger.info(
            f"Rolling mean computed — first {n_nan} row(s) are NaN "
            f"(window warm-up); these are excluded from signal computation."
        )

        # ── 4. Signal ─────────────────────────────────────────────────
        logger.info("Generating binary signal (1 if close > rolling_mean, else 0)...")
        signal = compute_signal(df["close"], df["rolling_mean"])
        rows_processed = len(signal)
        signal_rate    = float(signal.mean())
        logger.info(
            f"Signal generated — rows_processed={rows_processed}, "
            f"signal_rate={signal_rate:.6f} "
            f"(signals=1: {signal.sum()}, signals=0: {(signal == 0).sum()})"
        )

        # ── 5. Metrics & timing ───────────────────────────────────────
        latency_ms = round((time.time() - job_start) * 1000)

        metrics = {
            "version":        version,
            "rows_processed": rows_processed,
            "metric":         "signal_rate",
            "value":          round(signal_rate, 4),
            "latency_ms":     latency_ms,
            "seed":           seed,
            "status":         "success",
        }

        write_metrics(args.output, metrics)
        logger.info(f"Metrics written to '{args.output}'")
        logger.info(f"Metrics summary: {json.dumps(metrics)}")

        logger.info("=" * 60)
        logger.info(f"MLOps Batch Job COMPLETED — status=success, latency={latency_ms}ms")
        logger.info("=" * 60)

        # Print final metrics JSON to stdout (required by Docker spec)
        print(json.dumps(metrics, indent=2))
        return 0

    except Exception as exc:
        latency_ms = round((time.time() - job_start) * 1000)
        logger.error(f"Job FAILED: {exc}", exc_info=True)

        error_metrics = {
            "version":       version,
            "status":        "error",
            "error_message": str(exc),
            "latency_ms":    latency_ms,
        }
        try:
            write_metrics(args.output, error_metrics)
            logger.info(f"Error metrics written to '{args.output}'")
        except Exception as write_exc:
            logger.error(f"Could not write error metrics: {write_exc}")

        logger.info("=" * 60)
        logger.info("MLOps Batch Job COMPLETED — status=error")
        logger.info("=" * 60)

        print(json.dumps(error_metrics, indent=2))
        return 1


if __name__ == "__main__":
    sys.exit(main())