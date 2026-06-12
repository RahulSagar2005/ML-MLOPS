FROM python:3.9-slim

# Set working directory
WORKDIR /app

# Install dependencies first (layer cache)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source and data files
COPY run.py      .
COPY config.yaml .
COPY data.csv    .

# Run the pipeline with explicit CLI flags (no hardcoded paths in Python)
CMD ["python", "run.py", \
     "--input",    "data.csv", \
     "--config",   "config.yaml", \
     "--output",   "metrics.json", \
     "--log-file", "run.log"]
