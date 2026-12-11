#!/bin/bash
set -e
mkdir -p /mlflow/artifacts

mlflow server \
  --backend-store-uri sqlite:////mlflow/mlflow.db \
  --artifacts-destination /mlflow/artifacts \
  --host 0.0.0.0 \
  --port 8000